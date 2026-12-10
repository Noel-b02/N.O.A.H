# Step 4 of distillation: LoRA-train qwen3.5:4b on train.jsonl, then merge.
#
#   distill/venv/Scripts/python.exe distill/train.py --probe   a few steps: speed + memory check
#   distill/venv/Scripts/python.exe distill/train.py           full run -> distill/out/merged
#
# Prompts are formatted exactly as Ollama sends them with think:false (the
# model's chat template with thinking off), and the loss is only on the answer.
import argparse, json, math, os, random, time
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import LoraConfig, get_peft_model

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "out", "base", "Qwen3.5-4B")
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")

ap = argparse.ArgumentParser()
ap.add_argument("--probe", action="store_true")
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--tokens-per-batch", type=int, default=4096)  # padded tokens per micro-batch
ap.add_argument("--accum", type=int, default=2)
args = ap.parse_args()

torch.manual_seed(0); random.seed(0)
tok = AutoTokenizer.from_pretrained(BASE)

def encode(ex):
    prompt = tok.apply_chat_template([{"role": "user", "content": ex["prompt"]}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(ex["completion"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return p + a, [-100] * len(p) + a

def load(name):
    with open(os.path.join(DATA, name), encoding="utf8") as f:
        return [encode(json.loads(l)) for l in f if l.strip()]

train, valid = load("train.jsonl"), load("valid.jsonl")
lens = sorted(len(x[0]) for x in train)
print(f"train {len(train)}, valid {len(valid)}; tokens per example: median {lens[len(lens)//2]}, max {lens[-1]}", flush=True)

def batches(data, shuffle):
    # Group similar lengths so little is wasted on padding.
    idx = sorted(range(len(data)), key=lambda i: len(data[i][0]) + (random.random() * 40 if shuffle else 0))
    out, cur, longest = [], [], 0
    for i in idx:
        l = len(data[i][0])
        if cur and max(longest, l) * (len(cur) + 1) > args.tokens_per_batch:
            out.append(cur); cur, longest = [], 0
        cur.append(i); longest = max(longest, l)
    if cur: out.append(cur)
    if shuffle: random.shuffle(out)
    return out

def collate(data, ids):
    n = max(len(data[i][0]) for i in ids)
    x = torch.full((len(ids), n), tok.pad_token_id); y = torch.full((len(ids), n), -100); m = torch.zeros((len(ids), n), dtype=torch.long)
    for r, i in enumerate(ids):
        a, b = data[i]
        x[r, :len(a)] = torch.tensor(a); y[r, :len(b)] = torch.tensor(b); m[r, :len(a)] = 1
    return x.cuda(), y.cuda(), m.cuda()

# use_kernels=False: don't let transformers fetch and run kernel code from the Hub.
model = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": 0}, use_kernels=False)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(
    r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|out_proj)"))
model.print_trainable_parameters()

inner = model.base_model.model  # Qwen3_5ForConditionalGeneration, LoRA already injected

def answer_loss(x, y, m):
    # The vocabulary is 248k words, so logits for every position would take
    # gigabytes; only the answer tokens are scored, so only compute those.
    h = inner.model(input_ids=x, attention_mask=m, use_cache=False).last_hidden_state[:, :-1]
    tgt = y[:, 1:]; sel = tgt != -100
    logits = inner.lm_head(h[sel]).float()
    return torch.nn.functional.cross_entropy(logits, tgt[sel]), int(sel.sum())

@torch.no_grad()
def valid_loss(limit=None):
    model.eval(); tot, n = 0.0, 0
    for ids in batches(valid, False)[:limit]:
        t = time.time()
        loss, k = answer_loss(*collate(valid, ids)); tot += loss.item() * k; n += k
        if limit: print(f"  valid batch {len(ids)} examples: {time.time()-t:.1f}s, vram {torch.cuda.max_memory_allocated()/2**30:.1f} GB", flush=True)
    model.train(); return tot / n

if args.probe:
    print(f"valid loss (3 batches): {valid_loss(3):.4f}", flush=True)

steps_per_epoch = math.ceil(len(batches(train, False)) / args.accum)
total = 6 if args.probe else int(steps_per_epoch * args.epochs)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
warm = max(1, total // 20)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))

if not args.probe:
    print(f"valid loss before: {valid_loss():.4f}", flush=True)
model.train(); step, t0, run = 0, time.time(), []
queue = []
while step < total:
    if not queue: queue = batches(train, True)
    for _ in range(args.accum):
        if not queue: queue = batches(train, True)
        x, y, m = collate(train, queue.pop())
        loss = answer_loss(x, y, m)[0] / args.accum
        loss.backward(); run.append(loss.item() * args.accum)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
    if step % 10 == 0 or args.probe:
        el = time.time() - t0
        print(f"step {step}/{total}  loss {sum(run)/len(run):.4f}  {el/step:.1f}s/step  ~{(total-step)*el/step/60:.0f} min left  "
              f"vram {torch.cuda.max_memory_allocated()/2**30:.1f} GB", flush=True); run = []
    if not args.probe and (step % (steps_per_epoch // 2) == 0 or step == total):
        print(f"  valid loss: {valid_loss():.4f}", flush=True)

if args.probe:
    print("probe ok"); raise SystemExit

model.save_pretrained(os.path.join(OUT, "lora"))
print("merging...", flush=True)
merged = model.merge_and_unload()
merged.save_pretrained(os.path.join(OUT, "merged"), safe_serialization=True)
tok.save_pretrained(os.path.join(OUT, "merged"))
for f in ("chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json"):
    src = os.path.join(BASE, f)
    if os.path.exists(src):
        with open(src, "rb") as a, open(os.path.join(OUT, "merged", f), "wb") as b: b.write(a.read())
print("done ->", os.path.join(OUT, "merged"), flush=True)
