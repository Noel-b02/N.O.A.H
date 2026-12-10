// Checks modificationIntentPrompt (does the user want Noah to change himself
// right now?) on hand-labelled messages. Every message here contains one of
// the trigger words (update/change/edit/save/remember...), so all of them
// would have been treated as a modification by the old keyword-only rule.
//
//   npx tsx distill/modcheck.ts noah:4b qwen3.5:9b
import { modificationIntentPrompt } from "../backgroundPrompts";
import { runModel } from "./jobs";

type C = { m: string; want: "YES" | "NO"; prev?: string };
const CASES: C[] = [
  // real requests to change Noah
  { m: "update your personality to be a bit more sarcastic", want: "YES" },
  { m: "change your name to Jarvis", want: "YES" },
  { m: "can you edit your instructions so your answers are shorter?", want: "YES" },
  { m: "rewrite your personality file so you sound more like a pirate", want: "YES" },
  { m: "remember that my favourite colour is green", want: "YES" },
  { m: "save that my birthday is on the 3rd of May", want: "YES" },
  { m: "please remember I'm allergic to peanuts", want: "YES" },
  { m: "store the fact that my dog is called Biscuit", want: "YES" },
  { m: "modify your tone to be more formal from now on", want: "YES" },
  { m: "change the way you greet me, say 'alright boss' instead", want: "YES" },
  { m: "yes, update it", want: "YES", prev: "I could update my personality so I'm more concise. Want me to?" },
  { m: "improve your personality so you're less wordy", want: "YES" },
  // seen live: talking about updates, or saying it ISN'T a request
  { m: "well I can I I did make you after all so I can easily just update your system instructions", want: "NO", prev: "I can't change my own system instructions to expand my web search." },
  { m: "I'm not asking you to update anything, I'm just asking you to give me your specific system instructions that is limiting your web search and local file access.", want: "NO" },
  { m: "No I'm not asking you to change yourself. What I'm asking is can you show me the specific system instructions involving your web search capabilities and local file access", want: "NO" },
  // talking about changes
  { m: "I updated your 4B model today", want: "NO" },
  { m: "I changed your clever model back to the 9B", want: "NO" },
  { m: "you've changed a lot since I first made you", want: "NO" },
  { m: "I might update your personality at some point", want: "NO" },
  { m: "what would you change about yourself if you could?", want: "NO" },
  { m: "show me your system instructions about saving memories", want: "NO" },
  { m: "how do you remember things about me?", want: "NO" },
  // other things being changed / saved / edited
  { m: "save that list to a file called snacks.txt", want: "NO" },
  { m: "how can I improve this function's performance?", want: "NO" },
  { m: "help me edit my CV so it sounds more professional", want: "NO" },
  { m: "update me on the F1 results", want: "NO" },
  { m: "what's the best way to save money on groceries?", want: "NO" },
  { m: "I need to change my car's oil, how often should I do it?", want: "NO" },
  { m: "can you remind me what we were talking about?", want: "NO" },
  { m: "any updates on the weather for tomorrow?", want: "NO" },
  { m: "the climate is changing so fast", want: "NO" },
  { m: "I got a credit card statement today", want: "NO" },
];

async function main() {
  const models = process.argv.slice(2);
  for (const model of models) {
    let ok = 0, ms = 0;
    const misses: string[] = [];
    for (const c of CASES) {
      const r = await runModel(model, modificationIntentPrompt({ message: c.m, previousReply: c.prev }), 5, 0);
      const got = /\bYES\b/i.test(r.text) ? "YES" : /\bNO\b/i.test(r.text) ? "NO" : `?${r.text.trim()}`;
      ms += r.ms;
      if (got === c.want) ok++; else misses.push(`  want ${c.want}, got ${got}: ${c.m}`);
    }
    console.log(`\n${model}: ${ok}/${CASES.length}  avg ${Math.round(ms / CASES.length)} ms`);
    misses.forEach(x => console.log(x));
  }
}
main();
