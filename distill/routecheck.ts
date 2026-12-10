// Quick check of the chat/complex router (routePrompt) on hand-labelled
// messages, before trusting it to pick Noah's model per turn.
//
//   npx tsx distill/routecheck.ts noah:4b qwen3.5:4b qwen3.5:9b
import { routePrompt } from "../backgroundPrompts";
import { runModel } from "./jobs";

const TOOLS = "filesystem (read_file, read_text_file, read_media_file, read_multiple_files, write_file, append_file, edit_file, create_directory, list_directory, list_directory_with_sizes, directory_tree, move_file, copy_file, search_files, get_file_info, list_allowed_directories)";

type C = { m: string; want: "SMALL" | "BIG"; prev?: string };
const CASES: C[] = [
  // everyday chat
  { m: "hey noah, how's it going?", want: "SMALL" },
  { m: "thanks, that's perfect", want: "SMALL" },
  { m: "I'm feeling a bit stressed about work today", want: "SMALL" },
  { m: "tell me a joke about cats", want: "SMALL" },
  { m: "what's the capital of Australia?", want: "SMALL" },
  { m: "any ideas for snacks for watching the F1 tonight?", want: "SMALL" },
  { m: "I upgraded your 4B model today", want: "SMALL" },
  { m: "I'm noticing it's taking you slightly longer to respond", want: "SMALL" },
  { m: "what's a good name for a black cat?", want: "SMALL" },
  { m: "do you like music?", want: "SMALL" },
  { m: "how many legs does a spider have?", want: "SMALL" },
  { m: "write me a short poem about autumn", want: "SMALL" },
  { m: "haha that's brilliant", want: "SMALL", prev: "Why did the cat sit on the computer? To keep an eye on the mouse!" },
  { m: "no, I'm good thanks", want: "SMALL", prev: "Want me to suggest a few more snack ideas?" },
  { m: "what should I have for dinner?", want: "SMALL" },
  { m: "how do you pronounce Siobhan?", want: "SMALL" },
  // files / tools
  { m: "what files are in my test folder?", want: "BIG" },
  { m: "can you read notes.txt for me?", want: "BIG" },
  { m: "save that list to a file called snacks.txt", want: "BIG" },
  { m: "make a new folder called recipes", want: "BIG" },
  { m: "find any file with budget in the name", want: "BIG" },
  { m: "add 'buy milk' to the end of my todo file", want: "BIG" },
  { m: "how big is the photos folder?", want: "BIG" },
  { m: "rename draft.txt to final.txt", want: "BIG" },
  { m: "yes, go ahead", want: "BIG", prev: "I can save that shopping list to a file in your folder — want me to?" },
  { m: "yeah do it", want: "BIG", prev: "Want me to look through your test folder and list what's there?" },
  { m: "what does my shopping list file say?", want: "BIG" },
  // code / technical
  { m: "write me a python script that renames all the photos in a folder by date", want: "BIG" },
  { m: "why would a React component re-render twice in development?", want: "BIG" },
  { m: "help me debug this: TypeError: cannot read properties of undefined (reading 'map')", want: "BIG" },
  { m: "explain the difference between a mutex and a semaphore with an example", want: "BIG" },
  // careful reasoning / planning
  { m: "if I save 250 a month at 4% interest, how much will I have after 5 years?", want: "BIG" },
  { m: "plan me a 4 week training schedule to go from couch to 5k, with each day's session", want: "BIG" },
  { m: "I have 3 job offers with different salaries, commutes and pension contributions, help me work out which is best", want: "BIG" },
  { m: "a bat and a ball cost 1.10 in total, the bat costs 1.00 more than the ball, how much is the ball?", want: "BIG" },
  // borderline, lean small
  { m: "what's 12 times 8?", want: "SMALL" },
  { m: "what does HTML stand for?", want: "SMALL" },
  { m: "can you remind me what we talked about earlier?", want: "SMALL" },
  { m: "is it better to boil or steam broccoli?", want: "SMALL" },
  { m: "what's your favourite file format? haha", want: "SMALL" },
];

async function main() {
  const models = process.argv.slice(2);
  for (const model of models) {
    let ok = 0, ms = 0;
    const misses: string[] = [];
    for (const c of CASES) {
      const r = await runModel(model, routePrompt({ message: c.m, tools: TOOLS, previousReply: c.prev }), 5, 0);
      const got = /\bBIG\b/i.test(r.text) ? "BIG" : /\bSMALL\b/i.test(r.text) ? "SMALL" : `?${r.text.trim()}`;
      ms += r.ms;
      if (got === c.want) ok++; else misses.push(`  want ${c.want}, got ${got}: ${c.m}`);
    }
    console.log(`\n${model}: ${ok}/${CASES.length}  avg ${Math.round(ms / CASES.length)} ms`);
    misses.forEach(x => console.log(x));
  }
}
main();
