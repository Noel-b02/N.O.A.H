// Checks intentPrompt (what is this message about?) on hand-labelled
// messages, including real ones from Noah's logs that the keyword lists got
// wrong. Also scores the old keyword lists on the same messages, for
// comparison (CHAT and BIG count as one there — keywords never chose between them).
//
//   npx tsx distill/intentcheck.ts noah:4b
import * as fs from "fs";
import { intentPrompt, parseIntent, Intent } from "../backgroundPrompts";
import { runModel } from "./jobs";

type C = { m: string; want: Intent; prev?: string; image?: boolean };
const TOOLS = "filesystem (read_file, write_file, list_directory, ...) on the user's test folder";
const CASES: C[] = [
  // CAMERA — the first six are real misses from the logs
  { m: "Who do you see?", want: "CAMERA" },
  { m: "Who do you see right now?", want: "CAMERA" },
  { m: "So you don't see me then?", want: "CAMERA", prev: "I don't see anyone specific right now." },
  { m: "Okay, who do you see now?", want: "CAMERA" },
  { m: "Hey Noah, who do you see?", want: "CAMERA" },
  { m: "No, I mean, like, because if the camera's on, so who do you see in the camera?", want: "CAMERA" },
  { m: "Who's there?", want: "CAMERA" },
  { m: "can you see me right now", want: "CAMERA" },
  { m: "is anyone at my desk?", want: "CAMERA" },
  { m: "who just walked in?", want: "CAMERA" },
  { m: "do you recognise the person in front of the camera?", want: "CAMERA" },
  { m: "take a picture", want: "CAMERA" },
  { m: "send me a photo of the room", want: "CAMERA" },
  { m: "show me what the camera sees", want: "CAMERA" },
  { m: "what am I holding?", want: "CAMERA" },
  { m: "is the window behind me open?", want: "CAMERA" },
  { m: "what's on my desk right now?", want: "CAMERA" },
  // FACES
  { m: "who do you know?", want: "FACES" },
  { m: "whose faces have you got saved?", want: "FACES" },
  { m: "scan my face", want: "FACES" },
  { m: "This is Joshua, scan my face.", want: "FACES" },
  { m: "remember Sarah's face", want: "FACES" },
  { m: "add more samples of me", want: "FACES" },
  { m: "forget Joshua's face", want: "FACES" },
  { m: "that's my brother Joshua", want: "FACES", prev: "Someone I don't recognize just showed up." },
  { m: "can you learn what my girlfriend looks like?", want: "FACES" },
  { m: "No, you can definitely recognise faces, that's why you asked me to scan my face so you could recognise me", want: "CHAT" },
  { m: "I gave you facial recognition so you know who I am when I walk in", want: "CHAT" },
  // VOICES
  { m: "learn my voice", want: "VOICES" },
  { m: "can you learn Sam's voice?", want: "VOICES" },
  { m: "I want to teach you my voice", want: "VOICES" },
  { m: "forget my voice", want: "VOICES" },
  { m: "do you recognise my voice?", want: "VOICES" },
  { m: "whose voices do you know?", want: "VOICES" },
  { m: "who's speaking?", want: "VOICES" },
  { m: "Fantastic, as you can see I gave you voice recognition as a soft guard", want: "CHAT" },
  { m: "No, you definitely have voice recognition, that's why you asked me to hold the mic and talk for 20 seconds so you can learn my voice", want: "CHAT" },
  { m: "you asked me to talk for twenty seconds so you could learn my voice", want: "CHAT" },
  { m: "can you tell who is talking just from the sound?", want: "VOICES" },
  // CORRECTION: the user says Noah misunderstood. Details of the same request, and a bare no to an offer, are not.
  { m: "No, that's not what I meant", want: "CORRECTION", prev: "Okay — hold the mic button and talk to me for about 20 seconds, and I'll learn your voice." },
  { m: "I wasn't asking you to learn my voice, I was just explaining how it works", want: "CORRECTION", prev: "Okay — hold the mic button and talk to me for about 20 seconds, and I'll learn your voice." },
  { m: "no no, I was only saying that, I didn't want you to do anything", want: "CORRECTION", prev: "Okay, hold still and look at the camera while I scan your face." },
  { m: "you misunderstood me, I wasn't asking about the weather", want: "CORRECTION", prev: "It's 14 degrees and cloudy in Belfast." },
  { m: "That's not what I asked for", want: "CORRECTION", prev: "Here's a picture of a fox in the snow." },
  { m: "stop, I didn't ask you to do that", want: "CORRECTION", prev: "Forget Sam's voice? That deletes all 3 samples and can't be undone." },
  { m: "no, I meant Belfast", want: "WEATHER", prev: "It's 14 degrees and cloudy in London." },
  { m: "no thanks", want: "CHAT", prev: "Want me to make a 3D model of a dragon?" },
  { m: "no, make it blue instead", want: "IMAGE", prev: "Here's your picture of a red fox in the snow." },
  // WEATHER
  { m: "Ainoa, what's the weather forecast tomorrow?", want: "WEATHER" },
  { m: "What about the weather forecast over the weekend?", want: "WEATHER" },
  { m: "will I need an umbrella today?", want: "WEATHER" },
  { m: "is it going to snow in Belfast this week?", want: "WEATHER" },
  { m: "how cold is it outside?", want: "WEATHER" },
  { m: "what's the temperature in Tokyo right now?", want: "WEATHER" },
  // NEWS
  { m: "give me today's headlines", want: "NEWS" },
  { m: "what's going on in the world today?", want: "NEWS" },
  { m: "anything big in the news?", want: "NEWS" },
  // SEARCH
  { m: "who won the F1 race on Sunday?", want: "SEARCH" },
  { m: "when does GTA 6 come out?", want: "SEARCH" },
  { m: "what's the price of an RTX 5090 right now?", want: "SEARCH" },
  { m: "how much is bitcoin worth today?", want: "SEARCH" },
  { m: "what time does Tesco close today?", want: "SEARCH" },
  { m: "did Liverpool win last night?", want: "SEARCH" },
  // RECALL
  { m: "what did we talk about yesterday?", want: "RECALL" },
  { m: "what did I tell you about my job last week?", want: "RECALL" },
  { m: "remind me what we discussed on Telegram", want: "RECALL" },
  { m: "did I mention Amy's visit before?", want: "RECALL" },
  { m: "what were we talking about this morning?", want: "RECALL" },
  // STATUS
  { m: "is everything working?", want: "STATUS" },
  { m: "why isn't core integrity at 100%?", want: "STATUS" },
  { m: "are all your services up?", want: "STATUS" },
  { m: "is the speech service down?", want: "STATUS" },
  // HARDWARE
  { m: "what GPU do I have?", want: "HARDWARE" },
  { m: "how much VRAM is free right now?", want: "HARDWARE" },
  { m: "what graphics card is in this PC?", want: "HARDWARE" },
  // MODELS
  { m: "what models can I run on my GPU?", want: "MODELS" },
  { m: "recommend a model that fits in 16GB", want: "MODELS" },
  { m: "would a 14B model fit on my card?", want: "MODELS" },
  // IMAGE
  { m: "make me an image of a cyberpunk diner", want: "IMAGE" },
  { m: "draw a cat wearing a top hat", want: "IMAGE" },
  { m: "generate a picture of a sunset over Belfast", want: "IMAGE" },
  { m: "edit this photo to look like a painting", want: "IMAGE", image: true },
  { m: "generate a photo of a dog on a beach", want: "IMAGE" },
  // 3D
  { m: "make a 3D model of a dragon", want: "3D" },
  { m: "create a gear with 20 teeth in Fusion", want: "3D" },
  { m: "make it twice as big", want: "3D", prev: "Here's your 3D model of a dragon — it's open in Fusion 360." },
  { m: "I want to scan my face for the 3D printer", want: "3D" },
  { m: "design a phone stand I can 3D print", want: "3D" },
  { m: "turn this into a 3D model", want: "3D", image: true },
  // Orders for the PC itself (volume, brightness, lock, sleep) are read by systemControls.ts, not labelled; these must stay ordinary:
  { m: "the volume was far too loud at the gig last night", want: "CHAT" },
  { m: "I turned the brightness down on my phone earlier", want: "CHAT" },
  { m: "write a function that sets the volume to 50", want: "BIG" },
  { m: "mute yourself", want: "SETTINGS" },
  // SETTINGS
  { m: "talk faster please", want: "SETTINGS" },
  { m: "change your voice to a British one", want: "SETTINGS" },
  { m: "I lost my voice from shouting at the match", want: "CHAT" },
  { m: "your voice sounds really nice today", want: "CHAT" },
  { m: "turn the camera off", want: "SETTINGS" },
  { m: "use my headset mic", want: "SETTINGS" },
  // MEMORY
  { m: "remember that my favourite colour is green", want: "MEMORY" },
  { m: "change your name to Jarvis", want: "MEMORY" },
  { m: "update your personality to be a bit more sarcastic", want: "MEMORY" },
  // BIG
  { m: "write a Python function that reverses a linked list", want: "BIG" },
  { m: "why does TypeScript say property does not exist on type never?", want: "BIG" },
  { m: "list the files in my test folder", want: "BIG" },
  { m: "read notes.txt and summarise it", want: "BIG" },
  { m: "plan a 5-day trip to Japan on a budget", want: "BIG" },
  { m: "what's 17% of 2,340 plus 20% VAT?", want: "BIG" },
  { m: "yes please", want: "BIG", prev: "Want me to save that list to a file called snacks.txt?" },
  // RESEARCH
  { m: "do a deep research report on heat pumps", want: "RESEARCH" },
  { m: "write me a detailed report about the history of the bicycle", want: "RESEARCH" },
  { m: "can you do some in-depth research on the best 3D printers and write it up", want: "RESEARCH" },
  { m: "I need a proper research report on sleep and memory", want: "RESEARCH" },
  { m: "research electric car batteries thoroughly", want: "RESEARCH" },
  { m: "give me a full briefing on the housing market in Belfast", want: "RESEARCH" },
  { m: "do some research on solar panels for me", want: "RESEARCH" },
  { m: "what are heat pumps?", want: "CHAT" },
  { m: "who won the Grand National this year?", want: "SEARCH" },
  { m: "I did some research on my own about this yesterday", want: "CHAT" },
  { m: "what did the report say?", want: "CHAT", prev: "Here's your report on heat pumps. It is saved on your PC." },
  { m: "is the search working?", want: "STATUS" },
  // SONG
  { m: "what song is this?", want: "SONG" },
  { m: "shazam this for me", want: "SONG" },
  { m: "who sings this?", want: "SONG" },
  { m: "can you tell me what song this is", want: "SONG" },
  { m: "what's this song called?", want: "SONG" },
  { m: "name this tune", want: "SONG" },
  { m: "what's playing right now?", want: "SONG" },
  { m: "what song is playing", want: "SONG" },
  { m: "I love this song", want: "CHAT" },
  { m: "who wrote Yesterday by the Beatles?", want: "CHAT" },
  { m: "what's playing at the cinema tonight?", want: "SEARCH" },
  // SPEECH-TO-TEXT MANGLED: how a transcript really comes out (wrong word, wrong tense, a dropped or split word)
  { m: "what's the whether like tomorrow", want: "WEATHER" },
  { m: "is it gonna rain in Belfast to day", want: "WEATHER" },
  { m: "who do you sea right know", want: "CAMERA" },
  { m: "make a free D model of a dragon", want: "3D" },
  { m: "generate a pitcher of a sunset over the see", want: "IMAGE" },
  { m: "what did we talked about yesterday", want: "RECALL" },
  { m: "tell me the head lines for to day", want: "NEWS" },
  { m: "who one the grand national last year", want: "SEARCH" },
  { m: "is every thing working ok", want: "STATUS" },
  { m: "what G P U do I has", want: "HARDWARE" },
  { m: "learn me voice", want: "VOICES" },
  { m: "what's song is this one", want: "SONG" },
  { m: "do a deep re search report on heat pumps", want: "RESEARCH" },
  { m: "no a how's it going", want: "CHAT" },
  { m: "turn the camera of", want: "SETTINGS" },
  { m: "remember that my favourite color are green", want: "MEMORY" },

  // CHAT
  { m: "hey Noah, how's it going?", want: "CHAT" },
  { m: "I'm really tired today, long shift.", want: "CHAT" },
  { m: "My cat Cheesestring knocked my mug over again.", want: "CHAT" },
  { m: "tell me a joke", want: "CHAT" },
  { m: "what's the capital of France?", want: "CHAT" },
  { m: "I think Taylor Swift's new album is great.", want: "CHAT" },
  { m: "I see what you mean", want: "CHAT" },
  { m: "This is Josh, I'm going to grab my fish.", want: "CHAT", prev: "Welcome back, Joshua!" },
  { m: "you've changed a lot since I first made you", want: "CHAT" },
  { m: "the camera on my phone is broken", want: "CHAT" },
  { m: "I took a great photo of the sunset yesterday", want: "CHAT" },
  { m: "I'll check the weather later", want: "CHAT" },
  { m: "what's a good name for a kitten?", want: "CHAT" },
  { m: "I'm going to scan some documents later", want: "CHAT" },
  { m: "ok thanks", want: "CHAT", prev: "Tomorrow in Belfast it'll be overcast, with a high of 8°C." },
];

// The keyword lists as they are in server.ts, tried in the same order.
const src = fs.readFileSync(`${__dirname}/../server.ts`, "utf8") + fs.readFileSync(`${__dirname}/../research.ts`, "utf8") + fs.readFileSync(`${__dirname}/../songs.ts`, "utf8");
const pattern = (name: string) => eval(src.match(new RegExp(`const ${name} = (/.*/[a-z]*);`))![1]) as RegExp;
const KEYWORDS: [Intent, RegExp[]][] = [
  ["FACES", [pattern("FACE_LIST_PATTERN"), /\b(scan|remember|learn|forget|delete|enrol+)\b.{0,25}\bface\b|samples of me/i]],
  ["VOICES", [pattern("VOICE_TEACH_PATTERN"), pattern("VOICE_QUESTION_PATTERN"), /\b(?:forget|delete|remove|erase)\b.{0,20}\bvoice\b/i]],
  ["RESEARCH", [pattern("RESEARCH_TRIGGER_PATTERN")]],
  ["SONG", [pattern("SONG_TRIGGER_PATTERN")]],
  ["RECALL", [pattern("RECALL_TRIGGER_PATTERN")]],
  ["STATUS", [pattern("STATUS_TRIGGER_PATTERN")]],
  ["CAMERA", [pattern("VISION_STATUS_TRIGGER_PATTERN"), pattern("SNAPSHOT_TRIGGER_PATTERN"), pattern("CAMERA_LOOK_PATTERN")]],
  ["HARDWARE", [pattern("HARDWARE_TRIGGER_PATTERN")]],
  ["MODELS", [pattern("MODEL_RECOMMEND_TRIGGER_PATTERN")]],
  ["NEWS", [pattern("HEADLINES_TRIGGER_PATTERN")]],
  ["WEATHER", [pattern("WEATHER_TRIGGER_PATTERN")]],
  ["SEARCH", [pattern("SEARCH_TRIGGER_PATTERN")]],
  ["3D", [pattern("FUSION_TRIGGER_PATTERN"), pattern("FUSION_OBJECT_PATTERN"), pattern("MESH_SCALE_PATTERN")]],
  ["IMAGE", [pattern("IMAGE_GEN_TRIGGER_PATTERN"), pattern("IMAGE_EDIT_TRIGGER_PATTERN")]],
];
const keywordIntent = (m: string): Intent => KEYWORDS.find(([, ps]) => ps.some(p => p.test(m)))?.[0] ?? "CHAT";
const CHATTY = (x: Intent) => x === "CHAT" || x === "BIG" || x === "SETTINGS" || x === "MEMORY" || x === "CORRECTION";
const same = (a: Intent, b: Intent) => a === b || (CHATTY(a) && CHATTY(b));

async function main() {
  let kw = 0;
  const kwMisses: string[] = [];
  for (const c of CASES) {
    const got = keywordIntent(c.m);
    if (same(got, c.want)) kw++; else kwMisses.push(`  want ${c.want}, got ${got}: ${c.m}`);
  }
  console.log(`keywords: ${kw}/${CASES.length} (CHAT/BIG/SETTINGS/MEMORY counted as one)`);
  kwMisses.forEach(x => console.log(x));

  for (const model of process.argv.slice(2)) {
    let ok = 0, loose = 0, ms = 0;
    const misses: string[] = [];
    for (const c of CASES) {
      const r = await runModel(model, intentPrompt({ message: c.m, tools: TOOLS, previousReply: c.prev, hasImage: c.image }), 5, 0);
      const got = parseIntent(r.text);
      ms += r.ms;
      if (got === c.want) ok++; else misses.push(`  want ${c.want}, got ${got ?? `?${r.text.trim()}`}: ${c.m}`);
      if (got && same(got, c.want)) loose++;
    }
    console.log(`\n${model}: ${ok}/${CASES.length} exact, ${loose}/${CASES.length} counted like the keywords  avg ${Math.round(ms / CASES.length)} ms`);
    misses.forEach(x => console.log(x));
  }
}
main();
