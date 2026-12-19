// Prompts for Noah's small background jobs: spotting personal details,
// reading settings requests, deciding whether a message follows on from a
// search, and writing search/compare queries.
//
// They live here (rather than inline in server.ts) so the distillation
// scripts in distill/ build exactly the same prompts Noah sends — a model
// trained or tested on a slightly different prompt isn't being trained or
// tested on Noah's real job.

// Quick first-pass filters: a message only reaches the model for that job
// if it passes these, so the distillation scripts use them to pick inputs.
export const PERSONAL_DETAIL_HINT_PATTERN = /\b(my|mine|our|i'?m|i am|i'?ve|we'?re|we have|i\s+(just\s+|recently\s+|finally\s+)?(have|had|was|work|live|moved|got|started|joined|left|quit|bought|adopted|married|graduated|turned|own|drive|study|play|like|love|hate|prefer|can'?t (eat|stand)))\b/i;
export const SETTINGS_TOPIC_PATTERN = /\b(voices?|accent|speed|faster|slower|quicker|slowly|camera|webcam|face recognition|mic|microphone|speakers?|headphones|headset|output|input|interrupt(ing|ion)?|barge|spoken replies|out loud|aloud|mute|unmute)\b/i;
export const SETTINGS_REQUEST_PATTERN = /\b(change|switch|set|use|turn|make|enable|disable|stop|start|put|go back|reset|can you|could you|please|mute|unmute|talk|speak|play|route|send|move|let me|don'?t|i want|i'?d like)\b/i;
export const OBVIOUS_SEARCH_FOLLOWUP_PATTERN = /\b(links?|sources?|sites?|websites?|urls?|where did you (get|find|read)|tell me more|more (about|on|details|info)|what else|which (one|site|article))\b/i;

const MEMORY_RESPONSE_FORMAT = `Reply with JSON only, no other text:
{"remember": true, "key": "snake_case_name", "value": "the fact's value", "phrase": "short second-person phrasing, e.g. your sister's name is Amy"}
If it updates something already known (e.g. a new job), reuse that key.`;

// explicit = the user asked outright ("remember that ..."), so whatever they
// asked to remember is extracted even if it's not the kind of thing Noah
// would have offered to remember on its own. It gets its own prompt rather
// than the "is this worth remembering?" one — confirmed live that the
// judging criteria (e.g. "not temporary plans") overrode an added "the user
// asked" note, so "remember I've got a dentist appointment on Tuesday" was
// dropped.
export function memoryFactPrompt(opts: { message: string; explicit: boolean; facts: Record<string, unknown>; today: Date }): string {
  const { message, explicit, facts, today } = opts;
  return explicit
    ? `The user asked their personal assistant to remember something. Extract exactly what they want remembered, whatever it is (including appointments and plans). Today is ${today.toDateString()} — turn relative dates like "Tuesday" or "next week" into a specific date in the value.

Already known (JSON): ${JSON.stringify(facts)}

User message: ${JSON.stringify(message)}

${MEMORY_RESPONSE_FORMAT}
If there's genuinely nothing to remember in the message, reply {"remember": false}.`
    : `You decide whether a message from the user contains a lasting personal fact about them that a personal assistant should remember long-term.

Worth remembering: names of family, partners, friends and pets; their job; where they live; birthdays; allergies and dietary needs; hobbies and things they regularly do; strong lasting preferences; important ongoing commitments.
Look for the lasting fact even when the message is mainly about a passing event. Examples:
- "My sister's name is Amy and she's visiting next weekend" -> key "sister_name", value "Amy", phrase "your sister's name is Amy"
- "My dog Rex just learned to sit!" -> key "dog_name", value "Rex", phrase "your dog is called Rex"
- "Just started a new job at Microsoft" -> key "employer", value "Microsoft", phrase "you work at Microsoft"
NOT worth remembering: temporary states or events on their own (tired today, what they're eating, this week's plans), opinions about the current topic, questions, facts about public figures, and anything already known below with the same meaning.

Already known (JSON): ${JSON.stringify(facts)}

User message: ${JSON.stringify(message)}

Reply with JSON only, no other text. Either:
{"remember": false}
or
{"remember": true, "key": "snake_case_name", "value": "the fact's value", "phrase": "short second-person phrasing, e.g. your sister's name is Amy"}
If it updates something already known (e.g. a new job), reuse that key. Pick the single most important fact.`;
}

// "bf_emma" -> "Emma (British female)"; blends like "am_michael,am_adam" -> "Michael + Adam (American blend)".
export function describeVoice(id: string): string {
  const accent = ({ b: "British", a: "American" } as Record<string, string>)[id[0]] ?? "";
  const gender = ({ f: "female", m: "male" } as Record<string, string>)[id[1]] ?? "";
  const names = id.split(",").map(p => p.slice(3).replace(/^./, c => c.toUpperCase())).join(" + ");
  return `${names} (${accent} ${id.includes(",") ? "blend" : gender})`.replace(/\s+\)/, ")");
}

export function settingsPrompt(opts: { message: string; voiceList: string; currentVoice: string; currentSpeed: number; cameraOn: boolean }): string {
  const { message, voiceList, currentVoice, currentSpeed, cameraOn } = opts;
  return `You turn a user's message to their voice assistant (Noah) into settings changes, if it asks for any.

Settings Noah has:
- voice: which voice Noah speaks with. Options: ${voiceList}. "default" = Noah's original voice. Current: ${currentVoice}.
- speed: speaking speed, 0.5 to 2. Current: ${currentSpeed}. Use "faster"/"slower" for relative requests, a number for exact ones, "default" to reset.
- camera: face recognition camera on (true) or off (false). Currently ${cameraOn ? "on" : "off"}.
- mic: which microphone to listen on — the words the user used to name it (e.g. "headset", "seiren"), or "default" for the system default.
- speaker: which output device Noah's voice plays on — the words naming it (e.g. "use my speakers" -> "speakers", "my headphones" -> "headphones"), or "default".
Only use "default" for mic/speaker when the user actually says default, normal, usual or system.
- interrupt: whether the user can interrupt Noah by talking while he speaks (true/false).
- interruptSensitivity: "more" (easier to interrupt) or "less" (needs louder speech).
- spokenReplies: "always" (read every reply out loud), "never" (text only), or "mic" (only after the user uses the mic).

Only fill in settings the message clearly asks to change. Questions about settings, or messages that just mention these words (e.g. "send me a voice note", "what camera do you have?", "I love your voice"), are NOT settings requests.

User message: ${JSON.stringify(message)}

Reply with JSON only, no other text. Either {"settings": false} or {"settings": true, "changes": { ...only the settings to change }}`;
}

// topic = what the earlier search was about, as recorded when it ran.
export function searchFollowupPrompt(opts: { topic: string; message: string; source?: string }): string {
  return `A voice assistant recently ${opts.source ?? "searched the web"} to answer a question. Decide whether the user's new message continues that same topic (asking more about it, about its details or sources, or referring back to it with words like "that", "it", "they"), or starts a different subject.

Earlier: ${opts.topic}
New message: ${JSON.stringify(opts.message)}

Reply with exactly one word: FOLLOWUP or NEW.`;
}

export function searchQueryPrompt(message: string): string {
  return `Extract a short, focused web search query (3-8 words, no quotes or extra punctuation) that would find the answer to this request. Reply with ONLY the query text and nothing else.\n\nRequest: "${message}"`;
}

export function compareQuestionPrompt(message: string): string {
  return `Extract just the actual question or task the user wants both models to answer, stripped of any "compare X and Y" framing. Reply with ONLY that question/task text and nothing else.\n\nRequest: "${message}"`;
}

// Decides whether a turn Noah's rules didn't already route can stay on the
// small chat model or needs the bigger one. tools = short summary of the
// connected MCP tools ("" if none); previousReply lets "yes, do it" after an
// offer to use a tool count as tool work.
// Messages containing words like "update", "change", "save" or "remember"
// used to be treated as a request for Noah to change himself on the word
// alone — including "I'm not asking you to update anything" and "I could
// just update your instructions". This asks the chat model whether the user
// actually wants that, right now, given the conversation. Checked with
// distill/modcheck.ts.
export function modificationIntentPrompt(opts: { message: string; previousReply?: string }): string {
  const { message, previousReply } = opts;
  return `You check messages sent to Noah, a voice assistant. Noah can change himself: his personality, tone, name and instructions, and the facts he remembers about the user. That only happens when the user actually asks for it.

Reply YES only if the user is asking Noah, in this message, to make such a change now: change, update, rewrite or edit his personality, behaviour, name or instructions, or remember, save or store a fact about the user.
Reply NO if the message: only talks about changes or updates (past ones, possible ones, or ones the user might make themselves); says they are NOT asking for a change; asks to see or explain Noah's instructions or how he works; asks to change, edit, save or update something else (their code, a file, a document, a picture, a 3D model, a device setting); asks whether Noah remembers something; or is anything else.

${previousReply ? `Noah's last reply: ${JSON.stringify(previousReply)}\n` : ""}User message: ${JSON.stringify(message)}

Reply with exactly one word: YES or NO.`;
}

// What a message is about, decided by the chat model instead of keyword
// lists (which missed any phrasing nobody had thought of — "who do you
// see?" never reached the camera). One word back; also replaces
// routePrompt's SMALL/BIG choice (CHAT = small model, BIG = bigger model).
// Look-ups (CAMERA, WEATHER, NEWS, SEARCH, RECALL, STATUS, HARDWARE,
// MODELS, FACES, VOICES) are decided by this alone. Actions that change
// something (FACES/VOICES actions, IMAGE, 3D) still need their keywords too — this only
// confirms them. SETTINGS/MEMORY have their own checks; they're here so
// those messages aren't forced into another label.
export const INTENT_LABELS = ["CAMERA", "FACES", "VOICES", "WEATHER", "NEWS", "SEARCH", "RESEARCH", "SONG", "RECALL", "STATUS", "HARDWARE", "MODELS", "IMAGE", "3D", "SETTINGS", "MEMORY", "CORRECTION", "BIG", "CHAT"] as const;
export type Intent = typeof INTENT_LABELS[number];

// What each label means, shared by the labelling prompt and the one that works
// out the right label after a correction.
const INTENT_LABEL_HELP = `CAMERA - who or what Noah's camera sees right now, or whether it recognises them ("who do you see?", "can you see me?", "is anyone there?", "do you recognise who's here?"). Taking a picture with it is CAMERA too ("take a picture", "what am I holding?")
FACES - Noah's list of known faces: who it knows, learning, remembering or scanning a person's face for recognition ("scan my face", "remember Sarah's face"), naming a person who just appeared, forgetting a face. Only requests and questions: talking ABOUT face recognition (praising it, explaining it, "that's why you asked me to scan my face") is CHAT
VOICES - Noah recognising people by their voice: learning or forgetting someone's voice ("learn my voice", "forget Sam's voice"), whose voices it knows, or who is speaking ("do you recognise my voice?", "who's talking?"). Only requests and questions: talking ABOUT voice recognition (praising it, explaining it, arguing that Noah has it, "that's why you asked me to talk so you could learn my voice") is CHAT
WEATHER - weather, temperature or forecast, anywhere
NEWS - today's headlines or what's in the news generally
SEARCH - needs up-to-date facts from the internet: results, scores, prices, release dates, recent events, opening times, anything that changes over time
RESEARCH - asks Noah for a full written research report on a topic, which he reads many web pages for and takes about ten minutes to write ("do a deep research report on heat pumps", "write me a detailed report about EV batteries"). Only when a report or in-depth research is asked for: a quick question about a topic is CHAT or SEARCH
SONG - asks Noah to name the song, tune or music that is playing right now, so he can listen to it ("what song is this?", "shazam this", "who sings this?"). Talking about music, or asking about a song by its name ("who wrote Yesterday?", "play some jazz"), is CHAT or SEARCH
RECALL - what was said in earlier conversations with Noah ("what did we talk about yesterday?", "what did I tell you about my job?")
STATUS - whether Noah's own services are working ("is everything up?", "why is core integrity low?")
HARDWARE - the user's PC hardware: GPU, graphics card, VRAM
MODELS - which AI models the user's PC can run, or recommending one
IMAGE - create, draw or edit a picture (not a photo from Noah's camera)
3D - 3D models, Fusion 360, meshes, changing a 3D model, 3D printing, 3D scanning
SETTINGS - change Noah's own settings: voice, speaking speed, microphone, speaker, camera on or off
MEMORY - asks Noah to remember a fact about the user, or to change his name, personality or instructions (not faces)
CORRECTION - the user says outright that Noah misunderstood them or did something they didn't ask for ("that's not what I meant", "I wasn't asking you to learn my voice, I was just explaining", "you misunderstood me", "that's not what I asked for"). It is a complaint about what Noah just did. These are NOT corrections: changing or adding to a request ("no, I meant Belfast", "make it twice as big", "no, make it blue"), a plain "no" or "no thanks" to an offer or a question, and telling Noah a fact he got wrong
BIG - anything else that needs one of Noah's tools (listed below), files, code, debugging, maths or sums, planning, or a long careful answer (including agreeing to an offer to do one of those)
CHAT - anything else: greetings, small talk, feelings, opinions, jokes, simple questions, and facts that never change (capital cities, definitions)`;
const CORRECTION_LINE = INTENT_LABEL_HELP.split("\n").find(l => l.startsWith("CORRECTION - ")) + "\n";

// lessons: past corrections most like this message, as lessonLine() text.
// noCorrection: leave CORRECTION out, to sort a message again after deciding it isn't one.
export function intentPrompt(opts: { message: string; tools: string; previousReply?: string; hasImage?: boolean; lessons?: string[]; noCorrection?: boolean }): string {
  const { message, tools, previousReply, hasImage, lessons, noCorrection } = opts;
  return `You sort messages for Noah, a voice assistant running on the user's PC. Noah has a camera with face recognition, a weather forecast, web search, a log of past conversations, image generation, 3D modelling in Fusion 360, and the tools listed below.

Pick the ONE label that fits the message best:
${noCorrection ? INTENT_LABEL_HELP.replace(CORRECTION_LINE, "") : INTENT_LABEL_HELP}

Talking about a topic is not asking for it: "the camera on my phone broke", "I'll check the weather later" and "you've changed a lot" are CHAT.
${lessons?.length ? `The user has corrected Noah on messages like these before. If the new message says the same kind of thing, label it the same way; if it is a different kind of message, ignore them:\n${lessons.join("\n")}\n` : ""}${tools ? `Noah's tools (using one = BIG): ${tools}` : "No extra tools are connected."}
${previousReply ? `Noah's last reply: ${JSON.stringify(previousReply)}\n` : ""}${hasImage ? "The user attached a photo.\n" : ""}User message: ${JSON.stringify(message)}

Reply with exactly one label from the list above.`;
}

// A second look at a message the labeller called CORRECTION, since a 4B
// over-calls it on any follow-up that starts with "no". YES or NO.
export function correctionCheckPrompt(opts: { earlier: string; reply?: string; message: string }): string {
  const { earlier, reply, message } = opts;
  return `Noah is a voice assistant. The user sent a message, Noah replied, and the user then sent a new message.

The user's earlier message: ${JSON.stringify(earlier)}
${reply ? `Noah's reply: ${JSON.stringify(reply)}\n` : ""}The user's new message: ${JSON.stringify(message)}

Is the new message a complaint that Noah misunderstood the earlier message, or did something the user didn't ask for? Answer NO if it only changes or adds to the request ("no, I meant Belfast", "make it bigger", "no, make it blue"), if it is a plain "no" or "no thanks" to an offer or a question, or if it points out a wrong fact.

Reply with exactly one word: YES or NO.`;
}

// The user has just corrected Noah ("that's not what I meant"): which label
// should the EARLIER message have had? One label back (never CORRECTION).
export function lessonPrompt(opts: { earlier: string; label: string; reply?: string; correction: string }): string {
  const { earlier, label, reply, correction } = opts;
  return `Noah is a voice assistant on the user's PC. He sorts every message the user sends into one label. He sorted an earlier message wrongly and the user has just told him so. Work out which label the EARLIER message should have had.

Labels:
${INTENT_LABEL_HELP.replace(CORRECTION_LINE, "")}

Earlier message: ${JSON.stringify(earlier)}
Noah labelled it: ${label}
${reply ? `Noah's reply to it: ${JSON.stringify(reply)}\n` : ""}The user's correction: ${JSON.stringify(correction)}

Reply with exactly one label from the list above: the one the earlier message should have had.`;
}

// Noah offered (or claimed) to make a picture or 3D model in a chat reply;
// what of? "a Spider-Man bust" -> rewritten as "make a 3D model of a
// Spider-Man bust" so a "yes" runs the real pipeline. NONE if unclear.
export function generationSubjectPrompt(kind: "3D" | "IMAGE", conversation: string, reply: string): string {
  return `In this conversation, Noah (an assistant) has just offered to make ${kind === "3D" ? "a 3D model" : "a picture"}. What should it be of? Reply with only a short description of the subject, the way the user would say it — like "a Spider-Man bust" or "a fox in the snow" — and nothing else. If it isn't clear, reply NONE.

${conversation}
Noah: ${JSON.stringify(reply)}`;
}

// The label in a reply ("3D", "WEATHER."), or null if there isn't one.
export function parseIntent(raw: string): Intent | null {
  const m = raw.toUpperCase().match(new RegExp(`\\b(${INTENT_LABELS.join("|")})\\b`));
  return m ? m[1] as Intent : null;
}

// The subject of a question about past talk, as a short phrase, for searching
// by meaning ("what did I tell you about my job?" -> "my job").
export function recallSubjectPrompt(message: string): string {
  return `The user is asking what was said in earlier conversations. Reply with only the subject they are asking about, as a short phrase, without the question around it and without dates. If there is no particular subject, reply NONE.

"what did I tell you about my job last week?" -> my job
"did I mention Amy's visit before?" -> Amy visiting
"do you remember where we said we'd go on holiday?" -> where to go on holiday
"what did we talk about yesterday?" -> NONE

User message: ${JSON.stringify(message)}
Subject:`;
}

// Searching by meaning returns the nearest conversations even when none is
// about the subject, so the chat model reads them and says which ones are.
export function recallFilterPrompt(subject: string, excerpts: string[]): string {
  return `Which of these old conversation excerpts are about: ${JSON.stringify(subject)}?

${excerpts.map((e, i) => `[${i + 1}] ${e}`).join("\n\n")}

Count an excerpt only if the user or Noah actually talks about that subject in it, even in different words. Reply with the numbers of those excerpts separated by commas, or NONE if not one of them is about it. Reply with nothing else.`;
}

// "Did I mention Amy's visit before?" -> "Amy": the one word to look for in
// old conversations. Matched as plain text, so one specific word (a name
// or a noun, singular) finds far more than a whole phrase would.
export function recallTopicPrompt(message: string): string {
  return `The user is asking what was said in earlier conversations. Give the ONE most specific word to search the old conversations for: a name or a noun, singular, no dates or time words. If the question is about everything that was said (no particular subject), reply NONE.

"what did I tell you about my job last week?" -> job
"did I mention Amy's visit before?" -> Amy
"have we ever talked about pineapples?" -> pineapple
"what did we talk about yesterday?" -> NONE

User message: ${JSON.stringify(message)}
Reply with just the word, or NONE.`;
}

export function routePrompt(opts: { message: string; tools: string; previousReply?: string }): string {
  const { message, tools, previousReply } = opts;
  return `You route messages for a voice assistant. A small, fast model handles everyday chat; a bigger model handles anything that needs tools or careful thinking.

Reply BIG if the message: asks to read, write, list, find or change files, or anything else only the tools below can do (including agreeing to an offer to do that); asks for code, debugging or other technical work; or needs multi-step reasoning, maths, planning or a long, careful answer.
Reply SMALL for: greetings, small talk, feelings, opinions, jokes, simple questions and quick facts, and short replies in a casual chat.

${tools ? `Tools the assistant has: ${tools}` : "The assistant has no extra tools connected."}
${previousReply ? `The assistant's last reply: ${JSON.stringify(previousReply)}\n` : ""}User message: ${JSON.stringify(message)}

Reply with exactly one word: SMALL or BIG.`;
}

// ---------- Does a reply claim to be doing something? ----------

export const CLAIM_LABELS = ["SEARCH", "MAKE", "SAVE", "CHANGE", "DO", "NONE"] as const;

// The sentences of Noah's reply that might say he is doing something, and what the user had asked.
// Noah's chat reply is only text, so whether the thing really happened is for the code to decide;
// this only says what the sentences claim. One word back.
export function claimPrompt(opts: { message: string; sentences: string[] }): string {
  return `Noah is a voice assistant. These sentences are from Noah's reply to the user. Does Noah say HE is doing something, is about to do it, or has done it, as opposed to just talking?

Pick ONE label:
SEARCH - says he is searching, is about to search, or has searched the web or looked something up online
MAKE - says he is making, generating, building or starting a picture, a 3D model or a mesh, or has made one
SAVE - says he has saved, noted, stored or will remember a fact or note
CHANGE - says he has changed, set, switched, updated, edited or written a setting, a file, a document or his own instructions
DO - says he is running, sending, printing, opening, installing, testing or otherwise doing some other task, has done it, or is "working on it" or asks for a moment while he does
NONE - anything else: facts, answers, explanations, opinions, saying what he can do, saying he can't or hasn't done something, offers and questions ("want me to...?"), steps for the USER to take, and things he will do only AFTER the user says or does something first ("tell me which and I'll start")

Only Noah doing or having done it counts. Describing how something works, or what the user could do, is NONE.

"On it, looking up the closing time now." -> SEARCH
"Sure thing, I'm drawing that sketch for you." -> MAKE
"Understood, I've written that down for next time." -> SAVE
"Done, I've lowered the brightness." -> CHANGE
"Give me a second while I send it over." -> DO
"The search tool can find recent prices." -> NONE
"I'm doing well, thanks." -> NONE
"You can switch the camera off in the settings." -> NONE
"Say the word and I'll look up the schedule." -> NONE

User message: ${JSON.stringify(opts.message)}
Sentences from Noah's reply:
${opts.sentences.map(s => `- ${JSON.stringify(s)}`).join("\n")}

Reply with exactly one label from the list above.`;
}

export function parseClaim(raw: string): typeof CLAIM_LABELS[number] | null {
  const m = raw.toUpperCase().match(new RegExp(`\\b(${CLAIM_LABELS.join("|")})\\b`));
  return m ? m[1] as typeof CLAIM_LABELS[number] : null;
}
