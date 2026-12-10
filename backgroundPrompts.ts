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
export function searchFollowupPrompt(opts: { topic: string; message: string }): string {
  return `A voice assistant recently searched the web to answer a question. Decide whether the user's new message continues that same topic (asking more about it, about its details or sources, or referring back to it with words like "that", "it", "they"), or starts a different subject.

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

export function routePrompt(opts: { message: string; tools: string; previousReply?: string }): string {
  const { message, tools, previousReply } = opts;
  return `You route messages for a voice assistant. A small, fast model handles everyday chat; a bigger model handles anything that needs tools or careful thinking.

Reply BIG if the message: asks to read, write, list, find or change files, or anything else only the tools below can do (including agreeing to an offer to do that); asks for code, debugging or other technical work; or needs multi-step reasoning, maths, planning or a long, careful answer.
Reply SMALL for: greetings, small talk, feelings, opinions, jokes, simple questions and quick facts, and short replies in a casual chat.

${tools ? `Tools the assistant has: ${tools}` : "The assistant has no extra tools connected."}
${previousReply ? `The assistant's last reply: ${JSON.stringify(previousReply)}\n` : ""}User message: ${JSON.stringify(message)}

Reply with exactly one word: SMALL or BIG.`;
}
