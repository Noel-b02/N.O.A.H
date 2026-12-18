// Small checks on what the general chat model says, kept apart from server.ts so they can be
// tested without a running Noah (see scripts/replycheck.ts).

// ---------- 1. Agent mode, which chat knows nothing about ----------

// Agent mode is a panel in the web page, not something chat starts. Asked about it, the chat model
// made prompts up (comparing models, 3D cities) and repeated them. Only given when it's mentioned,
// so it doesn't weigh down every other turn.
export const AGENT_MODE_MENTION = /\bagent(?:ic)?\s+mode\b|\bagent\s+panel\b/i;

export function agentModeNote(message: string, filesFolder: string | null): string {
  if (!AGENT_MODE_MENTION.test(message)) return "";
  const files = filesFolder
    ? `and file tools that read, write, edit, move and copy files, but only inside the folder "${filesFolder}"`
    : `but no file tools are connected right now`;
  return `Agent mode is a panel in the web page (the AGENT MODE panel), not something you start from chat. The user types a goal there, presses a button to see a rough plan, then runs it, and from then on it works by itself for up to 8 steps with web search ${files}, using the qwen3.5:9b model. Nothing can be asked or changed while a run is going, and it can't be stopped, so the goal has to be complete. It can't see the screen, open apps, make 3D models or pictures, or touch the model editor. If the user asks what to try, suggest goals that use those tools and fit in 8 steps, for example: "Search the web for the dimensions of an MSI RTX 3060 Ti Gaming X Trio and save them in a note called gpu-size.txt", or "Read notes.txt, search the web for anything it mentions that's out of date, and write a corrected copy". Never suggest comparing models (that's a different feature, not agent mode), 3D models or pictures. If they say your suggestions repeat, give goals of a different kind (files, or research that ends in a saved note), not the same list again.\n\n`;
}

// ---------- 2. Offers to make something unasked, after a refusal ----------

// "I can't reshape that into a circle... Want me to make a 3D model of that new GPU setup?" - the
// closing offer came from an earlier part of the chat, not from this message. Said on a refusal it
// reads as a suggestion, and a "yes" would start a model nobody wanted. A question that offers a
// picture or 3D model is dropped, unless the user was asking for one.
const OFFER_OPENING = /^(?:and\s+|so\s+|or\s+)?(?:want me to|would you like me to|do you want me to|shall i|should i|i can also|i could also)\b/i;
const OFFERED_NEW_THING = /\b(?:3d (?:models?|prints?|meshes|mesh|versions?)|meshes|mesh|images?|pictures?|drawings?|illustrations?)\b/i;
const ASKED_FOR_NEW_THING = /\b(?:3d (?:model|print) of|(?:make|generate|create|draw|render|build)\s+(?:me\s+)?(?:a|an|some)\b|(?:picture|image|photo|drawing|illustration) of)\b/i;

export function dropStrayGenerationOffer(reply: string, message: string): string | null {
  if (ASKED_FOR_NEW_THING.test(message)) return null;
  const parts = reply.trim().split(/(?<=[.!?])\s+/);
  const kept = parts.filter(p => !(/\?\s*$/.test(p) && OFFER_OPENING.test(p) && OFFERED_NEW_THING.test(p)));
  if (kept.length === parts.length || kept.length === 0) return null;
  return kept.join(" ");
}

// ---------- 3. Saying the same thing again ----------

const words = (s: string) => s.toLowerCase().replace(/[^a-z0-9\s]/g, " ").split(/\s+/).filter(Boolean);

// The 4B, told "that's the same suggestion", gave the same reply three times running. True when a
// reply is the previous one again, or nearly (a few words changed).
export function repeatsPrevious(reply: string, previous: string | null | undefined): boolean {
  if (!previous) return false;
  const a = words(reply), b = words(previous);
  if (a.length < 8 || b.length < 8) return false;
  const setA = new Set(a), setB = new Set(b);
  let both = 0;
  for (const w of setA) if (setB.has(w)) both++;
  return both / (setA.size + setB.size - both) >= 0.8;
}

export function lastAssistantLine(history: string[]): string | null {
  for (let i = history.length - 1; i >= 0; i--) {
    if (history[i].startsWith("Assistant: ")) return history[i].slice("Assistant: ".length);
  }
  return null;
}

// Added to the prompt for the one retry.
export function notAgainNote(previous: string): string {
  return `\n\n(Your last reply was this, and the user has noticed you are repeating yourself:\n"${previous.slice(0, 600)}"\nDo not say it again, in any wording, and do not reuse its examples or suggestions. Answer with something genuinely different, or if you have nothing new, say so plainly in one sentence and ask what they would like.)`;
}

export const NOTHING_NEW_REPLY = "I'm going round in circles, so rather than say the same thing again: I don't have anything new on that. Tell me more about what you're after and I'll start from there.";

// ---------- 4. Saying "Searching for X now" and not searching ----------

// The safety net for a promised search only knew phrasings like "let me search" or "I'll look it
// up". Seen live: 'Searching for "Noel Bothwell SDET Belfast" now.' - a bare present-tense promise
// that slipped past it, four turns running, with no search behind it.
const SEARCH_PROMISE = /(?:^|[.!?]\s+)(?:searching|looking\s+(?:up|for|into)|checking\s+(?:online|the\s+web)|running\s+(?:a\s+)?(?:(?:web|quick|deep)\s+)?search|doing\s+(?:a\s+)?(?:(?:web|quick|deep)\s+)?search)\b[^.!?\n]{0,140}?\b(?:now|right away|shortly|for you|in a moment)\b/i;

export function isSearchPromise(reply: string): boolean {
  return SEARCH_PROMISE.test(reply.trim());
}

// Those empty promises, left in the chat history, are what the model copies next time (even with
// the real results in the prompt, it answered "Searching... now" again). The history it is shown
// leaves them out; the saved conversation keeps them.
export function withoutSearchPromises(history: string[]): string[] {
  return history.filter(line => {
    const m = line.match(/^Assistant[^:]*:\s*([\s\S]*)$/);
    return !(m && m[1].length < 300 && isSearchPromise(m[1]));
  });
}

export const ALREADY_SEARCHED_NOTE = `\n\n(The web search for this has already been done and its results are shown above. Do not say you are searching or about to search. Answer from those results, or say honestly that they don't answer it.)`;

// What to say when the search it promised can't be summarised, built from what the search found.
export function searchFallbackReply(query: string, results: { title: string; url: string }[]): string {
  return results.length > 0
    ? `I searched for "${query}" but the results didn't clearly answer it. The closest match was "${results[0].title}" (${results[0].url}).`
    : `I searched for "${query}" but couldn't find anything: the search came back empty.`;
}

// ---------- 5. "How is the search coming along?" ----------

// A search is finished before Noah replies, so there is never one in progress to ask about. The
// labeller took this as a question about Noah's services and he answered "Search is online and
// ready", which says nothing about the search the user was waiting on.
const SEARCH_PROGRESS = /\b(?:how(?:'s|\s+is)\s+(?:the|that|your)\s+(?:search|look-?\s?up)(?!\s+engine)|(?:is|has)\s+(?:the|that|your)\s+(?:search|look-?\s?up)\s+(?:done|finished|complete|ready)|(?:any|got\s+any|found\s+any)\s+(?:results|luck)(?:\s+yet)?|(?:search|look-?\s?up)\s+(?:coming\s+along|progress))/i;

export function isSearchProgressQuestion(message: string): boolean {
  return SEARCH_PROGRESS.test(message);
}

export function searchProgressReply(previousReply: string | null | undefined): string {
  const how = `Tell me what to look up, for example "search for the opening hours of the Ulster Museum", and I'll do it now.`;
  return previousReply && isSearchPromise(previousReply)
    ? `Sorry, I said I was searching but no search actually ran. ${how}`
    : `I'm not searching for anything right now: a search finishes before I reply. ${how}`;
}

// ---------- 6. One check for any claim of doing something ----------

// Noah's chat reply is only text. A search, a picture, a changed setting, a saved note happen
// because Noah's own code does them, never because the reply says so. A small model will write
// "Searching now" or "I've noted that" whether or not anything ran, and each wording we patched
// was followed by a new one. This is the general check: find the sentences that talk about doing
// something, have the 4B say what kind of thing they claim, and compare with what really ran.

export type ClaimKind = "NONE" | "SEARCH" | "MAKE" | "SAVE" | "CHANGE" | "DO";

// What really happened while this reply was being worked out.
export type Ran = { search: boolean; tool: boolean; data: boolean };

const ACTION_VERBS = String.raw`(?:search\w*|look\w*\s+(?:up|into|for)|check\w*|generat\w+|creat\w+|mak\w+|build\w*|built|render\w*|draw\w*|start\w*|kick\w*\s+off|run\w*|ran|sen[dt]\w*|print\w*|email\w*|messag\w*|upload\w*|download\w*|open\w*|launch\w*|delet\w+|remov\w+|install\w*|turn\w*|switch\w*|set|chang\w+|updat\w+|enabl\w+|disabl\w+|increas\w+|decreas\w+|lower\w*|rais\w+|mut\w+|adjust\w*|sav\w+|stor\w+|not(?:ed|ing)|remember\w*|memori[sz]\w+|learn\w*|add\w*|writ\w+|wrote|edit\w*|mov\w+|copi\w+|renam\w+|fix\w*|deploy\w*|schedul\w+|book\w*|order\w*|test\w*|benchmark\w*|load\w*|process\w*|work\w*\s+on|pull\w*\s+up|fetch\w*|grab\w*|gather\w*|compil\w+|execut\w+)`;
const CLAIM_HINT = new RegExp(String.raw`\b(?:i'?ve|i have|i just|i went ahead and|i'?ll|i will|i'?m|i am|let me|going to|now|just|already)\s+(?:(?:now|just|already|going to|currently|quickly|go ahead and|go and)\s+)*${ACTION_VERBS}\b`, "i");
// A sentence that opens with the action itself ("Uploading the file.", "Sure, printing it.", "Noted.").
const LEAD_IN = String.raw`(?:(?:sure|ok|okay|right|great|alright|yes|of course|understood|got it)[,!.]?\s+)?`;
const OPENING_ACTION = String.raw`(?:searching|looking|checking|running|generating|creating|making|building|saving|updating|sending|working|processing|starting|opening|loading|uploading|downloading|printing|pulling|fetching|grabbing|gathering|installing|deleting|removing|launching|adding|writing|renaming|scheduling|emailing|messaging|testing|benchmarking|compiling|executing|drawing|rendering|setting|turning|switching|changing|fixing|moving|copying|editing|enabling|disabling|noted|done|saved|updated|sorted|on it)`;
const CLAIM_START = new RegExp(String.raw`(?:^|[.!?]\s+)${LEAD_IN}${OPENING_ACTION}\b`, "i");
// "Printing it now." / "Pulling up the prices for you." - any -ing opener that says it's happening now.
const CLAIM_PROGRESSIVE = /(?:^|[.!?]\s+)(?:(?:sure|ok|okay|right|great|alright|yes|of course|understood|got it)[,!.]?\s+)?[A-Za-z]+ing\b[^.!?\n]{0,100}\b(?:now|right now|right away|for you|in a moment|shortly)\b/i;
// "Let me look that up."
const CLAIM_LET_ME = /\blet me\s+(?:just\s+|quickly\s+|go\s+)?(?:look|check|search|find|pull|get|grab|fetch|run|try|do|make|set|open|send|print|write|save|update|work)\b/i;
const CLAIM_FILLER = /\b(?:working on it|give me a (?:moment|second|minute)|one moment|hang on|bear with me|just a (?:moment|second)|i'?ll let you know when)\b/i;

const sentencesOf = (reply: string) => reply.trim().split(/(?<=[.!?])\s+|\n+/).map(s => s.trim()).filter(Boolean);
const talksOfDoing = (s: string) => !/\?\s*$/.test(s) && (CLAIM_HINT.test(s) || CLAIM_START.test(s) || CLAIM_PROGRESSIVE.test(s) || CLAIM_LET_ME.test(s) || CLAIM_FILLER.test(s));

// The sentences that might claim an action. Only these go to the 4B: it is cheaper and it keeps
// it from being distracted by the rest of a long answer. Questions are offers, not claims.
export function claimSentences(reply: string): string[] {
  return sentencesOf(reply).filter(talksOfDoing);
}

export function mayClaimAction(reply: string): boolean {
  return claimSentences(reply).length > 0;
}

// Whether what really ran covers a claim of that kind. Pictures and 3D models and saved notes
// never happen inside a chat reply (their own routes return before it), so those are never backed.
export function claimBacked(kind: ClaimKind, ran: Ran): boolean {
  switch (kind) {
    case "NONE": return true;
    // Weather, news and past-chat answers come from data fetched for this turn, which is real too.
    case "SEARCH": return ran.search || ran.data;
    case "CHANGE": return ran.tool;
    case "DO": return ran.tool || ran.data || ran.search;
    default: return false;
  }
}

const HONEST: Record<Exclude<ClaimKind, "NONE">, string> = {
  SEARCH: `I haven't searched for that. Ask me to look it up and I'll search the web.`,
  MAKE: `I haven't started anything. Tell me what you'd like, for example "make a 3D model of a fox" or "generate a picture of a fox", and I'll make it.`,
  SAVE: `I haven't saved that. Say "remember that ..." and I'll store it.`,
  CHANGE: `I haven't changed anything, and that isn't something I can do from here. Tell me what you're trying to get done and I'll suggest another way.`,
  DO: `I haven't done that, and it isn't something I can do from here. Tell me what you're trying to get done and I'll suggest another way.`,
};

// The reply without its false sentences, plus a plain line saying nothing was done. If the claim
// was all there was, only the plain line.
export function withoutFalseClaim(reply: string, kind: ClaimKind): string {
  if (kind === "NONE") return reply;
  const kept = sentencesOf(reply).filter(s => !talksOfDoing(s)).join(" ").trim();
  return kept.length >= 20 ? `${kept}\n\n${HONEST[kind]}` : HONEST[kind];
}
