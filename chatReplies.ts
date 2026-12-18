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
