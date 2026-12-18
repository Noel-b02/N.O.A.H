// Checks on what the chat model says: agent mode knowledge, stray offers, repeated replies.
// No Noah or Ollama needed:
//   npx tsx scripts/replycheck.ts
import { agentModeNote, dropStrayGenerationOffer, repeatsPrevious, lastAssistantLine, notAgainNote,
  isSearchPromise, withoutSearchPromises, searchFallbackReply, isSearchProgressQuestion, searchProgressReply,
  claimSentences, mayClaimAction, claimBacked, withoutFalseClaim } from "../chatReplies";
import { parseClaim, claimPrompt } from "../backgroundPrompts";

let failed = 0;
function eq(name: string, got: unknown, want: unknown) {
  if (JSON.stringify(got) !== JSON.stringify(want)) { failed++; console.log(`FAIL  ${name}\n   want: ${JSON.stringify(want)}\n   got:  ${JSON.stringify(got)}`); }
}

// Agent mode
const FOLDER = "C:/x/mcp-test-dir";
eq("agent: asked about it", agentModeNote("Noah, I want to test your agent mode. Do you have any recommendations for a prompt?", FOLDER).includes("AGENT MODE panel"), true);
eq("agent: follow-up that names it", agentModeNote("Now this is for agent mode, know what, like surely we can do something more than just text prompts.", FOLDER) !== "", true);
eq("agent: names the folder", agentModeNote("agent mode ideas?", FOLDER).includes(FOLDER), true);
eq("agent: no file tools", agentModeNote("agent mode ideas?", null).includes("no file tools are connected"), true);
eq("agent: not mentioned", agentModeNote("make it 330 millimeters long", FOLDER), "");
eq("agent: the word agent alone", agentModeNote("I talked to a travel agent", FOLDER), "");

// Stray offers
const REFUSAL = `I can't reshape that curved surface into a perfect circle; I can only resize, cut, split, flip, rotate, repair, simplify, print or send it to Fusion. Tell me which side should match the card's length if you want to adjust dimensions, or say "repair it" if there are errors. Want me to make a 3D model of that new GPU setup?`;
const CLEAN = `I can't reshape that curved surface into a perfect circle; I can only resize, cut, split, flip, rotate, repair, simplify, print or send it to Fusion. Tell me which side should match the card's length if you want to adjust dimensions, or say "repair it" if there are errors.`;
eq("offer: seen live", dropStrayGenerationOffer(REFUSAL, "Can you make the oval into a fresh circle on the model?"), CLEAN);
eq("offer: seen live (first time)", dropStrayGenerationOffer(REFUSAL, "Let's make the curved surface here a circle and not an oval."), CLEAN);
eq("offer: a picture", dropStrayGenerationOffer("It's about 56 mm tall. Would you like me to generate a picture of it?", "how tall is it"), "It's about 56 mm tall.");
eq("offer: asked for one", dropStrayGenerationOffer(REFUSAL, "make me a 3D model of a fox"), null);
eq("offer: asked for a picture of", dropStrayGenerationOffer("Sure. Want me to generate an image of it?", "can I see a picture of it"), null);
eq("offer: no offer", dropStrayGenerationOffer(CLEAN, "make it round"), null);
eq("offer: an edit offer is left to replaceEditOffer", dropStrayGenerationOffer("Want me to do that now?", "make it round"), null);
eq("offer: the whole reply is the offer", dropStrayGenerationOffer("Want me to make a 3D model of that?", "what is that"), null);
eq("offer: statement kept", dropStrayGenerationOffer("I can make a 3D model of it if you like.", "what is that"), null);

// Repeats
const CAMERA = "You're right, I apologize for repeating similar ideas. Let's try something completely different and more specific:\n\nHow about generating a 3D model of a vintage camera? That's a unique object with interesting details that would make for an engaging project.";
eq("repeat: identical (seen live)", repeatsPrevious(CAMERA, CAMERA), true);
eq("repeat: a few words changed", repeatsPrevious(CAMERA.replace("You're right", "You're absolutely right").replace("engaging", "fun"), CAMERA), true);
eq("repeat: different", repeatsPrevious("Try asking it to search the web for the size of the card and save it to a note.", CAMERA), false);
eq("repeat: short replies are fine", repeatsPrevious("Got it. What's next?", "Got it. What's next?"), false);
eq("repeat: nothing before", repeatsPrevious(CAMERA, null), false);
eq("repeat: same topic, new answer", repeatsPrevious("A vintage camera has a lens, a shutter and a viewfinder, so it needs about five separate parts.", CAMERA), false);

eq("last line: finds it", lastAssistantLine(["User: hi", "Assistant: hello there", "User: and?"]), "hello there");
eq("last line: none", lastAssistantLine(["User: hi"]), null);
eq("note: carries the old reply", notAgainNote("abc").includes('"abc"'), true);

// Promised searches (all seen live)
eq("promise: bare present tense", isSearchPromise('Searching for "Noel Bothwell SDET Belfast" now.'), true);
eq("promise: with a second sentence", isSearchPromise('Searching for "Noel Bothwell SDET Belfast" now. I\'ll check if any new professional details or records come up with that specific query.'), true);
eq("promise: misspelt query", isSearchPromise('Searching for "Noel Botwell" in Belfast now. I\'ll check if anything comes up.'), true);
eq("promise: after another sentence", isSearchPromise("Got it. Looking up the opening hours for you now."), true);
eq("promise: a real answer", isSearchPromise("The results didn't give a clear biography of a Noel Bothwell, just Lord Bothwell and a Dr John Bothwell."), false);
eq("promise: talking about searching", isSearchPromise("I searched for that earlier, but the results were thin."), false);
eq("promise: searching in a sentence", isSearchPromise("Searching the web is something I can do if you ask."), false);
eq("history: promise lines dropped", withoutSearchPromises(["User: look it up", 'Assistant: Searching for "x" now.', "User: and?", "Assistant: Here is what I found about x and why it matters to you."]),
  ["User: look it up", "User: and?", "Assistant: Here is what I found about x and why it matters to you."]);
eq("history: channel tag", withoutSearchPromises(['Assistant (Telegram): Searching for "x" now.']), []);
eq("history: a long answer that starts that way is kept", withoutSearchPromises(["Assistant: Searching for it now. " + "x".repeat(400)]).length, 1);
eq("fallback: with results", searchFallbackReply("fox", [{ title: "Fox facts", url: "http://a" }]), 'I searched for "fox" but the results didn\'t clearly answer it. The closest match was "Fox facts" (http://a).');
eq("fallback: empty", searchFallbackReply("fox", []).includes("came back empty"), true);

// "How is the search going?"
eq("progress: seen live", isSearchProgressQuestion("How is the search coming along?"), true);
eq("progress: how's", isSearchProgressQuestion("how's the search going"), true);
eq("progress: done yet", isSearchProgressQuestion("Is the search done yet?"), true);
eq("progress: any results", isSearchProgressQuestion("any results yet?"), true);
eq("progress: search engine is not it", isSearchProgressQuestion("how is the search engine set up?"), false);
eq("progress: a new search", isSearchProgressQuestion("search for the weather in Belfast"), false);
eq("progress: unrelated", isSearchProgressQuestion("how is the weather"), false);
eq("progress reply: after a promise", searchProgressReply('Searching for "x" now.').startsWith("Sorry, I said I was searching but no search actually ran."), true);
eq("progress reply: otherwise", searchProgressReply("Hello there.").startsWith("I'm not searching for anything right now"), true);

// The claim check: which sentences go to the judge
eq("claims: bare promise", mayClaimAction("Searching for the opening hours now."), true);
eq("claims: I've noted", mayClaimAction("Understood, Noel. I've noted that your mother's name is Samantha."), true);
eq("claims: I'll update", mayClaimAction("Understood! I'll update personality.txt to include instructions."), true);
eq("claims: let me look that up", mayClaimAction("Let me look that up for you."), true);
eq("claims: lead-in then -ing", mayClaimAction("Sure, printing it now."), true);
eq("claims: a moment", mayClaimAction("Give me a moment while I sort that."), true);
eq("claims: a plain answer", mayClaimAction("It's 8 degrees in Belfast with light rain."), false);
eq("claims: an offer is a question", mayClaimAction("Want me to search for that?"), false);
eq("claims: only the claim sentences", claimSentences("The museum opens at ten. Searching for the closing time now. It has a cafe."), ["Searching for the closing time now."]);
eq("claims: parse", parseClaim("SEARCH."), "SEARCH");
eq("claims: parse none", parseClaim("none"), "NONE");
eq("claims: parse junk", parseClaim("I think maybe"), null);
eq("claims: prompt has the sentences", claimPrompt({ message: "hi", sentences: ["Searching now."] }).includes('- "Searching now."'), true);
const none = { search: false, tool: false, data: false };
eq("backed: nothing is always fine", claimBacked("NONE", none), true);
eq("backed: search needs a search", claimBacked("SEARCH", none), false);
eq("backed: search that ran", claimBacked("SEARCH", { ...none, search: true }), true);
eq("backed: search from fetched data", claimBacked("SEARCH", { ...none, data: true }), true);
eq("backed: a picture never", claimBacked("MAKE", { search: true, tool: true, data: true }), false);
eq("backed: a note never", claimBacked("SAVE", { search: true, tool: true, data: true }), false);
eq("backed: a change needs a tool", claimBacked("CHANGE", { ...none, data: true }), false);
eq("backed: a change with a tool", claimBacked("CHANGE", { ...none, tool: true }), true);
eq("backed: something done from data", claimBacked("DO", { ...none, data: true }), true);
eq("false claim: all of it", withoutFalseClaim("I've noted that your mother's name is Samantha.", "SAVE"), 'I haven\'t saved that. Say "remember that ..." and I\'ll store it.');
eq("false claim: keeps the real part", withoutFalseClaim("Your router is the one in the hall cupboard, by the meter. Searching for the manual now.", "SEARCH"),
  "Your router is the one in the hall cupboard, by the meter.\n\nI haven't searched for that. Ask me to look it up and I'll search the web.");
eq("false claim: nothing to change", withoutFalseClaim("Hello there, how are you today?", "NONE"), "Hello there, how are you today?");

console.log(failed ? `${failed} reply checks failed` : "all reply checks passed");
process.exit(failed ? 1 : 0);
