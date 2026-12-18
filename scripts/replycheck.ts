// Checks on what the chat model says: agent mode knowledge, stray offers, repeated replies.
// No Noah or Ollama needed:
//   npx tsx scripts/replycheck.ts
import { agentModeNote, dropStrayGenerationOffer, repeatsPrevious, lastAssistantLine, notAgainNote } from "../chatReplies";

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

console.log(failed ? `${failed} reply checks failed` : "all reply checks passed");
process.exit(failed ? 1 : 0);
