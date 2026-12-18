// Checks how messages about a model are read. No Noah, Ollama or Python needed:
//   npx tsx scripts/modelcheck.ts
import {
  answerToHoleSize, HOLE_QUESTION, answerToAddSize, answerToRoundSize, ADD_QUESTION, ROUND_QUESTION,
  fitTargetOf, checkSizeAnswer, parseModelCommand, nextCopyName, safeModelName,
  modelWords, swapReferentForIt, cleanLook, isBodyTarget, replaceEditOffer, answerToWhichHalf, WHICH_HALF_QUESTION,
  pointedAtPart, pointsAtAPart, opsForSelection, readPickWording } from "../modelEdit";

let failed = 0;
function expect(message: string, want: string | null, copy?: boolean | null) {
  const c = parseModelCommand(message);
  const got = c === null ? null : c.kind === "edit"
    ? c.ops.map(o => `${o.name}:${Object.entries(o.params).map(([k, v]) => `${k}=${typeof v === "number" ? Number(v.toFixed(3)) : v}`).join(",")}`).join(" + ") + (c.unclear.length ? ` !unclear[${c.unclear.join("|")}]` : "")
    : c.kind + (c.format ? `:${c.format}` : "");
  const copyGot = c?.copy;
  const ok = got === want && (copy === undefined || copyGot === copy);
  if (!ok) { failed++; console.log(`FAIL  "${message}"\n   want: ${want}${copy !== undefined ? ` copy=${copy}` : ""}\n   got:  ${got} copy=${copyGot}`); }
}

// Size along one direction
expect("make it 10mm taller", "scale-axis:axis=z,mode=add,value=10");
expect("Make it 2cm shorter", "scale-axis:axis=z,mode=add,value=-20");
expect("make the model 20% wider", "scale-axis:axis=x,mode=percent,value=20");
expect("make it 5 mm deeper", "scale-axis:axis=y,mode=add,value=5");
expect("make it 3 inches longer", "scale-axis:axis=long,mode=add,value=76.2");
expect("make the width 60mm", "scale-axis:axis=x,mode=set,value=60");
expect("set the height to 2cm", "scale-axis:axis=z,mode=set,value=20");
expect("scale the length of it to 120", "scale-axis:axis=long,mode=set,value=120");
expect("make it 60mm wide", "scale-axis:axis=x,mode=set,value=60");
expect("make it half as tall", "scale-axis:axis=z,mode=percent,value=-50");
expect("make it twice as wide", "scale-axis:axis=x,mode=percent,value=100");
expect("make it 10mm taller and 5mm wider", "scale-axis:axis=z,mode=add,value=10 + scale-axis:axis=x,mode=add,value=5");
// Whole-model size
expect("make it 5cm", "scale-largest:mm=50");
expect("scale it to 80mm", "scale-largest:mm=80");
expect("make it twice as big", "scale-factor:factor=2");
expect("make it 1.5x bigger", "scale-factor:factor=1.5");
expect("make it a bit smaller", "scale-factor:factor=0.8");
expect("shrink it by 20%", "scale-factor:factor=0.8");
// Cutting
expect("split it in half", "split:axis=z,fraction=0.5");
expect("cut it in half", "ask");
expect("cut it in two", "ask");
expect("slice the model in half", "ask");
expect("cut it in half and lay the halves flat", "split:axis=z,fraction=0.5");
expect("keep the top half", "cut:axis=z,keep=above,fraction=0.5");
expect("split the model in half vertically", "split:axis=x,fraction=0.5");
expect("remove the top 10mm", "cut:axis=z,keep=below,distance=10,from=max");
expect("cut off the bottom half", "cut:axis=z,keep=above,fraction=0.5");
expect("remove the top third", "cut:axis=z,keep=below,fraction=0.667");
expect("keep the bottom 20mm", "cut:axis=z,keep=below,distance=20,from=min");
expect("keep the top half", "cut:axis=z,keep=above,fraction=0.5");
expect("chop off the left 15mm", "cut:axis=x,keep=above,distance=15,from=min");
expect("remove the back 1 cm", "cut:axis=y,keep=below,distance=10,from=max");
expect("flatten the bottom", "flatten-bottom:");
// Placement and orientation
expect("put it on the bed", "bed:");
expect("centre it", "bed:");
expect("flip it upside down", "rotate:axis=x,degrees=180");
expect("rotate it 90 degrees on x", "rotate:axis=x,degrees=90");
expect("turn it 45 degrees left", "rotate:axis=z,degrees=45");
expect("rotate it 30 degrees right", "rotate:axis=z,degrees=-30");
expect("mirror it", "mirror:axis=x");
expect("mirror it front to back", "mirror:axis=y");
// Fixing
expect("repair it", "repair:");
expect("fill the holes", "repair:");
expect("make it watertight", "repair:");
expect("rebuild it as a solid", "rebuild:");
expect("simplify it", "simplify:percent=50");
expect("simplify the model by 70%", "simplify:percent=30");
expect("reduce the polygon count to 25%", "simplify:percent=25");
// Several things, and the copy/edit-directly wording
expect("make it 10mm taller, then split it in half", "scale-axis:axis=z,mode=add,value=10 + split:axis=z,fraction=0.5");
expect("make it 10mm taller as a copy", "scale-axis:axis=z,mode=add,value=10", true);
expect("remove the top half but keep the original", "cut:axis=z,keep=below,fraction=0.5", true);
expect("just edit it directly and make it 5cm", "scale-largest:mm=50", false);
expect("please make it 10mm taller", "scale-axis:axis=z,mode=add,value=10");
// Other kinds of request
expect("how big is it?", "info");
expect("what are its dimensions", "info");
expect("is it watertight?", "info");
expect("undo", "undo");
expect("undo that", "undo");
expect("send it to fusion", "fusion");
expect("put it into Fusion 360", "fusion");
expect("download it as stl", "download:stl");
// Things the tools can't do get an honest answer instead of a guess
for (const w of ["make this fit an MSI RTX 3060 Ti X Trio", "can you make it fit my graphics card",
  "turn it into a vase", "convert this into a phone stand",
  "hollow it out", "chamfer the edges", "make the walls thicker", "engrave my name on it"]) expect(w, "cannot");
// Holes: one round hole in the middle
expect("put a 10mm hole in the middle", "hole:mm=10");
expect("drill a 6 mm hole through it", "hole:mm=6");
expect("can you make a hole in the middle that is 8mm wide", "hole:mm=8");
expect("add a hole in the middle, 5mm across", "hole:mm=5");
expect("cut a 2cm hole in the centre", "hole:mm=20");
expect("make a 6mm hole 10mm deep", "hole:mm=6,depth=10");
expect("make a hole with a depth of 4mm and a diameter of 6mm", "hole:mm=6,depth=4");
expect("drill a hole with a radius of 3mm through it", "hole:mm=6");
expect("put a 6mm hole in it from the bottom", "hole:mm=6,axis=z,side=min");
expect("put a 6mm hole through it front to back", "hole:mm=6,axis=y");
expect("put a 6mm hole through it side to side", "hole:mm=6,axis=x");
expect("edit this file so it has a 12mm hole in the middle", "hole:mm=12");
expect("put a hole in the middle", "ask");
expect("add a hold in the middle of this", "ask");
expect("add a 10mm hold in the middle", "hole:mm=10");
expect("hold it in the middle", null);
expect("drill a hole in it", "ask");
expect("add a hole in the middle", "ask");
expect("put holes in each corner", "ask");
expect("drill 4 holes in it", "ask");
expect("put a 5mm hole near the edge", "ask");
// Relating parts to each other (the pick wording turns these into "gap between them" / "match diameters")
expect("make the gap between them 20mm", "gap:mode=set,value=20");
expect("make the gap between them 5mm bigger", "gap:mode=add,value=5");
expect("make the distance between it 2cm smaller", "gap:mode=add,value=-20");
expect("make them 15mm apart", "gap:mode=set,value=15");
expect("make the gap between them", "ask");
expect("match diameters", "match-diameter:");
// Adding a shape
expect("add a 20mm cylinder on top", "add:shape=cylinder,d=20,h=20,axis=z,side=max");
expect("add a 10mm wide, 25mm tall cylinder on top", "add:shape=cylinder,d=10,h=25,axis=z,side=max");
expect("stick a 6mm peg 15mm tall on the bottom", "add:shape=cylinder,d=6,h=15,axis=z,side=min");
expect("add a 30 x 30 x 5mm plate to the bottom", "add:shape=box,a=30,b=30,c=5,axis=z,side=min");
expect("put a 20x10x5 block on top of it", "add:shape=box,a=20,b=10,c=5,axis=z,side=max");
expect("add a 20mm cube on the left", "add:shape=box,a=20,b=20,c=20,axis=x,side=min");
expect("add a 12mm ball on the right side", "add:shape=sphere,d=12,axis=x,side=max");
expect("attach a 2cm sphere to the front", "add:shape=sphere,d=20,axis=y,side=min");
expect("add a block on top", "ask");
expect("add a plate on the bottom 30x30", "ask");
expect("add a cylinder to it", "ask");
expect("add a ball to the top", "ask");
expect("add a cylinder with a radius of 5mm and a height of 12mm on top", "add:shape=cylinder,d=10,h=12,axis=z,side=max");
expect("add a block of cheese to my shopping list", null);
expect("add a ball", null);
// Rounding edges
expect("round the edges by 2mm", "round:mm=2");
expect("round off the corners 3mm", "round:mm=3");
expect("fillet the edges with a 1.5mm radius", "round:mm=1.5");
expect("put a 2mm radius on the edges", "round:mm=2");
expect("curve the edges 4mm", "round:mm=4");
expect("make the edges rounded, 2 mm", "round:mm=2");
expect("round the corners", "ask");
expect("make the edges smooth", "ask");
expect("round it off", "ask");
expect("round the edges of it by 2cm", "round:mm=20");
// ...and none of these are new holes
expect("fill the holes", "repair:");
expect("make the hole 8mm wide", "cannot");   // only meaningful with the hole picked (see pointedAtPart)
// ...while ordinary chat with a model open is left alone
for (const w of ["turn it off", "what's the weather", "make me a coffee", "add milk to my shopping list", "change it to dark mode", "remind me to buy a hole punch"]) expect(w, null);
// Printing
for (const w of ["print it", "print this", "Print the model", "slice it", "slice this for the printer", "please print it now",
  "can you print this?", "let's print it", "I want to print it", "send it to the printer", "send this to my printer",
  "get it ready to print", "prepare it for printing", "print", "slice", "3d print it",
  "how long would it take to print this", "how much filament would it use"]) expect(w, "print");
for (const w of ["print the invoice", "print out the shopping list", "printer settings", "don't print it", "I printed it yesterday", "what printer do I have"]) expect(w, null);
// These stay what they were: a health/size question, and a repair
expect("is it printable?", "info");
expect("how big is it when printed", "info");
expect("export the model as obj", "download:obj");
// Things that are not about the model
expect("how big is the moon", null);
expect("what's the weather like", null);
expect("make it shorter", null);
expect("can you tell me a joke", null);
expect("make it 5 minutes shorter", null);
expect("remove the top of the page", null);
expect("tell me about your day", null);

// Names
const n1 = safeModelName("C:\\Users\\x\\Downloads\\Cool Benchy (v2).STL");
if (!n1 || n1.base !== "Cool Benchy (v2)" || n1.ext !== ".stl") { failed++; console.log("FAIL name 1", n1); }
if (safeModelName("..\\..\\evil.exe") !== null) { failed++; console.log("FAIL name 2"); }
const n3 = safeModelName("../../x/y.obj");
if (!n3 || n3.base !== "y") { failed++; console.log("FAIL name 3", n3); }
for (const [a, b] of [["Benchy", "Benchy (edited)"], ["Benchy (edited)", "Benchy (edited 2)"], ["Benchy (edited 2)", "Benchy (edited 3)"]]) {
  if (nextCopyName(a) !== b) { failed++; console.log("FAIL copy name", a, nextCopyName(a)); }
}

// ---------- fit target + size lookup ----------
{
  const eq = (label: string, got: unknown, want: unknown) => {
    if (JSON.stringify(got) !== JSON.stringify(want)) { console.log("FAIL ", label, "\n   want:", JSON.stringify(want), "\n   got: ", JSON.stringify(got)); failed++; }
  };
  eq("target: named card", fitTargetOf("make this fit an rtx 3060ti x trio"), "rtx 3060ti x trio");
  eq("target: with 'in'", fitTargetOf("make it fit in a raspberry pi 5"), "raspberry pi 5");
  eq("target: trailing please", fitTargetOf("make this fit an msi rtx 3060 ti gaming x trio please"), "msi rtx 3060 ti gaming x trio");
  eq("target: my card (not lookable)", fitTargetOf("make this fit my graphics card"), undefined);
  eq("target: too vague", fitTargetOf("make it fit the box"), undefined);
  eq("target: parsed through the command", parseModelCommand("make this fit an rtx 3060ti x trio")?.target, "rtx 3060ti x trio");

  const results = [
    { title: "MSI GeForce RTX 3060 Ti GAMING X TRIO", description: "Dimensions 323 x 140 x 56 mm. Weight 1,200 g.", url: "https://www.techpowerup.com/gpu-specs/x" },
    { title: "Other", description: "Unrelated page", url: "https://example.com/y" },
  ];
  const good = checkSizeAnswer('{"found": true, "product": "MSI GeForce RTX 3060 Ti GAMING X TRIO", "values": [323, 140, 56], "unit": "mm"}', results);
  eq("size: accepted", good?.dimsMm, [323, 140, 56]);
  eq("size: source", good?.source, "techpowerup.com");
  eq("size: surrounding prose and fences are fine", checkSizeAnswer('```json\n{"found": true, "product": "P", "values": [323, 140, 56], "unit": "mm"}\n```', results)?.dimsMm, [323, 140, 56]);
  eq("size: invented numbers rejected", checkSizeAnswer('{"found": true, "product": "P", "values": [330, 140, 56], "unit": "mm"}', results), null);
  eq("size: not found", checkSizeAnswer('{"found": false}', results), null);
  eq("size: junk", checkSizeAnswer("I think it is big", results), null);
  eq("size: bad unit", checkSizeAnswer('{"found": true, "product": "P", "values": [323, 140, 56], "unit": "furlongs"}', results), null);
  eq("size: only one number", checkSizeAnswer('{"found": true, "product": "P", "values": [323, 0, 0], "unit": "mm"}', results), null);
  eq("size: absurd (cm read as mm)", checkSizeAnswer('{"found": true, "product": "P", "values": [323, 140, 56], "unit": "in"}', results), null);
  const cm = [{ title: "Card", description: "Size: 32.3 x 14 x 5.6 cm", url: "https://shop.example/z" }];
  eq("size: cm converted", checkSizeAnswer('{"found": true, "product": "Card", "values": [32.3, 14, 5.6], "unit": "cm"}', cm)?.dimsMm, [323, 140, 56]);
}

// "the ring": calling the open model by what it is
{
  const eq = (label: string, got: unknown, want: unknown) => {
    if (JSON.stringify(got) !== JSON.stringify(want)) { console.log("FAIL ", label, "\n   want:", JSON.stringify(want), "\n   got: ", JSON.stringify(got)); failed++; }
  };
  const ringName = modelWords("Guardians_Of_Oa_s_Green_Lantern_Ring_-_MakerWorld_Upload");
  const swap = (m: string, known = ringName) => { const r = swapReferentForIt(m, known); return r === null ? null : "swapped" in r ? r.swapped : "needsLook"; };
  eq("name words: split on punctuation", ringName.has("ring") && ringName.has("lantern") && ringName.has("green"), true);
  eq("name words: camel case", modelWords("PhoneStand").has("stand"), true);
  eq("the user's first message", swap("can we make the ring fit the average man's ring finger"), "can we make it fit the average man's ring finger");
  eq("the user's second message", swap("no i want you to edit this ring to fit the average man's ring"), "no i want you to edit it to fit the average man's ring");
  eq("only the first mention is swapped", swap("make the ring bigger than the ring on the left"), "make it bigger than the ring on the left");
  eq("longer phrase", swap("edit the green lantern ring to be smaller"), "edit it to be smaller");
  eq("plural name word", swap("make the rings bigger"), "make it bigger");
  eq("synonym: 'a rectangular block' answers to 'the box'", swap("make the box 10mm taller", modelWords("part", "a rectangular block")), "make it 10mm taller");
  eq("synonym: a ring answers to 'the band'", swap("edit the band to be thinner", modelWords("part", "a ring")), "edit it to be thinner");
  eq("synonym: doesn't make everything match", swap("make the toaster bigger", modelWords("part", "a rectangular block")), "needsLook");
  eq("not edit wording: left alone", swap("what colour is the ring"), null);
  eq("no noun to point at: left alone", swap("make it bigger"), null);
  eq("different noun, name can't say: look at it", swap("make the bracket thicker"), "needsLook");
  eq("different noun but the picture says so", swap("make the bracket thicker", modelWords("Part_1", "a metal bracket")), "make it thicker");
  eq("positional words aren't nouns", swap("cut the top half off"), null);
  eq("size words aren't nouns", swap("change the size"), null);
  eq("swapped wording is understood: fit", parseModelCommand("make it fit the average man's ring finger")?.kind, "cannot");
  eq("swapped wording is understood: fit topic", parseModelCommand("make it fit the average man's ring finger")?.topic, "fit");
  eq("fit: edit it to fit", parseModelCommand("no i want you to edit it to fit the average man's ring")?.topic, "fit");
  eq("fit: edit it to fit: target", parseModelCommand("no i want you to edit it to fit the average man's ring")?.target, "average man's ring");
  eq("fit: modify it so it fits", parseModelCommand("modify it so it fits a wrist")?.kind, "cannot");
  eq("swapped wording is understood: print", parseModelCommand("print it")?.kind, "print");
  expect("make it 15% bigger", "scale-factor:factor=1.15");

  eq("look: plain", cleanLook("a ring"), "a ring");
  eq("look: sentence", cleanLook('This is "a ring on a stand".'), "a ring on a stand");
  eq("look: first line only", cleanLook("a phone stand\n\nIt has a slot for..."), "a phone stand");
  eq("look: empty", cleanLook("   "), "");
  eq("look: too long", cleanLook("x".repeat(200)), "");

  eq("offer: seen live", replaceEditOffer("I can resize the whole model by 10%, which will increase the opening size proportionally, but it won't add a hole. Want me to do that now?"),
    'I can resize the whole model by 10%, which will increase the opening size proportionally, but it won\'t add a hole. Say exactly what to change, like "make it 10% bigger" or "make it 330mm long", and I\'ll do it.');
  eq("offer: only one sentence", replaceEditOffer("Shall I go ahead and scale it?"), 'Say exactly what to change, like "make it 10% bigger" or "make it 330mm long", and I\'ll do it.');
  eq("offer: would you like", replaceEditOffer("That's a big file. Would you like me to shrink it to fit?")?.endsWith("and I'll do it."), true);
  eq("offer: a new model isn't an edit", replaceEditOffer("I can generate a new ring from scratch. Want me to make a new one?"), null);
  eq("offer: a search isn't an edit", replaceEditOffer("Want me to look up the size and adjust it?"), null);
  eq("offer: printing isn't an edit", replaceEditOffer("It's ready. Want me to print it?"), null);
  eq("offer: a statement", replaceEditOffer("I can resize it if you give me a size."), null);
  eq("offer: question that isn't an offer", replaceEditOffer("Is it the opening you want to resize?"), null);
  eq("offer: mid-reply offer is left alone", replaceEditOffer("Want me to do that now? It takes a second."), null);
  eq("half: bare answer", answerToWhichHalf("bottom half"), "keep the bottom half");
  eq("half: the top", answerToWhichHalf("the top"), "keep the top half");
  eq("half: with keep", answerToWhichHalf("Keep the left half."), "keep the left half");
  eq("half: upper means top", answerToWhichHalf("upper half"), "keep the top half");
  eq("half: i want the back", answerToWhichHalf("I want the back"), "keep the back half");
  eq("half: both", answerToWhichHalf("both"), "split it in half");
  eq("half: something else", answerToWhichHalf("make it taller"), null);
  eq("half: not just a side word", answerToWhichHalf("bottom of the box is wrong"), null);
  eq("half: the question matches its own pattern", WHICH_HALF_QUESTION.test(parseModelCommand("cut it in half")?.question ?? ""), true);
  expect("make the diameter 10mm", "scale-diameter:mm=10");
  expect("make the diameter be 10mm", "scale-diameter:mm=10");
  expect("set the diameter to 1cm", "scale-diameter:mm=10");
  expect("make it 10mm in diameter", "scale-diameter:mm=10");
  expect("change the diameter of it to 2 inches", "scale-diameter:mm=50.8");
  expect("make the diameter 10mm as a copy", "scale-diameter:mm=10", true);
  // a part picked in the viewer
  eq("pick: this wall", pointedAtPart("make this wall 10mm tall"), "make it 10mm tall");
  eq("pick: that section", pointedAtPart("make that section 2cm longer"), "make it 2cm longer");
  eq("pick: the selected part", pointedAtPart("make the selected part 20% bigger"), "make it 20% bigger");
  eq("pick: this diameter", pointedAtPart("make this diameter 10mm"), "make the diameter 10mm");
  eq("pick: the hole", pointedAtPart("make the hole 8mm wide"), "make it 8mm wide");
  eq("pick: not a part word", pointedAtPart("make the toaster bigger"), null);
  eq("pick: plain it", pointedAtPart("make it 10mm taller"), null);
  eq("pick: points at a part (edit wording)", pointsAtAPart("make this wall 10mm tall"), true);
  eq("pick: points at a part (not edit wording)", pointsAtAPart("what is this wall made of"), false);
  eq("pick: 'the hole' alone doesn't point here", pointsAtAPart("make the hole 8mm wide"), false);
  expect("make it 10mm tall", "scale-axis:axis=z,mode=set,value=10");
  expect("make the diameter 10mm", "scale-diameter:mm=10");
  expect("delete this", "delete-part:");
  expect("remove this wall", "delete-part:");
  expect("delete the selected part", "delete-part:");
  expect("please get rid of the selection", "delete-part:");
  expect("delete this as a copy", "delete-part:", true);
  eq("delete: 'delete it' could mean everything, so no", parseModelCommand("delete it"), null);
  eq("delete: 'remove the top 5mm' is still a cut", parseModelCommand("remove the top 5mm")?.ops[0]?.name, "cut");
  const sel = { modelId: "m", items: [{ scope: "part" as const, id: 7 }] };
  const ok = opsForSelection(parseModelCommand("make it 10mm tall")!.ops, sel);
  eq("selection: scale-axis becomes a part-op", "ops" in ok ? ok.ops.map(o => [o.name, o.params.targets, o.params.inner, o.params.axis, o.params.value]) : ok, [["part-op", "part:7:1", "scale-axis", "z", 10]]);
  const del = opsForSelection(parseModelCommand("delete this")!.ops, { modelId: "m", items: [{ scope: "piece" as const, id: 3 }] });
  eq("selection: delete a piece", "ops" in del ? [del.ops[0].params.targets, del.ops[0].params.inner] : del, ["piece:3:1", "delete-part"]);
  eq("selection: mirror is whole-model only", "problem" in opsForSelection(parseModelCommand("mirror it")!.ops, sel), true);
  eq("selection: a cut is whole-model only", "problem" in opsForSelection(parseModelCommand("remove the top 5mm")!.ops, sel), true);

  // several picks, numbered in the order they were picked
  const three = { modelId: "m", items: [{ scope: "part" as const, id: 7 }, { scope: "part" as const, id: 12 }, { scope: "piece" as const, id: 2 }] };
  const wording = (msg: string, count = 3) => { const w = readPickWording(msg, count); return w === null ? null : "problem" in w ? "problem" : [w.text, w.numbers]; };
  eq("multi: delete 1 and 3", wording("delete 1 and 3"), ["delete this", [1, 3]]);
  eq("multi: remove 2", wording("remove 2"), ["remove this", [2]]);
  eq("multi: make 1 and 2 20mm across", wording("make 1 and 2 20mm across"), ["make it 20mm across", [1, 2]]);
  eq("multi: make 2 20mm across", wording("make 2 20mm across"), ["make it 20mm across", [2]]);
  eq("multi: comma list", wording("make 1, 2 and 3 10% bigger"), ["make it 10% bigger", [1, 2, 3]]);
  eq("multi: part 2", wording("make part 2 15mm taller"), ["make it 15mm taller", [2]]);
  eq("multi: #2 and #3", wording("delete #2 and #3"), ["delete this", [2, 3]]);
  eq("multi: parts 1 and 2", wording("set parts 1 and 2 to 12mm across"), ["set it to 12mm across", [1, 2]]);
  eq("multi: a size is not a part number", wording("make 5 mm taller"), null);
  eq("multi: a size is not a part number (2)", wording("make it 2 mm taller"), null);
  eq("multi: a number above the count is a size, not a pick", wording("make 20 taller"), null);
  eq("multi: block on 1", wording("add a 10mm cylinder on top of 2"), null);
  eq("multi: round the edges of 1 and 2", wording("round the edges of 1 and 2 by 2mm"), ["round the edges of it by 2mm", [1, 2]]);
  eq("relate: gap between 1 and 2", wording("make the gap between 1 and 2 20mm"), ["make the gap between them 20mm", [1, 2]]);
  eq("relate: gap, 'part' words", wording("make the distance between part 2 and part 3 15mm"), ["make the gap between them 15mm", [2, 3]]);
  eq("relate: gap, order kept", wording("set the gap between 3 and 1 to 8mm"), ["set the gap between them to 8mm", [3, 1]]);
  eq("relate: gap, no part picked", wording("make the gap between 1 and 2 20mm", 0), "problem");
  eq("relate: gap, part not picked", wording("make the gap between 1 and 5 20mm"), "problem");
  eq("relate: same diameter as", wording("make 1 the same diameter as 2"), ["match diameters", [2, 1]]);
  eq("relate: several the same as one", wording("make 2 and 3 the same size as 1"), ["match diameters", [1, 2, 3]]);
  eq("relate: match", wording("make 3 match 1"), ["match diameters", [1, 3]]);
  eq("relate: them all the same", wording("make them all the same diameter"), ["match diameters", null]);
  eq("relate: apart", wording("make 1 and 2 20mm apart"), ["make it 20mm apart", [1, 2]]);
  eq("multi: hole in 1 and 2", wording("put a 6mm hole in 1 and 2"), ["put a 6mm hole in it", [1, 2]]);
  eq("multi: hole in 2", JSON.stringify(readPickWording("drill a hole in 2", 3)), JSON.stringify({ text: "drill a hole in it", numbers: [2] }));
  eq("multi: a single digit past the count is a missing part", wording("make 7 taller"), "problem");
  eq("multi: nothing picked, bare numbers", wording("make 1 and 2 20mm across", 0), "problem");
  eq("multi: nothing picked, a size", wording("make 20mm taller", 0), null);
  eq("multi: them", wording("make them 20mm across"), ["make it 20mm across", null]);
  eq("multi: delete these", wording("delete these"), ["delete this", null]);
  eq("multi: delete all of them", wording("delete all of them"), ["delete this", null]);
  eq("multi: both", wording("make both 30mm across", 2), ["make it 30mm across", null]);
  eq("multi: the selected parts", wording("make the selected parts 10% bigger"), ["make it 10% bigger", null]);
  eq("multi: these walls", wording("make these walls 5mm taller"), ["make it 5mm taller", null]);
  eq("multi: plain it", wording("make it 20mm across"), null);
  eq("multi: no such part", wording("delete part 5"), "problem");
  eq("multi: nothing picked", wording("delete part 2", 0), "problem");
  eq("multi: different changes for different parts", wording("make part 1 20mm across and part 2 10mm across"), "problem");
  const all = opsForSelection(parseModelCommand("make it 20mm across")!.ops, three, null);
  eq("multi: all picks go to the tool", "ops" in all ? [all.ops.length, all.ops[0].params.targets, all.ops[0].params.inner, all.ops[0].params.mm] : all, [1, "part:7:1,part:12:2,piece:2:3", "scale-largest", 20]);
  const some = opsForSelection(parseModelCommand("delete this")!.ops, three, [1, 3]);
  eq("multi: a subset keeps the badge numbers", "ops" in some ? some.ops[0].params.targets : some, "part:7:1,piece:2:3");
  eq("multi: a number that isn't picked", "problem" in opsForSelection(parseModelCommand("delete this")!.ops, three, [4]), true);
  eq("body: finger", isBodyTarget("average man's ring finger"), true);
  eq("body: wrist", isBodyTarget("my wrist"), true);
  eq("body: a product", isBodyTarget("rtx 3060ti x trio"), false);
  eq("body: a raspberry pi", isBodyTarget("raspberry pi 5"), false);
}

console.log(failed === 0 ? "all model wording checks passed" : `${failed} failed`);
// Answering "How wide should the hole be?"
{
const eq = (label: string, got: unknown, want: unknown) => {
  if (JSON.stringify(got) !== JSON.stringify(want)) { failed++; console.log(`FAIL  ${label}\n   want: ${JSON.stringify(want)}\n   got:  ${JSON.stringify(got)}`); }
};
eq("hole answer: a bare size", answerToHoleSize("8mm", "put a hole in the middle"), "put a hole in the middle, 8mm wide");
eq("hole answer: keeps the depth said before", answerToHoleSize("make it 6", "drill a hole 10mm deep"), "drill a hole 10mm deep, 6mm wide");
eq("hole answer: 2cm", answerToHoleSize("about 2 cm.", "put a hole in the middle"), "put a hole in the middle, 20mm wide");
eq("hole answer: something else isn't one", answerToHoleSize("make it taller", "put a hole in the middle"), null);
eq("hole answer: ... and reads back as a hole", (parseModelCommand(answerToHoleSize("8mm", "put a hole in the middle")!)?.ops[0].params.mm), 8);
eq("add answer: a size", answerToAddSize("30 x 30 x 5mm", "add a block on top"), "add a block on top, 30 x 30 x 5mm");
eq("add answer: reads back", parseModelCommand(answerToAddSize("30 x 30 x 5mm", "add a block on top")!)?.ops[0].params.c, 5);
eq("add answer: cylinder", parseModelCommand(answerToAddSize("10mm wide, 20mm tall", "add a cylinder on top")!)?.ops[0].params.h, 20);
eq("add answer: ball", parseModelCommand(answerToAddSize("12mm", "add a ball on top")!)?.ops[0].params.d, 12);
eq("add answer: a cube", parseModelCommand(answerToAddSize("12", "add a cube on top")!)?.ops[0].params.a, 12);
eq("add answer: something else", answerToAddSize("make it taller", "add a block on top"), null);
eq("add question wording", ADD_QUESTION.test(parseModelCommand("add a block on top")!.question ?? ""), true);
eq("round answer", answerToRoundSize("2mm", "round the edges"), "round the edges, 2mm radius");
eq("round answer: reads back", parseModelCommand(answerToRoundSize("3", "round the corners")!)?.ops[0].params.mm, 3);
eq("round answer: a size with a word", answerToRoundSize("about 2 mm", "round the edges"), "round the edges, 2mm radius");
eq("round answer: something else", answerToRoundSize("make it taller", "round the edges"), null);
eq("round question wording", ROUND_QUESTION.test(parseModelCommand("round the edges")!.question ?? ""), true);
eq("hole question matches its own wording", HOLE_QUESTION.test(parseModelCommand("put a hole in the middle")!.question ?? ""), true);
// a hole on picked parts goes to the tool with the picks
{
  const sel = { modelId: "m", items: [{ scope: "part" as const, id: 4 }, { scope: "piece" as const, id: 1 }] };
  const r = opsForSelection(parseModelCommand("put a 6mm hole in the middle")!.ops, sel);
  eq("selection: hole goes with the picks", "ops" in r ? JSON.stringify(r.ops.map(o => [o.name, o.params.targets, o.params.mm])) : r, '[["hole","part:4:1,piece:1:2",6]]');
}
}
process.exit(failed === 0 ? 0 : 1);

