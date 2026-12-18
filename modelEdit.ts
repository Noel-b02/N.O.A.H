// Editing 3D models the user brings in (STL, OBJ, GLB...): working out what a
// message asks for, running the mesh tool, and describing the result.
//
// Kept apart from server.ts so the wording rules can be tested without
// starting Noah (see scripts/modelcheck.ts). Everything here treats a model as
// millimetres with Z up, which is what STL files and slicers use.

import { spawn } from "child_process";
import * as path from "path";

// ---------- what the mesh tool reports ----------

export interface MeshInfo {
  extents: [number, number, number];
  vertices: number;
  faces: number;
  watertight: boolean;
  pieces: number;
  volume_cm3: number | null;
  degenerate_removed?: number;
}

export interface ToolResult {
  ok: boolean;
  error?: string;
  note?: string;
  info?: MeshInfo;
}

// Runs image23d/model_tool.py. Arguments go straight to the process (no shell),
// and the tool prints one line of JSON.
export function runModelTool(python: string, scriptDir: string, args: string[], timeoutMs = 300000): Promise<ToolResult> {
  return new Promise((resolve) => {
    let child;
    try {
      child = spawn(python, [path.join(scriptDir, "model_tool.py"), ...args], { windowsHide: true });
    } catch (err: any) {
      resolve({ ok: false, error: `Couldn't start the mesh tool: ${err.message}` });
      return;
    }
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => {
      child.kill();
      resolve({ ok: false, error: "That took too long, so I stopped it. The model is unchanged." });
    }, timeoutMs);
    child.stdout.on("data", (d) => { stdout += d.toString(); });
    child.stderr.on("data", (d) => { stderr += d.toString(); });
    child.on("error", (err) => {
      clearTimeout(timer);
      resolve({ ok: false, error: `Couldn't start the mesh tool: ${err.message}` });
    });
    child.on("close", () => {
      clearTimeout(timer);
      const lastLine = stdout.trim().split(/\r?\n/).pop() ?? "";
      try {
        resolve(JSON.parse(lastLine) as ToolResult);
      } catch {
        console.error("Mesh tool gave no usable answer:", (stdout + stderr).trim().slice(-800));
        resolve({ ok: false, error: "The mesh tool failed. The model is unchanged." });
      }
    });
  });
}

// ---------- describing a model ----------

const fmt = (n: number) => (Math.abs(n) >= 100 ? n.toFixed(0) : n.toFixed(1)).replace(/\.0$/, "");

export function sizeText(info: MeshInfo): string {
  const [x, y, z] = info.extents;
  return `${fmt(x)} × ${fmt(y)} × ${fmt(z)} mm`;
}

export function describeModel(info: MeshInfo): string {
  const parts = [
    `${sizeText(info)} (width × depth × height, taking the file's units as millimetres)`,
    `${info.faces.toLocaleString("en-GB")} triangles`,
    info.watertight ? "a closed solid, so it should print and cut cleanly" : "not a closed solid (it has holes or gaps)",
  ];
  if (info.pieces > 1) parts.push(`${info.pieces} separate pieces`);
  if (info.volume_cm3 !== null) parts.push(`about ${info.volume_cm3.toLocaleString("en-GB")} cm³`);
  return parts.join(", ");
}

// ---------- reading a request ----------

export interface ToolOp {
  name: string;
  params: Record<string, string | number>;
  say: string; // what it does, for the reply when the tool gives no note of its own
}

export interface ModelCommand {
  kind: "edit" | "info" | "undo" | "fusion" | "download" | "print" | "ask" | "cannot";
  ops: ToolOp[];
  copy: boolean | null; // true: "as a copy". false: "edit it directly". null: not said.
  unclear: string[];    // parts of the message I couldn't turn into an edit
  format?: string;      // for "download"
  question?: string;    // for "ask": what to ask back (nothing has been changed)
  topic?: "fit" | "other"; // for "cannot": what kind of thing was asked for
  target?: string;      // for "cannot"/"fit": the thing it should fit, as named ("rtx 3060ti x trio")
}

const REF = String.raw`(?:it|this|that|the\s+(?:model|part|mesh|thing|object|file|print))`;
// Words people use for a part of a model they have clicked ("make this wall 10mm tall").
const PART_WORDS = String.raw`(?:walls?|sections?|segments?|pieces?|parts?|holes?|bores?|bosses|boss|posts?|pillars?|rims?|lips?|flanges?|steps?|legs?|arms?|tabs?|ears?|rings?|tubes?|cylinders?|rods?|pipes?|bases?|handles?|ribs?|fins?|bars?|faces?|surfaces?|bits?|selection|diameter)`;
const NUM = String.raw`(\d+(?:\.\d+)?)`;
const UNIT = String.raw`(millimet(?:er|re)s?|mm|centimet(?:er|re)s?|cm|met(?:er|re)s?|m|inch(?:es)?|in|feet|ft)`;
const MM_PER: Record<string, number> = { mm: 1, cm: 10, m: 1000, in: 25.4, ft: 304.8 };

function toMm(value: number, unit: string | undefined): number {
  const u = (unit ?? "mm").toLowerCase();
  if (u.startsWith("mm") || u.startsWith("millimet")) return value;
  if (u.startsWith("cm") || u.startsWith("centimet")) return value * MM_PER.cm;
  if (u.startsWith("inch") || u === "in") return value * MM_PER.in;
  if (u.startsWith("f")) return value * MM_PER.ft;
  if (u.startsWith("m")) return value * MM_PER.m;
  return value;
}

type Axis = "x" | "y" | "z" | "long";
function axisOfWord(word: string): Axis {
  if (/^(tall|taller|high|higher|height|shorter|lower)/.test(word)) return "z";
  if (/^(wide|wider|width|narrower|thinner)/.test(word)) return "x";
  if (/^(deep|deeper|depth)/.test(word)) return "y";
  return "long"; // long, longer, length
}

const FRACTIONS: Record<string, number> = { half: 0.5, "a half": 0.5, third: 1 / 3, "a third": 1 / 3, quarter: 0.25, "a quarter": 0.25 };

// Which end of which axis each word means, for a model sitting upright, Z up.
// "front" is the side facing you in a front view, which is the low Y end.
const SIDES: Record<string, { axis: "x" | "y" | "z"; end: "min" | "max" }> = {
  top: { axis: "z", end: "max" }, bottom: { axis: "z", end: "min" }, base: { axis: "z", end: "min" },
  left: { axis: "x", end: "min" }, right: { axis: "x", end: "max" },
  front: { axis: "y", end: "min" }, back: { axis: "y", end: "max" },
};

function scaleFactorFrom(m: string): number | null {
  const times = m.match(new RegExp(String.raw`${NUM}\s*(?:x|times)\b`));
  if (times) return /\bsmaller|as small\b/.test(m) ? 1 / parseFloat(times[1]) : parseFloat(times[1]);
  const pct = m.match(new RegExp(String.raw`${NUM}\s*%\s*(bigger|larger|smaller)`)) ?? m.match(new RegExp(String.raw`by\s+${NUM}\s*%`));
  if (pct) {
    const delta = parseFloat(pct[1]) / 100;
    return /smaller|shrink/.test(m) ? 1 - delta : 1 + delta;
  }
  if (/\b(twice|double)\b/.test(m)) return 2;
  if (/\bhalf\b/.test(m)) return 0.5;
  if (/\b(bit|little|slightly)\b.*\b(bigger|larger)|\b(bigger|larger)\b.*\b(bit|little|slightly)\b/.test(m)) return 1.2;
  if (/\b(bit|little|slightly)\b.*\bsmaller|\bsmaller\b.*\b(bit|little|slightly)\b/.test(m)) return 0.8;
  if (/\b(bigger|larger|enlarge)\b/.test(m)) return 1.5;
  if (/\b(smaller|shrink)\b/.test(m)) return 0.67;
  return null;
}

// One clause of the message -> an edit, or null.
function parseClause(c: string): ToolOp | null {
  let m: RegExpMatchArray | null;

  // "keep the bottom 20mm", "keep the top half"
  m = c.match(new RegExp(String.raw`\bkeep\s+(?:only\s+)?(?:the\s+)?(top|bottom|base|left|right|front|back)\s+(?:(?:${NUM})\s*${UNIT}?|(half|a half|third|a third|quarter|a quarter))`));
  if (m && !/^\d/.test(m[1])) return keepOrRemove(m[1], m[2] ? toMm(parseFloat(m[2]), m[3]) : null, m[4] ? FRACTIONS[m[4]] : null, "keep");

  // "remove the top 10mm", "cut off the bottom half", "chop off the left third"
  m = c.match(new RegExp(String.raw`\b(?:remove|cut\s+off|chop\s+off|take\s+off|trim|get\s+rid\s+of|delete)\s+(?:the\s+)?(top|bottom|base|left|right|front|back)\s+(?:(?:${NUM})\s*${UNIT}?|(half|a half|third|a third|quarter|a quarter))`));
  if (m) return keepOrRemove(m[1], m[2] ? toMm(parseFloat(m[2]), m[3]) : null, m[4] ? FRACTIONS[m[4]] : null, "remove");

  // "cut it in half", "split it in half horizontally", "cut it in two"
  m = c.match(new RegExp(String.raw`\b(?:cut|slice|split|chop|saw)\s+${REF}\s+(?:in\s+(?:half|two)|into\s+(?:two|halves|2))(?:\s+(horizontally|vertically|left\s+to\s+right|front\s+to\s+back|top\s+to\s+bottom|side\s+to\s+side))?`));
  if (m) {
    const how = m[1] ?? "";
    const axis = /vertical|left|side/.test(how) ? "x" : /front/.test(how) ? "y" : "z";
    return { name: "split", params: { axis, fraction: 0.5 }, say: `split in half${axis === "z" ? " (top and bottom)" : ""}` };
  }

  // "flatten the bottom", "make the bottom flat"
  if (/\bflatten\s+(?:the\s+)?(?:bottom|base)\b|\b(?:make|give)\s+(?:the\s+)?(?:bottom|base)\s+flat\b|\bflat\s+(?:bottom|base)\b/.test(c)) {
    return { name: "flatten-bottom", params: {}, say: "flattened the bottom" };
  }

  // "put it on the bed", "sit it flat", "centre it"
  if (new RegExp(String.raw`\b(?:put|place|set|sit|lay|drop|move)\s+${REF}\s+(?:down\s+)?(?:flat\s+)?(?:on|onto)\s+(?:the\s+)?(?:bed|build\s*plate|plate|floor|ground)\b|\b(?:centre|center)\s+${REF}\b|\bsit\s+${REF}\s+flat\b`).test(c)) {
    return { name: "bed", params: {}, say: "put it on the bed, centred" };
  }

  // "flip it upside down", "turn it over"
  if (new RegExp(String.raw`\b(?:flip|turn|rotate)\s+${REF}\s+(?:upside[\s-]?down|over)\b`).test(c)) {
    return { name: "rotate", params: { axis: "x", degrees: 180 }, say: "turned upside down" };
  }

  // "rotate it 90 degrees on x", "turn it 45 degrees left"
  m = c.match(new RegExp(String.raw`\b(?:rotate|turn|spin|tilt)\s+${REF}\s*(?:by\s+)?(?:${NUM}\s*(?:°|degrees?|deg)\b)?\s*(?:(?:around|about|on|along|over)\s+(?:the\s+)?([xyz])(?:[\s-]?axis)?|(left|right|clockwise|counter[\s-]?clockwise|forward|backward|back))?`));
  if (m && (m[1] || m[2] || m[3])) {
    const deg = m[1] ? parseFloat(m[1]) : 90;
    let axis = m[2] ?? (m[3] && /forward|backward|back/.test(m[3]) ? "x" : "z");
    let sign = 1;
    if (m[3] && /^(right|clockwise)/.test(m[3])) sign = -1;
    if (m[3] && /backward|back/.test(m[3])) sign = -1;
    return { name: "rotate", params: { axis, degrees: sign * deg }, say: `rotated ${deg}° around ${axis.toUpperCase()}` };
  }

  // "mirror it", "mirror it front to back"
  m = c.match(new RegExp(String.raw`\b(?:mirror|flip)\s+${REF}(?:\s+(vertically|top\s+to\s+bottom|front\s+to\s+back|left\s+to\s+right|horizontally|side\s+to\s+side))?`));
  if (m) {
    const how = m[1] ?? "";
    const axis = /vertical|top/.test(how) ? "z" : /front/.test(how) ? "y" : "x";
    return { name: "mirror", params: { axis }, say: "mirrored" };
  }

  // "half as tall", "twice as wide"
  m = c.match(/\b(half|twice|double)\s+as\s+(tall|high|wide|deep|long)\b/);
  if (m) {
    const pct = m[1] === "half" ? -50 : 100;
    return { name: "scale-axis", params: { axis: axisOfWord(m[2]), mode: "percent", value: pct }, say: `made it ${m[1]} as ${m[2]}` };
  }

  // "make it 10mm taller", "20% wider", "5mm shorter"
  m = c.match(new RegExp(String.raw`${NUM}\s*(%|percent|${UNIT})\s+(taller|higher|wider|longer|deeper|shorter|lower|narrower|thinner)\b`));
  if (m) {
    const word = m[4];
    const negative = /shorter|lower|narrower|thinner/.test(word);
    const value = parseFloat(m[1]);
    const isPct = m[2] === "%" || m[2] === "percent";
    const amount = isPct ? value : toMm(value, m[2]);
    return {
      name: "scale-axis",
      params: { axis: axisOfWord(word), mode: isPct ? "percent" : "add", value: negative ? -amount : amount },
      say: `made it ${m[1]}${isPct ? "%" : " " + (m[2] ?? "mm")} ${word}`,
    };
  }

  // "make the diameter 10mm", "set the diameter to 1cm", "make the diameter be 10mm", "make it 10mm in diameter"
  m = c.match(new RegExp(String.raw`\b(?:make|set|change|scale|resize)\s+(?:the\s+)?diameter\s+(?:of\s+${REF}\s+)?(?:to\s+|=\s*|at\s+|be\s+|is\s+)?${NUM}\s*${UNIT}?`))
    ?? c.match(new RegExp(String.raw`\b(?:make|set|scale|resize)\s+${REF}\s+(?:to\s+)?${NUM}\s*${UNIT}?\s+(?:in|across\s+in)\s+diameter\b`));
  if (m) return { name: "scale-diameter", params: { mm: toMm(parseFloat(m[1]), m[2]) }, say: `set the diameter to ${m[1]} ${m[2] ?? "mm"}` };

  // "make the width 60mm", "set the height to 2cm", "scale the length of it to 120"
  m = c.match(new RegExp(String.raw`\b(?:make|set|scale|resize|change)\s+(?:the\s+)?(height|width|depth|length)\s+(?:of\s+${REF}\s+)?(?:to\s+|=\s*|at\s+)?${NUM}\s*${UNIT}?`));
  if (m) {
    return { name: "scale-axis", params: { axis: axisOfWord(m[1]), mode: "set", value: toMm(parseFloat(m[2]), m[3]) }, say: `set the ${m[1]} to ${m[2]} ${m[3] ?? "mm"}` };
  }

  // "make it 60mm wide", "make it 2cm tall"
  m = c.match(new RegExp(String.raw`\b(?:make|scale|resize)\s+${REF}\s+${NUM}\s*${UNIT}?\s+(tall|high|wide|deep|long)\b`));
  if (m) {
    return { name: "scale-axis", params: { axis: axisOfWord(m[3]), mode: "set", value: toMm(parseFloat(m[1]), m[2]) }, say: `made it ${m[1]} ${m[2] ?? "mm"} ${m[3]}` };
  }

  // "make it 5cm" (longest side), "scale it to 80mm"
  m = c.match(new RegExp(String.raw`\b(?:make|scale|resize)\s+${REF}\s+(?:to\s+)?${NUM}\s*${UNIT}\b(?!\s+(?:tall|high|wide|deep|long))`));
  if (m) return { name: "scale-largest", params: { mm: toMm(parseFloat(m[1]), m[2]) }, say: `scaled so its longest side is ${m[1]} ${m[2]}` };

  // "make it twice as big", "2x bigger", "a bit smaller", "shrink it by 20%"
  if (new RegExp(String.raw`\b(?:make|scale|resize|shrink|enlarge)\s+${REF}\b`).test(c) && /\b(bigger|larger|smaller|twice|double|half|times|shrink|enlarge)\b|\d\s*x\b|\bby\s+\d+(?:\.\d+)?\s*%/.test(c)) {
    const f = scaleFactorFrom(c);
    if (f !== null) return { name: "scale-factor", params: { factor: Number(f.toFixed(4)) }, say: `scaled to ${Number(f.toFixed(2))}×` };
  }

  // "simplify it", "reduce the polygon count by 50%", "fewer triangles"
  if (/\b(?:simplify|decimate)\b|\breduce\s+(?:the\s+)?(?:poly|polygon|triangle|face)|\bfewer\s+(?:polygons|faces|triangles)\b|\blower\s+(?:the\s+)?(?:poly|polygon)/.test(c)) {
    const by = c.match(new RegExp(String.raw`by\s+${NUM}\s*%`));
    const to = c.match(new RegExp(String.raw`to\s+${NUM}\s*%`));
    const percent = by ? 100 - parseFloat(by[1]) : to ? parseFloat(to[1]) : /\bhalf\b/.test(c) ? 50 : 50;
    if (percent > 0 && percent < 100) return { name: "simplify", params: { percent }, say: `simplified to ${percent}% of the triangles` };
  }

  // "rebuild it as a solid", "remesh it"
  if (new RegExp(String.raw`\b(?:rebuild|remesh|voxel[\s-]?ise|voxel[\s-]?ize)\s+${REF}\b`).test(c)) {
    return { name: "rebuild", params: {}, say: "rebuilt it as a solid" };
  }

  // "repair it", "fix the mesh", "fill the holes", "make it watertight"
  if (new RegExp(String.raw`\b(?:repair|fix|heal|clean\s+up|tidy)\s+(?:up\s+)?(?:${REF}|the\s+(?:mesh|model|holes?))|\bfill\s+(?:in\s+)?(?:the\s+)?(?:holes?|gaps?)\b|\b(?:patch|close)\s+(?:up\s+)?(?:the\s+)?(?:holes?|gaps?)\b|\bmake\s+${REF}\s+(?:watertight|printable|manifold|solid)\b`).test(c)) {
    return { name: "repair", params: {}, say: "repaired it" };
  }

  return null;
}

function keepOrRemove(side: string, distanceMm: number | null, fraction: number | null, what: "keep" | "remove"): ToolOp {
  const { axis, end } = SIDES[side];
  const params: Record<string, string | number> = { axis };
  // The part to keep lies on one side of a plane. "remove the top" keeps below it, "keep the top" keeps above it.
  const keepsHighSide = (what === "keep") === (end === "max");
  params.keep = keepsHighSide ? "above" : "below";
  if (distanceMm !== null) {
    // Distance is measured from the end the word names.
    params.distance = distanceMm;
    params.from = end;
  } else {
    const f = fraction ?? 0.5;
    params.fraction = end === "max" ? 1 - f : f;
  }
  const amount = distanceMm !== null ? `${distanceMm} mm` : `${Math.round((fraction ?? 0.5) * 100)}%`;
  return { name: "cut", params, say: `${what === "keep" ? "kept" : "removed"} the ${side} ${amount}` };
}

const COPY_WORDS = /\b(as\s+a\s+copy|a\s+copy|make\s+a\s+copy|save\s+a\s+copy|new\s+copy|(?:keep|leave)\s+the\s+original|without\s+(?:changing|touching)\s+the\s+original|as\s+a\s+new\s+(?:model|file|version))\b/;
const DIRECT_WORDS = /\b(edit\s+(?:it|the\s+(?:original|model))\s+directly|in\s+place|overwrite|replace\s+the\s+original|just\s+edit\s+it|change\s+the\s+original|modify\s+the\s+original)\b/;

// Splits "make it 10mm taller and 5mm wider, then cut it in half" into clauses.
function clausesOf(m: string): string[] {
  return m.split(/\s*(?:,\s*and\s+then|,\s*then|\band\s+then\b|\bthen\b|[,;]|\band\b|\balso\b|\bafter\s+that\b)\s*/).map(s => s.trim()).filter(Boolean);
}

// "make this fit an rtx 3060ti x trio" -> "rtx 3060ti x trio". Only a named thing
// is worth looking up: "my graphics card" or "the box" isn't, so those give nothing.
export function fitTargetOf(message: string): string | undefined {
  const m = message.toLowerCase().replace(/\s+/g, " ").trim().match(/\bfit\s+(?:(?:in|into|on|onto|over|around|inside|within|with)\s+)?(?:(?:an?|the|this|that)\s+)?(.+?)\s*(?:,?\s*please)?[?.!]*$/);
  const target = m?.[1]?.trim();
  if (!target || target.length > 80 || /^(?:my|your|our|its|his|her|their)\b/.test(target)) return undefined;
  if (!/\d/.test(target) && target.split(" ").length < 2) return undefined;
  return target;
}

// ---------- "the ring": telling which thing in the message is the open model ----------

// People call the open model by what it is ("make the ring fit...", "edit this bracket"),
// not "it". The words it can be called come from its name and, when that doesn't say, from
// a picture of it (see lookPrompt). A message only counts as being about the model when it
// is worded like an edit AND points at a noun that really is the model.

const EDIT_WORDING = /\b(?:make|edit|change|modify|alter|adjust|adapt|resize|scale|shrink|enlarge|stretch|widen|lengthen|shorten|trim|cut|split|slice|fit|fix|repair|rotate|flip|mirror|print|sort\s+out|work\s+on|update)\b/i;
const NOT_A_NOUN = new Set(["thing", "stuff", "one", "way", "same", "other", "next", "last", "first", "whole", "entire", "rest", "top", "bottom", "left", "right", "front", "back", "side", "half", "middle", "inside", "outside", "end", "part", "parts", "piece", "pieces", "average", "size", "sizes"]);

function singular(word: string): string { return word.replace(/(?:es|s)$/, ""); }

// Everyday words for the same kind of thing: a picture might be described as "a rectangular block"
// by someone who calls it "the box".
const SAME_THING = [
  ["box", "block", "cube", "cuboid", "brick", "slab", "rectangle", "rectangular"],
  ["ring", "band", "hoop", "loop"],
  ["stand", "holder", "mount", "bracket", "support", "rack", "cradle", "dock"],
  ["case", "enclosure", "housing", "shell", "cover", "lid", "casing"],
  ["cup", "mug", "tumbler", "beaker"],
  ["vase", "pot", "planter", "jar", "container"],
  ["figure", "figurine", "statue", "sculpture", "bust", "miniature", "toy"],
  ["plate", "tray", "dish", "board"],
  ["gear", "cog", "sprocket"],
  ["hook", "hanger", "clip", "clamp"],
].map(g => new Set(g.map(singular)));

// The words the open model can be called, from its name and what it looks like.
export function modelWords(...sources: (string | undefined)[]): Set<string> {
  const words = new Set<string>();
  for (const src of sources) {
    if (!src) continue;
    for (const w of src.replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase().split(/[^a-z0-9]+/)) {
      if (w.length >= 3 && !NOT_A_NOUN.has(w)) words.add(singular(w));
    }
  }
  for (const w of [...words]) for (const group of SAME_THING) if (group.has(w)) for (const other of group) words.add(other);
  return words;
}

export interface Referent { start: number; end: number; noun: string; first: boolean; }

// Every "this/the/that/my + noun" in the message, left to right. A phrase may run to three words
// ("the green lantern ring"), so each article gives up to three candidates, one ending at each word;
// `first` marks the one-word candidate, the word straight after the article.
export function referentsIn(message: string): Referent[] {
  const found: Referent[] = [];
  const article = /\b(?:this|that|the|my)\s+/gi;
  let a: RegExpExecArray | null;
  while ((a = article.exec(message))) {
    const from = a.index;
    let offset = a.index + a[0].length, tail = message.slice(offset), m: RegExpExecArray | null;
    for (let n = 1; n <= 3 && (m = /^([a-z][a-z'-]*)(\s+|$)/i.exec(tail)); n++) {
      const noun = m[1].replace(/'s$/i, "").toLowerCase();
      if (noun.length >= 3 && !NOT_A_NOUN.has(noun)) found.push({ start: from, end: offset + m[1].length, noun, first: n === 1 });
      offset += m[0].length; tail = tail.slice(m[0].length);
    }
  }
  return found;
}

export type ReferentCheck = { swapped: string } | { needsLook: true } | null;

// "make the ring fit a finger" -> "make it fit a finger", when "ring" is a word the model answers to.
// needsLook: the message is worded like an edit and points at some noun, but the model's name doesn't
// say whether that's it, so it's worth looking at a picture of the model to find out.
export function swapReferentForIt(message: string, known: Set<string>): ReferentCheck {
  if (!EDIT_WORDING.test(message)) return null;
  const refs = referentsIn(message);
  if (refs.length === 0) return null;
  const hits = refs.filter(r => known.has(singular(r.noun)));
  if (hits.length > 0) {
    const firstAt = Math.min(...hits.map(r => r.start));
    const hit = hits.filter(r => r.start === firstAt).sort((x, y) => y.end - x.end)[0];   // longest phrase ending at a known word
    return { swapped: message.slice(0, hit.start) + "it" + message.slice(hit.end) };
  }
  return refs.some(r => r.first) ? { needsLook: true } : null;
}

export function lookPrompt(fileName?: string): string {
  const named = fileName ? ` The file is called "${fileName}".` : "";
  return `These are renders of one 3D model file. The left picture is the whole file; the right one is its biggest single part, close up (or the whole file from above).
What is this model?${named} Reply with only a short noun phrase of under 10 words, such as "a ring" or "a phone stand". If the file holds several parts laid out on a flat plate, name the main part.`;
}

// The small vision model's answer, tidied into a short noun phrase ("" if it isn't usable).
export function cleanLook(raw: string): string {
  let t = (raw ?? "").split("\n").map(l => l.trim()).find(l => l.length > 0) ?? "";
  const trim = (x: string) => x.replace(/^["'`*\s]+|["'`*\s.]+$/g, "");
  t = trim(t).replace(/^(?:this|it)\s+(?:is|looks\s+like)\s+/i, "").replace(/^(?:the\s+)?model\s+is\s+/i, "");
  t = trim(t);
  return t.length >= 2 && t.length <= 80 ? t : "";
}

// "make this fit an average man's ring finger": a person's body, not a product with a stated size,
// and what decides the fit is an opening the tool can't measure or change.
export function isBodyTarget(target: string): boolean {
  return /\b(?:fingers?|thumbs?|hands?|wrists?|arms?|heads?|necks?|foot|feet|toes?|ankles?|waists?|legs?|hips?|ears?|nose|body|wearer|person|man|woman|men|women|kid|child|adult)(?:'s)?\b/i.test(target);
}

// ---------- a part picked in the viewer ----------

// What the page sends along with a message when something is picked: parts of one model and/or whole
// pieces of it (a ring on a print plate), in the order they were picked (the viewer numbers them 1, 2, 3).
// Nothing picked means the whole model, as always.
export interface PickedItem { scope: "part" | "piece"; id: number; }
export interface ModelSelection { modelId: string; items: PickedItem[]; }

// Which of the picked parts a message is about. "delete 1 and 3", "make part 2 20mm across" name some by their
// number; "make them 20mm across", "delete these", "both" mean all of them. `numbers` are the viewer's 1-based
// badge numbers, null for all. `text` is the message with that wording turned into "it" (or "this" after a
// delete), so the ordinary wording rules can read the rest. { problem } when it can't be understood.
export type PickWording = { text: string; numbers: number[] | null } | { problem: string };

const NUM_LIST = String.raw`\d{1,3}(?:\s*(?:,|&|\+|and|,\s*and)\s*#?\d{1,3})*`;
const EXPLICIT_PARTS = new RegExp(String.raw`(?:\b(?:parts?|numbers?|nos?\.?|picks?|items?)\s*#?|#)(${NUM_LIST})\b(?!\s*(?:mm|cm|m\b|in\b|inch|inches|%|percent))`, "gi");
// "put a 6mm hole in 1 and 2"
const HOLE_IN_PARTS = new RegExp(String.raw`\b(?:holes?|blocks?|cubes?|plates?|cylinders?|posts?|pegs?|pins?|rods?|balls?|spheres?)\s+(?:in|into|on|onto|to|through)\s+(${NUM_LIST})(?!\s*(?:mm|cm|m\b|in\b|inch|inches|%|percent|x\b|times))(?!\d)`, "i");
// "round the edges of 1 and 2"
const ROUND_IN_PARTS = new RegExp(String.raw`\b(?:edges?|corners?)\s+(?:of|on)\s+(${NUM_LIST})(?!\s*(?:mm|cm|m\b|in\b|inch|inches|%|percent|x\b|times))(?!\d)`, "i");
const BARE_PARTS = new RegExp(String.raw`\b(?:delete|remove|erase|make|set|scale|resize|change|grow|shrink|stretch|widen|lengthen)\s+(${NUM_LIST})(?!\s*(?:mm|cm|m\b|in\b|inch|inches|%|percent|x\b|times))(?!\d)`, "i");
const ALL_PARTS = new RegExp(String.raw`\b(?:all\s+of\s+(?:them|these|those)|all\s+(?:of\s+)?the\s+(?:selected|picked|highlighted|chosen)\s+${PART_WORDS}|(?:these|those)(?:\s+${PART_WORDS})?|(?:the\s+)?(?:selected|picked|highlighted|chosen)\s+${PART_WORDS}|them|both(?:\s+of\s+them)?|each(?:\s+one)?)\b`, "i");

const numbersOf = (list: string) => [...list.matchAll(/\d+/g)].map(m => parseInt(m[0], 10));

export function readPickWording(message: string, count: number): PickWording | null {
  const deleting = /^\s*(?:(?:ok(?:ay)?|now|please|can you|could you|just)\s+)*(?:delete|remove|erase|get\s+rid\s+of)\b/i.test(message);
  const it = deleting ? "this" : "it";

  // Wording that names parts in a relation to each other has its own order: "the gap between 1 and 2" (1 stays,
  // 2 moves); "make 2 and 3 the same diameter as 1" (1 is the model, 2 and 3 change).
  let relation: { text: string; numbers: number[] | null } | null = null;
  const between = message.match(BETWEEN_PARTS);
  const same = message.match(SAME_AS) ?? message.match(MATCHES);
  if (between) relation = { text: message.replace(between[0], "gap between them"), numbers: [parseInt(between[1], 10), parseInt(between[2], 10)] };
  else if (same) relation = { text: "match diameters", numbers: [parseInt(same[2], 10), ...numbersOf(same[1])] };
  else if (SAME_ALL.test(message)) relation = { text: "match diameters", numbers: null };
  if (relation) {
    const bad = (relation.numbers ?? []).find(n => n < 1 || n > count);
    if (bad !== undefined) {
      return { problem: count === 0 ? "Nothing is picked yet. Hover over the model and click a part, then Ctrl+click to add more (they get numbers 1, 2, 3)."
        : `There's no part ${bad} picked: you have ${count === 1 ? "1 picked (part 1)" : `${count} picked (parts 1 to ${count})`}.` };
    }
    return { text: relation.text, numbers: relation.numbers ? [...new Set(relation.numbers)] : null };
  }

  const explicit = [...message.matchAll(EXPLICIT_PARTS)];
  if (explicit.length > 1) return { problem: "Say one change at a time when they are different parts, for example \"make 1 20mm across\", then \"make 2 10mm across\"." };
  let numbers: number[] | null = null;
  let text = message;
  if (explicit.length === 1) {
    numbers = numbersOf(explicit[0][1]);
    text = message.replace(explicit[0][0], it);
  } else {
    const bare = message.match(BARE_PARTS) ?? message.match(HOLE_IN_PARTS) ?? message.match(ROUND_IN_PARTS);
    if (bare && numbersOf(bare[1]).every(n => n >= 1 && n <= Math.max(count, 9))) {   // single digits read as part numbers even past the count, so "make 7 ..." says there's no part 7
      numbers = numbersOf(bare[1]);
      text = message.replace(bare[0], bare[0].replace(bare[1], it));
    } else if (ALL_PARTS.test(message)) {
      text = message.replace(ALL_PARTS, it);       // all of them
    } else {
      return null;
    }
  }
  if (numbers) {
    const bad = numbers.find(n => n < 1 || n > count);
    if (bad !== undefined) {
      return { problem: count === 0 ? "Nothing is picked yet. Hover over the model and click a part, then Ctrl+click to add more (they get numbers 1, 2, 3)."
        : `There's no part ${bad} picked: you have ${count === 1 ? "1 picked (part 1)" : `${count} picked (parts 1 to ${count})`}.` };
    }
    numbers = [...new Set(numbers)];
  }
  return { text, numbers };
}

const POINTS_AT_PART = new RegExp(String.raw`\b(?:this|that|the)\s+(?:(?:selected|picked|highlighted|chosen|clicked)\s+)?${PART_WORDS}\b`, "i");

// "make this wall 10mm tall" -> "make it 10mm tall": with a part picked, "this wall" is the pick.
// null when the message doesn't point at a part. ("this diameter" is left to the diameter rule.)
export function pointedAtPart(message: string): string | null {
  if (!POINTS_AT_PART.test(message)) return null;
  return message.replace(POINTS_AT_PART, m => /diameter$/i.test(m) ? "the diameter" : "it");
}

// Does the message point at "this wall" and the like, with nothing picked to mean it? Only "this"
// and "that" count: they point at something, while "the hole" could be about anything.
const POINTS_HERE = new RegExp(String.raw`\b(?:this|that)\s+(?:(?:selected|picked|highlighted|chosen|clicked)\s+)?${PART_WORDS}\b`, "i");
export function pointsAtAPart(message: string): boolean {
  return EDIT_WORDING.test(message) && POINTS_HERE.test(message);
}

// Edits that can be given to a picked part, by name. The rest work on the whole model only.
const PART_EDITS = new Set(["scale-axis", "scale-factor", "scale-largest", "scale-diameter", "delete-part", "hole", "add", "round", "match-diameter", "gap"]);
// ...and these change the shape's faces, so each is its own operation given the picks, not a part edit.
const TARGETED = new Set(["hole", "add", "round", "match-diameter", "gap"]);
export const PART_EDIT_NAMES: ReadonlySet<string> = PART_EDITS;
export const looksLikeEdit = (message: string) => EDIT_WORDING.test(message) || /\b(?:delete|remove|erase|get\s+rid\s+of)\b/i.test(message);

// `numbers` are the badge numbers the message named (null: every picked part).
export function opsForSelection(ops: ToolOp[], sel: ModelSelection, numbers: number[] | null = null): { ops: ToolOp[] } | { problem: string } {
  if (ops.some(o => !PART_EDITS.has(o.name))) {
    return { problem: "That one works on the whole model, not a picked part. Double-click the model to pick all of it, then say it again." };
  }
  const chosen = (numbers ?? sel.items.map((_, i) => i + 1)).map(n => ({ n, item: sel.items[n - 1] }));
  if (chosen.length === 0 || chosen.some(c => !c.item)) return { problem: "Nothing is picked yet. Hover over the model and click a part first." };
  // The tool gets the picks as text: "part:<id>:<badge number>,piece:<id>:<badge number>".
  const targets = chosen.map(c => `${c.item.scope}:${c.item.id}:${c.n}`).join(",");
  // A hole changes the shape's faces, so it is its own operation (given the picks) rather than a part edit.
  return { ops: ops.map(o => TARGETED.has(o.name)
    ? { name: o.name, params: { targets, ...o.params }, say: o.say }
    : { name: "part-op", params: { targets, inner: o.name, ...o.params }, say: o.say }) };
}

// ---------- answering "which half should I keep?" ----------

// The question is asked when someone says "cut it in half". The natural answer is just "bottom half"
// or "the top", which on its own isn't a command, so the reply is read as one when it follows the question.
export const WHICH_HALF_QUESTION = /^Which half should I keep\?/;
export function answerToWhichHalf(text: string): string | null {
  const t = text.trim().toLowerCase().replace(/[.!]+$/, "");
  if (/^(?:ok(?:ay)?[, ]+)?(?:both(?: of them| halves)?|split(?: it)?|each|both sides)$/.test(t)) return "split it in half";
  const m = t.match(/^(?:ok(?:ay)?[, ]+)?(?:(?:keep|take|give me|i(?:'d| would)? (?:want|like)|just|only)\s+)?(?:the\s+)?(top|bottom|upper|lower|left|right|front|back|rear)(?:\s+(?:half|part|side|one|section))?$/);
  if (!m) return null;
  const side = ({ upper: "top", lower: "bottom", rear: "back" } as Record<string, string>)[m[1]] ?? m[1];
  return `keep the ${side} half`;
}

// ---------- the chat model offering edits the tool never makes ----------

// The general chat model can't edit a model: the edit tool answers by itself when a change is
// worded plainly, and it didn't. But with a model open the chat model has said "Want me to do
// that now?", and a "yes" then does nothing. A reply whose last sentence offers an edit has that
// sentence swapped for how to ask. null when the reply doesn't end in such an offer.
const OFFER_OPENING = /^(?:and\s+|so\s+)?(?:want|would you like|shall i|should i|do you want|do you need|ready for me)\b/i;
const OFFERED_EDIT = /\b(?:do that|do it|go ahead|proceed|apply (?:it|that|this)|resize|scale|shrink|enlarge|cut|trim|split|adjust|edit|repair|flatten|rotate|flip|mirror|stretch|widen|increase|decrease)\b/i;
const OFFERED_SOMETHING_ELSE = /\b(?:new|generate|picture|image|3d model of|search|look\s+up|remember|print|slice)\b/i;

export function replaceEditOffer(reply: string): string | null {
  const parts = reply.trim().split(/(?<=[.!?])\s+/);
  const last = parts[parts.length - 1] ?? "";
  if (!/\?\s*$/.test(last) || !OFFER_OPENING.test(last) || !OFFERED_EDIT.test(last) || OFFERED_SOMETHING_ELSE.test(last)) return null;
  parts[parts.length - 1] = 'Say exactly what to change, like "make it 10% bigger" or "make it 330mm long", and I\'ll do it.';
  return parts.join(" ");
}

// ---------- looking up the size of the thing it has to fit ----------

export interface SearchSnippet { title: string; description: string; url: string; }
export interface ObjectSize { product: string; dimsMm: [number, number, number]; source: string; }

export function sizePrompt(target: string, results: SearchSnippet[]): string {
  const listed = results.map((r, i) => `${i + 1}. ${r.title} - ${r.description} (${r.url})`).join("\n");
  return `You are reading web search results to find the physical size of: "${target}".

${listed}

Reply with ONLY JSON like {"found": true, "product": "full product name", "values": [length, width, height], "unit": "mm"}.
"values" must be the three numbers exactly as written in the results, with 0 for any that are missing; "unit" is mm, cm or in.
Use only sizes the results state for this exact product. If they don't, reply {"found": false}.`;
}

const TO_MM: Record<string, number> = { mm: 1, cm: 10, in: 25.4 };

// The small model can invent numbers, so an answer only counts when every number
// it gives literally appears in the search results it was shown.
export function checkSizeAnswer(raw: string, results: SearchSnippet[]): ObjectSize | null {
  const json = raw.match(/\{[\s\S]*\}/);
  if (!json) return null;
  let a: any;
  try { a = JSON.parse(json[0]); } catch { return null; }
  if (!a || a.found !== true || !Array.isArray(a.values) || a.values.length !== 3) return null;
  const unit = String(a.unit ?? "").toLowerCase();
  if (!(unit in TO_MM)) return null;
  const values = a.values.map(Number);
  if (values.some((v: number) => !Number.isFinite(v) || v < 0)) return null;
  const given = values.filter((v: number) => v > 0);
  if (given.length < 2) return null;
  const text = results.map(r => `${r.title} ${r.description}`).join(" ").replace(/,(?=\d{3}\b)/g, "");
  const appears = (v: number) => new RegExp(String.raw`(?<![\d.])${String(v).replace(".", "\\.")}(?![\d])`).test(text);
  if (!given.every(appears)) return null;
  const mm = values.map((v: number) => Math.round(v * TO_MM[unit] * 10) / 10);
  if (mm.some((v: number) => v !== 0 && (v < 5 || v > 2000))) return null;
  const product = String(a.product ?? "").trim().slice(0, 100);
  if (!product) return null;
  const hit = results.find(r => r.url) ;
  let source = "";
  try { source = hit ? new URL(hit.url).hostname.replace(/^www\./, "") : ""; } catch { /* no usable url */ }
  return { product, dimsMm: [mm[0], mm[1], mm[2]], source };
}

// ---------- putting a hole in it ----------

export const HOLE_QUESTION = /^How wide should the hole be\?/;
const HOLE_ASK = 'How wide should the hole be? Say a size, like "10mm". I haven\'t changed anything yet.';
const HOLE_VERBS = String.raw`(?:drill|bore|punch|poke|put|make|cut|add|place|create|give|need|want|has|have|with|get)`;

// "put a 10mm hole in the middle", "drill a hole through it", "make a 6mm hole 10mm deep from the bottom".
// One round hole in the middle: of the model, or of a picked flat face, round section or piece.
// Returns null when the message isn't asking for a new hole.
function parseHole(c: string, copy: boolean | null): ModelCommand | null {
  // Heard as "hold" by the microphone: "add a hold in the middle".
  c = c.replace(/\bholds?\b(?=(?:\s+\S+){0,4}?\s+(?:in|through)\s+(?:the\s+)?(?:middle|cent(?:er|re))\b)/g, m => m.replace("hold", "hole"));
  if (!/\b(?:holes?|bores?|drill(?:ed|ing)?)\b/.test(c)) return null;
  if (/\b(?:fill|repair|close|patch|fix|heal|plug|seal)\b|\bhole\s*punch/.test(c)) return null;
  const wantsNew =
    /\bdrill\b/.test(c) ||
    new RegExp(String.raw`\b${HOLE_VERBS}\b.*\b(?:an?|another|one)\s+(?:[\w.-]+\s+){0,3}?(?:holes?|bores?)\b`).test(c) ||
    new RegExp(String.raw`\b${HOLE_VERBS}\b.*\bholes\b`).test(c) ||
    new RegExp(String.raw`\b${HOLE_VERBS}\b.*\d\s*(?:${UNIT})?\s*(?:wide\s+|across\s+|(?:in\s+)?diameter\s+)?(?:holes?|bores?)\b`).test(c);
  if (!wantsNew) return null;
  const say = (text: string): ModelCommand => ({ kind: "ask", ops: [], copy: null, unclear: [], question: text });
  if (/\b(?:corners?|each|every|grid|pattern|rows?|array|near|next\s+to|beside|off[\s-]?cent(?:er|re)|(?:two|three|four|five|six|eight|[2-9])\s+(?:\w+\s+)?holes|holes)\b/.test(c)) {
    return say('I can put one round hole in the middle of the model, or in the middle of a picked flat face, round section or piece, like "put a 10mm hole in the middle". Holes in corners, rows or other spots, and several at once, aren\'t something I can place yet. I haven\'t changed anything.');
  }

  let rest = c;
  let depth: number | undefined;
  const dm = rest.match(new RegExp(String.raw`${NUM}\s*${UNIT}?\s*(?:deep|depth|in\s+depth)\b|\b(?:depth|deep)\s+(?:of\s+|is\s+)?${NUM}\s*${UNIT}?`));
  if (dm) {
    depth = dm[1] !== undefined ? toMm(parseFloat(dm[1]), dm[2]) : toMm(parseFloat(dm[3]), dm[4]);
    rest = rest.replace(dm[0], " ");
  }
  let mm: number | undefined;
  let m = rest.match(new RegExp(String.raw`\bradius\s+(?:of\s+)?${NUM}\s*${UNIT}?`));
  if (m) mm = 2 * toMm(parseFloat(m[1]), m[2]);
  else if ((m = rest.match(new RegExp(String.raw`${NUM}\s*${UNIT}?\s*(?:wide|across|(?:in\s+)?diameter|dia)?\s*(?:holes?|bores?)\b`)))) mm = toMm(parseFloat(m[1]), m[2]);
  else if ((m = rest.match(new RegExp(String.raw`\b(?:diameter|dia|width|size)\s+(?:of\s+|is\s+)?${NUM}\s*${UNIT}?`)))) mm = toMm(parseFloat(m[1]), m[2]);
  else if ((m = rest.match(new RegExp(String.raw`${NUM}\s*${UNIT}\s*(?:wide|across|(?:in\s+)?diameter)\b`)))) mm = toMm(parseFloat(m[1]), m[2]);
  if (mm === undefined || !(mm > 0)) return say(HOLE_ASK);

  // Which way: "front to back" / "side to side" / "from the bottom"; otherwise top to bottom.
  const params: Record<string, string | number> = { mm: Math.round(mm * 100) / 100 };
  const from = c.match(/\bfrom\s+(?:the\s+)?(top|above|bottom|underneath|below|underside|front|back|rear|left|right|side)\b/);
  const FROM: Record<string, [string, string]> = { top: ["z", "max"], above: ["z", "max"], bottom: ["z", "min"], underneath: ["z", "min"], below: ["z", "min"], underside: ["z", "min"], front: ["y", "min"], back: ["y", "max"], rear: ["y", "max"], left: ["x", "min"], right: ["x", "max"], side: ["x", "max"] };
  if (from) { [params.axis, params.side] = FROM[from[1]]; }
  else if (/\bfront\s+to\s+back\b|\bback\s+to\s+front\b|\bthrough\s+the\s+(?:front|back)\b/.test(c)) params.axis = "y";
  else if (/\bside\s+to\s+side\b|\bleft\s+to\s+right\b|\bright\s+to\s+left\b|\bthrough\s+the\s+side/.test(c)) params.axis = "x";
  if (depth !== undefined) params.depth = Math.round(depth * 100) / 100;
  const how = depth !== undefined ? ` ${params.depth} mm deep` : "";
  return { kind: "edit", ops: [{ name: "hole", params, say: `cut a ${params.mm} mm hole${how} in the middle` }], copy, unclear: [] };
}

// Answer to "How wide should the hole be?": a bare size ("8mm", "make it 8", "about 6 mm") joined onto
// the original request, so it keeps what it said about depth and direction.
export function answerToHoleSize(text: string, original: string): string | null {
  const t = text.trim().toLowerCase().replace(/[.!]+$/, "");
  const m = t.match(new RegExp(String.raw`^(?:ok(?:ay)?[, ]+)?(?:(?:make it|let's say|lets say|about|around|maybe|say|just|like)\s+)*${NUM}\s*${UNIT}?(?:\s+(?:wide|across|in\s+diameter|diameter|please))*$`));
  if (!m) return null;
  const mm = toMm(parseFloat(m[1]), m[2]);
  return `${original.replace(/[.!?]+$/, "")}, ${Math.round(mm * 100) / 100}mm wide`;
}

// ---------- relating picked parts to each other ----------

const NOT_A_SIZE = String.raw`(?!\s*(?:mm|cm|m\b|in\b|inch|inches|%|percent|x\b|times))`;
// "the gap between 1 and 2", "the distance between part 1 and part 2"
const BETWEEN_PARTS = new RegExp(String.raw`\b(?:gap|distance|space|spacing|separation|clearance)\s+(?:between|from)\s+(?:parts?\s+|numbers?\s+|#)?(\d{1,3})\s*(?:and|&|to|,)\s*(?:parts?\s+|numbers?\s+|#)?(\d{1,3})\b${NOT_A_SIZE}`, "i");
// "make 1 the same diameter as 2", "make 2 and 3 the same size as 1", "make 1 match 2"
const SAME_AS = new RegExp(String.raw`\b(?:make|set|get)\s+(${NUM_LIST})\s+(?:the\s+)?(?:same|equal)(?:\s+(?:diameter|size|width))?\s+(?:as|to)\s+(?:part\s+|number\s+|#)?(\d{1,3})\b`, "i");
const MATCHES = new RegExp(String.raw`\b(?:make|set)\s+(${NUM_LIST})\s+match\s+(?:part\s+|number\s+|#)?(\d{1,3})\b`, "i");
// "make them all the same diameter": the first one picked is the model
const SAME_ALL = /\b(?:make|set)\s+(?:them|these|those|both(?:\s+of\s+them)?|all\s+of\s+them)(?:\s+all)?\s+(?:the\s+)?(?:same|equal)(?:\s+(?:diameter|size|width))?\b(?!\s+as)/i;

const GAP_ASK = 'What should the gap be? Say a size, like "make the gap between 1 and 2 20mm" (the second one moves), or "make it 5mm bigger". I haven\'t changed anything yet.';

function parseRelation(c: string, copy: boolean | null): ModelCommand | null {
  if (/^(?:ok(?:ay)?\s+)?match diameters?$/.test(c)) {
    return { kind: "edit", ops: [{ name: "match-diameter", params: {}, say: "matched the diameters" }], copy, unclear: [] };
  }
  const gapWord = /\b(?:gap|distance|space|spacing|separation|clearance)\s+between\s+(?:it|them|these|those|both)\b/.test(c);
  const apart = new RegExp(String.raw`\b(?:it|them|these|those|both)\s+${NUM}\s*${UNIT}?\s+apart\b`).test(c);
  if (!gapWord && !apart) return null;
  const grow = c.match(new RegExp(String.raw`${NUM}\s*${UNIT}?\s*(?:bigger|wider|larger|more|longer|greater|further|extra)\b`));
  const shrink = c.match(new RegExp(String.raw`${NUM}\s*${UNIT}?\s*(?:smaller|less|narrower|tighter|shorter|closer)\b`));
  const plain = c.match(new RegExp(String.raw`${NUM}\s*${UNIT}?`));
  const pick = grow ?? shrink ?? plain;
  if (!pick) return { kind: "ask", ops: [], copy: null, unclear: [], question: GAP_ASK };
  const mm = toMm(parseFloat(pick[1]), pick[2]);
  const params = grow ? { mode: "add", value: r2(mm) } : shrink ? { mode: "add", value: -r2(mm) } : { mode: "set", value: r2(mm) };
  return { kind: "edit", ops: [{ name: "gap", params, say: `changed the gap by ${params.value} mm` }], copy, unclear: [] };
}

// ---------- adding a shape, and rounding the edges ----------

export const ADD_QUESTION = /^What size should the (?:block|cylinder|ball) be\?/;
export const ROUND_QUESTION = /^How much should the edges be rounded\?/;
const ROUND_ASK = 'How much should the edges be rounded? Say a size, like "2mm" (the radius of the curve). I haven\'t changed anything yet.';

type Shape = "box" | "cylinder" | "sphere";
const SHAPE_WORDS: [RegExp, Shape][] = [
  [/\b(?:cubes?|boxe?s?|blocks?|cuboids?|plates?|slabs?|sheets?|pads?|bricks?)\b/, "box"],
  [/\b(?:cylinders?|posts?|pegs?|pins?|rods?|poles?|boss(?:es)?|discs?|disks?|pillars?|columns?|studs?|standoffs?|dowels?)\b/, "cylinder"],
  [/\b(?:spheres?|balls?)\b/, "sphere"],
];
const PLACE_SIDES: Record<string, [string, string]> = { top: ["z", "max"], above: ["z", "max"], bottom: ["z", "min"], underneath: ["z", "min"], below: ["z", "min"], underside: ["z", "min"], under: ["z", "min"], front: ["y", "min"], back: ["y", "max"], rear: ["y", "max"], left: ["x", "min"], right: ["x", "max"], side: ["x", "max"] };
const SHAPE_ASK: Record<Shape, string> = {
  box: 'What size should the block be? Say how big it is across the face and how far it sticks out, like "30 x 30 x 5mm". I haven\'t changed anything yet.',
  cylinder: 'What size should the cylinder be? Say its width and height, like "10mm wide, 20mm tall". I haven\'t changed anything yet.',
  sphere: 'What size should the ball be? Say how wide it is, like "12mm". I haven\'t changed anything yet.',
};
const r2 = (v: number) => Math.round(v * 100) / 100;

// "add a 20mm cylinder on top", "stick a 30 x 30 x 5mm plate on the bottom", "put a 12mm ball on the right side".
// A block, a cylinder or a ball joined on at the middle of a side, or of a picked face, section or piece.
function parseAdd(c: string, copy: boolean | null): ModelCommand | null {
  if (!/\b(?:add|attach|stick|put|place|glue|mount|build|bolt|tack|fix)\b/.test(c)) return null;
  if (/\b(?:holes?|bores?)\b/.test(c)) return null;
  const shape = SHAPE_WORDS.find(([re]) => re.test(c))?.[1];
  if (!shape) return null;
  const side = c.match(/\b(?:on|at|onto|to|along|against|under|in)\s+(?:the\s+)?(top|bottom|underneath|underside|below|above|left|right|front|back|rear|side)\b/) ?? c.match(/\b(top|bottom|underneath|underside)\b/);
  const aimed = side || new RegExp(String.raw`\b(?:on|onto|to|against)\s+${REF}\b`).test(c);
  if (!aimed) return null;
  const say = (text: string): ModelCommand => ({ kind: "ask", ops: [], copy: null, unclear: [], question: text });

  const U = String.raw`(?:\s*${UNIT})?`;
  const X = String.raw`\s*(?:x|×|by|\*)\s*`;
  const dm = c.match(new RegExp(String.raw`${NUM}${U}${X}${NUM}${U}(?:${X}${NUM}${U})?`));
  let xs: number[] = [];
  if (dm) {
    const common = dm[6] ?? dm[4] ?? dm[2];
    xs = [unitMm(dm[1], dm[2], common), unitMm(dm[3], dm[4], common), unitMm(dm[5], dm[6], common)].filter((v): v is number => v !== undefined);
  }
  const named = (words: string): number | undefined => {
    const m = c.match(new RegExp(String.raw`${NUM}${U}\s*(?:${words})\b|\b(?:${words})\s+(?:of\s+|is\s+)?${NUM}${U}`));
    return m ? (m[1] !== undefined ? toMm(parseFloat(m[1]), m[2]) : toMm(parseFloat(m[3]), m[4])) : undefined;
  };
  const wide = named("wide|across|in\\s+diameter|diameter|dia|width");
  const tall = named(shape === "cylinder" ? "tall|high|long|height|length" : "tall|high|thick|thickness|height");
  const deep = named("deep|depth|long|length");
  const radius = (() => { const m = c.match(new RegExp(String.raw`\bradius\s+(?:of\s+)?${NUM}${U}`)); return m ? 2 * toMm(parseFloat(m[1]), m[2]) : undefined; })();
  const word = SHAPE_WORDS.find(([, s]) => s === shape)![0].source.replace(/^\\b\(\?:/, "(?:").replace(/\)\\b$/, ")");
  const leadM = c.match(new RegExp(String.raw`${NUM}\s*${UNIT}?\s+(?:[\w-]+\s+){0,2}?${word}\b`)) ?? c.match(new RegExp(String.raw`,\s*${NUM}\s*${UNIT}?\s*(?:wide|across|diameter)?\s*$`));
  const lead = leadM && !dm ? toMm(parseFloat(leadM[1]), leadM[2]) : undefined;

  const params: Record<string, string | number> = { shape };
  let how: string;
  if (shape === "box") {
    let a: number | undefined, b: number | undefined, h: number | undefined;
    if (xs.length === 3) [a, b, h] = xs;
    else if (xs.length === 2) { [a, b] = xs; h = tall; }
    else if (wide !== undefined && deep !== undefined) { a = wide; b = deep; h = tall; }
    else if (lead !== undefined && /\b(?:cubes?|boxe?s?|blocks?|bricks?)\b/.test(c) && !/\b(?:plates?|slabs?|sheets?|pads?)\b/.test(c)) { a = b = h = lead; }
    if (a === undefined || b === undefined || h === undefined) return say(SHAPE_ASK.box);
    Object.assign(params, { a: r2(a), b: r2(b), c: r2(h) });
    how = `${r2(a)} x ${r2(b)} x ${r2(h)} mm block`;
  } else if (shape === "cylinder") {
    const d = wide ?? radius ?? (xs.length >= 2 ? xs[0] : lead);
    const h = tall ?? (xs.length >= 2 ? xs[1] : undefined) ?? d;     // no height said: as tall as it is wide
    if (d === undefined || h === undefined) return say(SHAPE_ASK.cylinder);
    Object.assign(params, { d: r2(d), h: r2(h) });
    how = `${r2(d)} mm wide, ${r2(h)} mm tall cylinder`;
  } else {
    const d = wide ?? radius ?? lead ?? (xs.length ? xs[0] : undefined);
    if (d === undefined) return say(SHAPE_ASK.sphere);
    params.d = r2(d);
    how = `${r2(d)} mm ball`;
  }
  if (side) { [params.axis, params.side] = PLACE_SIDES[side[1]]; }
  return { kind: "edit", ops: [{ name: "add", params, say: `added a ${how}` }], copy, unclear: [] };
}

function unitMm(value: string | undefined, unit: string | undefined, fallbackUnit: string | undefined): number | undefined {
  return value === undefined ? undefined : toMm(parseFloat(value), unit ?? fallbackUnit);
}

// "round the edges by 2mm", "fillet it 3mm", "put a 2mm radius on the corners", "make the edges rounded".
// The outside edges and corners of the whole model, or of each picked piece.
function parseRound(c: string, copy: boolean | null): ModelCommand | null {
  const wants =
    /\b(?:round(?:ed)?(?:\s+(?:off|out|over|up))?|fillet(?:s|ed)?|smooth(?:en|ed)?|soften(?:ed)?|curve|curved|radius)\b[^.]*\b(?:edges?|corners?)\b/.test(c) ||
    /\b(?:edges?|corners?)\b[^.]*\b(?:rounded|round|smooth|smoother|curved|softer|fillet\w*)\b/.test(c) ||
    new RegExp(String.raw`\bround\s+${REF}\s+off\b|\bfillet\s+${REF}\b|\bput\s+(?:a\s+)?(?:${NUM}\s*${UNIT}?\s*)?fillets?\b`).test(c);
  if (!wants) return null;
  if (/\b(?:holes?|bores?|chamfer|bevel)\b/.test(c)) return null;
  const m = c.match(new RegExp(String.raw`\bradius\s+(?:of\s+)?${NUM}\s*${UNIT}?`))
    ?? c.match(new RegExp(String.raw`${NUM}\s*${UNIT}?\s*(?:radius|fillets?|round(?:ing)?|curves?)\b`))
    ?? c.match(new RegExp(String.raw`\b(?:by|of|with|to|at|about)\s+(?:a\s+)?${NUM}\s*${UNIT}?`))
    ?? c.match(new RegExp(String.raw`${NUM}\s*${UNIT}`));
  const mm = m ? toMm(parseFloat(m[1]), m[2]) : undefined;
  if (mm === undefined || !(mm > 0)) return { kind: "ask", ops: [], copy: null, unclear: [], question: ROUND_ASK };
  return { kind: "edit", ops: [{ name: "round", params: { mm: r2(mm) }, say: `rounded the edges by ${r2(mm)} mm` }], copy, unclear: [] };
}

const WORDS_IN_SIZE = /\b(?:ok(?:ay)?|make it|about|around|maybe|say|let's say|lets say|just|like|mm|cm|millimet\w*|centimet\w*|m|in|inch(?:es)?|wide|tall|high|long|deep|across|diameter|thick|thickness|width|height|by|and|radius|please)\b/g;
function bareSize(text: string): string | null {
  const t = text.trim().toLowerCase().replace(/[.!]+$/, "");
  const rest = t.replace(/(\d)\s*(?:millimet\w*|centimet\w*|mm|cm|m|in(?:ch(?:es)?)?)\b/g, "$1 ").replace(WORDS_IN_SIZE, " ");   // "5mm" has no word break between 5 and mm
  return /\d/.test(rest) && /^[\d\s.,x×*]+$/.test(rest) ? t : null;
}
// Answers to "What size should the block be?" and "How much should the edges be rounded?": a bare size joined
// onto the original request, so it keeps what that said about where.
export function answerToAddSize(text: string, original: string): string | null {
  const t = bareSize(text);
  return t ? `${original.replace(/[.!?]+$/, "")}, ${t}` : null;
}
export function answerToRoundSize(text: string, original: string): string | null {
  const t = bareSize(text);
  const m = t?.match(new RegExp(String.raw`^[^\d]*${NUM}\s*${UNIT}?\s*$`));
  return m ? `${original.replace(/[.!?]+$/, "")}, ${r2(toMm(parseFloat(m[1]), m[2]))}mm radius` : null;
}

// Things people ask of a model that these tools can't do: reshaping it into
// something else, making it fit a named object, adding holes or text, rounding
// edges. Only checked once nothing above understood the message, and only on
// wording that is clearly about the model, so ordinary chat is left alone.
function asksForSomethingBeyondEditing(m: string): ModelCommand | null {
  const cannot = (topic: "fit" | "other", target?: string): ModelCommand => ({ kind: "cannot", ops: [], copy: null, unclear: [], topic, ...(target ? { target } : {}) });
  if (new RegExp(String.raw`\b(?:make|get|have|let)\s+${REF}\s+(?:to\s+)?fit\b|\b(?:adapt|adjust|edit|modify|change|alter|resize|scale|tweak)\s+${REF}\s+(?:to|so\s+(?:it|that))\s+(?:fit|work)`).test(m)) return cannot("fit", fitTargetOf(m));
  if (
    new RegExp(String.raw`\b(?:turn|convert|change|reshape|redesign|morph|transform|rework|remodel)\s+${REF}\s+into\b`).test(m) ||
    /\b(?:edit|modify|change|adapt|alter|rework|redo)\s+(?:this|the)\s+(?:file|model|part|mesh|stl)\s+(?:so|to|into)\b/.test(m) ||
    /\b(?:drill|carve|engrave|emboss|fillet|chamfer|bevel|hollow(?:\s+(?:it\s+)?out)?|round\s+(?:off|the)\s+(?:the\s+)?(?:corners?|edges?)|(?:add|put|make|cut)\s+(?:a\s+|some\s+|the\s+)?(?:holes?|slots?|screw\s+holes?|threads?|ribs?)|(?:thicker|thinner)\s+walls?|walls?\s+(?:thicker|thinner))\b/.test(m)
  ) return cannot("other");
  return null;
}

export function parseModelCommand(message: string): ModelCommand | null {
  const m = message.toLowerCase().replace(/[“”]/g, '"').replace(/[’‘]/g, "'").replace(/\s+/g, " ").trim();
  if (!m) return null;

  if (/^(?:undo|revert)(?:\s+(?:that|it|the\s+(?:last\s+)?(?:edit|change)|the\s+last\s+one))?\s*[.!]?$/.test(m)) {
    return { kind: "undo", ops: [], copy: null, unclear: [] };
  }

  if (new RegExp(String.raw`\b(?:send|import|open|put|bring|load)\s+${REF}\s+(?:in(?:to)?|to|over\s+to)\s+fusion(?:\s*360)?\b`).test(m)) {
    return { kind: "fusion", ops: [], copy: null, unclear: [] };
  }

  // Slice it for the printer (and offer to hand it off). The wording has to name the
  // model or be just the verb, so "print the invoice" or "is it printable?" never match.
  const LEAD = String.raw`(?:(?:ok(?:ay)?|now|please|can you|could you|would you|let's|lets|i want to|i'd like to|i would like to|go ahead and)\s+)*`;
  const PRINT_TAIL = String.raw`(?:\s+(?:now|please|for me|for the printer|on the printer|on my printer|for printing))*\s*[.!?]?$`;
  if (
    new RegExp(String.raw`^${LEAD}(?:print|slice|3d[\s-]?print)\s+${REF}${PRINT_TAIL}`).test(m) ||
    new RegExp(String.raw`^${LEAD}(?:print|slice)${PRINT_TAIL}`).test(m) ||
    new RegExp(String.raw`\bsend\s+${REF}\s+to\s+(?:the\s+|my\s+)?(?:3d\s+)?printer\b`).test(m) ||
    new RegExp(String.raw`\b(?:get|prepare|make)\s+${REF}\s+ready\s+(?:to|for)\s+(?:print|printing)\b|\bprepare\s+${REF}\s+for\s+printing\b`).test(m) ||
    /\bhow\s+long\s+(?:would|will|does|do)\s+(?:it|this|that)\s+(?:take\s+)?to\s+print\b|\bhow\s+much\s+(?:filament|plastic|material)\s+(?:would|will|does)\b/.test(m)
  ) {
    return { kind: "print", ops: [], copy: null, unclear: [] };
  }

  const dl = m.match(new RegExp(String.raw`\b(?:export|download|save|give\s+me)\s+${REF}\s+(?:as|in)\s+(?:an?\s+)?(stl|obj|ply|glb)\b`));
  if (dl) return { kind: "download", ops: [], copy: null, unclear: [], format: dl[1] };

  if (new RegExp(String.raw`\bhow\s+(?:big|large|tall|wide|long|high|deep|heavy)\s+is\s+${REF}\b|\bwhat(?:'s|\s+is|\s+are)\s+(?:its|the)\s+(?:size|dimensions?|measurements?)\b|\bis\s+${REF}\s+(?:watertight|printable|solid|manifold|a\s+closed\s+solid)\b|\b(?:check|analy[sz]e|measure|inspect)\s+${REF}\b|\bhow\s+many\s+(?:triangles|faces|polygons)\b`).test(m)) {
    return { kind: "info", ops: [], copy: null, unclear: [] };
  }

  const copy = COPY_WORDS.test(m) ? true : DIRECT_WORDS.test(m) ? false : null;
  const cleaned = m.replace(COPY_WORDS, " ").replace(DIRECT_WORDS, " ");

  // "Cut it in half" doesn't say which half to keep. Asking beats guessing: the
  // old guess (both halves, laid side by side) doubled the width. Saying "split"
  // or "lay them flat" still gives both halves.
  if (
    new RegExp(String.raw`\b(?:cut|slice|chop|saw)\s+${REF}\s+(?:in\s+(?:half|two)|into\s+(?:two|halves|2))\b`).test(cleaned) &&
    !/\b(?:split|side\s+by\s+side|lay|laid|flat|both|each)\b/.test(cleaned)
  ) {
    return {
      kind: "ask", ops: [], copy: null, unclear: [],
      question: 'Which half should I keep? Say "keep the top half" (or bottom, left, right, front or back), or say "split it in half" to get both halves laid out side by side. I haven\'t changed anything yet.',
    };
  }

  // "delete this", "remove this wall", "get rid of the selected part": only means something with a part
  // picked (the server asks for a pick otherwise), and never "delete it", which could mean the whole model.
  if (new RegExp(String.raw`^(?:(?:ok(?:ay)?|now|please|can you|could you|just)\s+)*(?:delete|remove|erase|get\s+rid\s+of)\s+(?:this|that|the\s+(?:selected|picked|highlighted|chosen)|the\s+selection)(?:\s+${PART_WORDS})?(?:\s+(?:please|now))?\s*[.!?]?$`).test(cleaned)) {
    return { kind: "edit", ops: [{ name: "delete-part", params: {}, say: "removed it" }], copy, unclear: [] };
  }

  const related = parseRelation(cleaned, copy);
  if (related) return related;
  const hole = parseHole(cleaned, copy);
  if (hole) return hole;
  const added = parseAdd(cleaned, copy);
  if (added) return added;
  const rounded = parseRound(cleaned, copy);
  if (rounded) return rounded;

  const ops: ToolOp[] = [];
  const unclear: string[] = [];
  const clauses = clausesOf(cleaned);
  // Clauses are tried whole first, so "cut it in half" stays together; a message
  // that does not split into understood parts is also tried as one piece.
  for (const clause of clauses) {
    const op = parseClause(clause);
    if (op) ops.push(op);
    else if (clause.length > 3 && !/^(?:please|can you|could you|would you|just|now|ok(?:ay)?|and|it|the model)$/.test(clause)) unclear.push(clause);
  }
  if (ops.length === 0) {
    const whole = parseClause(cleaned);
    if (whole) return { kind: "edit", ops: [whole], copy, unclear: [] };
    return asksForSomethingBeyondEditing(m);
  }
  // Pieces like "please" or "can you make it 10mm taller" are not worth reporting.
  const worth = unclear.filter(u => !/\b(?:lay|laid|side\s+by\s+side)\b/.test(u) && /\d|\b(?:cut|rotate|mirror|scale|taller|wider|bigger|smaller|flip|flat)/.test(u));
  return { kind: "edit", ops, copy, unclear: worth };
}

// ---------- file names ----------

export const MODEL_EXTENSIONS = [".stl", ".obj", ".glb", ".gltf", ".ply", ".3mf", ".off"];

export function safeModelName(name: string): { base: string; ext: string } | null {
  const file = path.basename(String(name).replace(/\\/g, "/"));
  const ext = path.extname(file).toLowerCase();
  if (!MODEL_EXTENSIONS.includes(ext)) return null;
  const base = file.slice(0, file.length - ext.length).replace(/[^\w .()+-]/g, "_").trim().slice(0, 80) || "model";
  return { base, ext };
}

export function nextCopyName(subject: string): string {
  const m = subject.match(/^(.*) \(edited(?: (\d+))?\)$/);
  if (!m) return `${subject} (edited)`;
  return `${m[1]} (edited ${m[2] ? parseInt(m[2], 10) + 1 : 2})`;
}
