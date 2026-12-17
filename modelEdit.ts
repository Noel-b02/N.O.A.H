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
}

const REF = String.raw`(?:it|this|that|the\s+(?:model|part|mesh|thing|object|file|print))`;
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

// Things people ask of a model that these tools can't do: reshaping it into
// something else, making it fit a named object, adding holes or text, rounding
// edges. Only checked once nothing above understood the message, and only on
// wording that is clearly about the model, so ordinary chat is left alone.
function asksForSomethingBeyondEditing(m: string): ModelCommand | null {
  const cannot = (topic: "fit" | "other"): ModelCommand => ({ kind: "cannot", ops: [], copy: null, unclear: [], topic });
  if (new RegExp(String.raw`\b(?:make|get|have|let)\s+${REF}\s+(?:to\s+)?fit\b|\b(?:adapt|adjust)\s+${REF}\s+(?:to|so\s+(?:it|that))\s+(?:fit|work)`).test(m)) return cannot("fit");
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
