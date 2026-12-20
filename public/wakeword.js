// Wake word "Noah": the two pure pieces the page uses (see "Wake word" in index.html).
//
//  1. createGate(): a cheap voice-activity gate. It is fed the loudness of each short slice of microphone
//     sound and says when an utterance starts and ends, learning the room's background level as it goes.
//     Nothing is sent anywhere until it says an utterance ended, so quiet rooms cost nothing.
//  2. findWake(text): did the words heard (a short burst, turned into text by the speech service) start
//     with "Noah" (or "hey Noah"), or end with it? If so, what came after is the command.
//
// A plain script (no imports) so the page loads it with a <script> tag and scripts/wakecheck.ts can load
// the same file under node.
(function (root) {
  // ---- 1. voice-activity gate -------------------------------------------------------------------------
  // feed(rms, nowMs) is called once per slice. It returns null, or one of:
  //   "start"   speech began (the caller then starts keeping the sound, plus a little from just before)
  //   "end"     the speaker stopped: send what was kept
  //   "discard" it was only a click or a bump: throw what was kept away
  function createGate(options) {
    var o = options || {};
    var minLevel = o.minLevel || 0.012;        // never treat anything quieter than this as speech
    var ratio = o.ratio || 3.2;                // speech must be this many times louder than the room
    var startSlices = o.startSlices || 2;      // this many loud slices in a row to count as speech
    var hangoverMs = o.hangoverMs || 700;      // this long quiet ends the utterance
    var maxMs = o.maxMs || 9000;               // a longer stretch is cut off and sent as it is
    var minVoicedMs = o.minVoicedMs || 350;    // less than this much loud is a bump, not a word
    var floor = o.initialFloor || 0.004;
    var state = "quiet";
    var loudRun = 0;
    var startedAt = 0;
    var lastLoudAt = 0;
    var voicedMs = 0;
    var lastAt = null;
    var warmupMs = o.warmupMs === undefined ? 1500 : o.warmupMs;   // first listen to the room before judging anything
    var firstAt = null;

    function threshold() { return Math.max(floor * ratio, minLevel); }

    function feed(rms, now) {
      var dt = lastAt === null ? 0 : Math.max(0, Math.min(500, now - lastAt));
      lastAt = now;
      if (firstAt === null) firstAt = now;
      if (state === "quiet" && now - firstAt < warmupMs) {
        floor += (rms - floor) * 0.25;
        return null;
      }
      var loud = rms > threshold();
      if (state === "quiet") {
        // The background level creeps toward the current sound: slowly up, quickly down.
        floor += (rms - floor) * (rms < floor ? 0.2 : 0.02);
        if (floor < 0.0005) floor = 0.0005;
        loudRun = loud ? loudRun + 1 : 0;
        if (loudRun >= startSlices) {
          state = "speech"; startedAt = now; lastLoudAt = now; voicedMs = dt * loudRun; loudRun = 0;
          return "start";
        }
        return null;
      }
      if (loud) { lastLoudAt = now; voicedMs += dt; }
      var tooLong = now - startedAt >= maxMs;
      if (now - lastLoudAt >= hangoverMs || tooLong) {
        // Sound that never stopped is more likely the room (a fan, a TV) than one long sentence: raise the bar to it.
        if (tooLong && now - lastLoudAt < hangoverMs) floor = Math.max(floor, rms * 0.8);
        state = "quiet"; loudRun = 0;
        return voicedMs >= minVoicedMs ? "end" : "discard";
      }
      return null;
    }

    function reset() { state = "quiet"; loudRun = 0; voicedMs = 0; lastAt = null; }   // keeps what it has learned about the room
    return { feed: feed, reset: reset, threshold: threshold, inSpeech: function () { return state === "speech"; } };
  }

  // ---- 2. the wake word ---------------------------------------------------------------------------------
  // What the speech-to-text writes for "Noah". Deliberately a short list: "Nora" and "Nova" are other names.
  var NAME = "(?:noah|noaa|noa|noha|noahh|knoah|no\\s+ah|know\\s+ah|know\\s+a)";
  var GREETING = "(?:(?:hey|hi|hello|ok|okay|yo|oi|hay)[\\s,]+)";
  var AT_START = new RegExp("^\\s*" + GREETING + "?" + NAME + "(?![a-z0-9'])[\\s,.!?:;\\-]*(.*)$", "i");
  var AT_END = new RegExp("^(.*?)[\\s,]+" + GREETING + "?" + NAME + "[\\s.!?]*$", "i");
  var MAX_WORDS_FOR_END = 10;

  function tidy(text) {
    return String(text || "").replace(/^[\s,.!?:;\-]+/, "").replace(/\s+/g, " ").trim();
  }

  // { heard: false } or { heard: true, command: "what's the weather" } (command is "" for a bare "Noah").
  function findWake(text) {
    var t = String(text || "").trim();
    if (!t) return { heard: false, command: "" };
    var m = AT_START.exec(t);
    if (m) return { heard: true, command: tidy(m[1]) };
    var e = AT_END.exec(t);
    if (e && t.split(/\s+/).length <= MAX_WORDS_FOR_END) return { heard: true, command: tidy(e[1]) };
    return { heard: false, command: "" };
  }

  var api = { createGate: createGate, findWake: findWake };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.noahWake = api;
})(typeof window !== "undefined" ? window : globalThis);
