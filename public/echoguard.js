// Echo guard: if Noah was speaking while the microphone was open, the words the speech-to-text hears can be
// his own voice coming back out of the speakers. isEcho() says whether what was heard is (nearly) just a
// stretch of what he said, so the page can drop it instead of answering himself.
//
// Deliberately strict, because a real reply can repeat part of what he said ("yes, make a 3d model of a
// fox"): it needs at least 6 heard words, almost all of them found in runs of 3+ words from his own
// sentence, and at least one run of 5 words. "Stop" and its friends always get through.
//
// A plain script (no imports) so the page loads it with a <script> tag and scripts/echocheck.ts can load
// the same file under node.
(function (root) {
  var STOP_PATTERN = /^(?:(?:hey\s+)?noah[\s,]+)?(?:stop|cancel|wait|quiet|enough|shut up|hold on|pause)\b/i;

  function words(text) {
    return String(text || "").toLowerCase().replace(/[^a-z0-9'\s]+/g, " ").split(/\s+/).filter(Boolean);
  }

  // Marks every heard word that sits in a run of 3+ words that also appears, in the same order, in what Noah said.
  function coveredWords(heard, said) {
    var covered = new Array(heard.length).fill(false);
    var longest = 0;
    for (var i = 0; i < heard.length; i++) {
      var bestRun = 0;
      for (var j = 0; j < said.length; j++) {
        var k = 0;
        while (i + k < heard.length && j + k < said.length && heard[i + k] === said[j + k]) k++;
        if (k > bestRun) bestRun = k;
      }
      if (bestRun >= 3) for (var c = 0; c < bestRun; c++) covered[i + c] = true;
      if (bestRun > longest) longest = bestRun;
    }
    return { count: covered.filter(Boolean).length, longest: longest };
  }

  function isEcho(heardText, noahSaidText) {
    if (STOP_PATTERN.test(String(heardText || "").trim())) return false;
    var heard = words(heardText);
    var said = words(noahSaidText);
    if (heard.length < 6 || said.length < 6) return false;
    var cover = coveredWords(heard, said);
    return cover.longest >= 5 && cover.count / heard.length >= 0.8;
  }

  var api = { isEcho: isEcho };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.noahEcho = api;
})(typeof window !== "undefined" ? window : globalThis);
