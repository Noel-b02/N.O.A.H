// Noah's loading screen. It covers the page while Noah gets ready and shows what really is ready: it is fed
// by the page's own status poll (updateTelemetry), so it asks the server nothing extra. It always gets out
// of the way: when everything is up, after a few seconds if an optional service isn't, on a click or Esc,
// and at the latest after MAX_MS.
(function (window) {
  const MIN_MS = 1600;            // long enough to read, so it doesn't just flash
  const OPTIONAL_WAIT_MS = 5000;  // the chat model is up: don't hold the page for search or speech
  const MAX_MS = 12000;

  const PARTS = [
    { key: 'core', label: 'CORE' },
    { key: 'ollama', label: 'COGNITION' },
    { key: 'searxng', label: 'DATA GRID' },
    { key: 'speech', label: 'SPEECH' },
  ];

  // What to show and whether to leave. `services` is null until the server has answered once.
  function decide(elapsed, services) {
    const state = {
      core: services ? 'online' : 'waiting',
      ollama: !services ? 'waiting' : services.ollama ? 'online' : 'waiting',
      searxng: !services ? 'waiting' : services.searxng ? 'online' : 'waiting',
      speech: !services ? 'waiting' : services.speech ? 'online' : 'waiting',
    };
    const ready = PARTS.filter(p => state[p.key] === 'online').length;
    const all = ready === PARTS.length;
    const enough = state.ollama === 'online' && elapsed >= OPTIONAL_WAIT_MS;
    const done = elapsed >= MAX_MS || (elapsed >= MIN_MS && (all || enough));
    // Leaving with something still not up: say "offline" for it rather than leave it "waiting".
    if (done) for (const p of PARTS) if (state[p.key] === 'waiting') state[p.key] = 'offline';
    return { state, done, progress: done ? 1 : Math.max(ready / PARTS.length, Math.min(elapsed / MAX_MS, 0.9)) };
  }

  const api = { decide, PARTS, MIN_MS, OPTIONAL_WAIT_MS, MAX_MS, update() {}, dismiss() {} };
  window.noahBoot = api;

  const doc = window.document;
  const root = doc && doc.getElementById('boot-screen');
  if (!root) return;

  const started = Date.now();
  let services = null;
  let gone = false;
  let timer = null;

  function render() {
    if (gone) return;
    const now = decide(Date.now() - started, services);
    let text = 'Waking up...';
    for (const part of PARTS) {
      const row = doc.getElementById('boot-' + part.key);
      if (!row) continue;
      row.dataset.state = now.state[part.key];
      row.querySelector('.boot-state').textContent = now.state[part.key] === 'waiting' ? '...' : now.state[part.key].toUpperCase();
    }
    if (services && now.state.ollama === 'online') text = 'Cognition online';
    else if (services) text = 'Waiting for the models...';
    if (now.done) text = now.state.ollama === 'online' ? 'Ready' : 'Starting anyway';
    doc.getElementById('boot-status').textContent = text;
    doc.getElementById('boot-bar').style.width = Math.round(now.progress * 100) + '%';
    if (now.done) leave(350);
  }

  function leave(pause) {
    if (gone) return;
    gone = true;
    clearInterval(timer);
    doc.removeEventListener('keydown', onKey, true);
    setTimeout(() => {
      root.classList.add('boot-leaving');
      setTimeout(() => root.remove(), 600);
    }, pause);
  }

  function onKey(e) { if (e.key === 'Escape') { e.stopPropagation(); leave(0); } }

  api.update = next => { services = next || services; render(); };
  api.dismiss = () => leave(0);
  root.addEventListener('click', () => leave(0));
  doc.addEventListener('keydown', onKey, true);
  timer = setInterval(render, 200);
  render();
})(window);
