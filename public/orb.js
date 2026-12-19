// Noah's background orb: a glowing wireframe sphere that sits behind the chat and
// changes colour with what Noah is doing. Pure decoration. If this file or three.js
// fails to load, the page keeps working without it.
//
// The page tells it what is happening through window.noahOrbState(), which answers
// one of: idle (blue), listening (green), thinking (amber), speaking (light blue),
// working (gold: a web search, tool call, agent or generation job), alert (red). The Settings panel
// switches it between 'on', 'dim' and 'off' through window.noahOrb.setMode().
//
// three.js is a local copy under /vendor/three (see the import map in index.html),
// so the orb works offline.
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

const MODE_KEY = 'noah.orbMode';
const MAX_RENDER_SIDE = 3200;          // pixels; bigger windows are drawn smaller and stretched
const MAX_PIXEL_RATIO = 2;             // sharp on high-DPI screens without going past 2x
const FRAME_MS = 1000 / 30;            // the orb moves slowly, 30 fps is plenty
const BACKGROUND = '#01040d';          // same as the page, so the orb blends in

// label, line colour, rotation speed, size pulse, voice-like motion
const STATES = {
  idle:      ['#00f0ff', 1.0, 0.012, 0.0, 'ONLINE'],
  listening: ['#37ff5f', 1.4, 0.03, 0.7, 'LISTENING'],
  thinking:  ['#ff9100', 3.2, 0.02, 0.2, 'THINKING'],
  speaking:  ['#9cf6ff', 1.3, 0.025, 0.8, 'SPEAKING'],
  working:   ['#ffbe1a', 2.2, 0.025, 0.3, 'WORKING'],
  alert:     ['#ff3b30', 0.35, 0.004, 0.0, 'ALERT'],
};

let mode = 'on';
try { const saved = localStorage.getItem(MODE_KEY); if (saved === 'on' || saved === 'dim' || saved === 'off') mode = saved; } catch { /* keep default */ }

const canvas = document.getElementById('noah-orb');
let started = false;
let running = false;
let pending = false;                   // an animation frame is already queued
let api = null;

function start() {
  if (started || !canvas) return;
  started = true;

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(1);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.8;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(BACKGROUND);
  scene.fog = new THREE.FogExp2(BACKGROUND, 0.045);
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 200);
  camera.position.set(0, 0.2, 7.4);

  const gold = new THREE.Color(STATES.idle[0]);
  const tinted = [];                     // everything whose colour follows the state
  const lineMat = (opacity) => {
    const m = new THREE.LineBasicMaterial({ color: gold.clone(), transparent: true, opacity, blending: THREE.AdditiveBlending, depthWrite: false });
    tinted.push(m);
    return m;
  };
  const geo = (pts) => new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
  const orb = new THREE.Group();
  scene.add(orb);

  // outer shell: latitude rings and longitude lines
  const shell = [];
  const seg = 96;
  for (let i = 1; i < 30; i++) {
    const phi = (i / 30) * Math.PI, r = Math.sin(phi) * 2.0, y = Math.cos(phi) * 2.0;
    for (let k = 0; k < seg; k++) {
      const a = (k / seg) * Math.PI * 2, b = ((k + 1) / seg) * Math.PI * 2;
      shell.push(r * Math.cos(a), y, r * Math.sin(a), r * Math.cos(b), y, r * Math.sin(b));
    }
  }
  for (let j = 0; j < 24; j++) {
    const th = (j / 24) * Math.PI * 2;
    for (let k = 0; k < seg; k++) {
      const a = (k / seg) * Math.PI, b = ((k + 1) / seg) * Math.PI;
      shell.push(2 * Math.sin(a) * Math.cos(th), 2 * Math.cos(a), 2 * Math.sin(a) * Math.sin(th),
                 2 * Math.sin(b) * Math.cos(th), 2 * Math.cos(b), 2 * Math.sin(b) * Math.sin(th));
    }
  }
  orb.add(new THREE.LineSegments(geo(shell), lineMat(0.2)));

  // four brighter bands
  const bands = [];
  for (const lat of [-0.55, -0.2, 0.2, 0.55]) {
    const r = Math.sqrt(1 - lat * lat) * 2.0, y = lat * 2.0;
    for (let k = 0; k < 160; k++) {
      const a = (k / 160) * Math.PI * 2, b = ((k + 1) / 160) * Math.PI * 2;
      bands.push(r * Math.cos(a), y, r * Math.sin(a), r * Math.cos(b), y, r * Math.sin(b));
    }
  }
  orb.add(new THREE.LineSegments(geo(bands), lineMat(0.5)));

  // a loose second shell of random arcs
  const arcs = [];
  const up = new THREE.Vector3();
  for (let n = 0; n < 16; n++) {
    const ax = new THREE.Vector3().randomDirection(), bx = new THREE.Vector3().randomDirection();
    const ang = Math.acos(THREE.MathUtils.clamp(ax.dot(bx), -1, 1));
    const axis = up.crossVectors(ax, bx).normalize();
    let prev = ax.clone().multiplyScalar(2.12);
    for (let s = 1; s <= 40; s++) {
      const p = ax.clone().applyAxisAngle(axis, (ang * s) / 40).multiplyScalar(2.12);
      arcs.push(prev.x, prev.y, prev.z, p.x, p.y, p.z);
      prev = p;
    }
  }
  orb.add(new THREE.LineSegments(geo(arcs), lineMat(0.16)));

  // inner core: eight helices from pole to pole, a small icosahedron and a glow
  const helix = [];
  for (let h = 0; h < 8; h++) {
    const off = (h / 8) * Math.PI * 2;
    let prev = null;
    for (let s = 0; s <= 120; s++) {
      const t = s / 120, y = (t - 0.5) * 1.8, r = Math.sqrt(Math.max(0, 0.81 - y * y)), a = off + t * Math.PI * 4;
      const p = [r * Math.cos(a), y, r * Math.sin(a)];
      if (prev) helix.push(...prev, ...p);
      prev = p;
    }
  }
  const core = new THREE.LineSegments(geo(helix), lineMat(0.38));
  orb.add(core);
  const ico = new THREE.Mesh(new THREE.IcosahedronGeometry(0.28, 1),
    new THREE.MeshBasicMaterial({ color: gold.clone(), wireframe: true, transparent: true, opacity: 0.7, blending: THREE.AdditiveBlending }));
  orb.add(ico);

  const dotTexture = (stops) => {
    const c = document.createElement('canvas');
    c.width = c.height = 64;
    const g = c.getContext('2d');
    const gr = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    stops.forEach(([o, col]) => gr.addColorStop(o, col));
    g.fillStyle = gr;
    g.fillRect(0, 0, 64, 64);
    return new THREE.CanvasTexture(c);
  };
  const glow = new THREE.Sprite(new THREE.SpriteMaterial({
    map: dotTexture([[0, 'rgba(255,255,255,.9)'], [0.25, 'rgba(255,255,255,.35)'], [1, 'rgba(255,255,255,0)']]),
    color: gold.clone(), transparent: true, opacity: 0.3, blending: THREE.AdditiveBlending, depthWrite: false,
  }));
  glow.scale.set(1.5, 1.5, 1);
  orb.add(glow);

  // dust and stars
  const dotMap = dotTexture([[0, 'rgba(255,255,255,1)'], [0.4, 'rgba(255,255,255,.4)'], [1, 'rgba(255,255,255,0)']]);
  const cloud = (n, rMin, rMax, size, opacity) => {
    const p = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const d = new THREE.Vector3().randomDirection().multiplyScalar(rMin + Math.pow(Math.random(), 0.8) * (rMax - rMin));
      p.set([d.x, d.y, d.z], i * 3);
    }
    const m = new THREE.PointsMaterial({ map: dotMap, color: gold.clone(), size, transparent: true, opacity, blending: THREE.AdditiveBlending, depthWrite: false, sizeAttenuation: true });
    tinted.push(m);
    return new THREE.Points(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(p, 3)), m);
  };
  const dust = cloud(3500, 2.4, 10, 0.05, 0.45);
  const stars = cloud(1200, 18, 60, 0.1, 0.35);
  scene.add(dust, stars);

  const grid = new THREE.GridHelper(60, 40, '#0c3a4a', '#08242e');
  grid.position.y = -2.8;
  grid.material.transparent = true;
  grid.material.opacity = 0.35;
  scene.add(grid);

  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  composer.addPass(new UnrealBloomPass(new THREE.Vector2(1, 1), 0.75, 0.5, 0.22));
  composer.addPass(new OutputPass());

  // Keep the orb centred in the chat area (it moves when a side panel opens).
  const stage = document.getElementById('orb-stage');
  const chat = document.getElementById('chat-messages');
  function layout() {
    const w = Math.max(1, innerWidth), h = Math.max(1, innerHeight);
    const ratio = Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO);
    const scale = Math.min(ratio, MAX_RENDER_SIDE / Math.max(w, h));
    const rw = Math.round(w * scale), rh = Math.round(h * scale);
    renderer.setSize(rw, rh, false);
    composer.setSize(rw, rh);
    camera.aspect = rw / rh;
    // The orb goes in the empty centre of the layout; with no centre (narrow window) it sits behind the chat.
    let rect = stage ? stage.getBoundingClientRect() : null;
    if (!rect || rect.width < 60) rect = chat ? chat.getBoundingClientRect() : { left: 0, top: 0, width: w, height: h };
    const cx = (rect.left + rect.width / 2) * scale, cy = (rect.top + rect.height / 2) * scale;
    const want = Math.max(160 * scale, Math.min(rect.width * 0.8, rect.height * 0.8) * scale);   // pixels the orb should fill
    const unitsHigh = rh / (want / 5.0);                                                        // orb plus margin is about 5 units across
    camera.position.z = (unitsHigh / 2) / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    camera.setViewOffset(rw, rh, rw / 2 - cx, rh / 2 - cy, rw, rh);
    camera.updateProjectionMatrix();
  }
  addEventListener('resize', layout);
  if ('ResizeObserver' in window) {
    const ro = new ResizeObserver(layout);
    [stage, chat].forEach((el) => el && ro.observe(el));
  }
  layout();

  let px = 0, py = 0;
  addEventListener('pointermove', (e) => { px = e.clientX / innerWidth - 0.5; py = e.clientY / innerHeight - 0.5; });

  const label = document.getElementById('orb-state-label');
  const root = document.documentElement;
  let shownState = '', shownColour = '';
  let voice = 0;                         // smoothed real loudness, 0..1
  const cur = { mid: new THREE.Color(STATES.idle[0]), speed: 1, pulse: 0.012, motion: 0 };
  const tmp = new THREE.Color();
  let last = performance.now();
  let lastDraw = 0;

  function frame(now) {
    pending = false;
    if (!running) return;
    pending = true;
    requestAnimationFrame(frame);
    if (now - lastDraw < FRAME_MS) return;
    lastDraw = now;
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    const t = now / 1000;

    let name = 'idle';
    try { name = (window.noahOrbState && window.noahOrbState()) || 'idle'; } catch { /* keep idle */ }
    const [mid, speed, pulse, motion, text] = STATES[name] || STATES.idle;
    if (name !== shownState) {                       // the page's panels follow the orb
      shownState = name;
      root.dataset.orbState = name;
      if (label) label.textContent = text;
    }
    const k = 1 - Math.pow(0.02, dt);      // ease towards the new state
    cur.mid.lerp(tmp.set(mid), k);
    cur.speed += (speed - cur.speed) * k;
    cur.pulse += (pulse - cur.pulse) * k;
    cur.motion += (motion - cur.motion) * k;
    tinted.forEach((m) => m.color.copy(cur.mid));
    ico.material.color.copy(cur.mid);
    glow.material.color.copy(cur.mid);

    // Real loudness when the page can give it (Noah's voice while he speaks, the mic while he listens); otherwise a stand-in.
    let real = null;
    try {
      if (name === 'speaking') real = window.noahSpeechLevel ? window.noahSpeechLevel() : null;
      else if (name === 'listening') { const m = window.noahMicLevel ? window.noahMicLevel() : null; real = m === null ? null : Math.min(1, m * 2); }
    } catch { /* stand-in pulse */ }
    if (real !== null) voice += (real - voice) * 0.6; else voice *= 0.85;
    const level = real !== null ? voice : cur.motion * (0.5 + 0.5 * Math.sin(t * 7.3) * Math.sin(t * 2.1 + 1));
    orb.scale.setScalar(1 + cur.pulse * Math.sin(t * 2.2) + level * 0.07);
    orb.rotation.y += dt * 0.09 * cur.speed;
    orb.rotation.x = 0.12 * Math.sin(t * 0.2);
    core.rotation.y -= dt * 0.35 * cur.speed;
    ico.rotation.x += dt * 0.6;
    ico.rotation.y += dt * 0.8;
    glow.material.opacity = 0.22 + 0.18 * level + 0.05 * Math.sin(t * 1.5);
    dust.rotation.y += dt * 0.012 * cur.speed;
    stars.rotation.y -= dt * 0.004;
    camera.position.x += (px * 1.2 - camera.position.x) * 0.03;
    camera.position.y += (0.2 - py * 0.8 - camera.position.y) * 0.03;
    camera.lookAt(0, 0, 0);
    const hex = '#' + cur.mid.getHexString();
    if (hex !== shownColour) { shownColour = hex; root.style.setProperty('--glow', hex); }
    composer.render();
  }

  api = { layout, frame };
}

function apply() {
  if (!canvas) return;
  const shouldRun = mode !== 'off' && !document.hidden;
  canvas.style.display = mode === 'off' ? 'none' : 'block';
  if (mode === 'off' && window.setOrbLayout) window.setOrbLayout(false);
  canvas.style.opacity = mode === 'dim' ? '0.4' : '1';
  if (mode !== 'off') {
    try { start(); } catch (err) {
      console.warn('Orb could not start:', err);
      canvas.style.display = 'none';
      if (window.setOrbLayout) window.setOrbLayout(false);
      return;
    }
    if (window.setOrbLayout) window.setOrbLayout(true);
  }
  if (shouldRun && !running && api) {
    running = true;
    api.layout();
    if (!pending) { pending = true; requestAnimationFrame(api.frame); }
  } else if (!shouldRun) {
    running = false;
  }
}

document.addEventListener('visibilitychange', apply);
window.noahOrb = {
  getMode: () => mode,
  setMode(next) {
    if (next !== 'on' && next !== 'dim' && next !== 'off') return;
    mode = next;
    try { localStorage.setItem(MODE_KEY, mode); } catch { /* not saved */ }
    apply();
  },
};
apply();
