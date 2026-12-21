// Runs God's Eye View's own development server with one change: Noah's page may show the app in a frame.
//
// The globe refuses that by default for everything but its globe-only embed mode (a framing page could trick
// you into clicking things), so this is deliberate and narrow: only the app's main page, and only the
// addresses in NOAH_FRAME_ANCESTORS (Noah's own page on this PC). Every other rule in its security headers is
// kept, and none of its files are changed. Started by globe.ts as: node globe-serve.mjs <globe folder>
import path from 'node:path';
import process from 'node:process';
import { pathToFileURL } from 'node:url';

export function isMainPage(url) {
  let pathname;
  try { pathname = new URL(url || '/', 'http://localhost').pathname; } catch { return false; }
  return pathname === '/' || pathname === '/index.html';
}

// The same policy with only the framing rule swapped.
export function allowFraming(csp, ancestors) {
  const kept = String(csp ?? '').split(';').map(d => d.trim()).filter(d => d && !/^frame-ancestors\b/i.test(d));
  return [...kept, `frame-ancestors ${ancestors}`].join('; ');
}

export function noahFraming(ancestors) {
  return {
    name: 'noah-framing',
    configureServer(server) {
      if (!ancestors) return;
      server.middlewares.use((req, res, next) => {
        if (!isMainPage(req.url)) return next();
        // The server writes its own headers when it sends the response, so those writes are what is changed.
        const setHeader = res.setHeader.bind(res);
        res.setHeader = (name, value) => {
          const key = String(name).toLowerCase();
          if (key === 'x-frame-options') return res;
          if (key === 'content-security-policy') return setHeader(name, allowFraming(value, ancestors));
          return setHeader(name, value);
        };
        setHeader('Content-Security-Policy', `frame-ancestors ${ancestors}`);
        next();
      });
    },
  };
}

async function main(dir) {
  process.chdir(dir);
  const { createServer } = await import(pathToFileURL(path.join(dir, 'node_modules', 'vite', 'dist', 'node', 'index.js')).href);
  const server = await createServer({
    root: dir,
    configFile: path.join(dir, 'vite.config.js'),
    plugins: [noahFraming(process.env.NOAH_FRAME_ANCESTORS || '')],
    server: { strictPort: true },     // say so if the port is taken, instead of quietly moving
  });
  await server.listen();
  server.printUrls();
}

// Only when run as a program (scripts/globecheck.ts imports the two functions above).
if (process.argv[1] && path.basename(process.argv[1]) === 'globe-serve.mjs') {
  main(path.resolve(process.argv[2] || '.')).catch(err => { console.error(String(err?.message || err)); process.exit(1); });
}
