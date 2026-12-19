// What Noah is doing with his tools right now (a web search, a tool call), so the
// page can show it: the background orb turns to its "working" colour. A leaf
// module like search.ts, so anything can wrap its work in whileBusy() without
// creating an import loop.

// The page asks every 3 seconds and a search can finish in a fraction of that,
// so "busy" lingers a little after the work ends or a quick one would never show.
export const BUSY_LINGER_MS = 4000;

let running = 0;
let lastEnded = 0;

export async function whileBusy<T>(work: () => Promise<T>): Promise<T> {
  running++;
  try {
    return await work();
  } finally {
    running--;
    lastEnded = Date.now();
  }
}

export function toolsBusy(now: number = Date.now()): boolean {
  return running > 0 || now - lastEnded < BUSY_LINGER_MS;
}

// For tests only: forget everything.
export function resetActivity(): void {
  running = 0;
  lastEnded = 0;
}
