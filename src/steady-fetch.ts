// Downloads that survive a weak connection. Without this, a phone that loses it for a moment has to start
// again with a file of 400 MB, or does without the model.

/** Nothing at all for this long means that the connection is dead, even if the browser has not noticed yet. */
const STALLED_MS = 15_000;
/** So many times in a row, without a single new byte in between. */
const ATTEMPTS = 5;
/** How long to wait for a phone that has no network at all, for example in a lift. */
const OFFLINE_MS = 60_000;
/** For those who want to know that something still happens. */
const SIGN_MS = 1000;

/** Trying again did not help. */
export class Unreachable extends Error {
  override name = 'Unreachable';
}

/** Called about once a second while something arrives, and with true whenever it does not. */
export type Sign = (trouble: boolean) => void;

/**
 * Like fetch(), but if the connection breaks off, it goes on from there. For files that never change.
 * Rejects with `Unreachable`, also while the answer is being read.
 */
export async function steadyFetch(url: string | URL, init: RequestInit = {}, sign: Sign = () => {}, pause = 1000): Promise<Response> {
  const tries = new Tries(sign, pause);
  let request = new AbortController();
  /** Of the file, as it is after decompression. */
  let received = 0;
  /** What to throw away, if the file has to be sent from the beginning. */
  let skip = 0;
  /** Zero if unknown. Smaller than what arrives, if the file is compressed on the way. */
  let total = 0;
  let canResume = false;

  async function open(): Promise<Response> {
    for (;;) {
      try {
        request = new AbortController();
        const headers = new Headers(init.headers);
        const rest = received > 0 && canResume;
        if (rest) headers.set('Range', `bytes=${received}-`);
        const response = await inTime(request, fetch(url, { ...init, headers, signal: request.signal }));
        if (response.status === 429 || response.status >= 500) throw new Error(`HTTP status ${response.status}`);
        tries.sign();
        if (!received) return response;
        if (response.headers.get('Content-Range') === `bytes ${received}-${total - 1}/${total}`) return response;
        canResume = false; // because it is compressed, or because this server does not know how
        skip = received;
        if (response.status === 200) return response;
        request.abort();
        if (!rest) throw new Error(`HTTP status ${response.status}`);
      } catch (error) {
        await tries.again(error);
      }
    }
  }

  const response = await open();
  if (response.status !== 200 || !response.body) return response;
  total = Number(response.headers.get('Content-Length'));
  canResume = total > 0;
  let reader = response.body.getReader();
  const body = new ReadableStream<Uint8Array<ArrayBuffer>>({
    async pull(controller) {
      for (;;) {
        try {
          const { value } = await inTime(request, reader.read());
          if (!value && (skip || received < total)) throw new Error('the download ended too early');
          if (!value) return controller.close();
          tries.succeeded();
          const part = value.subarray(skip);
          skip -= value.length - part.length;
          if (!part.length) continue;
          received += part.length;
          return controller.enqueue(part);
        } catch (error) {
          await tries.again(error);
          reader = (await open()).body!.getReader();
        }
      }
    },
    cancel: (reason) => reader.cancel(reason),
  });
  return new Response(body, { headers: response.headers });
}

/** So many more bytes have arrived, or the connection broke off. */
export type News = (more: number, trouble: boolean) => void;

/** For the files of others. The browser keeps them in this store, so they are only downloaded once. */
export async function loadOnce(url: string, store: string, news: News): Promise<Uint8Array<ArrayBuffer>> {
  // Without space to keep it, or in a private window, it is downloaded again the next time.
  const cache = await globalThis.caches?.open(store).catch(() => undefined);
  const kept = await cache?.match(url);
  if (kept) return new Uint8Array(await kept.arrayBuffer());
  const response = await steadyFetch(url, {}, (trouble) => news(0, trouble));
  const file = await readAll(url, response, (more) => news(more, false));
  await cache?.put(url, new Response(file)).catch(() => {});
  return file;
}

/** Gives the memory of a large file back now, and not whenever the browser gets round to it. Old browsers cannot. */
export const discard = (file: Uint8Array<ArrayBuffer>) => void file.buffer.transfer?.(0);

/** For one that turned out to be damaged. */
export async function forget(url: string, store: string): Promise<void> {
  await caches.open(store).then((cache) => cache.delete(url)).catch(() => {});
}

/** For the files of this app. */
export async function loadFile(url: string, sign?: Sign, pause?: number): Promise<ArrayBuffer> {
  return (await readAll(url, await steadyFetch(url, {}, sign, pause))).buffer;
}

/** Part by part, because response.arrayBuffer() only says "Failed to fetch" in Chrome, whatever the reason was. */
async function readAll(url: string, response: Response, onPart = (_bytes: number) => {}): Promise<Uint8Array<ArrayBuffer>> {
  if (!response.ok || !response.body) throw new Error(`HTTP status ${response.status} for ${url}`);
  const reader = response.body.getReader();
  // Usually the right size from the beginning, because a phone has little memory for a second copy of a large file.
  let file = new Uint8Array(Number(response.headers.get('Content-Length')) || 1e6);
  for (let size = 0; ; ) {
    const { value } = await reader.read();
    if (!value) return size === file.length ? file : file.slice(0, size);
    if (size + value.length > file.length) {
      const larger = new Uint8Array(2 * (size + value.length));
      larger.set(file);
      file = larger;
    }
    file.set(value, size);
    size += value.length;
    onPart(value.length);
  }
}

/** An address for a script that has been loaded, so that nobody has to load it again. */
export const asScript = (file: ArrayBuffer) => URL.createObjectURL(new Blob([file], { type: 'text/javascript' }));

/** Whether there has ever been a connection. If not, there is probably no point in waiting for one. */
let wasConnected = false;

class Tries {
  #sign: Sign;
  #pause: number;
  #failures = 0;
  #signedAt = -Infinity;

  constructor(sign: Sign, pause: number) {
    this.#sign = sign;
    this.#pause = pause;
  }

  /** Part of the file has arrived. An answer without any of it does not count, or this could go on for ever. */
  succeeded(): void {
    this.#failures = 0;
    this.sign();
  }

  /** There is a connection. */
  sign(): void {
    wasConnected = true;
    if (performance.now() - this.#signedAt < SIGN_MS) return;
    this.#signedAt = performance.now();
    this.#sign(false);
  }

  /** Waits until it makes sense to try again, or gives up. */
  async again(problem: unknown): Promise<void> {
    if (++this.#failures >= ATTEMPTS) throw new Unreachable((problem as Error).message, { cause: problem });
    this.#sign(true);
    for (let waited = 0; !navigator.onLine; waited += this.#pause) {
      if (!wasConnected || waited >= OFFLINE_MS) throw new Unreachable('there is no internet connection');
      await sleep(this.#pause);
      this.#sign(true);
    }
    await sleep(this.#failures * this.#pause);
    this.#sign(true);
  }
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

/** Does not rely on the browser to notice that the connection is dead, nor to answer when the request is cancelled. */
async function inTime<T>(request: AbortController, step: Promise<T>): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const limit = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      reject(new Error('the connection broke off'));
      request.abort();
    }, STALLED_MS);
  });
  try {
    return await Promise.race([step, limit]);
  } finally {
    clearTimeout(timer);
  }
}
