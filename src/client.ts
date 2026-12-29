// The page's side of the worker.

import type { Answers, Message, Request } from './worker.ts';

export class Client {
  readonly #worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
  readonly #waiting = new Map<number, { resolve: (answer: never) => void; reject: (error: Error) => void; say?: (progress: string) => void; alive: () => void }>();
  #last = 0;

  constructor() {
    this.#worker.onmessage = ({ data }: MessageEvent<Message>) => {
      const waiting = this.#waiting.get(data.id);
      if (!waiting) return;
      waiting.alive();
      if ('progress' in data) return waiting.say?.(data.progress);
      this.#waiting.delete(data.id);
      if ('error' in data) waiting.reject(new Error(data.error));
      else waiting.resolve(data.answer as never);
    };
    this.#worker.onerror = ({ message }) => this.#giveUp(message || 'the worker stopped.');
  }

  #giveUp(reason: string): void {
    for (const { reject } of this.#waiting.values()) reject(new Error(reason));
    this.#waiting.clear();
  }

  /** `patience`: after so many seconds without any sign of life, it gives up. Some GPUs get stuck without an error. */
  ask<Type extends Request['type']>(request: Extract<Request, { type: Type }>, say?: (progress: string) => void, patience = 60): Promise<Answers[Type]> {
    const id = ++this.#last;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const answer = new Promise<Answers[Type]>((resolve, reject) => {
      const alive = () => {
        clearTimeout(timer);
        timer = setTimeout(() => {
          this.#waiting.delete(id);
          reject(new Error(`nothing happened for ${Math.round(patience)} seconds.`));
        }, patience * 1000);
      };
      alive();
      this.#waiting.set(id, { resolve, reject, say, alive });
      this.#worker.postMessage({ id, request });
    });
    return answer.finally(() => clearTimeout(timer));
  }

  /** Whoever still waits for an answer gets an error. */
  close(): void {
    this.#worker.terminate();
    this.#giveUp('it was stopped.');
  }
}
