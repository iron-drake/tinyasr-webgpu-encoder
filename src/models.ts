// The models that this page uses, as Telegram published them. The browser keeps them, in the same place as Tabtitles.

import { forget, loadOnce, type News } from './steady-fetch.ts';

/** Pinned to a commit so that the models cannot change under us. */
const STORE = 'https://huggingface.co/TelegramMessenger/TinyASR/resolve/7a22af6ecb5b28aab96afb92be6b528b079a4d7d/models';
const KEPT_IN = 'speech-models';

export const LANGUAGES = {
  en: { name: 'English', pack: 'en-ru-uk', megabytes: 33.4 },
  ja: { name: 'Japanese', pack: 'ja', megabytes: 38.8 },
} as const;
export type Language = keyof typeof LANGUAGES;

export async function loadModel(language: Language, news: News): Promise<Uint8Array<ArrayBuffer>> {
  const url = `${STORE}/${LANGUAGES[language].pack}.tzf.gz`;
  const packed = await loadOnce(url, KEPT_IN, news);
  try {
    const parts = new Blob([packed]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Uint8Array(await new Response(parts).arrayBuffer());
  } catch (error) {
    await forget(url, KEPT_IN); // it may be damaged, and then the same would happen every time
    throw error;
  }
}
