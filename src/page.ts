import { Client } from './client.ts';
import { hasRelaxed } from './load-engine.ts';
import { LANGUAGES, type Language } from './models.ts';
import { usualBonus, type Transcript } from './recognizer.ts';
import { RATE, sound } from './sound.ts';
import { formsOf, parseTerms, rewrite, type Part } from './terms.ts';
import type { Place } from './worker.ts';

const $ = <Type extends HTMLElement>(id: string) => document.getElementById(id) as Type;
/** So long can a phrase be, in seconds. */
const LONGEST = 29.5;
/** So long can it take a slow phone to get ready without any news, in seconds. */
const PREPARATION = 120;

// ---- Speed

const CLIPS: { file: string; language: Language; name: string }[] = [
  { file: 'clip-short', language: 'en', name: 'English, 3 s' },
  { file: 'clip-en', language: 'en', name: 'English, 8 s' },
  { file: 'clip-ja', language: 'ja', name: 'Japanese, 12 s' },
];
const PLACES: { place: Place; name: string }[] = [
  { place: 'cpu', name: 'CPU' },
  { place: 'gpu', name: 'GPU' },
];
/** For tests: ?times=1&imitated */
const settings = new URLSearchParams(location.search);
/** Every recording so many times in each place. The middle one counts. */
const TIMES = Number(settings.get('times') ?? 7);

type Timings = Transcript['milliseconds'];
const middle = (values: readonly number[]) => [...values].sort((a, b) => a - b)[values.length >> 1]!;
const show = (value: number) => (value < 10 ? value.toFixed(1) : String(Math.round(value)));

type Results = Map<string, Partial<Record<Place, Timings>>>;

$('measure').onclick = async () => {
  const button = $<HTMLButtonElement>('measure');
  const say = (text: string) => ($('measure-status').textContent = text);
  const log = (line: string) => ($('log').textContent += `${line}\n`);
  button.disabled = true;
  $<HTMLButtonElement>('record').disabled = $<HTMLButtonElement>('again').disabled = true;
  stopWriter(); // a phone has little memory for several models
  $('copy').hidden = $('details').hidden = true;
  $('verdict').textContent = $('results').textContent = $('log').textContent = '';
  const results: Results = new Map();
  let without: string | undefined; // why there is nothing from the GPU
  let onlyImitated: boolean | undefined;
  // A phone that locks itself stops the page.
  const lock = await navigator.wakeLock?.request('screen').catch(() => undefined);
  try {
    log(navigator.userAgent);
    log(`CPU: one thread, ${hasRelaxed() ? 'with' : 'without'} relaxed SIMD`);
    for (const language of ['en', 'ja'] as const) {
      const client = new Client();
      try {
        const { gpu, imitated, problem, preparation } = await client.ask({ type: 'load', language, places: ['cpu', 'gpu'] }, say, PREPARATION);
        onlyImitated = imitated;
        without ??= problem;
        if (language === 'en') log(`GPU: ${gpu || problem}`);
        if (!without) log(`${LANGUAGES[language].name}: the GPU was ready after ${Math.round(preparation!)} ms`);
        const measured: { name: string; audio: Float32Array; encoder: number }[] = [];
        for (const { file, name } of CLIPS.filter((clip) => clip.language === language)) {
          const audio = await sound(file);
          const { ok, difference } = without ? { ok: true, difference: 0 } : await client.ask({ type: 'compare', audio });
          if (!ok) without = `The GPU cannot be used: it calculates wrongly, ${Math.round(difference * 100)} % off.`;
          const places = without ? PLACES.slice(0, 1) : PLACES;
          const times: Record<Place, Timings[]> = { cpu: [], gpu: [] };
          const texts = {} as Record<Place, string>;
          for (let i = 0; i < TIMES; i++) {
            // Forwards and backwards, because a computer gets slower when it is warm.
            for (const { place } of i % 2 ? [...places].reverse() : places) {
              say(`${name}: round ${i + 1} of ${TIMES}`);
              const { text, milliseconds } = await client.ask({ type: 'transcribe', audio, place });
              times[place].push(milliseconds);
              texts[place] = text;
            }
          }
          const part = (place: Place, key: keyof Timings) => middle(times[place].map((each) => each[key]));
          const row: Partial<Record<Place, Timings>> = {};
          for (const { place, name: where } of places) {
            const middles = { features: part(place, 'features'), encoder: part(place, 'encoder'), decoder: part(place, 'decoder'), all: part(place, 'all') };
            row[place] = middles;
            log(`${name}, ${where}: ${Object.entries(middles).map(([key, value]) => `${key} ${value.toFixed(1)}`).join(', ')} ms; all runs ${times[place].map(({ all }) => Math.round(all)).join(' ')}`);
          }
          results.set(name, row);
          draw(results);
          log(`  ${texts.cpu}`);
          if (without) continue;
          log(texts.cpu === texts.gpu ? `  The GPU wrote the same (${(difference * 100).toFixed(1)} % apart before that).` : `  GPU: ${texts.gpu}`);
          measured.push({ name, audio, encoder: row.gpu!.encoder });
        }
        // At the end, because it starts every job by itself, and iPhones can get stuck over that (WebKit bug 311598).
        try {
          for (const { name, audio, encoder } of measured) {
            say(`${name}: where the time goes`);
            const kinds = await client.ask({ type: 'profile', audio, rounds: TIMES }, undefined, 4 + (4 * TIMES * encoder) / 1000);
            const total = kinds.reduce((all, [, ms]) => all + ms, 0);
            if (total) log(`${name}, GPU time ${total.toFixed(1)} ms: ${kinds.sort((a, b) => b[1] - a[1]).map(([kind, ms]) => `${kind} ${ms.toFixed(2)}`).join(', ')}`);
          }
        } catch (error) {
          log(`GPU time: ${(error as Error).message}`);
        }
      } finally {
        client.close();
      }
    }
    $('verdict').textContent = without ?? (onlyImitated ? 'This browser only imitates a GPU here, on the CPU.' : compared(results));
  } catch (error) {
    $('verdict').textContent = `It did not work: ${(error as Error).message}`;
    log(`Error: ${(error as Error).message}`);
  }
  void lock?.release();
  say('');
  button.disabled = $<HTMLButtonElement>('record').disabled = $<HTMLButtonElement>('again').disabled = false;
  button.textContent = 'Measure again';
  $('copy').hidden = $('details').hidden = false;
};

function draw(results: Results): void {
  const cell = (timings?: Timings) =>
    timings ? `<td>${show(timings.all)} ms<br /><span class="parts">${show(timings.encoder)} + ${show(timings.decoder)}</span></td>` : '<td>–</td>';
  const rows = [...results].map(([name, { cpu, gpu }]) => `<tr><th scope="row">${name}</th>${cell(cpu)}${cell(gpu)}<td>${gpu ? `${Number((cpu!.all / gpu.all).toPrecision(2))} ×` : '–'}</td></tr>`);
  $('results').innerHTML = `<table><caption>From the end of the sound to the text. Below: listening (encoder), then writing (decoder), which always runs on the CPU. The CPU works with one thread here.</caption>
    <thead><tr><th scope="col">Recording</th><th scope="col">CPU</th><th scope="col">GPU</th><th scope="col">Speed-up</th></tr></thead><tbody>${rows.join('')}</tbody></table>`;
}

function compared(results: Results): string {
  // A recording that the GPU got wrong has no time there, but then this is not asked.
  const sum = (place: Place) => [...results.values()].reduce((all, row) => all + row[place]!.all, 0);
  const factor = sum('cpu') / sum('gpu');
  return (
    factor > 1.1 ? `The GPU is ${factor.toFixed(1)} times as fast.`
    : factor < 0.9 ? `The CPU is ${(1 / factor).toFixed(1)} times as fast as the GPU.`
    : 'Both are about equally fast.'
  );
}

$('copy').onclick = async () => {
  const table = [...document.querySelectorAll('#results tr')].map((row) => [...row.children].map((cell) => (cell as HTMLElement).innerText.replace(/\s+/g, ' ')).join(' | '));
  await navigator.clipboard.writeText([$('verdict').textContent, ...table, $('log').textContent].join('\n'));
  $('copy').textContent = 'Copied';
  setTimeout(() => ($('copy').textContent = 'Copy the results'), 2000);
};

// ---- Terms

const EXAMPLES: Record<Language, string> = {
  en: 'Tabtitles = tab titles\nWebGPU\nKubernetes\nValkey = val key, valkyrie\nPostgreSQL\n',
  ja: 'Tabtitles = タブタイトルズ\nWebGPU = ウェブGPU\nKubernetes = クバネティス\n重要事項説明書\n',
};
const STRENGTHS: Record<string, number> = { gentle: 0.65, usual: 1, strong: 1.5 };

const HINTS: Record<Language, string> = {
  en: 'If it hears something else, add that after an equals sign: Valkey = val key.',
  ja: 'It writes most English words in katakana. So add how they sound after an equals sign: Webhook = ウェブフック.',
};

/** Browsers can forbid pages to keep anything. */
const storage = {
  read(key: string): string | null {
    try {
      return localStorage.getItem(key);
    } catch {
      return null;
    }
  },
  write(key: string, value: string): void {
    try {
      localStorage.setItem(key, value);
    } catch {}
  },
};
const language = $<HTMLSelectElement>('language');
const terms = $<HTMLTextAreaElement>('terms');
const saved = (code: string) => `terms-${code}`;
function showTerms(): void {
  terms.value = storage.read(saved(language.value)) ?? EXAMPLES[language.value as Language];
  $('hint').textContent = HINTS[language.value as Language];
}
language.value = storage.read('language') === 'ja' ? 'ja' : 'en';
showTerms();
language.onchange = () => {
  storage.write('language', language.value);
  showTerms();
};
terms.oninput = () => storage.write(saved(language.value), terms.value);

const status = (text: string) => ($('record-status').textContent = text);
let writer: { language: Language; client: Client; ready: Promise<unknown> } | undefined;
let recorder: MediaRecorder | undefined;
let recording: Float32Array | undefined;
let news = '';
/** Whether somebody waits for the model. */
let waiting = false;

/** The model for this language, which stays loaded until another one is needed. */
function prepare(wanted: Language): NonNullable<typeof writer> {
  if (writer?.language === wanted) return writer;
  stopWriter();
  const client = new Client();
  const say = (text: string) => {
    news = text;
    if (waiting) status(text);
  };
  const ready = client.ask({ type: 'load', language: wanted, places: ['gpu'], imitated: settings.has('imitated') }, say, PREPARATION);
  const mine = (writer = { language: wanted, client, ready });
  ready.catch(() => writer === mine && stopWriter()); // the next try begins anew
  return mine;
}

function stopWriter(): void {
  writer?.client.close();
  writer = undefined;
}

/** While it listens or writes, only the button that ends it can be used. */
function busy(what?: 'recording' | 'writing'): void {
  const record = $<HTMLButtonElement>('record');
  record.textContent = what === 'recording' ? 'Stop' : 'Record';
  // Not disabled, or somebody who uses the keyboard would have to look for it again.
  record.ariaDisabled = String(what === 'writing');
  for (const id of ['again', 'language', 'measure']) $<HTMLButtonElement | HTMLSelectElement>(id).disabled = Boolean(what);
}

$('record').onclick = async () => {
  if ($('record').ariaDisabled === 'true') return;
  if (recorder) return recorder.stop();
  try {
    if (!navigator.mediaDevices) throw new Error('browsers only allow it on https:// pages and on localhost.');
    busy('writing');
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false } });
    const parts: Blob[] = [];
    // Safari 26.0 and 26.1 lose the end of longer recordings in their usual format, MP4 (WebKit bug 299164).
    const webm = 'audio/webm;codecs=opus';
    recorder = new MediaRecorder(stream, MediaRecorder.isTypeSupported(webm) ? { mimeType: webm } : {});
    recorder.ondataavailable = ({ data }) => parts.push(data);
    recorder.onstop = () => void finish(new Blob(parts, { type: recorder?.mimeType }), stream);
    recorder.start();
    const mine = recorder;
    setTimeout(() => mine === recorder && mine.stop(), LONGEST * 1000);
    busy('recording');
    status(`Listening, for up to ${Math.round(LONGEST)} seconds. Say a sentence with your terms.`);
    prepare(language.value as Language);
  } catch (error) {
    recorder = undefined;
    busy();
    status(`The microphone cannot be used: ${(error as Error).message}`);
  }
};

async function finish(blob: Blob, stream: MediaStream): Promise<void> {
  recorder = undefined;
  for (const track of stream.getTracks()) track.stop();
  busy('writing');
  const playback = $<HTMLAudioElement>('playback');
  URL.revokeObjectURL(playback.src);
  playback.src = URL.createObjectURL(blob);
  playback.hidden = false;
  try {
    // Decoding also brings it to the rate that the model needs.
    const decoded = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(await blob.arrayBuffer());
    recording = decoded.getChannelData(0).slice(0, LONGEST * RATE);
    $('again').hidden = false; // also if the model cannot be loaded now
  } catch {
    recording = undefined;
    $('again').hidden = true;
    busy();
    return void status('There was nothing to hear. Hold on a little longer before you stop.');
  }
  await write();
}

$('again').onclick = () => write();

async function write(): Promise<void> {
  if (!recording) return;
  const samples = recording;
  const spoken = language.value as Language;
  const list = parseTerms(terms.value);
  busy('writing');
  waiting = true;
  status(news);
  try {
    const { client, ready } = prepare(spoken);
    const { problem } = await (ready as Promise<{ problem?: string }>);
    waiting = false;
    status('Writing it down');
    await client.ask({ type: 'expect', terms: [] });
    const without = await client.ask({ type: 'transcribe', audio: samples, place: 'gpu' });
    const bonus = usualBonus(list.length);
    bonus.first *= STRENGTHS[$<HTMLSelectElement>('strength').value]!;
    const { unknown, ordinary } = await client.ask({ type: 'expect', terms: list.flatMap(formsOf), bonus });
    // One form is enough: "Kubernetes = クバネティス" is fine for the English model, which cannot write the second one.
    const lost = list.filter((term) => formsOf(term).every((form) => unknown.includes(form))).map(({ written }) => written);
    const with_ = await client.ask({ type: 'transcribe', audio: samples, place: 'gpu' });
    fill($('without'), [{ text: without.text || '(nothing)', term: false }]);
    fill($('with'), with_.text ? rewrite(with_.text, list, spoken, ordinary) : [{ text: '(nothing)', term: false }]);
    $('texts').hidden = false;
    status(
      `Took ${Math.round(with_.milliseconds.all)} ms for ${(samples.length / RATE).toFixed(1)} s of sound${problem ? ', on the CPU' : ''}.` +
        (problem ? ` ${problem}` : '') +
        (lost.length ? ` This model lacks letters for ${lost.join(', ')}. Add how it sounds after an equals sign.` : ''),
    );
  } catch (error) {
    status(`It did not work: ${(error as Error).message}`);
    stopWriter(); // if the browser took the GPU away, the next try gets a new one
  }
  waiting = false;
  busy();
}

function fill(element: HTMLElement, parts: readonly Part[]): void {
  element.replaceChildren(...parts.map(({ text, term }) => (term ? Object.assign(document.createElement('mark'), { textContent: text }) : text)));
}

// So that tests can put a recording in.
Object.assign(window, { useRecording: (samples: Float32Array) => ((recording = samples), ($('again').hidden = false), write()) });
