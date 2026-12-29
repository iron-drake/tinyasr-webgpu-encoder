# TinyASR on WebGPU

[TinyASR](https://github.com/dkaraush/tinyasr), the small speech recognition by Telegram, with its encoder on the GPU of
the browser, and with a list of terms that it should expect. It is made for short phrases, as in the live captions of
[Tabtitles](https://github.com/iron-drake/tabtitles). For long recordings, see [another port](#another-port).

- **It works**, for both kinds of models: the one for English, Russian and Ukrainian (a Zipformer2) and the one for
  Japanese (a Zapformer). It reads Telegram's model files as they are; nothing has to be converted.
- **It gives the same results as the CPU:** within 0.02 % of TinyASR's own code with exact arithmetic, after every layer.
  This was checked on GPUs that Chromium and Firefox imitate. On two real ones, it wrote the same texts as the CPU.
- **It is 1.3 to 2.4 times as fast as the CPU** on a Mac and an iPhone, more for longer phrases.
- **It takes a list of terms**, and then writes 78 % of the names and terms in English business calls correctly, instead
  of 43 %. In Japanese news, it is 92 % instead of 58 %.

## Try it

You need Node 22.18 or newer.

```sh
git clone https://github.com/iron-drake/tinyasr-webgpu-encoder.git
cd tinyasr-webgpu-encoder
npm install
npm run build
npm start      # http://localhost:3000
```

The page compares the CPU with the GPU, and lets you speak with your own list of terms. It downloads the models from
Telegram's page on Hugging Face, 33 MB for English and 39 MB for Japanese.

## Use it

```ts
import { loadEngine } from './src/load-engine.ts';
import { best } from './src/recognizer.ts';
import { formsOf, parseTerms, rewrite } from './src/terms.ts';

// `file`: an unpacked .tzf file. `clip`: a short recording, to check that the GPU calculates correctly.
const { recognizer, problem } = await best({ file, language: 'en' }, loadEngine, clip);
if (problem) console.log(`On the CPU. ${problem}`);

const terms = parseTerms('Kubernetes\nTabtitles = tab titles');
const { ordinary } = recognizer.expect(terms.flatMap(formsOf));

const { text } = await recognizer.transcribe(samples); // 16 kHz, up to 30 seconds
const parts = rewrite(text, terms, 'en', ordinary); // with the terms spelled as in the list
```

`src/worker.ts` shows how to do this away from the page, and `src/models.ts` where the files are.

## How fast it is

From the end of the sound to the text, the middle one of 7 rounds:

| | CPU | GPU | Speed-up | Encoder alone |
|---|---|---|---|---|
| **Mac, Firefox 162** | | | | |
| English, 3 s | 115 ms | 84 ms | 1.4 × | 1.6 × |
| English, 8 s | 317 ms | 162 ms | 2.0 × | 2.7 × |
| Japanese, 12 s | 809 ms | 340 ms | 2.4 × | 4.2 × |
| **iPhone 15 Pro Max, Safari 27.3** | | | | |
| English, 3 s | 82 ms | 61 ms | 1.3 × | 1.6 × |
| English, 8 s | 229 ms | 124 ms | 1.8 × | 3.2 × |
| Japanese, 12 s | 636 ms | 316 ms | 2.0 × | 4.1 × |

Short phrases gain little, because a part of the encoder's time is the same for every phrase: about 35 ms on the Mac and
25 ms on the iPhone. The GPU also needs longer after a pause. On the iPhone, the short phrase took 62 ms after a round on
the CPU, but 49 ms right after another one on the GPU.

## How it works

```
sound → features → encoder → text
        (CPU)      (GPU)     (CPU)
```

The encoder is most of the work, and one large matrix job. Writing the text takes many small steps that depend on each
other, where waiting for the GPU every time would cost more than it saves. So this stays on the CPU, in TinyASR's own code,
as WebAssembly.

**Few, large jobs.** A phrase is short: 3 seconds are 150 frames, and in the inner layers only 19. So the time goes into
starting jobs and waiting for memory, not into arithmetic. Done the usual way, with one job per operation, the English
encoder would need about 400 jobs per phrase. Here it is 102, and 90 for the Japanese one. Each workgroup takes four frames
through all steps that look at every frame by itself, in its own fast memory. A new job only begins where frames have to
see each other, for attention and convolutions over time. The programs are in `src/gpu/wgsl.ts`.

**Weights stay as small as in the file:** 4 bits each, 28 to 30 MB on the GPU, plus 12 to 18 MB of other numbers and 2 MB
per second of sound.

**Only what every browser has:** no 16-bit numbers, no subgroups, no more than 12 KB of workgroup memory and four storage
buffers. There are 13 programs per model, because layers of different sizes share them.

**One answer to wait for.** Firefox up to 163 looks only every 100 ms whether the GPU is done, unless something new is
submitted, so the page submits nothing at short intervals until then ([bug 1870699](https://bugzilla.mozilla.org/show_bug.cgi?id=1870699)).

**It does not trust the GPU blindly.** Some drivers calculate wrongly without a word, so `best` in `src/recognizer.ts` lets
it listen to a short recording first, and only uses it if the CPU hears the same.

## Terms

TinyASR cannot be given a prompt as Whisper can: there is no place where it reads text first. But while it writes, it weighs
several versions of the text against each other, and there a list of terms can tip the balance. TinyASR has something like
that itself since 19 December 2026 (`src/context.rs`). This version replaces it (`terms.rs`, in `engine/changes.patch`):

| | TinyASR's own | Here |
|---|---|---|
| What it compares | Word pieces, split in the one way that it expects | Letters, so every split counts, and capitals do not matter |
| Japanese | Finds a term only after a space, and Japanese has none between words | Finds it anywhere |
| Longer words | "Brough" also helps "Broughff" | A term has to be a whole word (except in languages with many endings, such as Russian) |
| Unclear sound | Can become "Michael Michael Michael" | A term has to be plausible by itself, and gets nothing right after itself |
| Length of the list | The first 64 terms | Any |

**A begun term must not cost the rest of the sentence.** After "Bank Colombia", an earlier version rather wrote nothing at
all than give up "Bank Colombia a la mano". So the best version without any begun term is always followed as well.

### How much it helps

Terms that were found, and in brackets how many of the terms it wrote were really said. All of this is from recordings that
were not used to choose the settings:

| | Without a list | TinyASR's own | tinyasr-gpu's | Here |
|---|---|---|---|---|
| English business calls, 96 minutes, 738 terms | 43 % (92 %) | 66 % (90 %) | 53 % (91 %) | **78 %** (88 %) |
| English sentences about software, 17 minutes, 233 terms | 57 % (100 %) | 77 % (99.4 %) | 70 % (100 %) | **88 %** (99.5 %) |
| Japanese news, 43 minutes, 144 terms | 58 % (100 %) | 60 % (100 %) | 65 % (100 %) | **92 %** (100 %) |
| Japanese developers, 15 minutes, 407 terms, with readings | 23 % (93 %) | 23 % (92 %) | 24 % (93 %) | **57 %** (96 %) |
| The same business calls, but 200 terms in the list, 611 of them said | 45 % (90 %) | 50 % (84 %) | | **69 %** (83 %) |

The rest of the text gets better, too: in the English calls, 17.1 % of all words were wrong instead of 19.5 %, in the
Japanese news 7.0 % of the characters instead of 8.1 %. (Every "uh" that it leaves out counts as wrong there.)

**The price** are names that nobody said. With a list of 40 terms, none of which came up, one of them appeared about every
three minutes, mostly first names in place of similar words. So a list should only have what will probably be said. The
longer it is, the more of its terms sound like something else, so from 50 terms on, each one counts a little less.

Apart from the last line, the lists had 25 to 90 terms on average. The recordings are from
[Contextual Earnings-22](https://huggingface.co/datasets/argmaxinc/contextual-earnings22),
[Tech-Sentences](https://huggingface.co/datasets/danielrosehill/Tech-Sentences),
[FLEURS](https://huggingface.co/datasets/google/fleurs) and
[ADLIB](https://huggingface.co/datasets/holotherapper/adlib-devterm). For tinyasr-gpu, only the
way it rates terms was rebuilt, in the same search as the others, so its own app may do better or worse.

### What a list looks like

```
Kubernetes
WebGPU
Tabtitles = tab titles, tap titles
```

After an equals sign follows what the model may write instead. That helps with made-up names, which no bonus can teach it
to spell. "WebGPU" also covers "Web GPU", and the text gets the spelling from the list. The page says which terms a model
cannot write at all, because it lacks one of their letters. In Japanese, that is the case for rare kanji such as 雀.

**In Japanese, English terms need their reading.** The model writes them in katakana, as in ウェブフック, so "Webhook" alone
hardly helps: 27 % of the developers' terms were found that way, and 57 % with lines such as `Webhook = ウェブフック`.

## Limits

- Phrases up to 30 seconds. The tables for the attention end there.
- One language at a time per GPU encoder.
- Whether it is faster than the CPU depends on the device, so the page measures it. In the best case, only the encoder's
  share of the time goes away, which is two thirds to three quarters.
- "CPU" means one thread here. TinyASR can use several, which its authors found about 1.4 times as fast with four. Browsers
  only allow that on pages with special headers (cross-origin isolation).
- The only real GPUs so far were those of a Mac, in Firefox, and an iPhone, in Safari. Nobody has tried it on Android or
  Windows. Results were only calculated for two of the 17 models that Tabtitles uses. For the others, only the plans were
  checked.

## Another port

[pfrankov/tinyasr-gpu](https://github.com/pfrankov/tinyasr-gpu) appeared two weeks earlier, and the two were written
independently. It also writes the text on the GPU, for many pieces of a recording at once: an hour takes about four seconds
on an M4 Pro, according to its documentation. It comes with a finished app with speaker names, a dictionary and search. So
it is the better choice for recordings.

This one is for phrases of a few seconds, where that gains little. It keeps the weights at 4 bits, which takes about a third
of the memory on the GPU, and its list of terms finds more (see [above](#how-much-it-helps)).

## Where things are

| | |
|---|---|
| `src/gpu/` | The encoder on the GPU: programs, the two kinds of encoder, memory, running it |
| `src/recognizer.ts` | From sound to text |
| `src/engine.ts`, `engine/` | TinyASR's own code as WebAssembly: its source, the changes, a script that builds it |
| `src/terms.ts` | Reading a list of terms, and writing them as they are in the list |
| `src/tzf.ts` | Reading TinyASR's model files |
| `src/page.ts`, `src/worker.ts` | The test page |
| `test/` | `npm test`. With `TINYASR_MODELS=<folder>`, also with real models |

## Licence

© 2026 the Tabtitles authors. This is free software without any warranty, under the
[GNU General Public License](LICENSE), version 3 or later, because TinyASR is. You may use, change and share it, as long as
others get the source code of your version under the same licence. That includes people who only open your page.

`engine/` contains the source code of the TinyASR version used here, by [Telegram](https://github.com/dkaraush/tinyasr), and
the changes to it. The recordings on the test page are from [FLEURS](https://huggingface.co/datasets/google/fleurs)
(CC BY 4.0) and from John F. Kennedy's inaugural address (public domain). The licences of the other parts of the engine are
in `public/third-party-licences.txt`.
