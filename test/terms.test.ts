import assert from 'node:assert/strict';
import { test } from 'node:test';
import { formsOf, parseTerms, rewrite } from '../src/terms.ts';

const write = (text: string, list: string, language = 'en', ordinary: string[] = []) =>
  rewrite(text, parseTerms(list), language, ordinary).map(({ text, term }) => (term ? `[${text}]` : text)).join('');

test('reads a list as people type it', () => {
  assert.deepEqual(parseTerms(' Kubernetes \n\nTabtitles = tab titles, tap  titles\nＷｅｂＧＰＵ＝ウェブGPU、ウェブジーピーユー\nKubernetes®'), [
    { written: 'Kubernetes', heard: [] },
    { written: 'Tabtitles', heard: ['tab titles', 'tap titles'] },
    { written: 'WebGPU', heard: ['ウェブGPU', 'ウェブジーピーユー'] },
  ]);
  assert.deepEqual(formsOf({ written: 'WebGPU', heard: ['web gee'] }), ['WebGPU', 'Web GPU', 'web gee']);
  assert.deepEqual(formsOf({ written: 'Toshiba', heard: [] }), ['Toshiba']);
});

test('writes terms as they are in the list', () => {
  assert.equal(write('We run Web GPU and web-gpu with webgpu.', 'WebGPU'), 'We run [WebGPU] and [WebGPU] with [WebGPU].');
  assert.equal(write('Tab titles is live. I like tab titles.', 'Tabtitles = tab titles'), '[Tabtitles] is live. I like [Tabtitles].');
  assert.equal(write('Three iphones, one iPhone.', 'iPhone'), 'Three [iPhone]s, one [iPhone].');
  assert.equal(write('Paprika and paprika', 'paprika'), '[Paprika] and [paprika]');
  assert.equal(write('Run SystemCTL, NPM and fire-store with kinesis.', 'systemctl\nnpm\nFirestore = fire store\nKinesis'), 'Run [systemctl], [npm] and [Firestore] with [Kinesis].');
  assert.equal(write('Chunk Size matters, the Chunk size too. We use sql and SQL.', 'chunk size\nSQL'), '[chunk size] matters, the [Chunk size] too. We use [SQL] and [SQL].');
  assert.equal(write('İstanbul, istanbul', 'İstanbul', 'tr'), '[İstanbul], [İstanbul]');
  assert.equal(write("At McDonald's, or Mcdonald’s", 'McDonald’s'), 'At [McDonald’s], or [McDonald’s]');
});

test('leaves ordinary words alone', () => {
  const list = 'Will\nMark\nREST\nIT\nGo\nHeard It = herd';
  assert.equal(write('We will mark it, and Will will rest. Go to IT.', list, 'en', ['Will', 'Mark', 'REST', 'IT', 'Go']), 'We will mark it, and [Will] will rest. [Go] to [IT].');
  // unless the list says so
  assert.equal(write('The rest of it', 'REST API = rest', 'en', ['rest']), 'The [REST API] of it');
  assert.equal(write('We use rest.', 'REST = rest', 'en', ['REST']), 'We use [REST].');
});

test('leaves everything else alone', () => {
  assert.equal(write('A category of cats', 'cat'), 'A category of [cat]s');
  assert.equal(write('राम ग्राम', 'राम', 'hi'), '[राम] ग्राम');
  assert.equal(write('Nothing here', ''), 'Nothing here');
  assert.equal(write('', 'cat'), '');
  assert.equal(write('C++ (really)', 'C++\n(really)'), '[C++] [(really)]');
  assert.equal(write('We met - finally - at noon.', '---\nnoon'), 'We met - finally - at [noon].');
});

test('finds the longest term, and Japanese ones anywhere', () => {
  assert.equal(write('The New York Times in New York', 'New York\nNew York Times'), 'The [New York Times] in [New York]');
  assert.equal(write('次はウェブGPUとクバネティスの話です。', 'WebGPU = ウェブGPU\nクバネティス', 'ja'), '次は[WebGPU]と[クバネティス]の話です。');
  assert.equal(write('東京大学病院とウェブフックエンドポイント', '大学\nWebhook = ウェブフック', 'ja'), '東京[大学]病院と[Webhook]エンドポイント');
});

test('does not find Japanese terms in the middle of other words', () => {
  const list = 'LINE = ライン\nWord = ワード\nRust = ラスト\nMeta = メタ\nserver = サーバ, サーバー\nWindows = ウィンドウズ';
  assert.equal(write('オンライン会議のガイドライン、パスワード、イラスト、メタル、online', list, 'ja'), 'オンライン会議のガイドライン、パスワード、イラスト、メタル、online');
  assert.equal(write('ラインで送って、ワードとlineで開く。', list, 'ja'), '[LINE]で送って、[Word]と[LINE]で開く。');
  assert.equal(write('ウィンドウズサーバーのAPIとサーバとサーバー', list, 'ja'), '[Windows] [server]のAPIと[server]と[server]');
});
