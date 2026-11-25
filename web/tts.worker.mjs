// chibi-tts with chibi-yomi as its reader, in a worker, reading as chibi-tts's demo does through the package's Speaker:
// sentences, chibi-yomi's layer 1, js/frontend.js, then the voice model. In: {type: "load", url, yomi: {url, words}},
// {type: "speak", text, voice, speed}. Out: status, loaded, sentence, done, error.
import { build, fetchBytes, memoryMB, place, runtime } from "../js/load.mjs";
import { finished, sentences } from "../js/frontend.js";
import { Speaker, limitPeak } from "../js/tts.mjs";

// The wasm builds, in dist/ beside js/, wherever the page is served.
const DIST = new URL("../dist", import.meta.url).href;

let tts = null;
let yomi = null;
let speaker = null;
const post = (message, transfer) => postMessage(message, transfer ?? []);

async function load({ url, yomi: chosen }) {
  const started = performance.now();
  [tts, yomi] = await Promise.all([runtime("tts", DIST), runtime("yomi", DIST)]);
  const [bytes, yomiBytes, words] = await Promise.all([
    fetchBytes(url, (f) => post({ type: "status", text: `Loading ${Math.round(f * 100)}%` })),
    fetchBytes(chosen.url),
    fetch(chosen.words).then((r) => r.text()),
  ]);
  const fetched = performance.now();
  place(tts, bytes);
  place(yomi, yomiBytes);
  const reader = yomi.Reader.from_reserved();
  const count = reader.set_dictionary(words);
  speaker = new Speaker(tts.Synthesizer.from_reserved(), reader);
  // The first text is slower: the browser compiles the busy code fully only once it has run.
  speaker.speak("こんにちは。");
  post({ type: "loaded", build, bytes: bytes.length + yomiBytes.length, fetchMs: fetched - started, loadMs: performance.now() - fetched,
         voices: speaker.voices, sampleRate: speaker.sampleRate, words: count,
         memoryMB: { tts: memoryMB(tts), yomi: memoryMB(yomi) } });
}

function speak({ text, voice, speed }) {
  const started = performance.now();
  const chunks = [];
  const phonemes = [];
  let readMs = 0;
  let modelMs = 0;
  let firstMs = 0;
  for (const sentence of sentences(finished(text))) {
    let mark = performance.now();
    const utterances = speaker.utterances(sentence);
    readMs += performance.now() - mark;
    for (const utterance of utterances) {
      mark = performance.now();
      chunks.push(speaker.synthesize(utterance, { voice, speed }));
      modelMs += performance.now() - mark;
      firstMs ||= performance.now() - started;
      phonemes.push({ sentence, text: utterance.text });
    }
  }
  if (!chunks.length) throw new Error("chibi-tts reads Japanese sentences only.");
  const audio = new Float32Array(chunks.reduce((sum, c) => sum + c.length, 0));
  let offset = 0;
  for (const chunk of chunks) {
    audio.set(chunk, offset);
    offset += chunk.length;
  }
  limitPeak(audio);
  post({ type: "done", audio, sampleRate: speaker.sampleRate, phonemes, firstMs, readMs, modelMs, totalMs: performance.now() - started,
         memoryMB: { tts: memoryMB(tts), yomi: memoryMB(yomi) } }, [audio.buffer]);
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") await load(data);
    else if (data.type === "speak") speak(data);
  } catch (error) {
    post({ type: "error", message: String(error?.message ?? error) });
  }
};
