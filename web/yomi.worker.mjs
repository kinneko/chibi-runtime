// chibi-yomi in a worker. In: {type: "load", url, words}, {type: "read", text}. Out: status, loaded, read, error.
import { build, fetchBytes, memoryMB, place, runtime } from "../js/load.mjs";
import { finished, sentences } from "../js/frontend.js";

// The wasm builds, in dist/ beside js/, wherever the page is served.
const DIST = new URL("../dist", import.meta.url).href;

let yomi = null;
let reader = null;
const post = (message) => postMessage(message);

async function load({ url, words }) {
  const started = performance.now();
  yomi = await runtime("yomi", DIST);
  const [bytes, list] = await Promise.all([
    fetchBytes(url, (f) => post({ type: "status", text: `Loading ${Math.round(f * 100)}%` })),
    fetch(words).then((r) => r.text()),
  ]);
  const fetched = performance.now();
  place(yomi, bytes);
  reader = yomi.Reader.from_reserved();
  const count = reader.set_dictionary(list);
  // The first sentence is slower: the browser compiles the busy code fully only once it has run.
  reader.read_layer1("こんにちは。");
  post({ type: "loaded", build, bytes: bytes.length, fetchMs: fetched - started, loadMs: performance.now() - fetched, words: count,
         memoryMB: memoryMB(yomi) });
}

function read({ text }) {
  const started = performance.now();
  const results = sentences(finished(text)).map((sentence) => {
    const plain = sentence.normalize("NFKC").trim();
    const mark = performance.now();
    const reading = JSON.parse(reader.read(plain));
    const layer = JSON.parse(reader.read_layer1(plain));
    return { sentence, reading: reading.reading, tokens: reading.tokens, symbols: layer.symbols, pitch: layer.pitch, error: layer.error,
             ms: performance.now() - mark };
  });
  post({ type: "read", results, totalMs: performance.now() - started, characters: [...text].length, memoryMB: memoryMB(yomi) });
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") await load(data);
    else if (data.type === "read") read(data);
  } catch (error) {
    post({ type: "error", message: String(error?.message ?? error) });
  }
};
