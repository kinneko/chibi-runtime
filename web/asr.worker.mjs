// chibi-asr in a worker. In: {type: "load", url}, {type: "port", port} (the microphone's 16 kHz samples), {type: "start"},
// {type: "stop"}, {type: "audio", samples} (a whole clip at 16 kHz). Out: status, loaded, partial, final, stopped, error.
// The microphone goes to a Listener, which ends an utterance where the speaker pauses: each gives a final.
import { build, fetchBytes, memoryMB, place, runtime } from "../js/load.mjs";

// The wasm builds, in dist/ beside js/, wherever the page is served.
const DIST = new URL("../dist", import.meta.url).href;

const RATE = 16000;

let wasm = null;
let recognizer = null;
let listener = null;
let caption = "";
const post = (message) => postMessage(message);

const int16 = (samples) => Int16Array.from(samples, (v) => Math.max(-32768, Math.min(32767, Math.round(v * 32767))));

async function load({ url }) {
  const started = performance.now();
  wasm = await runtime("asr", DIST);
  const bytes = await fetchBytes(url, (f) => post({ type: "status", text: `Loading ${Math.round(f * 100)}%` }));
  const fetched = performance.now();
  place(wasm, bytes);
  recognizer = wasm.Recognizer.from_reserved();
  // The first recognition is slower: the browser compiles the busy code fully only once it has run.
  recognizer.recognize(new Int16Array(RATE / 2));
  post({ type: "loaded", build, bytes: bytes.length, fetchMs: fetched - started, loadMs: performance.now() - fetched,
         kinds: JSON.parse(recognizer.kinds()), memoryMB: memoryMB(wasm) });
}

function recognize(samples, source) {
  const started = performance.now();
  const result = JSON.parse(recognizer.recognize(samples));
  post({ type: "final", result, source, seconds: samples.length / RATE, ms: performance.now() - started, memoryMB: memoryMB(wasm) });
}

/** What the listener heard in `seconds` of the recording, which took it `ms`. */
function heard({ utterances, partial }, seconds, ms) {
  for (const result of utterances) {
    post({ type: "final", result, source: "Microphone", seconds: result.end - result.start, ms: result.ms, memoryMB: memoryMB(wasm) });
  }
  if (partial && partial !== caption) post({ type: "partial", ctc: partial, ms, seconds });
  caption = partial;
}

function feed(samples) {
  if (!listener) return;
  const started = performance.now();
  const result = JSON.parse(listener.push(int16(samples)));
  heard(result, samples.length / RATE, performance.now() - started);
}

function stop() {
  if (!listener) return;
  heard(JSON.parse(listener.finish()), 0, 0);
  listener.free();
  listener = null;
  post({ type: "stopped" });
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") await load(data);
    else if (data.type === "port") data.port.onmessage = ({ data: samples }) => feed(samples);
    else if (data.type === "start") [listener, caption] = [recognizer.listen(), ""];
    else if (data.type === "stop") stop();
    else if (data.type === "audio") recognize(data.samples, data.name);
  } catch (error) {
    post({ type: "error", message: String(error?.message ?? error) });
  }
};
