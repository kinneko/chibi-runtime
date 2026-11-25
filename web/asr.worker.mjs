// chibi-asr in a worker. In: {type: "load", url}, {type: "port", port} (the microphone's 16 kHz samples), {type: "start"},
// {type: "stop"}, {type: "audio", samples} (a whole clip at 16 kHz). Out: status, loaded, partial, final, error.
import { build, fetchBytes, memoryMB, place, runtime } from "../js/load.mjs";

// The wasm builds, in dist/ beside js/, wherever the page is served.
const DIST = new URL("../dist", import.meta.url).href;

const RATE = 16000;
const PARTIAL_EVERY = 0.4 * RATE;
// How far the samples handled may lag the clock before a caption is skipped.
const LATE = 0.25;

let wasm = null;
let recognizer = null;
let parts = null;
let length = 0;
let sincePartial = 0;
let startedAt = 0;
const post = (message) => postMessage(message);

function int16(chunks, total) {
  const out = new Int16Array(total);
  let at = 0;
  for (const c of chunks) {
    for (let i = 0; i < c.length; i++) out[at + i] = Math.max(-32768, Math.min(32767, Math.round(c[i] * 32767)));
    at += c.length;
  }
  return out;
}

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

function feed(samples) {
  if (!parts) return;
  if (length === 0) startedAt = performance.now() - (samples.length / RATE) * 1000;
  parts.push(samples);
  length += samples.length;
  sincePartial += samples.length;
  if (sincePartial < PARTIAL_EVERY) return;
  // The microphone sends in real time, and a caption runs over the whole recording so far, so it takes longer as the
  // recording grows: on a Pixel 8a, past 8 s it took longer than the 0.64 s between two (2026-11-25). The samples then
  // queued without end, and Stop waited behind them. A caption waits while the samples handled lag the clock.
  if ((performance.now() - startedAt) / 1000 - length / RATE > LATE) return;
  sincePartial = 0;
  const started = performance.now();
  const partial = JSON.parse(recognizer.stream(int16(parts, length)));
  post({ type: "partial", ctc: partial.ctc, kana: partial.kana, ms: performance.now() - started, seconds: length / RATE });
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") await load(data);
    else if (data.type === "port") data.port.onmessage = ({ data: samples }) => feed(samples);
    else if (data.type === "start") [parts, length, sincePartial] = [[], 0, 0];
    else if (data.type === "stop") {
      const clip = int16(parts ?? [], length);
      parts = null;
      if (clip.length > 0) recognize(clip, "Microphone");
    } else if (data.type === "audio") recognize(data.samples, data.name);
  } catch (error) {
    post({ type: "error", message: String(error?.message ?? error) });
  }
};
