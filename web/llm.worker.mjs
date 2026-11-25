// chibi-llm in a worker. In: {type: "load", url}, {type: "reply", id, prompt, temperature, topK, topP, penalty, max}, {type: "stop"},
// {type: "reset"}. Out: status, loaded (with the file's chat format and sampling settings as defaults), token (the reply so
// far), done, error.
import { build, fetchBytes, memoryMB, place, runtime } from "../js/load.mjs";

// The wasm builds, in dist/ beside js/, wherever the page is served.
const DIST = new URL("../dist", import.meta.url).href;

let wasm = null;
let llm = null;
let stopped = 0;
const post = (message) => postMessage(message);

// A message posted to itself lets a "stop" that arrived meanwhile run between two tokens.
const channel = new MessageChannel();
const yieldNow = () => new Promise((resolve) => {
  channel.port1.onmessage = () => resolve();
  channel.port2.postMessage(0);
});

async function load({ url }) {
  const started = performance.now();
  wasm = await runtime("llm", DIST);
  const bytes = await fetchBytes(url, (f) => post({ type: "status", text: `Loading ${Math.round(f * 100)}%` }));
  const fetched = performance.now();
  place(wasm, bytes);
  llm = wasm.Llm.from_reserved((Math.random() * 2 ** 31) >>> 0);
  post({ type: "loaded", build, bytes: bytes.length, fetchMs: fetched - started, loadMs: performance.now() - fetched,
         kinds: JSON.parse(llm.kinds()), defaults: JSON.parse(llm.defaults()), memoryMB: memoryMB(wasm) });
}

async function reply({ id, prompt, temperature, topK, topP, penalty, max }) {
  const ticket = stopped;
  const started = performance.now();
  const fed = llm.begin(llm.encode(prompt));
  const prefillMs = performance.now() - started;
  const tokens = [];
  for (let i = 0; i < max; i++) {
    const t = llm.next(temperature, topK, topP, penalty);
    if (t < 0) break;
    tokens.push(t);
    post({ type: "token", id, text: llm.decode(Uint32Array.from(tokens)) });
    await yieldNow();
    if (stopped !== ticket) break;
  }
  const decodeMs = performance.now() - started - prefillMs;
  post({ type: "done", id, text: llm.decode(Uint32Array.from(tokens)), stopped: stopped !== ticket, fed, prefillMs,
         tokens: tokens.length, msPerToken: tokens.length ? decodeMs / tokens.length : 0, memoryMB: memoryMB(wasm) });
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") await load(data);
    else if (data.type === "reply") await reply(data);
    else if (data.type === "stop") stopped++;
    else if (data.type === "reset") llm.reset();
  } catch (error) {
    post({ type: "error", id: data.id, message: String(error?.message ?? error) });
  }
};
