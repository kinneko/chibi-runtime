// chibi-asr from the npm package: its build for this browser, a model file by name, and a Recognizer of it.
import { fetchModel } from "./fetch.mjs";
import { initialised, place, relaxed } from "./load.mjs";

/** chibi-asr's wasm-bindgen module, built with relaxed SIMD where the browser has it and with SIMD elsewhere. */
export const runtime = async () => relaxed
  ? initialised(await import("../dist/asr/web/relaxed/chibi_asr.js"), new URL("../dist/asr/web/relaxed/chibi_asr_bg.wasm", import.meta.url))
  : initialised(await import("../dist/asr/web/simd/chibi_asr.js"), new URL("../dist/asr/web/simd/chibi_asr_bg.wasm", import.meta.url));

/** A Recognizer of the model `name` ("chibi-asr" or "chibi-asr:int4"); `options` are fetchModel's. */
export async function load(name = "chibi-asr", options = {}) {
  const asr = await runtime();
  place(asr, await fetchModel(name, options));
  return asr.Recognizer.from_reserved();
}
