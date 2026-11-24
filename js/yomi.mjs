// chibi-yomi from the npm package: its build for this browser, a model file by name, and a Reader of it.
import { fetchModel, fetchText } from "./fetch.mjs";
import { initialised, place, relaxed } from "./load.mjs";

/** chibi-yomi's wasm-bindgen module, built with relaxed SIMD where the browser has it and with SIMD elsewhere. */
export const runtime = async () => relaxed
  ? initialised(await import("../dist/yomi/web/relaxed/chibi_yomi.js"), new URL("../dist/yomi/web/relaxed/chibi_yomi_bg.wasm", import.meta.url))
  : initialised(await import("../dist/yomi/web/simd/chibi_yomi.js"), new URL("../dist/yomi/web/simd/chibi_yomi_bg.wasm", import.meta.url));

/**
 * A Reader of the model `name` ("chibi-yomi" or "chibi-yomi:int8") with the English word dictionary of its repository.
 * `words` is the dictionary's text instead, or false for none; the other options are fetchModel's, for the model file.
 */
export async function load(name = "chibi-yomi", { words, ...options } = {}) {
  const yomi = await runtime();
  const [bytes, dictionary] = await Promise.all([
    fetchModel(name, options),
    words === undefined ? fetchText(`${name.split(":")[0]}:words`, { cache: options.cache }) : words,
  ]);
  place(yomi, bytes);
  const reader = yomi.Reader.from_reserved();
  if (dictionary) reader.set_dictionary(dictionary);
  return reader;
}
