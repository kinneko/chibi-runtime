import type { FetchOptions } from "./index.js";
import type * as Asr from "../dist/asr/web/simd/chibi_asr.js";

/** chibi-asr's wasm-bindgen module, built with relaxed SIMD where the browser has it and with SIMD elsewhere. */
export declare function runtime(): Promise<typeof Asr>;
/** A Recognizer of the model `name` ("chibi-asr" or "chibi-asr:int4"). */
export declare function load(name?: string, options?: FetchOptions): Promise<Asr.Recognizer>;
