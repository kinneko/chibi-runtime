import type { FetchOptions } from "./index.js";
import type * as Yomi from "../dist/yomi/web/simd/chibi_yomi.js";

/** chibi-yomi's wasm-bindgen module, built with relaxed SIMD where the browser has it and with SIMD elsewhere. */
export declare function runtime(): Promise<typeof Yomi>;
/**
 * A Reader of the model `name` ("chibi-yomi" or "chibi-yomi:int8") with the English word dictionary of its repository;
 * `words` is the dictionary's text instead, or false for none.
 */
export declare function load(name?: string, options?: FetchOptions & { words?: string | false }): Promise<Yomi.Reader>;
