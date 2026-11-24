export interface CatalogFile { type: string; file: string; size: number; sha256: string }
export interface CatalogModel { name: string; crate: string; repository: string; type: string; revision: string | null; files: CatalogFile[] }
export declare const catalog: { models: CatalogModel[] };

export interface FetchOptions {
  /** Fetch the file from here instead of Hugging Face (a mirror, or a file: URL in Node); it is checked all the same. */
  url?: string | URL;
  /** Gets the fraction received, where the length is known. */
  progress?: (fraction: number) => void;
  /** false neither reads nor keeps the file in Cache Storage. */
  cache?: boolean;
}

/** The catalog's model and file for a name: "chibi-asr", "chibi-asr:int4", or "chibi-yomi:words". */
export declare function resolve(name: string): { entry: CatalogModel; file: CatalogFile };
/** The Hugging Face URL of a name's file, or null while its model is not uploaded. */
export declare function urlOf(name: string): string | null;
/** The bytes of a name's file, checked against the catalog's size and SHA-256. */
export declare function fetchModel(name: string, options?: FetchOptions): Promise<Uint8Array>;
/** The text of a name's file, such as "chibi-yomi:words". */
export declare function fetchText(name: string, options?: FetchOptions): Promise<string>;

/** Whether this browser has relaxed SIMD, and so which build the model modules load. */
export declare const relaxed: boolean;
export declare const build: "relaxed" | "simd";
export declare function fetchBytes(url: string | URL, progress?: (fraction: number) => void): Promise<Uint8Array>;
/** Writes a model file into a model module's memory, for its from_reserved to read. */
export declare function place(module: { reserve(length: number): number; wasm_memory(): WebAssembly.Memory }, bytes: Uint8Array): void;
export declare function memoryMB(module: { wasm_memory(): WebAssembly.Memory }): number;
