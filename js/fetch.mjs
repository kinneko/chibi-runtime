// Model files by name from the catalog: fetched from Hugging Face at the revision this release was checked with, their
// size and SHA-256 checked, and kept in the browser's Cache Storage by their SHA-256.
import catalog from "./catalog.mjs";
import { fetchBytes } from "./load.mjs";

export { catalog };

const CACHE = "chibi-runtime";

/** The catalog's model and file for a name: "chibi-asr", "chibi-asr:int4", or "chibi-yomi:words". */
export function resolve(name) {
  const [model, type] = name.split(":");
  const entry = catalog.models.find((m) => m.name === model);
  if (!entry) throw new Error(`${model} is not in chibi-runtime's catalog, which has ${catalog.models.map((m) => m.name).join(", ")}`);
  const file = entry.files.find((f) => f.type === (type ?? entry.type));
  if (!file) throw new Error(`${model} has no file of type ${type}; it has ${entry.files.map((f) => f.type).join(", ")}`);
  return { entry, file };
}

/** The Hugging Face URL of a name's file, or null while its model is not uploaded. */
export function urlOf(name) {
  const { entry, file } = resolve(name);
  return entry.revision ? `https://huggingface.co/${entry.repository}/resolve/${entry.revision}/${file.file}` : null;
}

async function sha256(bytes) {
  if (!globalThis.crypto?.subtle) {
    throw new Error("checking a model file needs crypto.subtle, which a page has only in a secure context (https or localhost)");
  }
  return Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)), (b) => b.toString(16).padStart(2, "0")).join("");
}

/**
 * The bytes of a name's file. `url` fetches it from elsewhere (a mirror, or a file: URL in Node); it is checked against
 * the catalog all the same. `progress` gets the fraction received. `cache: false` neither reads nor keeps it in Cache
 * Storage, which exists only in a browser's secure context.
 */
export async function fetchModel(name, { url, progress, cache = true } = {}) {
  const { entry, file } = resolve(name);
  const where = url ?? urlOf(name);
  if (!where) throw new Error(`${entry.name} is not uploaded yet: give { url } to fetch ${file.file} from elsewhere`);
  const store = cache && globalThis.caches && globalThis.isSecureContext ? await caches.open(CACHE) : null;
  // Cache Storage keys are http(s) requests; this one is never fetched, and names the content.
  const key = `https://chibi-runtime.invalid/${file.sha256}/${file.file.split("/").pop()}`;
  const kept = await store?.match(key);
  if (kept) return new Uint8Array(await kept.arrayBuffer());
  const bytes = await fetchBytes(where, progress);
  if (bytes.length !== file.size) throw new Error(`${where} has ${bytes.length} bytes, not the ${file.size} of ${name}`);
  const got = await sha256(bytes);
  if (got !== file.sha256) throw new Error(`${where} has SHA-256 ${got}, not the ${file.sha256} of ${name}`);
  await store?.put(key, new Response(bytes));
  return bytes;
}

/** The text of a name's file, such as "chibi-yomi:words". */
export async function fetchText(name, options) {
  return new TextDecoder().decode(await fetchModel(name, options));
}
