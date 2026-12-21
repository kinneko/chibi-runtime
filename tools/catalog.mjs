// Writes js/catalog.mjs, the files the npm package fetches by name, as speech.cpp's tools/catalog does for its releases.
//
//   node tools/catalog.mjs stage <dir> asr=<checkpoint> tts=<checkpoint> yomi=<checkpoint> llm=<checkpoint>
//   node tools/catalog.mjs pin [<name>...]
//
// stage converts each checkpoint named on the command line with reference/<model>/convert.py into
// <dir>/chibi-<model>/chibi-runtime/chibi-<model>-<int8|int4>.gguf, the folder `hf upload` puts under chibi-runtime/ of
// the model's Hugging Face repository, and writes each file's size and SHA-256 into the catalog; chibi-yomi's words.tsv
// is the pinned chibi-yomi package's, which the chibi-yomi repository uploads. pin then reads each repository on Hugging
// Face at its main revision, refuses a file that is missing or differs from the catalog, and writes the revision, so a
// release of the package fetches exactly the files it was checked with. With names, pin moves only those.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const ROOT = resolve(new URL("..", import.meta.url).pathname);
const CATALOG = join(ROOT, "js", "catalog.mjs");
const WEIGHTS = { int8: "q8", int4: "q4" };
// What a person chose: each model's name, crate, repository, the type its name alone means, and its files.
const MODELS = [
  { name: "chibi-asr", crate: "asr", repository: "simulacra-inc/chibi-asr", type: "int8", types: ["int8", "int4"] },
  { name: "chibi-tts", crate: "tts", repository: "simulacra-inc/chibi-tts", type: "int4", types: ["int8", "int4"] },
  { name: "chibi-yomi", crate: "yomi", repository: "simulacra-inc/chibi-yomi", type: "int4", types: ["int8", "int4"], words: true },
  { name: "chibi-llm", crate: "llm", repository: "simulacra-inc/chibi-llm", type: "int8", types: ["int8", "int4"] },
];

const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");

function read() {
  const text = readFileSync(CATALOG, "utf8");
  return JSON.parse(text.slice(text.indexOf("{"), text.lastIndexOf("}") + 1));
}

function write(catalog) {
  writeFileSync(CATALOG, `// Written by tools/catalog.mjs: the files each name fetches, at the revision of its Hugging Face repository that this
// release was checked with. A revision of null is a model not uploaded yet, which fetches only from a URL given to it.
export default ${JSON.stringify(catalog, null, 2)};
`);
}

/** The catalog's entry for a model, made from MODELS and keeping what an earlier run wrote. */
function entry(catalog, model) {
  const old = catalog.models.find((m) => m.name === model.name);
  const kept = { name: model.name, crate: model.crate, repository: model.repository, type: model.type, revision: old?.revision ?? null };
  const files = model.types.map((type) => ({ type, file: `chibi-runtime/${model.name}-${type}.gguf` }));
  if (model.words) files.push({ type: "words", file: "words.tsv" });
  return { ...kept, files: files.map((f) => ({ ...f, ...(old?.files.find((o) => o.file === f.file) ?? {}), ...f })) };
}

function stage(dir, pairs) {
  const checkpoints = Object.fromEntries(pairs.map((p) => p.split("=")));
  const catalog = { models: MODELS.map((m) => entry(read(), m)) };
  for (const model of MODELS) {
    const checkpoint = checkpoints[model.crate];
    if (!checkpoint) continue;
    const e = catalog.models.find((m) => m.name === model.name);
    const folder = join(resolve(dir), model.name, "chibi-runtime");
    mkdirSync(folder, { recursive: true });
    for (const file of e.files) {
      let bytes;
      if (file.type === "words") {
        const path = execFileSync("uv", ["run", "--locked", "--project", join(ROOT, "reference", model.crate), "python", "-c",
                                         "import chibi_yomi; print(chibi_yomi.WORDS)"], { encoding: "utf8" }).trim();
        bytes = readFileSync(path);
      } else {
        const out = join(folder, file.file.split("/").pop());
        execFileSync("uv", ["run", "--locked", "python", "convert.py", resolve(checkpoint), out, "--weights", WEIGHTS[file.type], "--pinned"],
                     { cwd: join(ROOT, "reference", model.crate), stdio: "inherit" });
        bytes = readFileSync(out);
      }
      Object.assign(file, { size: bytes.length, sha256: sha256(bytes) });
    }
    e.revision = null;
    console.log(`${model.name}: ${e.files.map((f) => `${f.file} ${f.size}`).join(", ")}`);
  }
  write(catalog);
}

async function pin(names) {
  const catalog = { models: MODELS.map((m) => entry(read(), m)) };
  const unknown = names.find((name) => !catalog.models.some((m) => m.name === name));
  if (unknown) throw new Error(`${unknown} is not a model; the models are ${catalog.models.map((m) => m.name).join(", ")}`);
  for (const e of catalog.models) {
    if (names.length && !names.includes(e.name)) continue;
    const response = await fetch(`https://huggingface.co/api/models/${e.repository}/revision/main?blobs=true`);
    if (!response.ok) throw new Error(`${e.repository}: ${response.status} ${response.statusText}`);
    const api = await response.json();
    for (const file of e.files) {
      const sibling = api.siblings.find((s) => s.rfilename === file.file);
      if (!sibling) throw new Error(`${e.repository} has no ${file.file} at ${api.sha}`);
      let got = sibling.lfs ? { size: sibling.lfs.size, sha256: sibling.lfs.sha256 } : null;
      if (!got) {
        const bytes = new Uint8Array(await (await fetch(`https://huggingface.co/${e.repository}/resolve/${api.sha}/${file.file}`)).arrayBuffer());
        got = { size: bytes.length, sha256: sha256(bytes) };
      }
      if (got.size !== file.size || got.sha256 !== file.sha256) {
        throw new Error(`${e.repository}: ${file.file} at ${api.sha} is ${got.size} bytes with SHA-256 ${got.sha256}, ` +
                        `not the staged ${file.size} bytes with ${file.sha256}`);
      }
    }
    e.revision = api.sha;
    console.log(`${e.name}: ${e.repository} at ${api.sha}`);
  }
  write(catalog);
}

const [command, ...rest] = process.argv.slice(2);
if (command === "stage" && rest.length >= 2) stage(rest[0], rest.slice(1));
else if (command === "pin") await pin(rest);
else throw new Error("usage: node tools/catalog.mjs stage <dir> <model>=<checkpoint>... | pin [<name>...]");
