// Writes mecari/google/, the files of Google's that chibi-runtime-mecari runs, from simulacra-inc/mecari-web at the
// revision mecari/files.mjs names, each checked against its size and SHA-256 there: the script as a module, the .wasm
// and Google's LICENSE. It refuses a model at that revision other than the one files.mjs names, which a page fetches.
// npm pack runs it in mecari/.
//
//   node tools/mecari.mjs
import { createHash } from "node:crypto";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import files from "../mecari/files.mjs";

const ROOT = resolve(new URL("..", import.meta.url).pathname);
const OUT = join(ROOT, "mecari", "google");
const HUB = "https://huggingface.co";

const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");

async function fetched(want) {
  const url = `${HUB}/${files.repository}/resolve/${files.revision}/${want.file}`;
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status} ${response.statusText}`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (bytes.length !== want.size || sha256(bytes) !== want.sha256) {
    throw new Error(`${url} is ${bytes.length} bytes with SHA-256 ${sha256(bytes)}, not the ${want.size} bytes with ${want.sha256} of mecari/files.mjs`);
  }
  return bytes;
}

const response = await fetch(`${HUB}/api/models/${files.repository}/revision/${files.revision}?blobs=true`);
if (!response.ok) throw new Error(`${files.repository} at ${files.revision}: ${response.status} ${response.statusText}`);
const model = (await response.json()).siblings.find((s) => s.rfilename === files.model.file)?.lfs;
if (model?.size !== files.model.size || model?.sha256 !== files.model.sha256) {
  throw new Error(`${files.repository} at ${files.revision} has no ${files.model.file} of ${files.model.size} bytes with SHA-256 ${files.model.sha256}`);
}

const [script, wasm, license] = await Promise.all([files.script, files.wasm, files.license].map(fetched));
rmSync(OUT, { recursive: true, force: true });
mkdirSync(OUT, { recursive: true });
// The script is a classic one that defines loadMecariWasm. Called as a function it runs as it would by a <script>, but
// from the package's own files; in Node it asks for require and __dirname, which index.mjs gives it.
const text = new TextDecoder().decode(script);
if (!text.startsWith("#!/usr/bin/env node\n")) throw new Error(`${files.script.file} no longer starts with #!/usr/bin/env node`);
writeFileSync(join(OUT, "mecari_wasm_wrapper.mjs"), `// Google's ${files.script.file} from ${files.repository} at ${files.revision},
// SHA-256 ${files.script.sha256}, written by tools/mecari.mjs of chibi-runtime.
// Its text is unchanged but for its first line, #!/usr/bin/env node, which is left out. The function around it gives it
// what it asks of Node and returns the loadMecariWasm it defines.
export default function (require, __filename, __dirname) {
${text.slice(text.indexOf("\n") + 1)}
return loadMecariWasm;
}
`);
writeFileSync(join(OUT, files.wasm.file), wasm);
writeFileSync(join(OUT, "LICENSE"), license);
console.log(`mecari/google/: ${files.script.file} as a module, ${files.wasm.file} and LICENSE, from ${files.repository} at ${files.revision}`);
