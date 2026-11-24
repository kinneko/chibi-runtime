// Serves the repository on 127.0.0.1 for web/ and the benches, with the model files models.local.json lists at
// /models/<id> and the list itself, without paths, at /models.json.
//
//   node tools/serve.mjs [--port 8800]
//
// models.local.json is not in Git, since its paths are this machine's. `with` names files that go with a model, served
// at /models/<id>/<name>:
//   [{ "id": "llm-v16k-q8", "family": "llm", "label": "Vocab 16k · int8", "path": "~/data/chibi-llm/v16k-q8.gguf" },
//    { "id": "yomi-int4", "family": "yomi", "label": "int4", "path": "~/x/yomi.gguf", "with": { "words": "~/x/words.tsv" } }]
import { createReadStream, existsSync, readFileSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, resolve } from "node:path";

const ROOT = resolve(new URL("..", import.meta.url).pathname);
const TYPES = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
  ".wasm": "application/wasm", ".json": "application/json", ".tsv": "text/tab-separated-values; charset=utf-8",
};
// The page's tabs, each at its own path.
const TABS = ["llm", "asr", "tts", "yomi"];
const argv = process.argv.slice(2);
const port = Number(argv[argv.indexOf("--port") + 1]) || 8800;

const listed = existsSync(join(ROOT, "models.local.json")) ? JSON.parse(readFileSync(join(ROOT, "models.local.json"), "utf8")) : [];
const files = new Map();
const local = (id, path) => {
  const full = path.replace(/^~(?=\/)/, process.env.HOME);
  if (!existsSync(full)) throw new Error(`models.local.json: ${id} points at ${full}, which does not exist`);
  return full;
};
const list = [];
for (const model of listed) {
  if (files.has(`/models/${model.id}`)) throw new Error(`models.local.json: ${model.id} is listed twice`);
  const path = local(model.id, model.path);
  files.set(`/models/${model.id}`, path);
  const extra = Object.fromEntries(Object.entries(model.with ?? {}).map(([name, p]) => {
    files.set(`/models/${model.id}/${name}`, local(model.id, p));
    return [name, `/models/${model.id}/${name}`];
  }));
  list.push({ id: model.id, family: model.family, label: model.label, size: statSync(path).size, url: `/models/${model.id}`, with: extra });
}

const server = createServer((req, res) => {
  const path = decodeURIComponent(new URL(req.url, "http://x").pathname);
  if (path === "/" || TABS.includes(path.slice(1))) {
    const page = join(ROOT, "web/index.html");
    res.writeHead(200, { "Content-Type": TYPES[".html"], "Content-Length": statSync(page).size, "Cache-Control": "no-cache" });
    createReadStream(page).pipe(res);
    return;
  }
  if (path === "/models.json") {
    res.writeHead(200, { "Content-Type": TYPES[".json"], "Cache-Control": "no-cache" }).end(JSON.stringify(list));
    return;
  }
  let file = path.startsWith("/models/") ? files.get(path) : join(ROOT, path);
  if (file && !path.startsWith("/models/") && !file.startsWith(ROOT)) file = undefined;
  if (file && existsSync(file) && statSync(file).isDirectory()) file = join(file, "index.html");
  if (!file || !existsSync(file) || !statSync(file).isFile()) {
    res.writeHead(404).end();
    return;
  }
  res.writeHead(200, { "Content-Type": TYPES[extname(file)] ?? "application/octet-stream", "Content-Length": statSync(file).size, "Cache-Control": "no-cache" });
  createReadStream(file).pipe(res);
});
server.listen(port, "127.0.0.1", () => console.log(`http://127.0.0.1:${port}/ (${list.length} models from models.local.json)`));
