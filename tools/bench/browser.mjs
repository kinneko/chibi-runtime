// Opens tools/bench/<page>.html in headless Chromium, driven over the DevTools protocol with Node's own WebSocket, and prints
// what the page's `window.bench` resolves to. The repository is served at /, and each --file name=path at /files/<name>.
// Measure here rather than in a browser another tool drives: a debugger attached by such a tool made wasm about 3 times slower
// (2026-11-22, M5).
//
//   node tools/bench/browser.mjs <page> [--build simd|relaxed] [--file name=path ...] [--param key=value ...] [--out result.json]
//
// CHROMIUM names the browser to run; Playwright's chrome-headless-shell is the default.
import { spawn } from "node:child_process";
import { createReadStream, existsSync, mkdtempSync, rmSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { extname, join, resolve } from "node:path";

const ROOT = resolve(new URL("../..", import.meta.url).pathname);
const CHROMIUM = process.env.CHROMIUM ?? `${process.env.HOME}/Library/Caches/ms-playwright/chromium_headless_shell-1248/` +
  "chrome-headless-shell-mac-arm64/chrome-headless-shell";
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };

const argv = process.argv.slice(2);
const page = argv[0];
const values = (name) => argv.flatMap((a, i) => (argv[i - 1] === name ? [a] : []));
const pairs = (name) => Object.fromEntries(values(name).map((pair) => [pair.slice(0, pair.indexOf("=")), pair.slice(pair.indexOf("=") + 1)]));
const files = Object.fromEntries(Object.entries(pairs("--file")).map(([name, path]) => [name, resolve(path)]));
const build = values("--build")[0] ?? "simd";
const out = values("--out")[0];
if (!existsSync(join(ROOT, "tools/bench", `${page}.html`))) throw new Error(`tools/bench/${page}.html does not exist`);
for (const [name, path] of Object.entries(files)) if (!existsSync(path)) throw new Error(`--file ${name}: ${path} does not exist`);

const server = createServer((req, res) => {
  const path = decodeURIComponent(new URL(req.url, "http://x").pathname);
  const file = path.startsWith("/files/") ? files[path.slice("/files/".length)] : join(ROOT, path);
  if (!file || !file.startsWith(path.startsWith("/files/") ? "/" : ROOT) || !existsSync(file) || !statSync(file).isFile()) {
    res.writeHead(404).end();
    return;
  }
  res.writeHead(200, { "Content-Type": TYPES[extname(file)] ?? "application/octet-stream", "Content-Length": statSync(file).size });
  createReadStream(file).pipe(res);
});
await new Promise((done) => server.listen(0, "127.0.0.1", done));
const origin = `http://127.0.0.1:${server.address().port}`;

const profile = mkdtempSync(join(tmpdir(), "chibi-bench-"));
const chromium = spawn(CHROMIUM, [
  "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run", "--no-default-browser-check",
  "--disable-background-timer-throttling", "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows",
  "about:blank",
], { stdio: ["ignore", "ignore", "pipe"] });
const browserWs = await new Promise((done, fail) => {
  let text = "";
  chromium.stderr.on("data", (chunk) => {
    text += chunk;
    const m = text.match(/DevTools listening on (ws:\/\/\S+)/);
    if (m) done(m[1]);
  });
  chromium.on("exit", (code) => fail(new Error(`Chromium exited with ${code}: ${text}`)));
});
const targets = await (await fetch(`http://127.0.0.1:${new URL(browserWs).port}/json/list`)).json();
const ws = new WebSocket(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
await new Promise((done) => ws.addEventListener("open", done, { once: true }));
let nextId = 0;
const waiting = new Map();
ws.addEventListener("message", (event) => {
  const msg = JSON.parse(event.data);
  if (msg.id !== undefined && waiting.has(msg.id)) {
    waiting.get(msg.id)(msg);
    waiting.delete(msg.id);
  } else if (msg.method === "Runtime.consoleAPICalled" || msg.method === "Runtime.exceptionThrown") {
    console.error("[page]", JSON.stringify(msg.params).slice(0, 500));
  }
});
const send = (method, params = {}) => new Promise((done) => {
  const id = ++nextId;
  waiting.set(id, done);
  ws.send(JSON.stringify({ id, method, params }));
});

let exitCode = 0;
try {
  await send("Runtime.enable");
  await send("Page.enable");
  const query = new URLSearchParams({ build, ...pairs("--param"), ...Object.fromEntries(Object.keys(files).map((name) => [name, `/files/${name}`])) });
  await send("Page.navigate", { url: `${origin}/tools/bench/${page}.html?${query}` });
  let ready = false;
  for (let i = 0; i < 100 && !ready; i++) {
    const r = await send("Runtime.evaluate", { expression: "typeof window.bench === 'object'", returnByValue: true });
    ready = r.result?.result?.value === true;
    if (!ready) await new Promise((done) => setTimeout(done, 100));
  }
  const r = await send("Runtime.evaluate", { expression: "window.bench.then((v) => JSON.stringify(v))", awaitPromise: true, returnByValue: true });
  if (r.result?.exceptionDetails || !r.result?.result) throw new Error(JSON.stringify(r.result?.exceptionDetails ?? r));
  const result = JSON.parse(r.result.result.value);
  result.browser = (await send("Browser.getVersion")).result?.product;
  console.log(`${page} (${build}) in ${result.browser} headless`);
  for (const line of result.lines) console.log(line);
  if (out) writeFileSync(out, JSON.stringify(result, null, 1));
} catch (e) {
  console.error(e);
  exitCode = 1;
} finally {
  ws.close();
  chromium.kill();
  server.close();
  await new Promise((done) => setTimeout(done, 300));
  rmSync(profile, { recursive: true, force: true });
}
process.exit(exitCode);
