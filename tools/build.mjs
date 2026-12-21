// Builds each crate that makes a cdylib, with SIMD and with relaxed SIMD, into dist/<crate>/web/<simd|relaxed>/. The web
// build also runs in Node, given the .wasm file's bytes, as js/load.mjs does.
//
//   node tools/build.mjs [crate ...]
import { execFileSync } from "node:child_process";
import { readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

const ROOT = new URL("..", import.meta.url).pathname;
const BUILDS = { simd: "+simd128", relaxed: "+simd128,+relaxed-simd" };

// Panic messages carry source paths; without this the files of crates under ~/.cargo name the builder's home folder.
const CARGO = process.env.CARGO_HOME ?? join(homedir(), ".cargo");
// The standard library's files are named /rustc/<commit>/..., but rustc names those of the rust-src component where it
// is installed, and so the builder's home folder again.
const rustc = (...args) => execFileSync("rustc", args, { cwd: ROOT, encoding: "utf8" }).trim();
const commit = rustc("-vV").match(/^commit-hash: (\w+)$/m)[1];
const REMAP = `--remap-path-prefix=${CARGO}=/cargo --remap-path-prefix=${ROOT.replace(/\/$/, "")}=/chibi-runtime ` +
  `--remap-path-prefix=${rustc("--print", "sysroot")}/lib/rustlib/src/rust=/rustc/${commit}`;

const manifest = (dir) => readFileSync(join(ROOT, "crates", dir, "Cargo.toml"), "utf8");
const packageOf = (dir) => manifest(dir).match(/^name = "(.+)"/m)[1];
const crates = readdirSync(join(ROOT, "crates")).filter((dir) => manifest(dir).includes('"cdylib"'));
const named = process.argv.slice(2);
for (const dir of named) {
  if (!crates.includes(dir)) throw new Error(`crates/${dir} makes no wasm; the crates that do are ${crates.join(", ")}`);
}
const chosen = named.length > 0 ? named : crates;

// The generated JavaScript and the wasm's own glue must come from the same wasm-bindgen.
const pinned = readFileSync(join(ROOT, "Cargo.toml"), "utf8").match(/^wasm-bindgen = "=(.+)"/m)[1];
const installed = execFileSync("wasm-bindgen", ["--version"], { encoding: "utf8" }).trim().split(" ")[1];
if (installed !== pinned) throw new Error(`wasm-bindgen ${installed} is installed, and Cargo.toml pins ${pinned}`);

for (const [build, features] of Object.entries(BUILDS)) {
  execFileSync("cargo", ["build", "--locked", "--release", "--lib", "--target", "wasm32-unknown-unknown", "--target-dir", join(ROOT, "target", build),
    ...chosen.flatMap((dir) => ["-p", packageOf(dir)])], { cwd: ROOT, stdio: "inherit", env: { ...process.env, RUSTFLAGS: `-C target-feature=${features} ${REMAP}` } });
  for (const dir of chosen) {
    const lib = packageOf(dir).replaceAll("-", "_");
    const wasm = join(ROOT, "target", build, "wasm32-unknown-unknown", "release", `${lib}.wasm`);
    const out = join(ROOT, "dist", dir, "web", build);
    rmSync(out, { recursive: true, force: true });
    // The name section, 18 to 29 KB of function names for stack traces, is left out of what is published.
    execFileSync("wasm-bindgen", ["--target", "web", "--remove-name-section", "--remove-producers-section", "--out-dir", out, wasm],
                 { stdio: "inherit" });
    // The classes' [Symbol.dispose]() needs the esnext.disposable library, which a project with an older `lib` and
    // skipLibCheck off would not have; @types/node brings it in the same way.
    const types = join(out, `${lib}.d.ts`);
    writeFileSync(types, `/// <reference lib="esnext.disposable" />\n${readFileSync(types, "utf8")}`);
    const size = statSync(join(ROOT, "dist", dir, "web", build, `${lib}_bg.wasm`)).size;
    console.log(`dist/${dir}/web/${build}/${lib}_bg.wasm: ${(size / 1024).toFixed(0)} KB`);
  }
}
