import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import { fetchChecked, repositoryFile } from "../js/fetch.mjs";

const original = Uint8Array.of(1, 2, 3);
const changed = Uint8Array.of(1, 2, 4);

function fixture(t, name, { git = false } = {}) {
  const key = "words.tsv";
  const size = original.length;
  const metadata = git
    ? { size, blobId: createHash("sha1").update(`blob ${size}\0`).update(original).digest("hex") }
    : { lfs: { size, sha256: createHash("sha256").update(original).digest("hex") } };
  const cache = new Map();
  const store = {
    match: (url) => cache.get(url)?.clone(),
    put: (url, response) => cache.set(url, response),
    delete: (url) => cache.delete(url),
  };
  const previous = { caches: globalThis.caches, isSecureContext: globalThis.isSecureContext };
  Object.assign(globalThis, { caches: { open: async () => store }, isSecureContext: true });
  t.after(() => Object.assign(globalThis, previous));

  const source = { downloads: 0, body: original };
  t.mock.method(globalThis, "fetch", async (url) => {
    if (url.includes("/api/models/")) return Response.json({ sha: "commit", siblings: [{ rfilename: key, ...metadata }] });
    source.downloads++;
    return new Response(source.body);
  });
  return { cache, source, load: () => repositoryFile(`example/${name}`, key) };
}

for (const git of [false, true]) {
  test(`a damaged ${git ? "Git" : "LFS"} cache entry is replaced with verified bytes`, async (t) => {
    const { cache, source, load } = fixture(t, git ? "git" : "lfs", { git });
    assert.deepEqual(await load(), original);
    const [key] = cache.keys();
    cache.set(key, new Response(changed));
    assert.deepEqual(await load(), original);
    assert.deepEqual(await load(), original);
    assert.equal(source.downloads, 2);
  });
}

test("a failed repair returns neither damaged copy and leaves the cache empty", async (t) => {
  const { cache, source, load } = fixture(t, "repair");
  await load();
  const [key] = cache.keys();
  cache.set(key, new Response(original.subarray(0, 1)));
  source.body = changed;
  await assert.rejects(load());
  assert.equal(cache.size, 0);
  source.body = original;
  assert.deepEqual(await load(), original);
});

test("a response exceeding the declared file size is cancelled before it finishes", async (t) => {
  const { cache, source, load } = fixture(t, "limit");
  let cancelled = false;
  let chunks = 0;
  source.body = new ReadableStream({
    pull(controller) {
      if (++chunks > 5) controller.close();
      else controller.enqueue(original);
    },
    cancel() { cancelled = true; },
  });
  await assert.rejects(load());
  assert.equal(cancelled, true);
  assert.equal(cache.size, 0);
});

test("fetchChecked refuses bytes other than the ones its size and SHA-256 name", async (t) => {
  t.mock.method(globalThis, "fetch", async () => new Response(changed));
  const want = { size: original.length, sha256: createHash("sha256").update(original).digest("hex") };
  await assert.rejects(fetchChecked("https://example.invalid/file.bin", want, { cache: false }), /SHA-256/);
});
