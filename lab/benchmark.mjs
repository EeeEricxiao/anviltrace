// Time the import-free WebAssembly module through the same copying wrapper as the worker.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { performance } from "node:perf_hooks";
import AnvilEngine from "./runtime.js";

const [site, clips, output, reference] = process.argv.slice(2);
if (!site || !clips || process.argv.length > 6)
  throw new Error(
    "Usage: node lab/benchmark.mjs SITE CLIPS [NEW_JSON [REFERENCE_WASM]]",
  );
const read = (dir, file) => fs.readFileSync(path.join(dir, file));
const digest = (data) => createHash("sha256").update(data).digest("hex");
const samples = JSON.parse(
  fs.readFileSync(
    new URL("../study/records/examples.json", import.meta.url),
    "utf8",
  ),
);
const wasm = read(site, "engine.wasm");
const weights = read(site, "network.avm");
const histories = [];
const size = 2 * 96 * 96;
for (const spec of samples) {
  assert.match(spec.id, /^S[0-9]{6}$/);
  const clip = read(clips, spec.id + ".avc");
  assert.equal(clip.length, size * 49);
  assert.equal(digest(clip), spec.clip);
  for (const origin of [12, 24, 36])
    histories.push(clip.subarray(size * (origin - 12), size * (origin + 1)));
}
assert.equal(histories.length, 12);
const engine = await AnvilEngine.create(wasm, weights);
const previous = reference ? fs.readFileSync(reference) : null;
const baseline = previous && (await AnvilEngine.create(previous, weights));
const samplesByPath = {};
const rounds = 4;
function timed(f, key, warm) {
  const start = performance.now();
  const result = f();
  const ms = performance.now() - start;
  if (!warm) (samplesByPath[key] ??= []).push(ms);
  return result;
}
let outputBytes;
function evaluate(runtime, x, warm, prefix) {
  const maps = timed(() => runtime.predict(x), prefix + "predict", warm);
  const alt = timed(() => runtime.arrivals(0.68), prefix + "fixed", warm);
  const runs = timed(() => runtime.duration(2, 3, -1), prefix + "spells", warm);
  outputBytes = Object.values(maps).reduce((n, v) => n + v.byteLength, 0);
  assert.equal(alt.length, maps.cdf.length);
  assert.equal(runs.length, 24 * 96 * 96);
  assert.ok([alt[0], maps.cdf[0], runs[0]].every(Number.isFinite));
  return { ...maps, alt, runs };
}
const bytes = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength);
for (let round = -1; round < rounds; round++) {
  for (let i = 0; i < histories.length; i++) {
    // Rotate the first history and alternate which implementation runs first.
    const x = histories[(i + round + histories.length) % histories.length];
    const warm = round < 0;
    const run = () => evaluate(engine, x, warm, "");
    if (!baseline) {
      run();
      continue;
    }
    const ref = () => evaluate(baseline, x, warm, "reference_");
    const [a, b] = i % 2 ? [ref(), run()] : [run(), ref()];
    for (const key of Object.keys(a))
      assert.ok(
        bytes(a[key]).equals(bytes(b[key])),
        "different outputs for " + key,
      );
  }
}
const results = {};
for (const [key, milliseconds] of Object.entries(samplesByPath)) {
  const sorted = milliseconds.slice().sort((a, b) => a - b);
  function q(f) {
    const i = f * (sorted.length - 1);
    const l = Math.floor(i);
    return sorted[l] + (i - l) * (sorted[l + 1] - sorted[l]);
  }
  results[key] = {
    p10_ms: q(0.1),
    p50_ms: q(0.5),
    p90_ms: q(0.9),
    milliseconds,
  };
}
const record = {
  node: process.version,
  platform: process.platform,
  arch: process.arch,
  cpu: os.cpus()[0].model.trim(),
  wasm_sha256: digest(wasm),
  reference_sha256: previous && digest(previous),
  exported_sha256: digest(weights),
  batch_sha256: digest(Buffer.concat(histories)),
  memory_bytes: engine.memoryBytes,
  returned_bytes: outputBytes,
  warmup: histories.length,
  repeats: histories.length * rounds,
  results,
};
if (output)
  fs.writeFileSync(output, JSON.stringify(record, null, 2) + "\n", {
    flag: "wx",
  });
console.log(
  "WASM linear memory",
  engine.memoryBytes,
  "forecast output",
  outputBytes,
);
for (const [name, row] of Object.entries(results))
  console.log(
    name,
    "p10/50/90 ms",
    ...[row.p10_ms, row.p50_ms, row.p90_ms].map((v) => v.toFixed(3)),
  );
