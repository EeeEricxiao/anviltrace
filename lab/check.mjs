import fs from "node:fs";
import assert from "node:assert/strict";
import engine from "./runtime.js";
import Trace from "./trace.js";
import Frames from "./codec.js";
import Rank from "./probability.js";

const [wasmPath, modelPath, historyPath] = process.argv.slice(2);
const wasm = fs.readFileSync(wasmPath);
const weights = fs.readFileSync(modelPath);
const history = new Uint8Array(fs.readFileSync(historyPath));
const z = await engine.create(wasm, weights);
const data = z.predict(history);
const n = Frames.pixels;

function close(a, b, tol = 2e-6) {
  assert.ok(
    Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= tol,
    [a, b, tol].join(" / "),
  );
}
// The browser-side cell calculation integrates rank bands. The map kernel
// instead uses the last-refresh dynamic program. Check all 55,296 paths.
let largest = 0;
for (let i = 0; i < n; i++) {
  const keep = Array.from({ length: 11 }, (_, t) => data.keep[t * n + i]);
  for (let k = 0; k < 6; k++) {
    const p = Array.from(
      { length: 12 },
      (_, t) => data.point[(t * 6 + k) * n + i],
    );
    const s = Rank.law(p, keep, 3);
    close(
      s.pmf.reduce((a, b) => a + b),
      1,
      1e-10,
    );
    close(
      s.pmf.reduce((a, b, j) => a + j * b, 0),
      s.expected,
      1e-10,
    );
    close(s.first.reduce((a, b) => a + b) + s.none, 1, 1e-10);
    for (let t = 0; t < 12; t++) {
      const map = data.cdf[(t * 6 + k) * n + i];
      const err = Math.abs(map - s.cdf[t]);
      largest = Math.max(err, largest);
      close(s.cdf[t], map);
      assert.ok(s.run[t] <= s.cdf[t] + 1e-10);
      assert.ok(s.run[t] >= (s.run[t - 1] || 0));
    }
  }
}
console.log("All cell and map CDFs agree. Largest difference", largest);

const last = history.subarray(24 * n, 25 * n);
const cuts = [16, 74, 133, 160, 181, 219];
let offscreen = 0,
  partial = 0;
for (let j = 0; j < n; j += 11) {
  for (let t = 0; t < 12; t++)
    for (let k = 0; k < 6; k++) {
      const z = Trace.query(
        data,
        last,
        j % 96,
        Math.floor(j / 96),
        k,
        cuts[k],
        t,
      );
      close(
        z.weights.reduce((a, b) => a + b),
        1,
      );
      close(
        z.terms.reduce((a, b) => a + b),
        z.total,
      );
      z.terms.forEach((p, i) => assert.ok(p >= 0 && p <= z.weights[i] + 2e-5));
      if (z.valid === 0) offscreen++;
      if (z.valid > 0 && z.valid < 0.9999999) partial++;
    }
}
assert.ok(offscreen > 0 && partial > 0);
console.log("Source weights and contributions checked", offscreen, partial);
const patch = last.slice().fill(0);
patch[0] = 160;
const corner = Trace.distribution(patch, -0.5, -0.5, 160);
close(corner.valid, 0.25);
close(corner.m[0], 0.25);
close(corner.m[1], 1 / 16);
close(corner.m[2], 1 / 64);
for (let j = 0; j < 4; j++) {
  const corrupted = Buffer.from(weights);
  corrupted[j * 4] ^= 1;
  const bad = await engine.create(wasm, corrupted);
  assert.throws(() => bad.predict(history));
}
// Test each SIMD lane, including the last weight. The exponent mask
// must reject both signs of infinity as well as noncanonical NaNs.
for (const [lane, bits] of [
  0x7f800000, 0xff800000, 0x7f800001, 0xffc00001,
].entries()) {
  const corrupted = Buffer.from(weights);
  corrupted.writeUInt32LE(bits, weights.length - 16 + lane * 4);
  const bad = await engine.create(wasm, corrupted);
  assert.throws(() => bad.predict(history), /\(-2\)/);
  assert.throws(() => bad.arrivals(0.68));
}
await assert.rejects(() => engine.create(wasm, weights.subarray(1)));
for (const rate of [0, 0.3, 0.67, 0.99, 1]) {
  const altered = z.arrivals(rate);
  const cell = 48 * 96 + 48;
  for (let k = 0; k < 6; k++) {
    const p = Array.from(
      { length: 12 },
      (_, t) => data.point[(6 * t + k) * n + cell],
    );
    const s = Rank.curve(p, Array(11).fill(0.5), rate, 3);
    // All transitions must explicitly be supplied to a single-cell query.
    assert.equal(s.first.length, 12);
    s.cdf.forEach((v, t) => close(v, altered[(6 * t + k) * n + cell]));
  }
}
const tiny = Rank.law([0.4, 0.4, 0.4], [0, 0], 2);
close(tiny.cdf[2], 0.784);
close(tiny.run[2], 0.256);
close(Rank.law([0.4, 0.4, 0.4], [1, 1], 3).run[2], 0.4);
assert.throws(() => Rank.law([0.2, 0.3], []));
assert.throws(() => Rank.law([0.2, NaN], [0.3]));
assert.throws(() => Frames.read(history, "npy"));
assert.deepEqual(Frames.read(history, "avh"), history);
assert.throws(() => Frames.read(history.subarray(0, -1), "avh"));
assert.throws(() =>
  Frames.read(new Uint8Array(history.length).fill(255), "avh"),
);
assert.ok(Frames.maps(data.point, data.cdf).length === 128 + 144 * n * 4);
console.log("Corruption, edge cases and all constant-retention checks passed");
