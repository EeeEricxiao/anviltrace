import assert from "node:assert/strict";
import { score } from "./replay.mjs";

const pixels = 96 * 96;
const zeros = new Float32Array(72 * pixels);
const none = new Uint8Array(24 * pixels);
assert.deepEqual(score(zeros, zeros, none), { point: 0, first: 0, time: 0 });
const all = new Uint8Array(none.length).fill(219);
assert.deepEqual(score(zeros, zeros, all), { point: 1, first: 1, time: 2 });
const obs = none.slice();
// Exactly one crossing of code 16 at the second future lead. Changes
// in the pooled mean channel do not change verification.
obs[2 * pixels] = 16;
obs[3 * pixels] = 16;
const m = 6 * pixels;
assert.deepEqual(score(zeros, zeros, obs), {
  point: 1 / (12 * m),
  first: 11 / (12 * m),
  time: 2 / m,
});
const pt = zeros.slice(),
  first = zeros.slice();
pt[m] = 0.25;
for (let j = 1; j < 12; j++) first[j * m] = 0.25;
assert.deepEqual(score(pt, first, obs), {
  point: 0.75 ** 2 / (12 * m),
  first: (11 * 0.75 ** 2) / (12 * m),
  time: (2 * 0.75 ** 2) / m,
});
for (let j = 1; j < 12; j++) first[j * m] = 1;
pt[m] = 1;
assert.deepEqual(score(pt, first, obs), { point: 0, first: 0, time: 0 });
obs[4 * pixels] = 16;
assert.deepEqual(score(pt, first, obs), {
  point: 1 / (12 * m),
  first: 0,
  time: 0,
});
assert.throws(() => score(pt, first, obs.subarray(1)));
console.log("Independent issue score fixtures passed");
