import fs from "node:fs";
import assert from "node:assert/strict";
import engine from "./runtime.js";

const [wasmPath, modelPath] = process.argv.slice(2);
const wasm = fs.readFileSync(wasmPath);
const weights = fs.readFileSync(modelPath);
const model = await engine.create(wasm, weights);
assert.throws(() => model.arrivals());
const hLen = 26 * 96 * 96;
const x = fs.readFileSync(0);
assert.equal(x.length, hLen);
const y = model.predict(x);
const endpoints = [0, 0.625, 1].map((rate) => model.arrivals(rate));
assert.deepEqual(model.arrivals(), y.cdf);
assert.throws(() => model.arrivals(Infinity));
assert.throws(() => model.arrivals(null));
assert.throws(() => model.arrivals(1.001));
assert.throws(() => model.predict(x.subarray(1)));
assert.throws(() => model.arrivals());
let corrupt = Buffer.from(x);
corrupt[0] = 255;
assert.throws(() => model.predict(corrupt));
corrupt = Buffer.from(x);
corrupt[0] = 1;
corrupt[96 * 96] = 2;
assert.throws(() => model.predict(corrupt));
assert.deepEqual(model.predict(x).point, y.point);
for (const arr of [...Object.values(y), ...endpoints]) {
  process.stdout.write(Buffer.from(arr.buffer));
}
