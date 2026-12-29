import fs from "node:fs";
import assert from "node:assert/strict";
import engine from "./runtime.js";
import rank from "./probability.js";
import { performance } from "node:perf_hooks";

const [wasmPath, modelPath, historyPath] = process.argv.slice(2);
const wasm = fs.readFileSync(wasmPath);
const weights = fs.readFileSync(modelPath);
const history = new Uint8Array(fs.readFileSync(historyPath));
const z = await engine.create(wasm, weights);
assert.throws(() => z.duration(0, 3));
const data = z.predict(history);
for (const args of [
  [-1, 3],
  [6, 3],
  [0, 1.5],
  [1, 0],
  [1, 13],
  [0, 3, 1.1],
  [0, 3, NaN],
])
  assert.throws(() => z.duration(...args));

const pixels = 96 * 96;
let error = 0;
const close = (a, b) => {
  const d = Math.abs(a - b);
  if (!(d < 1.5e-6)) throw new Error([a, b, d].join(" / "));
  error = Math.max(d, error);
};
let paths = 0;
const times = [];
for (const r of [-1, 0.68, 0, 1]) {
  const single = z.arrivals(r);
  for (let k = 0; k < 6; k++) {
    for (let n = 1; n <= 12; n++) {
      const start = performance.now();
      const maps = z.duration(k, n, r);
      times.push(performance.now() - start);
      assert.equal(maps.length, 24 * pixels);
      for (let j = 0; j < pixels; j++) {
        for (let t = 0; t < 12; t++) {
          const i = t * pixels + j;
          const count = maps[i],
            run = maps[i + 12 * pixels];
          if (!(run >= 0 && count >= run - 1.5e-6 && count <= 1))
            throw new Error("inclusion");
          if (n === 1) {
            close(count, single[(t * 6 + k) * pixels + j]);
            close(run, count);
          }
          if (n === 12) close(count, run);
          if (t + 1 < n && (count !== 0 || run !== 0))
            throw new Error("premature completion");
          if (t && (count < maps[i - pixels] || run < maps[i + 11 * pixels]))
            throw new Error("decrease");
        }
        // Dense comparison for the default query. Probe the remaining
        // lengths, cutoffs and controls on a fixed lattice and all corners.
        if (
          !(r === -1 && n === 3) &&
          j % 251 !== 0 &&
          ![95, pixels - 96, pixels - 1].includes(j)
        )
          continue;
        const p = Array.from(
          { length: 12 },
          (_, t) => data.point[(t * 6 + k) * pixels + j],
        );
        const keep = Array.from(
          { length: 11 },
          (_, t) => data.keep[t * pixels + j],
        );
        const law = rank.curve(p, keep, r, n);
        close(
          law.countBy[11],
          law.pmf.slice(n).reduce((a, b) => a + b, 0),
        );
        for (let t = 0; t < 12; t++) {
          close(law.run[t], maps[(t + 12) * pixels + j]);
          close(law.countBy[t], maps[t * pixels + j]);
        }
        paths++;
      }
    }
  }
}
times.sort((a, b) => a - b);
console.log(paths, "reference laws, maximum absolute error", error);
console.log(
  "12 pairs of maps per query, median ms",
  times[Math.floor(times.length / 2)],
);
console.log("Module memory bytes", z.memoryBytes);
