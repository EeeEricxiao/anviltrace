import assert from "node:assert/strict";
import peak from "./peak.js";
import rank from "./probability.js";

const cell = (a, b) => [a, b, 0, 0, 0, 0];
const p = [
  ...cell(0.75, 0.5),
  ...cell(0.625, 0.625),
  ...cell(0.375, 0.25),
  ...Array(54).fill(0),
];
const w = [0.125, 3, 1, 1, 1, 1, 1];
const close = (a, b) => assert.ok(Math.abs(a - b) < 2e-13, `${a} != ${b}`);

// Eighths contain every nonzero boundary. Enumerate all refresh choices
// and all possible old and new rank intervals for the first three scans.
for (const rates of [
  [0, 0],
  [1, 1],
  [0.75, 0.375],
]) {
  const keep = [...rates, ...Array(9).fill(0)];
  const paths = [];
  let z = 0;
  for (let mask = 0; mask < 4; mask++) {
    const f = mask & 1,
      g = mask & 2;
    const chance =
      ((f ? rates[0] : 1 - rates[0]) * (g ? rates[1] : 1 - rates[1])) / 512;
    for (let i = 0; i < 512; i++) {
      const a = i & 7,
        b = f ? a : (i >> 3) & 7,
        c = g ? b : (i >> 6) & 7;
      const cats = [a, b, c].map(
        (x, t) => Number(x < 8 * p[t * 6]) + Number(x < 8 * p[t * 6 + 1]),
      );
      const mass = chance * w[Math.max(...cats)];
      paths.push({ cats, mass });
      z += mass;
    }
  }
  for (const k of [0, 1, 5])
    for (const length of [1, 2, 3, 12]) {
      const result = peak.compare(p, keep, w, k, length);
      const single = p.filter((v, i) => i % 6 === k);
      const original = rank.curve(single, keep, -1, length);
      const expected = (f) =>
        paths.reduce((s, v) => s + v.mass * f(v.cats), 0) / z;
      for (let t = 0; t < 12; t++) {
        const seen = (row) => row.slice(0, t + 1).map((v) => v > k);
        close(
          result.tilted.by[t],
          expected((row) => seen(row).some(Boolean)),
        );
        close(
          result.tilted.point[t],
          expected((row) => row[t] > k),
        );
        close(
          result.tilted.first[t],
          expected((row) => row.findIndex((v) => v > k) === t),
        );
        close(
          result.tilted.run[t],
          expected((row) => {
            let n = 0;
            for (const hit of seen(row)) {
              n = hit ? n + 1 : 0;
              if (n >= length) return 1;
            }
            return 0;
          }),
        );
        close(result.raw.point[t], single[t]);
        close(result.raw.by[t], original.cdf[t]);
        close(result.raw.run[t], original.run[t]);
        close(result.raw.count[t], original.pmf[t]);
      }
      for (let s = 0; s <= 12; s++)
        close(
          result.tilted.count[s],
          expected((row) => row.filter((v) => v > k).length === s),
        );
      for (let m = 0; m <= 6; m++)
        close(
          result.tilted.peak[m],
          expected((row) => Math.max(...row) === m),
        );
      const possible = new Set(
        paths.filter((v) => v.mass > 0).map((v) => v.cats.join("")),
      );
      for (const path of result.paths) {
        assert.ok(possible.has(path.slice(0, 3).join("")));
        assert.ok(!path.slice(3).some(Boolean));
      }
      assert.deepEqual(result.paths, peak.compare(p, keep, w, k, length).paths);
    }
}
const r = Array(11).fill(0.7);
for (const invalid of [
  [p, r, w, 6, 1],
  [p, r, w, 0, 13],
  [p.slice(1), r, w, 0, 3],
  [p, [], w, 0, 3],
  [p, r, [0, ...w.slice(1)], 0, 3],
  [[0, ...p.slice(1)], r, w, 0, 3],
  [p, r, w, 0, 3, -1],
])
  assert.throws(() => peak.compare(...invalid));
console.log(
  "Peak paths agree with all 2,048 rank / transition combinations for three retention laws.",
);
