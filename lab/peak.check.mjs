// Deliver the exact WASM outputs to the independent Python parity runner.
import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import engine from "./runtime.js";
import law from "./peak.js";

const [wasm, network, folder] = process.argv.slice(2);
const net = await engine.create(
  fs.readFileSync(wasm),
  fs.readFileSync(network),
);
const config = JSON.parse(
  fs.readFileSync(new URL("../study/peak/records/fit.json", import.meta.url)),
);
const params = Object.fromEntries(
  Object.entries(config.adjustments).map(([key, v]) => [
    key,
    v.final.coefficients,
  ]),
);
const clips = JSON.parse(fs.readFileSync(path.join(folder, "examples.json")));
const size = 96 * 96;
const direct = (x) =>
  ["point", "by", "first", "run", "count", "peak"].flatMap((k) =>
    Array.from(x[k]),
  );

for (const meta of clips) {
  if (!/^(S\d{6}|R\d{14}-\d{4})$/.test(meta.id))
    throw new Error("Unexpected example ID");
  const all = fs.readFileSync(path.join(folder, meta.id + ".avc"));
  assert.equal(createHash("sha256").update(all).digest("hex"), meta.clip);
  for (const origin of [12, 24, 36]) {
    const observed = new Uint8Array(
      all.subarray((origin - 12) * size * 2, (origin + 1) * size * 2),
    );
    const output = net.predict(observed);
    const field = law.prepare(observed, output.point, output.keep, params);
    const fields = Object.fromEntries(
      law.modes.map((m) => [
        m,
        Array.from({ length: 6 }, (_, k) => law.surface(field, m, -16, k)),
      ]),
    );
    const positions = [0, 95, 48 * 97, 95 * 96, size - 1, 3129];
    for (const k of [2, 5]) {
      const delta = fields.context[k].delta;
      let at = 0;
      for (let j = 1; j < size; j++)
        if (Math.abs(delta[j]) > Math.abs(delta[at])) at = j;
      positions.push(at);
    }
    for (const i of new Set(positions)) {
      const point = Array.from(
        { length: 72 },
        (_, t) => output.point[t * size + i],
      );
      const keep = Array.from(
        { length: 11 },
        (_, t) => output.keep[t * size + i],
      );
      const tests = [];
      for (const mode of law.modes) {
        const values = [];
        for (let k = 0; k < 6; k++) {
          const length = [1, 2, 3, 4, 6, 12][(i + k) % 6];
          const z = law.inspect(field, mode, -16, i, k, length, 17);
          const grid = fields[mode][k];
          assert.ok(Math.abs(z.raw.by[11] - grid.raw[i]) < 1e-12);
          assert.ok(Math.abs(z.tilted.by[11] - grid.tilted[i]) < 1e-12);
          values.push([length, ...direct(z.tilted)]);
        }
        tests.push({ mode, values });
      }
      console.log(
        JSON.stringify({ id: meta.id, origin, i, point, keep, tests }),
      );
    }
  }
}
