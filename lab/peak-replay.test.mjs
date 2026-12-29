// The terminal replay uses only Node's built-ins and the deployed map functions.
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createHash } from "node:crypto";
import { test } from "node:test";
import {
  compareIssue,
  configuration,
  integrate,
  readClip,
  score,
} from "./peak-replay.mjs";
import law from "./peak.js";

const n = 96 * 96;
test("terminal averages use inclusive cutoffs and reject invalid probabilities", () => {
  const p = new Float64Array(n).fill(0.25),
    y = new Uint8Array(n).fill(218);
  y[0] = 219;
  assert.deepEqual(integrate(p, y, 219), {
    hits: 1,
    forecast: 0.25,
    brier: (0.75 ** 2 + (n - 1) * 0.25 ** 2) / n,
  });
  p[n - 1] = NaN;
  assert.throws(() => integrate(p, y, 219), /Invalid/);
  assert.throws(() => integrate(p.slice(1), y, 219), /shape/);
});

test("an intermediate hit counts at all six levels, even if it disappears", () => {
  // Fixed mass .75 at category 0 and .25 at 6. Multiplying the latter by three
  // gives posterior occurrence probability .5 at all thresholds.
  const prior = new Float64Array(n * 7);
  for (let i = 0; i < n; i++) {
    prior[7 * i] = 0.75;
    prior[7 * i + 6] = 0.25;
  }
  const global = new Float64Array(7).fill(1);
  global[6] = 3;
  const context = new Float64Array(7 * n).fill(1);
  const future = new Uint8Array(24 * n);
  future[8 * n + 17] = 219;
  future[6 * n + 7] = 16;
  // The second channel must never supply the peak.
  future[23 * n + 301] = 230;
  const field = { prior, global, context };
  const row = score(field, future);
  assert.equal(Object.keys(row).length, 43);
  assert.equal(row.unsupported, 1);
  assert.equal(row["observed-16"], 2);
  for (const k of [74, 133, 160, 181, 219])
    assert.equal(row["observed-" + k], 1);
  assert.equal(row["global/brier-16"], 0.25);
  assert.equal(row["global/forecast-219"], 0.5);
  assert.equal(row["context/forecast-219"], 0.25);
  assert.equal(row["raw/brier-219"], (0.75 ** 2 + (n - 1) * 0.25 ** 2) / n);
  const source = { ...row, unsupported: 0 };
  const errors = {};
  const avg = compareIssue(row, source, errors);
  assert.equal(Object.keys(errors).length, 36);
  assert.equal(avg[0], avg[2]);
  assert.equal(avg[1], 0.25);
  assert.throws(() => compareIssue(row, { ...source, "observed-74": 0 }, {}));
  assert.throws(
    () => compareIssue(row, { ...source, "raw/brier-16": 1 }, {}),
    /discrepancy/,
  );
  assert.throws(() => compareIssue(row, { ...source, "raw/brier-16": "" }, {}));
  future[0] = 255;
  assert.throws(() => score(field, future), /Missing/);
});

test("deterministic histories produce consistent terminal maps for each adjustment", () => {
  const p = new Float32Array(n * 72);
  p.fill(1, 0, n * 4);
  const field = law.prepare(
    new Uint8Array(26 * n),
    p,
    new Float32Array(n * 11).fill(0.8),
    {
      global: [Array(7).fill(0)],
      context: Array.from({ length: 8 }, () => Array(7).fill(0)),
    },
  );
  const y = new Uint8Array(24 * n);
  y.fill(160, 22 * n, 23 * n);
  const row = score(field, y);
  for (const key in row)
    if (key.includes("/brier-")) assert.ok(row[key] < 1e-26);
  assert.equal(row.unsupported, 0);
});

test("reject foreign engines, unknown panels and substituted cache records", (t) => {
  assert.throws(
    () => configuration("select", Buffer.alloc(1), Buffer.alloc(1)),
    /panel/,
  );
  assert.throws(() => configuration("sep", Buffer.alloc(1), Buffer.alloc(1)));
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "anviltrace test "));
  const tag = "R19092802137894-4-1473";
  const folder = path.join(root, "pooled");
  const file = path.join(folder, tag + ".bin");
  fs.mkdirSync(folder);
  const data = Buffer.alloc(n * 98);
  fs.writeFileSync(file, data, { flag: "wx" });
  t.after(() => {
    fs.unlinkSync(file);
    fs.rmdirSync(folder);
    fs.rmdirSync(root);
  });
  const pool_sha256 = createHash("sha256").update(data).digest("hex");
  assert.ok(readClip(root, { tag, pool_sha256 }).equals(data));
  assert.throws(() => readClip(root, { tag: "../" + tag, pool_sha256 }));
  assert.throws(() => readClip(root, { tag, pool_sha256: "a".repeat(64) }));
});
