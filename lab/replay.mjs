// Score the same WASM module, parameters and runtime used in the browser.
// No PyTorch, training checkpoints, GPU or network requests are involved.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import AnvilEngine from "./runtime.js";

const pixels = 96 * 96,
  levels = [16, 74, 133, 160, 181, 219];
const methods = ["main-4357", "constant-4357", "independent", "shared"];
const shards = [
  null,
  null,
  null,
  null,
  "2018-0701_1231",
  "2019-0101_0630",
  "2019-0701_1231",
  "2019-0901_1231",
];
const sizes = { validation: 635, test: 1050, transfer: 1466 };
const records = fileURLToPath(new URL("../study/records/", import.meta.url));
const sha = (buf) => createHash("sha256").update(buf).digest("hex");

export function score(point, cdf, future) {
  assert.equal(future.length, 24 * pixels);
  assert.equal(point.length, 72 * pixels);
  assert.equal(cdf.length, point.length);
  let pt = 0,
    first = 0,
    time = 0;
  const peak = new Uint8Array(pixels);
  const step = 6 * pixels;
  for (let t = 0; t < 12; t++) {
    const start = t * 2 * pixels;
    for (let k = 0; k < 6; k++) {
      const row = t * step + k * pixels,
        cut = levels[k];
      for (let i = 0; i < pixels; i++) {
        const j = row + i;
        const p = point[j],
          a = cdf[j],
          last = t ? cdf[j - step] : 0;
        const single = future[start + i] >= cut;
        const before = peak[i] >= cut;
        const e = p - Number(single);
        const f = a - Number(single || before);
        // Mutually exclusive first-hit categories plus no hit by 60 min.
        const d = a - last - Number(single && !before);
        pt += e * e;
        first += f * f;
        time += d * d;
        if (t === 11) time += f * f;
      }
    }
    for (let i = 0; i < pixels; i++)
      peak[i] = Math.max(peak[i], future[start + i]);
  }
  return {
    point: pt / (12 * step),
    first: first / (12 * step),
    time: time / step,
  };
}

function inputs(split) {
  const folder = path.join(records, split);
  const summary = JSON.parse(
    fs.readFileSync(path.join(folder, "summary.json"), "utf8"),
  );
  assert.equal(summary.split, split);
  assert.equal(summary.events, sizes[split]);
  const fit = fs.readFileSync(path.join(records, "fit.json"));
  assert.equal(sha(fit), summary.fit_sha256);
  const cases = fs.readFileSync(path.join(folder, "cases.csv"));
  assert.equal(sha(cases), summary.files["cases.csv"]);
  // The issue files are generated numeric tables with simple ASCII ids.
  const text = cases.toString("ascii");
  assert.ok(!text.includes('"') && !text.includes("\r"));
  const lines = text.trimEnd().split("\n");
  const header = lines.shift().split(",");
  assert.deepEqual(header.slice(0, 5), [
    "id",
    "shard",
    "index",
    "origin",
    "issue_utc",
  ]);
  assert.equal(lines.length, sizes[split] * 3);
  const rows = lines.map((line) => {
    const row = line.split(",");
    assert.equal(row.length, header.length);
    return Object.fromEntries(header.map((v, i) => [v, row[i]]));
  });
  return { summary, rows, fit: JSON.parse(fit.toString("ascii")) };
}

// Optional comparison runs an earlier engine with the very same weights.
export async function replay(root, wasm, packed, split, reference = null) {
  if (!Object.hasOwn(sizes, split))
    throw new Error("Use validation, test or transfer");
  const { summary, rows, fit } = inputs(split);
  const expected = fit.weights[methods[0]];
  assert.equal(packed.subarray(16, 48).toString("hex"), expected);
  const engine = await AnvilEngine.create(wasm, packed);
  const rates = [-1, fit.retention[methods[0]], 0, 1];
  const previous = reference && (await AnvilEngine.create(reference, packed));
  const maps = createHash("sha256");
  const bytes = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength);
  let compared = 0;
  function equal(a, b, name) {
    assert.ok(bytes(a).equals(bytes(b)), "different float32 bytes in " + name);
    maps.update(bytes(a));
    compared += a.byteLength;
  }
  const metrics = {};
  const seen = new Set(),
    hash = createHash("sha256");
  for (let i = 0; i < rows.length; i += 3) {
    const { id, shard, index } = rows[i];
    assert.match(id, /^[SR][0-9]+(?:-[0-9]{4})?$/);
    assert.ok(Number.isInteger(+shard) && shards[+shard]);
    assert.ok(!seen.has(id));
    seen.add(id);
    const p = path.join(root, shards[+shard], "pooled", id + ".bin");
    assert.equal(fs.statSync(p).size, 98 * pixels);
    const raw = fs.readFileSync(p);
    hash.update(raw);
    for (let j = 0; j < 3; j++) {
      const row = rows[i + j],
        t = 12 * (j + 1);
      assert.deepEqual(
        [row.id, row.shard, row.index, row.origin],
        [id, shard, index, String(t)],
      );
      const end = (t + 1) * 2 * pixels;
      const history = raw.subarray(end - 26 * pixels, end);
      const result = engine.predict(history);
      if (previous) {
        const old = previous.predict(history);
        for (const name of ["point", "cdf", "keep", "offset", "blend"])
          equal(result[name], old[name], id + "/" + t + "/" + name);
      }
      const future = raw.subarray(end, end + 24 * pixels);
      for (let m = 0; m < methods.length; m++) {
        const cdf = m ? engine.arrivals(rates[m]) : result.cdf;
        if (previous && m)
          equal(
            cdf,
            previous.arrivals(rates[m]),
            id + "/" + t + "/" + methods[m],
          );
        for (const [task, value] of Object.entries(
          score(result.point, cdf, future),
        )) {
          if (task === "point" && m) continue;
          const key = task + "/" + methods[m];
          const error = Math.abs(value - Number(row[key]));
          assert.ok(
            error <= 2e-6,
            "Issue loss mismatch for " + id + " " + t + " " + key + " " + error,
          );
          const totals = (metrics[key] ??= {
            mean: 0,
            max_abs_issue_error: 0,
            mean_abs_issue_error: 0,
          });
          totals.mean += value;
          totals.mean_abs_issue_error += error;
          totals.max_abs_issue_error = Math.max(
            totals.max_abs_issue_error,
            error,
          );
        }
      }
      if (previous) {
        // Cycle all 6 x 12 x 4 combinations, one map pair per issue.
        const seq = i + j;
        const args = [
          seq % 6,
          1 + (Math.floor(seq / 6) % 12),
          rates[Math.floor(seq / 72) % 4],
        ];
        equal(
          engine.duration(...args),
          previous.duration(...args),
          id + "/" + t + "/spells",
        );
      }
    }
    if ((i / 3 + 1) % 100 === 0)
      console.log(split, i / 3 + 1, "of", summary.events);
  }
  assert.equal(hash.digest("hex"), summary.pooled_sha256);
  assert.equal(seen.size, summary.events);
  assert.equal(Object.keys(metrics).length, 9);
  for (const [key, total] of Object.entries(metrics)) {
    total.mean /= rows.length;
    total.mean_abs_issue_error /= rows.length;
    total.published = summary.averages[key];
    assert.ok(
      Math.abs(total.mean - total.published) < 1e-7,
      "Mean score mismatch for " + key,
    );
  }
  return {
    split,
    events: seen.size,
    issues: rows.length,
    node: process.version,
    pooled_sha256: summary.pooled_sha256,
    model_sha256: expected,
    wasm_sha256: sha(wasm),
    exported_sha256: sha(packed),
    cases_sha256: summary.files["cases.csv"],
    metrics,
    ...(previous
      ? {
          bitwise: {
            reference_sha256: sha(reference),
            output_sha256: maps.digest("hex"),
            bytes: compared,
            duration_pairs: rows.length,
          },
        }
      : {}),
  };
}

if (
  process.argv[1] &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
  const [root, wasm, packed, split, out, reference] = process.argv.slice(2);
  if (!out || process.argv.length > 8)
    throw new Error(
      "node lab/replay.mjs DATA ENGINE NETWORK SPLIT OUTPUT.json [REFERENCE_WASM]",
    );
  if (fs.existsSync(out)) throw new Error("Output exists");
  const result = await replay(
    root,
    fs.readFileSync(wasm),
    fs.readFileSync(packed),
    split,
    reference ? fs.readFileSync(reference) : null,
  );
  fs.writeFileSync(out, JSON.stringify(result, null, 2) + "\n", { flag: "wx" });
  const worst = Math.max(
    ...Object.values(result.metrics).map((x) => x.max_abs_issue_error),
  );
  console.log(
    split,
    result.issues,
    "issue forecasts,",
    worst,
    "maximum absolute score difference",
  );
}
