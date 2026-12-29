// Re-run the terminal maps for every historical issue using the deployed browser code.
// No UI state, GPU, Python model or network requests enter this pass.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import engine from "./runtime.js";
import law from "./peak.js";

const cells = 96 * 96;
const cuts = [16, 74, 133, 160, 181, 219];
const methods = ["raw", "global", "context"];
const sizes = { "jan-apr": 1153, "may-aug": 385, sep: 296 };
const records = fileURLToPath(
  new URL("../study/peak/records/", import.meta.url),
);
const load = (file) => fs.readFileSync(path.join(records, file));
const digest = (data) => createHash("sha256").update(data).digest("hex");

function rows(buf) {
  const src = buf.toString("utf8");
  assert.match(src, /^[A-Za-z0-9_/.,:+\n-]+$/);
  const lines = src.trimEnd().split("\n");
  const fields = lines.shift().split(",");
  assert.equal(fields.length, new Set(fields).size);
  return lines.map((line) => {
    const row = line.split(",");
    assert.equal(row.length, fields.length);
    return Object.fromEntries(fields.map((k, i) => [k, row[i]]));
  });
}

export function configuration(panel, wasm, weights) {
  if (!Object.hasOwn(sizes, panel)) throw new Error("Unknown panel");
  const base = JSON.parse(load("../../records/parity.json"));
  assert.equal(digest(wasm), base.wasm_sha256);
  assert.equal(digest(weights), base.exported_sha256);
  const frozen = load("freeze.json"),
    fit = load("fit.json");
  const meta = JSON.parse(load(panel + "/run.json"));
  assert.equal(meta.backend, "cuda");
  assert.equal(meta.freeze_sha256, digest(frozen));
  assert.equal(
    JSON.parse(frozen).sha256["study/peak/records/fit.json"],
    digest(fit),
  );
  const params = JSON.parse(
    fs.readFileSync(
      new URL("../src/anviltrace/assets/peak.json", import.meta.url),
    ),
  );
  assert.equal(params.fit_sha256, digest(fit));
  assert.equal(params.network_sha256, base.model_sha256);
  const result = JSON.parse(fit);
  for (const key of methods.slice(1))
    assert.deepEqual(
      params.coefficients[key],
      result.adjustments[key].final.coefficients,
    );
  const source = load(panel + ".csv"),
    cases = load(panel + "/cases.csv");
  assert.equal(digest(source), meta.panel_sha256);
  assert.equal(digest(cases), meta.cases_sha256);
  const inputs = rows(source),
    issues = rows(cases);
  assert.equal(inputs.length, sizes[panel]);
  assert.equal(issues.length, 3 * inputs.length);
  assert.equal(new Set(inputs.map((r) => r.tag)).size, inputs.length);
  for (const [i, r] of inputs.entries()) {
    assert.match(r.tag, /^R\d{14}-[234]-\d{4}$/);
    assert.equal(r.split, panel);
    assert.match(r.pool_sha256, /^[0-9a-f]{64}$/);
    for (let j = 0; j < 3; j++) {
      const row = issues[i * 3 + j];
      assert.equal(row.tag, r.tag);
      assert.equal(+row.origin, 12 * (j + 1));
    }
  }
  const sha256 = {
    freeze: digest(frozen),
    fit: digest(fit),
    wasm: digest(wasm),
    weights: digest(weights),
    law: digest(fs.readFileSync(new URL("./peak.js", import.meta.url))),
    runtime: digest(fs.readFileSync(new URL("./runtime.js", import.meta.url))),
    scorer: digest(
      fs.readFileSync(new URL("./peak-replay.mjs", import.meta.url)),
    ),
    inputs: digest(source),
    cases: digest(cases),
  };
  return { inputs, issues, sha256, coefficients: params.coefficients };
}

export function readClip(root, entry) {
  assert.match(entry.tag, /^R\d{14}-[234]-\d{4}$/);
  const file = path.join(root, "pooled", entry.tag + ".bin");
  assert.equal(fs.statSync(file).size, 98 * cells);
  const raw = fs.readFileSync(file);
  assert.equal(digest(raw), entry.pool_sha256);
  return raw;
}

export function integrate(probabilities, truth, level) {
  if (truth.length !== cells || probabilities.length !== cells)
    throw new Error("Unexpected map shape");
  let hits = 0,
    total = 0,
    loss = 0;
  for (let i = 0; i < cells; i++) {
    const p = probabilities[i],
      y = Number(truth[i] >= level);
    if (!(p >= -1e-12 && p <= 1 + 1e-12))
      throw new Error("Invalid terminal probability");
    hits += y;
    total += p;
    loss += (p - y) ** 2;
  }
  return { hits, forecast: total / cells, brier: loss / cells };
}

export function score(field, future) {
  assert.equal(future.length, 24 * cells);
  // The first channel is the pooled peak. Ignore the second (mean) channel.
  const truth = new Uint8Array(cells);
  for (let t = 0; t < 12; t++) {
    const offset = 2 * t * cells;
    for (let i = 0; i < cells; i++)
      truth[i] = Math.max(truth[i], future[offset + i]);
  }
  let unsupported = 0;
  for (let i = 0; i < cells; i++) {
    if (truth[i] === 255) throw new Error("Missing future observation");
    let bin = 0;
    while (bin < cuts.length && truth[i] >= cuts[bin]) bin++;
    if (field.prior[i * 7 + bin] === 0) unsupported++;
  }
  const row = { unsupported };
  for (const [k, level] of cuts.entries()) {
    const global = law.surface(field, "global", 0, k);
    const context = law.surface(field, "context", 0, k);
    for (const [name, values] of [
      ["raw", global.raw],
      ["global", global.tilted],
      ["context", context.tilted],
    ]) {
      const { hits, forecast, brier } = integrate(values, truth, level);
      row["observed-" + level] = hits;
      row[name + "/forecast-" + level] = forecast;
      row[name + "/brier-" + level] = brier;
    }
  }
  return row;
}

export function compareIssue(row, source, errors) {
  for (const [key, value] of Object.entries(row)) {
    const baseline = Number(source[key]);
    assert.ok(Number.isFinite(baseline) && source[key] !== "");
    if (key === "unsupported") continue;
    if (key.startsWith("observed-")) {
      assert.equal(value, baseline);
      continue;
    }
    const diff = Math.abs(value - baseline);
    if (!(diff <= 1e-5))
      throw new Error("Large issue discrepancy for " + source.tag + " " + key);
    errors[key] = Math.max(errors[key] ?? 0, diff);
  }
  return methods.map(
    (name) => cuts.reduce((s, k) => s + row[name + "/brier-" + k], 0) / 6,
  );
}

export async function replay(root, wasm, weights, panel) {
  const { inputs, issues, sha256, coefficients } = configuration(
    panel,
    wasm,
    weights,
  );
  const net = await engine.create(wasm, weights);
  const errors = {},
    clips = [],
    unsupported = [];
  for (const [i, item] of inputs.entries()) {
    const raw = readClip(root, item);
    const avg = [0, 0, 0];
    for (let j = 0; j < 3; j++) {
      const source = issues[3 * i + j],
        t = +source.origin;
      const end = (t + 1) * 2 * cells;
      const history = raw.subarray(end - 26 * cells, end);
      const result = net.predict(history);
      const field = law.prepare(
        history,
        result.point,
        result.keep,
        coefficients,
      );
      const observed = score(field, raw.subarray(end, end + 24 * cells));
      const losses = compareIssue(observed, source, errors);
      if (observed.unsupported)
        unsupported.push([item.tag, t, observed.unsupported]);
      for (let m = 0; m < 3; m++) avg[m] += losses[m] / 3;
    }
    clips.push([item.tag, ...avg]);
    if ((i + 1) % 128 === 0) console.log(panel, i + 1, "clips checked");
  }
  return {
    panel,
    sha256,
    issues: issues.length,
    matched_observations: issues.length * 6,
    values: issues.length * 36,
    max_abs_by_field: errors,
    unsupported,
    methods,
    clips,
  };
}

if (
  process.argv[1] &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
  const [root, site, panel, out] = process.argv.slice(2);
  if (!out || process.argv.length !== 6)
    throw new Error("node lab/peak-replay.mjs DATA SITE PANEL OUTPUT.json");
  if (fs.existsSync(out)) throw new Error("Output exists");
  const result = await replay(
    root,
    fs.readFileSync(path.join(site, "engine.wasm")),
    fs.readFileSync(path.join(site, "network.avm")),
    panel,
  );
  const { clips, ...summary } = result;
  const prefix = JSON.stringify(summary, null, 2).slice(0, -2);
  const payload =
    prefix +
    ',\n  "clips": [\n' +
    clips.map((r) => "    " + JSON.stringify(r)).join(",\n") +
    "\n  ]\n}\n";
  assert.deepEqual(JSON.parse(payload), result);
  fs.writeFileSync(out, payload, { flag: "wx" });
  console.log(
    panel,
    result.issues,
    "issues",
    result.values,
    "rates and losses",
    Math.max(...Object.values(result.max_abs_by_field)),
    "worst absolute discrepancy",
    result.unsupported.length,
    "issues with unsupported labels",
  );
}
