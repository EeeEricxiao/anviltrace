import assert from "node:assert/strict";
import { createRequire } from "node:module";
import fs from "node:fs";
const {
  periods,
  pairs,
  outcomes,
  levels,
  link,
  read,
  defaults,
  contrast,
  calibration,
  contributions,
  intervals,
} = createRequire(import.meta.url)("./peak-stats.js");
const location = new URL(
  "https://example.org/project/?event=personal.avh&junk=yes#lab",
);
let count = 0;
for (const period of periods)
  for (const pair of pairs)
    for (const score of outcomes)
      for (const target of levels)
        for (const gap of [8, 16]) {
          const state = { ...defaults(), period, pair, score, target, gap };
          const url = new URL(
            link(location, { ...state, other: "private" }, true),
          );
          assert.equal(url.hash, "#peak-study");
          for (const k of ["other", "event", "junk"])
            assert(!url.searchParams.has(k));
          assert.equal(url.searchParams.get("lang"), "zh");
          assert.deepEqual(read(url.searchParams), { state, invalid: false });
          count++;
        }

for (const raw of [
  "gap=08",
  "score=at",
  "pair=constructor",
  "period=jan",
  "target=255",
  "target=16&target=16",
  "period=__proto__",
]) {
  const result = read(new URLSearchParams(raw));
  assert(result.invalid);
  assert.deepEqual(result.state, defaults());
}
assert.throws(() =>
  link(new URL("file:///AnvilTrace.html"), defaults(), false),
);
assert.throws(() => link(location, { ...defaults(), gap: 0 }, false));
const records = new URL("../study/peak/records/", import.meta.url);
const report = { panels: {} };
for (const period of periods) {
  const root = new URL(period + "/", records);
  const p = JSON.parse(fs.readFileSync(new URL("summary.json", root), "utf8"));
  report.panels[period] = p;
  const raw = fs
    .readFileSync(new URL("reliability.csv", root), "ascii")
    .trimEnd()
    .split("\n")
    .slice(1);
  p.bins = {};
  const edges = new Set();
  for (const line of raw) {
    const [name, level, lo, hi, ...sums] = line.split(",");
    p.bins[name] ??= levels.map(() => []);
    p.bins[name][levels.indexOf(Number(level))].push(sums.map(Number));
    edges.add(Number(lo));
    edges.add(Number(hi));
  }
  report.edges = Array.from(edges);
  assert.equal(report.edges.length, 28);
}
let primaries = 0;
const close = (a, b) => assert(Math.abs(a - b) < 2e-11, [a, b]);
for (const period of periods)
  for (const pair of pairs)
    for (const score of outcomes)
      for (const target of levels)
        for (const gap of [8, 16]) {
          const state = { ...defaults(), period, pair, score, target, gap };
          const c = contrast(report, state);
          if (c.primary) primaries++;
          close(c.original - c.adjusted, c.row.improvement);
          if (c.original > 0)
            close(
              (100 * (c.original - c.adjusted)) / c.original,
              c.row.skill_pct,
            );
          const decomp = contributions(report, state);
          const net = decomp.values.reduce((a, b) => a + b, 0);
          close(net, c.gap[pair].peak.skill_pct);
          for (const [j, v] of decomp.values.entries()) {
            close(
              v,
              (100 * c.gap[pair]["brier-" + levels[j]].improvement) /
                (levels.length * c.panel.methods[c.base].peak),
            );
            assert(Math.abs(v) <= decomp.scale + 1e-14);
          }
          for (const p of periods)
            assert.equal(
              contributions(report, { ...state, period: p }).scale,
              decomp.scale,
            );
          const domain = intervals(report, state);
          assert.equal(domain.entries.length, 3);
          close(domain.percent(0), 50);
          for (const { row } of domain.entries)
            for (const v of row.skill_ci_pct || []) {
              assert(
                domain.percent(v) >= -1e-8 && domain.percent(v) <= 100 + 1e-8,
              );
            }
          for (const method of [c.method, c.base]) {
            const bins = calibration(report, state, method);
            const total = (k) => bins.reduce((v, b) => v + b[k], 0);
            assert.equal(total("n"), c.panel.cells);
            const i = levels.indexOf(target);
            close(
              total("p") / total("n"),
              c.panel.methods[method].predicted[i],
            );
            close(total("b") / total("n"), c.panel.methods[method].brier[i]);
            close(total("y") / total("n"), c.panel.observed[i]);
            for (const b of bins) if (!b.n) assert.equal(b.observed, null);
          }
        }
assert.equal(primaries, levels.length);
console.log(
  count,
  "peak evidence views verified against the recorded summaries and bins.",
);

const { comparisonCSV, binCSV } = createRequire(import.meta.url)(
  "./peak-stats.js",
);
const comp = comparisonCSV(report)
  .trimEnd()
  .split("\n")
  .map((s) => s.split(","));
assert.equal(comp.length, 181);
assert.equal(comp.filter((r) => r[7] === "1").length, 1);
assert(comp.every((r) => r.length === 26));
const partIndex = comp[0].indexOf("peak_contribution_pp");
assert.ok(partIndex > 0);
for (const row of comp.slice(1)) {
  const k = levels.indexOf(Number(row[6].split("-")[1]));
  if (k === -1) assert.equal(row[partIndex], "");
  else
    close(
      Number(row[partIndex]),
      contributions(report, { period: row[0], pair: row[5] }).values[k],
    );
}
for (const period of periods) {
  const rows = binCSV(report, period)
    .trimEnd()
    .split("\n")
    .map((s) => s.split(","));
  assert.equal(rows.length, 487);
  assert(rows.every((r) => r.length === 9));
  assert.equal(
    rows.slice(1).reduce((s, r) => s + Number(r[5]), 0),
    18 * report.panels[period].cells,
  );
}
const expanded = { ...defaults(), bin: "raw", expanded: 1 };
assert.deepEqual(
  read(new URL(link(location, expanded, false)).searchParams).state,
  expanded,
);
assert.throws(() => binCSV(report, "all"));
