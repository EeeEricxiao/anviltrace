import assert from "node:assert/strict";
import views from "./links.js";
const config = {
  cases: [{ id: "S770190" }, { id: "S782022", origin: 36 }],
  retention: 68,
};
const url = new URL("https://example.org/lab/?ignored=discard#method");
const read = (s) => views.read(new URLSearchParams(s), config);
assert.equal(read("").state.fixed, 0.68);
assert.equal(read("event=1").idx, 1);
assert.equal(read("event=1").state.origin, 36);
assert.equal(read("event=S782022&origin=24").state.origin, 24);
assert.equal(read("event=1&sample=0").state.origin, 12);
for (const q of [
  "origin=13",
  "x=-1",
  "x=09",
  "x=1.2",
  "x=0&x=1",
  "event=2",
  "event=BAD",
  "level=75",
  "lead=1",
  "lead=120",
  "mode=foo",
  "method=none",
  "retention=1e2",
  "run=13",
]) {
  const z = read(q);
  assert.equal(z.invalid, true, q);
  assert.deepEqual(z.state, read("").state);
}
for (const event of ["S770190", "S782022"])
  for (const origin of [12, 24, 36])
    for (const mode of ["by", "at", "truth"])
      for (const method of ["learned", "fixed", "independent", "shared"])
        for (const level of views.levels) {
          const q = new URLSearchParams({
            event,
            origin,
            mode,
            method,
            level,
            x: 95,
            y: 0,
            lead: 25,
            run: 7,
            retention: 19,
          });
          const { state, idx, invalid } = read(q);
          assert.equal(invalid, false);
          const link = new URL(
            views.link(url, config, idx, { ...state, private: "never" }, true),
          );
          assert.equal(link.origin, url.origin);
          assert.equal(link.pathname, url.pathname);
          assert.equal(link.hash, "#lab");
          assert.equal(link.searchParams.get("lang"), "zh");
          assert.equal(link.searchParams.get("event"), event);
          assert.equal(link.searchParams.has("ignored"), false);
          assert.equal(link.searchParams.has("private"), false);
          assert.deepEqual(read(link.searchParams), { state, idx, invalid });
        }
assert.throws(() => views.link(url, config, -1, {}, true));
assert.throws(() =>
  views.link(new URL("file:///demo.html"), config, 0, {}, true),
);
assert.throws(() =>
  views.link(
    new URL("https://example.org//other.example/"),
    config,
    0,
    {},
    true,
  ),
);
assert.equal(read("sample=0&mode=truth").state.mode, "by");
console.log("432 public views round-trip. Malformed and local views excluded.");

const controls = { calibrated: {}, "direct-4357": {} };
const panel = {
  scores: { first: controls, point: controls, time: { mixture: {} } },
  reliability: { first: { calibrated: [] }, point: { calibrated: [] } },
  surfaces: { first: {}, point: {} },
  cases: [{}, {}, {}],
};
const report = {
  panels: { test: panel, transfer: panel, validation: { ...panel, cases: [] } },
  levels: views.levels,
  probes: [5, 30, 60],
  leads: Array.from({ length: 12 }, (_, i) => (i + 1) * 5),
};
const study = (q) => views.study(new URLSearchParams(q), report);
const base = study("");
assert.equal(base.state.tile, 35);
const rare = study("panel=transfer&focus=calibration&level=219");
assert.equal(rare.state.tile, 71);
assert.equal(rare.focus, "calibration");
for (const q of [
  "panel=__proto__",
  "panel=toString",
  "outcome=constructor",
  "reference=hasOwnProperty",
  "reference=private",
  "rank=max",
  "panel=validation&focus=casebook",
  "outcome=point&focus=casebook",
  "level=219&level=219",
  "px=96",
  "py=3.5",
  "lead=55",
  "tile=72",
  "hours=24",
  "expand=2",
  "outcome=time&focus=surface",
  "below=false",
  "series=1&reference=direct-4357",
  "focus=calibration&outcome=time",
]) {
  assert.deepEqual(study(q), { ...base, invalid: true }, q);
}
for (const q of [
  "panel=test&rank=middle&px=0&py=95&focus=casebook&hours=16",
  "panel=transfer&rank=high&level=219&lead=30&tile=20&focus=calibration&series=1&expand=1",
  "panel=validation&tile=13&below=1&focus=surface&outcome=point",
  "panel=validation&outcome=time&reference=mixture",
]) {
  const a = study(q);
  assert.equal(a.invalid, false, q);
  const b = new URL(
    views.studyLink(url, a.state, a.point, a.series, a.focus, true),
  );
  assert.equal(b.hash, "#study");
  assert.equal(b.searchParams.get("lang"), "zh");
  assert.equal(b.searchParams.has("ignored"), false);
  assert.deepEqual(study(b.search), a);
}
for (const addr of ["file:///offline", "https://example.org//wrong.com"]) {
  assert.throws(() =>
    views.studyLink(
      new URL(addr),
      rare.state,
      rare.point,
      0,
      rare.focus,
      false,
    ),
  );
}
const { summarizeBins, calibrationAxis } = (await import("./study.js")).default;
assert.deepEqual(summarizeBins([]), {
  n: 0,
  hits: 0,
  mean: null,
  observed: null,
  ratio: null,
  gap: null,
});
assert.deepEqual(summarizeBins([{ n: 2, h: 0, total: 0.5 }]), {
  n: 2,
  hits: 0,
  mean: 0.25,
  observed: 0,
  ratio: null,
  gap: 0.25,
});
assert.deepEqual(
  summarizeBins([
    { n: 1, h: 1, total: 0.25 },
    { n: 3, h: 1, total: 1.75 },
  ]),
  { n: 4, hits: 2, mean: 0.5, observed: 0.5, ratio: 1, gap: 0.375 },
);
console.log(
  "Study views round-trip. Weighted gaps, cancelling errors and empty bins checked.",
);

for (const expand of [true, false]) {
  const { position, ticks } = calibrationAxis(expand);
  assert.equal(position(0), 0);
  assert.equal(position(1), 1);
  for (let i = 1; i < ticks.length; i++)
    assert.ok(position(ticks[i]) - position(ticks[i - 1]) > 0.15);
  for (let i = 0; i < 10000; i++)
    assert.ok(position(i / 10000) < position((i + 1) / 10000));
  assert.equal(position(0.01) > 0.59, expand);
}

const settings = views.peak(
  new URLSearchParams(
    "tilt=demo&power=-16&field=tilted&metric=count&count=2&draw=37",
  ),
);
assert.equal(settings.invalid, false);
for (const key of [
  "tilt=bad",
  "power=25",
  "power=-25",
  "metric=foo",
  "field=wrong",
  "draw=0&draw=1",
  "draw=65536",
  "count=13",
  "metric=1",
  "power=-0",
])
  assert.equal(views.peak(new URLSearchParams(key)).invalid, true);
let baseState = read(
  "lead=25&retention=23&method=independent&mode=truth",
).state;
const view = new URL(
  views.peakLink(url, config, 0, baseState, true, {
    ...settings.state,
    file: "private",
  }),
);
assert.equal(view.hash, "#peak");
assert.equal(view.searchParams.get("method"), "learned");
assert.equal(view.searchParams.get("mode"), "by");
assert.equal(view.searchParams.get("lead"), "25");
assert.ok(!view.href.includes("private"));
assert.deepEqual(views.peak(view.searchParams), settings);
assert.throws(() =>
  views.peakLink(url, config, -1, baseState, true, settings.state),
);
assert.throws(() =>
  views.peakLink(
    new URL("file:///local.html"),
    config,
    0,
    baseState,
    true,
    settings.state,
  ),
);
console.log("Peak view links and local-history boundary verified.");
