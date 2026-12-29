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
