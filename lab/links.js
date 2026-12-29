/* Portable views of built-in clips only. Never encode local data, file names,
   or arbitrary query parameters in a link. */
const ViewsURL = (() => {
  "use strict";
  const levels = [16, 74, 133, 160, 181, 219];
  function read(query, config) {
    if (
      !config.cases.length ||
      !Number.isInteger(config.retention) ||
      config.retention < 0 ||
      config.retention > 100
    )
      throw new Error("Invalid view configuration");
    let invalid = false;
    function get(key, defaultValue) {
      if (query.getAll(key).length > 1) invalid = true;
      return query.get(key) ?? String(defaultValue);
    }
    function pick(key, values, defaultValue) {
      const s = get(key, defaultValue);
      const found = values.find((v) => String(v) === s);
      if (found === undefined) invalid = true;
      return found ?? defaultValue;
    }
    function number(key, min, max, defaultValue, step = 1) {
      const s = get(key, defaultValue);
      const v = Number(s);
      if (
        !Number.isInteger(v) ||
        String(v) !== s ||
        v < min ||
        v > max ||
        (v - min) % step !== 0
      ) {
        invalid = true;
        return defaultValue;
      }
      return v;
    }
    const name = get("event", 0);
    const idx = config.cases.findIndex(
      (v, i) => v.id === name || String(i) === name,
    );
    if (idx < 0) invalid = true;
    const state = {
      x: number("x", 0, 95, 48),
      y: number("y", 0, 95, 48),
      k: levels.indexOf(pick("level", levels, 133)),
      lead: number("lead", 5, 60, 60, 5) / 5,
      length: number("run", 1, 12, 3),
      mode: pick("mode", ["by", "at", "truth"], "by"),
      method: pick(
        "method",
        ["learned", "fixed", "shared", "independent"],
        "learned",
      ),
      fixed: number("retention", 0, 100, config.retention) / 100,
      origin: pick("origin", [12, 24, 36], config.cases[idx]?.origin ?? 12),
    };
    if (invalid)
      return { ...read(new URLSearchParams(), config), invalid: true };
    if (query.get("sample") === "0") {
      state.origin = 12;
      if (state.mode === "truth") state.mode = "by";
    }
    return { state, idx, invalid };
  }
  function peak(query) {
    let invalid = false;
    function get(key, accept, fallback) {
      const entries = query.getAll(key);
      if (!entries.length) return fallback;
      if (entries.length !== 1 || !accept(entries[0])) {
        invalid = true;
        return fallback;
      }
      return entries[0];
    }
    const choice = (key, items) => get(key, (v) => items.includes(v), items[0]);
    const number = (key, lo, hi, backup) =>
      Number(
        get(
          key,
          (v) =>
            Number.isInteger(Number(v)) &&
            String(Number(v)) === v &&
            Number(v) >= lo &&
            Number(v) <= hi,
          String(backup),
        ),
      );
    const state = {
      mode: choice("tilt", ["context", "global", "demo"]),
      power: number("power", -24, 24, -16),
      field: choice("field", ["delta", "tilted", "raw"]),
      measure: choice("metric", ["by", "point", "first", "run", "count"]),
      seed: number("draw", 0, 65535, 0),
      count: number("count", 0, 12, 0),
    };
    if (invalid) return { ...peak(new URLSearchParams()), invalid: true };
    return { state, invalid };
  }
  function peakLink(location, config, selection, state, cn, option) {
    const url = new URL(
      link(
        location,
        config,
        selection,
        {
          ...state,
          method: "learned",
          mode: "by",
          fixed: config.retention / 100,
        },
        cn,
      ),
    );
    for (const [key, value] of Object.entries({
      tilt: option.mode,
      power: option.power,
      field: option.field,
      metric: option.measure,
      draw: option.seed,
      count: option.count,
    }))
      url.searchParams.set(key, value);
    if (peak(url.searchParams).invalid) throw new Error("Invalid peak view");
    url.hash = "peak";
    return url.href;
  }
  function available(protocol, selection) {
    return (
      ["https:", "http:"].includes(protocol) &&
      Number.isInteger(selection) &&
      selection >= 0
    );
  }
  function link(location, config, selection, state, cn) {
    if (!available(location.protocol, selection) || !config.cases[selection])
      throw new Error("Only built-in clips on the web can be shared");
    const url = new URL(location.pathname, location.origin);
    if (url.origin !== location.origin) throw new Error("Invalid page path");
    url.search = new URLSearchParams({
      lang: cn ? "zh" : "en",
      event: config.cases[selection].id,
      origin: state.origin,
      x: state.x,
      y: state.y,
      level: levels[state.k],
      lead: state.lead * 5,
      run: state.length,
      mode: state.mode,
      method: state.method,
      retention: Math.round(state.fixed * 100),
    }).toString();
    url.hash = "lab";
    return url.href;
  }
  // Only read the study route on first load. Options come from checked tables.
  function study(query, report) {
    let invalid = false;
    function pick(key, values, fallback) {
      const items = query.getAll(key);
      if (items.length === 0) return fallback;
      const value = values.find((v) => String(v) === items[0]);
      if (items.length !== 1 || value === undefined) invalid = true;
      return value ?? fallback;
    }
    const panelNames = Object.keys(report.panels);
    const panel = pick("panel", panelNames, panelNames[0]);
    const entry = report.panels[panel];
    const task = pick("outcome", Object.keys(entry.scores), "first");
    const options = Object.keys(entry.scores[task]);
    const method = pick(
      "reference",
      options,
      options.includes("calibrated") ? "calibrated" : options[0],
    );
    const level = pick("level", report.levels, 133);
    const probe = pick("lead", report.probes, 60);
    const n = report.leads.length;
    const index =
      report.levels.indexOf(level) * n + report.leads.indexOf(probe);
    const focusable = ["overview"];
    if (entry.reliability[task]) focusable.push("calibration");
    if (entry.surfaces[task]) focusable.push("surface");
    const ranks = ["low", "middle", "high"].slice(0, entry.cases.length);
    if (task === "first" && ranks.length) focusable.push("casebook");
    const rank = pick("rank", ranks, "low");
    const coords = Array.from({ length: 96 }, (_, i) => i);
    const state = {
      panel,
      task,
      method,
      hours: pick("hours", ["8", "16"], "8"),
      below: !!pick("below", [0, 1], 0),
      level,
      probe,
      tile: pick(
        "tile",
        Array.from({ length: n * report.levels.length }, (_, i) => i),
        index,
      ),
      all: false,
      expand: !!pick("expand", entry.reliability[task] ? [0, 1] : [0], 0),
    };
    const point = {
      x: pick("px", coords, 48),
      y: pick("py", coords, 48),
      rank: Math.max(0, ranks.indexOf(rank)),
    };
    const series = pick(
      "series",
      entry.reliability[task]?.[method] ? [0, 1] : [0],
      0,
    );
    const focus = pick("focus", focusable, "overview");
    if (invalid)
      return { ...study(new URLSearchParams(), report), invalid: true };
    return { state, point, focus, series, invalid };
  }
  function studyLink(location, state, point, series, focus, cn) {
    const url = new URL(location.pathname, location.origin);
    if (
      url.origin !== location.origin ||
      !["https:", "http:"].includes(url.protocol)
    )
      throw new Error("Study links require the web edition");
    const q = new URLSearchParams({
      lang: cn ? "zh" : "en",
      panel: state.panel,
      outcome: state.task,
      reference: state.method,
      hours: state.hours,
      focus,
    });
    if (state.task === "first" || state.task === "point") {
      q.set("level", state.level);
      q.set("lead", state.probe);
      q.set("tile", state.tile);
      if (state.below) q.set("below", "1");
      if (state.expand) q.set("expand", "1");
      if (series) q.set("series", "1");
    }
    if (state.task === "first" && state.panel !== "validation") {
      q.set("rank", ["low", "middle", "high"][point.rank]);
      q.set("px", point.x);
      q.set("py", point.y);
    }
    url.search = q.toString();
    url.hash = "study";
    return url.href;
  }
  return Object.freeze({
    study,
    studyLink,
    peak,
    peakLink,
    available,
    read,
    link,
    levels: Object.freeze(levels),
  });
})();
if (typeof module !== "undefined" && module.exports) module.exports = ViewsURL;
