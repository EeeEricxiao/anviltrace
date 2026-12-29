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
  return Object.freeze({
    available,
    read,
    link,
    levels: Object.freeze(levels),
  });
})();
if (typeof module !== "undefined" && module.exports) module.exports = ViewsURL;
