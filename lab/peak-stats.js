/* Pure table and URL helpers for the follow-up study. */
const PeakStats = (() => {
  "use strict";
  const periods = ["jan-apr", "may-aug", "sep"];
  const levels = [16, 74, 133, 160, 181, 219];
  const pairs = ["context-vs-raw", "global-vs-raw", "context-vs-global"];
  const outcomes = ["peak", "point", "by", "first", "level"];
  const choices = {
    period: periods,
    pair: pairs,
    score: outcomes,
    gap: [8, 16],
    target: [...levels].reverse(),
    bin: ["context", "global", "raw"],
    expanded: [0, 1],
  };
  const defaults = () =>
    Object.fromEntries(Object.entries(choices).map(([k, a]) => [k, a[0]]));
  function read(query) {
    const state = defaults();
    for (const [key, options] of Object.entries(choices)) {
      const entries = query.getAll(key);
      if (!entries.length) continue;
      const val = options.find((x) => String(x) === entries[0]);
      if (entries.length !== 1 || val === undefined)
        return { state: defaults(), invalid: true };
      state[key] = val;
    }
    return { state, invalid: false };
  }
  function link(location, state, cn) {
    if (!["http:", "https:"].includes(location.protocol))
      throw new Error("A web URL is required");
    const url = new URL(location.pathname, location.origin);
    if (url.origin !== location.origin) throw new Error("Invalid page path");
    url.searchParams.set("lang", cn ? "zh" : "en");
    for (const [key, options] of Object.entries(choices)) {
      if (!options.includes(state[key]))
        throw new Error("Unknown study choice");
      url.searchParams.set(key, state[key]);
    }
    url.hash = "peak-study";
    return url.href;
  }
  function contrast(report, state, period = state.period) {
    const panel = report.panels[period],
      gap = panel.gaps[state.gap];
    const [method, base] = state.pair.split("-vs-");
    const key = state.score === "level" ? "brier-" + state.target : state.score;
    const lookup = (name) =>
      state.score === "level"
        ? panel.methods[name].brier[levels.indexOf(state.target)]
        : panel.methods[name][key];
    const row = gap[state.pair][key];
    return {
      method,
      base,
      row,
      gap,
      original: lookup(base),
      adjusted: lookup(method),
      panel,
      period,
      primary:
        period === "jan-apr" &&
        state.pair === "context-vs-raw" &&
        state.gap === 8 &&
        key === "peak",
    };
  }
  function calibration(report, state, method) {
    const i = levels.indexOf(state.target);
    const bins = report.panels[state.period].bins[method][i];
    return bins.map(([n, y, p, b], j) => ({
      lo: report.edges[j],
      hi: report.edges[j + 1],
      n,
      y,
      p,
      b,
      forecast: n ? p / n : null,
      observed: n ? y / n : null,
      brier: n ? b / n : null,
    }));
  }
  function intervals(report, state) {
    const entries = periods.map((p) => contrast(report, state, p));
    const bounds = entries
      .flatMap(({ row }) => [row.skill_pct, ...(row.skill_ci_pct || [])])
      .filter(Number.isFinite);
    const extent = Math.max(0.001, ...bounds.map(Math.abs));
    const unit = 10 ** Math.floor(Math.log10(extent));
    const limit = (Math.ceil((extent / unit) * 4) * unit) / 4;
    return { entries, limit, percent: (value) => 50 + (50 * value) / limit };
  }
  // Parts use the common six-level reference. A threshold-specific relative
  // skill has a different denominator and does not add up to the peak skill.
  function contributions(report, state) {
    const [method, base] = state.pair.split("-vs-");
    function terms(period) {
      const models = report.panels[period].methods;
      const denominator = levels.length * models[base].peak;
      return levels.map((level, k) =>
        denominator > 0
          ? (100 * (models[base].brier[k] - models[method].brier[k])) /
            denominator
          : null,
      );
    }
    const values = terms(state.period);
    const extent = Math.max(...periods.flatMap(terms).map(Math.abs), 1e-8);
    const unit = 10 ** Math.floor(Math.log10(extent));
    const scale = (Math.ceil((4 * extent) / unit) * unit) / 4;
    return { values, scale };
  }
  function csv(rows) {
    // Labels are fixed by the public tables. Do not accept arbitrary user text.
    return rows.map((row) => row.join(",")).join("\n") + "\n";
  }
  function comparisonCSV(report) {
    const rows = [
      [
        "period",
        "clips",
        "issues",
        "hours",
        "blocks",
        "pair",
        "outcome",
        "primary",
        "candidate",
        "reference",
        "improvement",
        "improvement_low",
        "improvement_high",
        "skill_pct",
        "skill_low_pct",
        "skill_high_pct",
        "omit_low",
        "omit_high",
        "wins",
        "ties",
        "losses",
        "observed",
        "pred_candidate",
        "pred_reference",
        "peak_contribution_pp",
        "cases_sha256",
      ],
    ];
    for (const period of periods)
      for (const pair of pairs)
        for (const gap of [8, 16]) {
          const selected = outcomes.flatMap((score) =>
            score === "level"
              ? levels.map((target) => ({ target, score }))
              : [{ score }],
          );
          for (const option of selected) {
            const c = contrast(report, { period, pair, gap, ...option }),
              { panel, row } = c;
            const i = levels.indexOf(option.target);
            rows.push([
              period,
              panel.clips,
              panel.issues,
              gap,
              c.gap.blocks,
              pair,
              i < 0 ? option.score : "brier-" + option.target,
              Number(c.primary),
              c.adjusted,
              c.original,
              row.improvement,
              ...row.improvement_ci,
              row.skill_pct,
              ...(row.skill_ci_pct ?? ["", ""]),
              ...row.omit_one_block,
              row.wins,
              row.ties,
              row.losses,
              i < 0 ? "" : panel.observed[i],
              i < 0 ? "" : panel.methods[c.method].predicted[i],
              i < 0 ? "" : panel.methods[c.base].predicted[i],
              i < 0
                ? ""
                : (contributions(report, { period, pair }).values[i] ?? ""),
              panel.cases_sha256,
            ]);
          }
        }
    return csv(rows);
  }
  function binCSV(report, period) {
    if (!periods.includes(period)) throw new Error("Unknown period");
    const rows = [
      [
        "period",
        "method",
        "level",
        "left",
        "right",
        "cells",
        "observed",
        "probability_sum",
        "brier_sum",
      ],
    ];
    for (const method of ["raw", "global", "context"])
      for (const target of levels)
        for (const bin of calibration(report, { period, target }, method))
          rows.push([
            period,
            method,
            target,
            bin.lo,
            bin.hi,
            bin.n,
            bin.y,
            bin.p,
            bin.b,
          ]);
    return csv(rows);
  }
  return Object.freeze({
    contributions,
    comparisonCSV,
    binCSV,
    periods,
    levels,
    pairs,
    outcomes,
    read,
    link,
    contrast,
    calibration,
    intervals,
    defaults,
  });
})();
if (typeof module !== "undefined" && module.exports) module.exports = PeakStats;
