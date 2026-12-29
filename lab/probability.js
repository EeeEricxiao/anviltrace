/* Cell probabilities, with one marginal per lead and a shared or refreshed rank. */
const RankLaw = (() => {
  "use strict";
  const clamp = (x) => Math.max(0, Math.min(1, x));
  const sum = (xs) => xs.reduce((a, b) => a + b, 0);
  function law(point, keep, length = 3) {
    const n = point.length;
    if (
      n === 0 ||
      n > 12 ||
      keep.length !== n - 1 ||
      !Number.isInteger(length) ||
      length < 1 ||
      length > 12 ||
      ![...point, ...keep].every((x) => x >= 0 && x <= 1)
    )
      throw new Error("Bad rank query");
    // A band contains ranks that produce the same hit indicators at all times.
    const cuts = [0, ...point, 1].sort((a, b) => a - b);
    const widths = cuts.slice(1).map((v, j) => v - cuts[j]);
    const empty = (count) => widths.map(() => Array(count).fill(0));
    const initial = (count) =>
      widths.map((w) => [w, ...Array(count - 1).fill(0)]);
    function refresh(state, rate) {
      const total = Array(state[0].length).fill(0);
      for (const row of state)
        row.forEach((p, k) => {
          total[k] += p;
        });
      return state.map((row, i) =>
        row.map((p, k) => rate * p + (1 - rate) * widths[i] * total[k]),
      );
    }
    let counts = initial(n + 1),
      streaks = initial(length);
    let completed = 0,
      firstSum = 0,
      countSum = 0;
    const cdf = [],
      first = [],
      run = [],
      countBy = [];
    for (let t = 0; t < n; t++) {
      if (t) {
        counts = refresh(counts, keep[t - 1]);
        streaks = refresh(streaks, keep[t - 1]);
      }
      const next = empty(n + 1),
        nextRun = empty(length);
      let mass = 0;
      for (let b = 0; b < widths.length; b++) {
        const hit = cuts[b] < point[t];
        if (hit) {
          mass += counts[b][0];
          if (t + 1 >= length) countSum += counts[b][length - 1];
        }
        for (let j = 0; j <= t; j++) next[b][j + Number(hit)] = counts[b][j];
        if (hit) {
          completed += streaks[b][length - 1];
          for (let j = 1; j < length; j++) nextRun[b][j] = streaks[b][j - 1];
        } else {
          nextRun[b][0] = sum(streaks[b]);
        }
      }
      counts = next;
      streaks = nextRun;
      firstSum += mass;
      first.push(mass);
      cdf.push(clamp(firstSum));
      run.push(clamp(completed));
      countBy.push(clamp(countSum));
    }
    const pmf = Array(n + 1).fill(0);
    for (const row of counts)
      row.forEach((v, k) => {
        pmf[k] += v;
      });
    return {
      cdf,
      first,
      run,
      countBy,
      pmf,
      expected: sum(point),
      none: pmf[0],
    };
  }
  function curve(point, learned, rate, length) {
    const r = rate < 0 ? learned : Array(learned.length).fill(rate);
    return law(point, r, length);
  }
  return Object.freeze({ curve, law });
})();
if (typeof module !== "undefined" && module.exports) module.exports = RankLaw;
