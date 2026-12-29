/* Individual-cell inference under a weight on the maximum future category.
   No observation after the issue time enters any function in this module. */
const PeakLaw = (() => {
  "use strict";
  const T = 12,
    K = 6,
    C = 7,
    pixels = 96 * 96;
  const modes = Object.freeze(["context", "global", "demo"]);
  const zeros = (n) => new Float64Array(n);
  const integral = (x, lo, hi) => Number.isInteger(x) && lo <= x && x <= hi;

  function rates(history, maxima) {
    if (!(history instanceof Uint8Array) || history.length !== 26 * pixels)
      throw new Error("Expected 13 pooled scans");
    let a = 0,
      b = 0,
      c = 0,
      d = 0;
    for (let i = 0; i < pixels; i++) {
      let top = 0;
      for (let t = 0; t < 13; t++) {
        const base = 2 * t * pixels + i;
        const v = history[base];
        if (v === 255 || v < history[base + pixels])
          throw new Error("Missing or inconsistent history");
        if (v > top) top = v;
      }
      maxima[i] = top;
      const last = history[24 * pixels + i];
      a += last >= 133;
      b += last >= 181;
      c += top >= 219;
      d += history[i] >= 133;
    }
    const norm = (n) => Math.log1p(n) / Math.log1p(pixels);
    return [norm(a), norm(b), norm(c), norm(a) - norm(d)];
  }

  function coefficients(rows, count) {
    if (
      !Array.isArray(rows) ||
      rows.length !== count ||
      rows.some(
        (row) =>
          !Array.isArray(row) ||
          row.length !== C ||
          !row.every(Number.isFinite),
      )
    )
      throw new Error("Invalid adjustment");
    return rows;
  }

  function relative(a, at) {
    let mx = -Infinity;
    for (let j = 0; j < C; j++) mx = Math.max(mx, a[at + j]);
    if (!Number.isFinite(mx)) throw new Error("Nonfinite tilt");
    for (let j = 0; j < C; j++)
      a[at + j] = Math.exp(Math.max(-6, a[at + j] - mx));
  }

  function factors(history, fit) {
    const b = coefficients(fit.context, 8);
    const global = Float64Array.from(coefficients(fit.global, 1)[0]);
    relative(global, 0);
    const h = new Uint8Array(pixels),
      context = zeros(pixels * C);
    const fixed = rates(history, h);
    const bias = b[0].map((intercept, k) =>
      fixed.reduce((z, x, j) => z + x * b[j + 4][k], intercept),
    );
    for (let i = 0; i < pixels; i++) {
      const now = history[24 * pixels + i] / 254;
      const avg = history[25 * pixels + i] / 254;
      const max = h[i] / 254;
      for (let k = 0; k < C; k++)
        context[C * i + k] =
          bias[k] + now * b[1][k] + avg * b[2][k] + max * b[3][k];
      relative(context, i * C);
    }
    return { global, context };
  }

  // Condition on the last refresh. Keep terms nonnegative even for tiny tails.
  function terminal(point, keep, at, level, work) {
    for (let t = 0; t < T; t++) {
      let upper = 0,
        survive = 1,
        total = 0;
      for (let s = t; s >= 0; s--) {
        const cutoff = point[(s * K + level) * pixels + at];
        if (cutoff > upper) upper = cutoff;
        const earlier = s ? work[s - 1] : 0;
        const rate = s ? keep[(s - 1) * pixels + at] : 0;
        total += survive * (1 - rate) * (earlier + (1 - earlier) * upper);
        survive *= rate;
      }
      work[t] = total;
    }
    return Math.min(1, work[T - 1]);
  }

  function prepare(history, point, keep, fit) {
    if (point.length !== T * K * pixels || keep.length !== (T - 1) * pixels)
      throw new Error("Wrong forecast field size");
    for (let j = 0; j < point.length; j++) {
      const p = point[j];
      if (
        !(p >= 0 && p <= 1) ||
        (Math.floor(j / pixels) % K && p > point[j - pixels])
      )
        throw new Error("Unordered point probabilities");
    }
    if (!keep.every((r) => r >= 0 && r <= 1))
      throw new Error("Invalid retention");
    const weights = factors(history, fit);
    const work = zeros(T),
      prior = zeros(pixels * C);
    for (let i = 0; i < pixels; i++) {
      let previous = 1;
      for (let k = 0; k < K; k++) {
        const tail = terminal(point, keep, i, k, work);
        prior[i * C + k] = Math.max(0, previous - tail);
        previous = tail;
      }
      prior[i * C + K] = previous;
    }
    return { point, keep, prior, ...weights };
  }

  function adjustment(field, mode, power) {
    if (!modes.includes(mode) || !integral(power, -24, 24))
      throw new Error("Invalid peak settings");
    if (mode !== "demo") return field[mode];
    const v = zeros(C).fill(1);
    v[K] = 2 ** (power / 8);
    return v;
  }

  function surface(field, mode, power, k) {
    if (!integral(k, 0, K - 1)) throw new Error("Invalid level");
    const w = adjustment(field, mode, power);
    const raw = zeros(pixels),
      tilted = zeros(pixels),
      delta = zeros(pixels);
    for (let i = 0; i < pixels; i++) {
      let z = 0,
        any = 0,
        weighted = 0;
      const base = i * C,
        start = w.length === C ? 0 : base;
      for (let m = 0; m < C; m++) {
        const q = field.prior[base + m],
          mass = q * w[start + m];
        z += mass;
        if (m > k) {
          any += q;
          weighted += mass;
        }
      }
      raw[i] = any;
      tilted[i] = weighted / z;
      delta[i] = tilted[i] - raw[i];
    }
    return { raw, tilted, delta };
  }

  function partition(p, r) {
    if (
      p.length !== T * K ||
      r.length !== T - 1 ||
      !r.every((v) => v >= 0 && v <= 1)
    )
      throw new Error("Bad cell layout");
    const lows = [...new Set([0, ...p, 1])].sort((a, b) => a - b);
    const n = lows.length - 1,
      width = zeros(n);
    const category = new Uint8Array(T * n);
    for (let j = 0; j < n; j++) width[j] = lows[j + 1] - lows[j];
    for (let i = 0; i < p.length; i++) {
      if (!(p[i] >= 0 && p[i] <= 1) || (i % K && p[i] > p[i - 1]))
        throw new Error("Expected ordered probabilities");
      const at = Math.floor(i / K) * n;
      for (let j = 0; j < n && lows[j] < p[i]; j++) category[at + j]++;
    }
    return { category, width, n, r };
  }

  function suffix(bands, w) {
    if (w.length !== C || !w.every((x) => Number.isFinite(x) && x > 0))
      throw new Error("Invalid path weight");
    const { n, category, width, r } = bands;
    const values = Array.from({ length: T }, () => zeros(n * C));
    for (let j = 0; j < n; j++) values[T - 1].set(w, j * C);
    for (let t = T - 1; t > 0; t--) {
      const rate = r[t - 1],
        now = values[t],
        before = values[t - 1];
      for (let m = 0; m < C; m++) {
        let fresh = 0;
        for (let j = 0; j < n; j++) {
          const next = now[j * C + Math.max(m, category[t * n + j])];
          fresh += next * width[j];
          before[j * C + m] = rate * next;
        }
        for (let j = 0; j < n; j++) before[j * C + m] += (1 - rate) * fresh;
      }
    }
    let z = 0;
    for (let j = 0; j < n; j++) z += width[j] * values[0][j * C + category[j]];
    if (!(z > 0 && Number.isFinite(z)))
      throw new Error("Invalid weight normalizer");
    return { values, z };
  }

  function curves(bands, posterior, k, length) {
    if (!integral(k, 0, K - 1) || !integral(length, 1, T))
      throw new Error("Invalid query");
    const { n, width, category, r } = bands,
      { values, z } = posterior;
    const point = zeros(T),
      by = zeros(T),
      first = zeros(T),
      run = zeros(T);
    const count = zeros(T + 1),
      peak = zeros(C);
    // Two counters share the same (rank band, maximum) state. The second
    // one absorbs the first completion of a qualifying consecutive run.
    const start = T + 1,
      cols = start + length,
      size = C * cols;
    let state = zeros(n * size),
      next = zeros(n * size);
    const mix = zeros(size);
    for (let j = 0; j < n; j++) {
      state[j * size] = width[j];
      state[j * size + start] = width[j];
    }
    for (let t = 0; t < T; t++) {
      const rate = t ? r[t - 1] : 1;
      mix.fill(0);
      if (rate !== 1)
        for (let j = 0; j < n; j++)
          for (let i = 0; i < size; i++) mix[i] += state[j * size + i];
      next.fill(0);
      for (let j = 0; j < n; j++) {
        const c = category[t * n + j],
          hit = Number(c > k),
          fresh = (1 - rate) * width[j];
        for (let m = 0; m < C; m++) {
          const to = Math.max(c, m),
            old = m * cols,
            from = j * size + old;
          const dest = j * size + to * cols,
            ratio = values[t][j * C + to] / z;
          for (let d = 0; d <= t; d++) {
            const mass = rate * state[from + d] + fresh * mix[old + d];
            next[dest + d + hit] += mass;
            const tilted = mass * ratio;
            if (hit) {
              point[t] += tilted;
              if (!d) first[t] += tilted;
            }
            if (t === T - 1) {
              count[d + hit] += tilted;
              peak[to] += tilted;
            }
          }
          for (let d = 0; d < length && d <= t; d++) {
            const mass =
              rate * state[from + start + d] + fresh * mix[old + start + d];
            if (hit && d + 1 === length) run[t] += mass * ratio;
            else next[dest + start + (hit ? d + 1 : 0)] += mass;
          }
        }
      }
      by[t] = (t ? by[t - 1] : 0) + first[t];
      if (t) run[t] += run[t - 1];
      [next, state] = [state, next];
    }
    const expected = point.reduce((sum, v) => sum + v, 0);
    return { point, by, first, run, count, peak, expected };
  }

  // Deterministic uniforms for reproducible, illustrative posterior draws.
  function sample(bands, posterior, seed, draws) {
    if (!integral(seed, 0, 65535) || !integral(draws, 0, 128))
      throw new Error("Invalid sample settings");
    const { n, width, category, r } = bands;
    let state = (seed + 1) >>> 0;
    function uniform() {
      state = (state + 0x6d2b79f5) >>> 0;
      let a = state;
      a = Math.imul(a ^ (a >>> 15), a | 1);
      a ^= a + Math.imul(a ^ (a >>> 7), a | 61);
      return ((a ^ (a >>> 14)) >>> 0) / 4294967296;
    }
    const mass = zeros(n);
    return Array.from({ length: draws }, () => {
      let band = 0,
        top = 0;
      const row = new Uint8Array(T);
      for (let t = 0; t < T; t++) {
        let total = 0;
        const rate = t ? r[t - 1] : 0;
        for (let j = 0; j < n; j++) {
          const next = Math.max(top, category[t * n + j]);
          const factor = posterior.values[t][j * C + next];
          total += ((j === band ? rate : 0) + (1 - rate) * width[j]) * factor;
          mass[j] = total;
        }
        const u = uniform() * total;
        band = 0;
        while (band < n - 1 && u >= mass[band]) band++;
        row[t] = category[t * n + band];
        top = Math.max(top, row[t]);
      }
      return row;
    });
  }

  function compare(p, r, w, k, length, seed = 0, draws = 8) {
    const bands = partition(p, r);
    const a = suffix(bands, zeros(C).fill(1));
    const b = suffix(bands, w);
    return {
      raw: curves(bands, a, k, length),
      tilted: curves(bands, b, k, length),
      weights: Float64Array.from(w),
      paths: sample(bands, b, seed, draws),
    };
  }

  function inspect(field, mode, power, cell, k, length, seed) {
    if (!integral(cell, 0, pixels - 1)) throw new Error("Invalid cell");
    const w = adjustment(field, mode, power);
    const start = w.length === C ? 0 : cell * C;
    const series = (array, n) =>
      Float64Array.from({ length: n }, (_, t) => array[t * pixels + cell]);
    return compare(
      series(field.point, K * T),
      series(field.keep, T - 1),
      w.subarray(start, start + C),
      k,
      length,
      seed,
    );
  }
  return Object.freeze({ prepare, surface, compare, inspect, modes });
})();
if (typeof module !== "undefined" && module.exports) module.exports = PeakLaw;
