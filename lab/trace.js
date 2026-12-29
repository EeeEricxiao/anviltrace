/* A local decomposition of P(VIL >= cut at lead), not a physical wind vector. */
const Trace = (() => {
  "use strict";
  const S = 96,
    N = S * S,
    radii = [0, 1, 3];
  function distribution(frame, x, y, level) {
    const m = [0, 0, 0];
    let valid = 0;
    const a = Math.floor(x),
      b = Math.floor(y);
    for (let i = 0; i < 2; i++)
      for (let j = 0; j < 2; j++) {
        const u = a + i,
          v = b + j;
        if (u < 0 || v < 0 || u >= S || v >= S) continue;
        const w = (i ? x - a : 1 - (x - a)) * (j ? y - b : 1 - (y - b));
        valid += w;
        for (let scale = 0; scale < 3; scale++) {
          const r = radii[scale];
          let n = 0,
            hits = 0;
          for (let t = Math.max(0, v - r); t <= Math.min(S - 1, v + r); t++)
            for (let s = Math.max(0, u - r); s <= Math.min(S - 1, u + r); s++) {
              hits += Number(frame[t * S + s] >= level);
              n++;
            }
          m[scale] += w * (hits / n);
        }
      }
    return { valid, m };
  }
  function query(answer, frame, x, y, k, cut, t) {
    const idx = y * S + x;
    const track = Array.from({ length: 12 }, (_, j) => [
      x + answer.offset[2 * j * N + idx],
      y + answer.offset[(2 * j + 1) * N + idx],
    ]);
    const [u, v] = track[t];
    const { valid, m } = distribution(frame, u, v, cut);
    const w = Array.from(
      { length: 4 },
      (_, j) => answer.blend[(4 * t + j) * N + idx],
    );
    const mass = m.map((a, b) => a * w[1 + b]);
    const effective = w.slice(1).map((a) => a * valid);
    const total = answer.point[(6 * t + k) * N + idx];
    const fresh = w[0] + (1 - valid) * (w[1] + w[2] + w[3]);
    const residue = total - mass.reduce((a, b) => a + b);
    if (residue < -2e-5 || residue > fresh + 2e-5)
      throw new Error("Inconsistent transport terms");
    return {
      track,
      u,
      v,
      valid,
      total,
      weights: [fresh, ...effective],
      terms: [Math.max(0, residue), ...mass],
    };
  }

  function overlay(canvas, result, x, y, t) {
    const ctx = canvas.getContext("2d");
    const target = (q) => (q + 0.5) * 8;
    const path = [[x, y], ...result.track];
    ctx.save();
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    for (let j = t + 1; j < path.length; j++) {
      const a = path[j];
      ctx.lineTo(target(a[0]), target(a[1]));
    }
    ctx.lineWidth = 3;
    ctx.strokeStyle = "#ffd98fbb";
    ctx.setLineDash([5, 8]);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    for (let j = 0; j <= t + 1; j++) {
      const a = path[j];
      ctx.lineTo(target(a[0]), target(a[1]));
    }
    ctx.lineWidth = 8;
    ctx.strokeStyle = "#001523c4";
    ctx.stroke();
    ctx.lineWidth = 4;
    ctx.strokeStyle = "#ffe18b";
    ctx.stroke();
    for (let j = 1; j < path.length; j++) {
      const a = path[j];
      ctx.beginPath();
      ctx.arc(target(a[0]), target(a[1]), j === t + 1 ? 8 : 3, 0, Math.PI * 2);
      ctx.fillStyle =
        j === t + 1 ? "#fff7c8" : j <= t + 1 ? "#fac55e" : "#f7dc9888";
      ctx.fill();
    }
    if (result.valid > 0) {
      for (const side of [3, 7]) {
        const w = side * 8;
        ctx.lineWidth = 2.7;
        ctx.strokeStyle = side === 3 ? "#fffde3" : "#ffd667";
        ctx.strokeRect(
          target(result.u) - w / 2,
          target(result.v) - w / 2,
          w,
          w,
        );
      }
    }
    ctx.restore();
  }
  return Object.freeze({ query, distribution, overlay });
})();
if (typeof module !== "undefined" && module.exports) module.exports = Trace;
