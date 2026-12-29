const Views = (() => {
  "use strict";
  const scan = [
    [0, "#071826"],
    [8, "#102536"],
    [16, "#153954"],
    [44, "#1a577f"],
    [74, "#2289ab"],
    [106, "#44c1bf"],
    [133, "#73db88"],
    [151, "#bbe559"],
    [160, "#ffdf57"],
    [181, "#ff9343"],
    [208, "#f65759"],
    [219, "#f24480"],
    [254, "#f8c2e4"],
  ];
  const probability = [
    [0, "#071826"],
    [0.025, "#14263e"],
    [0.1, "#273d81"],
    [0.22, "#5750ae"],
    [0.4, "#9a59b1"],
    [0.6, "#db647f"],
    [0.8, "#fc9d53"],
    [0.95, "#ffdd77"],
    [1, "#fff5ac"],
  ];
  function colorRamp(stops, n) {
    const channels = stops.map(([v, c]) => [
      v,
      c
        .slice(1)
        .match(/../g)
        .map((x) => parseInt(x, 16)),
    ]);
    const table = new Uint8ClampedArray((n + 1) * 4);
    const scale = stops.at(-1)[0] / n;
    let i = 0;
    for (let j = 0; j <= n; j++) {
      const x = j * scale;
      while (i < channels.length - 2 && x > channels[i + 1][0]) i++;
      const [a, u] = channels[i],
        [b, v] = channels[i + 1];
      const w = (x - a) / (b - a);
      for (let k = 0; k < 3; k++) table[4 * j + k] = u[k] + (v[k] - u[k]) * w;
      table[4 * j + 3] = 255;
    }
    return new Uint32Array(table.buffer);
  }
  const vil = colorRamp(scan, 254);
  const prob = colorRamp(probability, 1024);
  const change = [
    [0, "#7de2fa"],
    [0.32, "#1a7499"],
    [0.5, "#071826"],
    [0.68, "#b25c40"],
    [1, "#ffd494"],
  ];
  const difference = colorRamp(change, 1024);
  function legend(element, labels, radar, scale = 0) {
    const stops = scale ? change : radar ? scan : probability;
    const end = stops.at(-1)[0];
    element.style.background =
      "linear-gradient(90deg," +
      stops.map(([v, c]) => c + " " + (100 * v) / end + "%").join(",") +
      ")";
    const codes = radar
      ? [0, 40, 74, 104, 133, 160, 190, 219, 254]
      : scale
        ? [0, 0.5, 1]
        : [0, 0.25, 0.5, 0.75, 1];
    labels.replaceChildren(
      ...codes.map((n) => {
        const s = document.createElement("span");
        s.style.left = (100 * n) / end + "%";
        s.textContent = scale
          ? n === 0.5
            ? "0"
            : (n < 0.5 ? "−" : "+") + Number((100 * scale).toPrecision(2))
          : radar
            ? n
            : Math.round(100 * n) + "%";
        return s;
      }),
    );
  }
  const side = 96;
  const tile = 8;
  const extent = tile * side;
  const scratch = document.createElement("canvas");
  scratch.width = scratch.height = side;
  const tmp = scratch.getContext("2d");
  const bitmap = tmp.createImageData(side, side);
  const buf = new Uint32Array(bitmap.data.buffer);

  function map(canvas, field, x, y, radar, scale = 0) {
    const ctx = canvas.getContext("2d", { alpha: false });
    for (let i = 0; i < buf.length; i++) {
      buf[i] = scale
        ? difference[
            Math.min(
              1024,
              Math.max(0, Math.round(512 * (1 + field[i] / scale))),
            )
          ]
        : radar
          ? vil[field[i]]
          : prob[Math.min(1024, Math.max(0, Math.round(field[i] * 1024)))];
    }
    tmp.putImageData(bitmap, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(scratch, 0, 0, extent, extent);
    ctx.beginPath();
    for (let j = 16 * tile; j < extent; j += 16 * tile) {
      ctx.moveTo(j + 0.5, 0);
      ctx.lineTo(j + 0.5, extent);
      ctx.moveTo(0, j + 0.5);
      ctx.lineTo(extent, j + 0.5);
    }
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(204,235,251,.18)";
    ctx.stroke();
    ctx.beginPath();
    for (let j = 4 * tile; j < extent; j += 4 * tile) {
      const len = j % (16 * tile) === 0 ? 12 : 5;
      ctx.moveTo(0, j);
      ctx.lineTo(len, j);
      ctx.moveTo(extent - len, j);
      ctx.lineTo(extent, j);
      ctx.moveTo(j, 0);
      ctx.lineTo(j, len);
      ctx.moveTo(j, extent - len);
      ctx.lineTo(j, extent);
    }
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = "#b2c8d677";
    ctx.stroke();
    // Relocate the distance bar when the selection is close to it.
    if (
      canvas.id === "detail-canvas" ||
      !window.matchMedia("(max-width: 640px)").matches
    ) {
      const bx = x < 27 && y >= 86 ? extent - 196 : 22;
      const by = extent - 25;
      ctx.save();
      ctx.fillStyle = "#05131fbb";
      ctx.beginPath();
      ctx.roundRect(bx - 10, by - 25, 184, 39, 7);
      ctx.fill();
      ctx.strokeStyle = "#f0f8fc";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(bx, by - 10);
      ctx.lineTo(bx, by);
      ctx.lineTo(bx + 10 * tile, by);
      ctx.lineTo(bx + 10 * tile, by - 10);
      ctx.stroke();
      ctx.fillStyle = "#f0f8fc";
      ctx.font = "500 21px sans-serif";
      ctx.fillText("40 km", bx + 96, by + 2);
      ctx.restore();
    }

    const a = (x + 0.5) * tile,
      b = (y + 0.5) * tile;
    const r = 16;
    ctx.beginPath();
    ctx.moveTo(0, b);
    ctx.lineTo(Math.max(0, a - r - 8), b);
    ctx.moveTo(Math.min(extent, a + r + 8), b);
    ctx.lineTo(extent, b);
    ctx.moveTo(a, 0);
    ctx.lineTo(a, Math.max(0, b - r - 8));
    ctx.moveTo(a, Math.min(extent, b + r + 8));
    ctx.lineTo(a, extent);
    ctx.strokeStyle = "#e7f5fc80";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([8, 8]);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.arc(a, b, r, 0, 2 * Math.PI);
    for (const [dx, dy] of [
      [1, 0],
      [-1, 0],
      [0, -1],
      [0, 1],
    ]) {
      ctx.moveTo(a + dx * 9, b + dy * 9);
      ctx.lineTo(a + dx * 26, b + dy * 26);
    }
    ctx.strokeStyle = "#061922d0";
    ctx.lineWidth = 7;
    ctx.stroke();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 3;
    ctx.stroke();
  }

  // The plots have matching time coordinates. Rank changes do not alter p.
  const axis = (i) => 35 + (276 * i) / 11;
  const node = (name, attrs, body = "") =>
    "<" +
    name +
    " " +
    Object.entries(attrs)
      .map(([k, v]) => k + '="' + v + '"')
      .join(" ") +
    ">" +
    body +
    "</" +
    name +
    ">";
  const text = (x, y, label, anchor = "middle", more = {}) =>
    node("text", { x, y, "text-anchor": anchor, ...more }, label);
  function grid(height, max = 1, rows = 4, labels = true) {
    let s = "";
    for (let i = 0; i <= rows; i++) {
      const y = height - ((height - 12) * i) / rows;
      s += node("path", {
        d: "M35 " + y + " H311",
        stroke: "#e1e8ea",
        "stroke-width": 1,
      });
      if (labels)
        s += text(
          rows === 1 ? 25 : 29,
          y + 3.5,
          Math.round((100 * max * i) / rows) + "%",
          "end",
        );
    }
    for (const j of [0, 2, 5, 8, 11])
      s += text(axis(j), height + 18, "+" + 5 * (j + 1));
    return s;
  }

  function curves(svg, p, f, j) {
    const max = Math.max(0.1, Math.ceil(Math.max(...f, ...p) * 5) / 5);
    const range =
      max <= 0.2
        ? 0.2
        : max <= 0.4
          ? 0.4
          : max <= 0.6
            ? 0.6
            : max <= 0.8
              ? 0.8
              : 1;
    const Y = (x) => 149 - (137 * x) / range;
    const path = (a) =>
      a.map((v, i) => (i ? "L" : "M") + axis(i) + " " + Y(v)).join(" ");
    let html =
      '<defs><linearGradient id="veil" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#16a087" stop-opacity=".19"/><stop offset="1" stop-color="#16a087" stop-opacity=".014"/></linearGradient></defs>';
    html += grid(149, range, 4);
    html += node("path", { d: path(f) + "L311 149H35Z", fill: "url(#veil)" });
    html += node("path", {
      d: "M" + axis(j) + " 9V149",
      stroke: "#7c949b",
      "stroke-dasharray": "3 3",
    });
    for (const [a, color, dash] of [
      [f, "#007c6b", "none"],
      [p, "#7854ba", "4 4"],
    ]) {
      html += node("path", {
        d: path(a),
        fill: "none",
        stroke: color,
        "stroke-width": 2.4,
        "stroke-linejoin": "round",
        "stroke-linecap": "round",
        "stroke-dasharray": dash,
      });
      for (let i = 0; i < 12; i++)
        html += node("circle", {
          cx: axis(i),
          cy: Y(a[i]),
          r: i === j ? 4.5 : 2.15,
          fill: color,
          stroke: "white",
          "stroke-width": i === j ? 2 : 0.7,
        });
    }
    svg.innerHTML = html;
  }
  function bars(svg, pmf, j) {
    const m = Math.max(0.01, Math.ceil(Math.max(...pmf) * 100) / 100);
    let html = grid(62, m, 1);
    for (let i = 0; i < 12; i++) {
      const h = (50 * pmf[i]) / m;
      html += node("rect", {
        x: axis(i) - 6,
        y: 62 - h,
        width: 12,
        height: h,
        rx: 2,
        fill: i === j ? "#066459" : "#7dbfb2",
      });
    }
    svg.innerHTML = html;
  }
  function atLead(svg, event) {
    const p = svg.createSVGPoint();
    p.x = event.clientX;
    p.y = event.clientY;
    const x = p.matrixTransform(svg.getScreenCTM().inverse()).x;
    return 1 + Math.max(0, Math.min(11, Math.round(((x - 35) * 11) / 276)));
  }
  return Object.freeze({ map, legend, curves, bars, atLead });
})();
