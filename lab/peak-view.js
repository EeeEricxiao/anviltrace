/* Presentation layer. Only the lab's already available forecast is read. */
const PeakView = (() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const each = (s, action) => document.querySelectorAll(s).forEach(action);
  const put = (id, value) => {
    $(id).textContent = value;
  };
  const levels = ViewsURL.levels;
  const labels = [
    "0–15",
    "16–73",
    "74–132",
    "133–159",
    "160–180",
    "181–218",
    "219+",
  ];
  const palette = [
    "#183346",
    "#205d81",
    "#1a959f",
    "#62cb89",
    "#ebd668",
    "#fa954f",
    "#f05b91",
  ];
  const modes = ["by", "point", "first", "run", "count"];
  let api,
    setting,
    model = null,
    forecast = null,
    grid = null,
    gridKey = "",
    curve = null,
    curveKey = "";
  const tr = (en, zh) => api.tr(en, zh);
  const pct = (x) => {
    const v = 100 * Math.max(0, Math.min(1, x));
    if (v === 0 || v === 100) return v + "%";
    if (v < 0.001) return "<0.001%";
    if (v > 99.999) return ">99.999%";
    return v.toFixed(v < 1 || v > 99 ? 3 : 2) + "%";
  };
  function difference(x, unit = true) {
    const v = x * 100,
      abs = Math.abs(v);
    const suffix = unit ? tr(" pp", " 个百分点") : "";
    if (abs < 1e-10) return "0" + suffix;
    const rounded = abs < 0.001 ? "<0.001" : abs.toFixed(abs < 1 ? 3 : 2);
    return (v > 0 ? "+" : "−") + rounded + suffix;
  }
  const change = (btn, on) => btn.setAttribute("aria-pressed", String(on));
  function reset() {
    model = forecast = grid = curve = null;
    gridKey = curveKey = "";
    $("peak-ready").hidden = true;
    $("peak-pending").hidden = false;
    $("peak-csv").disabled = $("peak-share").disabled = true;
  }

  function options() {
    $("pk-weight").value = String(setting.power);
    put("pk-factor", Number((2 ** (setting.power / 8)).toFixed(3)) + "×");
    $("pk-weight").setAttribute("aria-valuetext", $("pk-factor").textContent);
    $("pk-odds").hidden = setting.mode !== "demo";
    $("pk-metric").value = setting.measure;
    const text = {
      context: tr(
        "Use current intensity and the past hour’s radar coverage to adjust each cell.",
        "按格点当前强度和过去一小时的回波覆盖情况修正。",
      ),
      global: tr(
        "Apply one fitted set of peak weights to every cell.",
        "所有格点共用同一组拟合得出的峰值权重。",
      ),
      demo: tr(
        "Adjust the odds of reaching 219 by +60 min. Other paths keep unit weight.",
        "手动调整一小时内达到 219 的轨迹权重，其余轨迹权重保持为 1。",
      ),
    };
    put("pk-explain", text[setting.mode]);
    each("[data-pk-mode]", (b) => change(b, setting.mode === b.dataset.pkMode));
    each("[data-pk-map]", (b) => change(b, setting.field === b.dataset.pkMap));
    each("[data-pk-key]", (b) =>
      change(b, setting.measure === b.dataset.pkKey),
    );
    $("pk-run").value = String(api.state.length);
    $("pk-odds")
      .closest("section")
      .querySelector(".pk-modes")
      .setAttribute("aria-label", tr("Peak adjustment", "峰值修正方式"));
    document
      .querySelector(".pk-map-options")
      .setAttribute("aria-label", tr("Map", "地图"));
  }

  function map(state, cell) {
    const scale = setting.field === "delta" ? grid.scale : 0;
    Views.map(
      $("peak-map"),
      grid[setting.field],
      state.x,
      state.y,
      false,
      scale,
    );
    Views.legend($("pk-ramp"), $("pk-ticks"), false, scale);
    put("pk-map-unit", scale ? tr("pp", "百分点") : "P");
    $("pk-map-unit").title = scale
      ? tr("Percentage points", "百分点")
      : tr("Probability", "概率");
    const coord = state.x + ", " + state.y;
    put("pk-coords", coord);
    const name = scale
      ? tr("Change", "变化量")
      : setting.field === "raw"
        ? tr("Original", "原模型")
        : tr("Adjusted", "修正后");
    const v = scale
      ? difference(grid.delta[cell])
      : pct(grid[setting.field][cell]);
    $("peak-map").setAttribute(
      "aria-label",
      name +
        " · " +
        coord +
        " · " +
        v +
        tr(". Click or use arrows to move.", "。点击或使用方向键移动。"),
    );
    $("pk-cell").setAttribute(
      "aria-label",
      tr("Go to cell, current ", "跳转格点，当前 ") + coord,
    );
    $("pk-largest").disabled = grid.max < 1e-12;
  }

  function cards(state, cell, future) {
    put(
      "pk-site",
      tr("Cell ", "格点 ") +
        state.x +
        ", " +
        state.y +
        "  ·  VIL ≥ " +
        levels[state.k],
    );
    const index = future
      ? future.findIndex((a) => a[cell] >= levels[state.k])
      : -1;
    const observed = future
      ? index < 0
        ? tr("No observed hit", "实测未越线")
        : tr("First observed hit +", "实测首次越线 +") +
          (index + 1) * 5 +
          tr(" min", " 分钟")
      : tr("Observations unavailable", "暂无后续实测");
    put("pk-observation", observed);
    put(
      "pk-run-label",
      tr("Run of ", "至少连续 ") + state.length + tr(" or more", " 帧"),
    );
    each("[data-pk-key]", (b) => {
      const m = b.dataset.pkKey,
        mean = m === "count";
      const get = (law) => (mean ? law.expected : law[m][11]);
      const display = (v) => (mean ? v.toFixed(3) : pct(v));
      const a = get(curve.raw),
        z = get(curve.tilted);
      b.querySelector("strong").textContent = display(z);
      const baseline = b.querySelector("small");
      baseline.textContent = tr("Original ", "原模型 ");
      const value = document.createElement("b");
      value.textContent = display(a);
      baseline.append(value);
    });
  }

  function chart(state) {
    const m = setting.measure,
      count = m === "count";
    const a = curve.raw[m],
      b = curve.tilted[m];
    const i = count ? setting.count : state.lead - 1;
    const axis = (j) => (count ? String(j) : "+" + (j + 1) * 5);
    const description = count
      ? tr("Exactly ", "恰好 ") + i + tr(i === 1 ? " hit" : " hits", " 帧")
      : axis(i) + tr(" min", " 分钟");
    const bars = count || m === "first";
    // Work in CSS pixels so narrow screens keep legible labels, separated
    // bars and a lead selector aligned with the chart after a resize.
    const graph = $("pk-plot");
    const width = graph.clientWidth;
    if (!width) return;
    const high = Math.max(0.00001, ...a, ...b);
    const magnitude = 10 ** Math.floor(Math.log10(high / 4));
    const step = [1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6.25, 7.5, 8, 10].find(
      (n) => n * magnitude >= high / 4 - 1e-13,
    );
    const maximum = Math.min(1, 4 * step * magnitude);
    const height = Math.round(Math.min(224, Math.max(165, width * 0.31)));
    const label = (v) => Number((v * 100).toFixed(7)) + "%";
    const ticks = Array.from({ length: 5 }, (_, j) => label((maximum * j) / 4));
    const left = Math.max(45, Math.max(...ticks.map((t) => t.length)) * 7 + 21);
    const right = width - 17,
      top = 14,
      base = height - 29;
    const dx = (right - left) / (a.length - 1);
    const bar = Math.max(2, Math.min(11, (dx - 5) / 2));
    const cursor = Math.min(dx - 1, 29);
    graph.setAttribute("viewBox", "0 0 " + width + " " + height);
    graph.dataset.start = left;
    graph.dataset.end = right;
    const x = (j) => left + j * dx;
    const y = (v) => base - ((base - top) * v) / maximum;
    let svg = "";
    for (let j = 0; j <= 4; j++) {
      const h = y((maximum * j) / 4);
      svg += `<path d="M${left} ${h}H${right}" class="pk-grid"/>`;
      svg += `<text x="${left - 17}" y="${h + 4}" text-anchor="end">${ticks[j]}</text>`;
    }
    svg += `<rect x="${x(i) - cursor / 2}" width="${cursor}" y="3" height="${base}" rx="4" class="pk-cursor"/>`;
    const stride = Math.ceil((count ? 20 : 29) / dx);
    for (let j = 0; j < a.length; j++) {
      if (j === a.length - 1 || (j % stride === 0 && j + stride < a.length))
        svg += `<text x="${x(j)}" y="${height - 7}" text-anchor="middle">${axis(j)}</text>`;
    }
    for (const [series, css, direction] of [
      [a, "pk-before", -1],
      [b, "pk-after", 1],
    ]) {
      if (bars) {
        for (let j = 0; j < series.length; j++)
          svg += `<rect x="${x(j) + (direction < 0 ? -bar - 1 : 1)}" y="${y(series[j])}" width="${bar}" height="${Math.max(0, base - y(series[j]))}" rx="1.5" class="${css}"/>`;
      } else {
        const pts = Array.from(series, (v, j) => x(j) + "," + y(v)).join(" ");
        svg += `<polyline class="${css}" points="${pts}"/>`;
        for (let j = 0; j < series.length; j++)
          svg += `<circle class="${css}" cx="${x(j)}" cy="${y(series[j])}" r="${j === i ? 5 : 2.9}"/>`;
      }
    }
    $("pk-plot").innerHTML = svg;
    $("pk-plot").setAttribute(
      "aria-label",
      $("pk-metric").selectedOptions[0].textContent +
        " · " +
        description +
        " · " +
        pct(a[i]) +
        " → " +
        pct(b[i]),
    );
    const slider = $("pk-lead");
    slider.style.width = `calc(100% - ${left + width - right - 16}px)`;
    slider.style.marginLeft = left - 8 + "px";
    slider.min = count ? "0" : "1";
    slider.value = String(count ? setting.count : state.lead);
    slider.setAttribute(
      "aria-label",
      tr(count ? "Hit count" : "Lead time", count ? "越线次数" : "预报时效"),
    );
    slider.setAttribute("aria-valuetext", description);
    put("pk-at", description);
    put("pk-start", pct(a[i]));
    put("pk-end", pct(b[i]));
    put("pk-diff", difference(b[i] - a[i]));
    const info = {
      by: tr(
        "At least one hit from +5 min through the selected lead.",
        "从第 5 分钟到选定时刻，至少有一帧越线。",
      ),
      point: tr(
        "Only the selected scan counts. Earlier hits may have faded.",
        "只看所选这一帧。中途的回波可能已经减弱。",
      ),
      first:
        tr(
          "The selected scan is the first future hit.",
          "到选中帧才首次越线。",
        ) +
        tr(" No hit by +60 min ", "一小时内未越线 ") +
        pct(curve.raw.count[0]) +
        " → " +
        pct(curve.tilted.count[0]) +
        tr(".", "。"),
      run: tr(
        "A qualifying run must start and finish within the selected window.",
        "连续越线的起点和终点都要落在所选时段内。",
      ),
      count: tr(
        "Exact hit count over all 12 future scans. Gaps are allowed.",
        "统计未来 12 帧内恰好越线几次，允许中断。",
      ),
    };
    put("pk-note", info[m]);
  }

  function peaks(state) {
    const before = curve.raw.peak,
      after = curve.tilted.peak;
    const top = Math.max(...before, ...after);
    let table = `<table><thead><tr><th>VIL</th><th>${tr("Original", "原模型")}</th><th>${tr("Adjusted", "修正后")}</th></tr></thead><tbody>`;
    for (let m = 0; m < 7; m++) {
      table += `<tr class="${m > state.k ? "pk-above" : ""}"><th scope="row"><i style="background:${palette[m]}"></i>${labels[m]}</th>`;
      for (const [value, tint] of [
        [before[m], "pre"],
        [after[m], "post"],
      ])
        table += `<td><div><span class="pk-band ${tint}"><b style="width:${(100 * value) / top}%"></b></span><span>${pct(value)}</span></div></td>`;
      table += "</tr>";
    }
    $("pk-hist").innerHTML = table + "</tbody></table>";
  }

  function tracks(state, cell, future) {
    let html = "<table><thead><tr><th>" + tr("min", "分钟") + "</th>";
    for (let j = 1; j <= 12; j++) html += "<th scope='col'>" + j * 5 + "</th>";
    html += "</tr></thead><tbody>";
    function row(label, cats, actual) {
      html += `<tr class="${actual ? "pk-observed" : ""}"><th scope="row">${label}</th>`;
      for (let j = 0; j < cats.length; j++) {
        const c = cats[j];
        const hint = "+" + 5 * (j + 1) + " · VIL " + labels[c];
        html += `<td title="${hint}" style="background:${palette[c]}" class="${c > state.k ? "pk-hit" : ""}"><span class="sr">${labels[c]}</span></td>`;
      }
      html += "</tr>";
    }
    curve.paths.forEach((line, i) => row(i + 1, line, false));
    if (future)
      row(
        tr("Obs.", "实测"),
        future.map((v) => levels.filter((level) => v[cell] >= level).length),
        true,
      );
    $("pk-tracks").innerHTML = html + "</tbody></table>";
    $("pk-colors").innerHTML = labels
      .map(
        (label, j) =>
          `<span><i style="background:${palette[j]}"></i>${label}</span>`,
      )
      .join("");
    put(
      "pk-track-note",
      tr("Draw ", "抽样组 ") +
        (setting.seed + 1) +
        tr(
          " · Dots mark hits. Each row is one possible future at this cell. Curves use exact probabilities.",
          " · 圆点表示越线。每行是一条可能的未来轨迹，曲线采用精确概率。",
        ),
    );
  }

  function save() {
    if (!curve) return;
    const { state, source } = api;
    const sourceTag = source();
    const lines = [
      "source,origin,x,y,level,adjustment,manual_log2,run_length,model_sha256,fit_sha256,query,index,index_unit,original,adjusted,path_weight",
    ];
    const head = [
      sourceTag,
      state.origin,
      state.x,
      state.y,
      levels[state.k],
      setting.mode,
      setting.mode === "demo" ? setting.power / 8 : "",
      state.length,
      api.config.model,
      setting.mode === "demo" ? "" : api.config.peakFit,
    ];
    for (const key of [...modes, "peak"]) {
      const unit =
        key === "count" ? "hits" : key === "peak" ? "category" : "min";
      const raw = curve.raw[key];
      for (let i = 0; i < raw.length; i++) {
        const index = ["peak", "count"].includes(key) ? i : (i + 1) * 5;
        lines.push(
          [
            ...head,
            key,
            index,
            unit,
            raw[i],
            curve.tilted[key][i],
            key === "peak" ? curve.weights[i] : "",
          ].join(","),
        );
      }
    }
    lines.push(
      [
        ...head,
        "expected",
        "",
        "",
        curve.raw.expected,
        curve.tilted.expected,
        "",
      ].join(","),
    );
    api.save(
      api.prefix() + "-peak-" + state.x + "-" + state.y + ".csv",
      lines.join("\n") + "\n",
      "text/csv",
    );
  }

  function draw() {
    if (!api || $("peak").hidden) return;
    const { state, config } = api;
    const { answer, observed, future, selection, available } = api.read();
    $("peak-share").hidden = !ViewsURL.available(location.protocol, selection);
    put("peak-status", $("error").hidden ? $("progress").textContent : "");
    if (!available || !answer || !observed) {
      reset();
      return;
    }
    if (forecast !== answer) {
      gridKey = curveKey = "";
      model = PeakLaw.prepare(observed, answer.point, answer.keep, config.peak);
      forecast = answer;
    }
    const site = state.y * 96 + state.x;
    const current = [setting.mode, setting.power, state.k].join("/");
    if (current !== gridKey) {
      grid = PeakLaw.surface(model, setting.mode, setting.power, state.k);
      grid.max = 0;
      grid.at = 0;
      for (let i = 0; i < grid.delta.length; i++) {
        const d = Math.abs(grid.delta[i]);
        if (d > grid.max) {
          grid.at = i;
          grid.max = d;
        }
      }
      const scale = Math.max(1e-5, grid.max);
      const base = 10 ** Math.floor(Math.log10(scale));
      grid.scale = (Math.ceil((scale / base) * 10) * base) / 10;
      gridKey = current;
    }
    const query = [gridKey, site, state.length, setting.seed].join("/");
    if (query !== curveKey) {
      curve = PeakLaw.inspect(
        model,
        setting.mode,
        setting.power,
        site,
        state.k,
        state.length,
        setting.seed,
      );
      if (Math.abs(curve.tilted.by[11] - grid.tilted[site]) > 1e-10)
        throw new Error("Peak field and selected cell differ");
      curveKey = query;
    }
    $("peak-pending").hidden = true;
    $("peak-ready").hidden = false;
    $("peak-share").disabled = $("peak-csv").disabled = false;
    options();
    map(state, site);
    cards(state, site, future);
    chart(state);
    peaks(state);
    tracks(state, site, future);
  }

  function setup(adapter, initial) {
    api = adapter;
    setting = initial;
    const state = api.state;
    for (let j = 1; j <= 12; j++) $("pk-run").add(new Option(String(j), j));
    each(
      "[data-pk-map]",
      (b) =>
        (b.onclick = () => {
          setting.field = b.dataset.pkMap;
          draw();
        }),
    );
    each(
      "[data-pk-mode]",
      (b) =>
        (b.onclick = () => {
          setting.mode = b.dataset.pkMode;
          draw();
        }),
    );
    each(
      "[data-pk-key]",
      (b) =>
        (b.onclick = () => {
          setting.measure = b.dataset.pkKey;
          draw();
        }),
    );
    $("pk-weight").oninput = (e) => {
      setting.power = Number(e.target.value);
      draw();
    };
    $("pk-neutral").onclick = () => {
      setting.power = 0;
      draw();
    };
    $("pk-cell").onclick = () => $("coords").click();
    $("pk-largest").onclick = () =>
      api.cell(grid.at % 96, Math.floor(grid.at / 96));
    $("pk-reset").onclick = () => api.cell(48, 48);
    $("pk-next").onclick = () => {
      setting.seed = (setting.seed + 1) % 65536;
      draw();
    };
    $("pk-metric").onchange = (e) => {
      setting.measure = e.target.value;
      draw();
    };
    $("pk-run").onchange = (e) => {
      setting.measure = "run";
      state.length = Number(e.target.value);
      api.sync();
    };
    function choose(value) {
      if (setting.measure === "count") {
        setting.count = value;
        draw();
      } else api.lead(value);
    }
    $("pk-lead").oninput = (e) => choose(Number(e.target.value));
    $("pk-plot").onclick = (e) => {
      const svg = $("pk-plot");
      const pt = svg.createSVGPoint();
      pt.x = e.clientX;
      pt.y = e.clientY;
      const x = pt.matrixTransform(svg.getScreenCTM().inverse()).x;
      const left = Number(svg.dataset.start);
      const frac = Math.min(
        1,
        Math.max(0, (x - left) / (Number(svg.dataset.end) - left)),
      );
      choose(
        setting.measure === "count"
          ? Math.round(12 * frac)
          : 1 + Math.round(11 * frac),
      );
    };
    // Changing the viewBox may alter the SVG's own height. Redraw outside
    // the resize delivery cycle, coalescing consecutive width changes.
    let frame = null;
    new ResizeObserver(() => {
      const plot = $("pk-plot");
      if (
        frame !== null ||
        !curve ||
        !plot.clientWidth ||
        plot.clientWidth === plot.viewBox.baseVal.width
      )
        return;
      frame = requestAnimationFrame(() => {
        frame = null;
        if (
          curve &&
          plot.clientWidth &&
          plot.clientWidth !== plot.viewBox.baseVal.width
        )
          chart(state);
      });
    }).observe($("pk-plot"));
    $("peak-csv").onclick = save;
    $("peak-share").onclick = () => api.share(setting);
  }
  return Object.freeze({ draw, setup, reset });
})();
