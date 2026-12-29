/* Study tables are built from checked issue scores. No computation in this
   view changes the neural network or any fitted probabilities. */
// Use the same transform on both axes to keep perfect calibration diagonal.
// The offset permits an exact zero.
function calibrationAxis(expand) {
  if (!expand) return { ticks: [0, 0.25, 0.5, 0.75, 1], position: (v) => v };
  return {
    ticks: [0, 0.0001, 0.001, 0.01, 0.1, 1],
    position: (v) => Math.log1p(v * 100000) / Math.log1p(100000),
  };
}
function summarizeBins(bins) {
  let n = 0,
    hits = 0,
    total = 0,
    absolute = 0;
  for (const b of bins) {
    n += b.n;
    hits += b.h;
    total += b.total;
    absolute += Math.abs(b.total - b.h);
  }
  return {
    n,
    hits,
    mean: n ? total / n : null,
    observed: n ? hits / n : null,
    ratio: hits ? total / hits : null,
    gap: n ? absolute / n : null,
  };
}
if (typeof module !== "undefined" && module.exports)
  module.exports = { summarizeBins, calibrationAxis };

const StudyView = (() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const el = (tag, text, cls) => {
    const elem = document.createElement(tag);
    if (text != null) elem.textContent = text;
    if (cls) elem.className = cls;
    return elem;
  };
  const put = (id, options, val) => {
    const node = $(id);
    node.replaceChildren(...options.map(([k, s]) => new Option(s, String(k))));
    node.value = String(val);
  };
  let cn = false,
    report = null,
    busy = false,
    failed = false,
    asset,
    save,
    replay,
    initialQuery,
    byteLength;
  const tr = (en, zh) => (cn ? zh : en);
  const integer = (n) => n.toLocaleString("en-US");
  const signed = (n, precision = 2) => {
    if (n == null || !Number.isFinite(n)) return "—";
    const v = Math.abs(n).toFixed(precision);
    return (Number(v) === 0 ? "" : n < 0 ? "−" : "+") + v + "%";
  };
  const loss = (n) =>
    n == null ? "—" : n > 0 && n < 0.000001 ? n.toExponential(3) : n.toFixed(6);
  const percent = (n) =>
    n == null
      ? "—"
      : n > 0 && n < 0.00005
        ? "<0.01%"
        : n < 1 && n > 0.99995
          ? ">99.99%"
          : (100 * n).toFixed(2) + "%";
  const populations = {
    test: ["Storm test · 2019", "风暴测试集 · 2019"],
    transfer: ["Transfer · 2019", "迁移集 · 2019"],
    validation: ["Validation · 2018", "验证集 · 2018"],
  };
  const tasks = {
    first: ["First hit by a lead", "累计越线概率"],
    point: ["Hit at a lead", "指定时刻越线"],
    time: ["Time of first hit", "首次越线时刻分布"],
    "count-rps": ["Hit count · ranked", "越线次数 · 有序评分"],
    "count-brier": ["Hit count · categorical", "越线次数 · 分类评分"],
    "run-2": ["Run of 2 scans", "连续 2 帧"],
    "run-3": ["Run of 3 scans", "连续 3 帧"],
    "run-6": ["Run of 6 scans", "连续 6 帧"],
  };
  const methods = {
    calibrated: ["Calibrated advection", "校准平流"],
    "constant-4357": ["Fixed retention · 68%", "固定保留率 · 68%"],
    "direct-4357": ["Without transport", "移除输运"],
    "instant-4357": ["No first-hit loss", "移除首次越线损失"],
    mixture: ["Three-fit mixture", "三模型平均"],
    independent: ["Independent ranks", "独立分位"],
    shared: ["Shared rank", "共用分位"],
    advection: ["Raw advection", "原始平流"],
    persistence: ["Persistence", "保持最近帧"],
    climate: ["Training frequencies", "训练集频率"],
  };
  function label(key) {
    if (methods[key]) return tr(...methods[key]);
    const [family, seed] = key.split("-");
    return (
      tr(
        ...{
          main: ["AnvilTrace", "主模型"],
          direct: ["No transport", "移除输运"],
          instant: ["No first-hit loss", "移除首次越线损失"],
          constant: ["Fixed", "固定保留率"],
        }[family],
      ) +
      " · " +
      seed
    );
  }
  const state = {
    panel: "test",
    task: "first",
    method: "calibrated",
    hours: "8",
    below: false,
    tile: 35,
    level: 133,
    probe: 60,
    all: false,
    expand: false,
  };
  const panel = () => report.panels[state.panel];
  const score = () => panel().scores[state.task];
  const selected = () => score()[state.method];
  const isDuration = () =>
    state.task.startsWith("count-") || state.task.startsWith("run-");
  function explain() {
    const what =
      {
        first: tr(
          "Brier score for at least one hit by each lead, averaged over all 12 leads.",
          "计算截至每个时刻至少越线一次的 Brier 分数，再对 12 个时刻取平均。",
        ),
        point: tr(
          "Brier score for a hit at each individual scan, averaged over all 12 scans.",
          "计算每帧是否越线的 Brier 分数，再对 12 帧取平均。",
        ),
        time: tr(
          "Sum of squared errors over 12 possible first hits and no hit.",
          "对 12 个首次越线时刻和未越线共 13 种情况的概率误差平方求和。",
        ),
        "count-rps": tr(
          "Average Brier score for reaching each count from 1 to 12 in the next hour.",
          "用未来一小时至少越线 1 到 12 次的 12 个 Brier 分数计算平均值。",
        ),
        "count-brier": tr(
          "Sum of squared errors for all possible counts from 0 to 12.",
          "对越线 0 到 12 次共 13 个类别的概率误差平方求和。",
        ),
      }[state.task] ??
      tr(
        "Brier score for a run of " +
          state.task.slice(-1) +
          " or more hits during the next hour.",
        "用 Brier 分数衡量未来一小时至少连续 " +
          state.task.slice(-1) +
          " 帧越线的预测。",
      );
    return (
      what +
      " " +
      tr(
        "Smaller losses are better. A positive reduction favors AnvilTrace.",
        "分数越低越好。降幅为正时，主模型的误差较低。",
      )
    );
  }
  function refs() {
    const scores = score();
    return [
      ...Object.keys(methods),
      ...Object.keys(scores).filter((m) => !methods[m]),
    ].filter((m) => scores[m]);
  }
  function choices() {
    $("rare-echo").hidden =
      state.panel !== "transfer" || state.task !== "first";
    const list = refs();
    if (!list.includes(state.method)) state.method = list[0];
    put(
      "population",
      Object.keys(report.panels).map((k) => [k, tr(...populations[k])]),
      state.panel,
    );
    put(
      "outcome",
      Object.keys(tasks).map((k) => [k, tr(...tasks[k])]),
      state.task,
    );
    put(
      "reference",
      list.map((k) => [k, label(k)]),
      state.method,
    );
    $("group-hours").value = state.hours;
  }
  function summary() {
    const row = selected(),
      n = panel().n;
    const [lo, hi] = row[state.hours];
    const [blocks, max] = panel().groups[state.hours];
    const primary =
      state.panel === "test" &&
      state.task === "first" &&
      state.method === "calibrated" &&
      state.hours === "8";
    const dev = state.panel === "validation";
    $("result-type").textContent = primary
      ? tr("Primary comparison", "主比较")
      : dev
        ? tr("Development data", "开发阶段数据")
        : isDuration()
          ? tr("Supplementary analysis", "补充分析")
          : tr("Diagnostic comparison", "诊断性比较");
    $("result-title").textContent =
      tr("Error reduction vs. ", "相对误差降幅 · 对照为") + label(state.method);
    $("result-skill").textContent = signed(row.skill_pct);
    $("result-interval").textContent =
      tr("95% interval  ", "95% 区间  ") + signed(lo) + " – " + signed(hi);
    $("result-loss").textContent = loss(row.loss);
    $("result-baseline").textContent = loss(row.reference_loss);
    $("result-method").textContent = label(state.method);
    const w = integer(row.wins),
      l = integer(row.losses),
      d = integer(row.ties);
    $("result-wins").textContent = tr(
      "Lower loss on " + w + " events · " + d + " tied · " + l + " higher",
      "主模型误差更低 " + w + " 场 · 持平 " + d + " 场 · 更高 " + l + " 场",
    );
    [row.wins, row.ties, row.losses].forEach((count, j) => {
      $("win-strip").children[j].style.width = (100 * count) / n + "%";
    });
    $("result-size").textContent = tr(
      integer(n) + " events · " + blocks + " time blocks · largest " + max,
      integer(n) + " 场事件 · " + blocks + " 个时间组 · 最大组 " + max + " 场",
    );
    $("result-description").textContent = explain();
    $("result-scope").textContent = dev
      ? tr(
          "The fixed rate was tuned on these validation data. Use the test panel for the primary comparison.",
          "固定保留率来自这批验证数据。正式主比较使用风暴测试集。",
        )
      : state.panel === "transfer"
        ? tr(
            "October and November 2019. Both season and sampling changed. Time blocks can be large relative to this sample.",
            "2019 年 10 月和 11 月。季节与抽样方法同时变化，部分时间组占比较大。",
          )
        : tr(
            "January to September 2019. The intervals condition on the fitted models. Secondary comparisons are exploratory.",
            "2019 年 1 月至 9 月。区间在模型固定的条件下计算，次要比较作为探索性分析。",
          );
    const base =
      "https://github.com/EeeEricxiao/anviltrace/blob/main/study/records/" +
      state.panel +
      "/" +
      (isDuration() ? "duration/" : "");
    $("result-source").href = base + "comparison.csv";
    $("result-issues").href =
      base + (isDuration() ? "issues.csv" : "cases.csv");
  }
  function contrasts() {
    const list = refs(),
      active = state.method;
    const shown = state.all
      ? list
      : list.filter((k, i) => i < 7 || k === active);
    const endpoints = shown.flatMap((k) => score()[k][state.hours]);
    const lo = Math.min(0, ...endpoints),
      hi = Math.max(0, ...endpoints);
    const pad = Math.max((hi - lo) * 0.05, 0.01);
    const x = (v) => (100 * (v - lo + pad)) / (hi - lo + 2 * pad) + "%";
    const box = $("contrast-rows");
    const wasFocused = box.contains(document.activeElement);
    box.replaceChildren(
      ...shown.map((key) => {
        const row = score()[key],
          [a, b] = row[state.hours];
        const button = el("button");
        button.dataset.ref = key;
        button.setAttribute("aria-pressed", String(key === active));
        const name = el("span", label(key));
        const bar = el("span", null, "i-track");
        bar.setAttribute("aria-hidden", "true");
        bar.style.setProperty("--zero", x(0));
        bar.style.setProperty("--estimate", x(row.skill_pct));
        bar.style.setProperty("--low", x(a));
        bar.style.setProperty("--high", x(b));
        if (row.skill_pct < 0) bar.classList.add("loss");
        bar.append(el("i"));
        const detail = el("span", null, "i-value");
        detail.append(
          el("strong", signed(row.skill_pct)),
          el("small", "[" + signed(a) + ", " + signed(b) + "]"),
        );
        button.append(name, bar, detail);
        button.onclick = () => {
          state.method = key;
          render();
        };
        return button;
      }),
    );
    if (wasFocused)
      box.querySelector("[aria-pressed=true]")?.focus({ preventScroll: true });
    $("more-methods").hidden = list.length <= 7;
    $("more-methods").setAttribute("aria-expanded", String(state.all));
    $("more-methods").textContent = state.all
      ? tr("Show fewer controls", "收起对照")
      : tr(
          "Show all " + list.length + " references",
          "全部 " + list.length + " 项对照",
        );
  }

  function cell(i) {
    const data = panel().surfaces[state.task],
      offset = Number(state.below);
    const [n, hits] = data.totals[i].slice(2 * offset);
    const avg = (k) => (n ? data.methods[k][i][offset] / n : null);
    const a = avg(report.primary),
      b = avg(state.method);
    return {
      i,
      n,
      hits,
      level: report.levels[Math.floor(i / 12)],
      lead: report.leads[i % 12],
      a,
      b,
      skill: b > 0 ? (100 * (b - a)) / b : null,
    };
  }
  function selectTile(i, fromUser = true) {
    const row = cell(i);
    state.tile = i;
    const tile = $("surface-grid").querySelector('[data-tile="' + i + '"]');
    for (const b of $("surface-grid").querySelectorAll("button")) {
      b.setAttribute("aria-pressed", String(b === tile));
      b.tabIndex = b === tile ? 0 : -1;
    }
    $("surface-title").textContent =
      "VIL ≥ " + row.level + " · +" + row.lead + tr(" min", " 分钟");
    $("surface-gain").textContent = signed(row.skill);
    $("surface-gain").classList.toggle("loss", row.skill < 0);
    $("surface-main").textContent = loss(row.a);
    $("surface-ref").textContent = loss(row.b);
    $("surface-frequency").textContent = percent(
      row.n ? row.hits / row.n : null,
    );
    $("surface-hits").textContent = integer(row.hits);
    $("surface-n").textContent = integer(row.n);
    if (fromUser) {
      state.level = row.level;
      if (report.probes.includes(row.lead)) state.probe = row.lead;
      calibration();
    }
  }
  function surface() {
    const show = !!panel().surfaces[state.task];
    $("surface").hidden = !show;
    if (!show) return;
    $("below").checked = state.below;
    const subset = state.below
      ? tr("Below at issue", "起报时低于阈值")
      : tr("All cells", "全部格点");
    $("surface-context").textContent =
      tr(...tasks[state.task]) +
      " · " +
      subset +
      " · " +
      tr("vs. ", "对照为") +
      label(state.method);
    const grid = $("surface-grid");
    grid.setAttribute(
      "aria-label",
      tr(
        "Relative improvement. Use the arrow keys to navigate.",
        "相对误差降幅，使用方向键切换。",
      ),
    );
    const data = Array.from({ length: 72 }, (_, i) => cell(i));
    const bound = Math.max(0.01, ...data.map((r) => Math.abs(r.skill ?? 0)));
    grid.replaceChildren(
      el("span", "VIL"),
      ...report.leads.map((n) => el("span", "+" + n)),
    );
    for (const v of data) {
      if (v.i % 12 === 0) grid.append(el("span", v.level));
      const b = el("button");
      b.dataset.tile = v.i;
      const q = v.skill;
      b.title =
        "VIL ≥ " +
        v.level +
        " · +" +
        v.lead +
        tr(" min", " 分钟") +
        " · " +
        signed(q);
      b.setAttribute("aria-label", b.title);
      if (q != null) {
        const weight = Math.abs(q) / bound;
        const start = [240, 245, 246],
          end = q >= 0 ? [0, 106, 94] : [170, 62, 16];
        const rgb = start.map((c, j) => Math.round(c + weight * (end[j] - c)));
        const linear = rgb.map((v) =>
          v <= 10 ? v / 3294.6 : ((v / 255 + 0.055) / 1.055) ** 2.4,
        );
        const y = linear[0] * 0.2126 + linear[1] * 0.7152 + linear[2] * 0.0722;
        b.style.backgroundColor = "rgb(" + rgb.join(",") + ")";
        b.style.color = y > 0.179 ? "#000" : "#fff";
        b.textContent = signed(q, Math.abs(q) < 10 ? 1 : 0).replace("%", "");
      } else b.textContent = "—";
      b.onclick = () => selectTile(v.i);
      b.onkeydown = (e) => {
        const offset = {
          ArrowLeft: -1,
          ArrowRight: 1,
          ArrowUp: -12,
          ArrowDown: 12,
        }[e.key];
        if (!offset) return;
        e.preventDefault();
        const j = v.i + offset;
        if (
          j >= 0 &&
          j < 72 &&
          (Math.abs(offset) === 12 ||
            Math.floor(j / 12) === Math.floor(v.i / 12))
        ) {
          selectTile(j);
          grid
            .querySelector('[data-tile="' + j + '"]')
            .focus({ preventScroll: true });
        }
      };
      grid.append(b);
    }
    selectTile(state.tile, false);
  }
  function download(rows, kind) {
    const csv = rows.map((r) => r.join(",")).join("\n") + "\n";
    const name =
      ["anviltrace", state.panel, state.task, state.method, kind].join("-") +
      ".csv";
    save(name, csv, "text/csv;charset=utf-8");
  }
  function exportSurface() {
    const rows = [
      [
        "population",
        "outcome",
        "reference",
        "subset",
        "level",
        "lead_min",
        "n",
        "hits",
        "model_loss",
        "reference_loss",
        "reduction_percent",
      ],
    ];
    for (let i = 0; i < 72; i++) {
      const r = cell(i);
      rows.push([
        state.panel,
        state.task,
        state.method,
        state.below ? "below" : "all",
        r.level,
        r.lead,
        r.n,
        r.hits,
        r.a,
        r.b,
        r.skill,
      ]);
    }
    download(rows, "surface-" + (state.below ? "below" : "all"));
  }
  function binSeries() {
    const data = panel().reliability[state.task];
    const i =
      report.levels.indexOf(state.level) * report.probes.length +
      report.probes.indexOf(state.probe);
    return [report.primary, state.method]
      .filter((k) => data[k])
      .map((key) => ({
        key,
        bins: data[key][i].map(([n, h, total], j) => ({
          j,
          n,
          h,
          total,
          x: n ? total / n : null,
          y: n ? h / n : null,
        })),
      }));
  }
  const binPercent = (value) =>
    !state.expand || value == null || value >= 0.01 || value === 0
      ? percent(value)
      : value < 0.0000005
        ? "<0.0001%"
        : (value * 100).toFixed(4) + "%";
  function plot(series) {
    const chart = $("reliability");
    const svg = (tag, attrs, content) => {
      const s = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [k, v] of Object.entries(attrs)) s.setAttribute(k, String(v));
      if (content != null) s.textContent = content;
      return s;
    };
    const { ticks, position } = calibrationAxis(state.expand);
    const x = (v) => 56 + 295 * position(v),
      y = (v) => 246 - 214 * position(v);
    const title = tr(
      "Observed frequency by predicted probability",
      "预测概率与观测频率",
    );
    $("bin-scale").checked = state.expand;
    $("bin-scale-note").hidden = !state.expand;
    chart.setAttribute(
      "aria-label",
      title +
        (state.expand
          ? tr(" · log scale with offset", " · 带偏移的对数刻度")
          : ""),
    );
    chart.replaceChildren(svg("title", {}, title));
    for (const v of ticks) {
      const s = v * 100 + "%";
      chart.append(
        svg("path", {
          d:
            "M" +
            x(0) +
            " " +
            y(v) +
            "H" +
            x(1) +
            "M" +
            x(v) +
            " " +
            y(0) +
            "V" +
            y(1),
          stroke: "#dfe8ea",
          fill: "none",
        }),
        svg("text", { x: x(v), y: y(0) + 17, "text-anchor": "middle" }, s),
        svg("text", { x: x(0) - 8, y: y(v) + 4, "text-anchor": "end" }, s),
      );
    }
    chart.append(
      svg("text", { x: x(0), y: 15 }, tr("Observed frequency", "观测频率")),
      svg(
        "text",
        { x: (x(0) + x(1)) / 2, y: 288, "text-anchor": "middle" },
        tr("Mean forecast probability", "平均预测概率"),
      ),
      svg("line", {
        x1: x(0),
        y1: y(0),
        x2: x(1),
        y2: y(1),
        stroke: "#8da5b0",
        "stroke-dasharray": "5 4",
      }),
    );
    for (const [s, { key, bins }] of series.entries()) {
      for (const bin of bins) {
        if (!bin.n) continue;
        const shape = s
          ? svg("rect", {
              x: x(bin.x) - 3,
              y: y(bin.y) - 3,
              width: 6,
              height: 6,
              fill: "#7959bf",
            })
          : svg("circle", {
              cx: x(bin.x),
              cy: y(bin.y),
              r: 3.9,
              fill: "#007564",
            });
        shape.setAttribute("stroke", "#fff");
        shape.setAttribute("class", "bin-dot");
        shape.dataset.bin = bin.j;
        shape.dataset.series = s;
        shape.append(
          svg(
            "title",
            {},
            label(key) +
              " · " +
              binPercent(bin.x) +
              " → " +
              binPercent(bin.y) +
              " · n = " +
              integer(bin.n),
          ),
        );
        shape.onclick = () => {
          activeSeries = s;
          binTable(series);
          const node = $("bin-rows");
          const row = node.querySelector("tbody").rows[bin.j];
          row.focus({ preventScroll: true });
          node.scrollTop =
            row.getBoundingClientRect().top -
            node.getBoundingClientRect().top -
            node.clientHeight / 2;
        };
        chart.append(shape);
      }
    }
  }
  let activeSeries = 0;
  function binTable(series) {
    if (!series[activeSeries]) activeSeries = 0;
    const legend = $("bin-legend");
    legend.replaceChildren(
      ...series.map(({ key }, i) => {
        const b = el("button", label(key));
        b.setAttribute("aria-pressed", String(activeSeries === i));
        b.onclick = () => {
          activeSeries = i;
          binTable(series);
          legend.children[i].focus({ preventScroll: true });
        };
        return b;
      }),
    );
    const { key, bins } = series[activeSeries];
    const summary = summarizeBins(bins);
    const fine = (p, suffix) =>
      p == null
        ? "—"
        : (p > 0 && p < 0.000005 ? "<0.001" : (p * 100).toFixed(3)) + suffix;
    $("bin-counts").textContent = tr(
      label(key) +
        " · " +
        integer(summary.hits) +
        " hits in " +
        integer(summary.n) +
        " cell forecasts",
      label(key) +
        " · " +
        integer(summary.n) +
        " 次格点预报中越线 " +
        integer(summary.hits) +
        " 次",
    );
    $("bin-mean").textContent = fine(summary.mean, "%");
    $("bin-observed").textContent = fine(summary.observed, "%");
    $("bin-ratio").textContent =
      summary.ratio == null
        ? "—"
        : (summary.ratio > 0 && summary.ratio < 0.005
            ? "<0.01"
            : summary.ratio.toFixed(2)) + "×";
    $("bin-gap").textContent = fine(summary.gap, tr(" pp", " 个百分点"));

    const table = el("table");
    table.append(
      el("caption", label(key) + " · " + tr("All cells", "全部格点")),
    );
    const head = table.createTHead().insertRow();
    for (const h of [
      tr("Bin", "区间"),
      tr("Count", "样本数"),
      tr("Forecast", "预测"),
      tr("Observed", "实测"),
    ])
      head.append(el("th", h));
    const body = table.createTBody();
    const dots = Array.from($("reliability").querySelectorAll(".bin-dot"));
    function focus(j) {
      for (const dot of dots)
        dot.classList.toggle(
          "lit",
          Number(dot.dataset.series) === activeSeries &&
            Number(dot.dataset.bin) === j,
        );
    }
    const edge = (i) => Number((report.edges[i] * 100).toFixed(2));
    for (const b of bins) {
      const row = body.insertRow();
      const range = edge(b.j) + "–" + edge(b.j + 1) + "%";
      for (const text of [
        range,
        integer(b.n),
        binPercent(b.x),
        binPercent(b.y),
      ])
        row.insertCell().textContent = text;
      if (b.n) {
        row.tabIndex = 0;
        row.onfocus = row.onmouseenter = () => focus(b.j);
        row.onblur = row.onmouseleave = () => focus(-1);
      } else row.className = "empty";
    }
    $("bin-rows").replaceChildren(table);
    $("bin-rows").scrollTop = 0;
  }
  function calibration() {
    $("calibration").hidden = !panel().reliability[state.task];
    if ($("calibration").hidden) return;
    put(
      "bin-level",
      report.levels.map((k) => [k, "≥ " + k]),
      state.level,
    );
    put(
      "bin-lead",
      report.probes.map((t) => [t, "+" + t + tr(" min", " 分钟")]),
      state.probe,
    );
    const series = binSeries();
    const missing = series.length === 1;
    $("bin-context").textContent =
      tr(...populations[state.panel]) +
      " · " +
      tr(...tasks[state.task]) +
      " · " +
      tr(
        "All cells, including those above the threshold at issue.",
        "包含起报时已越线的格点。",
      ) +
      " " +
      (missing
        ? tr(
            "Bins are unavailable for this reference. Only AnvilTrace is shown.",
            "此对照没有分箱记录，只显示主模型。",
          )
        : tr(
            "Select a point or a legend entry to inspect its counts.",
            "点击图上的点或图例查看分箱数据。",
          ));
    plot(series);
    binTable(series);
  }
  function exportBins() {
    const rows = [
      [
        "population",
        "outcome",
        "level",
        "lead_min",
        "method",
        "lower",
        "upper",
        "n",
        "hits",
        "forecast_sum",
        "mean_forecast",
        "observed_frequency",
      ],
    ];
    for (const { key, bins } of binSeries())
      for (const b of bins)
        rows.push([
          state.panel,
          state.task,
          state.level,
          state.probe,
          key,
          report.edges[b.j],
          report.edges[b.j + 1],
          b.n,
          b.h,
          b.total,
          b.x,
          b.y,
        ]);
    download(rows, "bins-" + state.level + "-" + state.probe);
  }
  const probe = { x: 48, y: 48, rank: 0 };
  function casebook() {
    const rows = panel().cases;
    $("casebook").hidden = !rows.length || state.task !== "first";
    if ($("casebook").hidden) return;
    const row = rows[probe.rank];
    $("case-name").textContent = row.id;
    $("case-rank").textContent =
      tr("Rank ", "排名 ") + integer(row.rank) + " / " + integer(panel().n);
    $("case-time").textContent = row.issue.replace("T", " ") + " UTC";
    for (const b of $("rank-picks").children) {
      b.setAttribute(
        "aria-pressed",
        String(Number(b.dataset.rank) === probe.rank),
      );
      b.onclick = () => {
        Object.assign(probe, { x: 48, y: 48, rank: Number(b.dataset.rank) });
        casebook();
      };
    }
    const fields = [...row.maps, row.truth].map((s) =>
      Float32Array.from(atob(s), (v) => v.charCodeAt(0) / 255),
    );
    const maps = fields.map((_, i) => $("case-map-" + i));
    function point(x, y) {
      probe.x = Math.max(0, Math.min(x, 95));
      probe.y = Math.max(0, Math.min(y, 95));
      $("case-probe").textContent = "x " + probe.x + "   y " + probe.y;
      const cell = probe.y * 96 + probe.x;
      for (const [i, m] of maps.entries()) {
        Views.map(m, fields[i], probe.x, probe.y, false);
        const p = fields[i][cell];
        $("case-value-" + i).textContent =
          i === 2
            ? p
              ? tr("Yes", "是")
              : tr("No", "否")
            : (p * 100).toFixed(1) + "%";
      }
    }
    for (const map of maps) {
      map.onclick = (e) => {
        const box = map.getBoundingClientRect();
        point(
          Math.floor((96 * (e.clientX - box.left)) / box.width),
          Math.floor((96 * (e.clientY - box.top)) / box.height),
        );
      };
      map.onkeydown = (e) => {
        const step = {
          ArrowUp: [0, -1],
          ArrowDown: [0, 1],
          ArrowLeft: [-1, 0],
          ArrowRight: [1, 0],
        }[e.key];
        if (!step) return;
        e.preventDefault();
        point(probe.x + step[0], probe.y + step[1]);
      };
    }
    point(probe.x, probe.y);
    Views.legend($("case-ramp"), $("case-ticks"), false);
    $("case-open").onclick = () => replay(row, probe.x, probe.y);
    const scores = $("case-results");
    scores.replaceChildren();
    for (const [title, [a, b]] of [
      [tr("Whole event", "整场事件"), row.event],
      [tr("Selected issue", "本次预报"), row.issue_scores],
      [tr("Displayed slice", "图示时效和阈值"), row.slice_scores],
    ]) {
      const box = el("div");
      const d = b - a;
      const amount = loss(Math.abs(d));
      const diff = el(
        "strong",
        (Number(amount) === 0 ? "" : d > 0 ? "+" : "−") + amount,
        d < 0 ? "loss" : "",
      );
      box.append(
        el("span", title),
        diff,
        el(
          "small",
          tr("Full ", "主模型 ") +
            loss(a) +
            tr("  /  No transport ", "  /  移除输运 ") +
            loss(b),
        ),
      );
      scores.append(box);
    }
  }
  function render() {
    choices();
    summary();
    contrasts();
    casebook();
    surface();
    calibration();
  }
  function jump(id) {
    if (id === "overview" || $("study").hidden || $(id).hidden) return;
    $(id).tabIndex = -1;
    $(id).focus({ preventScroll: true });
    $(id).scrollIntoView({ block: "start" });
  }
  function reset(query = new URLSearchParams()) {
    const view = ViewsURL.study(query, report);
    Object.assign(probe, view.point);
    Object.assign(state, view.state);
    activeSeries = view.series;
    $("study-alert").hidden = !view.invalid;
    render();
    return view.focus;
  }
  function setup(fetchAsset, downloadFile, bytes, replayCase, query, showLink) {
    initialQuery = query;
    for (const b of document.querySelectorAll("[data-study-link]")) {
      b.hidden = !["https:", "http:"].includes(location.protocol);
      b.onclick = () =>
        showLink(
          ViewsURL.studyLink(
            location,
            state,
            probe,
            activeSeries,
            b.dataset.studyLink,
            cn,
          ),
          true,
        );
    }
    replay = replayCase;
    asset = fetchAsset;
    save = downloadFile;
    byteLength = bytes;
    for (const [key, id] of [
      ["panel", "population"],
      ["task", "outcome"],
      ["method", "reference"],
      ["hours", "group-hours"],
    ]) {
      $(id).onchange = () => {
        state[key] = $(id).value;
        if (key === "task") state.all = false;
        render();
      };
    }
    $("more-methods").onclick = () => {
      state.all = !state.all;
      contrasts();
    };
    $("below").onchange = () => {
      state.below = $("below").checked;
      surface();
    };
    $("result-reset").onclick = () => reset();
    $("rare-echo").onclick = () => {
      state.level = 219;
      state.probe = 60;
      state.expand = true;
      activeSeries = 0;
      selectTile(report.leads.length * report.levels.length - 1);
      jump("calibration");
    };
    $("bin-scale").onchange = () => {
      state.expand = $("bin-scale").checked;
      calibration();
    };
    $("bin-level").onchange = () => {
      state.level = Number($("bin-level").value);
      calibration();
    };
    $("bin-lead").onchange = () => {
      state.probe = Number($("bin-lead").value);
      calibration();
    };
    $("export-bins").onclick = exportBins;
    $("export-surface").onclick = exportSurface;
    $("study-retry").onclick = open;
  }
  function draw(chinese) {
    cn = chinese;
    if (report) render();
    else
      $("study-message").textContent = failed
        ? tr("Unable to verify the study tables.", "研究数据校验失败。")
        : tr("Checking the study tables…", "正在校验研究数据…");
  }
  async function open() {
    if (busy || report) return;
    busy = true;
    failed = false;
    $("study-retry").hidden = true;
    draw(cn);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 45000);
    try {
      const bytes = await asset("study.avz", controller.signal);
      const raw = await Frames.decompress(bytes, byteLength);
      const data = JSON.parse(new TextDecoder().decode(raw));
      if (data.version !== 1 || !data.panels.validation)
        throw new Error("Study format");
      report = data;
    } catch {
      failed = true;
      $("study-retry").hidden = false;
      draw(cn);
      return;
    } finally {
      clearTimeout(timer);
      busy = false;
    }
    const focus = reset(initialQuery);
    $("study-pending").hidden = true;
    $("evidence").hidden = false;
    jump(focus);
  }
  return Object.freeze({ setup, draw, open });
})();
