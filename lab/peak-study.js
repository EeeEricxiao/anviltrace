/* Read-only evidence explorer. The forecast engine and private histories are
   independent of these precomputed, checksum-verified tables. */
const PeakStudy = (() => {
  "use strict";
  const $ = (id) => document.getElementById("ps-" + id);
  const text = (id, s) => {
    $(id).textContent = s;
  };
  const { periods, levels, pairs, contrast, intervals, calibration } =
    PeakStats;
  let api,
    state,
    report = null,
    busy = false,
    failed = false,
    cn = false;
  const tr = (en, zh) => (cn ? zh : en);
  const comma = (n) => n.toLocaleString("en-US");
  const names = (k) =>
    ({
      raw: tr("Original", "原模型"),
      global: tr("Global fit", "整体修正"),
      context: tr("History fit", "历史状态修正"),
    })[k];
  const period = (k) =>
    ({
      "jan-apr": tr("Jan–Apr", "1 至 4 月"),
      "may-aug": tr("May–Aug", "5 至 8 月"),
      sep: tr("September", "9 月"),
    })[k];
  const pairName = (pair) =>
    pair.split("-vs-").map(names).join(tr(" vs ", " 对 "));
  function number(v, d = 7) {
    if (!Number.isFinite(v)) return "—";
    if (v === 0) return "0";
    return Math.abs(v) < 10 ** -d ? v.toExponential(3) : v.toFixed(d);
  }
  const pct = (v) =>
    !Number.isFinite(v)
      ? "—"
      : v === 0 || v === 1
        ? 100 * v + "%"
        : number(100 * v, v < 0.01 || v > 0.99 ? 4 : 3) + "%";
  function signed(v, d = 3) {
    if (!Number.isFinite(v)) return "—";
    if (!v) return "0";
    return (v > 0 ? "+" : "−") + number(Math.abs(v), d);
  }
  const skill = (v) => (Number.isFinite(v) ? signed(v) + "%" : "—");
  const range = (values) =>
    values ? values.map((x) => skill(x)).join(tr(" to ", " 至 ")) : "—";
  const loss = (v) => number(v, 8);
  const reduction = (v) => signed(v, 8);
  function options(id, rows, value) {
    const sel = $(id);
    sel.replaceChildren(
      ...rows.map(([key, label]) => new Option(label, String(key))),
    );
    sel.value = String(value);
  }
  function controls() {
    options(
      "pair",
      pairs.map((k) => [k, pairName(k)]),
      state.pair,
    );
    options(
      "score",
      [
        ["peak", tr("Peak · all levels", "峰值 · 全部阈值")],
        ["level", tr("Peak · selected level", "峰值 · 单个阈值")],
        ["point", tr("Hit at lead", "该时刻越线")],
        ["by", tr("Hit by lead", "截至该时刻已越线")],
        ["first", tr("First-hit time", "首次越线时间")],
      ],
      state.score,
    );
    options(
      "gap",
      [8, 16].map((h) => [h, h + tr(" hours", " 小时")]),
      state.gap,
    );
    options(
      "target",
      levels.map((k) => [k, "VIL ≥ " + k]),
      state.target,
    );
    options(
      "method",
      ["raw", "global", "context"].map((k) => [k, names(k)]),
      state.bin,
    );
    document.querySelector(".ps-calibration").open = !!state.expanded;
  }
  function explanation() {
    return {
      peak: tr(
        "Mean Brier score for reaching a level by +60 min, averaged over six levels.",
        "一小时内至少越线一次的 Brier 误差，对六个阈值取平均。",
      ),
      level:
        tr(
          "Brier score for at least one hit by +60 min at VIL ≥ ",
          "一小时内至少一次达到 VIL ≥ ",
        ) +
        state.target +
        tr(".", " 的 Brier 误差。"),
      point: tr(
        "Brier score at each scan, averaged across 12 leads and six levels.",
        "单帧越线的 Brier 误差，对 12 个时刻和六个阈值取平均。",
      ),
      by: tr(
        "Brier score for any hit up to each lead, averaged across 12 leads and six levels.",
        "截至各时刻至少越线一次的 Brier 误差，对 12 个时刻和六个阈值取平均。",
      ),
      first: tr(
        "Squared errors summed over 12 first-hit times and no hit, averaged across levels.",
        "首次越线时间的 13 类平方误差之和，含一小时内未越线，再对六个阈值取平均。",
      ),
    }[state.score];
  }
  function forest() {
    const { entries, limit, percent } = intervals(report, state);
    text("low", "−" + Number(limit.toPrecision(3)) + "%");
    text("high", "+" + Number(limit.toPrecision(3)) + "%");
    text("outcome", explanation());
    for (const item of entries) {
      const button = $("rows").querySelector(
        '[data-period="' + item.period + '"]',
      );
      const { row, panel } = item;
      button.setAttribute("aria-pressed", String(state.period === item.period));
      const title = period(item.period);
      const n = comma(panel.clips) + tr(" clips", " 个片段");
      const dot =
        row.skill_pct === null
          ? ""
          : `<i style="left:${percent(row.skill_pct)}%"></i>`;
      const bar = row.skill_ci_pct
        ? `<span style="left:${percent(row.skill_ci_pct[0])}%;right:${100 - percent(row.skill_ci_pct[1])}%"></span>`
        : "";
      const direction =
        row.skill_ci_pct && row.skill_ci_pct[0] > 0
          ? "better"
          : row.skill_ci_pct && row.skill_ci_pct[1] < 0
            ? "worse"
            : "uncertain";
      button.innerHTML = `<span class="ps-date"><b>${title}</b><small>${n}</small></span><span class="ps-line ${direction}" aria-hidden="true">${bar}${dot}</span><span class="ps-range"><b>${skill(row.skill_pct)}</b><small>${range(row.skill_ci_pct)}</small></span>`;
    }
  }
  function facts() {
    const {
      period: key,
      method,
      base,
      original,
      adjusted,
      primary,
      row,
      gap,
      panel,
    } = contrast(report, state);
    text(
      "meta",
      primary
        ? tr("Primary comparison", "主评测")
        : tr("Exploratory comparison", "探索性比较"),
    );
    text(
      "active",
      (cn ? "2019 年 " + period(key) : period(key) + " 2019") +
        " · " +
        pairName(state.pair),
    );
    text("result", skill(row.skill_pct));
    text("ci", tr("95% interval  ", "95% 区间  ") + range(row.skill_ci_pct));
    const fmt = (x) => x.map(reduction).join(tr(" to ", " 至 "));
    const pairs = [
      [names(base), loss(original)],
      [names(method), loss(adjusted)],
      [tr("Absolute reduction", "误差减少量"), reduction(row.improvement)],
      [tr("95% interval", "减少量 95% 区间"), fmt(row.improvement_ci)],
      [tr("Omit one block", "逐组剔除后范围"), fmt(row.omit_one_block)],
      [
        tr("Clips better / tied / worse", "改善 / 持平 / 恶化"),
        [row.wins, row.ties, row.losses].map(comma).join(" / "),
      ],
    ];
    $("values").innerHTML = pairs
      .map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`)
      .join("");
    text(
      "facts",
      comma(panel.issues) +
        tr(" issues across ", " 次预报，来自 ") +
        gap.blocks +
        tr(" blocks. Largest block ", " 个时间块。最大一组有 ") +
        gap.largest_block +
        tr(" clips.", " 个片段。"),
    );
  }
  function table(headers, rows) {
    const head = headers.map((h) => `<th scope="col">${h}</th>`).join("");
    const body = rows
      .map(
        (items) =>
          `<tr><th scope="row">${items[0]}</th>${items
            .slice(1)
            .map((v) => `<td>${v}</td>`)
            .join("")}</tr>`,
      )
      .join("");
    return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
  }
  function parts() {
    const show = state.score === "level" || state.score === "peak";
    $("parts").hidden = !show;
    $("probes").classList.toggle("ps-level-only", !show);
    if (!show) return;
    $("all-levels").hidden = state.score === "peak";
    const { values, scale } = PeakStats.contributions(report, state);
    const suffix = tr(" pp", " 个百分点");
    const net = contrast(report, { ...state, score: "peak" }).row.skill_pct;
    text(
      "parts-title",
      tr("Peak error reduction by level", "各阈值对峰值误差降幅的贡献"),
    );
    text(
      "parts-note",
      period(state.period) +
        " · " +
        pairName(state.pair) +
        tr(" · Total ", " · 合计 ") +
        skill(net),
    );
    text(
      "parts-axis",
      tr("Scale ±", "刻度 ±") + Number(scale.toPrecision(3)) + suffix,
    );
    for (const [i, button] of [...$("bars").children].entries()) {
      const value = values[i];
      button.setAttribute("aria-pressed", String(state.target === levels[i]));
      const size = Number.isFinite(value) ? (Math.abs(value) * 50) / scale : 0;
      const start = value < 0 ? 50 - size : 50;
      const direction = value < 0 ? "minus" : "plus";
      const label = Number.isFinite(value) ? signed(value, 4) : "—";
      button.innerHTML = `<span>≥ ${levels[i]}</span><span class="ps-track" aria-hidden="true"><i class="${direction}" style="left:${start}%;width:${size}%"></i></span><strong>${label}<span class="sr">${suffix}</span></strong>`;
    }
    text(
      "parts-help",
      tr(
        "Select a level to see its interval. Bars show contributions in percentage points with the same scale across periods. They sum to the six-level reduction before rounding.",
        "选择阈值可查看该档的区间。各时段共用刻度。每项以百分点表示，四舍五入前的总和等于六个阈值合计的误差相对降幅。",
      ),
    );
  }
  function probe() {
    const { panel, gap, method } = contrast(report, state);
    const k = levels.indexOf(state.target);
    text(
      "level-title",
      tr("Hit by +60 min", "60 分钟内越线") +
        " · " +
        period(state.period) +
        " · VIL ≥ " +
        state.target,
    );
    text(
      "level-note",
      tr("Observed ", "实测频率 ") +
        pct(panel.observed[k]) +
        tr(" (", "（") +
        comma(panel.coverage.hits[k]) +
        " / " +
        comma(panel.cells) +
        tr(
          " cell forecasts). A ratio near one checks only the overall mean.",
          " 次格点预报）。比值接近 1 只说明均值接近。",
        ),
    );
    $("table").innerHTML = table(
      [
        tr("Forecast", "方案"),
        tr("Mean", "预测均值"),
        tr("Mean / obs.", "预测 / 实测"),
        "Brier",
      ],
      ["raw", "global", "context"].map((name) => {
        const m = panel.methods[name];
        return [
          names(name),
          pct(m.predicted[k]),
          m.ratio[k] === null ? "—" : m.ratio[k].toFixed(3) + "×",
          loss(m.brier[k]),
        ];
      }),
    );
    const level = contrast(report, { ...state, score: "level" }).row;
    text(
      "reduction",
      pairName(state.pair) +
        tr(" · Single-level reduction ", " · 本阈值误差相对降幅 ") +
        skill(level.skill_pct) +
        tr(" · 95% interval ", " · 95% 区间 ") +
        range(level.skill_ci_pct),
    );
    const active = ["raw", "global", "context"].indexOf(method);
    $("table").querySelectorAll("tbody tr")[active].classList.add("active");
    text(
      "rare",
      tr("VIL ≥ ", "出现 VIL ≥ ") +
        state.target +
        tr(" occurred in ", " 的片段有 ") +
        comma(panel.coverage.clips[k]) +
        tr(" clips across ", " 个，分布在 ") +
        panel.coverage.blocks[state.gap][k] +
        tr(" of ", " / ") +
        gap.blocks +
        tr(" blocks.", " 个时间块中。") +
        (panel.unsupported
          ? tr(
              " One observed peak had zero probability in the original law. Positive weights cannot restore that outcome.",
              " 本时段全部预报中，有一次实测峰值在原模型中概率为零，正权重修正无法恢复该结果。",
            )
          : ""),
    );
    const bins = calibration(report, state, state.bin);
    text(
      "bins-note",
      period(state.period) +
        " · VIL ≥ " +
        state.target +
        tr(
          " · Only populated bins are shown. The right edge belongs to the next bin except at 100%.",
          " · 只列出非空分箱。除 100% 外，右端点属于下一箱。",
        ),
    );
    $("bins").innerHTML = table(
      [
        tr("Bin", "分箱"),
        tr("Cells", "格点数"),
        tr("Predicted", "预测"),
        tr("Observed", "实测"),
      ],
      bins
        .filter((b) => b.n)
        .map((b) => [
          Number((100 * b.lo).toFixed(5)) +
            "–" +
            Number((100 * b.hi).toFixed(5)) +
            "%",
          comma(b.n),
          pct(b.forecast),
          pct(b.observed),
        ]),
    );
  }
  function render() {
    if (!report) return;
    forest();
    facts();
    parts();
    probe();
  }
  function draw(chinese) {
    cn = chinese;
    if (!report) {
      text(
        "message",
        failed
          ? tr("Could not verify the peak tables.", "峰值评测数据校验失败。")
          : tr("Checking the peak study tables…", "正在校验峰值评测数据…"),
      );
      return;
    }
    controls();
    render();
  }
  function setup(adapter, query) {
    api = adapter;
    const initial = PeakStats.read(query);
    state = initial.state;
    $("invalid").hidden = !initial.invalid;
    for (const level of levels) {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.level = String(level);
      button.onclick = () => {
        state.target = level;
        state.score = "level";
        $("target").value = String(level);
        $("score").value = "level";
        render();
      };
      $("bars").append(button);
    }
    $("all-levels").onclick = () => {
      state.score = "peak";
      $("score").value = "peak";
      render();
      $("bars")
        .querySelector('[aria-pressed="true"]')
        .focus({ preventScroll: true });
    };
    for (const name of periods) {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.period = name;
      button.onclick = () => {
        state.period = name;
        render();
      };
      $("rows").append(button);
    }
    for (const [id, key] of [
      ["pair", "pair"],
      ["score", "score"],
      ["gap", "gap"],
      ["target", "target"],
      ["method", "bin"],
    ]) {
      $(id).onchange = (ev) => {
        state[key] =
          typeof state[key] === "number"
            ? Number(ev.target.value)
            : ev.target.value;
        render();
      };
    }
    const bins = document.querySelector(".ps-calibration");
    bins.ontoggle = () => {
      state.expanded = Number(bins.open);
    };
    $("reset").onclick = () => {
      state = PeakStats.defaults();
      $("invalid").hidden = true;
      draw(cn);
    };
    $("share").hidden = !["http:", "https:"].includes(location.protocol);
    $("share").onclick = () =>
      api.share(
        PeakStats.link(location, { ...state, expanded: Number(bins.open) }, cn),
      );
    $("export").onclick = () =>
      api.save(
        "anviltrace-peak-comparisons.csv",
        PeakStats.comparisonCSV(report),
        "text/csv",
      );
    $("bins-csv").onclick = () =>
      api.save(
        "anviltrace-peak-bins-" + state.period + ".csv",
        PeakStats.binCSV(report, state.period),
        "text/csv",
      );
    $("retry").onclick = open;
  }
  async function open() {
    if (!api || busy || report || !api.config.peakStudyBytes) return;
    busy = true;
    failed = false;
    $("retry").hidden = true;
    draw(cn);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 45000);
    try {
      const data = await api.asset("peak.avz", controller.signal);
      const raw = await Frames.decompress(data, api.config.peakStudyBytes);
      const parsed = JSON.parse(new TextDecoder().decode(raw));
      if (
        parsed.version !== 2 ||
        parsed.fit !== api.config.peakFit ||
        parsed.network !== api.config.model ||
        periods.some((p) => parsed.panels[p]?.split !== p)
      )
        throw new Error("Peak study identity");
      report = parsed;
      draw(cn);
      $("pending").hidden = true;
      $("ready").hidden = false;
    } catch {
      report = null;
      failed = true;
      $("retry").hidden = false;
      draw(cn);
    } finally {
      clearTimeout(timer);
      busy = false;
    }
  }
  return Object.freeze({ draw, setup, open });
})();
