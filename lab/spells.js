/* Extra information about hit counts and runs, computed on demand.
   Map queries go to the worker. Observations stay in this page. */
const SpellView = (() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const dialog = $("duration");
  const pixels = Frames.pixels;
  function pending() {
    dialog.dataset.ready = "false";
    dialog.setAttribute("aria-busy", "true");
    $("duration-csv").disabled = true;
  }
  function measure(hits) {
    if (!hits) return {};
    let longest = 0,
      streak = 0,
      total = 0;
    for (const x of hits) {
      streak = x ? streak + 1 : 0;
      if (x) total++;
      longest = Math.max(longest, streak);
    }
    return { total, longest };
  }
  function histogram(pmf, length, pct, tr) {
    const max = Math.max(...pmf);
    const readout = $("duration-tip");
    const buttons = pmf.map((v, j) => {
      const button = document.createElement("button");
      button.type = "button";
      const bar = document.createElement("i");
      const label = document.createElement("span");
      const text =
        tr(
          "Exactly " + j + (j === 1 ? " hit" : " hits"),
          "恰好 " + j + " 帧越线",
        ) +
        " · " +
        pct(v);
      button.setAttribute("aria-label", text);
      button.classList.toggle("included", j >= length);
      button.style.setProperty("--mass", String(v / max));
      label.textContent = String(j);
      button.append(bar, label);
      const describe = () => {
        readout.textContent = text;
        for (const btn of buttons)
          btn.classList.toggle("highlight", btn === button);
      };
      button.onfocus = button.onmouseenter = button.onclick = describe;
      return button;
    });
    $("duration-hist").replaceChildren(...buttons);
    buttons[pmf.indexOf(max)].onclick();
  }
  function draw({ state, maps, s, rate, pct, tr, mins, source }) {
    const { k, lead, length, x, y } = state;
    const j = lead - 1,
      start = j * pixels;
    const count = s.countBy[j],
      run = s.run[j];
    const first = maps.subarray(start, start + pixels);
    const second = maps.subarray(start + 12 * pixels, start + 13 * pixels);
    if (
      !(
        Math.abs(first[s.cell] - count) < 3e-6 &&
        Math.abs(second[s.cell] - run) < 3e-6
      )
    )
      throw new Error("Duration cell and grid disagree");
    $("duration-level").value = k;
    $("duration-length").value = length;
    $("duration-method").value = state.method;
    $("duration-event").textContent = source;
    $("duration-cell").textContent = tr("Cell ", "格点 ") + x + ", " + y;
    $("duration-lead").value = lead;
    $("duration-lead").setAttribute("aria-valuetext", mins(lead * 5));
    $("duration-time").textContent = mins(lead * 5);
    $("any-title").textContent = tr(
      "≥ " + length + (length === 1 ? " hit" : " hits"),
      "累计 ≥ " + length + " 帧",
    );
    $("streak-title").textContent = tr(
      "≥ " + length + " in a row",
      "连续 ≥ " + length + " 帧",
    );
    $("any-value").textContent = pct(count);
    $("streak-value").textContent = pct(run);
    Views.map($("any-map"), first, x, y, false);
    Views.map($("streak-map"), second, x, y, false);
    Views.legend($("duration-ramp"), $("duration-ticks"), false);
    const law = RankLaw.curve(
      s.point.slice(0, lead),
      s.keep.slice(0, j),
      rate,
      length,
    );
    $("duration-mean").textContent =
      tr("Mean ", "期望 ") + law.expected.toFixed(2) + " / " + lead;
    histogram(law.pmf, length, pct, tr);
    const obs = s.hits?.slice(0, lead);
    const { total, longest } = measure(obs);
    $("duration-observed").replaceChildren(
      ...Array.from({ length: 12 }, (_, i) => {
        const el = document.createElement("span");
        el.classList.toggle("after", i >= lead);
        const within = i < lead && obs;
        const text = within
          ? obs[i]
            ? tr("Hit", "越线")
            : tr("Below", "低于阈值")
          : i >= lead
            ? tr("Outside window", "时段外")
            : tr("Unknown", "未知");
        el.textContent = within ? (obs[i] ? "1" : "0") : i >= lead ? "" : "?";
        el.setAttribute("title", mins((i + 1) * 5) + " · " + text);
        el.classList.toggle("hit", !!(within && obs[i]));
        return el;
      }),
    );
    $("duration-facts").textContent = obs
      ? tr(
          "Hits " + total + " / " + lead + " · Longest run " + longest,
          "越线 " + total + " / " + lead + " 帧 · 最长连续 " + longest + " 帧",
        )
      : tr(
          "No future observations for local inputs.",
          "本地输入不含未来观测。",
        );
    $("duration-relation").textContent =
      length > lead
        ? tr(
            "The window contains fewer scans than the requested minimum.",
            "时段内的扫描次数少于所选帧数。",
          )
        : length === 1
          ? tr(
              "For one hit the two maps coincide with the first-hit map.",
              "选择一帧时，两张图与首次越线的累计概率图一致。",
            )
          : tr(
              "Chance of ≥ " +
                length +
                " hits without a run of " +
                length +
                " · ",
              "累计越线至少 " +
                length +
                " 帧，但没有连续 " +
                length +
                " 帧的概率 · ",
            ) + pct(Math.max(0, count - run));
    $("duration-csv").disabled = false;
    dialog.setAttribute("aria-busy", "false");
    dialog.dataset.ready = "true";
  }
  function csv({ state, s, rate, threshold, model }) {
    const out = [
      [
        "x",
        "y",
        "level",
        "method",
        "constant_retention",
        "min_hits",
        "lead_min",
        "p_count_ge",
        "p_run_ge",
        "observed_count",
        "observed_longest_run",
        "model_sha256",
      ],
    ];
    for (let t = 0; t < 12; t++) {
      const { total, longest } = measure(s.hits?.slice(0, t + 1));
      out.push([
        state.x,
        state.y,
        threshold,
        state.method,
        rate < 0 ? "" : rate,
        state.length,
        (t + 1) * 5,
        s.countBy[t],
        s.run[t],
        total ?? "",
        longest ?? "",
        model,
      ]);
    }
    return out.map((row) => row.join(",")).join("\n") + "\n";
  }
  return Object.freeze({ pending, draw, csv });
})();
