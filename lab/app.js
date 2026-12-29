(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const all = (s) => Array.from(document.querySelectorAll(s));
  const config = JSON.parse($("config").textContent);
  const qs = new URLSearchParams(location.search);
  const peakStudyRoute = location.hash === "#peak-study";
  const studyRoute = location.hash === "#study" || peakStudyRoute;
  if (!config.peakStudyBytes)
    for (const item of all("[data-ps-link]")) item.hidden = true;
  const levels = ViewsURL.levels;
  const pixels = Frames.pixels;
  const isCN = (qs.get("lang") || navigator.language)
    .toLowerCase()
    .startsWith("zh");
  const {
    idx: initial,
    state,
    invalid,
  } = ViewsURL.read(studyRoute ? new URLSearchParams() : qs, config);
  const peakOptions = ViewsURL.peak(
    location.hash === "#peak" ? qs : new URLSearchParams(),
  );
  $("view-alert").hidden = !(invalid || peakOptions.invalid);
  $("dismiss-alert").onclick = () => {
    $("view-alert").hidden = true;
  };
  let cn = isCN;
  const tr = (en, zh) => (cn ? zh : en);
  const pct = (n) =>
    n > 0 && n < 0.0005
      ? "<0.1%"
      : n < 1 && n > 0.9995
        ? ">99.9%"
        : (Math.min(1, Math.max(n, 0)) * 100).toFixed(1) + "%";
  const mins = (n) => tr("+" + n + " min", "+" + n + " 分钟");
  state.back = 12;
  state.ms = 0;
  const labels = {
    learned: ["Learned", "模型学习"],
    fixed: ["Fixed", "固定"],
    independent: ["Independent", "时刻独立"],
    shared: ["Shared rank", "共用分位"],
  };
  const methods = Object.keys(labels);
  let spellJob = null,
    spellCache = null;
  let selection = initial,
    clip = null,
    observed = null,
    future = null,
    answer = null,
    archiveName = "";
  let generation = 0,
    work = null,
    task = 0,
    worker,
    ready = false,
    doneRate = null;
  let playback = 0,
    loop = "",
    inflight,
    sourceRequest = 0,
    lastError = "";
  const localOnly = qs.get("sample") === "0";
  let manual = localOnly;
  let started = false,
    parsed = false,
    engineFailed = false;
  const rate = (name) =>
    ({ learned: -1, fixed: state.fixed, independent: 0, shared: 1 })[name];
  const status = (s) => {
    $("progress").textContent = s;
    $("peak-status").textContent = s;
  };
  const timeAt = (frame) => {
    if (selection === -1) return "";
    const date = Date.parse(config.cases[selection].first + "Z");
    const value = new Date(date + frame * 300000).toISOString();
    return value
      .slice(0, value.slice(17, 19) === "00" ? 16 : 19)
      .replace("T", " ");
  };
  const put = (select, items, index) => {
    select.replaceChildren(...items.map(([v, s]) => new Option(s, String(v))));
    select.value = String(index);
  };
  function translate() {
    document.documentElement.lang = tr("en", "zh-CN");
    document.title = tr("AnvilTrace · Radar lab", "AnvilTrace · 雷达回放");
    $("language").textContent = tr("中文", "EN");
    $("language").lang = tr("zh-CN", "en");
    $("cancel-detail").setAttribute("aria-label", tr("Close", "关闭"));
    $("detail-canvas").setAttribute(
      "aria-label",
      tr(
        "Enlarged map. Click to move the selected cell.",
        "放大地图，点击移动所选格点。",
      ),
    );
    for (const el of all("[data-zh]")) {
      el.dataset.en ??= el.textContent;
      el.textContent = tr(el.dataset.en, el.dataset.zh);
    }
    for (const id of [
      "cancel-open",
      "cancel-location",
      "cancel-revisit",
      "cancel-duration",
    ])
      $(id).setAttribute("aria-label", tr("Close", "关闭"));
    $("play").setAttribute(
      "aria-label",
      tr("Play or pause forecast", "播放或暂停预测"),
    );
    $("coords").setAttribute("title", tr("Go to cell", "跳转到格点"));
    $("fitted").textContent =
      tr("Use validation rate", "使用验证集保留率") +
      " · " +
      config.retention +
      "%";
    $("horizon").setAttribute(
      "aria-label",
      tr("Forecast lead in scans", "预测步数"),
    );
    $("obs").setAttribute(
      "aria-label",
      tr(
        "Observed radar. Use arrows to select a cell.",
        "观测图，用方向键选择格点。",
      ),
    );
    $("forecast").setAttribute(
      "aria-label",
      tr(
        "Future map. Use arrows to select a cell.",
        "未来图，用方向键选择格点。",
      ),
    );
    $("user-file").setAttribute(
      "aria-label",
      tr("Choose a history", "选择历史帧文件"),
    );
    $("chart").setAttribute(
      "aria-label",
      tr("Point and cumulative probability curves", "瞬时和累计概率曲线"),
    );
    $("bars").setAttribute(
      "aria-label",
      tr("First hit probability at each lead", "各时刻首次越线概率"),
    );
    put(
      $("run"),
      [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12].map((n) => [n, n]),
      state.length,
    );
    put(
      $("level"),
      levels.map((v, i) => [i, "≥ " + v]),
      state.k,
    );
    updateSource();
    if (manual)
      status(tr("Choose a local history above", "请在上方导入历史帧"));
    if (lastError) showError(lastError);
    sync();
    StudyView.draw(cn);
    PeakStudy.draw(cn);
  }
  function tab() {
    const section =
      location.hash === "#peak-study"
        ? config.peakStudyBytes
          ? "peak-study"
          : "study"
        : ["study", "method", "peak"].includes(location.hash.slice(1))
          ? location.hash.slice(1)
          : "lab";
    for (const a of all("[data-tab]")) {
      if (a.dataset.tab === (section === "peak-study" ? "peak" : section))
        a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    }
    for (const page of all("[data-page]"))
      page.hidden = page.dataset.page !== section;
    const issuePage = section === "lab" || section === "peak";
    $("issue-tools").hidden = !issuePage;
    $("peak-csv").hidden = section !== "peak";
    $("peak-share").hidden =
      section !== "peak" || !ViewsURL.available(location.protocol, selection);
    $("save").hidden = section !== "lab";
    $("save").open = false;
    if (parsed && section === "study") StudyView.open();
    if (parsed && section === "peak-study") PeakStudy.open();
    if (section !== "lab") stop();
    if (issuePage && parsed && !started) {
      started = true;
      startWorker();
      if (!manual) loadClip(initial);
      else {
        clear();
        updateSource();
        status(tr("Choose a local history above", "请在上方导入历史帧"));
      }
    }
    if (parsed && section === "peak") PeakView.draw();
    window.scrollTo(0, 0);
  }
  function replayCase(example, x, y) {
    const index = config.cases.findIndex(
      (c) => c.id === example.id && c.origin === example.origin,
    );
    if (index < 0) throw new Error("Missing replay clip");
    Object.assign(state, {
      x,
      y,
      k: 2,
      origin: example.origin,
      mode: "by",
      method: "learned",
      lead: 12,
      back: 12,
      length: 3,
    });
    $("level").value = String(state.k);
    $("run").value = String(state.length);
    if (!started) {
      started = true;
      startWorker();
    }
    loadClip(index);
    location.hash = "lab";
    tab();
    $("archive").focus({ preventScroll: true });
  }
  function updateSource() {
    const records = config.cases.map((c, j) => [j, c.id]);
    if (selection === -1)
      records.push([-1, archiveName || tr("Local history", "本地数据")]);
    put($("archive"), records, selection);
    const origins =
      selection === -1
        ? [[12, tr("Relative time", "相对时间")]]
        : [12, 24, 36].map((v) => [v, timeAt(v)]);
    put($("origin"), origins, state.origin);
    $("origin").disabled = selection === -1;
    $("archive").title = config.cases[selection]?.id ?? archiveName;
    const group = config.cases[selection]?.panel;
    $("selection-note").hidden = !["test", "transfer"].includes(group);
    if (!$("selection-note").hidden) {
      const population =
        group === "test"
          ? tr("Storm test", "风暴测试集")
          : tr("Transfer", "迁移集");
      $("selection-note").textContent =
        population +
        " · " +
        config.cases[selection].id +
        tr(
          " · Chosen retrospectively by the event score difference between two models. See Study for the ranking.",
          " · 根据两个模型的整场误差差值事后选取。评估页可查看排名依据。",
        );
    }
    $("share").hidden = !ViewsURL.available(location.protocol, selection);
    $("peak-share").hidden = $("peak").hidden || $("share").hidden;
    for (const b of all("[data-mode=truth]")) b.disabled = !future;
  }
  function showError(message) {
    if (message === "engine") {
      engineFailed = true;
      if ($("duration").open) $("duration").close();
      ready = false;
      disableExports(true);
      document.body.dataset.ready = "false";
    }
    lastError = engineFailed ? "engine" : message;
    $("error").hidden = false;
    $("reason").textContent =
      lastError === "data"
        ? tr(
            "Could not verify the clip. Retry or open a local file.",
            "无法验证示例数据。可重试或导入本地文件。",
          )
        : tr(
            "Local inference failed. Check SIMD support and reload.",
            "本地推理失败。请检查浏览器 SIMD 支持并重试。",
          );
    $("loader").hidden = true;
    PeakView.reset();
    $("peak-status").textContent = "";
    stop();
  }
  function clearError() {
    if (engineFailed) return;
    lastError = "";
    $("error").hidden = true;
  }
  function clear() {
    PeakView.reset();
    generation++;
    spellCache = null;
    answer = null;
    doneRate = null;
    document.body.dataset.ready = "false";
    $("loader").hidden = engineFailed;
    $("bytes").removeAttribute("value");
    for (const id of ["obs", "forecast"])
      $(id).getContext("2d", { alpha: false }).clearRect(0, 0, 768, 768);
    for (const id of [
      "by-value",
      "at-value",
      "expected",
      "run-value",
      "actual-value",
      "first-detail",
      "none",
    ])
      $(id).textContent = "—";
    for (const id of ["bars", "chart", "variants"]) $(id).replaceChildren();
    $("model-note").textContent = "";
    disableExports(true);
    stop();
  }
  function disableExports(v) {
    for (const item of all(
      "#save button, #play, #replay, #inspect, #counts, #fixed, #fitted",
    ))
      item.disabled = v;
  }
  async function asset(name, signal) {
    const spec = config.files[name];
    const inline = $("asset-" + name).textContent;
    let data;
    if (inline) {
      const binary = atob(inline);
      data = new Uint8Array(binary.length);
      for (let i = 0; i < data.length; i++) data[i] = binary.charCodeAt(i);
    } else {
      const res = await fetch("./" + name, {
        credentials: "omit",
        referrerPolicy: "no-referrer",
        redirect: "error",
        signal,
      });
      if (!res.ok) throw new Error("fetch");
      const reader = res.body.getReader();
      data = new Uint8Array(spec.bytes);
      let pos = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value.length + pos > data.length) {
          await reader.cancel();
          throw new Error("oversize");
        }
        data.set(value, pos);
        pos += value.length;
        if (name === "network.avm" && !manual)
          $("bytes").value = pos / spec.bytes;
      }
      if (pos !== spec.bytes) throw new Error("incomplete");
    }
    if (
      data.length !== spec.bytes ||
      (await Frames.sha256(data)) !== spec.sha256
    )
      throw new Error("digest");
    return data;
  }
  async function loadClip(index) {
    const request = ++sourceRequest;
    if (inflight) inflight.abort();
    inflight = new AbortController();
    const control = inflight;
    manual = false;
    selection = index;
    archiveName = "";
    clip = null;
    future = null;
    observed = null;
    clearError();
    clear();
    updateSource();
    status(tr("Restoring SEVIR scans", "正在读取 SEVIR 扫描"));
    const timer = setTimeout(() => control.abort(), 60000);
    try {
      const meta = config.cases[index];
      const file = await asset(meta.id + ".avz", control.signal);
      const data = await Frames.decompress(file, 98 * pixels);
      if ((await Frames.sha256(data)) !== meta.clip)
        throw new Error("clip digest");
      if (request !== sourceRequest) return;
      clip = data;
      observe();
    } catch (e) {
      if (request === sourceRequest) showError("data");
    } finally {
      clearTimeout(timer);
    }
  }
  function observe() {
    if (!clip || selection === -1) return;
    const first = (state.origin - 12) * 2 * pixels;
    observed = clip.slice(first, first + Frames.length);
    future = Array.from({ length: 12 }, (_, i) => {
      const offset = (state.origin + 1 + i) * 2 * pixels;
      return clip.subarray(offset, offset + pixels);
    });
    prepare();
  }
  function prepare() {
    clear();
    state.back = 12;
    updateSource();
    sync();
    status(
      ready
        ? tr("Running the model", "正在推理")
        : tr("Loading the local model", "正在载入本地模型"),
    );
    compute();
  }
  function compute() {
    if (!ready || work || !observed) return;
    const r = rate(state.method);
    if (answer && r === doneRate) {
      sync();
      return;
    }
    const action = answer ? "rate" : "forecast";
    work = { action, id: generation, job: ++task, rate: r };
    const history = action === "forecast" ? observed.slice() : null;
    worker.postMessage({ ...work, history }, history ? [history.buffer] : []);
    if (answer) disableExports(true);
  }
  function receive(event) {
    const msg = event.data;
    if (spellJob && msg.job === spellJob.job) {
      const { key } = spellJob;
      spellJob = null;
      if (msg.id === generation) {
        if (msg.action !== "duration") {
          showError("engine");
          return;
        }
        spellCache = { key, maps: msg.maps };
      }
      showDuration();
      return;
    }
    if (msg.action === "ready") {
      ready = true;
      compute();
      return;
    }
    if (msg.action === "error" && msg.job === undefined) {
      showError("engine");
      return;
    }
    if (!work || msg.job !== work.job) return;
    const job = work;
    work = null;
    if (msg.id === generation) {
      if (msg.action === "error") {
        showError("engine");
        return;
      }
      if (msg.action === "forecast") {
        answer = msg.result;
        state.ms = msg.ms;
      } else if (msg.action === "rate" && answer) answer.cdf = msg.cdf;
      doneRate = job.rate;
      if (doneRate === rate(state.method)) {
        $("loader").hidden = true;
        document.body.dataset.ready = "true";
        disableExports(false);
        sync();
        return;
      }
    }
    compute();
  }
  async function startWorker() {
    const control = new AbortController();
    const timer = setTimeout(() => control.abort(), 90000);
    try {
      const [wasm, weights] = await Promise.all(
        ["engine.wasm", "network.avm"].map((n) => asset(n, control.signal)),
      );
      const src = new Blob([$("worker-src").textContent], {
        type: "text/javascript",
      });
      const url = URL.createObjectURL(src);
      worker = new Worker(url);
      worker.onmessage = (e) => {
        if (e.data.action === "ready") URL.revokeObjectURL(url);
        receive(e);
      };
      worker.onerror = () => {
        URL.revokeObjectURL(url);
        showError("engine");
      };
      worker.postMessage({ action: "init", wasm, weights }, [
        wasm.buffer,
        weights.buffer,
      ]);
    } catch {
      showError("engine");
    } finally {
      clearTimeout(timer);
    }
  }

  function series() {
    const cell = state.y * 96 + state.x;
    const point = Array.from(
      { length: 12 },
      (_, t) => answer.point[(6 * t + state.k) * pixels + cell],
    );
    const keep = Array.from(
      { length: 11 },
      (_, t) => answer.keep[t * pixels + cell],
    );
    const curves = Object.fromEntries(
      methods.map((key) => [
        key,
        RankLaw.curve(point, keep, rate(key), state.length),
      ]),
    );
    const hits = future ? future.map((f) => f[cell] >= levels[state.k]) : null;
    return { cell, point, keep, curves, hits, ...curves[state.method] };
  }
  function field() {
    if (state.mode === "truth" && future) return future[state.lead - 1];
    const base = ((state.lead - 1) * 6 + state.k) * pixels;
    return (state.mode === "at" ? answer.point : answer.cdf).subarray(
      base,
      base + pixels,
    );
  }
  function past() {
    const offset = 2 * state.back * pixels;
    return observed.subarray(offset, offset + pixels);
  }
  function mapTitle() {
    const t = state.lead * 5;
    if (state.mode === "truth")
      return tr("Actual +" + t + " min", "实测 +" + t + " 分钟");
    return state.mode === "by"
      ? tr("By +" + t + " min", t + " 分钟内越线")
      : tr("At +" + t + " min", "第 " + t + " 分钟越线");
  }
  function stamp() {
    if (selection === -1)
      return state.back === 12
        ? tr("Now", "当前")
        : "−" + 5 * (12 - state.back) + " min";
    return timeAt(state.origin + state.back - 12).slice(11);
  }
  function drawHistory() {
    $("past-stamp").textContent = stamp();
    if (observed) Views.map($("obs"), past(), state.x, state.y, true);
  }
  function sync() {
    const duration = state.lead * 5;
    $("minutes").textContent = mins(duration);
    $("level").value = String(state.k);
    $("run").value = String(state.length);
    $("rate-label").textContent = Math.round(state.fixed * 100) + "%";
    $("fixed").value = Math.round(state.fixed * 100);
    $("horizon").value = state.lead;
    $("horizon").setAttribute("aria-valuetext", mins(duration));
    $("coords").textContent = state.x + ", " + state.y;
    $("map-name").textContent = mapTitle();
    $("by-label").textContent = tr(
      "By +" + duration + " min",
      duration + " 分钟内",
    );
    $("at-label").textContent = tr(
      "At +" + duration + " min",
      "第 " + duration + " 分钟",
    );
    $("play-label").textContent =
      loop === "history" ? tr("Pause", "暂停") : tr("Replay", "回放");
    $("actual-label").textContent = tr("First observed hit", "实测首次越线");
    $("forecast-unit").textContent = state.mode === "truth" ? "VIL" : "P";
    for (const b of all("[data-mode]"))
      b.setAttribute("aria-pressed", String(b.dataset.mode === state.mode));
    for (const b of all("#leads button[data-lead]")) {
      const m = Number(b.dataset.lead);
      b.setAttribute("aria-label", mins(m * 5));
      b.classList.toggle("selected", m === state.lead);
      b.setAttribute("aria-pressed", String(m === state.lead));
    }
    Views.legend($("scan-ramp"), $("scan-ticks"), true);
    Views.legend(
      $("forecast-ramp"),
      $("forecast-ticks"),
      state.mode === "truth",
    );
    drawHistory();
    PeakView.draw();
    if (!answer || doneRate !== rate(state.method)) return;
    const s = series();
    const j = state.lead - 1;
    const event = s.hits ? s.hits.indexOf(true) : -1;
    $("by-value").textContent = pct(s.cdf[j]);
    $("at-value").textContent = pct(s.point[j]);
    $("none").textContent =
      tr("No hit by +60  ", "一小时未越线  ") + pct(s.none);
    $("actual-value").textContent = s.hits
      ? event >= 0
        ? mins((event + 1) * 5)
        : tr("None in 60 min", "60 分钟内未越线")
      : tr("Unknown", "未知");
    $("first-detail").textContent =
      tr(
        "First hit at +" + duration + " min   ",
        "第 " + duration + " 分钟首次越线  ",
      ) + pct(s.first[j]);
    $("run-value").textContent = pct(s.run.at(-1));
    $("expected").textContent = s.expected.toFixed(2) + " / 12";
    $("run-value").title = tr(
      "Chance of a run of " + state.length + " hits in the next hour",
      "未来一小时连续 " + state.length + " 帧越线概率",
    );
    Views.map($("forecast"), field(), state.x, state.y, state.mode === "truth");
    Views.curves($("chart"), s.point, s.cdf, j);
    Views.bars($("bars"), s.first, j);
    for (const key of methods) {
      let b = $("variant-" + key);
      if (!b) {
        b = document.createElement("button");
        b.id = "variant-" + key;
        b.dataset.variant = key;
        b.append(
          document.createElement("span"),
          document.createElement("b"),
          document.createElement("i"),
        );
        $("variants").append(b);
      }
      const value = s.curves[key].cdf.at(-1);
      b.setAttribute("aria-pressed", String(key === state.method));
      b.firstChild.textContent =
        tr(...labels[key]) +
        (key === "fixed" ? " " + Math.round(100 * state.fixed) + "%" : "");
      b.children[1].textContent = pct(value);
      b.lastChild.style.setProperty("--width", String(100 * value));
    }
    const method = tr(...labels[state.method]);
    const current = observed[24 * pixels + s.cell];
    const selected = tr(
      "Current VIL " + current + " · " + method + " · ",
      "当前 VIL " + current + " · " + method + " · ",
    );
    const detail =
      state.method === "learned"
        ? tr("Mean retention ", "平均保留率 ") +
          pct(s.keep.reduce((a, b) => a + b) / 11)
        : tr("Retention ", "保留率 ") + pct(rate(state.method));
    $("model-note").textContent =
      selected +
      detail +
      " · " +
      tr("Local inference ", "本地推理 ") +
      state.ms.toFixed(0) +
      " ms · WebAssembly SIMD";
    document.body.dataset.method = state.method;
    document.body.dataset.event =
      selection === -1 ? "local" : config.cases[selection].id;
    document.body.dataset.origin = String(state.origin);
    document.body.dataset.lead = String(state.lead);
    showDetail();
    showDuration();
  }
  function selectRate(name) {
    if (!answer) return;
    stop();
    state.method = name;
    document.body.dataset.ready = "false";
    if (doneRate === rate(name)) {
      document.body.dataset.ready = "true";
      disableExports(false);
    }
    compute();
  }
  function setLead(lead) {
    state.lead = lead;
    sync();
  }
  function stop() {
    clearInterval(playback);
    playback = 0;
    loop = "";
    state.back = 12;
    $("play").querySelector("use").setAttribute("href", "#i-play");
    $("replay").querySelector("use").setAttribute("href", "#i-play");
    $("play-label").textContent = tr("Replay", "回放");
    drawHistory();
  }
  function play(kind) {
    if (!answer) return;
    const old = loop;
    stop();
    if (old === kind) return;
    loop = kind;
    if (kind === "history") {
      $("replay").querySelector("use").setAttribute("href", "#i-stop");
      $("play-label").textContent = tr("Pause", "暂停");
      state.back = 0;
      drawHistory();
      playback = setInterval(() => {
        if (state.back === 12) stop();
        else {
          state.back++;
          drawHistory();
        }
      }, 350);
    } else {
      $("play").querySelector("use").setAttribute("href", "#i-stop");
      if (state.lead === 12) setLead(1);
      playback = setInterval(() => {
        if (state.lead === 12) stop();
        else setLead(state.lead + 1);
      }, 590);
    }
  }
  function cell(x, y) {
    state.x = Math.min(95, Math.max(0, x));
    state.y = Math.min(95, Math.max(0, y));
    sync();
  }
  function save(filename, data, type = "application/octet-stream") {
    const a = document.createElement("a");
    const url = URL.createObjectURL(
      data instanceof Blob ? data : new Blob([data], { type }),
    );
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }
  function prefix() {
    const source = selection === -1 ? "local" : config.cases[selection].id;
    return "anviltrace-" + source + "-" + state.origin;
  }
  function showLink(url, study = false, peak = false) {
    $("view-link").value = url;
    $("copy-status").textContent = "";
    $("revisit-lab").hidden = study || peak;
    $("revisit-peak").hidden = !peak;
    $("revisit-study").hidden = !study;
    $("revisit").showModal();
    $("view-link").focus();
    $("view-link").select();
  }
  function download(kind) {
    $("save").open = false;
    if (!answer || doneRate !== rate(state.method)) return;
    stop();
    const id = prefix();
    if (kind === "share") {
      showLink(ViewsURL.link(location, config, selection, state, cn));
      return;
    }
    if (kind === "historyFile") {
      save(id + ".avh", observed);
      return;
    }
    const scenario =
      state.method +
      (state.method === "fixed" ? "-" + Math.round(state.fixed * 100) : "");
    if (kind === "grid") {
      save(id + "-" + scenario + ".npy", Frames.maps(answer.point, answer.cdf));
      return;
    }
    const s = series();
    const name =
      id +
      "-" +
      state.x +
      "-" +
      state.y +
      "-" +
      levels[state.k] +
      "-" +
      scenario;
    if (kind === "csv") {
      const rows = [
        [
          "x",
          "y",
          "level",
          "method",
          "lead_min",
          "at",
          "by",
          "first",
          "no_hit_60",
          "retention_from_previous",
          "run_length",
          "run_by",
          "observed_hit",
          "model_sha256",
        ],
      ];
      for (let i = 0; i < 12; i++) {
        const r =
          state.method === "learned" ? s.keep[i - 1] : rate(state.method);
        rows.push([
          state.x,
          state.y,
          levels[state.k],
          scenario,
          (i + 1) * 5,
          s.point[i],
          s.cdf[i],
          s.first[i],
          s.none,
          i ? r : "",
          state.length,
          s.run[i],
          s.hits ? Number(s.hits[i]) : "",
          config.model,
        ]);
      }
      save(
        name + ".csv",
        rows.map((row) => row.join(",")).join("\n") + "\n",
        "text/csv;charset=utf-8",
      );
    } else if (kind === "image") {
      const canvas = document.createElement("canvas");
      canvas.width = 1632;
      canvas.height = 1034;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#102432";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#f4fafa";
      ctx.font = "600 27px sans-serif";
      ctx.fillText(
        "AnvilTrace    /    " +
          (selection === -1
            ? tr("Local history", "本地历史帧")
            : "SEVIR   " +
              config.cases[selection].id +
              "   " +
              timeAt(state.origin) +
              " UTC"),
        36,
        52,
      );
      ctx.font = "23px sans-serif";
      ctx.fillText(tr("Observed VIL", "实测 VIL"), 32, 106);
      ctx.fillText(
        mapTitle() +
          "   ·   VIL ≥ " +
          levels[state.k] +
          "   ·   " +
          tr(...labels[state.method]),
        832,
        106,
      );
      ctx.drawImage($("obs"), 32, 126);
      ctx.drawImage($("forecast"), 832, 126);
      const x =
        "(" +
        state.x +
        ", " +
        state.y +
        ")    VIL " +
        observed[24 * pixels + s.cell];
      ctx.fillText(x, 32, 945);
      const j = state.lead - 1;
      const label =
        state.mode === "truth"
          ? "VIL " + future[j][s.cell]
          : pct(state.mode === "at" ? s.point[j] : s.cdf[j]);
      ctx.fillText(label + "    +" + state.lead * 5 + " min", 832, 945);
      ctx.fillStyle = "#b0c5cf";
      ctx.font = "20px sans-serif";
      ctx.fillText(
        (selection === -1
          ? ""
          : "SEVIR · Veillette, Samsi & Mattioli (2020)    /    ") +
          tr("Historical research only", "仅供历史研究"),
        32,
        1000,
      );
      canvas.toBlob((blob) => {
        if (blob)
          save(name + "-" + state.mode + "-" + (j + 1) * 5 + "min.png", blob);
      });
    }
  }

  async function fileChange() {
    const file = $("user-file").files[0];
    if (!file) return;
    const index = ++fileToken;
    $("file-error").textContent = "";
    try {
      if (file.size > Frames.maxBytes) throw new Error("size");
      const raw = new Uint8Array(await file.arrayBuffer());
      const data = Frames.read(raw, file.name.toLowerCase().split(".").at(-1));
      if (index !== fileToken || !$("open").open) return;
      sourceRequest++;
      if (inflight) inflight.abort();
      selection = -1;
      archiveName = file.name;
      clip = null;
      future = null;
      manual = false;
      observed = data;
      state.origin = 12;
      if (state.mode === "truth") state.mode = "by";
      clearError();
      $("open").close();
      prepare();
    } catch (e) {
      const errors = {
        size: [
          "Wrong size. The file must contain exactly 13 scans.",
          "文件大小有误，只能导入恰好 13 帧数据。",
        ],
        values: [
          "Missing values or invalid peak and mean pairs.",
          "数据缺失，或存在均值高于峰值的格点。",
        ],
        format: [
          "Use AVH or a standard NumPy uint8 history.",
          "请使用 AVH 或标准 NumPy uint8 历史帧。",
        ],
      };
      if (index === fileToken)
        $("file-error").textContent = tr(
          ...(errors[e.message] || errors.format),
        );
    } finally {
      $("user-file").value = "";
    }
  }
  let detailMode = "path";
  function showDuration() {
    const popup = $("duration");
    if (!popup.open || !answer) return;
    const r = rate(state.method);
    const key = [generation, state.k, state.length, r].join("/");
    if (doneRate !== r || spellCache?.key !== key) {
      SpellView.pending();
      if (doneRate === r && !spellJob && !work) {
        spellJob = { key, job: ++task };
        worker.postMessage({
          action: "duration",
          id: generation,
          job: spellJob.job,
          level: state.k,
          length: state.length,
          rate: r,
        });
      }
      return;
    }
    const source =
      selection < 0
        ? tr("Local history", "本地历史帧")
        : config.cases[selection].id + " · " + timeAt(state.origin) + " UTC";
    SpellView.draw({
      state,
      s: series(),
      rate: r,
      maps: spellCache.maps,
      pct,
      tr,
      mins,
      source,
    });
  }
  $("counts").onclick = () => {
    if (!answer || work) return;
    stop();
    put(
      $("duration-level"),
      levels.map((v, i) => [i, "≥ " + v]),
      state.k,
    );
    put(
      $("duration-length"),
      Array.from({ length: 12 }, (_, i) => [i + 1, i + 1]),
      state.length,
    );
    put(
      $("duration-method"),
      methods.map((m) => [
        m,
        tr(...labels[m]) +
          (m === "fixed" ? " " + Math.round(state.fixed * 100) + "%" : ""),
      ]),
      state.method,
    );
    $("duration").showModal();
    showDuration();
  };
  $("cancel-duration").onclick = () => $("duration").close();
  $("duration-level").onchange = () => {
    state.k = Number($("duration-level").value);
    sync();
  };
  $("duration-length").onchange = () => {
    state.length = Number($("duration-length").value);
    sync();
  };
  $("duration-method").onchange = () => {
    SpellView.pending();
    selectRate($("duration-method").value);
  };
  $("duration-lead").oninput = () => setLead(Number($("duration-lead").value));
  $("duration-csv").onclick = () => {
    if ($("duration").dataset.ready !== "true") return;
    const threshold = levels[state.k];
    const data = SpellView.csv({
      state,
      s: series(),
      rate: rate(state.method),
      threshold,
      model: config.model,
    });
    save(
      [
        prefix(),
        "hits",
        state.x,
        state.y,
        threshold,
        state.length,
        state.method,
      ].join("-") + ".csv",
      data,
      "text/csv;charset=utf-8",
    );
  };
  function showDetail() {
    if (!$("detail").open || !answer) return;
    const { x, y, k, lead } = state,
      now = observed.subarray(24 * pixels, 25 * pixels);
    const d = Trace.query(answer, now, x, y, k, levels[k], lead - 1);
    const c = $("detail-canvas"),
      base = ((lead - 1) * 6 + k) * pixels;
    const actual = detailMode === "actual" && future;
    const raw = detailMode === "path" || !!actual;
    const field =
      detailMode === "path"
        ? now
        : actual
          ? future[lead - 1]
          : (detailMode === "at" ? answer.point : answer.cdf).subarray(
              base,
              base + pixels,
            );
    Views.map(c, field, x, y, raw);
    if (detailMode === "path") Trace.overlay(c, d, x, y, lead - 1);
    Views.legend($("detail-ramp"), $("detail-ticks"), raw);
    $("detail-unit").textContent = raw ? "VIL" : "P";
    $("detail-cell").textContent = tr("Cell ", "格点 ") + x + ", " + y;
    $("detail-cut").textContent = "VIL ≥ " + levels[k];
    $("detail-lead").value = lead;
    $("detail-time").textContent = mins(5 * lead);
    $("detail-result").textContent = pct(d.total);
    const labels = [tr("Local", "本地生成"), "4 km", "12 km", "28 km"];
    $("terms").replaceChildren(
      ...labels.map((name, i) => {
        const row = document.createElement("div");
        row.className = "mix-row";
        row.style.setProperty(
          "--fraction",
          String(d.total ? Math.min(1, d.terms[i] / d.total) : 0),
        );
        for (const s of [name, pct(d.weights[i]), pct(d.terms[i])]) {
          const el = document.createElement("span");
          el.textContent = s;
          row.append(el);
        }
        return row;
      }),
    );
    const pos = "(" + d.u.toFixed(2) + ", " + d.v.toFixed(2) + ")";
    $("detail-position").textContent =
      tr("Source ", "取样中心 ") +
      pos +
      " · " +
      (d.valid > 0
        ? tr("In frame ", "图内比例 ") + pct(d.valid)
        : tr("Out of frame", "图外"));
    for (const b of all("[data-detail]")) {
      b.disabled = b.dataset.detail === "actual" && !future;
      b.setAttribute("aria-pressed", String(b.dataset.detail === detailMode));
    }
  }
  $("inspect").onclick = () => {
    if (!answer) return;
    stop();
    detailMode = "path";
    $("detail").showModal();
    showDetail();
  };
  $("cancel-detail").onclick = () => $("detail").close();
  $("detail-lead").oninput = () => setLead(Number($("detail-lead").value));
  for (const b of all("[data-detail]"))
    b.onclick = () => {
      detailMode = b.dataset.detail;
      showDetail();
    };
  let fileToken = 0;
  $("language").onclick = () => {
    cn = !cn;
    translate();
    if (location.protocol !== "file:") {
      const url = new URL(location.href);
      url.searchParams.set("lang", tr("en", "zh"));
      history.replaceState(null, "", url);
    }
  };
  $("archive").onchange = () => {
    const val = Number($("archive").value);
    if (val >= 0) {
      state.origin = config.cases[val].origin ?? 12;
      loadClip(val);
    }
  };
  $("origin").onchange = () => {
    state.origin = Number($("origin").value);
    observe();
  };
  $("level").onchange = () => {
    state.k = Number($("level").value);
    sync();
  };
  $("run").onchange = () => {
    state.length = Number($("run").value);
    sync();
  };
  $("horizon").oninput = () => {
    stop();
    setLead(Number($("horizon").value));
  };
  $("fitted").onclick = () => {
    state.fixed = config.retention / 100;
    selectRate("fixed");
  };
  $("fixed").oninput = () => {
    state.fixed = Number($("fixed").value) / 100;
    $("rate-label").textContent = Math.round(100 * state.fixed) + "%";
    selectRate("fixed");
  };
  $("retry").onclick = () => {
    if (lastError === "data" && selection >= 0) loadClip(selection);
    else location.reload();
  };
  $("play").onclick = () => play("forecast");
  $("replay").onclick = () => play("history");
  $("center").onclick = () => cell(48, 48);
  $("variants").onclick = (event) => {
    const button = event.target.closest("[data-variant]");
    if (button) selectRate(button.dataset.variant);
  };
  for (const b of all("[data-mode]")) {
    b.onclick = () => {
      state.mode = b.dataset.mode;
      sync();
    };
  }
  for (let j = 1; j <= 12; j++) {
    const b = document.createElement("button");
    b.dataset.lead = j;
    b.textContent = 5 * j;
    b.onclick = () => {
      stop();
      setLead(j);
    };
    $("leads").append(b);
  }
  for (const plot of [$("chart"), $("bars")]) {
    plot.onclick = (ev) => {
      if (answer) {
        stop();
        setLead(Views.atLead(plot, ev));
      }
    };
  }
  for (const canvas of [
    $("obs"),
    $("forecast"),
    $("detail-canvas"),
    $("any-map"),
    $("streak-map"),
    $("peak-map"),
  ]) {
    const choose = (ev) => {
      const r = canvas.getBoundingClientRect();
      cell(
        Math.floor(((ev.clientX - r.left) * 96) / r.width),
        Math.floor(((ev.clientY - r.top) * 96) / r.height),
      );
    };
    canvas.onclick = choose;
    canvas.onpointermove = (ev) => {
      if (ev.buttons === 1 && ev.pointerType === "mouse") choose(ev);
    };
    canvas.onkeydown = (ev) => {
      const delta = {
        ArrowUp: [0, -1],
        ArrowDown: [0, 1],
        ArrowLeft: [-1, 0],
        ArrowRight: [1, 0],
      }[ev.key];
      if (delta) {
        ev.preventDefault();
        const step = ev.shiftKey ? 8 : 1;
        cell(state.x + delta[0] * step, state.y + delta[1] * step);
      }
    };
  }
  $("openFile").onclick = () => {
    stop();
    $("file-error").textContent = "";
    $("open").showModal();
  };
  $("cancel-open").onclick = () => $("open").close();
  $("cancel-revisit").onclick = () => $("revisit").close();
  $("view-link").onclick = () => $("view-link").select();
  $("copy-link").onclick = async () => {
    const box = $("view-link");
    box.focus();
    box.select();
    try {
      await navigator.clipboard.writeText(box.value);
      $("copy-status").textContent = tr("Copied", "已复制");
    } catch {
      $("copy-status").textContent = tr(
        "Copy the selected text.",
        "请复制已选中的文字。",
      );
    }
  };
  $("open").onclose = () => {
    fileToken++;
  };
  $("cancel-location").onclick = () => $("location").close();
  $("coords").onclick = () => {
    $("cx").value = state.x;
    $("cy").value = state.y;
    $("location").showModal();
    $("cx").focus();
  };
  $("cell-form").onsubmit = (e) => {
    e.preventDefault();
    cell(Number($("cx").value), Number($("cy").value));
    $("location").close();
  };
  $("user-file").onchange = fileChange;
  $("sample-download").onclick = async () => {
    try {
      const c = config.cases[0];
      const data = await asset(c.id + ".avz", AbortSignal.timeout(45000));
      const x = (await Frames.decompress(data, 98 * pixels)).slice(
        0,
        Frames.length,
      );
      if ((await Frames.sha256(x)) !== c.history) throw new Error("sample");
      save(c.id + ".avh", x);
    } catch {
      $("file-error").textContent = tr(
        "Sample unavailable.",
        "暂时无法读取示例。",
      );
    }
  };
  for (const item of all("#save button"))
    item.onclick = () => download(item.id);
  document.addEventListener("click", (event) => {
    if (!$("save").contains(event.target)) $("save").open = false;
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      $("save").open = false;
      stop();
    }
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
  });
  window.addEventListener("hashchange", tab);
  window.matchMedia("(max-width: 640px)").addEventListener("change", sync);
  if (localOnly) selection = -1;
  PeakView.setup(
    {
      tr,
      state,
      config,
      cell,
      sync,
      save,
      prefix,
      lead: setLead,
      read: () => ({
        answer,
        observed,
        future,
        selection,
        available: !lastError && doneRate === rate(state.method),
      }),
      source: () => (selection < 0 ? "local" : config.cases[selection].id),
      share: (options) =>
        showLink(
          ViewsURL.peakLink(location, config, selection, state, cn, options),
          false,
          true,
        ),
    },
    peakOptions.state,
  );
  tab();
  translate();
  // Start asynchronous work after the parser has finished the inline script.
  window.addEventListener(
    "DOMContentLoaded",
    () => {
      StudyView.setup(
        asset,
        save,
        config.studyBytes,
        replayCase,
        studyRoute && !peakStudyRoute ? qs : new URLSearchParams(),
        showLink,
      );
      PeakStudy.setup(
        { asset, save, config, share: (url) => showLink(url, true) },
        peakStudyRoute ? qs : new URLSearchParams(),
      );
      parsed = true;
      tab();
    },
    { once: true },
  );
})();
