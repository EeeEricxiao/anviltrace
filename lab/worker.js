"use strict";
// The worker receives no future scans, case labels, or coordinates.
let engine;
let generation = -1;
self.onmessage = async function (event) {
  const { action, id, job, wasm, weights, history, rate } = event.data;
  try {
    if (action === "init") {
      engine = await AnvilEngine.create(wasm, weights);
      self.postMessage({ action: "ready", memory: engine.memoryBytes });
    } else if (action === "forecast") {
      const start = performance.now();
      const result = engine.predict(history);
      if (rate !== -1) result.cdf = engine.arrivals(rate);
      const ms = performance.now() - start;
      generation = id;
      self.postMessage(
        { action, id, job, result, ms },
        Object.values(result).map((v) => v.buffer),
      );
    } else if (action === "duration" && id === generation) {
      const { level, length } = event.data;
      const maps = engine.duration(level, length, rate);
      self.postMessage({ action, id, job, level, length, rate, maps }, [
        maps.buffer,
      ]);
    } else if (action === "rate" && id === generation) {
      const cdf = engine.arrivals(rate);
      self.postMessage({ action, id, job, cdf }, [cdf.buffer]);
    } else throw new Error("Stale computation");
  } catch (e) {
    self.postMessage({
      action: "error",
      id,
      job,
      message: String(e.message || e),
    });
  }
};
