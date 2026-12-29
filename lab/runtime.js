/* Shared by the dedicated worker and the Node parity test. */
const AnvilEngine = (() => {
  "use strict";
  const pixels = 96 * 96;
  const dimensions = Object.freeze({
    point: 72,
    cdf: 72,
    keep: 11,
    offset: 24,
    blend: 48,
  });
  function view(bytes, length, label) {
    if (!(bytes instanceof Uint8Array) || bytes.byteLength !== length)
      throw new Error("Invalid " + label + " size");
    return bytes;
  }
  function history(bytes) {
    view(bytes, 26 * pixels, "history");
    for (let t = 0; t < 13; t++) {
      const base = t * 2 * pixels;
      for (let j = base; j < base + pixels; j++) {
        if (bytes[j] === 255 || bytes[j + pixels] > bytes[j])
          throw new Error("Invalid VIL history");
      }
    }
    return bytes;
  }
  async function create(wasm, weights) {
    const module = await WebAssembly.compile(wasm);
    if (WebAssembly.Module.imports(module).length)
      throw new Error("Unexpected imports");
    const z = (await WebAssembly.instantiate(module, {})).exports;
    const memory = new Uint8Array(z.memory.buffer);
    if (z.network_size() !== 2846736 || memory.length > 32 * 1024 * 1024)
      throw new Error("Unexpected engine layout");
    memory.set(view(weights, z.network_size(), "network"), z.network());
    const read = (key) =>
      new Float32Array(
        z.memory.buffer,
        z[key](),
        dimensions[key] * pixels,
      ).slice();
    let valid = false;
    function predict(bytes) {
      valid = false;
      memory.set(history(bytes), z.input());
      const result = z.predict();
      if (result !== 1)
        throw new Error("Rejected model or data (" + result + ")");
      valid = true;
      return Object.fromEntries(
        Object.keys(dimensions).map((key) => [key, read(key)]),
      );
    }
    function arrivals(rate = -1) {
      if (
        !valid ||
        !Number.isFinite(rate) ||
        !(rate === -1 || (rate >= 0 && rate <= 1))
      )
        throw new Error("Invalid retention query");
      if (z.arrivals(rate) !== 1)
        throw new Error("Arrival recomputation failed");
      return read("cdf");
    }
    function duration(level, length, rate = -1) {
      if (
        !valid ||
        !Number.isInteger(level) ||
        level < 0 ||
        level >= 6 ||
        !Number.isInteger(length) ||
        length < 1 ||
        length > 12 ||
        !Number.isFinite(rate) ||
        !(rate === -1 || (rate >= 0 && rate <= 1)) ||
        z.duration(level, length, rate) !== 1
      )
        throw new Error("Invalid duration query");
      return new Float32Array(z.memory.buffer, z.spells(), 24 * pixels).slice();
    }
    return Object.freeze({
      predict,
      arrivals,
      duration,
      memoryBytes: memory.length,
    });
  }
  return Object.freeze({ create, history, dimensions });
})();
if (typeof module !== "undefined" && module.exports)
  module.exports = AnvilEngine;
