/* The browser accepts one unambiguous pooled layout. Never evaluate NPY text. */
const Frames = (() => {
  "use strict";
  const pixels = 96 * 96;
  const length = pixels * 26;
  const maxBytes = length + 4096;
  function read(bytes, extension) {
    if (!(bytes instanceof Uint8Array) || bytes.length > maxBytes)
      throw new Error("size");
    let x;
    if (extension === "avh") x = bytes;
    else if (extension === "npy") {
      const magic = [147, 78, 85, 77, 80, 89];
      if (
        bytes.length < 12 ||
        !magic.every((v, j) => bytes[j] === v) ||
        bytes[7] !== 0 ||
        ![1, 2].includes(bytes[6])
      )
        throw new Error("format");
      const header = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
      const start = bytes[6] === 1 ? 10 : 12;
      const n =
        start === 10 ? header.getUint16(8, true) : header.getUint32(8, true);
      if (
        start + n + length !== bytes.length ||
        n < 1 ||
        bytes[start + n - 1] !== 10
      )
        throw new Error("size");
      const text = new TextDecoder("utf-8", { fatal: true }).decode(
        bytes.subarray(start, start + n),
      );
      // NumPy's standard v1/v2 writers sort dictionary keys lexically.
      if (
        !/^\{\s*'descr'\s*:\s*'\|u1'\s*,\s*'fortran_order'\s*:\s*False\s*,\s*'shape'\s*:\s*\(\s*13\s*,\s*2\s*,\s*96\s*,\s*96\s*,?\s*\)\s*,?\s*\}\s*$/.test(
          text,
        )
      )
        throw new Error("format");
      x = bytes.subarray(start + n);
    } else throw new Error("format");
    if (x.length !== length) throw new Error("size");
    for (let i = 0; i < 13; i++)
      for (let j = 0; j < pixels; j++) {
        const idx = i * 2 * pixels + j;
        if (x[idx] === 255 || x[idx] < x[idx + pixels])
          throw new Error("values");
      }
    return x.slice();
  }
  function maps(point, cdf) {
    if (point.length !== 72 * pixels || cdf.length !== point.length)
      throw new Error("shape");
    const info =
      "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 12, 6, 96, 96), }";
    const header = new TextEncoder().encode(info.padEnd(117, " ") + "\n");
    const out = new Uint8Array(128 + point.length * 8);
    out.set([147, 78, 85, 77, 80, 89, 1, 0, 118, 0]);
    out.set(header, 10);
    const data = new DataView(out.buffer);
    let offset = 128;
    for (const x of [point, cdf])
      for (let j = 0; j < x.length; j++, offset += 4)
        data.setFloat32(offset, x[j], true);
    return out;
  }
  async function decompress(bytes, target) {
    const stream = new Blob([bytes])
      .stream()
      .pipeThrough(new DecompressionStream("gzip"));
    const out = new Uint8Array(target);
    let pos = 0;
    const reader = stream.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (pos + value.length > target) {
        await reader.cancel();
        throw new Error("clip length");
      }
      out.set(value, pos);
      pos += value.length;
    }
    if (pos !== target) throw new Error("clip length");
    return out;
  }
  async function sha256(bytes) {
    const raw = await crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(raw), (v) =>
      v.toString(16).padStart(2, "0"),
    ).join("");
  }
  return Object.freeze({
    read,
    maps,
    sha256,
    decompress,
    pixels,
    length,
    maxBytes,
  });
})();
if (typeof module !== "undefined" && module.exports) module.exports = Frames;
