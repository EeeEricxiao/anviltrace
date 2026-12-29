/* Accept two fixed uint8 shapes. Never evaluate NPY text. */
const Frames = (() => {
  "use strict";
  const pixels = 96 * 96;
  const length = pixels * 26;
  const nativeBytes = 13 * 384 * 384;
  const maxBytes = nativeBytes + 4096;

  function reduce(raw, fortran) {
    const out = new Uint8Array(length);
    // Accumulate the native pixels directly. No full-size float copy.
    const dt = fortran ? 1 : 384 * 384;
    const dy = fortran ? 13 : 384;
    const dx = fortran ? 13 * 384 : 1;
    for (let t = 0; t < 13; t++)
      for (let y = 0; y < 96; y++)
        for (let x = 0; x < 96; x++) {
          const i = 2 * t * pixels + y * 96 + x;
          const start = t * dt + 4 * (y * dy + x * dx);
          let sum = 0,
            peak = 0;
          for (let a = 0; a < 4; a++)
            for (let b = 0; b < 4; b++) {
              const value = raw[start + a * dy + b * dx];
              peak = Math.max(peak, value);
              sum += value;
            }
          if (peak === 255) throw new Error("values");
          out[i] = peak;
          out[i + pixels] = (sum + 8) >> 4;
        }
    return out;
  }

  function read(bytes, extension) {
    if (!(bytes instanceof Uint8Array) || bytes.length > maxBytes)
      throw new Error("size");
    let x = bytes;
    let fortran = false;
    if (extension === "npy") {
      const magic = [147, 78, 85, 77, 80, 89];
      if (
        bytes.length < 12 ||
        !magic.every((v, j) => bytes[j] === v) ||
        bytes[7] !== 0 ||
        ![1, 2].includes(bytes[6])
      )
        throw new Error("format");
      const header = new DataView(
        bytes.buffer,
        bytes.byteOffset,
        bytes.byteLength,
      );
      const start = bytes[6] === 1 ? 10 : 12;
      const n =
        start === 10 ? header.getUint16(8, true) : header.getUint32(8, true);
      if (
        n < 1 ||
        start + n > 4096 ||
        start + n >= bytes.length ||
        bytes[start + n - 1] !== 10
      )
        throw new Error("size");
      const text = new TextDecoder("utf-8", { fatal: true }).decode(
        bytes.subarray(start, start + n),
      );
      // Both storage orders produced by NumPy's v1/v2 array writer.
      const match =
        /^\{\s*'descr'\s*:\s*'\|u1'\s*,\s*'fortran_order'\s*:\s*(True|False)\s*,\s*'shape'\s*:\s*\(\s*13\s*,\s*(384\s*,\s*384|2\s*,\s*96\s*,\s*96)\s*,?\s*\)\s*,?\s*\}\s*$/.exec(
          text,
        );
      if (!match) throw new Error("format");
      fortran = match[1] === "True";
      x = bytes.subarray(start + n);
      if (match[2].startsWith("384")) {
        if (x.length !== nativeBytes) throw new Error("size");
        return reduce(x, fortran);
      }
    } else if (extension !== "avh") throw new Error("format");
    if (x.length !== length) throw new Error("size");
    const out = new Uint8Array(length);
    if (fortran) {
      for (let t = 0; t < 13; t++)
        for (let c = 0; c < 2; c++)
          for (let y = 0; y < 96; y++)
            for (let col = 0; col < 96; col++)
              out[(2 * t + c) * pixels + y * 96 + col] =
                x[t + 13 * (c + 2 * (y + 96 * col))];
    } else out.set(x);
    for (let i = 0; i < 13; i++)
      for (let j = 0; j < pixels; j++) {
        const idx = i * 2 * pixels + j;
        if (out[idx] === 255 || out[idx] < out[idx + pixels])
          throw new Error("values");
      }
    return out;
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
