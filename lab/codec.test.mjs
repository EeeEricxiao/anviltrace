import assert from "node:assert/strict";
import frames from "./codec.js";

function npy(shape, bytes, fortran = false, version = 1, descr = "|u1") {
  const offset = version === 1 ? 10 : 12;
  const header =
    '{"descr": "' +
    descr +
    '", "fortran_order": ' +
    (fortran ? "True" : "False") +
    ', "shape": (' +
    shape +
    "), }";
  const packet = new Uint8Array(128 + bytes.length + 9).subarray(9);
  packet.set([147, 78, 85, 77, 80, 89, version, 0, 128 - offset, 0]);
  const body = header.replaceAll('"', "'").padEnd(127 - offset) + "\n";
  packet.set(new TextEncoder().encode(body), offset);
  packet.set(bytes, 128);
  return packet;
}

// Use a closed-form spatial pattern. Build the raw data in both traversal
// orders and a separate cell-major answer with explicit half-up rounding.
const n = 96 * 96,
  side = 384,
  total = 13 * side * side;
const pooled = new Uint8Array(frames.length);
for (const fortran of [false, true]) {
  const native = new Uint8Array(total);
  const stored = new Uint8Array(frames.length);
  for (let t = 0; t < 13; t++)
    for (let j = 0; j < n; j++) {
      const y = Math.floor(j / 96),
        x = j % 96;
      const floor = (31 * t + 7 * y + 3 * x) % 239;
      const index = 2 * t * n + j;
      pooled[index] = floor + 15;
      pooled[index + n] = floor + 8;
      for (let c = 0; c < 2; c++) {
        const i = fortran ? t + 13 * (c + 2 * (y + 96 * x)) : index + c * n;
        stored[i] = pooled[index + c * n];
      }
      for (let k = 0; k < 16; k++) {
        const a = y * 4 + Math.floor(k / 4),
          b = x * 4 + (k % 4);
        const i = fortran ? t + 13 * (a + side * b) : (t * side + a) * side + b;
        native[i] = floor + k;
      }
    }
  for (const version of [1, 2]) {
    assert.deepEqual(
      frames.read(npy("13, 384, 384", native, fortran, version), "npy"),
      pooled,
    );
    assert.deepEqual(
      frames.read(npy("13, 2, 96, 96", stored, fortran, version), "npy"),
      pooled,
    );
  }
  native[total - 1] = 255;
  assert.throws(
    () => frames.read(npy("13,384,384", native, fortran), "npy"),
    /values/,
  );
}
for (const raw of [
  npy("13, 384, 384", pooled),
  npy("13,2,96,96", pooled.subarray(1)),
  npy("13, 96, 96, 2", pooled),
  npy("13,2,96,96", pooled, false, 3),
  npy("13,2,96,96", pooled, false, 2, "<f4"),
  npy("13,2,96,96", pooled, false, 1, "|O"),
  npy("13,2,96,96", new Uint8Array(frames.length + 1)),
  new Uint8Array(frames.maxBytes + 1),
])
  assert.throws(() => frames.read(raw, "npy"));
const altered = npy("13,2,96,96", pooled, false, 2);
altered[11] = 1;
assert.throws(() => frames.read(altered, "npy"));
const before = frames.read(pooled, "avh");
pooled.fill(255);
assert.notEqual(before[0], 255);
console.log(
  "Native and pooled frames agree for NPY v1/v2, C and Fortran order.",
);
