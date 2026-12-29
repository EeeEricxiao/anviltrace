/* AnvilTrace, single-observation inference for WebAssembly SIMD128.
 *
 * All buffers have fixed extents. The only external inputs are 13 pairs of
 * 96 x 96 byte maps and the exact AVM1 array exported by lab/export.py.
 * The network layout is fixed. Interpolating a bank entry checks its bounds.
 */
#include <stdint.h>
#include <wasm_simd128.h>

#define API(name) __attribute__((export_name(name)))
#define ALIGN __attribute__((aligned(16)))
enum {
    SIDE = 96,
    N = SIDE * SIDE,
    T = 12,
    K = 6,
    FLOATS = 711672,
    HEADER = 48,
    INPUT = 26 * N,
    HEAD = 152,
    CLASSES = K + 1,
    SCALES = 3
};
static const uint8_t thresholds[K] = {16, 74, 133, 160, 181, 219};

typedef struct {
    uint8_t header[HEADER];
    float data[FLOATS];
} Weights;
static Weights ALIGN network;
static uint8_t ALIGN history[INPUT];
static float ALIGN skip1[N * 24], skip2[N / 4 * 40], skip3[N / 16 * 64], low[N / 64 * 96];
static float ALIGN work[N * 64], pad[(SIDE + 2) * (SIDE + 2) * 64];
static float ALIGN logits[N * HEAD];
static float ALIGN bank[N * SCALES * CLASSES];
static float ALIGN point[T * K * N], cumulative[T * K * N];
static float ALIGN retention[(T - 1) * N], offset[T * 2 * N], blend[T * 4 * N];
static int ready;

API("network") uint32_t weights_address(void) { return (uint32_t)&network; }
API("input") uint32_t input_address(void) { return (uint32_t)history; }
API("point") uint32_t point_address(void) { return (uint32_t)point; }
API("cdf") uint32_t cdf_address(void) { return (uint32_t)cumulative; }
API("keep") uint32_t keep_address(void) { return (uint32_t)retention; }
API("offset") uint32_t offset_address(void) { return (uint32_t)offset; }
API("blend") uint32_t blend_address(void) { return (uint32_t)blend; }
API("network_size") uint32_t network_size(void) { return sizeof network; }

static inline float relu(float x) { return x > 0 ? x : 0; }
static inline float largest(float a, float b) { return a >= b ? a : b; }
static inline float unit(float x) { return x > 1 ? 1 : relu(x); }

/* Range reduction and a degree-7 Taylor polynomial on [-ln2/2, ln2/2].
 * The network only requires negative exponential arguments. */
static inline float exp_neg(float x) {
    if (x < -85.0f)
        return 0;
    int j = (int)(x * 1.44269504089f - 0.5f);
    float r = (x - j * 0.693359375f) + j * 0.000212194440055f;
    float y = (1.0f / 5040) * r + 1.0f / 720;
    y = y * r + 1.0f / 120;
    y = y * r + 1.0f / 24;
    y = y * r + 1.0f / 6;
    y = y * r + 0.5f;
    y = y * r + 1;
    y = y * r + 1;
    union {
        uint32_t bits;
        float value;
    } scale = {(uint32_t)(j + 127) << 23};
    return y * scale.value;
}
static inline float squish(float x) {
    float z = exp_neg(-2.0f * __builtin_fabsf(x));
    float y = (1 - z) / (1 + z);
    return x < 0 ? -y : y;
}
static inline float sigmoid(float x) {
    float e = exp_neg(-__builtin_fabsf(x));
    return (x < 0 ? e : 1) / (1 + e);
}
static inline void softmax(const float *p, float *q, int count) {
    float peak = p[0], sum = 0;
    for (int i = 1; i < count; ++i)
        peak = largest(peak, p[i]);
    for (int i = 0; i < count; ++i) {
        q[i] = exp_neg(p[i] - peak);
        sum += q[i];
    }
    float inv = 1 / sum;
    for (int i = 0; i < count; ++i)
        q[i] *= inv;
}

/* Copy a zero border once per convolution, so the inner loops can handle
 * any 4 adjacent output positions without conditions or edge gathers. */
static void border(const float *x, int n, int c) {
    int row = (n + 2) * c;
    for (int j = 0; j < row; ++j)
        pad[j] = pad[(n + 1) * row + j] = 0;
    for (int i = 0; i < n; ++i) {
        float *dst = pad + (i + 1) * row;
        for (int j = 0; j < c; ++j)
            dst[j] = dst[(n + 1) * c + j] = 0;
        for (int j = 0; j < n * c; ++j)
            dst[c + j] = x[i * n * c + j];
    }
}

/* 4 output pixels by 8 channels. Reuse each set of weights four times.
 * Kernel 3 uses padding one. Kernel 2 downsamples by two. */
static const float *conv(const float *w, const float *x, float *y, int side, int ci, int co,
                         int k, int add, int activate) {
    int stride = k == 2 ? 2 : 1;
    int n = side / stride;
    int row = side * ci;
    if (k == 3) {
        border(x, side, ci);
        x = pad;
        row += ci * 2;
    }
    const float *bias = w + k * k * ci * co;
    const v128_t zero = wasm_f32x4_splat(0);
    for (int out = 0; out < co; out += 8) {
        const v128_t a = wasm_v128_load(bias + out);
        const v128_t b = wasm_v128_load(bias + out + 4);
        for (int v = 0; v < n; ++v)
            for (int u = 0; u < n; u += 4) {
                v128_t a0 = a, b0 = b, a1 = a, b1 = b, a2 = a, b2 = b, a3 = a, b3 = b;
                const float *f = w + out * k * k * ci;
                int step = ci * stride;
                for (int dy = 0; dy < k; ++dy) {
                    const float *p = x + (v * stride + dy) * row + u * step;
                    for (int j = 0; j < k * ci; ++j, f += 8) {
                        v128_t m = wasm_v128_load(f);
                        v128_t l = wasm_v128_load(f + 4);
#define ACCUMULATE(i)                                                                          \
    do {                                                                                       \
        v128_t s = wasm_f32x4_splat(p[j + (i) * step]);                                        \
        a##i = wasm_f32x4_add(a##i, wasm_f32x4_mul(s, m));                                     \
        b##i = wasm_f32x4_add(b##i, wasm_f32x4_mul(s, l));                                     \
    } while (0)
                        ACCUMULATE(0);
                        ACCUMULATE(1);
                        ACCUMULATE(2);
                        ACCUMULATE(3);
#undef ACCUMULATE
                    }
                }
                float *q = y + (v * n + u) * co + out;
#define STORE(i)                                                                               \
    do {                                                                                       \
        float *z = q + (i) * co;                                                               \
        if (add) {                                                                             \
            a##i = wasm_f32x4_add(a##i, wasm_v128_load(z));                                    \
            b##i = wasm_f32x4_add(b##i, wasm_v128_load(z + 4));                                \
        }                                                                                      \
        if (activate) {                                                                        \
            a##i = wasm_f32x4_pmax(a##i, zero);                                                \
            b##i = wasm_f32x4_pmax(b##i, zero);                                                \
        }                                                                                      \
        wasm_v128_store(z, a##i);                                                              \
        wasm_v128_store(z + 4, b##i);                                                          \
    } while (0)
                STORE(0);
                STORE(1);
                STORE(2);
                STORE(3);
#undef STORE
            }
    }
    return bias + co;
}

static const float *residual(const float *w, float *x, int n, int c) {
    w = conv(w, x, work, n, c, c, 3, 0, 1);
    return conv(w, work, x, n, c, c, 3, 1, 1);
}

static const float *decode(const float *w, const float *x, float *skip, int n, int ci, int co) {
    w = conv(w, x, work, n, ci, co, 1, 0, 0);
    for (int y = 0; y < 2 * n; ++y)
        for (int col = 0; col < 2 * n; ++col) {
            float *q = skip + (2 * n * y + col) * co;
            const float *p = work + (n * (y / 2) + col / 2) * co;
            for (int j = 0; j < co; ++j)
                q[j] = relu(p[j] + q[j]);
        }
    return residual(w, skip, 2 * n, co);
}

static int backbone(void) {
    const float *w = network.data;
    w = conv(w, work, skip1, 96, 32, 24, 3, 0, 1);
    w = residual(w, skip1, 96, 24);
    w = conv(w, skip1, skip2, 96, 24, 40, 2, 0, 1);
    w = residual(w, skip2, 48, 40);
    w = conv(w, skip2, skip3, 48, 40, 64, 2, 0, 1);
    w = residual(w, skip3, 24, 64);
    w = residual(w, skip3, 24, 64);
    w = conv(w, skip3, low, 24, 64, 96, 2, 0, 1);
    w = residual(w, low, 12, 96);
    w = residual(w, low, 12, 96);
    w = decode(w, low, skip3, 12, 96, 64);
    w = decode(w, skip3, skip2, 24, 64, 40);
    w = decode(w, skip2, skip1, 48, 40, 24);
    w = conv(w, skip1, work, 96, 24, 64, 3, 0, 1);
    w = conv(w, work, logits, 96, 64, HEAD, 1, 0, 0);
    return w == network.data + FLOATS;
}

/* Category histograms of the current frame, with only in-frame neighbors. */
static void features(void) {
    for (int i = 0; i < N; ++i) {
        int category = 0;
        for (int j = 0; j < 26; ++j)
            work[32 * i + j] = history[j * N + i] / 127.0f;
        for (int k = 0; k < K; ++k) {
            int yes = history[24 * N + i] >= thresholds[k];
            work[32 * i + 26 + k] = (float)yes;
            category += yes;
        }
        for (int j = 0; j < CLASSES; ++j)
            bank[i * 21 + j] = j == category ? 1.0f : 0.0f;
    }
    /* One summed-area table serves both box widths. Reuse the border
     * scratch before the first convolution. All entries are integer counts
     * bounded by N, exactly representable as float32. Divide once, after
     * clipping the window to the radar image. */
    enum { PITCH = (SIDE + 1) * CLASSES };
    _Static_assert(PITCH * (SIDE + 1) <= sizeof pad / sizeof pad[0], "histogram scratch");
    for (int j = 0; j < PITCH; ++j)
        pad[j] = 0;
    for (int y = 0; y < SIDE; ++y) {
        float acc[CLASSES] = {0};
        float *row = pad + (y + 1) * PITCH;
        for (int j = 0; j < CLASSES; ++j)
            row[j] = 0;
        for (int x = 0; x < SIDE; ++x) {
            const float *src = bank + (y * SIDE + x) * SCALES * CLASSES;
            float *dst = row + (x + 1) * CLASSES;
            for (int j = 0; j < CLASSES; ++j) {
                acc[j] += src[j];
                dst[j] = dst[j - PITCH] + acc[j];
            }
        }
    }
    for (int s = 1; s < SCALES; ++s) {
        int r = s == 1 ? 1 : 3;
        for (int y = 0; y < SIDE; ++y) {
            int lo = y > r ? y - r : 0;
            int hi = y + r < SIDE ? y + r + 1 : SIDE;
            for (int x = 0; x < SIDE; ++x) {
                int a = x > r ? x - r : 0;
                int b = x + r < SIDE ? x + r + 1 : SIDE;
                float n = (hi - lo) * (b - a);
                const float *top = pad + lo * PITCH;
                const float *bottom = pad + hi * PITCH;
                float *q = bank + ((y * SIDE + x) * SCALES + s) * CLASSES;
                for (int j = 0; j < CLASSES; ++j) {
                    int left = a * CLASSES + j, right = b * CLASSES + j;
                    q[j] = ((bottom[right] - bottom[left]) - (top[right] - top[left])) / n;
                }
            }
        }
    }
}

/* Blend each present bilinear corner with the innovation distribution.
 * Missing corners contribute innovation only. */
static void transport(int i) {
    const float *a = logits + i * HEAD;
    float vx = 2.5f * squish(a[0]), vy = 2.5f * squish(a[1]);
    float cx = squish(a[2]), cy = squish(a[3]);
    for (int t = 0; t < T - 1; ++t)
        retention[t * N + i] = sigmoid(a[136 + t]);
    for (int t = 0; t < T; ++t) {
        float class_prob[CLASSES], w[4], m[CLASSES] = {0};
        softmax(a + 4 + t * CLASSES, class_prob, CLASSES);
        softmax(a + 4 + T * CLASSES + 4 * t, w, 4);
        for (int j = 0; j < 4; ++j)
            blend[(t * 4 + j) * N + i] = w[j];
        float lead = (float)(t + 1);
        float dx = lead * (vx + (lead / T) * cx);
        float dy = lead * (vy + (lead / T) * cy);
        offset[(2 * t) * N + i] = dx;
        offset[(2 * t + 1) * N + i] = dy;
        float x = (float)(i % SIDE) + dx;
        float y = (float)(i / SIDE) + dy;
        int u = (int)__builtin_floorf(x), v = (int)__builtin_floorf(y);
        float du = x - u, dv = y - v, fallback = w[0];
        for (int b = 0; b < 2; ++b)
            for (int j = 0; j < 2; ++j) {
                float coeff = (j ? du : 1 - du) * (b ? dv : 1 - dv);
                if ((unsigned)(u + j) >= SIDE || (unsigned)(v + b) >= SIDE) {
                    fallback += coeff * (w[1] + w[2] + w[3]);
                    continue;
                }
                const float *q = bank + ((v + b) * SIDE + u + j) * 21;
                for (int k = 0; k < CLASSES; ++k)
                    m[k] += coeff * (w[1] * q[k] + w[2] * q[7 + k] + w[3] * q[14 + k]);
            }
        float p = 0;
        for (int k = K - 1; k >= 0; --k) {
            p += fallback * class_prob[k + 1] + m[k + 1];
            point[(t * K + k) * N + i] = unit(p);
        }
    }
}

/* The CDF recurrence is serial in the lead, independent across cells.
 * Vectorize four neighboring cells without changing the order of operations
 * inside a forecast. Compute refresh terms in the same sequence for fixed
 * and learned rates, including the two limiting policies. */
_Static_assert(N % 4 == 0, "whole groups of four cells required");
static inline void crossing4(int i, int k, float constant) {
    const v128_t one = wasm_f32x4_splat(1.0f);
    const v128_t fixed = wasm_f32x4_splat(constant);
    v128_t peak[T], hits[T];
#pragma clang loop unroll(full)
    for (int t = 0; t < T; ++t) {
        int idx = (t * K + k) * N + i;
        const v128_t p = wasm_v128_load(point + idx);
        for (int j = 0; j < t; ++j)
            peak[j] = wasm_f32x4_pmax(peak[j], p);
        peak[t] = p;
        v128_t f = peak[0];
        for (int j = 1; j <= t; ++j) {
            v128_t r = constant < 0 ? wasm_v128_load(retention + (j - 1) * N + i) : fixed;
            v128_t prev = hits[j - 1];
            v128_t fresh = wasm_f32x4_add(prev, wasm_f32x4_mul(wasm_f32x4_sub(one, prev), peak[j]));
            f = wasm_f32x4_add(fresh, wasm_f32x4_mul(r, wasm_f32x4_sub(f, fresh)));
        }
        hits[t] = f;
        wasm_v128_store(cumulative + idx, f);
    }
}

API("arrivals") int arrivals(float rate) {
    if (!ready || !(rate == -1 || (rate >= 0 && rate <= 1)))
        return 0;
    for (int k = 0; k < K; ++k)
        for (int i = 0; i < N; i += 4)
            crossing4(i, k, rate);
    return 1;
}

static uint32_t field(int offset_bytes) {
    const uint8_t *x = network.header + offset_bytes;
    return (uint32_t)x[0] | ((uint32_t)x[1] << 8) | ((uint32_t)x[2] << 16) |
           ((uint32_t)x[3] << 24);
}

/* Exponent 255 covers infinities and every float32 NaN bit pattern. */
_Static_assert(FLOATS % 4 == 0 && (N * HEAD) % 4 == 0, "whole SIMD vectors required");
static int finite4(const float *x, int count) {
    const v128_t exponent = wasm_i32x4_splat(0x7f800000);
    v128_t invalid = wasm_i32x4_splat(0);
    for (int j = 0; j < count; j += 4) {
        v128_t bits = wasm_v128_and(wasm_v128_load(x + j), exponent);
        invalid = wasm_v128_or(invalid, wasm_i32x4_eq(bits, exponent));
    }
    return !wasm_v128_any_true(invalid);
}

API("predict") int predict(void) {
    ready = 0;
    if (field(0) != 0x314d5641u || field(4) != 1 || field(8) != 27 || field(12) != FLOATS)
        return -1;
    if (!finite4(network.data, FLOATS))
        return -2;
    for (int t = 0; t < 13; ++t)
        for (int i = 0; i < N; ++i) {
            unsigned int j = (unsigned int)((2 * t) * N + i);
            if (history[j] == 255 || history[j] < history[j + N])
                return -3;
        }
    features();
    if (!backbone())
        return -4;
    if (!finite4(logits, N * HEAD))
        return -5;
    for (int i = 0; i < N; ++i)
        transport(i);
    ready = 1;
    return arrivals(-1);
}

/* Exact probabilities of L hits with and without gaps by every lead.
 * Integrate the rank distribution in four SIMD vectors. The last vector
 * has three padding lanes of width zero. Completed paths are absorbed. */
static float ALIGN spells[2 * T * N];

API("spells") uint32_t spells_address(void) { return (uint32_t)spells; }

static inline float across(v128_t x) {
    return (wasm_f32x4_extract_lane(x, 0) + wasm_f32x4_extract_lane(x, 1)) +
           (wasm_f32x4_extract_lane(x, 2) + wasm_f32x4_extract_lane(x, 3));
}

static inline float total_mass(const v128_t *s) {
    return across(wasm_f32x4_add(wasm_f32x4_add(s[0], s[1]), wasm_f32x4_add(s[2], s[3])));
}

static void duration_cell(int i, int k, int length, float constant) {
    float cuts[17];
    cuts[0] = 0;
    for (int t = 0; t < T; ++t) {
        float p = point[(t * K + k) * N + i];
        int j = t + 1;
        while (j > 1 && cuts[j - 1] > p) {
            cuts[j] = cuts[j - 1];
            --j;
        }
        cuts[j] = p;
    }
    for (int j = T + 1; j < 17; ++j) cuts[j] = 1;

    v128_t low[4], width[4], counts[T][4], runs[T][4];
    const v128_t zero = wasm_f32x4_splat(0);
    for (int g = 0; g < 4; ++g) {
        low[g] = wasm_v128_load(cuts + 4 * g);
        width[g] = wasm_f32x4_sub(wasm_v128_load(cuts + 4 * g + 1), low[g]);
        counts[0][g] = runs[0][g] = width[g];
    }
    float any = 0, streak = 0;
    for (int t = 0; t < T; ++t) {
        float r = !t ? 1 : (constant < 0 ? retention[(t - 1) * N + i] : constant);
        v128_t prob = wasm_f32x4_splat(point[(t * K + k) * N + i]);
        v128_t hit[4], prev_count[4], prev_run[4], remaining[4];
        v128_t retain = wasm_f32x4_splat(r);
        for (int g = 0; g < 4; ++g) {
            hit[g] = wasm_f32x4_lt(low[g], prob);
            remaining[g] = prev_count[g] = prev_run[g] = zero;
        }
        int active = (t + 1 < length) ? t + 1 : length;
        for (int j = 0; j < active; ++j) {
            v128_t fresh_c = wasm_f32x4_splat((1 - r) * total_mass(counts[j]));
            v128_t fresh_s = wasm_f32x4_splat((1 - r) * total_mass(runs[j]));
            for (int g = 0; g < 4; ++g) {
                v128_t c = wasm_f32x4_add(wasm_f32x4_mul(retain, counts[j][g]),
                                          wasm_f32x4_mul(width[g], fresh_c));
                v128_t s = wasm_f32x4_add(wasm_f32x4_mul(retain, runs[j][g]),
                                          wasm_f32x4_mul(width[g], fresh_s));
                remaining[g] = wasm_f32x4_add(remaining[g], s);
                counts[j][g] = wasm_v128_bitselect(prev_count[g], c, hit[g]);
                runs[j][g] = wasm_v128_and(prev_run[g], hit[g]);
                prev_count[g] = c;
                prev_run[g] = s;
            }
        }
        for (int g = 0; g < 4; ++g) {
            runs[0][g] = wasm_v128_andnot(remaining[g], hit[g]);
            prev_count[g] = wasm_v128_and(prev_count[g], hit[g]);
            prev_run[g] = wasm_v128_and(prev_run[g], hit[g]);
            if (active < length) {
                counts[active][g] = prev_count[g];
                runs[active][g] = prev_run[g];
            }
        }
        if (active == length) {
            any += total_mass(prev_count);
            streak += total_mass(prev_run);
        }
        spells[t * N + i] = unit(any);
        spells[(T + t) * N + i] = unit(streak);
    }
}

API("duration") int duration(int k, int length, float rate) {
    if (!ready || k < 0 || k >= K || length < 1 || length > T ||
        !(rate == -1 || (rate >= 0 && rate <= 1))) return 0;
    for (int i = 0; i < N; ++i) duration_cell(i, k, length, rate);
    return 1;
}
