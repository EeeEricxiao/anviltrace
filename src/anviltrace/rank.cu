// First passage for one level of a shared rank process.
// Consecutive threads visit adjacent sites. The reverse pass first differentiates
// the refresh mixture, then the suffix maxima. No scatter atomics are needed.
namespace {
constexpr int T = 12;
constexpr int K = 6;
}

extern "C" __global__ void crossings(
    const float* __restrict__ p, const float* __restrict__ keep,
    float* __restrict__ hit, const int sites, const int jobs) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= jobs) return;
    const int stride = K * sites;
    const int b = tid / stride;
    const int i = tid + b * (T - 1) * stride;
    const int j = (T - 1) * b * sites + tid % sites;
    float q[T], r[T], f[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        q[t] = p[i + t * stride];
        r[t] = t ? keep[j + (t - 1) * sites] : 0.0f;
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        float peak[T];
        float m = 0.0f;
        #pragma unroll
        for (int s = t; s >= 0; --s) {
            m = fmaxf(m, q[s]);
            peak[s] = m;
        }
        float v = peak[0];
        #pragma unroll
        for (int s = 1; s <= t; ++s) {
            const float u = fmaf(1.0f - f[s - 1], peak[s], f[s - 1]);
            v = fmaf(r[s], v - u, u);
        }
        f[t] = v;
        hit[i + t * stride] = v;
    }
}

extern "C" __global__ void pullback(
    const float* __restrict__ p, const float* __restrict__ keep,
    const float* __restrict__ hit, const float* __restrict__ grad,
    float* __restrict__ dp, float* __restrict__ dr, const int sites, const int jobs) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= jobs) return;
    const int stride = K * sites;
    const int b = tid / stride;
    const int i = tid + b * (T - 1) * stride;
    const int j = (T - 1) * b * sites + tid % sites;
    float q[T], r[T], f[T], g[T], dq[T] = {}, ds[T] = {};
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        q[t] = p[i + t * stride];
        r[t] = t ? keep[j + (t - 1) * sites] : 0.0f;
        f[t] = hit[i + t * stride];
        g[t] = grad[i + t * stride];
    }
    #pragma unroll
    for (int t = T - 1; t >= 0; --t) {
        float peak[T], prev[T], dm[T];
        float m = 0.0f;
        #pragma unroll
        for (int s = t; s >= 0; --s) {
            m = fmaxf(m, q[s]);
            peak[s] = m;
        }
        // Replay the prefix instead of storing all triangular intermediates.
        float v = peak[0];
        #pragma unroll
        for (int s = 1; s <= t; ++s) {
            const float u = fmaf(1.0f - f[s - 1], peak[s], f[s - 1]);
            prev[s] = v - u;
            v = fmaf(r[s], prev[s], u);
        }
        float a = g[t];
        #pragma unroll
        for (int s = t; s > 0; --s) {
            ds[s] += a * prev[s];
            const float w = a * (1.0f - r[s]);
            dm[s] = w * (1.0f - f[s - 1]);
            g[s - 1] += w * (1.0f - peak[s]);
            a *= r[s];
        }
        dm[0] = a;
        // A tied maximum belongs to the earliest occurrence.
        float carry = 0.0f;
        #pragma unroll
        for (int s = 0; s <= t; ++s) {
            carry += dm[s];
            if (q[s] >= peak[s]) {
                dq[s] += carry;
                carry = 0.0f;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        dp[i + t * stride] = dq[t];
        if (t) dr[tid + (b * (T - 2) + t - 1) * stride] = ds[t];
    }
}
