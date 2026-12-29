// One warp per (cell, hit level k, upper bound m on the peak).
// Under M <= m every rank must lie above the m-th cutoff. Partition at
// the hit and cap cutoffs from all 12 scans. Zero-width bands handle ties.
namespace peak {
constexpr unsigned FULL = 0xffffffffu;
constexpr int T = 12, K = 6, PAIRS = 21;

__device__ __forceinline__ double sum(double x) {
    #pragma unroll
    for (int d = 1; d < 32; d *= 2)
        x += __shfl_xor_sync(FULL, x, d);
    return x;
}

__device__ __forceinline__ double sort(double x, int lane) {
    #pragma unroll
    for (int size = 2; size <= 32; size *= 2) {
        #pragma unroll
        for (int j = size >> 1; j > 0; j >>= 1) {
            double y = __shfl_xor_sync(FULL, x, j);
            x = ((lane & size) == 0) == ((lane & j) == 0) ? fmin(x, y) : fmax(x, y);
        }
    }
    return x;
}

extern "C" __global__ void peak_grid(
    const double* __restrict__ p, const double* __restrict__ keep,
    double* __restrict__ point, double* __restrict__ first, int sites, int jobs) {
    const int lane = threadIdx.x % 32;
    const int job = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (job >= jobs) return;  // uniform within each warp
    const int b = job / (PAIRS * sites);
    const int site = job % sites;
    int pair = (job / sites) % PAIRS;
    int k = 0;
    while (pair >= K - k) {
        pair -= K - k;
        ++k;
    }
    const int cap = k + 1 + pair;
    const int scan = lane % T;
    const int base = ((b * T + scan) * K) * sites + site;
    double x = 1.0;
    if (lane < T)
        x = p[base + k * sites];
    else if (lane < 2 * T)
        x = cap < K ? p[base + cap * sites] : 0.0;
    else if (lane == 2 * T)
        x = 0.0;
    const double r = lane < T - 1 ? keep[(b * (T - 1) + lane) * sites + site] : 0.0;
    const double low = sort(x, lane);
    const double width = __shfl_down_sync(FULL, low, 1) - low;

    // Survival from just after t to the very end, given rank band at t.
    double suffix[T];
    suffix[T - 1] = 1.0;
    #pragma unroll
    for (int t = T - 1; t > 0; --t) {
        const double a = low >= __shfl_sync(FULL, x, T + t) ? suffix[t] : 0.0;
        const double retain = __shfl_sync(FULL, r, t - 1);
        suffix[t - 1] = retain * a + (1.0 - retain) * sum(width * a);
    }

    // Carry all cap-compatible mass and the subset without a previous hit.
    double any = width, unseen = width;
    const int output = b * T * PAIRS * sites + job % (PAIRS * sites);
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t) {
            const double retain = __shfl_sync(FULL, r, t - 1);
            const double renew = (1.0 - retain) * width;
            any = retain * any + renew * sum(any);
            unseen = retain * unseen + renew * sum(unseen);
        }
        const bool allowed = low >= __shfl_sync(FULL, x, T + t);
        const bool hit = low < __shfl_sync(FULL, x, t);
        if (!allowed) any = unseen = 0.0;
        const double factor = hit ? suffix[t] : 0.0;
        const double instant = sum(any * factor);
        const double arrival = sum(unseen * factor);
        if (hit) unseen = 0.0;
        if (lane == 0) {
            point[output + t * PAIRS * sites] = instant;
            first[output + t * PAIRS * sites] = arrival;
        }
    }
}
}  // namespace peak
