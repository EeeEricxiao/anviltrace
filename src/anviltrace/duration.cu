// Two paths per warp. Each half warp carries a discrete state per rank band.
// Only lane 0 of each half writes a particular path's outputs. The last job
// is read twice if necessary so that every shuffle names live lanes.
namespace duration {
constexpr int T = 12;
constexpr int LANES = 16;
constexpr unsigned MASK = 0xffffffffu;

__device__ __forceinline__ float sum(float x) {
    #pragma unroll
    for (int d = 1; d < LANES; d *= 2)
        x += __shfl_xor_sync(MASK, x, d, LANES);
    return x;
}

struct Band {
    int id, lane, base, size;
    bool write;
    float low, width;
    float p, r;

    __device__ __forceinline__ void init(const float* points, const float* keep,
                                         int sites, int levels, int jobs, int output) {
        lane = threadIdx.x % LANES;
        int job = blockIdx.x * (blockDim.x / LANES) + threadIdx.x / LANES;
        write = job < jobs;
        id = write ? job : jobs - 1;
        size = levels * sites;
        int batch = id / size;
        int index = id % size;
        base = batch * output * size + index;
        p = lane < T ? points[(batch * T + lane) * size + index] : 1.0f;
        r = lane < T - 1 ? keep[(batch * (T - 1) + lane) * sites + index % sites] : 0.0f;

        // Sort the 12 thresholds for a single time path together with 0,
        // 1 and two extra copies of 1. Exact ties give zero-width bands.
        float x = lane == T ? 0.0f : p;
        #pragma unroll
        for (int k = 2; k <= LANES; k *= 2) {
            #pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                float y = __shfl_xor_sync(MASK, x, j, LANES);
                x = ((lane & k) == 0) == ((lane & j) == 0) ? fminf(x, y) : fmaxf(x, y);
            }
        }
        low = x;
        width = __shfl_down_sync(MASK, x, 1, LANES) - x;
    }
    __device__ __forceinline__ bool hit(int t) const {
        return low < __shfl_sync(MASK, p, t, LANES);
    }
    __device__ __forceinline__ float retain(int t) const {
        // At t=0 the state is initialized from the unconditional rank law.
        return __shfl_sync(MASK, r, t > 0 ? t - 1 : 0, LANES);
    }
    __device__ __forceinline__ float transition(float mass, float retained) const {
        return retained * mass + (1.0f - retained) * width * sum(mass);
    }
    __device__ __forceinline__ void store(float* out, int j, float value) const {
        if (write && lane == 0) out[base + j * size] = value;
    }
};
}  // namespace duration

extern "C" __global__ void count_grid(const float* p, const float* keep, float* out,
                                       int sites, int levels, int jobs) {
    using namespace duration;
    Band band;
    band.init(p, keep, sites, levels, jobs, T + 1);
    float mass[T + 1] = {};
    mass[0] = band.width;
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const float r = band.retain(t);
        const bool hit = band.hit(t);
        float previous = 0.0f;
        #pragma unroll
        for (int j = 0; j <= T; ++j) {
            float current = mass[j];
            if (t > 0 && j <= t) current = band.transition(current, r);
            mass[j] = hit ? previous : current;
            previous = current;
        }
    }
    #pragma unroll
    for (int j = 0; j <= T; ++j) band.store(out, j, sum(mass[j]));
}

extern "C" __global__ void streak_grid(const float* p, const float* keep, float* out,
                                        int sites, int levels, int jobs, int length) {
    using namespace duration;
    Band band;
    band.init(p, keep, sites, levels, jobs, T);
    float mass[T] = {};
    mass[0] = band.width;
    float complete = 0.0f;
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const float r = band.retain(t);
        const bool hit = band.hit(t);
        float previous = 0.0f, remaining = 0.0f;
        #pragma unroll
        for (int j = 0; j < T; ++j) {
            if (j < length) {
                float current = mass[j];
                if (t > 0 && j <= t) current = band.transition(current, r);
                remaining += current;
                mass[j] = hit ? previous : 0.0f;
                previous = current;
            }
        }
        if (!hit) mass[0] = remaining;
        // Absorb a path as soon as it completes the requested run.
        complete += sum(hit ? previous : 0.0f);
        band.store(out, t, complete);
    }
}
