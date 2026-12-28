// Analytic inverse trajectories on fixed observations. One thread per
// (batch, lead, destination site), with x contiguous in memory. Out-of-frame
// samples fall back to the destination's innovation distribution before mixing.
namespace {
constexpr int BINS = 7;
constexpr int SCALES = 3;

__device__ __forceinline__ int addr(int x, int y, int W, int H) {
    return static_cast<unsigned>(x) < W && static_cast<unsigned>(y) < H
        ? y * W + x : -1;
}

template <bool Backward>
__device__ __forceinline__ void transport(
    const float* __restrict__ bank, const float* __restrict__ q,
    const float* __restrict__ w, const float* __restrict__ coords,
    const float* __restrict__ grad, float* __restrict__ out,
    float* __restrict__ dw, float* __restrict__ dxy,
    int steps, int height, int width, int jobs) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= jobs) return;
    const int n = height * width;
    const int a = tid / n;
    const int b = a / steps;
    const int site = tid % n;
    const int wi = a * 4 * n + site;
    const int qi = a * BINS * n + site;
    const int xy = a * 2 * n + site;
    // Keep float-to-integer conversion bounded even for remote coordinates.
    const float x = fminf(fmaxf(coords[xy], -2.0f), float(width));
    const float y = fminf(fmaxf(coords[xy+n], -2.0f), float(height));
    const int x0 = int(floorf(x));
    const int y0 = int(floorf(y));
    const float u = x - float(x0);
    const float v = y - float(y0);
    const int lt = addr(x0,y0,width,height);
    const int rt = addr(x0+1,y0,width,height);
    const int lb = addr(x0,y0+1,width,height);
    const int rb = addr(x0+1,y0+1,width,height);
    const float weight[4] = {w[wi], w[wi+n], w[wi+2*n], w[wi+3*n]};
    const float miss0 = (lt < 0 ? 1-u : 0.f) + (rt < 0 ? u : 0.f);
    const float miss1 = (lb < 0 ? 1-u : 0.f) + (rb < 0 ? u : 0.f);
    const float missing = fmaf(v, miss1-miss0, miss0);
    const float qmass = weight[0] + (weight[1]+weight[2]+weight[3])*missing;
    float gw[4] = {}, gx=0.0f, gy=0.0f;
    #pragma unroll
    for (int k=0; k<BINS; ++k) {
        const float prior = q[qi+k*n];
        const float g = Backward ? grad[qi+k*n] : 0.f;
        float p = weight[0]*prior;
        if (Backward) gw[0] += g*prior;
        #pragma unroll
        for (int j=0; j<SCALES; ++j) {
            const float* src = bank + ((b*SCALES+j)*BINS+k)*n;
            const float tl = lt < 0 ? prior : src[lt];
            const float tr = rt < 0 ? prior : src[rt];
            const float bl = lb < 0 ? prior : src[lb];
            const float br = rb < 0 ? prior : src[rb];
            const float top = fmaf(u,tr-tl,tl);
            const float bot = fmaf(u,br-bl,bl);
            const float value = fmaf(v,bot-top,top);
            if (Backward) {
                gw[j+1] += g * value;
                gx += g*weight[j+1]*((1-v)*(tr-tl)+v*(br-bl));
                gy += g*weight[j+1]*(bot-top);
            } else {
                p += weight[j+1]*value;
            }
        }
        out[qi+k*n] = Backward ? g*qmass : p;
    }
    if (Backward) {
        #pragma unroll
        for (int j=0; j<4; ++j) dw[wi+j*n] = gw[j];
        dxy[xy] = gx;
        dxy[xy+n] = gy;
    }
}
}

extern "C" __global__ void advect(
    const float* bank, const float* q, const float* w, const float* coords,
    float* out, int steps, int height, int width, int jobs) {
    transport<false>(bank,q,w,coords,nullptr,out,nullptr,nullptr,steps,height,width,jobs);
}

extern "C" __global__ void adjoint(
    const float* bank, const float* q, const float* w, const float* coords,
    const float* grad, float* dq, float* dw, float* dxy,
    int steps, int height, int width, int jobs) {
    transport<true>(bank,q,w,coords,grad,dq,dw,dxy,steps,height,width,jobs);
}
