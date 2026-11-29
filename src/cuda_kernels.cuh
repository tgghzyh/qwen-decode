// Included by cuda.cu after the CUDA runtime headers.
namespace qd {
namespace kernels {

constexpr int threads = 256;

__device__ float warp_sum(float x) {
    for (int offset = 16; offset; offset /= 2)
        x += __shfl_down_sync(0xffffffffu, x, offset);
    return x;
}

template<bool maximum>
__device__ float block_reduce(float x) {
    __shared__ float partial[threads / 32];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    for (int offset = 16; offset; offset /= 2) {
        const float y = __shfl_down_sync(0xffffffffu, x, offset);
        x = maximum ? fmaxf(x, y) : x + y;
    }
    if (lane == 0) partial[warp] = x;
    __syncthreads();
    if (warp == 0) {
        x = lane < threads / 32 ? partial[lane] : (maximum ? -__int_as_float(0x7f800000) : 0.0f);
        for (int offset = 16; offset; offset /= 2) {
            const float y = __shfl_down_sync(0xffffffffu, x, offset);
            x = maximum ? fmaxf(x, y) : x + y;
        }
        if (lane == 0) partial[0] = x;
    }
    __syncthreads();
    const float result = partial[0];
    __syncthreads();
    return result;
}

template<bool fuse_add>
__global__ void normalize(float* out, float* residual, const float* a,
                          const float* b, const float* weight, int n, float eps) {
    float sum_sq = 0;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
        float v = a[i];
        if constexpr (fuse_add) {
            v += b[i];
            residual[i] = v;
        }
        sum_sq += v * v;
    }
    const float inv = rsqrtf(block_reduce<false>(sum_sq) / n + eps);
    for (size_t i = threadIdx.x; i < n; i += blockDim.x)
        out[i] = (fuse_add ? residual[i] : a[i]) * inv * weight[i];
}

__global__ void add(float* out, const float* a, const float* b, int n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * (size_t)blockDim.x)
        out[i] = a[i] + b[i];
}

__global__ void swiglu(float* out, const float* gate, const float* up, int n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * (size_t)blockDim.x)
        out[i] = (gate[i] / (1.0f + expf(-gate[i]))) * up[i];
}

__global__ void rotate(float* q, float* k, int nq, int nk, int hd, int pos, float theta) {
    const int half = hd / 2;
    const size_t q_pairs = (size_t)nq * half;
    const size_t pairs = q_pairs + (size_t)nk * half;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < pairs;
         i += gridDim.x * (size_t)blockDim.x) {
        float* data = i < q_pairs ? q : k;
        const size_t pair = i < q_pairs ? i : i - q_pairs;
        const int d = pair % half;
        const size_t j = (pair / half) * hd + d;
        const float angle = pos * powf(theta, -2.0f * d / hd);
        float s, c;
        sincosf(angle, &s, &c);
        const float x = data[j], y = data[j + half];
        data[j] = x * c - y * s;
        data[j + half] = y * c + x * s;
    }
}

// A warp computes one query-head dot product with one cached key.
__global__ void scores(float* out, const float* q, const float* keys,
                       int nq, int nk, int hd, int steps) {
    const int lane = threadIdx.x % 32;
    const int group = nq / nk;
    const size_t warp_index = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) / 32;
    const size_t stride = gridDim.x * (size_t)blockDim.x / 32;
    for (size_t i = warp_index; i < (size_t)nq * steps; i += stride) {
        const size_t h = i / steps, t = i % steps;
        const float* query = q + h * hd;
        const float* key = keys + (t * nk + h / group) * hd;
        float dot = 0;
        for (size_t d = lane; d < hd; d += 32) dot += query[d] * key[d];
        dot = warp_sum(dot);
        if (lane == 0) out[i] = dot * rsqrtf((float)hd);
    }
}

__global__ void softmax(float* scores, int steps) {
    float* row = scores + (size_t)blockIdx.x * steps;
    float largest = -__int_as_float(0x7f800000);
    for (size_t t = threadIdx.x; t < steps; t += blockDim.x)
        largest = fmaxf(largest, row[t]);
    largest = block_reduce<true>(largest);
    float sum = 0;
    for (size_t t = threadIdx.x; t < steps; t += blockDim.x) {
        const float exp_score = expf(row[t] - largest);
        row[t] = exp_score;
        sum += exp_score;
    }
    const float inv = 1.0f / block_reduce<false>(sum);
    for (size_t t = threadIdx.x; t < steps; t += blockDim.x) row[t] *= inv;
}

__global__ void gather_values(float* out, const float* prob, const float* values,
                              int nq, int nk, int hd, int steps) {
    const int group = nq / nk;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < (size_t)nq * hd;
         i += gridDim.x * (size_t)blockDim.x) {
        const size_t h = i / hd, d = i % hd;
        const float* row = prob + h * steps;
        const float* value = values + (h / group) * hd + d;
        float sum = 0;
        for (int t = 0; t < steps; ++t)
            sum += row[t] * value[(size_t)t * nk * hd];
        out[i] = sum;
    }
}

} // namespace kernels
} // namespace qd
