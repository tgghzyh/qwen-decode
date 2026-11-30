// Included by cuda.cu after the CUDA runtime headers.
namespace qd {
namespace kernels {

constexpr int threads = 256;

__device__ float warp_sum(float x) {
    for (int offset = 16; offset; offset /= 2)
        x += __shfl_down_sync(0xffffffffu, x, offset);
    return x;
}

template<class T>
__device__ float scalar_dot(const T* row, const float* x, int cols, int lane) {
    float dot = 0;
    for (size_t c = lane; c < cols; c += 32)
        dot = fmaf(static_cast<float>(row[c]), x[c], dot);
    return dot;
}

__device__ float packed_dot(const __half* row, const float* x, int cols, int lane) {
    if ((cols % 2) || (reinterpret_cast<size_t>(x) % alignof(float2)) ||
        (reinterpret_cast<size_t>(row) % alignof(__half2)))
        return scalar_dot(row, x, cols, lane);

    const auto* weights = reinterpret_cast<const __half2*>(row);
    const auto* inputs = reinterpret_cast<const float2*>(x);
    float dot = 0;
    for (size_t j = lane; j < cols / 2; j += 32) {
        const float2 w = __half22float2(weights[j]), v = inputs[j];
        dot = fmaf(w.x, v.x, dot);
        dot = fmaf(w.y, v.y, dot);
    }
    return dot;
}

template<class Vec, class T>
__device__ float dot_four(const T* row, const float* x, int cols, int lane) {
    if ((cols % 4) || (reinterpret_cast<size_t>(x) % alignof(float4)) ||
        (reinterpret_cast<size_t>(row) % alignof(Vec)))
        return scalar_dot(row, x, cols, lane);

    const auto* weights = reinterpret_cast<const Vec*>(row);
    const auto* inputs = reinterpret_cast<const float4*>(x);
    float dot = 0;
    for (size_t j = lane; j < cols / 4; j += 32) {
        const Vec w = weights[j];
        const float4 v = inputs[j];
        dot = fmaf(static_cast<float>(w.x), v.x, dot);
        dot = fmaf(static_cast<float>(w.y), v.y, dot);
        dot = fmaf(static_cast<float>(w.z), v.z, dot);
        dot = fmaf(static_cast<float>(w.w), v.w, dot);
    }
    return dot;
}

__device__ float packed_dot(const signed char* row, const float* x, int cols, int lane) {
    return dot_four<char4>(row, x, cols, lane);
}

__device__ float packed_dot(const float* row, const float* x, int cols, int lane) {
    return dot_four<float4>(row, x, cols, lane);
}

// A warp owns one output row. A symmetric INT8 row has one scale, so
// dequantization can be applied to the FP32 dot product before adding bias.
template<class T>
__global__ void packed_matvec(float* out, const float* x, const T* data,
                              const float* scales, const float* bias, int rows, int cols) {
    const int lane = threadIdx.x % 32;
    const size_t first = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) / 32;
    const size_t stride = gridDim.x * (size_t)blockDim.x / 32;
    for (size_t r = first; r < rows; r += stride) {
        const float dot = warp_sum(packed_dot(data + r * cols, x, cols, lane));
        if (lane == 0) {
            const float value = scales ? dot * scales[r] : dot;
            out[r] = bias ? value + bias[r] : value;
        }
    }
}

template<class T>
__global__ void unpack_row(float* out, const T* row, const float* scale, int cols) {
    const float multiplier = scale ? *scale : 1.0f;
    for (size_t c = blockIdx.x * (size_t)blockDim.x + threadIdx.x; c < cols;
         c += gridDim.x * (size_t)blockDim.x)
        out[c] = static_cast<float>(row[c]) * multiplier;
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

#ifdef QD_CUBLAS
// Store each FP32 activation row as two FP16 rows. A power-of-two scale
// keeps the high part representable and the rounding residual above the
// half underflow range for typical activations, including small RMS values.
__global__ void split_half_rows(__half* parts, float* exponents, const float* x,
                                int cols, int batch) {
    const size_t elements = (size_t)batch * cols;
    for (size_t token = blockIdx.x; token < batch; token += gridDim.x) {
        const size_t offset = token * cols;
        float peak = 0;
        for (size_t c = threadIdx.x; c < cols; c += blockDim.x)
            peak = fmaxf(peak, fabsf(x[offset + c]));
        peak = block_reduce<true>(peak);
        const int exponent = peak > 0 && isfinite(peak) ? ilogbf(peak) - 10 : 0;
        if (threadIdx.x == 0) exponents[token] = exponent;
        for (size_t c = threadIdx.x; c < cols; c += blockDim.x) {
            const float value = scalbnf(x[offset + c], -exponent);
            const __half hi = __float2half_rn(value);
            parts[offset + c] = hi;
            parts[elements + offset + c] = __float2half_rn(value - __half2float(hi));
        }
    }
}

__global__ void combine_half_rows(float* out, const float* products, const float* exponents,
                                  const float* bias, int cols, size_t elements) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < elements;
         i += gridDim.x * (size_t)blockDim.x) {
        const float sum = products[i] + products[elements + i];
        const float value = scalbnf(sum, static_cast<int>(exponents[i / cols]));
        out[i] = bias ? value + bias[i % cols] : value;
    }
}

__global__ void add_row_bias(float* out, const float* bias, int cols, size_t elements) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < elements;
         i += gridDim.x * (size_t)blockDim.x)
        out[i] += bias[i % cols];
}
#endif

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
