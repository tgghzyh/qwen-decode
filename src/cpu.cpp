#include "qd/backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace qd {
namespace {

// Read through bytes: a packed row need not begin at float alignment.
float half_weight(const unsigned char* data, std::size_t index) {
    std::uint16_t bits;
    std::memcpy(&bits, data + 2 * index, sizeof(bits));
    const unsigned exponent = (bits >> 10) & 31;
    const unsigned fraction = bits & 1023;
    if (exponent == 0) {
        // A half subnormal is exactly fraction * 2^-24 in binary32.
        const float value = static_cast<float>(fraction) * 0x1p-24f;
        return (bits & 0x8000) ? -value : value;
    }
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000) << 16;
    const std::uint32_t wide_exp = exponent == 31 ? 255 : exponent + 112;
    const std::uint32_t wide_bits = sign | (wide_exp << 23) | (fraction << 13);
    float value;
    std::memcpy(&value, &wide_bits, sizeof(value));
    return value;
}

float int8_weight(const unsigned char* data, std::size_t index) {
    const int byte = data[index];
    return static_cast<float>(byte < 128 ? byte : byte - 256);
}

template <float (*read_weight)(const unsigned char*, std::size_t)>
void compressed_linear(Ptr out, const float* x, const Matrix& w, const float* bias) {
    const auto* data = static_cast<const unsigned char*>(w.data);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<std::size_t>(w.rows) * w.cols >= 262144)
#endif
    for (int row = 0; row < w.rows; ++row) {
        const auto offset = static_cast<std::size_t>(row) * w.cols;
        float sum = 0;
#ifdef _OPENMP
#pragma omp simd reduction(+ : sum)
#endif
        for (int j = 0; j < w.cols; ++j) sum += read_weight(data, offset + j) * x[j];
        if (w.scales) sum *= w.scales[row];
        out[row] = sum + (bias ? bias[row] : 0.0f);
    }
}

float dot(const float* x, const float* y, int n) {
    float sum = 0;
#ifdef _OPENMP
#pragma omp simd reduction(+ : sum)
#endif
    for (int j = 0; j < n; ++j) sum += x[j] * y[j];
    return sum;
}

void scaled_norm(float* out, const float* x, const float* weight, int n, float eps,
                 float sum_squares) {
    const float scale = 1.0f / std::sqrt(sum_squares / static_cast<float>(n) + eps);
    for (int j = 0; j < n; ++j) out[j] = (x[j] * scale) * weight[j];
}

class Cpu final : public Backend {
    // Heads run sequentially, so one row of attention scores can be reused.
    std::vector<float> scores_;

public:
    Ptr alloc(std::size_t n) override { return new float[n]; }
    void release(Ptr p) noexcept override { delete[] p; }
    void upload(Ptr dst, const float* src, std::size_t n) override { std::copy_n(src, n, dst); }
    void upload_bytes(void* dst, const void* src, std::size_t bytes) override {
        std::memcpy(dst, src, bytes);
    }
    void download(float* dst, const float* src, std::size_t n) override { std::copy_n(src, n, dst); }
    void copy(Ptr dst, const float* src, std::size_t n) override { std::copy_n(src, n, dst); }
    void sync() override {}

    void linear(Ptr out, const float* x, const float* w, const float* bias,
                int in, int out_dim) override {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<std::size_t>(in) * out_dim >= 262144)
#endif
        for (int row = 0; row < out_dim; ++row) {
            const float* weights = w + static_cast<std::size_t>(row) * in;
            out[row] = dot(weights, x, in) + (bias ? bias[row] : 0.0f);
        }
    }

    void packed_linear(Ptr out, const float* x, const Matrix& w, const float* bias) override {
        switch (w.type) {
        case MatrixType::F32: linear(out, x, static_cast<const float*>(w.data), bias, w.cols, w.rows); break;
        case MatrixType::F16: compressed_linear<half_weight>(out, x, w, bias); break;
        case MatrixType::I8: compressed_linear<int8_weight>(out, x, w, bias); break;
        }
    }

    void embedding(Ptr out, const Matrix& w, int token) override {
        const auto offset = static_cast<std::size_t>(token) * w.cols;
        const auto* data = static_cast<const unsigned char*>(w.data);
        switch (w.type) {
        case MatrixType::F32:
            copy(out, static_cast<const float*>(w.data) + offset, w.cols);
            break;
        case MatrixType::F16:
            for (int j = 0; j < w.cols; ++j) out[j] = half_weight(data, offset + j);
            break;
        case MatrixType::I8:
            for (int j = 0; j < w.cols; ++j) out[j] = int8_weight(data, offset + j) * w.scales[token];
            break;
        }
    }

    void rms(Ptr out, const float* x, const float* weight, int n, float eps) override {
        scaled_norm(out, x, weight, n, eps, dot(x, x, n));
    }

    void residual_rms(Ptr sum, Ptr norm, const float* a, const float* b,
                      const float* weight, int n, float eps) override {
        float sum_squares = 0;
        for (int j = 0; j < n; ++j) {
            sum[j] = a[j] + b[j];
            sum_squares += sum[j] * sum[j];
        }
        scaled_norm(norm, sum, weight, n, eps, sum_squares);
    }

    void add(Ptr out, const float* a, const float* b, int n) override {
        for (int j = 0; j < n; ++j) out[j] = a[j] + b[j];
    }

    void rope(Ptr q, Ptr k, int nq, int nk, int hd, int pos, float theta) override {
        const int half = hd / 2;
        for (int j = 0; j < half; ++j) {
            const float angle = static_cast<float>(pos) /
                std::pow(theta, static_cast<float>(2 * j) / hd);
            const float c = std::cos(angle), s = std::sin(angle);
            auto rotate = [&](float* data, int heads) {
                for (int head = 0; head < heads; ++head) {
                    float* pair = data + static_cast<std::size_t>(head) * hd + j;
                    const float x = pair[0], y = pair[half];
                    pair[0] = x * c - y * s;
                    pair[half] = y * c + x * s;
                }
            };
            rotate(q, nq);
            rotate(k, nk);
        }
    }

    void attention(Ptr out, const float* q, const float* kc, const float* vc,
                   int nq, int nk, int hd, int steps) override {
        const auto stride = static_cast<std::size_t>(nk) * hd;
        const int group = nq / nk;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        scores_.resize(steps);
        for (int head = 0; head < nq; ++head) {
            const auto q_offset = static_cast<std::size_t>(head) * hd;
            const auto kv_offset = static_cast<std::size_t>(head / group) * hd;
            for (int t = 0; t < steps; ++t) {
                const float* k = kc + stride * t + kv_offset;
                scores_[t] = dot(q + q_offset, k, hd) * scale;
            }
            const float max_score = *std::max_element(scores_.begin(), scores_.end());
            float denom = 0;
            for (float& score : scores_) {
                score = std::exp(score - max_score);
                denom += score;
            }
            float* values = out + q_offset;
            std::fill_n(values, hd, 0.0f);
            for (int t = 0; t < steps; ++t) {
                const float p = scores_[t] / denom;
                const float* v = vc + stride * t + kv_offset;
                for (int j = 0; j < hd; ++j) values[j] += p * v[j];
            }
        }
    }

    void swiglu(Ptr out, const float* gate, const float* up, int n) override {
        for (int j = 0; j < n; ++j)
            out[j] = (gate[j] / (1.0f + std::exp(-gate[j]))) * up[j];
    }
};

}  // namespace

std::unique_ptr<Backend> make_cpu() { return std::make_unique<Cpu>(); }

}  // namespace qd
