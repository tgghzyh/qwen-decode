#pragma once

#include <cstddef>
#include <memory>

namespace qd {

using Ptr = float*;

enum class MatrixType { F32 = 0, F16 = 1, I8 = 2 };

// Packed row-major data. I8 uses one FP32 scale per output row.
struct Matrix {
    MatrixType type;
    const void* data;
    const float* scales;
    int rows, cols;
};

// Sizes count float elements unless explicitly named bytes. All data and
// scale pointers belong to this backend.
class Backend {
public:
    virtual ~Backend() = default;
    virtual Ptr alloc(std::size_t n) = 0;
    virtual void release(Ptr p) noexcept = 0;
    virtual void upload(Ptr dst, const float* host, std::size_t n) = 0;
    virtual void upload_bytes(void* dst, const void* host, std::size_t bytes) = 0;
    virtual void download(float* host, const float* src, std::size_t n) = 0;
    virtual void copy(Ptr dst, const float* src, std::size_t n) = 0;
    virtual void linear(Ptr out, const float* x, const float* weight,
                        const float* bias, int in, int out_dim) = 0;
    virtual void packed_linear(Ptr out, const float* x, const Matrix& w, const float* bias) = 0;
    // Apply the same weights and optional bias to contiguous token rows.
    virtual void packed_linear_batch(Ptr out, const float* x, const Matrix& w,
                                     const float* bias, int batch) {
        for (int token = 0; token < batch; ++token) {
            const auto t = static_cast<std::size_t>(token);
            packed_linear(out + t * w.rows, x + t * w.cols, w, bias);
        }
    }
    virtual void embedding(Ptr out, const Matrix& w, int token) = 0;
    virtual void rms(Ptr out, const float* x, const float* weight, int n, float eps) = 0;
    virtual void residual_rms(Ptr sum, Ptr norm, const float* a, const float* b,
                              const float* weight, int n, float eps) = 0;
    virtual void add(Ptr out, const float* a, const float* b, int n) = 0;
    virtual void rope(Ptr q, Ptr k, int nq, int nk, int hd, int pos, float theta) = 0;
    // kc and vc have layout [position, kv_head, head_dim].
    virtual void attention(Ptr out, const float* q, const float* kc, const float* vc,
                           int nq, int nk, int hd, int steps) = 0;
    virtual void swiglu(Ptr out, const float* gate, const float* up, int n) = 0;
    virtual void sync() = 0;
    virtual std::size_t free_device_bytes() { return 0; }
};

std::unique_ptr<Backend> make_cpu();
std::unique_ptr<Backend> make_cuda(bool native_matvec = false);

}  // namespace qd
