#pragma once

#include <cstddef>
#include <memory>

namespace qd {

using Ptr = float*;

// All sizes count float elements. Pointers belong to this backend. Matrices
// are row-major and activations are contiguous single-token vectors.
class Backend {
public:
    virtual ~Backend() = default;
    virtual Ptr alloc(std::size_t n) = 0;
    virtual void release(Ptr p) noexcept = 0;
    virtual void upload(Ptr dst, const float* host, std::size_t n) = 0;
    virtual void download(float* host, const float* src, std::size_t n) = 0;
    virtual void copy(Ptr dst, const float* src, std::size_t n) = 0;
    virtual void linear(Ptr out, const float* x, const float* weight,
                        const float* bias, int in, int out_dim) = 0;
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
};

std::unique_ptr<Backend> make_cpu();
std::unique_ptr<Backend> make_cuda();

}  // namespace qd
