#include "qd/backend.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#include "cuda_kernels.cuh"

namespace qd {
namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void check_blas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed (cuBLAS status " +
                                 std::to_string(static_cast<int>(status)) + ")");
}

std::size_t bytes(std::size_t n) {
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::overflow_error("CUDA allocation size overflow");
    return n * sizeof(float);
}

// Grid-stride loops also handle element counts beyond a single grid.
int blocks(std::size_t n, int items_per_block = kernels::threads) {
    return static_cast<int>(std::min<std::size_t>(65535, 1 + (n - 1) / items_per_block));
}

class CudaBackend final : public Backend {
    cublasHandle_t handle_{};
    Ptr scores_ = nullptr;
    std::size_t score_capacity_ = 0;

    void reserve_scores(std::size_t n) {
        if (n <= score_capacity_) return;
        const std::size_t next = std::max(n, score_capacity_ * 2);
        Ptr p = alloc(next);
        release(scores_);
        scores_ = p;
        score_capacity_ = next;
    }

public:
    CudaBackend() { check_blas(cublasCreate(&handle_), "cublasCreate"); }
    ~CudaBackend() override {
        release(scores_);
        cublasDestroy(handle_);
    }

    Ptr alloc(std::size_t n) override {
        Ptr p = nullptr;
        check(cudaMalloc(&p, bytes(n)), "cudaMalloc");
        return p;
    }
    void release(Ptr p) noexcept override { if (p) cudaFree(p); }
    void upload(Ptr dst, const float* host, std::size_t n) override {
        check(cudaMemcpy(dst, host, bytes(n), cudaMemcpyHostToDevice), "upload");
    }
    void download(float* host, const float* src, std::size_t n) override {
        check(cudaMemcpy(host, src, bytes(n), cudaMemcpyDeviceToHost), "download");
    }
    void copy(Ptr dst, const float* src, std::size_t n) override {
        check(cudaMemcpyAsync(dst, src, bytes(n), cudaMemcpyDeviceToDevice), "device copy");
    }
    void sync() override { check(cudaStreamSynchronize(nullptr), "synchronize"); }

    void linear(Ptr out, const float* x, const float* weight, const float* bias,
                int in, int out_dim) override {
        // Row-major [out_dim, in] is column-major [in, out_dim] transposed.
        const float alpha = 1, beta = 0;
        check_blas(cublasSgemv(handle_, CUBLAS_OP_T, in, out_dim, &alpha, weight, in,
                              x, 1, &beta, out, 1), "cublasSgemv");
        if (bias) add(out, out, bias, out_dim);
    }
    void rms(Ptr out, const float* x, const float* weight, int n, float eps) override {
        kernels::normalize<false><<<1, kernels::threads>>>(out, nullptr, x, nullptr, weight, n, eps);
        check(cudaGetLastError(), "RMSNorm");
    }
    void residual_rms(Ptr sum, Ptr norm, const float* a, const float* b,
                      const float* weight, int n, float eps) override {
        kernels::normalize<true><<<1, kernels::threads>>>(norm, sum, a, b, weight, n, eps);
        check(cudaGetLastError(), "fused residual RMSNorm");
    }
    void add(Ptr out, const float* a, const float* b, int n) override {
        kernels::add<<<blocks(n), kernels::threads>>>(out, a, b, n);
        check(cudaGetLastError(), "add");
    }
    void swiglu(Ptr out, const float* gate, const float* up, int n) override {
        kernels::swiglu<<<blocks(n), kernels::threads>>>(out, gate, up, n);
        check(cudaGetLastError(), "SwiGLU");
    }
    void rope(Ptr q, Ptr k, int nq, int nk, int hd, int pos, float theta) override {
        const std::size_t pairs = (static_cast<std::size_t>(nq) + nk) * (hd / 2);
        kernels::rotate<<<blocks(pairs), kernels::threads>>>(q, k, nq, nk, hd, pos, theta);
        check(cudaGetLastError(), "RoPE");
    }
    void attention(Ptr out, const float* q, const float* kc, const float* vc,
                   int nq, int nk, int hd, int steps) override {
        const std::size_t count = static_cast<std::size_t>(nq) * steps;
        reserve_scores(count);
        kernels::scores<<<blocks(count, kernels::threads / 32), kernels::threads>>>(
            scores_, q, kc, nq, nk, hd, steps);
        check(cudaGetLastError(), "attention dot products");
        kernels::softmax<<<nq, kernels::threads>>>(scores_, steps);
        check(cudaGetLastError(), "attention softmax");
        kernels::gather_values<<<blocks(static_cast<std::size_t>(nq) * hd), kernels::threads>>>(
            out, scores_, vc, nq, nk, hd, steps);
        check(cudaGetLastError(), "attention value reduction");
    }
};
} // namespace

std::unique_ptr<Backend> make_cuda() { return std::make_unique<CudaBackend>(); }

} // namespace qd
