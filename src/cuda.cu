#include "qd/backend.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#ifdef QD_CUBLAS
#include <cublas_v2.h>
#endif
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

#ifdef QD_CUBLAS
void check_blas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed (cuBLAS status " +
                                 std::to_string(static_cast<int>(status)) + ")");
}
#endif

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
#ifdef QD_CUBLAS
    cublasHandle_t handle_{};
    Ptr gemm_workspace_ = nullptr;
    std::size_t gemm_capacity_ = 0;

    void reserve_gemm_workspace(std::size_t count) {
        if (count <= gemm_capacity_) return;
        Ptr next = alloc(count);
        release(gemm_workspace_);
        gemm_workspace_ = next;
        gemm_capacity_ = count;
    }
#endif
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
    explicit CudaBackend([[maybe_unused]] bool native_matvec) {
#ifdef QD_CUBLAS
        if (!native_matvec) check_blas(cublasCreate(&handle_), "cublasCreate");
#endif
    }
    ~CudaBackend() override {
        release(scores_);
#ifdef QD_CUBLAS
        release(gemm_workspace_);
        if (handle_) cublasDestroy(handle_);
#endif
    }

    Ptr alloc(std::size_t n) override {
        Ptr p = nullptr;
        check(cudaMalloc(&p, bytes(n)), "cudaMalloc");
        return p;
    }
    void release(Ptr p) noexcept override { if (p) cudaFree(p); }
    void upload(Ptr dst, const float* host, std::size_t n) override {
        upload_bytes(dst, host, bytes(n));
    }
    void upload_bytes(void* dst, const void* host, std::size_t byte_count) override {
        check(cudaMemcpy(dst, host, byte_count, cudaMemcpyHostToDevice), "upload");
    }
    void download(float* host, const float* src, std::size_t n) override {
        check(cudaMemcpy(host, src, bytes(n), cudaMemcpyDeviceToHost), "download");
    }
    void copy(Ptr dst, const float* src, std::size_t n) override {
        check(cudaMemcpyAsync(dst, src, bytes(n), cudaMemcpyDeviceToDevice), "device copy");
    }
    void sync() override { check(cudaStreamSynchronize(nullptr), "synchronize"); }
    std::size_t free_device_bytes() override {
        std::size_t available = 0, total = 0;
        check(cudaMemGetInfo(&available, &total), "query free device memory");
        return available;
    }

    void linear(Ptr out, const float* x, const float* weight, const float* bias,
                int in, int out_dim) override {
#ifdef QD_CUBLAS
        if (handle_) {
            // Row-major [out_dim, in] is column-major [in, out_dim] transposed.
            const float alpha = 1, beta = 0;
            check_blas(cublasSgemv(handle_, CUBLAS_OP_T, in, out_dim, &alpha, weight, in,
                                  x, 1, &beta, out, 1), "cublasSgemv");
            if (bias) add(out, out, bias, out_dim);
            return;
        }
#endif
        const int grid = blocks(out_dim, kernels::threads / 32);
        kernels::packed_matvec<<<grid, kernels::threads>>>(
            out, x, weight, nullptr, bias, out_dim, in);
        check(cudaGetLastError(), "native FP32 matvec");
    }
    void packed_linear(Ptr out, const float* x, const Matrix& w, const float* bias) override {
        const int grid = blocks(w.rows, kernels::threads / 32);
        switch (w.type) {
        case MatrixType::F32:
            linear(out, x, static_cast<const float*>(w.data), bias, w.cols, w.rows);
            return;
        case MatrixType::F16:
            kernels::packed_matvec<<<grid, kernels::threads>>>(
                out, x, static_cast<const __half*>(w.data), nullptr, bias, w.rows, w.cols);
            break;
        case MatrixType::I8:
            kernels::packed_matvec<<<grid, kernels::threads>>>(
                out, x, static_cast<const signed char*>(w.data), w.scales, bias, w.rows, w.cols);
            break;
        default:
            throw std::invalid_argument("Unsupported CUDA matrix format");
        }
        check(cudaGetLastError(), "packed matvec");
    }
    void packed_linear_batch(Ptr out, const float* x, const Matrix& w,
                             const float* bias, int batch) override {
#ifdef QD_CUBLAS
        const float alpha = 1, beta = 0;
        const auto count = static_cast<std::size_t>(batch) * w.rows;
        // Column-major views compute W^T X, with one output column per token.
        if (handle_ && batch > 1 && w.type == MatrixType::F32) {
            check_blas(cublasSgemm(handle_, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, batch,
                                   w.cols, &alpha, static_cast<const float*>(w.data), w.cols,
                                   x, w.cols, &beta, out, w.rows), "FP32 batched projection");
            if (bias) {
                kernels::add_row_bias<<<blocks(count), kernels::threads>>>(out, bias, w.rows, count);
                check(cudaGetLastError(), "batched projection bias");
            }
            return;
        }
        if (handle_ && batch > 1 && w.type == MatrixType::F16 &&
            batch <= std::numeric_limits<int>::max() / 2) {
            const auto inputs = static_cast<std::size_t>(batch) * w.cols;
            // Two half rows per input occupy one float of storage per element.
            // Both dot products share each K-block GEMM and accumulate in FP32.
            reserve_gemm_workspace(inputs + 2 * count + batch);
            auto* parts = reinterpret_cast<__half*>(gemm_workspace_);
            Ptr products = gemm_workspace_ + inputs;
            Ptr exponents = products + 2 * count;
            kernels::split_half_rows<<<blocks(batch, 1), kernels::threads>>>(
                parts, exponents, x, w.cols, batch);
            check(cudaGetLastError(), "split FP32 activation rows");
            cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
            // Bound K accumulation depth, independently summing partial results in FP32.
            const auto* weights = static_cast<const __half*>(w.data);
            for (int offset = 0; offset < w.cols;) {
                int width = std::min(1024, w.cols - offset);
                const float* beta_part = offset == 0 ? &beta : &alpha;
                status = cublasGemmEx(handle_, CUBLAS_OP_T, CUBLAS_OP_N,
                    w.rows, 2 * batch, width, &alpha, weights + offset, CUDA_R_16F, w.cols,
                    parts + offset, CUDA_R_16F, w.cols, beta_part, products, CUDA_R_32F, w.rows,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (status != CUBLAS_STATUS_SUCCESS) break;
                offset += width;
            }
            if (status != CUBLAS_STATUS_NOT_SUPPORTED && status != CUBLAS_STATUS_ARCH_MISMATCH) {
                check_blas(status, "FP16 batched projection");
                kernels::combine_half_rows<<<blocks(count), kernels::threads>>>(
                    out, products, exponents, bias, w.rows, count);
                check(cudaGetLastError(), "combine FP16 batched projection");
                return;
            }
        }
#endif
        Backend::packed_linear_batch(out, x, w, bias, batch);
    }
    void embedding(Ptr out, const Matrix& w, int token) override {
        const std::size_t offset = static_cast<std::size_t>(token) * w.cols;
        const int grid = blocks(w.cols);
        switch (w.type) {
        case MatrixType::F32:
            copy(out, static_cast<const float*>(w.data) + offset, w.cols);
            return;
        case MatrixType::F16:
            kernels::unpack_row<<<grid, kernels::threads>>>(
                out, static_cast<const __half*>(w.data) + offset, nullptr, w.cols);
            break;
        case MatrixType::I8:
            kernels::unpack_row<<<grid, kernels::threads>>>(
                out, static_cast<const signed char*>(w.data) + offset, w.scales + token, w.cols);
            break;
        default:
            throw std::invalid_argument("Unsupported CUDA embedding format");
        }
        check(cudaGetLastError(), "embedding lookup");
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

std::unique_ptr<Backend> make_cuda(bool native_matvec) {
    return std::make_unique<CudaBackend>(native_matvec);
}

} // namespace qd
