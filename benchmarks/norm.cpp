#include "qd/backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

constexpr int width = 896;
constexpr float epsilon = 1e-6f;
constexpr int warmup = 100;
constexpr int iterations = 1000;
constexpr int rounds = 11;

void run() {
    auto gpu = qd::make_cuda();
    auto release = [&](float* p) { gpu->release(p); };
    std::unique_ptr<float, decltype(release)> storage(gpu->alloc(5 * width), release);
    auto* a = storage.get();
    auto* b = a + width;
    auto* weight = b + width;
    auto* residual = weight + width;
    auto* norm = residual + width;
    std::vector<float> host_a(width), host_b(width), host_weight(width);
    std::vector<float> ref_sum(width), actual_sum(width), actual_norm(width);
    double squares = 0;
    for (int i = 0; i < width; ++i) {
        host_a[i] = std::sin(0.03f * i);
        host_b[i] = std::cos(0.07f * i);
        host_weight[i] = 1.0f + 0.25f * std::sin(0.11f * i);
        ref_sum[i] = host_a[i] + host_b[i];
        squares += static_cast<double>(ref_sum[i]) * ref_sum[i];
    }
    const double inv = 1.0 / std::sqrt(squares / width + epsilon);
    gpu->upload(a, host_a.data(), width);
    gpu->upload(b, host_b.data(), width);
    gpu->upload(weight, host_weight.data(), width);

    const auto separate = [&] {
        gpu->add(residual, a, b, width);
        gpu->rms(norm, residual, weight, width, epsilon);
    };
    const auto fused = [&] {
        gpu->residual_rms(residual, norm, a, b, weight, width, epsilon);
    };
    double max_error = 0;
    const auto verify = [&](auto operation) {
        operation();
        gpu->download(actual_sum.data(), residual, width);
        gpu->download(actual_norm.data(), norm, width);
        for (int i = 0; i < width; ++i) {
            double sum_error = std::abs(static_cast<double>(actual_sum[i]) - ref_sum[i]);
            double norm_error = std::abs(actual_norm[i] - ref_sum[i] * inv * host_weight[i]);
            if (!(sum_error <= 1e-6 && norm_error <= 1e-5))
                throw std::runtime_error("GPU outputs differ from residual/RMSNorm reference");
            max_error = std::max({max_error, sum_error, norm_error});
        }
    };
    verify(separate);
    verify(fused);
    for (int i = 0; i < warmup; ++i) {
        separate();
        fused();
    }

    // One synchronized wall-clock interval per block of operations includes
    // CPU launch overhead and GPU work. Allocation and transfers precede it.
    const auto time_block = [&](auto operation) {
        gpu->sync();
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) operation();
        gpu->sync();
        return std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - start).count() / iterations;
    };
    std::vector<double> baseline_us, fused_us;
    for (int round = 0; round < rounds; ++round) {
        if (round % 2 == 0) {
            baseline_us.push_back(time_block(separate));
            fused_us.push_back(time_block(fused));
        } else {
            fused_us.push_back(time_block(fused));
            baseline_us.push_back(time_block(separate));
        }
    }
    std::sort(baseline_us.begin(), baseline_us.end());
    std::sort(fused_us.begin(), fused_us.end());
    std::cout << std::setprecision(8)
              << "{\"width\":" << width << ",\"warmup_per_variant\":" << warmup
              << ",\"iterations_per_round\":" << iterations << ",\"rounds\":" << rounds
              << ",\"unfused_median_us\":" << baseline_us[rounds / 2]
              << ",\"fused_median_us\":" << fused_us[rounds / 2]
              << ",\"max_reference_abs_error\":" << max_error << "}\n";
}

} // namespace

int main() {
    try {
        run();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
