# Reproducing the Qwen2.5-7B prefill comparison

Use a Linux host with the CUDA toolkit and an idle GPU with enough memory for the FP16 weights, cache, and scratch space. Run the commands from the repository root. The Qwen2.5-7B-Instruct checkpoint revision used for the original measurements is `a09a35458c702b33eeacc393d103063234e8bc28`. The [weight-format notes](weight-formats.md) describe export and verification.

```bash
export MODEL=/path/to/qwen7-fp16.qd
export GPU=0
nvidia-smi -i "$GPU"
sha256sum "$MODEL"
# Expected SHA256 for the original FP16 export
# 9fcb2e17021ec43f4516e1b19722128137f087f0a2a822586a75b49087cc329f
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DQD_CUDA=ON -DQD_CUBLAS=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cuda --parallel 4
ctest --test-dir build-cuda --output-on-failure
python3 tools/prefill_benchmark.py --engine build-cuda/qwen-decode --gpu "$GPU" --model "$MODEL" \
    --lengths 32 128 512 1024 1 2 4 8 16 --chunks 32 1 --output results/prefill-a10/chunks.json
python3 tools/prefill_benchmark.py --engine build-cuda/qwen-decode --gpu "$GPU" --model "$MODEL" \
    --lengths 1 2 3 4 --chunks 1 32 --repeat 5 --output results/prefill-a10/short-refinement.json
```

The A10 uses architecture 86. For a pre-change control, build commit `c82600fe811e05422b6507cd16c6fc6db1f1730e` in a separate worktree with the same compiler and build options. Pass the resulting binary to the new harness.

```bash
python3 tools/prefill_benchmark.py --engine /path/to/base/build-cuda/qwen-decode --legacy \
    --gpu "$GPU" --model "$MODEL" --lengths 32 128 512 1024 --output results/prefill-a10/baseline.json
```

Each process uses batch size one, performs one full warmup and then measures three sequences with 32 output tokens each. Default input lengths are 1, 2, 4, 8, 16, 32, 128, 512 and 1024. The prompt repeats the same 32-token Qwen probe and truncates it to the specified length. Chunk order alternates across lengths. The JSON file contains the exact input and final generated IDs, per-run TTFT and mean inter-token latency, the engine's device-free-memory delta, and the highest per-process GPU memory reading observed during polling. Polls are separated by 100 ms plus the duration of each NVML query via `nvidia-smi`. Brief allocation peaks can occur between samples.

For a kernel profile, use one output token and disable the benchmark loop. This runs one prompt and selects the first token, with zero autoregressive decode steps. Set `CUDA_VISIBLE_DEVICES` to the physical GPU checked above. Inspect each kernel summary alongside the separate warmed wall-clock measurements.

```bash
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
export BASE_ENGINE=/path/to/base/build-cuda/qwen-decode
tokens="$(python3 -c 'from tools.prefill_benchmark import PROBE; print(",".join(map(str, PROBE * 16)))')"
mkdir -p results/prefill-a10
for mode in baseline chunk32; do
    prefix="results/prefill-a10/$mode"
    if [ "$mode" = baseline ]; then
        engine="$BASE_ENGINE"
        opts=()
    else
        engine=build-cuda/qwen-decode
        opts=(--prefill-chunk 32)
    fi
    nsys profile --sample=none --cpuctxsw=none --trace=cuda -o "$prefix" \
        "$engine" --backend cuda --model "$MODEL" --tokens "$tokens" --generate 1 "${opts[@]}"
    nsys stats --report cuda_gpu_kern_sum --format csv --output "$prefix" "$prefix.nsys-rep"
done
```

The trace spans the process, including CUDA initialization and weight upload. The kernel report sums GPU kernel activity. It omits host work and DMA transfer time.

Nsight Systems 2025.5.2 recorded the following GPU activity on an A10 for the 512-token prompt. Both executables selected token 4498. Times are sums over a single profiled request.

| Kernel group | Scalar time (ms) | Chunk 32 time (ms) | Scalar launches | Chunk 32 launches |
| --- | ---: | ---: | ---: | ---: |
| Projections including final vocabulary projection | 14,069.5 | 837.5 | 100,353 | 29,121 |
| Attention scores, softmax and value reduction | 475.9 | 294.0 | 43,008 | 43,008 |
| RMSNorm including fused residual | 345.7 | 226.2 | 28,673 | 28,673 |
| Embedding, RoPE, additions and SwiGLU | 110.0 | 38.4 | 43,520 | 15,744 |
| **All kernels** | **15,001.1** | **1,396.2** | **215,554** | **116,546** |

Projection accounted for 93.8% of scalar GPU kernel time and 60.0% after batching. The batched figure includes the activation split, GEMMs, cuBLAS split-K reductions, output combination and final GEMV. Attention still launched three kernels per token per layer and accounted for 21.1% of batched GPU kernel time. [Scalar kernel summary](../results/prefill-a10/baseline_cuda_gpu_kern_sum.csv) · [Chunk 32 kernel summary](../results/prefill-a10/chunk32_cuda_gpu_kern_sum.csv)

### Choosing the FP16 batched projection

The 66-token accuracy probe covered 10,036,224 logits. The GPU baseline used one FP32-activation GEMV per token. Every variant matched its 66 per-position top choices and eight generated tokens. The comparison below counts logits exceeding `1e-3 + 1e-4 * abs(scalar)`. The timing probe ran on an A10 with the 512-token prompt above and two output tokens, using one warmup and three measured requests per binary. It used the same driver and weight file for all four implementations.

| Projection (32 tokens per chunk) | TTFT, three runs (ms) | Median (ms) | Max absolute logit difference vs. scalar | Outside tolerance |
| --- | --- | ---: | ---: | ---: |
| [Full-K cuBLAS GEMM](../results/prefill-a10/qwen7-accuracy-initial.json) | 1232.3, 1233.1, 1233.3 | 1233.1 | 0.001653 | 2 |
| [cuBLAS GEMM with K blocks of up to 1024](../results/prefill-a10/qwen7-accuracy-kblock.json) | 1468.3, 1468.7, 1466.8 | 1468.3 | 0.000200 | 0 |
| [cuBLAS pedantic computation](../results/prefill-a10/qwen7-accuracy-pedantic.json) | 2505.5, 2506.1, 2511.3 | 2506.1 | 0.000099 | 0 |
| [Handwritten CUDA tile preserving scalar summation order](../results/prefill-a10/qwen7-accuracy-exact-tile.json) | 6717.8, 6715.2, 6715.9 | 6715.9 | 0 | 0 |

The selected path scales each activation row by a power of two, splits each FP32 value into an FP16 high part and FP16 rounding residual, and computes both dot products together. The first GEMM initializes the FP32 output. Later K blocks add their partial products in FP32. The last kernel combines the two parts, reverses the scale, and adds the output bias. The K bound reduced the observed error while retaining tensor-core GEMM on the tested A10.

### Replaying the full-vocabulary comparison

The timing build used CUDA 13.1.115, compute capability 8.6, driver 580.178.04, Release mode and cuBLAS. The independent reference ran with PyTorch 2.10.0+cu128, Transformers 5.22.2 and NumPy 2.5.4. It used CPU FP32 eager attention with caching disabled. The verifier rounds each source weight matrix to the precision stored in the export before evaluating it.

```bash
export CHECKPOINT=/path/to/Qwen2.5-7B-Instruct
export BASE_ENGINE=/path/to/base/build-cuda/qwen-decode
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
for report in qwen7-accuracy-kblock qwen7-accuracy-kblock-129 qwen7-accuracy-kblock-257; do
    ids=$(python3 -c 'import json,sys; print(",".join(map(str,json.load(open(sys.argv[1]))["prompt_ids"])))' \
        "results/prefill-a10/$report.json")
    python3 tools/compare_prefill.py --engine build-cuda/qwen-decode --baseline-engine "$BASE_ENGINE" \
        --backend cuda --model "$MODEL" --checkpoint "$CHECKPOINT" --tokens "$ids" \
        --prefill-chunk 32 --generate 8 --atol 0.001 --rtol 0.0001
done
```

The checker compares every prompt position and vocabulary entry against both references. A separate generation call compares eight-token continuations with the logits dump disabled. The 129- and 257-token histories end with a single-token chunk.
