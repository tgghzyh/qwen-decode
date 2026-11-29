# 数值验证与单卡基准

本页记录初版提交 `1125ec2` 的 Qwen2.5-0.5B-Instruct 实验。两台 GPU 机器分别构建可执行文件，独立导出同一版本的权重。本页的性能结果均为 batch size 1、FP32 下的单进程测量。[新版多模型与量化实验](weight-formats.md)

| 环境 | 系统 | 工具链 | 参考运行时 |
| --- | --- | --- | --- |
| NVIDIA A10 | Ubuntu 26.04 | GCC 15.2、CUDA 13.1、驱动 580.178.04 | PyTorch 2.14.0+cu130、Transformers 5.22.2 |
| GeForce RTX 3080 | Ubuntu 22.04.5 | GCC 11.4、CUDA 13.0、驱动 580.178.04 | PyTorch 2.14.0+cu130、Transformers 5.22.2 |
| Windows CPU | Windows、MinGW UCRT | GCC 15.2、Python 3.12.10 | PyTorch 2.9.1、Transformers 4.57.3 |

两张 GPU 均针对 `sm_86` 构建。Linux 节点复用了已有的 Python 环境，Windows 环境位于项目所列依赖版本范围内。C++ 二进制仅在 CUDA 后端使用 CUDA Runtime 和 cuBLAS。

| 文件 | SHA-256 |
| --- | --- |
| 官方 `model.safetensors` | `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` |
| 导出的 FP32 权重 | `20296195acfc3423c7102b4f98559b1d6f6f18ce2a282078d75c2c02898c0878` |

[固定版本的官方权重与配置](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)

## 数值验证

对照模型在 CPU 上运行 FP32 eager attention，关闭 KV Cache。C++ 引擎在每个输入位置比较完整词表的 logits，生成阶段继续比较每个位置的分数和贪心 token。脚本另起进程，验证默认提示词末位投影策略返回同样的 token。下表为融合与未融合两条运行路径中的最大绝对误差。官方权重的逐元素判据为 `abs(observed - expected) <= 0.001 + 0.0001 * abs(expected)`。

| 后端 | 输入 / 生成 token | 比较位置 × 词表 | 最大绝对误差 | 两条投影路径的贪心输出 |
| --- | --- | --- | --- | --- |
| Windows CPU | 8 / 4 | 11 × 151,936 | 1.62 × 10⁻⁴ | 全部一致 |
| A10、RTX 3080 各自验证 | 8 / 4 | 11 × 151,936 | 7.36 × 10⁻⁵ | 全部一致 |
| A10、RTX 3080 各自验证 | 257 / 2 | 258 × 151,936 | 1.32 × 10⁻⁴ | 全部一致 |

第一枚生成 token 由最后一个输入位置预测，因此比较位置数为输入长度加生成长度减一。长用例跨过了 CUDA softmax 的 256 线程块宽度。复现长用例时，沿用 README 的模型路径。

```sh
ids=$(python -c 'print(",".join((["11","2","29","4","7","3","54","15"]*33)[:257]))')
python tools/verify.py --engine build/qwen-decode --backend cuda --checkpoint models/qwen-hf \
  --model models/qwen.qd --tokens "$ids" --generate 2
```

微型模型额外覆盖共享与独立输出权重、分片 safetensors、非零 Q/K/V 偏置。基础 CTest 含 7 个用例组，覆盖缓存复用、逐 token 生成与前缀重放、融合路径、提示词投影策略、损坏的权重、非法输入和输入文件保护。Windows CPU 和两台 Linux 机器均已运行 CTest。[CPU 原始结果](../results/windows-cpu/) · [A10 原始结果](../results/a10/) · [RTX 3080 原始结果](../results/rtx3080/)

## 提示词末位投影

固定 32 个提示 token，生成 64 个 token。脚本依次执行优化、基线、基线、优化四个块。每个块使用新的进程加载权重，预热一条完整序列，再运行三次，每个模式取六次测量的中位数。四个块的输出 token 均经过一致性检查。

| GPU | 全部提示位置投影 TTFT | 仅末位投影 TTFT | 降幅 |
| --- | ---: | ---: | ---: |
| A10 | 171.06 ms | 131.80 ms | 22.95% |
| RTX 3080 | 125.91 ms | 97.51 ms | 22.56% |

TTFT 从处理首个输入 token 开始，到选出首个生成 token 结束。计时包括计算、相应的分数回传和 CPU 端 argmax。分词、权重加载和进程启动在计时范围外。两组使用同样的顺序 prefill 和融合归一化。该优化省下了前 31 个位置的最终 RMSNorm、151,936 行输出矩阵投影和分数回传。[A10 每次测量](../results/a10/projection.json) · [RTX 3080 每次测量](../results/rtx3080/projection.json)

## 残差加法与 RMSNorm 融合

微基准在模型的隐藏维度 896 上测量。在每种路径预热 100 次后，交替计时 11 轮，每轮 1,000 次操作。每轮前后同步 CUDA 流，以墙钟时间除以操作次数后取中位数，包含主机提交内核的开销。两条路径在计时前均与 CPU 参考值核对。端到端基准继续使用 32 输入、64 输出和末位投影策略，每次只切换融合开关。

| GPU | 独立加法与 RMSNorm | 融合算子 | 算子加速比 | 未融合 / 融合 decode | 融合 ITL |
| --- | ---: | ---: | ---: | ---: | ---: |
| A10 | 5.177 µs | 3.410 µs | 1.52× | 173.17 / 174.13 tok/s | 5.743 ms |
| RTX 3080 | 4.935 µs | 2.892 µs | 1.71× | 232.71 / 234.33 tok/s | 4.268 ms |

ITL 为首个生成 token 之后的总耗时除以 63，decode tok/s 为中位 ITL 的倒数（换算到秒）。这组测量中融合对端到端 decode 吞吐的差异低于 1%。单算子少了一次内核启动，整个 token 仍须完成各层矩阵乘法、attention、词表投影和分数回传。短序列、单并发的测量仅对应此工作量。[A10 算子](../results/a10/norm.json) · [A10 端到端](../results/a10/decode.json) · [RTX 3080 算子](../results/rtx3080/norm.json) · [RTX 3080 端到端](../results/rtx3080/decode.json)
