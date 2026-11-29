# 多模型与低精度权重实验

同一套 C++ 运行时分别加载 Qwen2.5-0.5B-Instruct、TinyLlama-1.1B-Chat-v1.0 和 Qwen2.5-7B-Instruct。模型通过同一命令入口运行，家族、维度、权重绑定关系和矩阵格式由模型头决定。Qwen 的 Q/K/V 投影带有偏置，TinyLlama 的投影无偏置。权重在运行时维持导出格式。

## 7B 在消费级显卡上运行

Qwen2.5-7B 的 INT8 导出文件为 **7,623,395,384 字节**。在单张 **10 GB RTX 3080** 上，以 32 个输入 token 生成 32 个 token，decode 中位数为 **78.2 tok/s**，ITL 为 **12.79 ms**。在 A10 上，相同工作量下从 FP16 权重切换为 INT8，decode 从 **31.7** 增至 **55.5 tok/s**。模型的激活、KV Cache 和点积累加均使用 FP32。[7B 原始测量、权重哈希及对照输出](../results/formats/qwen7/)

## 固定工作量测量

| 模型 | 单卡 | 矩阵格式 | 导出文件 GB | 可用显存降幅 GiB | TTFT ms | ITL ms | Decode tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | A10 | FP32 | 1.98 | 1.98 | 132.0 | 5.73 | 174.6 |
| Qwen2.5-0.5B | A10 | FP16 | 0.99 | 1.05 | 82.7 | 3.54 | 282.2 |
| Qwen2.5-0.5B | A10 | INT8 | 0.50 | 0.60 | 60.1 | 2.61 | 383.3 |
| Qwen2.5-0.5B | RTX 3080 | FP32 | 1.98 | 1.98 | 97.3 | 4.24 | 236.0 |
| Qwen2.5-0.5B | RTX 3080 | FP16 | 0.99 | 1.05 | 63.1 | 2.75 | 363.7 |
| Qwen2.5-0.5B | RTX 3080 | INT8 | 0.50 | 0.60 | 47.6 | 2.08 | 481.0 |
| TinyLlama-1.1B | A10 | FP32 | 4.40 | 4.10 | 284.4 | 9.56 | 104.6 |
| TinyLlama-1.1B | A10 | FP16 | 2.20 | 2.05 | 163.4 | 5.52 | 181.0 |
| TinyLlama-1.1B | A10 | INT8 | 1.10 | 1.10 | 102.3 | 3.49 | 286.5 |
| TinyLlama-1.1B | RTX 3080 | FP32 | 4.40 | 4.10 | 207.9 | 7.00 | 142.9 |
| TinyLlama-1.1B | RTX 3080 | FP16 | 2.20 | 2.05 | 119.1 | 4.05 | 246.7 |
| TinyLlama-1.1B | RTX 3080 | INT8 | 1.10 | 1.10 | 77.3 | 2.66 | 376.0 |
| Qwen2.5-7B | A10 | FP16 | 15.23 | 14.34 | 926.8 | 31.55 | 31.7 |
| Qwen2.5-7B | A10 | INT8 | 7.62 | 7.30 | 526.0 | 18.03 | 55.5 |
| Qwen2.5-7B | RTX 3080 | INT8 | 7.62 | 7.30 | 371.6 | 12.79 | 78.2 |

每次取固定双语文本按模型自身分词后的前 32 个 token，固定输出 32 个 token，batch size 为 1。每种格式执行两个进程块，第二遍逆序。每个块先预热一次，再测三次，表中给出六次测量中位数。TTFT 从处理提示词到选出首 token。ITL 从第二个输出 token 起计时，decode tok/s 为中位 ITL 的倒数。权重加载与分词在计时区间外。在同一格式的两块之间检查了输出 ID 的一致性。

显存列是在同一设备上用 `cudaMemGetInfo` 测到的差值，采样点为创建后端之后、加载模型之前，以及第一次完整预热之后。差值包含权重、缓存、运行时工作区及分配器开销。文件大小按十进制 GB 计算，显存按二进制 GiB 计算。FP32 使用默认 cuBLAS 路径，低精度格式使用项目内核。这里的速度差同时反映权重存储格式及对应实现。

0.5B 与 1.1B 的 A10 使用 CUDA 13.1，RTX 3080 使用 CUDA 13.0。7B 的两张卡均在 CUDA 13.1 的同一台主机分别运行。驱动均为 580.178.04，目标架构为 `sm_86`。[A10 原始数据](../results/formats/a10/) · [RTX 3080 原始数据](../results/formats/rtx3080/)

## 区分实现误差和量化误差

**实现正确性。** 对照程序从原始 safetensors 构造 Hugging Face 模型。在验证 FP16 时，将各权重矩阵先舍入到 FP16 再展开到 FP32。在验证 INT8 时，NumPy 独立计算逐行量化值并展开到 FP32，随后禁用 KV Cache 计算参考分数。分别验证融合和未融合路径的全词表 logits、贪心输出及跳过提示词中间投影后的输出。Qwen2.5-0.5B 与 TinyLlama-1.1B 的两张 GPU 均验证了三种精度。7B 在 RTX 3080 验证了 INT8，在 A10 验证了低精度路径。[验证实现](../tools/verify.py)

**相对原始 FP32 的变化。** 另用固定、相同的 token 历史逐位置对照，避免两种精度在先前选出不同 token 后的上下文差异。RTX 3080 上，Qwen2.5-0.5B 的 FP16 与 FP32 在 80/80 个位置预测相同，INT8 为 74/80，INT8 的全词表平均绝对分数差为 0.1413。TinyLlama-1.1B 的 FP16 为 109/109，INT8 为 106/109，INT8 的平均绝对差为 0.0573。样本是脚本里的一段固定文本，7B 的记录只覆盖同精度参考验证与性能，模型在完整任务数据集上的质量需要另行测量。[固定文本及指标计算](../tools/compare_formats.py)

## 权重格式

- `QDECODE1` 保持初版 Qwen2 FP32 的字节布局。`QDECODE2` 在原头部后增加两个小端 uint32，分别表示模型家族（0 为 Qwen2，1 为 Llama）和二维矩阵格式（0 为 FP32，1 为 FP16，2 为 INT8）。
- 二维权重以行优先顺序存储。INT8 矩阵先保存每个输出行的 FP32 scale，再保存有符号字节。对非零行使用 `scale = max(abs(row)) / 127`，按最近偶数舍入并限制到 [-127, 127]。全零行的 scale 为 1。偏置和归一化向量始终为 FP32。
- CUDA 的 INT8 GEMV 从压缩矩阵读取有符号字节，与 FP32 激活做点积，在归约后乘行缩放。FP16 GEMV 读取半精度元素并在 FP32 中累加。两条路径都支持列数不满足向量加载对齐条件的矩阵。官方文件在预处理阶段经 safetensors 导出。
- 支持验证过的全注意力、完整头维度、未缩放 RoPE 的稠密模型。导出时会检查家族、维度、注意力配置和张量形状。运行时按配置校验整个权重文件长度再分配内存。[导出器](../tools/export.py) · [CPU 后端](../src/cpu.cpp) · [CUDA 内核](../src/cuda_kernels.cuh)

## 复现实验

按 README 构建 CUDA 后端并激活 Python 环境。以下版本号固定了实验使用的权重。

| 模型 | 固定版本 |
| --- | --- |
| Qwen2.5-0.5B-Instruct | [7ae5576](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) |
| TinyLlama-1.1B-Chat-v1.0 | [fe8a4ea](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/tree/fe8a4ea1ffedaf415f4da2f062534de366a451e6) |
| Qwen2.5-7B-Instruct | [a09a354](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) |

```sh
hf download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --revision fe8a4ea1ffedaf415f4da2f062534de366a451e6 --local-dir models/llama-hf
for fmt in fp32 fp16 int8; do
  python tools/export.py models/llama-hf "models/llama-$fmt.qd" --dtype "$fmt"
  python tools/verify.py --engine build/qwen-decode --backend cuda --dtype "$fmt" \
    --checkpoint models/llama-hf --model "models/llama-$fmt.qd"
done
python tools/compare_formats.py --engine build/qwen-decode --tokenizer models/llama-hf \
  --fp32 models/llama-fp32.qd --fp16 models/llama-fp16.qd --int8 models/llama-int8.qd
```

在 10 GB RTX 3080 上复现 7B 实验时只需导出一种格式。

```sh
hf download Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --local-dir models/qwen7-hf
python tools/export.py models/qwen7-hf models/qwen7-int8.qd --dtype int8
python tools/generate.py --engine build/qwen-decode --backend cuda --tokenizer models/qwen7-hf \
  --model models/qwen7-int8.qd --chat --generate 8 --prompt 'What is two plus two? Answer with the number only.'
python tools/compare_formats.py --engine build/qwen-decode --tokenizer models/qwen7-hf \
  --int8 models/qwen7-int8.qd --timings-only
```

CPU 测试可用 `ctest` 运行。安装 Python 依赖后，可以执行 `python tests/test_export.py` 独立检查 INT8 字节编码、零行及舍入。Windows CPU 的真实权重对照覆盖 Qwen2.5-0.5B 的三种格式，两个家族的共享及独立输出权重还使用了微型模型测试。[Windows CPU 原始数据](../results/formats/windows-cpu/)
