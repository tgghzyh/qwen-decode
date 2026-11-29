# qwen-decode · C++/CUDA 多模型推理框架

一个支持 **Qwen2 和 Llama 架构**的 C++17/CUDA 单卡推理框架。两个模型家族共用前向计算、KV Cache、CPU 和 CUDA 后端。权重矩阵可以按 FP32、FP16 或逐输出通道 INT8 驻留，激活、累加与 KV Cache 使用 FP32。Python 工具负责 safetensors 转换、官方分词器和数值对照，C++ 二进制可独立按 token ID 生成。

项目重点是显存受限时的单请求解码。以 Qwen2.5-0.5B-Instruct 为例，RTX 3080 上的 INT8 导出文件从 FP32 的 1.98 GB 缩至 0.50 GB。在 32 输入、32 输出时，解码从 236.0 增至 481.0 tok/s。固定文本的 80 个位置中，有 74 个位置的 top-1 预测与 FP32 相同。[多模型与量化实验](docs/weight-formats.md)

在 32 个输入 token、64 个输出 token 的单卡实验中，只对提示词末位计算词表分数，让 A10 的首 token 延迟从 **171.06 ms 降至 131.80 ms**，RTX 3080 从 **125.91 ms 降至 97.51 ms**。两条路径生成的 64 个 token 一致。[逐轮数据和测量口径](docs/measurements.md)

## 构建与第一次生成

下面的命令适用于 Linux shell。需要 CMake 3.18+、C++17 编译器和 Python 3。GPU 版本还需要支持目标显卡的 CUDA Toolkit。两张实测卡的计算能力都是 8.6。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DQD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --parallel 4
(cd build && ctest --output-on-failure)
```

CPU 构建使用 `cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release`，然后执行 `cmake --build build-cpu --parallel 4`。以下命令相应使用 `build-cpu/qwen-decode` 和 `--backend cpu`。基础 CTest 只用 Python 标准库，运行时也可以通过 `OMP_NUM_THREADS` 设置 CPU 线程数。

下载已验证的权重版本，导出一次后即可重复运行。示例使用 Python 3.12。原始 safetensors 约 0.99 GB，FP32 导出文件约 1.98 GB。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir models/qwen-hf
python tools/export.py models/qwen-hf models/qwen.qd
python tools/generate.py --engine build/qwen-decode --model models/qwen.qd --tokenizer models/qwen-hf \
  --backend cuda --chat --generate 16 --prompt 'What is two plus two? Answer with the number only.'
```

实机输出为 `4`。在导出命令末尾加入 `--dtype fp16` 或 `--dtype int8` 即可改变矩阵的驻留格式。引擎读取文件头选择计算路径。聊天入口套用官方聊天模板，按模型的结束标记截取显示内容。底层 CLI 使用固定生成长度，方便在相同工作量下对比性能。已有 token ID 时可以直接调用二进制。

```sh
build/qwen-decode --model models/qwen.qd --backend cuda --tokens 11,2,29,4 --generate 8
```

## 一个 token 怎样走过引擎

1. 加载器校验模型配置、权重格式、文件大小和上下文容量，再分块读入选定格式的矩阵。INT8 矩阵保留逐行缩放系数和字节编码，词嵌入只展开当前 token 对应的一行。共享输出权重的模型复用同一份词嵌入矩阵。[加载和前向代码](src/model.cpp)
2. 每层分别生成 Q、K、V，Qwen2 读取投影偏置，TinyLlama 使用无偏置投影。在 Q、K 上按前后半维度配对做 RoPE，再按配置将查询头映射到 KV 头。K、V 写入本层缓存的当前行。随后执行注意力输出投影、残差连接、RMSNorm 和 SwiGLU 前馈网络。[CUDA 后端](src/cuda.cu) · [CUDA 内核](src/cuda_kernels.cuh)
3. 每个提示词位置都要构建 KV Cache。默认只对最后一个提示词位置做最终归一化、词表投影和分数回传。生成阶段每步在 CPU 上从全词表分数里选出最大值，下一个 token 接着使用同一个缓存。传入 `--project-all` 可以测量每个提示词位置都做投影的基线。[命令行入口](src/main.cpp)

当前版本使用 batch size 1、顺序 prefill、连续 KV Cache 和贪心生成。给定上下文容量后，缓存占用为 `2 × 层数 × 容量 × KV 头数 × 头维度 × 4` 字节。对 Qwen2.5-0.5B，每个缓存位置占 24 KiB。`--context` 默认按本次输入与生成长度分配。

GPU 的 FP32 矩阵向量乘法默认调用 cuBLAS。添加运行参数 `--matvec native` 使用项目的 FP32 内核，或在配置 CMake 时传入 `-DQD_CUBLAS=OFF` 构建独立 CUDA 路径。FP16 和 INT8 使用各自的权重加载与 FP32 累加内核。

## 验证与复现

```sh
# 两个模型家族各自覆盖共享与独立的输出权重
python tools/verify.py --engine build/qwen-decode --backend cuda

# 对照真实权重，检查每个位置的全词表 logits 和贪心输出
python tools/verify.py --engine build/qwen-decode --backend cuda --checkpoint models/qwen-hf --model models/qwen.qd

# 分别测量提示词投影策略、残差归一化融合、独立 CUDA 算子
python tools/benchmark.py --engine build/qwen-decode --model models/qwen.qd --compare projection
python tools/benchmark.py --engine build/qwen-decode --model models/qwen.qd --compare fusion
build/qd-norm-bench
```

参考程序用 PyTorch FP32 运行对应的 Hugging Face 模型，关闭 KV Cache，每次生成后重新计算完整前缀。低精度正确性验证使用独立重建的同精度权重。另一个实验固定输入，与原始 FP32 模型逐位置比较，衡量量化本身造成的偏差。[权重格式、复现命令与实测结果](docs/weight-formats.md)

## 代码与模型许可

项目代码使用 MIT 许可证。模型权重与分词器由相应模型仓库分发。[代码许可](LICENSE) · [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) · [TinyLlama-1.1B](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
