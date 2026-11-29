# qwen-decode

一个用 C++17 和 CUDA 实现的单请求语言模型推理引擎。输入一段文本，使用公开的 **Qwen2.5-0.5B-Instruct** 权重逐 token 生成回答。前向计算、KV Cache 和贪心解码均在本项目实现，矩阵向量乘法使用 cuBLAS。Python 工具负责权重转换、分词和对照测试。[官方模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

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

实机输出为 `4`。聊天入口套用官方聊天模板，按模型的结束标记截取显示内容。底层 CLI 使用固定生成长度，方便在相同工作量下对比性能。已有 token ID 时可以直接调用二进制。

```sh
build/qwen-decode --model models/qwen.qd --backend cuda --tokens 11,2,29,4 --generate 8
```

## 一个 token 怎样走过引擎

1. 加载器校验模型配置、张量形状对应的总字节数和上下文容量，再分块读入 FP32 权重。共享词嵌入的模型会复用同一份权重计算输出分数。[加载和前向代码](src/model.cpp)
2. 每层分别生成 Q、K、V，按 Qwen 的前后半维度配对做 RoPE。K 和 V 直接写进本层缓存的当前行。14 个查询头分组读取两个 KV 头。随后执行注意力输出投影、残差连接、RMSNorm 和 SwiGLU 前馈网络。[CUDA 后端](src/cuda.cu) · [CUDA 内核](src/cuda_kernels.cuh)
3. 每个提示词位置都要构建 KV Cache。默认只对最后一个提示词位置做最终归一化、词表投影和分数回传。生成阶段每步在 CPU 上从全词表分数里选出最大值，下一个 token 接着使用同一个缓存。传入 `--project-all` 可以测量每个提示词位置都做投影的基线。[命令行入口](src/main.cpp)

同一个模型实现驱动 CPU 和 CUDA 后端。当前版本使用 FP32、batch size 1、顺序 prefill、连续 KV Cache 和贪心生成。给定上下文容量后，缓存占用为 `2 × 层数 × 容量 × KV 头数 × 头维度 × 4` 字节。对本模型，每个缓存位置占 24 KiB。`--context` 控制缓存容量，默认按本次输入和生成长度分配。

## 验证与复现

```sh
# 两份微型模型分别覆盖共享与独立的输出权重
python tools/verify.py --engine build/qwen-decode --backend cuda

# 对照真实权重，检查每个位置的全词表 logits 和贪心输出
python tools/verify.py --engine build/qwen-decode --backend cuda --checkpoint models/qwen-hf --model models/qwen.qd

# 分别测量提示词投影策略、残差归一化融合、独立 CUDA 算子
python tools/benchmark.py --engine build/qwen-decode --model models/qwen.qd --compare projection
python tools/benchmark.py --engine build/qwen-decode --model models/qwen.qd --compare fusion
build/qd-norm-bench
```

参考程序用 PyTorch FP32 运行 Hugging Face Qwen2，关闭 KV Cache，每次生成后重新计算完整前缀。测试同时检查缓存推理的分数、生成 token，以及跳过中间提示词投影后的生成结果。测试命令、容差、机器环境、原始输出与性能限制见[实验记录](docs/measurements.md)。

## 代码与模型许可

项目代码使用 [MIT 许可证](LICENSE)。使用模型权重和分词器时适用[模型仓库的许可](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE)。
