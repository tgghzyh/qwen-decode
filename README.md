# qwen-decode · C++/CUDA 多模型推理框架

qwen-decode 用同一套 C++17 前向计算运行 Qwen2 和 Llama 架构的语言模型。给定官方权重和一段提示词，它在单张 GPU 或 CPU 上建立 KV Cache，再逐个生成 token。二维权重可以用 FP32、FP16 或逐输出通道 INT8 存储，激活、点积累加和 KV Cache 使用 FP32。

**单张 A10 上的 7B 对照。** Qwen2.5-7B-Instruct 在相同的 32 个输入、32 个输出 token 下，从 FP16 权重切换到 INT8，解码速度从 **31.7 提升到 55.5 tok/s**，加载及预热后可用显存的降幅由 **14.34 GiB 降至 7.30 GiB**。同一份 7.62 GB 的 INT8 文件也在单张 10 GB RTX 3080 上完成了文本生成，实测 **78.2 tok/s**。[A10 逐轮数据](results/formats/qwen7/compare-qwen7-a10.json) · [RTX 3080 逐轮数据](results/formats/qwen7/compare-qwen7-3080.json)

## 目录

[模型与运行范围](#模型与运行范围) · [快速开始](#快速开始) · [仓库结构](#仓库结构) · [推理架构](#推理架构) · [命令行参考](#命令行参考) · [性能与量化误差](#性能与量化误差) · [验证与复现](#验证与复现) · [常见问题](#常见问题) · [许可证](#许可证)

## 模型与运行范围

| 已验证的公开权重 | 架构 | 层数 | 查询头 / KV 头 | 配置位置上限 | 真实权重已验证的组合 |
| --- | --- | ---: | ---: | ---: | --- |
| Qwen2.5-0.5B-Instruct | Qwen2 | 24 | 14 / 2 | 32,768 | Windows CPU、A10、RTX 3080，各跑过 FP32、FP16、INT8 |
| TinyLlama-1.1B-Chat-v1.0 | Llama | 22 | 32 / 4 | 2,048 | A10、RTX 3080，各跑过 FP32、FP16、INT8 |
| Qwen2.5-7B-Instruct | Qwen2 | 28 | 28 / 4 | 32,768 | A10 跑过 FP16、INT8，10 GB RTX 3080 跑过 INT8 |

TinyLlama 是采用 Llama 架构、约 11 亿参数的公开模型。选它来验证模型家族之间能否复用同一条计算路径。两种 Qwen2 模型的 Q/K/V 投影带偏置，TinyLlama 使用无偏置投影。三者按各自配置设置层数、分组查询注意力（GQA）和旋转位置编码（RoPE）。[Qwen 0.5B 配置](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json) · [TinyLlama 配置](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/blob/fe8a4ea1ffedaf415f4da2f062534de366a451e6/config.json) · [Qwen 7B 配置](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/a09a35458c702b33eeacc393d103063234e8bc28/config.json)

运行时面向 **batch size 1、顺序 prefill、连续 KV Cache、贪心解码**。导出器接受符合实现条件的稠密 Qwen2/Llama 因果语言模型，检查完整因果注意力、SiLU 门控前馈、未缩放的全头 RoPE 和张量形状。上表列出实际用过的 checkpoint。其他变体可以先用 `tools/verify.py` 做数值对照。[导出配置检查](tools/export.py)

## 快速开始

以下命令使用 Linux shell。从空目录开始，选择一种后端构建，然后运行同一份 Qwen2.5-0.5B 权重。A10 和本项目使用的 RTX 3080 均对应 CUDA 架构 `86`。

```sh
git clone https://github.com/tgghzyh/qwen-decode.git
cd qwen-decode
```

**选择后端并构建。** 两种后端都需要 C++17 编译器和 CMake 3.18+。默认启用的基础测试使用 Python 3 标准库。GPU 构建另需 CUDA Toolkit 和 `nvcc`，本项目实测版本为 CUDA 13.0 和 13.1。

| 构建目标或选项 | 用途 |
| --- | --- |
| `qwen-decode` | 接收 token ID 并生成 JSON 的命令行程序。GPU 构建也保留 CPU 后端 |
| `qd` | 包含模型前向、缓存和后端的 C++ 库，公共接口在 `include/qd/` |
| `qd-norm-bench` | GPU 构建额外生成的残差加法与 RMSNorm 融合微基准 |
| `-DQD_CUBLAS=OFF` | 构建使用项目原生矩阵向量乘法内核的 CUDA 版本。默认 GPU 构建允许 FP32 使用 cuBLAS |

**A10 / RTX 3080 构建**

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DQD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --parallel 4
(cd build && ctest --output-on-failure)
ENGINE=./build/qwen-decode
BACKEND=cuda
```

**CPU 构建**

```sh
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --parallel 4
(cd build-cpu && ctest --output-on-failure)
ENGINE=./build-cpu/qwen-decode
BACKEND=cpu
```

**准备权重并生成第一条回答。** 继续使用刚才的 shell。Python 负责下载、转换和分词，示例环境为 Python 3.12。`models/qwen-hf/` 保存官方配置、分词器和 safetensors，`models/qwen-int8.qd` 是供 C++ 运行时加载的单文件。0.5B 的原始权重约 0.99 GB，INT8 导出文件约 0.50 GB。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir models/qwen-hf
python tools/export.py models/qwen-hf models/qwen-int8.qd --dtype int8
python tools/generate.py --engine "$ENGINE" --backend "$BACKEND" \
  --model models/qwen-int8.qd --tokenizer models/qwen-hf --chat --generate 16 \
  --prompt 'What is two plus two? Answer with the number only.'
```

该示例的文本输出为 `4`。`--chat` 会套用官方聊天模板。文本入口在解码时按模型的 EOS 配置截取回答。原生 CLI 按指定 token 数生成，便于各次实验执行相同的工作量。切换模型时，`--model` 和 `--tokenizer` 要来自同一份 checkpoint。[TinyLlama 与 7B 的完整运行命令](docs/weight-formats.md#复现实验)

**在 A10 上复现 7B 精度对照。** 沿用 GPU 构建和 Python 环境。官方权重与下面两个导出文件合计约 38 GB 磁盘空间。脚本按顺序加载两个文件，每次只有一种格式驻留显存。

```sh
hf download Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --local-dir models/qwen7-hf
for fmt in fp16 int8
do
  python tools/export.py models/qwen7-hf "models/qwen7-$fmt.qd" --dtype "$fmt"
done
python tools/compare_formats.py --engine ./build/qwen-decode --backend cuda --tokenizer models/qwen7-hf \
  --fp16 models/qwen7-fp16.qd --int8 models/qwen7-int8.qd --timings-only
```

输出 JSON 的 `formats` 字段按精度保存文件大小、两块逐轮测量，以及 `median.ttft_ms`、`median.itl_ms` 和 `median.decode_tok_s`。10 GB RTX 3080 的 7B 用例只导出 INT8，运行最后一条命令时只传 `--int8` 的权重路径并保留 `--timings-only`。

## 仓库结构

```text
qwen-decode/
├── CMakeLists.txt                # qd 库、命令行程序、CUDA 微基准与 CTest 目标
├── include/qd/
│   ├── model.hpp                 # Model 的 prefill_token、step 与 reset 接口
│   └── backend.hpp               # 后端算子接口和打包矩阵描述 Matrix
├── src/
│   ├── main.cpp                  # 解析参数、生成循环、CPU argmax、计时与 JSON 输出
│   ├── model.cpp                 # 读取 .qd、装配各层、管理 KV Cache、执行前向
│   ├── cpu.cpp                   # CPU 算子、压缩权重读取、可选 OpenMP
│   ├── cuda.cu                   # GPU 内存传输、cuBLAS 与 CUDA 内核调度
│   └── cuda_kernels.cuh          # GEMV、嵌入查表、RoPE、注意力、RMSNorm、SwiGLU
├── tools/
│   ├── export.py                 # 将官方 safetensors 转换为指定格式的 .qd 文件
│   ├── generate.py               # 将文本转成 token ID，调用二进制并解码回答
│   ├── verify.py                 # 独立 Hugging Face 参考模型的逐位置全词表对照
│   ├── compare_formats.py        # 比较权重格式的速度、显存和相对 FP32 的数值变化
│   └── benchmark.py              # 固定权重，单独切换投影策略或归一化融合
├── benchmarks/norm.cpp           # 单独计时 CUDA add + RMSNorm 与融合实现
├── tests/
│   ├── cli.py                    # 生成、缓存重置、参数、文件校验的离线回归
│   ├── packed.py                 # 压缩矩阵与独立展开的 FP32 权重对照
│   └── test_export.py            # 检查量化字节、逐行 scale、零行和舍入
├── docs/
│   ├── weight-formats.md         # 当前多模型实验、精度口径与复现命令
│   └── measurements.md           # 初版提示词投影和 RMSNorm 消融实验
├── results/                      # 初版的验证和性能原始输出
│   └── formats/                  # 多模型实验，按 a10、rtx3080、qwen7、windows-cpu 归档
├── .github/workflows/cpu.yml     # GitHub Actions 中的 CPU 构建与回归
├── requirements.txt              # Python 工具依赖
└── LICENSE                       # 项目代码许可
```

读生成流程可以从 [main.cpp](src/main.cpp) 的 `run` 开始，跟到 [model.cpp](src/model.cpp) 的 `forward`。读 INT8 实现可以从 [export.py](tools/export.py) 的 `write_tensor` 开始，再看 [CUDA 后端](src/cuda.cu) 如何将同一个矩阵交给 [packed_matvec 内核](src/cuda_kernels.cuh)。

## 推理架构

```mermaid
flowchart LR
    W["官方 safetensors"] --> E["export.py"] --> P["打包权重 .qd"]
    T["文本提示"] --> G["generate.py 与官方分词器"]
    G -->|token ID| C["C++ 生成循环"]
    P --> M["Model 与各层 KV Cache"]
    C -->|prefill_token / step| M
    M --> B["CPU 或 CUDA 后端"]
    B -->|词表分数| A["CPU 贪心选词"]
    A -->|下一个 token| C
    C -->|生成的 ID| G
```

**权重如何驻留。** 加载器校验文件头、尺寸和总字节数，再分块上传权重。`QDECODE1` 保留初版 Qwen2 FP32 布局，`QDECODE2` 增加家族和矩阵格式字段。INT8 对每个输出行保存一个 FP32 缩放系数 `scale = max(abs(row)) / 127`，全零行使用 1。CUDA 矩阵向量乘法直接读取有符号 INT8 权重，做 FP32 点积后乘回该行的 scale。嵌入查表只展开当前 token 的一行。权重共享时，词嵌入和词表投影读取同一份矩阵。[格式说明](docs/weight-formats.md#权重格式)

**一个 token 如何前向计算。** 每层先对隐藏状态做 RMSNorm 和 Q/K/V 投影，对 Q、K 应用 RoPE。K/V 写进本层缓存的当前位置，查询头按组读取对应 KV 头的历史。注意力输出经过输出投影、残差和归一化，再进入 SwiGLU 前馈与第二次残差加法。默认融合其中的注意力残差加法与下一次 RMSNorm。`Model::step` 返回 CPU 端全词表分数供 argmax 使用。[模型接口](include/qd/model.hpp) · [算子接口](include/qd/backend.hpp)

**提示词如何变成生成序列。** 对前 `P−1` 个提示 token，`prefill_token` 只更新各层状态和 KV Cache。最后一个提示 token 调用 `step`，执行最终归一化和词表投影，选出第一个输出 token。之后每生成一个 token 就沿用同一份缓存。处理下一条独立序列时，`reset` 将缓存位置归零并复用分配好的空间。

| 核心算子 | CPU 路径 | CUDA 路径 |
| --- | --- | --- |
| 词嵌入 | 复制或按格式解码选中的一行 | FP32 行在设备内复制，FP16 / INT8 行由 `unpack_row` 展开 |
| 线性投影（GEMV） | 按输出行做点积，大矩阵可用 OpenMP 并行 | FP32 默认走 cuBLAS，可选原生内核。FP16 / INT8 直接从压缩矩阵取值并用 FP32 累加 |
| 分组查询注意力 | 按查询头遍历历史 K/V，复用一行注意力分数缓存 | 依次启动点积、逐头稳定 softmax 和加权读取 V 三个内核 |
| 残差加法与 RMSNorm | 计算残差时同时累计平方和，再归一化 | 融合内核同时写出残差与归一化结果，可切换到两个独立内核进行测量 |

KV Cache 按 `[位置, KV 头, 头维度]` 连续存储。单请求的缓存字节数为 `2 × 层数 × 上下文容量 × KV头数 × 头维度 × 4`。例如 Qwen2.5-7B 每个位置占 112 KiB，容量设为 4096 时，单是 KV Cache 就占 448 MiB。切换为 INT8 压缩的是权重矩阵，KV Cache 仍按 FP32 分配。

## 命令行参考

已有 token ID 时，可直接调用 C++ 二进制。下面两种输入形式等价，输出为含 `generated_ids` 数组的 JSON。

```sh
"$ENGINE" --backend "$BACKEND" --model models/qwen-int8.qd --tokens 11,2,29,4 --generate 4
printf '11,2,29,4\n' | "$ENGINE" --backend "$BACKEND" --model models/qwen-int8.qd --tokens - --generate 4
```

使用上述固定版本的 INT8 权重，CPU 实测两条命令的输出相同。

```json
{"generated_ids":[28740,67182,7,9490]}
```

| 参数 | 行为 |
| --- | --- |
| `--model PATH`、`--tokens CSV` | 必填。分别传入已导出的模型文件和逗号分隔的整数 ID。`--tokens -` 从标准输入读取一行 |
| `--backend cpu\|cuda` | 默认 `cpu`。已构建 CUDA 版本时，显式传 `--backend cuda` 选择 GPU |
| `--generate G` | C++ CLI 默认生成 1 个 token。`0` 只处理提示词，可用于导出提示词各位置的分数 |
| `--context N` | 预分配 N 个 KV 位置。默认值为 `P + max(G−1, 0)`，P 为输入 token 数。N 需覆盖本次请求且不超过模型的位置上限 |
| `--matvec auto\|native` | CUDA 的 FP32 路径默认可使用 cuBLAS，`native` 选择项目内核。FP16 和 INT8 权重使用各自的项目内核 |
| `--project-all` | 提示词每个位置都做词表投影，供对照末位投影的首 token 延迟 |
| `--unfused` | 将注意力残差加法和后续 RMSNorm 分开执行，供同权重对照 |
| `--logits FILE` | 导出无文件头的小端 FP32，形状为 `[P + max(G−1,0), vocab_size]`。导出时会计算所有提示词位置的分数 |
| `--benchmark --repeat N` | 预热一条完整序列，然后计时 N 次，输出 `ttft_ms`、`itl_ms` 数组。要求至少生成 2 个 token，计时与 logits 导出需分开运行 |

例如，32 个输入 token 加 32 个输出 token 需要 63 个缓存位置。最后一个输出已由前一位置选出，本次请求结束前无需将它再次送入模型。

## 性能与量化误差

以下均为单请求、32 输入、32 输出。每种格式在两个独立进程块中各预热一次，各测三次，取六次的中位数。TTFT 从处理提示词到选出首 token，ITL 是后续 31 个 token 的平均间隔，decode tok/s 由中位 ITL 换算。权重加载和分词在计时区间外。

| 模型 | 单卡 | 权重 | TTFT | ITL | Decode |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen2.5-7B | A10 | FP16 | 926.8 ms | 31.55 ms | 31.7 tok/s |
| Qwen2.5-7B | A10 | INT8 | 526.0 ms | 18.03 ms | 55.5 tok/s |
| Qwen2.5-7B | RTX 3080 | INT8 | 371.6 ms | 12.79 ms | 78.2 tok/s |
| TinyLlama-1.1B | A10 | INT8 | 102.3 ms | 3.49 ms | 286.5 tok/s |
| Qwen2.5-0.5B | A10 | INT8 | 60.1 ms | 2.61 ms | 383.3 tok/s |

比较精度时使用两种参照。**验证内核**时，Python 从原始权重独立重建相同格式的权重，用关闭 KV Cache 的 Hugging Face 模型逐位置对照全词表 logits。**衡量量化影响**时，给 INT8 和原始 FP32 模型同一段固定文本，比较每个位置的首选 token。RTX 3080 上，Qwen2.5-0.5B 在 80 个位置中有 74 个一致，TinyLlama 在 109 个位置中有 106 个一致。这是固定文本上的数值观察。[完整对照表、显存测量口径与原始数据](docs/weight-formats.md)

初版还单独测过两项优化。在 32 输入、64 输出下，只投影提示词末位使 A10 的 Qwen2.5-0.5B 首 token 延迟从 171.06 降至 131.80 ms。A10 上融合残差加法与 RMSNorm 的独立算子加速为 1.52 倍，整段解码吞吐差异低于 1%。[逐轮测量与复现方法](docs/measurements.md)

## 验证与复现

| 想验证什么 | 入口 | 如何判断 |
| --- | --- | --- |
| 构建与基本行为 | `ctest --output-on-failure`（在构建目录执行） | `cli-regression` 与 `packed-regression` 均通过。覆盖缓存重置、权重绑定、异常输入和打包矩阵读取 |
| INT8 导出格式 | `python tests/test_export.py` | 核对逐行缩放、零行、舍入和预期字节 |
| 两个模型家族的前向实现 | `tools/verify.py` | 默认用微型模型测试共享与独立输出权重。给出官方 checkpoint 后检查真实权重 |
| 三种格式的速度与数值变化 | `tools/compare_formats.py` | 查看各格式的预热后测量、显存差值、相对 FP32 的 logits 偏差和 top-1 一致数 |
| 同权重下单项优化的收益 | `tools/benchmark.py`、`qd-norm-bench` | 分别测提示词投影、归一化融合的端到端效果，以及归一化算子的独立耗时 |

沿用快速开始的环境，以下命令可复核真实 0.5B 权重，再比较 FP32 与 INT8。`verify.py` 的 JSON 行会给出 `max_abs_error`、`greedy_match` 和 `fast_prompt_greedy_match`，误差超过容差或 token 不一致时返回失败。

```sh
python tools/verify.py --engine "$ENGINE" --backend "$BACKEND" \
  --checkpoint models/qwen-hf --model models/qwen-int8.qd --dtype int8
python tools/export.py models/qwen-hf models/qwen-fp32.qd --dtype fp32
python tools/compare_formats.py --engine "$ENGINE" --backend "$BACKEND" --tokenizer models/qwen-hf \
  --fp32 models/qwen-fp32.qd --int8 models/qwen-int8.qd
```

格式对比的原始 JSON 保留每轮测量和生成 ID，可直接追溯首页数字。[A10](results/formats/a10/) · [RTX 3080](results/formats/rtx3080/) · [7B 专项](results/formats/qwen7/) · [Windows CPU](results/formats/windows-cpu/)

在 GPU 构建下，前两条命令使用同一份 FP32 权重比较端到端耗时，最后一条命令独立测算子耗时。

```sh
python tools/benchmark.py --engine ./build/qwen-decode --model models/qwen-fp32.qd --compare projection
python tools/benchmark.py --engine ./build/qwen-decode --model models/qwen-fp32.qd --compare fusion
./build/qd-norm-bench
```

## 常见问题

| 现象 | 检查方法 |
| --- | --- |
| 编译完成后仍在 CPU 上运行 | C++ 和文本入口默认都选 CPU。使用 GPU 构建产生的可执行文件，同时传 `--backend cuda`。若出现 `backend unavailable: cuda`，检查 CMake 配置中的 `QD_CUDA=ON` |
| 加载时出现 `Unknown packed weight format` 或文件长度错误 | `--model` 读取由 `export.py` 生成的 `.qd`。将原始 safetensors 所在目录传给导出器，待导出成功后使用打印出的文件路径与大小核对 |
| 提示 `requested sequence exceeds context` | 按 token ID 数计算 P。聊天模板也会占用输入位置。将 `--context` 调到可覆盖请求的值，或缩短输入与生成长度 |
| 想用 10 GB 显卡跑 7B | 已实测的组合是单张 RTX 3080、Qwen2.5-7B 的 INT8 权重和 32/32 工作量。基准记录的可用显存差值含权重、缓存和运行时开销，可结合自己的空闲显存及上下文长度估算。[7B 复现命令](docs/weight-formats.md#复现实验) |

## 许可证

项目代码使用 MIT 许可。模型权重和分词器由各自的发布方分发。[代码许可](LICENSE) · [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) · [TinyLlama-1.1B](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
