<!--
/**
  ******************************************************************************
  * @file        README.md
  * @author      Egor Izmaylov
  * @brief       ONNX Translator 工程说明与端侧推理运行时总览。
  * @details     2026.06.02  V1.0.0  创建
  ******************************************************************************
  * @attention
  ******************************************************************************
*/
-->

# ONNX Translator

本项目实现 ONNX 模型导入、计算图 IR 优化、C/CUDA 原生算子执行、脱离 Python 的 `.otplan` 二进制图运行时（面向 NVIDIA Jetson Orin ARM64/GPU 与 x86），以及 CUDA 参考程序数值对齐校验。

核心能力概览：

- **ONNX 全算子与全精度对齐**：覆盖当前 ONNX 默认域全部 `203/203` 个官方算子（至 opset 28）与 26 种 `TensorProto` 数据类型（含 FP8/FP4/BF16/INT4/INT2）。
- **纯 C 图执行器、`.otplan` 原位零拷贝 KV-Cache 与 TensorRT 8.6/10.x 异步混合桥接**：支持静态生命周期分析与高水位 Arena 内存复用池，`.otplan`（`OTPLAN02`）单文件支持两遍式磁盘流式直写、POSIX `mmap` 权重零拷贝映射、运行期动态 `(B, seq_len)` 维度推导（`otplan_execute_dynamic`）以及 `max_seq_len` 固定步长槽位别名原位追加持久化 KV-Cache（`OTPLAN_STORAGE_KV_INPLACE_VIEW`，消除每步解码的 $O(S_{\text{past}})$ 前缀重拷、Arena 双倍 KV 缓冲与离散 GPU H2D/D2H 中转）；支持动态 `IOptimizationProfile`（`min=1, opt=128, max=max_seq_len`）导出、Split-K FlashDecoding 与 Warp 协同归约 `IPluginV2DynamicExt` 插件（兼容 TensorRT 8.6 与 10.x ABI），并通过 `libot_trt_c_shim.so`（`ot_trt_execute_on_stream`）实现 UMA/设备指针零拷贝直绑与共享异步 `cudaStream_t` 无同步混合流水。
- **HuggingFace 多架构与 AWQ/GPTQ 预量化直读、`Q4_K` 二级超块量化（`4.50 bpw`）与 Ampere `cp.async` 硬件加速微内核**：支持 FP32/FP16/BF16 及 HuggingFace **AutoAWQ**（`qweight`/`qzeros`/`scales` GEMM 交错位序）与 **AutoGPTQ**（含 `desc_act` 通道置换 `g_idx`）预量化 `safetensors` 两遍式零膨胀流式直转 `.otplan`，原生覆盖 Llama-3（多频段 / YaRN `rope_scaling`）、Qwen2.5、Qwen3（逐头 QK-RMSNorm）、Gemma-2（四层 RMSNorm + GeGLU + 交替滑动窗口 + 双层 Softcap）与稀疏 MoE（Qwen2MoE/Mixtral/DeepSeek-MoE）；提供 GGUF 兼容 `Q4_K` 超块二级缩放/最小值量化格式（`256` 权重超块 + 8×`32` 子块 6-bit scale/min 打包，精确 `4.50 bpw`），并在 CPU（AVX2 / ARM64 NEON）、`cuda_runtime` 与 TensorRT 8.6/10.x `OtMatMulNBitsPlugin` 中引入 Ampere `cp.async.ca.shared.global` 双缓冲共享内存异步预取、无 Bank 冲突 Padding 分块、双掩码 SWAR `__dp4a` 与 `ldm=24` 双缓冲 `wmma` Tensor Core 内核。
- **尾词元切片、分块 Prefill、CUDA Graph 原位采样、N-gram 自投机与 JSON / JSON Schema 约束解码**：通过 `GOP_SLICE_TAIL_TOKENS` 自适应尾词元切片与分块 Prefill 消除长上下文 Prefill 阶段的全序列词表投影开销；Decode 阶段采用设备驻留动态游标配合 `CUDA Graph` 捕获重放、无草稿模型 Prompt-Lookup N-gram 自投机解码（`--spec-k`）与 StreamingLLM Attention Sink 滑窗（`--sink-tokens` / `--sliding-keep`）；内置纯 C++17 与 Python 双端 RFC 8259 JSON（`--json-mode`）及 JSON Schema（`--json-schema` / `--json-schema-file`）增量下推状态机，通过紧凑 `uint32_t` 词表位掩码上传至 GPU Warp 原位采样核（`otplan_step_decode_sample_masked`），在保证 100% 语法与字段类型合规（含跨词元 UTF-8 多字节校验）的同时维持每步仅 `8 B` 的 D2H 拷贝开销。

## 文档索引

- [工程架构说明](docs/architecture.md)：介绍 `ONNXImport`、算子层、C/CUDA 运行时、`.otplan` 独立执行器与测试框架的分工。
- [工程接手指南](docs/onboarding.md)：汇总环境配置、一键校验命令、核心覆盖率指标与常见问题排查。
- [新增算子流程](docs/add_operator.md)：说明新增算子时 Python 封装、ONNX 工厂、C ABI、CUDA 对照程序、数值测试与 `pytest` 的接入步骤。
- [算子开发检查清单](docs/development.md)：记录算子开发与修改时需同步更新的代码位置与校验流程。
- [发布与质量校验规范](docs/release.md)：说明发布前检查、性能基线对比、ASan/UBSan 内存检查与 CUDA CI 流程。
- [算子覆盖报告](docs/reports/operator_coverage.md)：统计 `ONNXImport`、C 后端、CUDA 对照程序及数值测试的当前覆盖情况。

## C 后端实现边界

常规数值与张量算子的核心计算统一放在 `tensor_ops/tensor_ops_*.c`，Python 层仅负责 ONNX 属性解析、Shape 推导、`ctypes` 调用编排以及少量动态控制流回退逻辑。新增或补齐算子时，主体计算不应只停留在 `nn/operators/` 的 Python 实现中。

当前 `ONNXImport` 支持的常规数值与张量算子均已接入 C 运行时路径；复杂动态算子可在 Python 层保留等价 fallback，但不能将纯 Python 作为唯一执行路径。

## 环境配置

推荐在 Linux / WSL 环境下运行：

```bash
PYTHON=python3
```

安装完整开发与测试依赖：

```bash
$PYTHON -m pip install -r requirements.txt
```

作为 Python 包安装时，核心运行时仅依赖 `numpy`、`onnx` 和 `ml_dtypes`；其余功能按需选装：

```bash
$PYTHON -m pip install .
$PYTHON -m pip install '.[verify]'      # PyTorch 测试模型导出与误差分布绘图
$PYTHON -m pip install '.[viz]'         # Graphviz 计算图可视化
$PYTHON -m pip install '.[dev]'         # pytest、打包构建与发布校验工具
```

若仅验证模型导入、Shape 推导或 CPU/模拟 CUDA 推理，无需安装本地 CUDA Toolkit；若需编译并运行 `cuda/verify_*.cu` 真值对照程序，环境中需提供 `nvcc`。

## 构建与静态检查

检查本地运行环境：

```bash
$PYTHON tools/health_check.py
```

重新编译 C 后端并执行静态语法检查：

```bash
make clean
make PYTHON=$PYTHON check
```

`make check` 会编译 `tensor_ops.so` 并对核心 Python 模块执行 `py_compile`，要求在 `-Wall -Wextra` 下保持零编译警告。

## 常用校验命令

```bash
make PYTHON=$PYTHON check
$PYTHON -m pytest -q tests
$PYTHON tools/cli.py compile-cuda
$PYTHON tools/cli.py numerical --iterations 20 --skip-plots
$PYTHON tools/verify_all.py --skip-cuda
$PYTHON tools/audit_ops.py --strict --output /tmp/onnx_translator_audit.md
make PYTHON=$PYTHON release-check
make PYTHON=$PYTHON onnx-semantic-matrix
make PYTHON=$PYTHON release-preflight
make PYTHON=$PYTHON release-artifacts
make PYTHON=$PYTHON package-smoke
make PYTHON=$PYTHON manylinux-wheels
make PYTHON=$PYTHON manylinux-wheelhouse-check
make PYTHON=$PYTHON manylinux-wheels-full
make PYTHON=$PYTHON manylinux-wheelhouse-check-full
make PYTHON=$PYTHON model-smoke
make PYTHON=$PYTHON benchmark-smoke
make PYTHON=$PYTHON benchmark-smoke-report
make PYTHON=$PYTHON benchmark-baseline-check
make PYTHON=$PYTHON benchmark-fixed-runner-check
make PYTHON=$PYTHON benchmark
make PYTHON=$PYTHON sanitize
```

若只调整了 Python 导入或 Shape 推导逻辑，优先运行 `make PYTHON=$PYTHON check` 与 `$PYTHON -m pytest -q tests`；若修改了 C 后端内核或 CUDA 对照程序，需一并运行 `$PYTHON tools/cli.py compile-cuda` 与对应的 `$PYTHON tools/cli.py numerical --op <op>`。

## 推荐开发流程

1. 修改前先跑一遍 `tools/audit_ops.py --strict` 或对应测试，确认当前基线状态正常。
2. Python 算子封装放在 `nn/operators/`（扩展架构/LLM/多模态算子位于 `nn/arch_ops.py`、`nn/llm_ops.py`、`nn/vlm_ops.py`），`nn/Operators.py` 仅保留向后兼容导出。
3. ONNX 节点属性解析放在 `nn/importer/node_factories_*.py`，通过注册表统一接入。
4. 常规数值算子的计算逻辑放在 `tensor_ops/tensor_ops_*.c`（单文件不超过 325 行），跨分片复用的内部工具函数放在 `tensor_ops/tensor_ops_internal.h` 或 `tensor_ops/internal/*.h`。
5. 数值对照用例放在 `tools/numerical/cli.py`，单元测试按算子类别放入 `tests/`。
6. 提交前至少执行 `make PYTHON=$PYTHON check`、`$PYTHON -m pytest -q tests` 和 `tools/audit_ops.py --strict`。

## 一键全流程验证

在具备 CUDA 的机器上运行完整本地校验（自动清理旧构建产物、检查环境、编译 CUDA 对照程序、构建 C 后端、跑单元测试、执行严格覆盖率审计、导出并校验测试模型，最后完成 CUDA 数值比对）：

```bash
$PYTHON tools/verify_all.py
```

无 CUDA 环境可跳过 `nvcc` 环节运行 CPU 全流程验证（仍会执行严格覆盖率审计、C ABI 一致性检查与全量单元测试）：

```bash
$PYTHON tools/verify_all.py --skip-cuda
```

也可直接通过 `Makefile` 调用：

```bash
make PYTHON=$PYTHON verify-cpu
make PYTHON=$PYTHON verify
```

排查问题时如需保留中间构建产物，可加上 `--keep-artifacts`：

```bash
$PYTHON tools/verify_all.py --keep-artifacts
```

## 算子覆盖率审计

刷新算子覆盖统计报告：

```bash
make PYTHON=$PYTHON audit
```

报告默认输出至 `docs/reports/operator_coverage.md`，会分别统计已接入 C 运行时的算子、纯调度/元数据类 Python 算子，以及 CUDA 与数值测试覆盖情况。提交或发版前建议使用 `tools/audit_ops.py --strict`，一旦出现覆盖缺失会直接返回非零退出码。

## 发布校验、性能基线与内存检查

发布前建议执行：

```bash
make PYTHON=$PYTHON release-check
make PYTHON=$PYTHON release-preflight
```

- `release-check`：快速检查包元数据、ONNX 默认域全算子导入覆盖、官方语义矩阵完整性、C 后端主路径覆盖、C ABI 声明与实现一致性、C 源码分片行数上限，以及 `cibuildwheel` 发布配置。
- `onnx-semantic-matrix`：刷新 `docs/onnx_semantic_matrix.json` 与 `docs/onnx_semantic_matrix.md`，逐项核对官方默认域算子的导入映射、算子类、测试验证依据与废弃别名兼容情况。
- `release-preflight`：串联运行语义矩阵、`release-check`、全量 `pytest`、典型模型快速校验、性能回归检查、wheel 安装测试、构建产物检查及 ASan/UBSan 内存检查，并将汇总结果写入 `result/release_preflight.json`。

检查公开 C ABI 快照是否与头文件一致：

```bash
make PYTHON=$PYTHON abi-check
```

若确需调整 `tensor_ops/tensor_ops.h` 公开接口，需显式运行 `$PYTHON tools/abi_manifest.py --write` 更新 `docs/abi_manifest.json`。

验证源码打包与 wheel 安装：

```bash
make PYTHON=$PYTHON package-smoke
make PYTHON=$PYTHON release-artifacts
```

`package-smoke` 会在隔离目录安装构建出的 wheel，确认能正常加载包内 `nn/tensor_ops.so` 并调用 C 算子；`release-artifacts` 还会校验 `sdist` 源码完整性并从 `sdist` 二次构建 wheel，同时拒绝错误的 `py3-none-any` 纯 Python 标签或把 `.so` 放进 `.data/purelib` 的异常包结构。

使用 Docker 构建 Linux `manylinux` 发布包：

```bash
make PYTHON=$PYTHON manylinux-wheels
make PYTHON=$PYTHON manylinux-wheelhouse-check
make PYTHON=$PYTHON manylinux-wheels-full
make PYTHON=$PYTHON manylinux-wheelhouse-check-full
```

`manylinux-wheels` 默认仅构建 `cp312-manylinux_x86_64` 用于快速验证；正式发版使用 `manylinux-wheels-full` 构建 `cp310/cp311/cp312` 全矩阵，并由 `manylinux-wheelhouse-check-full` 校验平台标签与共享库布局。

典型模型快速验证：

```bash
make PYTHON=$PYTHON model-smoke
```

该命令会自动构建并校验 CNN、Transformer Block 与 Embedding MLP 三类代表性 ONNX 模型，覆盖导入、Initializer 解析、Shape 推导，并与 ONNX `ReferenceEvaluator` 比对 C 后端前向输出。

性能基准测试与回归对比：

```bash
make PYTHON=$PYTHON benchmark-smoke
make PYTHON=$PYTHON benchmark-smoke-report
make PYTHON=$PYTHON benchmark-baseline-check
make PYTHON=$PYTHON benchmark-fixed-runner-check
make PYTHON=$PYTHON benchmark
```

`benchmark-smoke` 采用较宽松的吞吐下限，适合在普通 CI 机器上拦截严重的性能退化；`benchmark-baseline-check` 对比仓库内的通用基准线 `docs/performance_baseline.json`；`benchmark-fixed-runner-check` 面向固定硬件机器（需匹配 `PERF_RUNNER_ID`）做高精度回归对比。

在固定测试机上记录并对比自定义性能基线：

```bash
$PYTHON tools/benchmark_runtime.py --write-baseline result/perf_baseline.json
$PYTHON tools/benchmark_runtime.py --baseline result/perf_baseline.json --max-regression 0.15
```

ASan / UBSan 内存与未定义行为检查：

```bash
make PYTHON=$PYTHON sanitize
```

该命令会编译带 AddressSanitizer 与 UndefinedBehaviorSanitizer 插桩的 `tensor_ops_asan.so`，运行 C 后端回归测试与典型模型推理，排查内存越界、释放后访问（use-after-free）与未定义行为。

CUDA CI 配置在 `.github/workflows/cuda.yml`，运行于带 `cuda` 标签的自托管 Linux GPU 节点，通过定时任务或手动触发执行 `make verify-cuda-smoke` 及完整 CUDA 数值比对。

## 导出测试用 ONNX 模型

使用 PyTorch 导出综合算子测试模型：

```bash
$PYTHON tools/cli.py create-model
```

生成图结构与 Shape 类算子测试模型：

```bash
$PYTHON tools/cli.py create-graph-model
```

模型默认保存在 `onnx_model/model.onnx`。

## 计算图导入与结构验证

严格校验模型导入、节点拓扑连接、Shape 推导及 SVG 结构图渲染：

```bash
$PYTHON tools/cli.py verify-graph --model ./onnx_model/model.onnx --task-name nps_verification
```

默认 `strict` 模式遇到未支持或解析失败的节点会直接报错；仅在调试拓扑占位时才允许降级为 `GenericNode`：

```bash
$PYTHON tools/cli.py verify-graph --model ./onnx_model/model.onnx --no-strict --allow-generic
```

## CUDA 真值数值比对

先编译 `cuda/verify_*.cu` 对照程序：

```bash
$PYTHON tools/cli.py compile-cuda
```

可通过环境变量指定目录与编译器路径：

```bash
CUDA_DIR=cuda CACHE_DIR=cache NVCC=/path/to/nvcc $PYTHON tools/cli.py compile-cuda
```

运行全量或单算子数值比对：

```bash
$PYTHON tools/cli.py numerical --iterations 20 --skip-plots
$PYTHON tools/cli.py numerical --op add --iterations 5 --skip-plots
```

若缺少对应的 `cache/verify_<op>` 可执行文件，命令会直接报错退出。

## HuggingFace 模型一键转换、端侧 TensorRT 混合部署与纯 C++17 流式对话

将本地 HuggingFace 模型目录（如 Qwen2.5 或 LLaMA-3，含单文件或多卡分片 `safetensors` 与 `tokenizer.json`）采用两遍式磁盘流式直写转换为独立推理包（`model.otplan` + `tokenizer.otbpe`），词表与 `lm_head` 默认共享同一份 Q8/FP16 权重，持久化 KV-Cache 可压至 FP16 或按 Token-Head 对称量化的 INT8：

```bash
$PYTHON tools/llm_toolkit.py export-hf-bundle \
    --model-dir /path/to/Qwen2.5-1.5B-Instruct \
    --output-dir ./qwen2_bundle \
    --bits 4 --vocab-dtype q8 --kv-dtype int8 --act-quant --max-seq-len 2048 --logits-tail-k 8
```

`--logits-tail-k 8` 会插入自适应尾词元切片算子（`GOP_SLICE_TAIL_TOKENS`）：长序列 Prefill（`S > 8`）仅将最后 1 个位置送入末尾 `RMSNorm` 与大词表 `lm_head`，消除大词表模型 `1 GB+` 的全序列 `logits` 峰值缓冲与冗余投影计算；解码步（`S = 1`）与投机验证步（`S <= 8`）则原样保留全部 `S` 个位置。

如需在 Jetson Orin 等端侧设备上启用纯 C++ TensorRT 混合执行，可一键生成量化 LLM 自定义插件工程（含 `OtMatMulNBitsPlugin` 与 `OtQuantizedKVAttentionPlugin`）并编译轻量 C ABI 动态桥接库 `libot_trt_c_shim.so`：

```bash
$PYTHON tools/llm_toolkit.py generate-trt-llm-plugins --output-dir ./trt_llm_plugins --arch sm_87
make -C ./trt_llm_plugins
bash tools/commands/build_trt_c_shim.sh
```

编译脱离 Python 的纯 C++17 流式多轮对话程序，在 CPU、Jetson Orin UMA 会话级统一内存池或 TensorRT 混合后端上直接运行：

```bash
make chat-runner
./otplan_chat --bundle-dir ./qwen2_bundle --backend ./tensor_ops.so --interactive --temp 0.7 --top-p 0.9 --json-stats
./otplan_chat --bundle-dir ./qwen2_bundle --backend ./tensor_ops_cuda.so --uma --interactive --json-stats
./otplan_chat --bundle-dir ./qwen2_bundle --backend ./tensor_ops_cuda.so --uma \
    --prefill-chunk 256 --spec-k 4 --sink-tokens 4 --sliding-keep 1536 \
    --trt-shim ./libot_trt_c_shim.so --trt-plugin ./trt_llm_plugins/libot_trt_plugins.so --interactive --json-stats
```

端侧加速与长上下文对话参数说明：
- `--prefill-chunk N`：分块预填充步长，将超长输入切分为 `N` 词元微批依次写入原位 KV-Cache，压低长上下文首词延迟抖动与中间激活内存峰值。
- CUDA Graph 解码图重放与 GPU 原位采样：CUDA 后端对固定 `seq_len = 1` 解码步自动完成设备端动态游标绑定、`cudaGraphInstantiate` 图捕获重放及 GPU Warp 协同 Top-K/Top-P/Min-P 原位采样（`otplan_step_decode_sample`），每步仅回传 8 字节 `token_id`，省去整块 `logits` 的 D2H 拷贝。
- 向量化 INT4 位解包与 `__dp4a` / Tensor Core 插件核：生成的 TensorRT 插件与 CUDA 运行时支持 `uint32_t` 八路 INT4 寄存器位解包（每量化块单次读取 `scale/zp`）、W4A8/W8A8 与 INT8 KV 注意力的 `__dp4a` 四路整数硬件点积，以及 `M >= 16` Prefill 的 `wmma` FP16 Tensor Core 路径。
- `--spec-k K`：零草稿模型显存开销的 Prompt-Lookup N-gram 自投机解码，利用上下文历史后缀提案 `K` 个候选词元并在单次前向中完成因果验证，拒绝分支通过 `O(1)` 原位游标回滚（`otplan_set_state_seq_len`）确保输出与常规解码严格一致。
- `--sink-tokens S --sliding-keep W`：基于 StreamingLLM Attention Sink 机制的原位滑动窗口压缩（`otplan_evict_kv_window`），在序列逼近 `max_seq_len` 时保留前 `S` 个锚点词元与最近 `W` 个上下文词元，支持无限轮次流式对话。

在 Jetson Orin 或 Colab GPU 真机上一键完成 C/CUDA/TensorRT 插件与动态桥接库编译、Prefill/Decode 分离延迟、SQNR 数值对齐及内存高水位验收：

```bash
bash tools/commands/orin_trt_e2e_verify.sh
$PYTHON tools/orin_e2e_bench.py --arch qwen3 --prompt-len 64 --gen-tokens 32 --json-out result/orin_bench.json
```

## 单元测试

```bash
$PYTHON -m pytest -q
```

## Phase 12 Highlights

- **Horizontal QKV & Gate-Up Operator Fusion + Ampere INT8 Tensor Core (`mma.sync.m16n8k32.s32.s8.s8.s32`) + Tiled FlashAttention-2 Prefill & `OtFlashAttentionPlugin`**
- **GGUF v2/v3 Zero-Loss Streaming Converter (`nn/gguf_converter.py`) + `Q3_K` (`3.4375 bpw`) & `IQ4_NL` (16-Entry Non-Linear Quantile LUT)**
- **Block-Hashed `PrefixKVCache` + `.otkv` (`OTKV01`) Snapshot Persistence + `PagedAttention` Copy-on-Write `ContinuousBatchEngine` + Zero-Dependency C++17 OpenAI HTTP/SSE Server (`otplan_serve`)**
- **End-to-End Multimodal VLM (`VisionPatchEmbed` + `VisionTokenMerge` + 3D `MultimodalRoPE`) & Speech (`LogMelFilterbank`) -> `inputs_embeds` Pipeline + Heterogeneous CPU/GPU Dual-`.otplan` Speculative Decoding (`--draft-model`)**

## OrinFlow 1.0 Standalone Framework (ABI v13)

- **Public C99 / C++17 SDK & Build System**:
  - Public headers `include/orinflow/orinflow.h` (C99) and `include/orinflow/orinflow.hpp` (`namespace orinflow`), plus `CMakeLists.txt`, `cmake/orinflow.pc.in`, and `make install-sdk SDK_PREFIX=/usr/local`.
  - Unified zero-Python C++17 CLI `orinflow` (`version | inspect | run | bench | chat | serve`) and Python `orinflow` SDK with `evaluate_otplan_perplexity_and_roofline`.
- **C++17 Radix-Paged Continuous Batching, Jump-Forward & OpenAI Tools**:
  - `orinflow::RadixPagedKVManager` with FNV-1a Radix Prefix Tree, LoRA-tag namespace isolation, physical KV block Copy-on-Write (`fork_block_cow`), and LRU zero-ref leaf eviction.
  - `orinflow::ContinuousBatchServerEngine` sharing mmap weights across `otplan_clone_workspace` slots, supporting multi-request concurrent HTTP/SSE streaming, SGLang-style deterministic token `try_jump_forward_tokens`, and OpenAI `tools` / `tool_choice` -> `tool_calls`.
- **Hadamard Outlier-Suppression Quantization, Online INT4 KV & Dynamic `.otlora`**:
  - `apply_offline_hadamard_rotation` + `calibrate_awq_pair_scales` (QuaRot/SpinQuant-style residual & head orthogonal Walsh-Hadamard rotation + AWQ channel scaling).
  - `GOP_FLASH_ATTN_KV_INT4` (`kv_dtype="int4"` / `"int4_hadamard"`) 2-nibble/byte packed KV cache with online normalized FWHT across CPU and CUDA.
  - Zero-copy `OTLORA01` (`.otlora`) dynamic low-rank adapter hot-swapping (`attach_lora` / `detach_lora`, `orinflow chat --lora`, `orinflow serve --lora alias=path.otlora`).

