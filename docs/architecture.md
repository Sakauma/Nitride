<!--
/**
  ******************************************************************************
  * @file        architecture.md
  * @author      Egor Izmaylov
  * @brief       说明工程主要模块、执行链路与代码分层边界。
  * @details     2026.06.02  V1.0.0  创建
  ******************************************************************************
  * @attention
  ******************************************************************************
*/
-->

# 工程架构说明

本工程围绕 ONNX 模型导入、计算图构建与 IR 融合优化、C/CUDA 原生算子执行、`.otplan` 独立二进制运行时以及 CUDA 真值比对展开。整体分工上，Python 负责模型解析、图优化编排与工具集，C / CUDA / C++17 负责高性能数值计算与端侧独立部署。

## 模块关系

```mermaid
flowchart LR
    A["ONNX 模型"] --> B["nn.importer / ONNXImport"]
    B --> C["nn.Graph / nn.optimizer"]
    C --> D["CGraphArenaPlan / .otplan"]
    B --> E["nn.operators / arch_ops / llm_ops / vlm_ops"]
    D --> F["tensor_ops.so / tensor_ops_cuda.so"]
    E --> F
    F --> G["tensor_ops/*.c & cuda_runtime/*.cu"]
    H["cuda/verify_*.cu"] --> I["tools.numerical"]
    I --> F
    I --> J["误差统计"]
```

## Python 导入与图优化层

`nn/ONNXImport.py` 为向后兼容入口，核心导入实现位于 `nn/importer/`：

- `core.py`：加载模型、执行单遍 Shape 推导、建立全局 `dtype` 映射、解析 Initializer，并按拓扑顺序调用节点工厂。
- `context.py`：维护导入期上下文（如张量类型查询、`strict` 校验开关及 `GenericNode` 记录）。
- `registry.py`：维护 `OP_FACTORY_REGISTRY` 及自定义域、架构/LLM/多模态算子工厂路由。
- `node_factories_*.py`：按算子类别解析 ONNX 节点属性并实例化对应算子对象。
- `nn/optimizer.py` 与 `nn/c_graph_executor.py`：完成常量折叠、冗余节点消除、复合算子融合（如 `SwiGLU`、`GeGLU`、`FlashAttention`、`Mamba`、`FusedQKVRoPE`、`VisionPatchEmbed` 等）、静态 Arena 内存池分配，以及下沉至纯 C 图虚拟机的指令编译。

## Python 算子与大模型工具层

- `nn/operators/`（由 `nn/Operators.py` 兼容导出）：承载标准 ONNX 算子封装，`common.py` 提供公共类型转换、广播与辅助函数。
- `nn/arch_ops.py`、`nn/llm_ops.py`、`nn/vlm_ops.py`：提供 Transformer、Mamba、W4/W8 量化矩阵乘、分页与在线量化 KV 注意力、MoE、视觉 Patch/TokenMerge/M-RoPE 及语音 `LogMelFilterbank` 算子。
- `nn/otplan.py`、`nn/llm_tools.py`、`nn/vlm_quant_tools.py`：提供 `.otplan` 序列化、W4/W8 与 AWQ 校准量化、`.otbpe` BPE 分词器、分页/环形/量化 KV-Cache 管理器、LoRA/DoRA 权重合并、投机解码及算力瓶颈分析。

## C / CUDA 运行时与独立 C++ SDK

`tensor_ops/tensor_ops.h` 定义公开 C ABI，保持接口稳定；具体实现按职责拆分为小粒度分片（单文件不超过 325 行）：

- `tensor_ops_internal.h` 与 `tensor_ops/internal/*.h`：跨算子复用的低精度浮点转换、SIMD 快速数学函数、`.otplan`/`.otbpe` 二进制格式定义及领域专用辅助函数。
- `tensor_ops_*.c`：CPU 多指令集（AVX-512 / AVX2+FMA / ARM64 NEON）算子内核、纯 C 图执行器（`tensor_ops_graph_exec.c`）、`.otplan` 加载执行器（`tensor_ops_otplan.c`）与 `.otbpe` BPE 分词引擎（`tensor_ops_bpe.c`）。
- `cuda_runtime/*.cu`：与 CPU 共享同一套 `CTensor` / `.otplan` / `.otbpe` ABI 的在线 CUDA 动态库后端（`tensor_ops_cuda.so`）。
- `c_runtime/`：零 Python 依赖的 C11 命令行推理工具 `otplan_runner` 以及 Header-Only C++17 SDK（`ot::Session`、`ot::LLMRuntime`、`ot::BPETokenizer`）。

## 数值验证与测试链路

`tools/cli.py numerical` 是 C 与 CUDA 逐算子数值比对入口，具体实现位于 `tools/numerical/`：包含边界输入构造（`runner_inputs.py`）、误差容差配置（`runner_config.py`）、CUDA 二进制协议读写（`runner_cuda_inputs.py`、`runner_cuda_params.py`）与多输出比对（`runner_special_outputs.py`）。

`tests/` 按算子类别与功能阶段组织单元测试，共享导入放在 `operator_test_context.py`，C 后端屏蔽等测试夹具放在 `conftest.py`。
