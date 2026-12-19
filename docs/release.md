<!--
/**
  ******************************************************************************
  * @file        release.md
  * @author      Egor Izmaylov
  * @brief       记录发布前校验、性能基线、ASan/UBSan 内存检查与 CUDA CI 规范。
  * @details     2026.06.27  V1.0.0  创建
  ******************************************************************************
  * @attention
  ******************************************************************************
*/
-->

# 发布与质量校验规范

本项目在发版前除要求全量单元测试通过外，还会对包构建元数据、ONNX 官方算子覆盖率、C 后端主路径覆盖、性能回归基线、ASan/UBSan 内存安全以及 CUDA 数值一致性进行自动化校验。

## 发布预检总入口

发版前建议直接运行聚合预检：

```bash
make PYTHON=$PYTHON release-preflight
```

该命令会依次执行 `onnx-semantic-matrix`、`release-check`、全量 `pytest`、`model-smoke`、`benchmark-smoke-report`、`benchmark-baseline-check`、`package-smoke`、`release-artifacts` 和 `sanitize`，将每项检查的命令、执行状态与耗时写入 `result/release_preflight.json`，并同时生成 `result/release_dashboard.md` 与 `result/release_dashboard.json` 状态汇总表，清晰区分“本地已执行”“计划执行但未跑”以及“由远端 CI 负责”的检查项。

具备本地 CUDA 环境时，可一并纳入关键算子 CUDA 快速校验或全量 CUDA 数值比对：

```bash
$PYTHON tools/release_preflight.py --include-cuda-smoke
$PYTHON tools/release_preflight.py --include-cuda-full
```

在固定硬件测试机上可纳入严格性能回归检查：

```bash
$PYTHON tools/release_preflight.py --include-fixed-runner-perf
```

在具备 Docker 的 Linux / WSL 机器上可纳入 `manylinux` wheel 构建校验（快速单版本或 `cp310/cp311/cp312` 全矩阵）：

```bash
$PYTHON tools/release_preflight.py --include-manylinux
$PYTHON tools/release_preflight.py --include-manylinux-full
```

仅预览执行计划而不实际运行命令：

```bash
$PYTHON tools/release_preflight.py --dry-run --json /tmp/release_preflight_plan.json
```

已有 `release_preflight.json` 时单独重新生成状态汇总表：

```bash
make PYTHON=$PYTHON release-dashboard
$PYTHON tools/release_dashboard.py --preflight result/release_preflight.json
```

GitHub Actions 中的 `release-readiness` 任务支持在 PR、`main`/`master` 推送或 `workflow_dispatch` 手动触发时运行，生成 `result/release_preflight_plan.json`、`result/release_dashboard.md` 和 `result/release_dashboard.json`，并连同核对清单、`docs/release_trend_manifest.json` 与 `docs/release_trend_history.json` 一并打包为 `release-evidence-${{ github.run_id }}` 归档保存 90 天。

发版验收时可对照 [`docs/release_evidence_checklist.md`](release_evidence_checklist.md) 逐项核实本地校验结果、汇总表产物以及外部 CUDA / Manylinux / 性能测试节点的 CI 运行链接；任何未在本地跑过的耗时校验项，都需在清单中附上对应的远端 CI 运行记录或注明阻塞原因。

[`docs/release_trend_manifest.json`](release_trend_manifest.json) 定义了 `release evidence`、`full CUDA`、`fixed-runner performance` 和 `manylinux full wheel` 四类历史归档项的工作流名称、产物保留天数与必需字段；[`docs/release_trend_history.json`](release_trend_history.json) 记录各归档项近期成功的 CI 运行快照与样本数。外部工作流跑完后，可通过以下命令拉取 GitHub Actions API 刷新历史记录（建议配置 `GITHUB_TOKEN` 以免触发匿名请求限流）：

```bash
make PYTHON=$PYTHON release-trend-history-refresh
```

## 快速发布就绪检查

```bash
export PYTHON=python3
make PYTHON=$PYTHON release-check
```

`release-check` 会自动核对：

- `pyproject.toml` 中的包名、版本号、依赖拆分与 CLI 脚本入口。
- 当前环境安装的 ONNX 默认域最新官方算子均已支持导入。
- `docs/onnx_semantic_matrix.json` 与当前代码实时生成的官方语义矩阵完全一致，且全部默认域官方算子状态均为 `verified`。
- 常规数值/张量算子不存在纯 Python 主执行路径。
- `tensor_ops.h` 与 `tensor_ops_*.c` 的公开 C 函数声明和实现一一对应，且与 `docs/abi_manifest.json` 快照一致。
- `cuda/verify_*.cu` 对照程序数量与默认数值测试计划覆盖的标准算子集合一致。
- 每个 `tensor_ops/tensor_ops_*.c` 源码分片均不超过 325 行。
- `cibuildwheel` 的 `manylinux` 构建配置及各项快速校验目标齐全可用。

## ONNX 官方语义矩阵

```bash
make PYTHON=$PYTHON onnx-semantic-matrix
```

该命令会刷新 `docs/onnx_semantic_matrix.json` 与 `docs/onnx_semantic_matrix.md`，按当前 ONNX 最新默认域 schema 逐项记录导入支持、对应算子类、执行路径与测试验证依据。官方已废弃的别名算子会显式映射到标准算子类（如 `Scatter` 映射到 `ScatterElements`，`Upsample` 映射到 `Resize`），并要求具备真实的数值比对或 `pytest` 回归测试覆盖。

## C ABI 快照校验

公开 C ABI 快照保存在 `docs/abi_manifest.json` 中（记录 `DataType` 枚举、公开结构体字段与导出函数签名）。日常检查命令：

```bash
make PYTHON=$PYTHON abi-check
```

仅在确认需要变更公开 C ABI 时执行更新：

```bash
$PYTHON tools/abi_manifest.py --write
```

## 源码包与 Wheel 构建校验

`setup.py` 中的自定义构建钩子会先调用 `make tensor_ops.so`，再将编译好的动态库打入 wheel 包内的 `nn/tensor_ops.so`。运行时动态库按以下优先级加载：

1. `TENSOR_OPS_LIB` 环境变量显式指定的路径。
2. 已安装 Python 包目录下的 `nn/tensor_ops.so`。
3. 源码仓库根目录下的 `tensor_ops.so`。

由于包内携带平台相关的原生 `.so` 动态库，构建出的 wheel 必须带有具体的 Linux 平台标签，不能标记为纯 Python 的 `py3-none-any`。运行安装与产物完整性检查：

```bash
make PYTHON=$PYTHON package-smoke
make PYTHON=$PYTHON release-artifacts
```

`package-smoke` 会在临时目录构建并安装 wheel，切换至仓库外目录导入 `nn` 验证 `nn/tensor_ops.so` 加载与 C 算子执行；`release-artifacts` 则同时构建 `sdist` 与 `wheel`，运行 `twine check`，核对 `sdist` 中的 C/CUDA 源码与脚本完整性，再从 `sdist` 重建 wheel 完成二次安装测试。

## Manylinux 跨发行版 Wheel

Linux 发布包通过 `cibuildwheel` 与 `auditwheel` 在容器内编译修复，覆盖 CPython 3.10、3.11、3.12 的 `manylinux2014_x86_64` 环境。本地安装了 Docker 时可执行：

```bash
make PYTHON=$PYTHON manylinux-wheels
make PYTHON=$PYTHON manylinux-wheelhouse-check
```

构建并校验完整的 `cp310/cp311/cp312` 发布矩阵：

```bash
make PYTHON=$PYTHON manylinux-wheels-full
make PYTHON=$PYTHON manylinux-wheelhouse-check-full
```

`cibuildwheel.before-build` 会在进容器编译前自动清理宿主机残留的 `build/`、`onnx_translator.egg-info/`、`tensor_ops.so` 和 `tensor_ops_asan.so`，确保 wheel 内的动态库完全由 `manylinux` 工具链干净编译生成。

## 典型模型快速验证

```bash
make PYTHON=$PYTHON model-smoke
```

该测试会生成并严格导入三类确定性 ONNX 模型（`vision_cnn`、`transformer_block`、`embedding_mlp`），全程禁止退化为 `GenericNode`，依次验证静态 Shape 推导（`Graph.forward_`）以及 C 后端前向推理结果与 ONNX `ReferenceEvaluator` 的数值一致性。

## 性能基准与回归检查

```bash
make PYTHON=$PYTHON benchmark-smoke
make PYTHON=$PYTHON benchmark-smoke-report
make PYTHON=$PYTHON benchmark-baseline-check
make PYTHON=$PYTHON benchmark-fixed-runner-check
make PYTHON=$PYTHON benchmark
```

默认基准覆盖 `add`、`matmul`、`conv2d`、`reduce_sum` 和 `softmax` 等核心内核：

- `benchmark-smoke` / `benchmark-smoke-report`：采用保守吞吐阈值，适合在常规 CI 节点上快速拦截明显的性能回退，并输出 `result/benchmark_smoke.json`。
- `benchmark-baseline-check`：对比仓库内置的通用基准线 `docs/performance_baseline.json`（作为跨环境的最低性能保障线），输出 `result/benchmark_baseline_check.json`。
- `benchmark-fixed-runner-check`：在绑定了固定 `PERF_RUNNER_ID` 的专用测试机上与 `docs/performance_fixed_runner_baseline.json` 进行严格回归比对。

在固定测试机上采集并对比自定义性能基线：

```bash
PERF_RUNNER_ID=fixed-linux-x64-perf $PYTHON tools/benchmark_runtime.py --warmup 5 --repeat 20 --baseline-kind fixed_runner --runner-id fixed-linux-x64-perf --write-baseline result/perf_baseline.json
PERF_RUNNER_ID=fixed-linux-x64-perf $PYTHON tools/benchmark_runtime.py --warmup 5 --repeat 20 --baseline result/perf_baseline.json --baseline-kind fixed_runner --require-runner-id fixed-linux-x64-perf --require-baseline-kind fixed_runner --max-regression 0.10
```

## ASan / UBSan 内存安全检查

```bash
make PYTHON=$PYTHON sanitize
```

该目标使用 `-fsanitize=address,undefined` 编译 `tensor_ops_asan.so`，通过 `TENSOR_OPS_LIB` 注入运行 C 后端回归测试子集与 `tools/model_suite.py` 典型模型套件。测试默认设置 `detect_leaks=0` 以屏蔽 Python 解释器及第三方 C 扩展自身的驻留内存干扰，任何缓冲区越界、释放后重用（use-after-free）或未定义行为均会直接触发报错退出。

## CUDA CI

`.github/workflows/cuda.yml` 运行在带 `self-hosted, linux, x64, cuda` 标签的 GPU 节点上。日常快速验证关键算子可执行：

```bash
make PYTHON=python verify-cuda-smoke
```

全量编译 181 个 CUDA 对照程序并跑完所有数值比对用例：

```bash
make PYTHON=python verify-cuda-full
```
