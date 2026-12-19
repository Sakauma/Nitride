<!--
/**
  ******************************************************************************
  * @file        release_evidence_checklist.md
  * @author      Egor Izmaylov
  * @brief       记录发版验收核对清单。
  * @details     2026.06.28  V1.0.0  创建
  ******************************************************************************
  * @attention
  ******************************************************************************
*/
-->

# Release Evidence Checklist

候选发版版本需确保以下每一项校验都能追溯到具体执行命令、输出文件或远端 CI run 记录。对于受本地硬件或容器环境限制未能在本地运行的耗时检查项，需在清单中注明对应的 CI workflow、节点要求及未在本地执行的原因，不能仅填写“环境不支持”。

## 基本环境信息

- [ ] 记录 release candidate commit SHA、branch、tag 或构建版本号。
- [ ] 记录 Python、GCC、CUDA、Docker、ONNX、NumPy、Torch 和 `ml_dtypes` 版本。
- [ ] 确认开始验收前工作树干净；构建与测试产物仅输出在 `result/`、`wheelhouse/`、`cache/`、`onnx_model/` 或 `dist/` 等指定目录中。

## 本地核心检查项

- [ ] `make PYTHON=$PYTHON check` 编译与静态检查通过。
- [ ] `python -m pytest -q tests` 全量通过，并记录通过数、跳过数和失败数。
- [ ] `make PYTHON=$PYTHON release-check` 通过，核实 ONNX 最新算子覆盖、C 后端主路径覆盖、CUDA 对照程序与默认数值测试计划数量。
- [ ] `python tools/verify_all.py --skip-cuda` 通过，并确认受版本控制的 `docs/reports/operator_coverage.md` 未被校验脚本意外改写。
- [ ] `make PYTHON=$PYTHON model-smoke` 通过，确认代表性 CNN、Transformer Block 与 Embedding MLP 模型可正常导入、完成 Shape 推导并与参考输出数值对齐。

## 发布预检与状态汇总表

- [ ] `python tools/release_preflight.py --json result/release_preflight.json` 通过，且确认 `dry_run=false`。
- [ ] `result/release_dashboard.md` 和 `result/release_dashboard.json` 已正常生成。
- [ ] `release-readiness` CI run 或手动 `workflow_dispatch` 已上传 `release-evidence` 归档包，内含 `result/release_preflight_plan.json`、`result/release_dashboard.md`、`result/release_dashboard.json`、`docs/release_trend_manifest.json`、`docs/release_trend_history.json` 及本核对清单。
- [ ] 汇总表中 `sanitize`、性能快速校验与基线对比、`package-smoke`、`release-artifacts` 的状态均为 `passed`。
- [ ] 对汇总表中状态为 `planned`、`configured` 或 `missing` 的检查项，补充对应的远端 CI run 链接、测试机要求或阻塞说明。
- [ ] 汇总表的历史趋势栏中，`release evidence`、`full CUDA`、`fixed-runner performance` 和 `manylinux full wheel` 四项均显示工作流已就绪，并核对当前已归档样本数及待补齐项。
- [ ] 远端 CUDA、Performance 或 Manylinux 全矩阵工作流完成新一次成功运行后，执行 `make PYTHON=$PYTHON release-trend-history-refresh` 更新 `docs/release_trend_history.json`。

## 打包与 Manylinux Wheel 校验

- [ ] `make PYTHON=$PYTHON package-smoke` 通过，确认 wheel 包内含有 `nn/tensor_ops.so` 且为带平台标签的非纯 Python wheel。
- [ ] `make PYTHON=$PYTHON release-artifacts` 通过，确认 `sdist`/`wheel` 元数据完整、`twine check` 无报错，且从 `sdist` 二次构建 wheel 安装运行正常。
- [ ] `make PYTHON=$PYTHON manylinux-wheels` 与 `make PYTHON=$PYTHON manylinux-wheelhouse-check` 通过，或附上 Wheels 工作流的 `manylinux-smoke` CI run 记录。
- [ ] 正式发版前运行 `make PYTHON=$PYTHON manylinux-wheels-full` 与 `make PYTHON=$PYTHON manylinux-wheelhouse-check-full`（或附上 `manylinux-full` CI run 记录），确认 `cp310`、`cp311`、`cp312` 三个版本的 `manylinux` wheel 均构建无误。

## 性能与内存安全校验

- [ ] `make PYTHON=$PYTHON benchmark-smoke-report` 通过并归档 `result/benchmark_smoke.json`。
- [ ] `make PYTHON=$PYTHON benchmark-baseline-check` 通过并归档 `result/benchmark_baseline_check.json`。
- [ ] 在固定性能测试机上运行 `make PYTHON=$PYTHON benchmark-fixed-runner-check`，或附上 Performance 工作流的 `fixed-runner-baseline` CI run 记录（性能 JSON 归档保留 180 天，至少积累 3 次历史样本供趋势对比）。
- [ ] `make PYTHON=$PYTHON sanitize` 通过，确认 C 后端核心回归测试与典型模型推理在 ASan/UBSan 内存检查下无越界或未定义行为。

## CUDA 数值校验

- [ ] `make PYTHON=$PYTHON verify-cuda-smoke` 通过，或附上 CUDA 工作流的 `cuda-smoke` CI run 记录。
- [ ] 正式发版前运行 `make PYTHON=$PYTHON verify-cuda-full`，或附上自托管 GPU 节点的 `cuda-full` CI run 记录（至少积累 3 次全量通过样本，若不足需在发版说明中注明）。

## 发版归档

- [ ] 归档 `result/release_preflight.json`、`result/release_preflight_plan.json`、`result/release_dashboard.md`、`result/release_dashboard.json`。
- [ ] 归档 `docs/release_trend_manifest.json`、`docs/release_trend_history.json` 及各长期统计项最近至少 3 次成功运行的链接。
- [ ] 归档 `result/benchmark_smoke.json`、`result/benchmark_baseline_check.json` 及固定测试机性能报告。
- [ ] 归档构建出的 `sdist` / `manylinux` wheel 产物或对应 CI 归档链接，并在 Release Note 中附上本清单的核对结果。
