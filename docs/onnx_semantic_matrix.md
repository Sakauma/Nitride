# ONNX Official Semantic Matrix (Static Coverage Baseline)

- Generated at: `2026-12-20T07:32:45.000602+00:00`
- ONNX version (installed / locked): `1.21.0` / `1.21.0`
- ONNX max opset: `26`
- Official latest default-domain operators: `200`
- Static covered operators: `200`
- Runtime-only or weak static evidence: `0`
- Deprecated official operators: `2`
- Deprecated aliases covered by canonical classes: `2`

## Historical Snapshot Provenance

- Pre-S1 historical snapshot (`2026-12-11T06:27:05.156629+00:00`) recorded `203` default-domain operators up to opset `28`.
- Under locked `constraints.txt` (`onnx==1.21.0`), the default domain defines `200` operators up to opset `26` (20 shared ops have lower `since_version` than opset 27/28).
- Historical-only default-domain ops absent in locked `onnx==1.21.0`: `CausalConvWithState` (opset 27), `LinearAttention` (opset 27), `SwiGLU` (opset 28).
- Static coverage is strictly separated from runtime execution verification (use `--evidence` / `--tiered-json`).

| Op | Since | Deprecated | Import | Classes | Alias | Static Evidence | Static Status |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| `Abs` | 13 | False | True | `ABS` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Acos` | 22 | False | True | `Acos` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Acosh` | 22 | False | True | `Acosh` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Add` | 14 | False | True | `ADD` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `AffineGrid` | 20 | False | True | `AffineGrid` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `And` | 7 | False | True | `And` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `ArgMax` | 13 | False | True | `ArgMax` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `ArgMin` | 13 | False | True | `ArgMin` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Asin` | 22 | False | True | `Asin` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Asinh` | 22 | False | True | `Asinh` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Atan` | 22 | False | True | `Atan` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Atanh` | 22 | False | True | `Atanh` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Attention` | 24 | False | True | `Attention` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `AveragePool` | 22 | False | True | `AveragePool` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `BatchNormalization` | 15 | False | True | `BatchNormalization` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Bernoulli` | 22 | False | True | `Bernoulli` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `BitCast` | 26 | False | True | `BitCast` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `BitShift` | 11 | False | True | `BitShift` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `BitwiseAnd` | 18 | False | True | `BitwiseAnd` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `BitwiseNot` | 18 | False | True | `BitwiseNot` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `BitwiseOr` | 18 | False | True | `BitwiseOr` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `BitwiseXor` | 18 | False | True | `BitwiseXor` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `BlackmanWindow` | 17 | False | True | `BlackmanWindow` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Cast` | 25 | False | True | `Cast` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `CastLike` | 25 | False | True | `CastLike` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Ceil` | 13 | False | True | `Ceil` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Celu` | 12 | False | True | `Celu` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `CenterCropPad` | 18 | False | True | `CenterCropPad` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Clip` | 13 | False | True | `Clip` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Col2Im` | 18 | False | True | `Col2Im` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Compress` | 11 | False | True | `Compress` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Concat` | 13 | False | True | `Concat` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `ConcatFromSequence` | 11 | False | True | `ConcatFromSequence` | - | `deep_semantic_pytest`, `python_orchestration` | `static_covered` |
| `Constant` | 25 | False | True | `Constant` | - | `onnx_reference_pytest`, `python_orchestration` | `static_covered` |
| `ConstantOfShape` | 25 | False | True | `ConstantOfShape` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Conv` | 22 | False | True | `Conv` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `ConvInteger` | 10 | False | True | `ConvInteger` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `ConvTranspose` | 22 | False | True | `ConvTranspose` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Cos` | 22 | False | True | `COS` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Cosh` | 22 | False | True | `Cosh` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `CumProd` | 26 | False | True | `CumProd` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `CumSum` | 14 | False | True | `CumSum` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `DFT` | 20 | False | True | `DFT` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `DeformConv` | 22 | False | True | `DeformConv` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `DepthToSpace` | 13 | False | True | `DepthToSpace` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `DequantizeLinear` | 25 | False | True | `DequantizeLinear` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Det` | 22 | False | True | `Det` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Div` | 14 | False | True | `DIV` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Dropout` | 22 | False | True | `Dropout` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `DynamicQuantizeLinear` | 11 | False | True | `DynamicQuantizeLinear` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Einsum` | 12 | False | True | `Einsum` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Elu` | 22 | False | True | `Elu` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Equal` | 19 | False | True | `Equal` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Erf` | 13 | False | True | `Erf` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Exp` | 13 | False | True | `EXP` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Expand` | 13 | False | True | `Expand` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `EyeLike` | 22 | False | True | `EyeLike` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Flatten` | 25 | False | True | `Flatten` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Floor` | 13 | False | True | `Floor` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `GRU` | 22 | False | True | `GRU` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `Gather` | 13 | False | True | `Gather` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `GatherElements` | 13 | False | True | `GatherElements` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `GatherND` | 13 | False | True | `GatherND` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Gelu` | 20 | False | True | `Gelu` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `Gemm` | 13 | False | True | `Gemm` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `GlobalAveragePool` | 22 | False | True | `GlobalAveragePool` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `GlobalLpPool` | 22 | False | True | `GlobalLpPool` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `GlobalMaxPool` | 22 | False | True | `GlobalMaxPool` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Greater` | 13 | False | True | `Greater` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `GreaterOrEqual` | 16 | False | True | `GreaterOrEqual` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `GridSample` | 22 | False | True | `GridSample` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `GroupNormalization` | 21 | False | True | `GroupNormalization` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `HammingWindow` | 17 | False | True | `HammingWindow` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `HannWindow` | 17 | False | True | `HannWindow` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `HardSigmoid` | 22 | False | True | `HardSigmoid` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `HardSwish` | 22 | False | True | `HardSwish` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Hardmax` | 13 | False | True | `Hardmax` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Identity` | 25 | False | True | `Identity` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `If` | 25 | False | True | `If` | - | `deep_semantic_pytest`, `python_orchestration` | `static_covered` |
| `ImageDecoder` | 20 | False | True | `ImageDecoder` | - | `onnx_reference_pytest`, `python_orchestration` | `static_covered` |
| `InstanceNormalization` | 22 | False | True | `InstanceNormalization` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `IsInf` | 20 | False | True | `IsInf` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `IsNaN` | 20 | False | True | `IsNaN` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `LRN` | 13 | False | True | `LRN` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `LSTM` | 22 | False | True | `LSTM` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `LayerNormalization` | 17 | False | True | `LayerNormalization` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `LeakyRelu` | 16 | False | True | `LeakyRelu` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Less` | 13 | False | True | `Less` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `LessOrEqual` | 16 | False | True | `LessOrEqual` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Log` | 13 | False | True | `LOG` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `LogSoftmax` | 13 | False | True | `LogSoftmax` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Loop` | 25 | False | True | `Loop` | - | `deep_semantic_pytest`, `python_orchestration` | `static_covered` |
| `LpNormalization` | 22 | False | True | `LpNormalization` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `LpPool` | 22 | False | True | `LpPool` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `MatMul` | 13 | False | True | `MatMul` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `MatMulInteger` | 10 | False | True | `MatMulInteger` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Max` | 13 | False | True | `Max` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `MaxPool` | 22 | False | True | `MaxPool` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `MaxRoiPool` | 22 | False | True | `MaxRoiPool` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `MaxUnpool` | 22 | False | True | `MaxUnpool` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Mean` | 13 | False | True | `Mean` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `MeanVarianceNormalization` | 13 | False | True | `MeanVarianceNormalization` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `MelWeightMatrix` | 17 | False | True | `MelWeightMatrix` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Min` | 13 | False | True | `Min` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Mish` | 22 | False | True | `Mish` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `Mod` | 13 | False | True | `Mod` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Mul` | 14 | False | True | `MUL` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Multinomial` | 22 | False | True | `Multinomial` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `Neg` | 13 | False | True | `Neg` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `NegativeLogLikelihoodLoss` | 22 | False | True | `NegativeLogLikelihoodLoss` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `NonMaxSuppression` | 11 | False | True | `NonMaxSuppression` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `NonZero` | 13 | False | True | `NonZero` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Not` | 1 | False | True | `Not` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `OneHot` | 11 | False | True | `OneHot` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Optional` | 15 | False | True | `Optional` | - | `deep_semantic_pytest`, `python_orchestration` | `static_covered` |
| `OptionalGetElement` | 18 | False | True | `OptionalGetElement` | - | `deep_semantic_pytest`, `python_orchestration` | `static_covered` |
| `OptionalHasElement` | 18 | False | True | `OptionalHasElement` | - | `deep_semantic_pytest`, `python_orchestration` | `static_covered` |
| `Or` | 7 | False | True | `Or` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `PRelu` | 16 | False | True | `PRelu` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Pad` | 25 | False | True | `Pad` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Pow` | 15 | False | True | `Pow` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `QLinearConv` | 10 | False | True | `QLinearConv` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `QLinearMatMul` | 21 | False | True | `QLinearMatMul` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `QuantizeLinear` | 25 | False | True | `QuantizeLinear` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `RMSNormalization` | 23 | False | True | `RMSNormalization` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `RNN` | 22 | False | True | `RNN` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `RandomNormal` | 22 | False | True | `RandomNormal` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `RandomNormalLike` | 22 | False | True | `RandomNormalLike` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `RandomUniform` | 22 | False | True | `RandomUniform` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `RandomUniformLike` | 22 | False | True | `RandomUniformLike` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `Range` | 11 | False | True | `Range` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Reciprocal` | 13 | False | True | `Reciprocal` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `ReduceL1` | 18 | False | True | `ReduceL1` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `ReduceL2` | 18 | False | True | `ReduceL2` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `ReduceLogSum` | 18 | False | True | `ReduceLogSum` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `ReduceLogSumExp` | 18 | False | True | `ReduceLogSumExp` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `ReduceMax` | 20 | False | True | `ReduceMax` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `ReduceMean` | 18 | False | True | `ReduceMean` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `ReduceMin` | 20 | False | True | `ReduceMin` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `ReduceProd` | 18 | False | True | `ReduceProd` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `ReduceSum` | 13 | False | True | `ReduceSum` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `ReduceSumSquare` | 18 | False | True | `ReduceSumSquare` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `RegexFullMatch` | 20 | False | True | `RegexFullMatch` | - | `onnx_reference_pytest`, `python_orchestration` | `static_covered` |
| `Relu` | 14 | False | True | `RELU` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Reshape` | 25 | False | True | `Reshape` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Resize` | 19 | False | True | `Resize` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `ReverseSequence` | 10 | False | True | `ReverseSequence` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `RoiAlign` | 22 | False | True | `RoiAlign` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `RotaryEmbedding` | 23 | False | True | `RotaryEmbedding` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Round` | 22 | False | True | `Round` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `STFT` | 17 | False | True | `STFT` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `Scan` | 25 | False | True | `Scan` | - | `deep_semantic_pytest`, `python_orchestration` | `static_covered` |
| `Scatter` | 11 | True | True | `ScatterElements` | deprecated_alias -> `ScatterElements` | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `ScatterElements` | 18 | False | True | `ScatterElements` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `ScatterND` | 18 | False | True | `ScatterND` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Selu` | 22 | False | True | `Selu` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `SequenceAt` | 11 | False | True | `SequenceAt` | - | `deep_semantic_pytest`, `python_orchestration` | `static_covered` |
| `SequenceConstruct` | 11 | False | True | `SequenceConstruct` | - | `deep_semantic_pytest`, `python_orchestration` | `static_covered` |
| `SequenceEmpty` | 11 | False | True | `SequenceEmpty` | - | `deep_semantic_pytest`, `python_orchestration` | `static_covered` |
| `SequenceErase` | 11 | False | True | `SequenceErase` | - | `deep_semantic_pytest`, `python_orchestration` | `static_covered` |
| `SequenceInsert` | 11 | False | True | `SequenceInsert` | - | `deep_semantic_pytest`, `python_orchestration` | `static_covered` |
| `SequenceLength` | 11 | False | True | `SequenceLength` | - | `deep_semantic_pytest`, `python_orchestration` | `static_covered` |
| `SequenceMap` | 17 | False | True | `SequenceMap` | - | `deep_semantic_pytest`, `python_orchestration` | `static_covered` |
| `Shape` | 25 | False | True | `Shape` | - | `onnx_reference_pytest`, `python_orchestration` | `static_covered` |
| `Shrink` | 9 | False | True | `Shrink` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Sigmoid` | 13 | False | True | `SIGMOID` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Sign` | 13 | False | True | `Sign` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Sin` | 22 | False | True | `Sin` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Sinh` | 22 | False | True | `Sinh` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Size` | 25 | False | True | `Size` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Slice` | 13 | False | True | `Slice` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Softmax` | 13 | False | True | `Softmax` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `SoftmaxCrossEntropyLoss` | 13 | False | True | `SoftmaxCrossEntropyLoss` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Softplus` | 22 | False | True | `Softplus` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Softsign` | 22 | False | True | `Softsign` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `SpaceToDepth` | 13 | False | True | `SpaceToDepth` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Split` | 18 | False | True | `Split` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `SplitToSequence` | 24 | False | True | `SplitToSequence` | - | `deep_semantic_pytest`, `python_orchestration` | `static_covered` |
| `Sqrt` | 13 | False | True | `SQRT` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Squeeze` | 25 | False | True | `Squeeze` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `StringConcat` | 20 | False | True | `StringConcat` | - | `onnx_reference_pytest`, `python_orchestration` | `static_covered` |
| `StringNormalizer` | 10 | False | True | `StringNormalizer` | - | `deep_semantic_pytest`, `python_orchestration` | `static_covered` |
| `StringSplit` | 20 | False | True | `StringSplit` | - | `onnx_reference_pytest`, `python_orchestration` | `static_covered` |
| `Sub` | 14 | False | True | `SUB` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Sum` | 13 | False | True | `Sum` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Swish` | 24 | False | True | `Swish` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Tan` | 22 | False | True | `Tan` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Tanh` | 13 | False | True | `TANH` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `TensorScatter` | 24 | False | True | `TensorScatter` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `TfIdfVectorizer` | 9 | False | True | `TfIdfVectorizer` | - | `deep_semantic_pytest`, `python_orchestration` | `static_covered` |
| `ThresholdedRelu` | 22 | False | True | `ThresholdedRelu` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Tile` | 13 | False | True | `Tile` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `TopK` | 24 | False | True | `TopK` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Transpose` | 25 | False | True | `Transpose` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Trilu` | 14 | False | True | `Trilu` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Unique` | 11 | False | True | `Unique` | - | `c_runtime`, `cuda_verifier`, `deep_semantic_pytest`, `numerical_plan` | `static_covered` |
| `Unsqueeze` | 25 | False | True | `Unsqueeze` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Upsample` | 10 | True | True | `Resize` | deprecated_alias -> `Resize` | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Where` | 16 | False | True | `Where` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
| `Xor` | 7 | False | True | `Xor` | - | `c_runtime`, `cuda_verifier`, `numerical_plan`, `onnx_reference_pytest` | `static_covered` |
