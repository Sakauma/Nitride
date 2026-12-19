import ctypes
import os
from pathlib import Path
import subprocess
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest

import nn
from nn import (
    Graph,
    OrinInt8EntropyCalibrator2,
    OrinInt8MinMaxCalibrator,
    TRTPluginSpec,
    Tensor,
    TensorRTSubgraphOp,
    build_and_register_trt_plugin,
    build_int8_calibrator_for_graph,
    clear_custom_ops,
    compute_int8_scale_from_samples,
    evaluate_int8_sqnr_db,
    generate_trt_plugin_source,
    load_cuda_backend,
    make_preset_trt_plugin_spec,
    parse_trt_calibration_table,
    register_custom_op,
    serialize_trt_calibration_table,
    unload_cuda_backend,
)
from nn.ONNXImport import ONNXImport
import nn.trt_calibrator as trt_cal_mod


REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _reset_registry():
    clear_custom_ops()
    yield
    clear_custom_ops()


def test_kl_divergence_entropy_vs_minmax_sqnr_and_trt_calib_table_codec():
    rng = np.random.default_rng(20261210)
    core_signal = rng.normal(0.0, 1.0, size=65536).astype(np.float32)
    with_outliers = core_signal.copy()
    with_outliers[:16] = np.array([18.0, -17.5, 16.0, -15.0] * 4, dtype=np.float32)

    ent_scale, ent_amax = compute_int8_scale_from_samples(with_outliers, algorithm="entropy", num_bins=1024)
    mm_scale, mm_amax = compute_int8_scale_from_samples(with_outliers, algorithm="minmax")
    pct_scale, pct_amax = compute_int8_scale_from_samples(with_outliers, algorithm="percentile", percentile=99.9)

    assert mm_amax == pytest.approx(18.0, rel=1e-5)
    assert ent_amax < mm_amax * 0.65
    assert pct_amax < mm_amax * 0.5

    sqnr_entropy_on_core = evaluate_int8_sqnr_db(core_signal, ent_scale)
    sqnr_minmax_on_core = evaluate_int8_sqnr_db(core_signal, mm_scale)
    assert sqnr_entropy_on_core > sqnr_minmax_on_core + 4.0

    raw_table = serialize_trt_calibration_table(
        {"input_x": ent_scale, "conv1_out": pct_scale, "head_logits": mm_scale}
    )
    assert raw_table.startswith(b"TRT-8700-EntropyCalibration2\n")
    parsed = parse_trt_calibration_table(raw_table)
    assert set(parsed.keys()) == {"input_x", "conv1_out", "head_logits"}
    assert parsed["input_x"] == pytest.approx(ent_scale, rel=1e-6)
    assert parsed["conv1_out"] == pytest.approx(pct_scale, rel=1e-6)
    assert parsed["head_logits"] == pytest.approx(mm_scale, rel=1e-6)


def test_shape_tailored_int8_calibrator_npz_loader_and_device_get_batch_lifecycle(monkeypatch, tmp_path):
    rng = np.random.default_rng(31415)
    w_conv = (rng.standard_normal((4, 3, 3, 3)) * 0.2).astype(np.float32)
    w_meta = (rng.standard_normal((8, 4)) * 0.25).astype(np.float32)

    g_proto = helper.make_graph(
        [
            helper.make_node("Conv", ["image", "w_conv"], ["c1"], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["c1"], ["r1"]),
            helper.make_node("GlobalAveragePool", ["r1"], ["gap"]),
            helper.make_node("Flatten", ["gap"], ["img_feat"], axis=1),
            helper.make_node("MatMul", ["meta", "w_meta"], ["meta_feat"]),
            helper.make_node("Add", ["img_feat", "meta_feat"], ["out"]),
        ],
        "dual_input_orin_net",
        [
            helper.make_tensor_value_info("image", TensorProto.FLOAT, [2, 3, 8, 8]),
            helper.make_tensor_value_info("meta", TensorProto.FLOAT, [2, 8]),
        ],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 4])],
        initializer=[
            numpy_helper.from_array(w_conv, "w_conv"),
            numpy_helper.from_array(w_meta, "w_meta"),
        ],
    )
    model = helper.make_model(g_proto, opset_imports=[helper.make_opsetid("", 17)])
    graph = Graph(ONNXImport(model, strict=True, optimize=True), ["image", "meta"], ["out"])

    calib_dir = tmp_path / "npz_samples"
    calib_dir.mkdir()
    saved_imgs = []
    saved_metas = []
    for idx in range(6):
        im = (rng.standard_normal((3, 8, 8)) * (0.8 + 0.1 * idx)).astype(np.float32)
        mt = (rng.standard_normal((8,)) * 0.5).astype(np.float32)
        saved_imgs.append(im)
        saved_metas.append(mt)
        np.savez(calib_dir / f"sample_{idx:02d}.npz", image=im, meta=mt)

    calib_file = tmp_path / "dual_input.calib"
    cal = graph.build_int8_calibrator(
        input_shapes={"image": (2, 3, 8, 8), "meta": (2, 8)},
        data_dir=calib_dir,
        cache_file=calib_file,
        algorithm="entropy",
        num_bins=512,
    )
    assert isinstance(cal, OrinInt8EntropyCalibrator2)
    assert cal.get_batch_size() == 2
    assert len(cal.batches) == 3
    assert calib_file.exists()

    rep = cal.calibration_report()
    assert rep["batch_size"] == 2
    assert rep["num_batches"] == 3
    assert {"image", "meta", "out"}.issubset(set(rep["scales"].keys()))
    assert all(v > 0.0 for v in rep["scales"].values())

    mm_cal = build_int8_calibrator_for_graph(
        graph,
        input_shapes={"image": (2, 3, 8, 8), "meta": (2, 8)},
        data_dir=calib_dir,
        algorithm="minmax",
        num_bins=512,
    )
    assert isinstance(mm_cal, OrinInt8MinMaxCalibrator)

    class _FakeCudaRt:
        def __init__(self):
            self.allocations: dict[int, ctypes.Array] = {}
            self.freed: list[int] = []

        def cudaMalloc(self, ptr_ref, size_bytes):
            n = int(size_bytes.value if hasattr(size_bytes, "value") else size_bytes)
            buf = (ctypes.c_uint8 * n)()
            addr = ctypes.addressof(buf)
            self.allocations[addr] = buf
            ptr_ref._obj.value = addr
            return 0

        def cudaMemcpy(self, dst, src, count, kind):
            assert kind == 1
            n = int(count.value if hasattr(count, "value") else count)
            dst_addr = int(dst.value if hasattr(dst, "value") else dst)
            src_addr = int(src.value if hasattr(src, "value") else src)
            ctypes.memmove(dst_addr, src_addr, n)
            return 0

        def cudaFree(self, dptr):
            addr = int(dptr.value if hasattr(dptr, "value") else dptr)
            if addr in self.allocations:
                self.freed.append(addr)
                del self.allocations[addr]
            return 0

    fake_rt = _FakeCudaRt()
    monkeypatch.setattr(trt_cal_mod, "_load_cudart_for_calib", lambda: fake_rt)

    cal.reset()
    seen_batches = 0
    while True:
        ptrs = cal.get_batch(["image", "meta"])
        if ptrs is None:
            break
        assert len(ptrs) == 2 and all(p > 0 for p in ptrs)
        img_expected = np.stack(saved_imgs[seen_batches * 2:(seen_batches + 1) * 2], axis=0)
        copied_img = np.frombuffer(fake_rt.allocations[ptrs[0]], dtype=np.float32, count=img_expected.size).reshape(2, 3, 8, 8)
        np.testing.assert_allclose(copied_img, img_expected, rtol=0, atol=0)
        seen_batches += 1

    assert seen_batches == 3
    assert len(fake_rt.allocations) == 0
    assert len(fake_rt.freed) == 2


def test_hybrid_multi_subgraph_int8_calibration_propagation_and_sqnr_guard(tmp_path):
    @register_custom_op("OrinOutlierAmplifier", domain="orin.custom")
    def _outlier_amp(x):
        y = x.copy()
        y.flat[0] = y.flat[0] * np.float32(25.0)
        return np.tanh(y * np.float32(0.5))

    rng = np.random.default_rng(8899)
    w1 = (rng.standard_normal((4, 3, 3, 3)) * 0.25).astype(np.float32)
    w2 = (rng.standard_normal((64, 5)) * 0.2).astype(np.float32)
    b2 = (rng.standard_normal((5,)) * 0.05).astype(np.float32)

    g_proto = helper.make_graph(
        [
            helper.make_node("Conv", ["x", "w1"], ["c1"], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["c1"], ["r1"]),
            helper.make_node("OrinOutlierAmplifier", ["r1"], ["mid_custom"], domain="orin.custom"),
            helper.make_node("Flatten", ["mid_custom"], ["flat"], axis=1),
            helper.make_node("Gemm", ["flat", "w2", "b2"], ["y"]),
        ],
        "hybrid_int8_split",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 5])],
        initializer=[
            numpy_helper.from_array(w1, "w1"),
            numpy_helper.from_array(w2, "w2"),
            numpy_helper.from_array(b2, "b2"),
        ],
    )
    model = helper.make_model(
        g_proto,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("orin.custom", 1)],
    )
    base_graph = Graph(ONNXImport(model, strict=True, optimize=True), ["x"], ["y"], model_name="orin_det")
    sample_x = Tensor(2, 3, 4, 4, dtype="float32", data=rng.standard_normal((2, 3, 4, 4)).astype(np.float32))
    calib_batches = [rng.standard_normal((2, 3, 4, 4)).astype(np.float32) for _ in range(5)]

    cache_dir = tmp_path / "hybrid_int8_cache"
    trt_graph = base_graph.compile_tensorrt(
        sample_x,
        fp16=True,
        int8=True,
        int8_calibrator=calib_batches,
        int8_algorithm="entropy",
        auto_protect_low_sqnr=True,
        min_sqnr_db=30.0,
        dla_core=0,
        cache_dir=cache_dir,
        fallback_device="cpu",
    )

    ops_list = list(trt_graph.ops.values())
    assert len(ops_list) == 3
    sub0, _, sub1 = ops_list
    assert isinstance(sub0, TensorRTSubgraphOp)
    assert isinstance(sub1, TensorRTSubgraphOp)
    assert sub0.int8_calibrator is not None
    assert sub1.int8_calibrator is not None
    assert sub1.int8_calibrator.input_specs["mid_custom"][0] == (2, 4, 4, 4)

    p0_calib = cache_dir / "orin_det_part0.calib"
    p1_calib = cache_dir / "orin_det_part1.calib"
    assert p0_calib.exists() and p1_calib.exists()
    assert "x" in parse_trt_calibration_table(p0_calib.read_bytes())
    assert "mid_custom" in parse_trt_calibration_table(p1_calib.read_bytes())

    scaled_batches = [b * np.float32(7.5) for b in calib_batches]
    trt_graph_shifted = base_graph.compile_tensorrt(
        sample_x,
        fp16=True,
        int8=True,
        int8_calibrator=scaled_batches,
        cache_dir=tmp_path / "hybrid_int8_cache_2",
        fallback_device="cpu",
    )
    k1 = sub0.runner.cache_key({"x": (2, 3, 4, 4)})
    k2 = list(trt_graph_shifted.ops.values())[0].runner.cache_key({"x": (2, 3, 4, 4)})
    assert k1 != k2

    np.testing.assert_allclose(trt_graph.forward(sample_x).data, base_graph.forward(sample_x).data, rtol=1e-5, atol=1e-5)


def test_cuda_tensorrt_custom_plugin_template_fp32_fp16_cuda_and_whole_graph_fusion(tmp_path):
    preset_spec = make_preset_trt_plugin_spec(
        "fused_silu_scale_bias",
        op_type="OrinFusedSiluScaleBias",
        domain="orin.custom",
    )
    src_code = generate_trt_plugin_source(preset_spec)
    assert "IPluginV2DynamicExt" in src_code
    assert "IPluginCreator" in src_code
    assert "REGISTER_TENSORRT_PLUGIN(OrinFusedSiluScaleBiasPluginCreator)" in src_code
    assert "DataType::kHALF" in src_code
    assert "//" not in src_code and "/*" not in src_code

    plugin_dir = tmp_path / "orin_plugin_build"
    built = build_and_register_trt_plugin(
        preset_spec,
        plugin_dir,
        simulate_host=True,
        versions=[1],
    )
    assert built["library"].exists()
    assert built["makefile"].exists()
    assert built["metadata"]["op_type"] == "OrinFusedSiluScaleBias"
    assert built["metadata"]["num_inputs"] == 2

    rng = np.random.default_rng(5150)
    for dt, proto_dt, np_dt, tol in [
        ("float32", TensorProto.FLOAT, np.float32, 1e-5),
        ("float16", TensorProto.FLOAT16, np.float16, 5e-3),
    ]:
        bias_arr = np.array([0.15, -0.25, 0.35, -0.10], dtype=np_dt)
        g_p = helper.make_graph(
            [
                helper.make_node(
                    "OrinFusedSiluScaleBias",
                    ["x", "b"],
                    ["y"],
                    domain="orin.custom",
                    scale=1.25,
                    beta=0.8,
                ),
            ],
            f"plugin_prec_{dt}",
            [helper.make_tensor_value_info("x", proto_dt, [3, 4])],
            [helper.make_tensor_value_info("y", proto_dt, [3, 4])],
            initializer=[numpy_helper.from_array(bias_arr, "b")],
        )
        m_p = helper.make_model(
            g_p,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("orin.custom", 1)],
        )
        g_exec = Graph(ONNXImport(m_p, strict=True, optimize=True), ["x"], ["y"], device="cpu")
        x_val = rng.uniform(-2.0, 2.0, size=(3, 4)).astype(np_dt)
        out_val = g_exec.forward(Tensor(3, 4, dtype=dt, data=x_val)).data.astype(np.float64)
        v_ref = x_val.astype(np.float64) * 1.25 + bias_arr.astype(np.float64)
        ref_val = v_ref / (1.0 + np.exp(-0.8 * v_ref))
        np.testing.assert_allclose(out_val, ref_val, rtol=tol, atol=tol)

    custom_spec = TRTPluginSpec(
        op_type="OrinBevChannelGate",
        domain="orin.custom",
        num_inputs=2,
        num_outputs=1,
        attrs=[("gain", "float", 1.2), (" clamp_mode", "int", 1)[0:0] + ("mode", "int", 1)],
        scalar_expr=(
            "float g = 1.0f / (1.0f + expf(-gain * x1)); "
            "out0 = (mode == 1) ? (x0 * g) : (x0 + g);"
        ),
    )
    built_bev = build_and_register_trt_plugin(custom_spec, tmp_path / "bev_plugin", simulate_host=True)
    assert built_bev["library"].exists()

    w_conv = (rng.standard_normal((4, 3, 3, 3)) * 0.2).astype(np.float32)
    gate_bias = (rng.standard_normal((1, 4, 1, 1)) * 0.3).astype(np.float32)
    w_head = (rng.standard_normal((64, 6)) * 0.15).astype(np.float32)
    b_head = (rng.standard_normal((6,)) * 0.05).astype(np.float32)

    full_proto = helper.make_graph(
        [
            helper.make_node("Conv", ["x", "w_conv"], ["c1"], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["c1"], ["r1"]),
            helper.make_node("OrinBevChannelGate", ["r1", "gate_bias"], ["gated"], domain="orin.custom", gain=1.4, mode=1),
            helper.make_node("Flatten", ["gated"], ["flat"], axis=1),
            helper.make_node("Gemm", ["flat", "w_head", "b_head"], ["y"]),
        ],
        "orin_bev_full_trt_pipeline",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 6])],
        initializer=[
            numpy_helper.from_array(w_conv, "w_conv"),
            numpy_helper.from_array(gate_bias, "gate_bias"),
            numpy_helper.from_array(w_head, "w_head"),
            numpy_helper.from_array(b_head, "b_head"),
        ],
    )
    full_model = helper.make_model(
        full_proto,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("orin.custom", 1)],
    )

    x_in = rng.standard_normal((2, 3, 4, 4)).astype(np.float32)
    tx_in = Tensor(2, 3, 4, 4, dtype="float32", data=x_in)

    g_cpu = Graph(ONNXImport(full_model, strict=True, optimize=True), ["x"], ["y"], device="cpu")
    y_cpu = g_cpu.forward(tx_in).data

    cuda_so = tmp_path / "tensor_ops_cuda.so"
    script = REPO_ROOT / "tools" / "commands" / "build_cuda_runtime.sh"
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    subprocess.check_call(["bash", str(script), "--simulate-host", "--output", str(cuda_so)], cwd=str(REPO_ROOT), env=env)
    try:
        load_cuda_backend(str(cuda_so), force_reload=True)
        g_cuda = Graph(ONNXImport(full_model, strict=True, optimize=True), ["x"], ["y"], device="cuda")
        y_cuda = g_cuda.forward(tx_in).data
        np.testing.assert_allclose(y_cuda, y_cpu, rtol=1e-5, atol=1e-5)
    finally:
        unload_cuda_backend()

    calibrator = g_cpu.build_int8_calibrator(tx_in, num_synthetic_batches=4, algorithm="entropy")
    g_trt = g_cpu.compile_tensorrt(
        tx_in,
        fp16=True,
        int8=True,
        int8_calibrator=calibrator,
        dla_core=0,
        cache_dir=tmp_path / "unified_trt_cache",
        fallback_device="cpu",
    )
    trt_ops = list(g_trt.ops.values())
    assert len(trt_ops) == 1
    assert isinstance(trt_ops[0], TensorRTSubgraphOp)
    assert str(built_bev["library"].resolve()) in trt_ops[0].runner.plugin_libs
    assert any(n.domain == "orin.custom" and n.op_type == "OrinBevChannelGate" for n in trt_ops[0].onnx_model.graph.node)
    np.testing.assert_allclose(g_trt.forward(tx_in).data, y_cpu, rtol=1e-5, atol=1e-5)


def test_nvinfer_ipluginv2dynamicext_cpp_compile_serialize_and_enqueue(tmp_path):
    mock_inc = tmp_path / "mock_trt_include"
    mock_inc.mkdir()
    (mock_inc / "NvInfer.h").write_text(
        "\n".join([
            "#ifndef MOCK_NVINFER_H",
            "#define MOCK_NVINFER_H",
            "#include <cstddef>",
            "#include <cstdint>",
            "typedef void* cudaStream_t;",
            "namespace nvinfer1 {",
            "enum class DataType : int32_t { kFLOAT = 0, kHALF = 1, kINT8 = 2, kINT32 = 3 };",
            "enum class TensorFormat : int32_t { kLINEAR = 0, kCHW4 = 1 };",
            "enum class PluginFieldType : int32_t { kFLOAT16 = 0, kFLOAT32 = 1, kFLOAT64 = 2, kINT8 = 3, kINT16 = 4, kINT32 = 5 };",
            "struct Dims { static const int32_t MAX_DIMS = 8; int32_t nbDims; int32_t d[MAX_DIMS]; };",
            "struct IDimensionExpr {};",
            "struct DimsExprs { int32_t nbDims; const IDimensionExpr* d[8]; };",
            "class IExprBuilder {};",
            "struct PluginTensorDesc { Dims dims; DataType type; TensorFormat format; float scale; };",
            "struct DynamicPluginTensorDesc { PluginTensorDesc desc; Dims min; Dims max; };",
            "struct PluginField {",
            "    const char* name;",
            "    const void* data;",
            "    PluginFieldType type;",
            "    int32_t length;",
            "    PluginField(const char* n = nullptr, const void* d = nullptr, PluginFieldType t = PluginFieldType::kFLOAT32, int32_t l = 0)",
            "        : name(n), data(d), type(t), length(l) {}",
            "};",
            "struct PluginFieldCollection { int32_t nbFields; const PluginField* fields; };",
            "class IPluginV2 {",
            "public:",
            "    virtual ~IPluginV2() noexcept = default;",
            "    virtual const char* getPluginType() const noexcept = 0;",
            "    virtual const char* getPluginVersion() const noexcept = 0;",
            "    virtual int getNbOutputs() const noexcept = 0;",
            "    virtual int initialize() noexcept = 0;",
            "    virtual void terminate() noexcept = 0;",
            "    virtual size_t getSerializationSize() const noexcept = 0;",
            "    virtual void serialize(void* buffer) const noexcept = 0;",
            "    virtual void destroy() noexcept = 0;",
            "    virtual void setPluginNamespace(const char* pluginNamespace) noexcept = 0;",
            "    virtual const char* getPluginNamespace() const noexcept = 0;",
            "};",
            "class IPluginV2Ext : public IPluginV2 {",
            "public:",
            "    virtual DataType getOutputDataType(int index, const DataType* inputTypes, int nbInputs) const noexcept = 0;",
            "};",
            "class IPluginV2DynamicExt : public IPluginV2Ext {",
            "public:",
            "    virtual IPluginV2DynamicExt* clone() const noexcept = 0;",
            "    virtual DimsExprs getOutputDimensions(int outputIndex, const DimsExprs* inputs, int nbInputs, IExprBuilder& exprBuilder) noexcept = 0;",
            "    virtual bool supportsFormatCombination(int pos, const PluginTensorDesc* inOut, int nbInputs, int nbOutputs) noexcept = 0;",
            "    virtual void configurePlugin(const DynamicPluginTensorDesc* in, int nbInputs, const DynamicPluginTensorDesc* out, int nbOutputs) noexcept = 0;",
            "    virtual size_t getWorkspaceSize(const PluginTensorDesc* inputs, int nbInputs, const PluginTensorDesc* outputs, int nbOutputs) const noexcept = 0;",
            "    virtual int enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc, const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept = 0;",
            "};",
            "class IPluginCreator {",
            "public:",
            "    virtual ~IPluginCreator() noexcept = default;",
            "    virtual const char* getPluginName() const noexcept = 0;",
            "    virtual const char* getPluginVersion() const noexcept = 0;",
            "    virtual const PluginFieldCollection* getFieldNames() noexcept = 0;",
            "    virtual IPluginV2* createPlugin(const char* name, const PluginFieldCollection* fc) noexcept = 0;",
            "    virtual IPluginV2* deserializePlugin(const char* name, const void* serialData, size_t serialLength) noexcept = 0;",
            "    virtual void setPluginNamespace(const char* pluginNamespace) noexcept = 0;",
            "    virtual const char* getPluginNamespace() const noexcept = 0;",
            "};",
            "}",
            "extern \"C\" void mock_register_creator(nvinfer1::IPluginCreator* creator);",
            "#define REGISTER_TENSORRT_PLUGIN(name) \\",
            "    static name g_creator_##name; \\",
            "    namespace { struct AutoReg_##name { AutoReg_##name() { mock_register_creator(&g_creator_##name); } } g_autoreg_##name; }",
            "#endif",
            "",
        ]),
        encoding="utf-8",
    )
    (mock_inc / "NvInferRuntime.h").write_text("#include \"NvInfer.h\"\n", encoding="utf-8")

    spec = make_preset_trt_plugin_spec("coord_gate", op_type="OrinTrtCoordGate", domain="orin.custom")
    plugin_cu = tmp_path / "orin_trt_coord_gate.cu"
    plugin_cu.write_text(generate_trt_plugin_source(spec), encoding="utf-8")

    driver_cpp = tmp_path / "verify_trt_plugin.cpp"
    driver_cpp.write_text(
        "\n".join([
            "#include \"NvInfer.h\"",
            "#include <cmath>",
            "#include <cstdio>",
            "#include <vector>",
            "static nvinfer1::IPluginCreator* g_registered = nullptr;",
            "extern \"C\" void mock_register_creator(nvinfer1::IPluginCreator* creator) { g_registered = creator; }",
            "int main() {",
            "    if (!g_registered) return 10;",
            "    float alpha = 1.6f, shift = -0.3f;",
            "    nvinfer1::PluginField fields[2] = {",
            "        nvinfer1::PluginField(\"alpha\", &alpha, nvinfer1::PluginFieldType::kFLOAT32, 1),",
            "        nvinfer1::PluginField(\"shift\", &shift, nvinfer1::PluginFieldType::kFLOAT32, 1)",
            "    };",
            "    nvinfer1::PluginFieldCollection fc{2, fields};",
            "    nvinfer1::IPluginV2* base = g_registered->createPlugin(\"gate0\", &fc);",
            "    if (!base) return 11;",
            "    std::vector<uint8_t> buf(base->getSerializationSize());",
            "    base->serialize(buf.data());",
            "    base->destroy();",
            "    nvinfer1::IPluginV2* des = g_registered->deserializePlugin(\"gate0\", buf.data(), buf.size());",
            "    auto* dyn = static_cast<nvinfer1::IPluginV2DynamicExt*>(des)->clone();",
            "    des->destroy();",
            "    nvinfer1::PluginTensorDesc descs[2]{};",
            "    descs[0].dims.nbDims = 2; descs[0].dims.d[0] = 2; descs[0].dims.d[1] = 3;",
            "    descs[0].type = nvinfer1::DataType::kFLOAT; descs[0].format = nvinfer1::TensorFormat::kLINEAR;",
            "    descs[1] = descs[0];",
            "    if (!dyn->supportsFormatCombination(0, descs, 1, 1)) return 12;",
            "    if (!dyn->supportsFormatCombination(1, descs, 1, 1)) return 13;",
            "    descs[1].type = nvinfer1::DataType::kHALF;",
            "    if (dyn->supportsFormatCombination(1, descs, 1, 1)) return 14;",
            "    descs[1].type = nvinfer1::DataType::kFLOAT;",
            "    float in_data[6] = {-1.5f, -0.5f, 0.0f, 0.5f, 1.2f, 2.0f};",
            "    float out_data[6] = {0};",
            "    const void* ins[1] = {in_data};",
            "    void* outs[1] = {out_data};",
            "    if (dyn->enqueue(&descs[0], &descs[1], ins, outs, nullptr, nullptr) != 0) return 15;",
            "    for (int i = 0; i < 6; ++i) {",
            "        float ref = in_data[i] / (1.0f + std::exp(-(1.6f * in_data[i] - 0.3f)));",
            "        if (std::fabs(out_data[i] - ref) > 1e-5f) return 20 + i;",
            "    }",
            "    dyn->destroy();",
            "    return 0;",
            "}",
            "",
        ]),
        encoding="utf-8",
    )

    exe_path = tmp_path / "verify_trt_plugin_bin"
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    subprocess.run(
        [
            "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DONNX_TRT_ENABLE_NVINFER", f"-I{mock_inc}",
            "-x", "c++", str(plugin_cu), str(driver_cpp),
            "-o", str(exe_path), "-lm",
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(exe_path)], check=True, env=env)
