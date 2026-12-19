import os
from pathlib import Path
import shutil
import subprocess
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
import pytest

import nn
from nn import (
    CustomOperator,
    Graph,
    Tensor,
    TensorRTSubgraphOp,
    clear_custom_ops,
    cuda_is_available,
    cuda_reset_stats,
    cuda_runtime_stats,
    list_custom_ops,
    load_cuda_backend,
    partition_for_tensorrt,
    register_custom_op,
    trt_environment_info,
    unload_cuda_backend,
    unregister_custom_op,
)
from nn.ONNXImport import ONNXImport
from nn.Operators import (
    Celu,
    Elu,
    Erf,
    EXP,
    Gelu,
    HardSigmoid,
    HardSwish,
    LeakyRelu,
    Mish,
    Ops,
    PRelu,
    Selu,
    SIGMOID,
    Softplus,
    SwiGLU,
    Swish,
    TANH,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


def _unwrap_data(res):
    if isinstance(res, dict):
        return res["tensor"].data
    return res.data


@pytest.fixture(autouse=True)
def _clean_custom_op_registry():
    clear_custom_ops()
    yield
    clear_custom_ops()


@pytest.mark.parametrize("dtype", ["float32", "float64", "float16"])
def test_simd_transcendental_activations_accuracy_and_ieee_specials(dtype):
    rng = np.random.default_rng(2026)
    np_dt = {"float32": np.float32, "float64": np.float64, "float16": np.float16}[dtype]
    raw = rng.uniform(-8.0, 8.0, size=(131,)).astype(np.float64)
    raw[:7] = np.array([-120.0, -25.0, -1e-6, 0.0, 1e-6, 25.0, 120.0], dtype=np.float64)
    x_arr = raw.astype(np_dt)
    tx = Tensor(*x_arr.shape, dtype=dtype, data=x_arr)
    x64 = x_arr.astype(np.float64)

    rtol = 3e-3 if dtype == "float16" else 2e-5
    atol = 3e-3 if dtype == "float16" else 2e-5

    def ref_sigmoid(v):
        return np.where(
            v >= 0,
            1.0 / (1.0 + np.exp(-np.clip(v, -500, 500))),
            np.exp(np.clip(v, -500, 0)) / (1.0 + np.exp(np.clip(v, -500, 0))),
        )

    np.testing.assert_allclose(_unwrap_data(SIGMOID(["x"], ["y"], dtype=dtype).forward(tx)).astype(np.float64), ref_sigmoid(x64), rtol=rtol, atol=atol)
    np.testing.assert_allclose(_unwrap_data(TANH(["x"], ["y"], dtype=dtype).forward(tx)).astype(np.float64), np.tanh(x64), rtol=rtol, atol=atol)

    x_small = np.clip(x_arr, -10.0, 10.0).astype(np_dt)
    tx_small = Tensor(*x_small.shape, dtype=dtype, data=x_small)
    x_sm64 = x_small.astype(np.float64)
    np.testing.assert_allclose(_unwrap_data(EXP(["x"], ["y"], dtype=dtype).forward(tx_small)).astype(np.float64), np.exp(x_sm64), rtol=rtol, atol=atol)

    from math import erf as py_erf

    vec_erf = np.vectorize(py_erf)
    np.testing.assert_allclose(_unwrap_data(Erf(["x"], ["y"], dtype=dtype).forward(tx)).astype(np.float64), vec_erf(x64), rtol=rtol, atol=atol)

    gelu_exact_ref = 0.5 * x64 * (1.0 + vec_erf(x64 / np.sqrt(2.0)))
    np.testing.assert_allclose(_unwrap_data(Gelu(["x"], ["y"], approximate="none", dtype=dtype).forward(tx)).astype(np.float64), gelu_exact_ref, rtol=rtol, atol=atol)

    k_sqrt = np.sqrt(2.0 / np.pi)
    gelu_tanh_ref = 0.5 * x64 * (1.0 + np.tanh(k_sqrt * (x64 + 0.044715 * x64 * x64 * x64)))
    np.testing.assert_allclose(_unwrap_data(Gelu(["x"], ["y"], approximate="tanh", dtype=dtype).forward(tx)).astype(np.float64), gelu_tanh_ref, rtol=rtol, atol=atol)

    swish_ref = x64 * ref_sigmoid(1.35 * x64)
    np.testing.assert_allclose(_unwrap_data(Swish(["x"], ["y"], alpha=1.35, dtype=dtype).forward(tx)).astype(np.float64), swish_ref, rtol=rtol, atol=atol)

    up_arr = rng.uniform(-3.0, 3.0, size=(131,)).astype(np_dt)
    tup = Tensor(*up_arr.shape, dtype=dtype, data=up_arr)
    swiglu_ref = (x64 * ref_sigmoid(1.2 * x64)) * up_arr.astype(np.float64)
    np.testing.assert_allclose(_unwrap_data(SwiGLU(["g", "u"], ["y"], alpha=1.2, dtype=dtype).forward(tx, tup)).astype(np.float64), swiglu_ref, rtol=rtol, atol=atol)

    sp_ref = np.log1p(np.exp(-np.abs(x_sm64))) + np.maximum(x_sm64, 0.0)
    np.testing.assert_allclose(_unwrap_data(Softplus(["x"], ["y"], dtype=dtype).forward(tx_small)).astype(np.float64), sp_ref, rtol=rtol, atol=atol)

    mish_ref = x_sm64 * np.tanh(sp_ref)
    np.testing.assert_allclose(_unwrap_data(Mish(["x"], ["y"], dtype=dtype).forward(tx_small)).astype(np.float64), mish_ref, rtol=rtol, atol=atol)

    hs_ref = x64 * np.clip(x64 / 6.0 + 0.5, 0.0, 1.0)
    np.testing.assert_allclose(_unwrap_data(HardSwish(["x"], ["y"], dtype=dtype).forward(tx)).astype(np.float64), hs_ref, rtol=rtol, atol=atol)

    hsig_ref = np.clip(0.2 * x64 + 0.5, 0.0, 1.0)
    np.testing.assert_allclose(_unwrap_data(HardSigmoid(["x"], ["y"], alpha=0.2, beta=0.5, dtype=dtype).forward(tx)).astype(np.float64), hsig_ref, rtol=rtol, atol=atol)

    elu_ref = np.where(x_sm64 >= 0.0, x_sm64, 1.3 * (np.exp(x_sm64) - 1.0))
    np.testing.assert_allclose(_unwrap_data(Elu(["x"], ["y"], alpha=1.3, dtype=dtype).forward(tx_small)).astype(np.float64), elu_ref, rtol=rtol, atol=atol)

    selu_a, selu_g = 1.6732631921768188, 1.0507009873554805
    selu_ref = selu_g * np.where(x_sm64 > 0.0, x_sm64, selu_a * (np.exp(x_sm64) - 1.0))
    np.testing.assert_allclose(_unwrap_data(Selu(["x"], ["y"], alpha=selu_a, gamma=selu_g, dtype=dtype).forward(tx_small)).astype(np.float64), selu_ref, rtol=rtol, atol=atol)

    lrelu_ref = np.where(x64 >= 0.0, x64, 0.05 * x64)
    np.testing.assert_allclose(_unwrap_data(LeakyRelu(["x"], ["y"], alpha=0.05, dtype=dtype).forward(tx)).astype(np.float64), lrelu_ref, rtol=rtol, atol=atol)

    slope_arr = np.array([0.15], dtype=np_dt)
    tslope = Tensor(1, dtype=dtype, data=slope_arr)
    prelu_ref = np.where(x64 >= 0.0, x64, float(slope_arr[0]) * x64)
    np.testing.assert_allclose(_unwrap_data(PRelu(["x", "s"], ["y"], dtype=dtype).forward(tx, tslope)).astype(np.float64), prelu_ref, rtol=rtol, atol=atol)

    if dtype == "float32":
        celu_ref = np.maximum(0.0, x_sm64) + np.minimum(0.0, 1.5 * (np.exp(x_sm64 / 1.5) - 1.0))
        np.testing.assert_allclose(_unwrap_data(Celu(["x"], ["y"], alpha=1.5, dtype="float32").forward(tx_small)).astype(np.float64), celu_ref, rtol=2e-5, atol=2e-5)

        sp_in = np.array([np.nan, np.inf, -np.inf, 0.0], dtype=np.float32)
        tsp = Tensor(4, dtype="float32", data=sp_in)
        sw_out = _unwrap_data(Swish(["x"], ["y"], dtype="float32").forward(tsp))
        assert np.isnan(sw_out[0])
        assert np.isposinf(sw_out[1])
        assert sw_out[2] == 0.0
        assert sw_out[3] == 0.0


def test_compound_graph_fusions_qkv_gate_up_swiglu_add_norm_conv_gemm():
    rng = np.random.default_rng(7788)
    b, s, d, ff = 2, 7, 16, 24

    wq = rng.standard_normal((d, d)).astype(np.float32) * 0.1
    wk = rng.standard_normal((d, d // 2)).astype(np.float32) * 0.1
    wv = rng.standard_normal((d, d // 2)).astype(np.float32) * 0.1
    wo = rng.standard_normal((2 * d, d)).astype(np.float32) * 0.1
    rms1_w = rng.uniform(0.7, 1.3, size=(d,)).astype(np.float32)
    w_gate = rng.standard_normal((d, ff)).astype(np.float32) * 0.1
    w_up = rng.standard_normal((d, ff)).astype(np.float32) * 0.1
    w_down = rng.standard_normal((ff, d)).astype(np.float32) * 0.1
    ln_w = rng.uniform(0.7, 1.3, size=(d,)).astype(np.float32)
    ln_b = rng.standard_normal((d,)).astype(np.float32) * 0.05

    inits = [
        numpy_helper.from_array(wq, "wq"),
        numpy_helper.from_array(wk, "wk"),
        numpy_helper.from_array(wv, "wv"),
        numpy_helper.from_array(wo, "wo"),
        numpy_helper.from_array(rms1_w, "rms1_w"),
        numpy_helper.from_array(w_gate, "w_gate"),
        numpy_helper.from_array(w_up, "w_up"),
        numpy_helper.from_array(w_down, "w_down"),
        numpy_helper.from_array(ln_w, "ln_w"),
        numpy_helper.from_array(ln_b, "ln_b"),
    ]
    nodes = [
        helper.make_node("MatMul", ["x", "wq"], ["q"]),
        helper.make_node("MatMul", ["x", "wk"], ["k"]),
        helper.make_node("MatMul", ["x", "wv"], ["v"]),
        helper.make_node("Concat", ["q", "k", "v"], ["qkv_cat"], axis=-1),
        helper.make_node("MatMul", ["qkv_cat", "wo"], ["attn_proj"]),
        helper.make_node("Add", ["x", "attn_proj"], ["res1"]),
        helper.make_node("RMSNormalization", ["res1", "rms1_w"], ["norm1"], axis=-1, epsilon=1e-5),
        helper.make_node("MatMul", ["norm1", "w_gate"], ["gate"]),
        helper.make_node("MatMul", ["norm1", "w_up"], ["up"]),
        helper.make_node("Sigmoid", ["gate"], ["gate_sig"]),
        helper.make_node("Mul", ["gate", "gate_sig"], ["gate_silu"]),
        helper.make_node("Mul", ["gate_silu", "up"], ["mlp_hidden"]),
        helper.make_node("MatMul", ["mlp_hidden", "w_down"], ["mlp_out"]),
        helper.make_node("Add", ["res1", "mlp_out"], ["res2"]),
        helper.make_node("LayerNormalization", ["res2", "ln_w", "ln_b"], ["y"], axis=-1, epsilon=1e-5),
    ]
    g_proto = helper.make_graph(
        nodes,
        "compound_llm_block",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [b, s, d])],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [b, s, d]),
            helper.make_tensor_value_info("res1", TensorProto.FLOAT, [b, s, d]),
        ],
        initializer=inits,
    )
    model = helper.make_model(g_proto, opset_imports=[helper.make_opsetid("", 23)])

    g_opt = Graph(ONNXImport(model, strict=True, optimize=True), ["x"], ["y", "res1"], optimize_ir=True)
    g_raw = Graph(ONNXImport(model, strict=True, optimize=False), ["x"], ["y", "res1"], optimize_ir=False)

    opt_names = [op.__class__.__name__ for op in g_opt._optimized_exec_ops if op.__class__.__name__ != "Constant"]
    assert opt_names.count("FusedHorizontalMatMul") == 2
    assert "FusedAddRMSNorm" in opt_names
    assert "FusedAddLayerNorm" in opt_names
    assert "SwiGLU" in opt_names

    x_np = rng.standard_normal((b, s, d)).astype(np.float32)
    ref_y, ref_res1 = ReferenceEvaluator(model).run(None, {"x": x_np})
    tx = Tensor(*x_np.shape, dtype="float32", data=x_np)
    out_y, out_res1 = g_opt.forward(tx)
    raw_y, raw_res1 = g_raw.forward(tx)

    np.testing.assert_allclose(out_y.data, ref_y, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out_res1.data, ref_res1, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out_y.data, raw_y.data, rtol=1e-5, atol=1e-5)

    gw = rng.standard_normal((12, 10)).astype(np.float32)
    gb = rng.standard_normal((10,)).astype(np.float32)
    gemm_graph = helper.make_graph(
        [
            helper.make_node("Gemm", ["gx", "gw", "gb"], ["g1"], alpha=1.1, beta=0.9),
            helper.make_node("Relu", ["g1"], ["gy"]),
        ],
        "gemm_relu_test",
        [helper.make_tensor_value_info("gx", TensorProto.FLOAT, [5, 12])],
        [helper.make_tensor_value_info("gy", TensorProto.FLOAT, [5, 10])],
        initializer=[numpy_helper.from_array(gw, "gw"), numpy_helper.from_array(gb, "gb")],
    )
    gemm_model = helper.make_model(gemm_graph, opset_imports=[helper.make_opsetid("", 17)])
    g_gemm = Graph(ONNXImport(gemm_model, strict=True, optimize=True), ["gx"], ["gy"])
    assert any(op.__class__.__name__ == "FusedGemmRelu" for op in g_gemm._optimized_exec_ops)
    gx_np = rng.standard_normal((5, 12)).astype(np.float32)
    np.testing.assert_allclose(
        g_gemm.forward(Tensor(5, 12, dtype="float32", data=gx_np)).data,
        ReferenceEvaluator(gemm_model).run(None, {"gx": gx_np})[0],
        rtol=1e-5,
        atol=1e-5,
    )


def test_pure_c_graph_vm_single_ffi_and_arena_reuse_cpu_and_cuda(monkeypatch, tmp_path):
    rng = np.random.default_rng(9090)
    n, d = 16, 32
    inits = []
    nodes = []
    prev = "x"
    for idx in range(6):
        w_name = f"w_{idx}"
        s_name = f"s_{idx}"
        w = (rng.standard_normal((d, d)) * 0.15).astype(np.float32)
        sc = rng.uniform(0.8, 1.2, size=(d,)).astype(np.float32)
        inits.append(numpy_helper.from_array(w, w_name))
        inits.append(numpy_helper.from_array(sc, s_name))
        mm_out = f"mm_{idx}"
        sw_out = f"sw_{idx}"
        nxt = "y" if idx == 5 else f"h_{idx}"
        nodes.append(helper.make_node("MatMul", [prev, w_name], [mm_out]))
        nodes.append(helper.make_node("Swish", [mm_out], [sw_out]))
        nodes.append(helper.make_node("Add", [prev, sw_out], [f"add_{idx}"]))
        nodes.append(helper.make_node("RMSNormalization", [f"add_{idx}", s_name], [nxt], axis=-1, epsilon=1e-5))
        prev = nxt

    model = helper.make_model(
        helper.make_graph(
            nodes,
            "deep_arena_chain",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [n, d])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [n, d])],
            initializer=inits,
        ),
        opset_imports=[helper.make_opsetid("", 24)],
    )
    x_np = rng.standard_normal((n, d)).astype(np.float32)
    ref_y = ReferenceEvaluator(model).run(None, {"x": x_np})[0]
    tx = Tensor(n, d, dtype="float32", data=x_np)

    g_cpu = Graph(ONNXImport(model, strict=True, optimize=True), ["x"], ["y"], device="cpu")
    out_cpu = g_cpu.forward(tx)
    np.testing.assert_allclose(out_cpu.data, ref_y, rtol=1e-5, atol=1e-5)

    stats = g_cpu.arena_memory_stats()
    assert stats["c_vm_active"] is True
    assert stats["ffi_calls_per_forward"] == 1
    assert stats["num_intermediate_tensors"] >= 10
    assert stats["num_arena_buffers"] <= 4
    assert stats["memory_saved_bytes"] > 0
    assert stats["memory_reuse_ratio"] >= 2.5

    lib = Ops._get_lib()
    orig_exec = lib.graph_plan_execute
    ffi_counter = []

    def _counted_exec(*args):
        ffi_counter.append(1)
        return orig_exec(*args)

    monkeypatch.setattr(lib, "graph_plan_execute", _counted_exec)
    out_cpu_2 = g_cpu.forward(tx)
    assert len(ffi_counter) == 1
    np.testing.assert_allclose(out_cpu_2.data, ref_y, rtol=1e-5, atol=1e-5)
    monkeypatch.undo()

    cuda_so = tmp_path / "tensor_ops_cuda.so"
    script = REPO_ROOT / "tools" / "commands" / "build_cuda_runtime.sh"
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    subprocess.check_call(
        ["bash", str(script), "--simulate-host", "--output", str(cuda_so)],
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert cuda_so.exists()

    try:
        loaded = load_cuda_backend(str(cuda_so), force_reload=True)
        assert loaded is not None
        assert cuda_is_available()

        g_cuda = Graph(ONNXImport(model, strict=True, optimize=True), ["x"], ["y"], device="cuda")
        out_cuda_warm = g_cuda.forward(tx)
        np.testing.assert_allclose(out_cuda_warm.data, ref_y, rtol=1e-5, atol=1e-5)

        cuda_reset_stats()
        x_np_2 = rng.standard_normal((n, d)).astype(np.float32)
        tx_2 = Tensor(n, d, dtype="float32", data=x_np_2)
        out_cuda_2 = g_cuda.forward(tx_2)
        c_stats = cuda_runtime_stats()
        assert c_stats["h2d_transfers"] == 1
        assert c_stats["d2h_transfers"] == 1
        np.testing.assert_allclose(out_cuda_2.data, ReferenceEvaluator(model).run(None, {"x": x_np_2})[0], rtol=1e-5, atol=1e-5)
    finally:
        unload_cuda_backend()


def test_custom_operator_python_and_external_c_plugin(tmp_path):
    @register_custom_op("AffineGating", domain="orin.custom", versions=[1])
    def _affine_gating(x, scale=1.0, shift=0.0):
        return (x * np.float32(scale) + np.float32(shift)) * (1.0 / (1.0 + np.exp(-x)))

    registered = list_custom_ops()
    assert any(item["domain"] == "orin.custom" and item["op_type"] == "AffineGating" for item in registered)

    g_py_proto = helper.make_graph(
        [
            helper.make_node("Relu", ["x"], ["r"]),
            helper.make_node("AffineGating", ["r"], ["y"], domain="orin.custom", scale=1.5, shift=0.25),
        ],
        "py_custom_op_graph",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 8])],
    )
    m_py = helper.make_model(
        g_py_proto,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("orin.custom", 1)],
    )
    ops_py = ONNXImport(m_py, strict=True, optimize=True)
    g_py = Graph(ops_py, ["x"], ["y"])
    x_in = np.linspace(-2.0, 2.0, 32, dtype=np.float32).reshape(4, 8)
    out_py = g_py.forward(Tensor(4, 8, dtype="float32", data=x_in)).data
    r_ref = np.maximum(x_in, 0.0)
    expected_py = (r_ref * 1.5 + 0.25) * (1.0 / (1.0 + np.exp(-r_ref)))
    np.testing.assert_allclose(out_py, expected_py, rtol=1e-6, atol=1e-6)

    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    plugin_c = tmp_path / "orin_ext_plugin.c"
    plugin_so = tmp_path / "liborin_ext_plugin.so"
    plugin_c.write_text(
        "\n".join([
            "#include <math.h>",
            "#include <stddef.h>",
            "typedef struct { void* data; int* shape; int ndim; size_t size; int dtype; } CTensorABI;",
            "void orin_fused_scale_add_forward(const CTensorABI* x, const CTensorABI* b, CTensorABI* y, float alpha) {",
            "    const float* xp = (const float*)x->data;",
            "    const float* bp = (const float*)b->data;",
            "    float* yp = (float*)y->data;",
            "    for (size_t i = 0; i < y->size; ++i) {",
            "        float v = xp[i] * alpha + bp[i % b->size];",
            "        yp[i] = v / (1.0f + expf(-v));",
            "    }",
            "}",
            "",
        ]),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    subprocess.check_call([cc, "-O2", "-shared", "-fPIC", str(plugin_c), "-o", str(plugin_so), "-lm"], env=env)

    register_custom_op(
        "NativeFusedScaleSilu",
        domain="orin.custom",
        c_library=str(plugin_so),
        c_symbol="orin_fused_scale_add_forward",
        attr_signature=[("alpha", "float", 1.0)],
        shape_fn=lambda x_shp, b_shp, **kw: x_shp,
        output_dtypes=["float32"],
    )

    bias_arr = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
    g_c_proto = helper.make_graph(
        [
            helper.make_node("NativeFusedScaleSilu", ["x", "b"], ["c_mid"], domain="orin.custom", alpha=0.8),
            helper.make_node("Relu", ["c_mid"], ["y"]),
        ],
        "c_plugin_graph",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [3, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [3, 4])],
        initializer=[numpy_helper.from_array(bias_arr, "b")],
    )
    m_c = helper.make_model(
        g_c_proto,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("orin.custom", 1)],
    )
    g_c = Graph(ONNXImport(m_c, strict=True, optimize=True), ["x"], ["y"])
    x_c = np.linspace(-1.5, 2.5, 12, dtype=np.float32).reshape(3, 4)
    out_c = g_c.forward(Tensor(3, 4, dtype="float32", data=x_c)).data
    v_ref = x_c * np.float32(0.8) + bias_arr
    expected_c = np.maximum(v_ref / (1.0 + np.exp(-v_ref)), 0.0)
    np.testing.assert_allclose(out_c, expected_c, rtol=1e-6, atol=1e-6)
    assert unregister_custom_op("NativeFusedScaleSilu", domain="orin.custom") is True


def test_tensorrt_orin_x86_hybrid_subgraph_partition_export_and_fallback(tmp_path):
    info = trt_environment_info()
    assert "arch" in info and "is_jetson_orin" in info and "dla_supported" in info

    @register_custom_op("OrinSensorCalib", domain="orin.custom")
    def _sensor_calib(x, gain=1.25):
        return np.tanh(x * np.float32(gain))

    rng = np.random.default_rng(4242)
    w_conv = (rng.standard_normal((4, 3, 3, 3)) * 0.2).astype(np.float32)
    b_conv = rng.standard_normal((4,)).astype(np.float32) * 0.05
    bn_s = rng.uniform(0.8, 1.2, size=(4,)).astype(np.float32)
    bn_b = rng.standard_normal((4,)).astype(np.float32) * 0.02
    bn_m = rng.standard_normal((4,)).astype(np.float32) * 0.02
    bn_v = rng.uniform(0.5, 1.5, size=(4,)).astype(np.float32)
    w_fc = (rng.standard_normal((64, 6)) * 0.15).astype(np.float32)
    b_fc = rng.standard_normal((6,)).astype(np.float32) * 0.05
    ln_w = rng.uniform(0.9, 1.1, size=(6,)).astype(np.float32)
    ln_b = rng.standard_normal((6,)).astype(np.float32) * 0.01

    g_proto = helper.make_graph(
        [
            helper.make_node("Conv", ["x", "w_conv", "b_conv"], ["c1"], pads=[1, 1, 1, 1]),
            helper.make_node("BatchNormalization", ["c1", "bn_s", "bn_b", "bn_m", "bn_v"], ["bn1"], epsilon=1e-5),
            helper.make_node("Relu", ["bn1"], ["r1"]),
            helper.make_node("OrinSensorCalib", ["r1"], ["cal"], domain="orin.custom", gain=0.9),
            helper.make_node("Flatten", ["cal"], ["flat"], axis=1),
            helper.make_node("Gemm", ["flat", "w_fc", "b_fc"], ["fc1"]),
            helper.make_node("Relu", ["fc1"], ["fc_relu"]),
            helper.make_node("LayerNormalization", ["fc_relu", "ln_w", "ln_b"], ["y"], axis=-1, epsilon=1e-5),
        ],
        "orin_hybrid_pipeline",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 6])],
        initializer=[
            numpy_helper.from_array(w_conv, "w_conv"),
            numpy_helper.from_array(b_conv, "b_conv"),
            numpy_helper.from_array(bn_s, "bn_s"),
            numpy_helper.from_array(bn_b, "bn_b"),
            numpy_helper.from_array(bn_m, "bn_m"),
            numpy_helper.from_array(bn_v, "bn_v"),
            numpy_helper.from_array(w_fc, "w_fc"),
            numpy_helper.from_array(b_fc, "b_fc"),
            numpy_helper.from_array(ln_w, "ln_w"),
            numpy_helper.from_array(ln_b, "ln_b"),
        ],
    )
    model = helper.make_model(
        g_proto,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("orin.custom", 1)],
    )

    x_np = rng.standard_normal((2, 3, 4, 4)).astype(np.float32)
    tx = Tensor(2, 3, 4, 4, dtype="float32", data=x_np)

    base_graph = Graph(ONNXImport(model, strict=True, optimize=True), ["x"], ["y"], device="cpu")
    expected = base_graph.forward(tx).data

    trt_graph = base_graph.compile_tensorrt(
        tx,
        fp16=True,
        int8=False,
        dla_core=0,
        gpu_fallback=True,
        cache_dir=tmp_path / "trt_cache",
        allow_fallback=True,
        fallback_device="cpu",
    )

    part_ops = list(trt_graph.ops.values())
    assert len(part_ops) == 3
    assert isinstance(part_ops[0], TensorRTSubgraphOp)
    assert isinstance(part_ops[1], CustomOperator)
    assert isinstance(part_ops[2], TensorRTSubgraphOp)

    onnx.checker.check_model(part_ops[0].onnx_model)
    onnx.checker.check_model(part_ops[2].onnx_model)

    key_dla0 = part_ops[0].runner.cache_key({"x": (2, 3, 4, 4)})
    trt_graph_int8 = partition_for_tensorrt(
        base_graph,
        sample_inputs=[tx],
        fp16=True,
        int8=True,
        dla_core=1,
        cache_dir=tmp_path / "trt_cache",
        fallback_device="cpu",
    )
    key_dla1_int8 = list(trt_graph_int8.ops.values())[0].runner.cache_key({"x": (2, 3, 4, 4)})
    assert key_dla0 != key_dla1_int8

    out_hybrid = trt_graph.forward(tx).data
    np.testing.assert_allclose(out_hybrid, expected, rtol=1e-5, atol=1e-5)

    trt_merged = partition_for_tensorrt(
        base_graph,
        sample_inputs=[tx],
        plugin_ops={("orin.custom", "OrinSensorCalib")},
        fallback_device="cpu",
    )
    merged_ops = list(trt_merged.ops.values())
    assert len(merged_ops) == 1
    assert isinstance(merged_ops[0], TensorRTSubgraphOp)
    assert any(n.domain == "orin.custom" and n.op_type == "OrinSensorCalib" for n in merged_ops[0].onnx_model.graph.node)
    np.testing.assert_allclose(trt_merged.forward(tx).data, expected, rtol=1e-5, atol=1e-5)

    if not nn.trt_is_available():
        trt_strict = partition_for_tensorrt(base_graph, sample_inputs=[tx], allow_fallback=False, fallback_device="cpu")
        with pytest.raises(RuntimeError):
            trt_strict.forward(tx)
