from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request
import numpy as np
import pytest

import nn
import orinflow as of
from nn import Graph, Tensor
from nn.arch_ops import GatedDeltaNet
from nn.otplan import OTPlanSession, export_graph_to_otplan
from tests.test_phase13_orinflow_all_three_stages import _write_json_capable_otbpe


REPO_ROOT = Path(__file__).resolve().parent.parent


def _clean_compiler_env() -> dict:
    env = dict(os.environ)
    for k in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS", "TENSOR_OPS_LIB"):
        env.pop(k, None)
    return env


@pytest.fixture(scope="module", autouse=True)
def _phase18_isolated_cuda_sim(tmp_path_factory):
    so_dir = tmp_path_factory.mktemp("p18_cuda_sim")
    so_path = so_dir / "tensor_ops_cuda_p18.so"
    script = REPO_ROOT / "tools/commands/build_cuda_runtime.sh"
    subprocess.run(
        ["bash", "--norc", str(script), "--simulate-host", "--force", "--output", str(so_path)],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    prev_env = os.environ.get("TENSOR_OPS_CUDA_LIB")
    os.environ["TENSOR_OPS_CUDA_LIB"] = str(so_path)
    nn.load_cuda_backend(str(so_path), force_reload=True)
    try:
        yield so_path
    finally:
        nn.set_default_device("cpu")
        nn.unload_cuda_backend()
        if prev_env is None:
            os.environ.pop("TENSOR_OPS_CUDA_LIB", None)
        else:
            os.environ["TENSOR_OPS_CUDA_LIB"] = prev_env


def _numpy_reference_gated_deltanet(
    mixed_qkv: np.ndarray,
    z: np.ndarray,
    b_proj: np.ndarray,
    a_proj: np.ndarray,
    conv_w: np.ndarray,
    conv_b: np.ndarray,
    a_log: np.ndarray,
    dt_bias: np.ndarray,
    norm_w: np.ndarray,
    past_conv: np.ndarray,
    past_ssm: np.ndarray,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    B, S, C = mixed_qkv.shape
    K = conv_w.shape[-1]
    st_len = K - 1
    w_2d = conv_w.reshape(C, K).astype(np.float64)
    b_1d = conv_b.reshape(C).astype(np.float64)

    x_cat = np.concatenate([past_conv.astype(np.float64), np.transpose(mixed_qkv.astype(np.float64), (0, 2, 1))], axis=2)
    next_conv = x_cat[:, :, -st_len:].astype(np.float32)

    conv_act = np.zeros((B, S, C), dtype=np.float64)
    for t in range(S):
        win = x_cat[:, :, t : t + K]
        acc = np.sum(win * w_2d[None, :, :], axis=2) + b_1d[None, :]
        conv_act[:, t, :] = acc / (1.0 + np.exp(-acc))

    qk_dim = num_k_heads * head_k_dim
    v_dim = num_v_heads * head_v_dim
    q_raw = conv_act[:, :, :qk_dim].reshape(B, S, num_k_heads, head_k_dim)
    k_raw = conv_act[:, :, qk_dim : 2 * qk_dim].reshape(B, S, num_k_heads, head_k_dim)
    v_raw = conv_act[:, :, 2 * qk_dim : 2 * qk_dim + v_dim].reshape(B, S, num_v_heads, head_v_dim)

    q_norm = q_raw / np.sqrt(np.sum(q_raw * q_raw, axis=-1, keepdims=True) + eps)
    q_norm = q_norm * (1.0 / np.sqrt(float(head_k_dim)))
    k_norm = k_raw / np.sqrt(np.sum(k_raw * k_raw, axis=-1, keepdims=True) + eps)

    rep = num_v_heads // num_k_heads
    if rep > 1:
        q_norm = np.repeat(q_norm, rep, axis=2)
        k_norm = np.repeat(k_norm, rep, axis=2)

    a_exp = np.exp(a_log.astype(np.float64))[None, None, :]
    x_dt = a_proj.astype(np.float64) + dt_bias.astype(np.float64)[None, None, :]
    sp = np.where(x_dt > 20.0, x_dt, np.log1p(np.exp(x_dt)))
    g = -a_exp * sp
    alpha = np.exp(g)
    beta = 1.0 / (1.0 + np.exp(-b_proj.astype(np.float64)))

    state = past_ssm.astype(np.float64).copy()
    out_heads = np.zeros((B, S, num_v_heads, head_v_dim), dtype=np.float64)
    for t in range(S):
        state = state * alpha[:, t, :, None, None]
        kt = k_norm[:, t, :, :]
        vt = v_raw[:, t, :, :]
        qt = q_norm[:, t, :, :]
        kv_mem = np.einsum("bhkv,bhk->bhv", state, kt)
        delta = (vt - kv_mem) * beta[:, t, :, None]
        state = state + np.einsum("bhk,bhv->bhkv", kt, delta)
        out_heads[:, t, :, :] = np.einsum("bhkv,bhk->bhv", state, qt)

    rms = np.sqrt(np.mean(out_heads * out_heads, axis=-1, keepdims=True) + eps)
    normed = (out_heads / rms) * norm_w.astype(np.float64)[None, None, None, :]
    z_heads = z.astype(np.float64).reshape(B, S, num_v_heads, head_v_dim)
    z_silu = z_heads / (1.0 + np.exp(-z_heads))
    y = (normed * z_silu).reshape(B, S, v_dim).astype(np.float32)
    return y, next_conv, state.astype(np.float32)


def test_gated_deltanet_cpu_cuda_numerical_and_recurrent_snapshot_rollback(tmp_path: Path):
    rng = np.random.default_rng(20261217)
    B = 1
    Hk = 2
    Hv = 4
    Dk = 16
    Dv = 16
    K = 4
    C_qkv = 2 * Hk * Dk + Hv * Dv
    V_tot = Hv * Dv
    max_S = 16

    cw = Tensor(C_qkv, 1, K, data=(rng.standard_normal((C_qkv, 1, K)) * 0.2).astype(np.float32))
    cb = Tensor(C_qkv, data=(rng.standard_normal((C_qkv,)) * 0.05).astype(np.float32))
    alog = Tensor(Hv, data=rng.uniform(-1.5, 0.3, size=(Hv,)).astype(np.float32))
    dtb = Tensor(Hv, data=rng.uniform(-0.2, 0.2, size=(Hv,)).astype(np.float32))
    nw = Tensor(Dv, data=rng.uniform(0.7, 1.3, size=(Dv,)).astype(np.float32))

    op = GatedDeltaNet(
        inputs=["qkv", "z", "b", "a", "cw", "cb", "alog", "dtb", "nw", "pconv", "pssm"],
        outputs=["y", "nconv", "nssm"],
        num_k_heads=Hk,
        num_v_heads=Hv,
        head_k_dim=Dk,
        head_v_dim=Dv,
        conv_kernel=K,
        rms_eps=1e-6,
    )
    g = Graph(
        [
            nn.Operators.Constant([], ["cw"], value=cw),
            nn.Operators.Constant([], ["cb"], value=cb),
            nn.Operators.Constant([], ["alog"], value=alog),
            nn.Operators.Constant([], ["dtb"], value=dtb),
            nn.Operators.Constant([], ["nw"], value=nw),
            op,
        ],
        input_name=["qkv", "z", "b", "a", "pconv", "pssm"],
        output_name=["y", "nconv", "nssm"],
    )

    plan_path = tmp_path / "gdn_stateful.otplan"
    export_graph_to_otplan(
        g,
        plan_path,
        Tensor(B, max_S, C_qkv),
        Tensor(B, max_S, V_tot),
        Tensor(B, max_S, Hv),
        Tensor(B, max_S, Hv),
        Tensor(B, C_qkv, K - 1),
        Tensor(B, Hv, Dk, Dv),
        state_pairs=[("pconv", "nconv"), ("pssm", "nssm")],
    )

    def _rand_step(seq_len: int):
        return (
            (rng.standard_normal((B, seq_len, C_qkv)) * 0.4).astype(np.float32),
            (rng.standard_normal((B, seq_len, V_tot)) * 0.4).astype(np.float32),
            (rng.standard_normal((B, seq_len, Hv)) * 0.5).astype(np.float32),
            (rng.standard_normal((B, seq_len, Hv)) * 0.5).astype(np.float32),
        )

    chunk1 = _rand_step(5)
    chunk_bad = _rand_step(3)
    chunk2 = _rand_step(3)
    step3 = _rand_step(1)

    ref_conv = np.zeros((B, C_qkv, K - 1), dtype=np.float32)
    ref_ssm = np.zeros((B, Hv, Dk, Dv), dtype=np.float32)
    y_ref1, ref_conv, ref_ssm = _numpy_reference_gated_deltanet(
        *chunk1, cw.data, cb.data, alog.data, dtb.data, nw.data, ref_conv, ref_ssm, Hk, Hv, Dk, Dv
    )
    y_ref2, ref_conv, ref_ssm = _numpy_reference_gated_deltanet(
        *chunk2, cw.data, cb.data, alog.data, dtb.data, nw.data, ref_conv, ref_ssm, Hk, Hv, Dk, Dv
    )
    y_ref3, ref_conv, ref_ssm = _numpy_reference_gated_deltanet(
        *step3, cw.data, cb.data, alog.data, dtb.data, nw.data, ref_conv, ref_ssm, Hk, Hv, Dk, Dv
    )

    expected_rec_bytes = (B * C_qkv * (K - 1) + B * Hv * Dk * Dv) * 4
    cpu_outs = []
    for dev in ("cpu", "cuda"):
        with OTPlanSession(plan_path, device=dev) as sess:
            assert sess.recurrent_state_bytes == expected_rec_bytes
            y1 = sess.run_dynamic(*chunk1).data
            np.testing.assert_allclose(y1, y_ref1, rtol=1e-4, atol=2e-5)

            snap = sess.export_recurrent_state()
            assert len(snap) == expected_rec_bytes

            _ = sess.run_dynamic(*chunk_bad)
            sess.import_recurrent_state(snap)

            y2 = sess.run_dynamic(*chunk2).data
            y3 = sess.run_dynamic(*step3).data
            np.testing.assert_allclose(y2, y_ref2, rtol=1e-4, atol=2e-5)
            np.testing.assert_allclose(y3, y_ref3, rtol=1e-4, atol=2e-5)
            cpu_outs.append((y1, y2, y3))

    for a, b in zip(cpu_outs[0], cpu_outs[1]):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_qwen3_8_hybrid_backbone_mtp_export_and_lossless_speculative_decoding(tmp_path: Path):
    for mode, bits, gate_kind, mtp_kind in (
        ("aligned", 4, "swish", "full_attention"),
        ("adversarial", None, "sigmoid", "linear_attention"),
    ):
        ckpt_dir = tmp_path / f"qwen38_ckpt_{mode}"
        bundle_dir = tmp_path / f"qwen38_bundle_{mode}"
        of.build_synthetic_qwen3_8_hybrid_checkpoint(
            ckpt_dir,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            vocab_size=96,
            mtp_mode=mode,
            mtp_layer_type=mtp_kind,
            output_gate_type=gate_kind,
        )
        bundle = of.export_qwen_hybrid_and_mtp_bundle(
            ckpt_dir,
            bundle_dir,
            bits=bits,
            max_seq_len=64,
        )
        assert bundle["backbone"]["gated_deltanet_layers"] == 3
        assert bundle["backbone"]["gated_attention_layers"] == 1
        assert bundle["backbone"]["return_hidden_states"] is True
        assert bundle["mtp"]["unquantized_fusion_fc"] is True

        prompt_a = [6, 12, 18, 24, 30, 36, 42, 48, 15]
        prompt_b = [6, 12, 18, 24, 30, 36, 42, 48, 21]

        ref_tokens = None
        for dev in ("cpu", "cuda"):
            with of.QwenHybridMTPSession(bundle["backbone_path"], bundle["mtp_path"], device=dev) as sess:
                assert sess.backbone.recurrent_state_bytes > 0
                assert sess.backbone.kv_bytes_per_token > 0

                ar_ids, ar_st = sess.generate(prompt_a, 12, use_mtp=False)
                assert len(ar_ids) == 12
                if ref_tokens is None:
                    ref_tokens = ar_ids
                else:
                    assert ar_ids == ref_tokens

                mtp1_ids, mtp1_st = sess.generate(prompt_a, 12, use_mtp=True, spec_k=1)
                mtp2_ids, mtp2_st = sess.generate(prompt_a, 12, use_mtp=True, spec_k=2)
                assert mtp1_ids == ar_ids
                assert mtp2_ids == ar_ids

                if mode == "aligned":
                    assert mtp1_st["spec_accepted_tokens"] >= 5
                    assert mtp1_st["backbone_forward_passes"] < ar_st["backbone_forward_passes"]
                else:
                    assert mtp1_st["spec_rollbacks"] >= 5

                sess.enable_prefix_cache(block_tokens=4, max_entries=32)
                ca_ids, ca_st = sess.generate(prompt_a, 10, use_mtp=True, spec_k=1)
                cb_ids, cb_st = sess.generate(prompt_b, 10, use_mtp=True, spec_k=1)
                ar_b_ids, _ = sess.generate(prompt_b, 10, use_mtp=False)
                assert ca_ids == ar_ids[:10]
                assert cb_st["cached_tokens"] == 8
                assert cb_ids == ar_b_ids

        otkv_path = tmp_path / f"hybrid_{mode}.otkv"
        with OTPlanSession(bundle["backbone_path"], device="cpu") as s_save:
            _ = s_save.run_dynamic(np.array([prompt_a[:8]], dtype=np.int64))
            s_save.save_kv_snapshot(otkv_path, prompt_a[:8])
            lg_cont = s_save.run_dynamic(np.array([prompt_a[8:]], dtype=np.int64))[0].data
        with OTPlanSession(bundle["backbone_path"], device="cpu") as s_load:
            loaded_toks = s_load.load_kv_snapshot(otkv_path)
            assert loaded_toks == prompt_a[:8]
            lg_restored = s_load.run_dynamic(np.array([prompt_a[8:]], dtype=np.int64))[0].data
            np.testing.assert_allclose(lg_cont, lg_restored, rtol=1e-6, atol=1e-6)


def test_cpp20_hybrid_mtp_engine_radix_server_and_asan_cli_end_to_end(tmp_path: Path, _phase18_isolated_cuda_sim: Path):
    aligned_ckpt = tmp_path / "cpp_ckpt_aligned"
    aligned_bundle = tmp_path / "cpp_bundle_aligned"
    adv_ckpt = tmp_path / "cpp_ckpt_adv"
    adv_bundle = tmp_path / "cpp_bundle_adv"

    of.build_synthetic_qwen3_8_hybrid_checkpoint(
        aligned_ckpt,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        vocab_size=128,
        mtp_mode="aligned",
        mtp_layer_type="full_attention",
        output_gate_type="swish",
    )
    of.export_qwen_hybrid_and_mtp_bundle(aligned_ckpt, aligned_bundle, bits=None, max_seq_len=64)
    _write_json_capable_otbpe(aligned_bundle / "tokenizer.otbpe", vocab_size=128)

    of.build_synthetic_qwen3_8_hybrid_checkpoint(
        adv_ckpt,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        vocab_size=128,
        mtp_mode="adversarial",
        mtp_layer_type="linear_attention",
        output_gate_type="sigmoid",
    )
    of.export_qwen_hybrid_and_mtp_bundle(adv_ckpt, adv_bundle, bits=None, max_seq_len=64)
    _write_json_capable_otbpe(adv_bundle / "tokenizer.otbpe", vocab_size=128)

    prompt_vec = [10, 14, 18, 22, 26, 30, 34, 38, 42]
    with of.QwenHybridMTPSession(aligned_bundle / "model.otplan", aligned_bundle / "mtp.otplan", device="cpu") as py_s:
        py_aligned_ids, _ = py_s.generate(prompt_vec, 10, use_mtp=False)
    with of.QwenHybridMTPSession(adv_bundle / "model.otplan", adv_bundle / "mtp.otplan", device="cpu") as py_adv:
        py_adv_ids, _ = py_adv.generate(prompt_vec, 10, use_mtp=False)

    cpp_src = tmp_path / "verify_p18_cpp20.cpp"
    cpp_src.write_text(
        f"""#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "orinflow/orinflow.hpp"

int main(int argc, char** argv) {{
    if (argc < 4) return 2;
    std::string backend_so = argv[1];
    std::string aligned_dir = argv[2];
    std::string adv_dir = argv[3];

    std::vector<int32_t> prompt = {{10, 14, 18, 22, 26, 30, 34, 38, 42}};
    std::vector<int32_t> prompt2 = {{10, 14, 18, 22, 26, 30, 34, 38, 55}};
    std::vector<int32_t> py_aligned = {{{",".join(str(x) for x in py_aligned_ids)}}};
    std::vector<int32_t> py_adv = {{{",".join(str(x) for x in py_adv_ids)}}};

    orinflow::QwenHybridMTPConfig cfg{{
        .spec_k = 2,
        .prefill_chunk_size = 64,
        .prefix_cache_block_tokens = 4,
        .prefix_cache_max_entries = 32,
        .enable_uma = false,
        .seed = 20261217ULL
    }};

    orinflow::QwenHybridMTPEngine eng_al(aligned_dir, backend_so, cfg);
    orinflow::QwenHybridMTPStats st_ar{{}}, st_mtp{{}}, st_hit{{}};
    auto cpp_ar = eng_al.generate(prompt, 10, {{.top_k = 1, .temperature = 0.0f}}, &st_ar, false);
    auto cpp_mtp = eng_al.generate(prompt, 10, {{.top_k = 1, .temperature = 0.0f}}, &st_mtp, true);
    assert(cpp_ar == py_aligned);
    assert(cpp_mtp == py_aligned);
    assert(st_mtp.spec_accepted_tokens >= 5);
    assert(st_mtp.backbone_forward_passes < st_ar.backbone_forward_passes);
    assert(st_mtp.recurrent_state_bytes > 0);
    assert(st_mtp.kv_bytes_per_token > 0);

    auto cpp_p2_mtp = eng_al.generate(prompt2, 8, {{.top_k = 1, .temperature = 0.0f}}, &st_hit, true);
    auto cpp_p2_ar = eng_al.generate(prompt2, 8, {{.top_k = 1, .temperature = 0.0f}}, nullptr, false);
    assert(st_hit.cached_tokens == 8);
    assert(cpp_p2_mtp == cpp_p2_ar);

    eng_al.hibernate();
    assert(eng_al.is_hibernated());
    assert(eng_al.active_resident_bytes() == 0);
    eng_al.wake(true);
    assert(!eng_al.is_hibernated());
    auto cpp_after_wake = eng_al.generate(prompt, 10, {{.top_k = 1, .temperature = 0.0f}}, nullptr, true);
    assert(cpp_after_wake == py_aligned);

    orinflow::QwenHybridMTPEngine eng_adv(adv_dir, backend_so, cfg);
    orinflow::QwenHybridMTPStats st_adv{{}};
    auto adv_mtp = eng_adv.generate(prompt, 10, {{.top_k = 1, .temperature = 0.0f}}, &st_adv, true);
    assert(adv_mtp == py_adv);
    assert(st_adv.spec_rollbacks >= 4);

    return 0;
}}
""",
        encoding="utf-8",
    )

    bin_asan = tmp_path / "verify_p18_cpp20_asan"
    bin_fast = tmp_path / "verify_p18_cpp20_fast"
    c_env = _clean_compiler_env()

    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            f"-I{REPO_ROOT / 'include'}",
            f"-I{REPO_ROOT / 'c_runtime'}",
            str(cpp_src),
            "-o",
            str(bin_asan),
            "-ldl",
            "-lpthread",
            "-lm",
        ],
        cwd=str(REPO_ROOT),
        env=c_env,
        check=True,
    )
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{REPO_ROOT / 'include'}",
            f"-I{REPO_ROOT / 'c_runtime'}",
            str(cpp_src),
            "-o",
            str(bin_fast),
            "-ldl",
            "-lpthread",
            "-lm",
        ],
        cwd=str(REPO_ROOT),
        env=c_env,
        check=True,
    )

    asan_run_env = dict(c_env)
    asan_run_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
    asan_run_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    subprocess.run(
        [str(bin_asan), str(REPO_ROOT / "tensor_ops_asan.so"), str(aligned_bundle), str(adv_bundle)],
        cwd=str(REPO_ROOT),
        env=asan_run_env,
        check=True,
    )
    subprocess.run(
        [str(bin_fast), str(_phase18_isolated_cuda_sim), str(aligned_bundle), str(adv_bundle)],
        cwd=str(REPO_ROOT),
        env=c_env,
        check=True,
    )

    cli_asan = REPO_ROOT / "orinflow_cli_asan"
    backend_asan = REPO_ROOT / "tensor_ops_asan.so"
    otkv_cli = tmp_path / "cli_hybrid_v2.otkv"

    res_no_mtp = subprocess.run(
        [
            str(cli_asan),
            "chat",
            "--bundle-dir",
            str(aligned_bundle),
            "--backend",
            str(backend_asan),
            "--no-mtp",
            "--template",
            "raw",
            "--system",
            "",
            "--rep-penalty",
            "1.0",
            "--max-new-tokens",
            "8",
            "--prompt",
            "ALPHA OMEGA SELECT",
            "--save-kv",
            str(otkv_cli),
            "--json-stats",
            "--quiet",
        ],
        cwd=str(REPO_ROOT),
        env=asan_run_env,
        check=True,
        capture_output=True,
        text=True,
    )
    st_no_mtp = json.loads(res_no_mtp.stderr.strip().splitlines()[-1])
    assert st_no_mtp["mtp_model"] is False
    assert otkv_cli.read_bytes()[:6] == b"OTKV02"

    res_with_mtp = subprocess.run(
        [
            str(cli_asan),
            "chat",
            "--bundle-dir",
            str(aligned_bundle),
            "--backend",
            str(backend_asan),
            "--mtp",
            "--spec-k",
            "2",
            "--prefix-cache-block",
            "4",
            "--template",
            "raw",
            "--system",
            "",
            "--rep-penalty",
            "1.0",
            "--max-new-tokens",
            "8",
            "--prompt",
            "ALPHA OMEGA SELECT",
            "--json-stats",
            "--quiet",
        ],
        cwd=str(REPO_ROOT),
        env=asan_run_env,
        check=True,
        capture_output=True,
        text=True,
    )
    st_with_mtp = json.loads(res_with_mtp.stderr.strip().splitlines()[-1])
    assert st_with_mtp["mtp_model"] is True
    assert st_with_mtp["spec_accepted"] >= 3
    assert res_with_mtp.stdout == res_no_mtp.stdout

    port_file = tmp_path / "serve_p18.port"
    srv_proc = subprocess.Popen(
        [
            str(cli_asan),
            "serve",
            "--bundle-dir",
            str(aligned_bundle),
            "--backend",
            str(backend_asan),
            "--mtp",
            "--spec-k",
            "2",
            "--template",
            "raw",
            "--page-size",
            "4",
            "--port",
            "0",
            "--port-file",
            str(port_file),
            "--max-requests",
            "3",
            "--quiet",
        ],
        cwd=str(REPO_ROOT),
        env=asan_run_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.time() + 15.0
        while not port_file.exists() or not port_file.read_text().strip():
            assert srv_proc.poll() is None, f"Server exited early: {srv_proc.stderr.read() if srv_proc.stderr else ''}"
            assert time.time() < deadline
            time.sleep(0.05)
        port = int(port_file.read_text().strip())
        base_url = f"http://127.0.0.1:{port}"

        with urllib.request.urlopen(f"{base_url}/health", timeout=10.0) as hresp:
            hdoc = json.loads(hresp.read().decode("utf-8"))
        assert hdoc["status"] == "ok"
        assert hdoc["mtp_model"] is True

        def _post_chat(msg_text: str) -> dict:
            payload = json.dumps(
                {
                    "model": "orinflow-edge-llm",
                    "messages": [{"role": "user", "content": msg_text}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                return json.loads(resp.read().decode("utf-8"))

        r1 = _post_chat("ALPHA OMEGA SELECT")
        r2 = _post_chat("ALPHA OMEGA SELECT")
        c1 = r1["choices"][0]["message"]["content"]
        c2 = r2["choices"][0]["message"]["content"]
        assert c1 == c2 == res_no_mtp.stdout.rstrip("\n")
        assert r1["usage"]["completion_tokens_details"]["spec_accepted_tokens"] >= 3
        assert r2["usage"]["prompt_tokens_details"]["cached_tokens"] >= 8
        assert r2["usage"]["completion_tokens_details"]["spec_accepted_tokens"] >= 3
    finally:
        out_s, err_s = srv_proc.communicate(timeout=15.0)
        assert srv_proc.returncode == 0, f"ASan serve failed ({srv_proc.returncode}): {out_s}\n{err_s}"
