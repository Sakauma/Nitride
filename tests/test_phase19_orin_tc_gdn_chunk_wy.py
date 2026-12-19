from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest

import nn
import orinflow as of
from nn import Graph, Tensor
from nn.arch_ops import GatedDeltaNet
from nn.otplan import OTPlanSession, export_graph_to_otplan
from tests.test_phase18_qwen_hybrid_deltanet_and_mtp import _numpy_reference_gated_deltanet


REPO_ROOT = Path(__file__).resolve().parent.parent


def _clean_compiler_env() -> dict:
    env = dict(os.environ)
    for k in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS", "TENSOR_OPS_LIB"):
        env.pop(k, None)
    return env


def _sqnr_db(ref: np.ndarray, est: np.ndarray) -> float:
    r = np.asarray(ref, dtype=np.float64)
    e = np.asarray(est, dtype=np.float64)
    num = float(np.sum(r * r))
    den = float(np.sum((r - e) ** 2))
    if den <= 1e-30:
        return 120.0
    return float(10.0 * np.log10(max(num, 1e-30) / den))


@pytest.fixture(scope="module", autouse=True)
def _phase19_isolated_cuda_sim(tmp_path_factory):
    so_dir = tmp_path_factory.mktemp("p19_cuda_sim")
    so_path = so_dir / "tensor_ops_cuda_p19.so"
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
    of.cuda_gdn_wy_set_policy("auto", chunk_size=64, min_wy_seq_len=16)
    of.cuda_gdn_wy_reset_stats()
    try:
        yield so_path
    finally:
        of.cuda_gdn_wy_set_policy("auto", chunk_size=64, min_wy_seq_len=16)
        nn.set_default_device("cpu")
        nn.unload_cuda_backend()
        if prev_env is None:
            os.environ.pop("TENSOR_OPS_CUDA_LIB", None)
        else:
            os.environ["TENSOR_OPS_CUDA_LIB"] = prev_env


def test_chunk_wy_fp16_bf16_fp32_numerical_accuracy_and_chunk_sizes(tmp_path: Path):
    rng = np.random.default_rng(20261219)
    B = 1
    Hk = 2
    Hv = 4
    Dk = 32
    Dv = 32
    K = 4
    C_qkv = 2 * Hk * Dk + Hv * Dv
    V_tot = Hv * Dv
    max_S = 512

    cw = Tensor(C_qkv, 1, K, data=(rng.standard_normal((C_qkv, 1, K)) * 0.18).astype(np.float32))
    cb = Tensor(C_qkv, data=(rng.standard_normal((C_qkv,)) * 0.04).astype(np.float32))
    alog = Tensor(Hv, data=rng.uniform(-1.6, 0.25, size=(Hv,)).astype(np.float32))
    dtb = Tensor(Hv, data=rng.uniform(-0.2, 0.2, size=(Hv,)).astype(np.float32))
    nw = Tensor(Dv, data=rng.uniform(0.75, 1.25, size=(Dv,)).astype(np.float32))

    init_conv = (rng.standard_normal((B, C_qkv, K - 1)) * 0.15).astype(np.float32)
    init_ssm = (rng.standard_normal((B, Hv, Dk, Dv)) * 0.12).astype(np.float32)
    init_rec_blob = init_conv.tobytes() + init_ssm.tobytes()

    for chunk_sz in (16, 32, 64):
        plans = {}
        for mode in ("wy_fp32", "wy_fp16_tc", "wy_bf16_tc"):
            op = GatedDeltaNet(
                inputs=["qkv", "z", "b", "a", "cw", "cb", "alog", "dtb", "nw", "pconv", "pssm"],
                outputs=["y", "nconv", "nssm"],
                num_k_heads=Hk,
                num_v_heads=Hv,
                head_k_dim=Dk,
                head_v_dim=Dv,
                conv_kernel=K,
                rms_eps=1e-6,
                chunk_size=chunk_sz,
                tc_mode=mode,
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
            pp = tmp_path / f"gdn_{mode}_c{chunk_sz}.otplan"
            export_graph_to_otplan(
                g,
                pp,
                Tensor(B, max_S, C_qkv),
                Tensor(B, max_S, V_tot),
                Tensor(B, max_S, Hv),
                Tensor(B, max_S, Hv),
                Tensor(B, C_qkv, K - 1),
                Tensor(B, Hv, Dk, Dv),
                state_pairs=[("pconv", "nconv"), ("pssm", "nssm")],
            )
            plans[mode] = pp

        seq_cases = (1, 15, 16, 64, 113, 256) if chunk_sz == 64 else (15, 64, 113)
        for T in seq_cases:
            qkv_in = (rng.standard_normal((B, T, C_qkv)) * 0.35).astype(np.float32)
            z_in = (rng.standard_normal((B, T, V_tot)) * 0.35).astype(np.float32)
            b_in = (rng.standard_normal((B, T, Hv)) * 0.5).astype(np.float32)
            a_in = (rng.standard_normal((B, T, Hv)) * 0.5).astype(np.float32)

            y_ref, conv_ref, ssm_ref = _numpy_reference_gated_deltanet(
                qkv_in, z_in, b_in, a_in,
                cw.data, cb.data, alog.data, dtb.data, nw.data,
                init_conv, init_ssm, Hk, Hv, Dk, Dv,
            )
            ref_rec = np.concatenate([conv_ref.reshape(-1), ssm_ref.reshape(-1)])

            for mode, min_sqnr, max_rmse, dev_atol in (
                ("wy_fp32", 110.0, 1e-6, 5e-6),
                ("wy_fp16_tc", 58.0, 2e-4, 5e-5),
                ("wy_bf16_tc", 42.0, 1.2e-3, 2e-4),
            ):
                dev_outputs = {}
                for dev in ("cpu", "cuda"):
                    with OTPlanSession(plans[mode], device=dev) as sess:
                        sess.import_recurrent_state(init_rec_blob)
                        y_out = sess.run_dynamic(qkv_in, z_in, b_in, a_in).data
                        rec_out = np.frombuffer(sess.export_recurrent_state(), dtype=np.float32).copy()
                    sqnr = _sqnr_db(y_ref, y_out)
                    rmse = float(np.sqrt(np.mean((y_out.astype(np.float64) - y_ref.astype(np.float64)) ** 2)))
                    rec_sqnr = _sqnr_db(ref_rec, rec_out)
                    assert sqnr >= min_sqnr, f"mode={mode} C={chunk_sz} T={T} dev={dev} sqnr={sqnr}"
                    assert rmse <= max_rmse, f"mode={mode} C={chunk_sz} T={T} dev={dev} rmse={rmse}"
                    assert rec_sqnr >= min_sqnr - 4.0
                    dev_outputs[dev] = (y_out, rec_out)

                np.testing.assert_allclose(dev_outputs["cpu"][0], dev_outputs["cuda"][0], rtol=1e-4, atol=dev_atol)
                np.testing.assert_allclose(dev_outputs["cpu"][1], dev_outputs["cuda"][1], rtol=1e-4, atol=dev_atol)

            if T == 113 and chunk_sz == 64:
                with OTPlanSession(plans["wy_fp16_tc"], device="cuda") as s_full:
                    s_full.import_recurrent_state(init_rec_blob)
                    y_full = s_full.run_dynamic(qkv_in, z_in, b_in, a_in).data
                    rec_full = np.frombuffer(s_full.export_recurrent_state(), dtype=np.float32).copy()
                with OTPlanSession(plans["wy_fp16_tc"], device="cuda") as s_split:
                    s_split.import_recurrent_state(init_rec_blob)
                    y_p1 = s_split.run_dynamic(qkv_in[:, :64], z_in[:, :64], b_in[:, :64], a_in[:, :64]).data
                    y_p2 = s_split.run_dynamic(qkv_in[:, 64:], z_in[:, 64:], b_in[:, 64:], a_in[:, 64:]).data
                    rec_split = np.frombuffer(s_split.export_recurrent_state(), dtype=np.float32).copy()
                np.testing.assert_allclose(np.concatenate([y_p1, y_p2], axis=1), y_full, rtol=1e-4, atol=8e-5)
                np.testing.assert_allclose(rec_split, rec_full, rtol=1e-4, atol=8e-5)


def test_cuda_gdn_wy_telemetry_auto_routing_and_cpp20_sdk_stats(tmp_path: Path, _phase19_isolated_cuda_sim: Path):
    rng = np.random.default_rng(20261220)
    B, Hk, Hv, Dk, Dv, K = 1, 2, 4, 32, 32, 4
    C_qkv = 2 * Hk * Dk + Hv * Dv
    V_tot = Hv * Dv
    max_S = 128

    cw = Tensor(C_qkv, 1, K, data=(rng.standard_normal((C_qkv, 1, K)) * 0.15).astype(np.float32))
    cb = Tensor(C_qkv, data=(rng.standard_normal((C_qkv,)) * 0.03).astype(np.float32))
    alog = Tensor(Hv, data=rng.uniform(-1.5, 0.2, size=(Hv,)).astype(np.float32))
    dtb = Tensor(Hv, data=rng.uniform(-0.2, 0.2, size=(Hv,)).astype(np.float32))
    nw = Tensor(Dv, data=rng.uniform(0.8, 1.2, size=(Dv,)).astype(np.float32))

    op = GatedDeltaNet(
        inputs=["qkv", "z", "b", "a", "cw", "cb", "alog", "dtb", "nw", "pconv", "pssm"],
        outputs=["y", "nconv", "nssm"],
        num_k_heads=Hk,
        num_v_heads=Hv,
        head_k_dim=Dk,
        head_v_dim=Dv,
        conv_kernel=K,
        chunk_size=0,
        tc_mode="auto",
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
    plan_path = tmp_path / "gdn_auto_policy.otplan"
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

    def _mk_inputs(seq_l: int):
        return (
            (rng.standard_normal((B, seq_l, C_qkv)) * 0.3).astype(np.float32),
            (rng.standard_normal((B, seq_l, V_tot)) * 0.3).astype(np.float32),
            (rng.standard_normal((B, seq_l, Hv)) * 0.4).astype(np.float32),
            (rng.standard_normal((B, seq_l, Hv)) * 0.4).astype(np.float32),
        )

    of.cuda_gdn_wy_set_policy("auto", chunk_size=64, min_wy_seq_len=16)
    of.cuda_gdn_wy_reset_stats()
    with OTPlanSession(plan_path, device="cuda") as sess:
        _ = sess.run_dynamic(*_mk_inputs(8))
        st1 = of.cuda_gdn_wy_stats()
        assert st1["scalar_seq_calls"] == 1
        assert st1["wy_fp16_tc_calls"] == 0

        _ = sess.run_dynamic(*_mk_inputs(64))
        st2 = of.cuda_gdn_wy_stats()
        assert st2["wy_fp16_tc_calls"] == 1
        assert st2["last_chunk_size"] == 64
        assert st2["last_effective_tc_mode_name"] == "wy_fp16_tc"
        assert st2["total_chunks"] == Hv * 1
        tc_u, tk_u, tv_u = 4, 2, 2
        expected_tiles = Hv * 1 * tc_u * (3 * tc_u * tk_u + 2 * tc_u * tv_u + 3 * tk_u * tv_u)
        assert st2["mma_16x16x16_tiles"] == expected_tiles
        assert st2["block_ut16_inversions"] == Hv * 10
        assert st2["state_io_bytes_saved"] > 0

        of.cuda_gdn_wy_set_policy("wy_bf16_tc", chunk_size=32, min_wy_seq_len=16)
        _ = sess.run_dynamic(*_mk_inputs(64))
        st3 = of.cuda_gdn_wy_stats()
        assert st3["wy_bf16_tc_calls"] == 1
        assert st3["last_chunk_size"] == 32
        assert st3["last_effective_tc_mode_name"] == "wy_bf16_tc"

    of.cuda_gdn_wy_set_policy("auto", chunk_size=64, min_wy_seq_len=16)

    cpp_src = tmp_path / "test_p19_sdk_telemetry.cpp"
    cpp_bin = tmp_path / "test_p19_sdk_telemetry"
    cpp_src.write_text(
        """#include <cassert>
#include <cstdio>
#include <vector>
#include "orinflow/orinflow.h"
#include "orinflow/orinflow.hpp"

int main(int argc, char** argv) {
    assert(argc == 3);
    const char* plan_p = argv[1];
    const char* cuda_so = argv[2];

    {
        of_runtime_t rt{};
        assert(of_runtime_open(&rt, cuda_so) == OF_OK);
        of_runtime_gdn_wy_reset_stats(&rt);
        assert(of_runtime_gdn_wy_set_policy(&rt, OF_GDN_TC_MODE_WY_BF16_TC, 32, 16) == OF_OK);

        of_session_t s{};
        assert(of_session_create(&rt, plan_p, &s) == OF_OK);
        std::vector<float> qkv(1 * 64 * 256, 0.1f);
        std::vector<float> z(1 * 64 * 128, 0.1f);
        std::vector<float> bg(1 * 64 * 4, 0.05f);
        std::vector<float> ag(1 * 64 * 4, -0.1f);
        std::vector<float> out(1 * 64 * 128, 0.0f);
        const void* ins[4] = {qkv.data(), z.data(), bg.data(), ag.data()};
        int in_nd[4] = {3, 3, 3, 3};
        int s0[3] = {1, 64, 256}, s1[3] = {1, 64, 128}, s2[3] = {1, 64, 4}, s3[3] = {1, 64, 4};
        const int* in_shps[4] = {s0, s1, s2, s3};
        void* outs[1] = {out.data()};
        int out_nd[1] = {0};
        int os0[8] = {0};
        int* out_shps[1] = {os0};
        size_t out_nb[1] = {0};
        assert(of_session_run_dynamic(&s, ins, in_nd, in_shps, outs, out_nd, out_shps, out_nb) == OF_OK);

        of_gdn_wy_stats_t cst{};
        assert(of_runtime_gdn_wy_get_stats(&rt, &cst) == OF_OK);
        assert(cst.total_calls == 1);
        assert(cst.wy_bf16_tc_calls == 1);
        assert(cst.last_chunk_size == 32);
        assert(cst.total_chunks == 8);
        assert(cst.mma_16x16x16_tiles > 0);
        assert(cst.state_io_bytes_saved > 0);

        assert(of_runtime_gdn_wy_set_policy(&rt, OF_GDN_TC_MODE_AUTO, 64, 16) == OF_OK);
        of_session_destroy(&s);
        of_runtime_close(&rt);
    }

    {
        orinflow::Session sess(plan_p, cuda_so);
        sess.reset_gdn_wy_stats();
        assert(sess.set_gdn_wy_policy(OF_GDN_TC_MODE_WY_FP16_TC, 64, 16));
        std::vector<float> qkv(1 * 64 * 256, 0.12f);
        std::vector<float> z(1 * 64 * 128, 0.08f);
        std::vector<float> bg(1 * 64 * 4, 0.02f);
        std::vector<float> ag(1 * 64 * 4, -0.05f);
        auto res = sess.run_dynamic_allocated(
            {qkv.data(), z.data(), bg.data(), ag.data()},
            {{1, 64, 256}, {1, 64, 128}, {1, 64, 4}, {1, 64, 4}}
        );
        assert(res.size() == 1);
        auto st = sess.gdn_wy_stats();
        assert(st.available);
        assert(st.total_calls == 1);
        assert(st.wy_fp16_tc_calls == 1);
        assert(st.last_chunk_size == 64);
        assert(st.mma_16x16x16_tiles > 0);
        sess.set_gdn_wy_policy(OF_GDN_TC_MODE_AUTO, 64, 16);
    }
    std::puts("CPP20_P19_SDK_OK");
    return 0;
}
""",
        encoding="utf-8",
    )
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
            f"-I{REPO_ROOT / 'include'}",
            f"-I{REPO_ROOT / 'c_runtime'}",
            str(cpp_src),
            "-o",
            str(cpp_bin),
            "-ldl",
            "-lpthread",
            "-lm",
        ],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    run_res = subprocess.run(
        [str(cpp_bin), str(plan_path), str(_phase19_isolated_cuda_sim)],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    assert "CPP20_P19_SDK_OK" in run_res.stdout


def test_qwen3_8_hybrid_long_context_prefill_wy_tc_and_lossless_mtp(tmp_path: Path, _phase19_isolated_cuda_sim: Path):
    ckpt_dir = tmp_path / "qwen38_long_ckpt"
    of.build_synthetic_qwen3_8_hybrid_checkpoint(
        ckpt_dir,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        vocab_size=128,
        mtp_mode="aligned",
        mtp_layer_type="linear_attention",
        output_gate_type="swish",
    )

    prompt_long_a = [int((i * 7 + 3) % 120) + 4 for i in range(192)]
    prompt_long_b = list(prompt_long_a[:128]) + [int((i * 11 + 5) % 120) + 4 for i in range(64)]

    for tc_mode in ("wy_fp16_tc", "wy_bf16_tc"):
        bundle_dir = tmp_path / f"qwen38_bundle_{tc_mode}"
        bundle = of.export_qwen_hybrid_and_mtp_bundle(
            ckpt_dir,
            bundle_dir,
            bits=4,
            max_seq_len=256,
            gdn_chunk_size=64,
            gdn_tc_mode=tc_mode,
        )
        assert bundle["backbone"]["gated_deltanet_layers"] == 3
        assert bundle["backbone"]["gdn_chunk_size"] == 64

        of.cuda_gdn_wy_reset_stats()
        with of.QwenHybridMTPSession(bundle["backbone_path"], bundle["mtp_path"], device="cuda") as sess:
            ar_ids, ar_st = sess.generate(prompt_long_a, 10, use_mtp=False)
            tel_after_prefill = of.cuda_gdn_wy_stats()
            if tc_mode == "wy_fp16_tc":
                assert tel_after_prefill["wy_fp16_tc_calls"] >= 3
            else:
                assert tel_after_prefill["wy_bf16_tc_calls"] >= 3
            assert tel_after_prefill["mma_16x16x16_tiles"] > 0

            mtp_ids, mtp_st = sess.generate(prompt_long_a, 10, use_mtp=True, spec_k=2)
            assert mtp_ids == ar_ids
            assert mtp_st["backbone_forward_passes"] <= ar_st["backbone_forward_passes"]

            sess.enable_prefix_cache(block_tokens=64, max_entries=16)
            ca_ids, _ = sess.generate(prompt_long_a, 8, use_mtp=True, spec_k=2)
            cb_ids, cb_st = sess.generate(prompt_long_b, 8, use_mtp=True, spec_k=2)
            ar_b_ids, _ = sess.generate(prompt_long_b, 8, use_mtp=False)
            assert ca_ids == ar_ids[:8]
            assert cb_st["cached_tokens"] == 128
            assert cb_ids == ar_b_ids


def test_gated_deltanet_long_context_prefill_benchmark_speedup_and_roofline(tmp_path: Path):
    report = of.benchmark_gated_deltanet_prefill(
        seq_lens=(64, 256, 512),
        modes=("scalar_seq", "wy_fp16_tc", "wy_bf16_tc", "wy_fp32"),
        chunk_size=64,
        batch_size=1,
        num_k_heads=2,
        num_v_heads=4,
        head_k_dim=128,
        head_v_dim=128,
        device="cuda",
        orin_profile="agx_orin_64gb",
        warmup=1,
        repeat=2,
    )
    assert report["device"] == "cuda"
    assert report["orin_hardware_profile"]["sm_arch"] == "sm_87"
    by_key = {(r["seq_len"], r["mode"]): r for r in report["results"]}
    for seq_l in (256, 512):
        r_fp16 = by_key[(seq_l, "wy_fp16_tc")]
        r_bf16 = by_key[(seq_l, "wy_bf16_tc")]
        r_fp32 = by_key[(seq_l, "wy_fp32")]
        assert r_fp16["speedup_vs_scalar"] > 1.5
        assert r_bf16["speedup_vs_scalar"] > 1.5
        assert r_fp32["speedup_vs_scalar"] > 1.5
        assert r_fp16["state_io_reduction_vs_scalar"] == 128.0
        assert r_fp16["orin_roofline_speedup_vs_scalar"] > 20.0
        assert r_fp16["sqnr_db"] >= 58.0
        assert r_bf16["sqnr_db"] >= 42.0
        assert r_fp32["sqnr_db"] >= 110.0

    out_json = tmp_path / "cli_bench.json"
    subprocess.run(
        [
            "python3",
            str(REPO_ROOT / "tools/gdn_wy_prefill_bench.py"),
            "--seq-lens",
            "64,128",
            "--modes",
            "scalar_seq,wy_fp16_tc,wy_bf16_tc",
            "--head-k-dim",
            "64",
            "--head-v-dim",
            "64",
            "--orin-profile",
            "orin_nx_16gb",
            "--warmup",
            "1",
            "--repeat",
            "2",
            "--json",
            str(out_json),
        ],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    cli_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_data["orin_hardware_profile"]["tensor_cores"] == 32
    assert len(cli_data["results"]) == 6
