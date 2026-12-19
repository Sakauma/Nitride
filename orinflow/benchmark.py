from __future__ import annotations

from pathlib import Path
import tempfile
import time
import numpy as np

import nn
from nn import Graph, Tensor
from nn.arch_ops import FlashAttention, GatedDeltaNet, NSABlockSparseAttention, resolve_gdn_tc_mode_code, resolve_nsa_tc_mode_code
from nn.llm_ops import PagedAttention, PagedNSAAttention, PagedNSAKVInt4Attention
from nn.paged_scheduler import HadamardINT4PagedKVCachePool, PagedKVCachePool
from nn.cuda_backend import (
    cuda_gdn_wy_reset_stats,
    cuda_gdn_wy_stats,
    cuda_is_available,
    cuda_is_simulated,
    cuda_nsa_int4_reset_stats,
    cuda_nsa_int4_stats,
    cuda_nsa_reset_stats,
    cuda_nsa_stats,
)
from nn.otplan import OTPlanSession, export_graph_to_otplan


ORIN_HARDWARE_PROFILES = {
    "agx_orin_64gb": {
        "name": "NVIDIA Jetson AGX Orin 64GB (GA10B sm_87)",
        "sm_arch": "sm_87",
        "num_sms": 16,
        "tensor_cores": 64,
        "gpu_clock_ghz": 1.30,
        "fp16_tc_tflops_dense": 42.5984,
        "bf16_tc_tflops_dense": 42.5984,
        "fp32_cuda_tflops": 5.3248,
        "lpddr5_bw_gbps": 204.8,
        "tc_ridge_flop_per_byte": 208.0,
        "fp32_ridge_flop_per_byte": 26.0,
    },
    "orin_nx_16gb": {
        "name": "NVIDIA Jetson Orin NX 16GB (GA10B sm_87)",
        "sm_arch": "sm_87",
        "num_sms": 8,
        "tensor_cores": 32,
        "gpu_clock_ghz": 0.918,
        "fp16_tc_tflops_dense": 15.0405,
        "bf16_tc_tflops_dense": 15.0405,
        "fp32_cuda_tflops": 1.8801,
        "lpddr5_bw_gbps": 102.4,
        "tc_ridge_flop_per_byte": 146.88,
        "fp32_ridge_flop_per_byte": 18.36,
    },
    "agx_orin_32gb": {
        "name": "NVIDIA Jetson AGX Orin 32GB (GA10B sm_87)",
        "sm_arch": "sm_87",
        "num_sms": 14,
        "tensor_cores": 56,
        "gpu_clock_ghz": 0.93,
        "fp16_tc_tflops_dense": 26.6650,
        "bf16_tc_tflops_dense": 26.6650,
        "fp32_cuda_tflops": 3.3331,
        "lpddr5_bw_gbps": 204.8,
        "tc_ridge_flop_per_byte": 130.20,
        "fp32_ridge_flop_per_byte": 16.27,
    },
    "orin_nano_8gb": {
        "name": "NVIDIA Jetson Orin Nano 8GB Super (GA10B sm_87)",
        "sm_arch": "sm_87",
        "num_sms": 8,
        "tensor_cores": 32,
        "gpu_clock_ghz": 1.02,
        "fp16_tc_tflops_dense": 16.7117,
        "bf16_tc_tflops_dense": 16.7117,
        "fp32_cuda_tflops": 2.0890,
        "lpddr5_bw_gbps": 102.0,
        "tc_ridge_flop_per_byte": 163.84,
        "fp32_ridge_flop_per_byte": 20.48,
    },
}


def evaluate_otplan_perplexity_and_roofline(
    otplan_path: str | Path,
    eval_token_ids: np.ndarray | list[int],
    *,
    device: str = "cpu",
    prefill_len: int = 16,
    decode_steps: int = 8,
    warmup: int = 1,
    repeat: int = 3,
    peak_mem_bw_gbps: float = 204.8,
) -> dict:
    plan_p = Path(otplan_path)
    file_bytes = int(plan_p.stat().st_size)
    toks = np.asarray(eval_token_ids, dtype=np.int64).reshape(-1)
    if toks.size < 2:
        raise ValueError("eval_token_ids must contain at least 2 tokens")

    with OTPlanSession(plan_p, device=device) as sess:
        kv_bpt = int(sess.kv_bytes_per_token)
        arena_b = int(sess.arena_bytes)
        sess.reset_state()
        nll_sum = 0.0
        n_pred = 0
        for idx in range(int(toks.size) - 1):
            cur = toks[idx : idx + 1].reshape(1, 1)
            target = int(toks[idx + 1])
            logits = np.asarray(sess.run_dynamic(cur).data, dtype=np.float64).reshape(-1)
            m = float(np.max(logits))
            lse = m + float(np.log(np.sum(np.exp(logits - m))))
            nll_sum += lse - float(logits[target])
            n_pred += 1
        mean_nll = nll_sum / max(1, n_pred)
        ppl = float(np.exp(min(mean_nll, 80.0)))

        eff_pre = min(int(prefill_len), max(1, int(toks.size) - 1))
        pre_arr = toks[:eff_pre].reshape(1, eff_pre)
        dec_arr = toks[:1].reshape(1, 1)

        def _timed_pass() -> tuple[float, float]:
            sess.reset_state()
            t0 = time.perf_counter()
            sess.run_dynamic(pre_arr)
            t1 = time.perf_counter()
            for _ in range(int(decode_steps)):
                sess.run_dynamic(dec_arr)
            t2 = time.perf_counter()
            return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

        for _ in range(max(0, int(warmup))):
            _timed_pass()

        ttfts, decs = [], []
        for _ in range(max(1, int(repeat))):
            tp, td = _timed_pass()
            ttfts.append(tp)
            decs.append(td)

    avg_ttft_ms = float(np.mean(ttfts))
    avg_dec_ms = float(np.mean(decs))
    tok_per_sec = float((decode_steps * 1000.0 / avg_dec_ms) if (avg_dec_ms > 0.0 and decode_steps > 0) else 0.0)
    bytes_per_tok = float(file_bytes + kv_bpt * (eff_pre + decode_steps))
    achieved_gbps = float((tok_per_sec * bytes_per_tok) / 1e9)
    mbu_pct = float((achieved_gbps / peak_mem_bw_gbps) * 100.0) if peak_mem_bw_gbps > 0 else 0.0

    return {
        "model_path": str(plan_p),
        "device": device,
        "file_bytes": file_bytes,
        "arena_bytes": arena_b,
        "kv_bytes_per_token": kv_bpt,
        "evaluated_tokens": n_pred,
        "mean_nll": round(mean_nll, 6),
        "perplexity": round(ppl, 4),
        "ttft_ms": round(avg_ttft_ms, 4),
        "decode_tok_per_sec": round(tok_per_sec, 2),
        "achieved_bandwidth_gbps": round(achieved_gbps, 4),
        "mbu_percent": round(mbu_pct, 3),
    }


def _compute_sqnr_db(ref: np.ndarray, test: np.ndarray) -> float:
    r64 = np.asarray(ref, dtype=np.float64)
    t64 = np.asarray(test, dtype=np.float64)
    sig = float(np.sum(r64 * r64))
    err = float(np.sum((r64 - t64) ** 2))
    if err <= 1e-30:
        return 120.0
    if sig <= 1e-30:
        return 0.0
    return float(10.0 * np.log10(sig / err))


def benchmark_gated_deltanet_prefill(
    *,
    seq_lens: tuple[int, ...] | list[int] = (64, 128, 256, 512, 1024),
    modes: tuple[str, ...] | list[str] = ("scalar_seq", "wy_fp16_tc", "wy_bf16_tc", "wy_fp32"),
    chunk_size: int = 64,
    batch_size: int = 1,
    num_k_heads: int = 4,
    num_v_heads: int = 12,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    conv_kernel: int = 4,
    device: str = "cuda",
    orin_profile: str = "agx_orin_64gb",
    warmup: int = 1,
    repeat: int = 3,
    seed: int = 20261219,
) -> dict:
    if orin_profile not in ORIN_HARDWARE_PROFILES:
        raise ValueError(f"Unknown orin_profile {orin_profile!r}; available: {sorted(ORIN_HARDWARE_PROFILES)}")
    hw = dict(ORIN_HARDWARE_PROFILES[orin_profile])
    seq_list = [int(s) for s in seq_lens if int(s) > 0]
    if not seq_list:
        raise ValueError("seq_lens must contain at least one positive sequence length")
    mode_list = [str(m).strip().lower() for m in modes]
    for m in mode_list:
        resolve_gdn_tc_mode_code(m)

    eff_chunk = max(16, min(128, ((int(chunk_size) + 15) // 16) * 16))
    max_seq = max(seq_list)
    B = int(batch_size)
    Hk = int(num_k_heads)
    Hv = int(num_v_heads)
    Dk = int(head_k_dim)
    Dv = int(head_v_dim)
    K = int(conv_kernel)
    C_qkv = 2 * Hk * Dk + Hv * Dv
    V_tot = Hv * Dv

    rng = np.random.default_rng(int(seed))
    cw_np = (rng.standard_normal((C_qkv, 1, K)) * 0.15).astype(np.float32)
    cb_np = (rng.standard_normal((C_qkv,)) * 0.03).astype(np.float32)
    alog_np = rng.uniform(-1.8, 0.2, size=(Hv,)).astype(np.float32)
    dtb_np = rng.uniform(-0.2, 0.2, size=(Hv,)).astype(np.float32)
    nw_np = rng.uniform(0.8, 1.2, size=(Dv,)).astype(np.float32)

    full_qkv = (rng.standard_normal((B, max_seq, C_qkv)) * 0.35).astype(np.float32)
    full_z = (rng.standard_normal((B, max_seq, V_tot)) * 0.35).astype(np.float32)
    full_b = (rng.standard_normal((B, max_seq, Hv)) * 0.5).astype(np.float32)
    full_a = (rng.standard_normal((B, max_seq, Hv)) * 0.5).astype(np.float32)

    eff_dev = str(device).strip().lower()
    if eff_dev.startswith("cuda") and not cuda_is_available():
        eff_dev = "cpu"

    rows = []
    with tempfile.TemporaryDirectory(prefix="orinflow_gdn_wy_bench_") as tmp_d:
        tmp_dir = Path(tmp_d)
        plan_paths: dict[str, Path] = {}
        for m in mode_list:
            op = GatedDeltaNet(
                inputs=["qkv", "z", "b", "a", "cw", "cb", "alog", "dtb", "nw", "pconv", "pssm"],
                outputs=["y", "nconv", "nssm"],
                num_k_heads=Hk,
                num_v_heads=Hv,
                head_k_dim=Dk,
                head_v_dim=Dv,
                conv_kernel=K,
                rms_eps=1e-6,
                chunk_size=eff_chunk,
                tc_mode=m,
            )
            g = Graph(
                [
                    nn.Operators.Constant([], ["cw"], value=Tensor(*cw_np.shape, data=cw_np)),
                    nn.Operators.Constant([], ["cb"], value=Tensor(*cb_np.shape, data=cb_np)),
                    nn.Operators.Constant([], ["alog"], value=Tensor(*alog_np.shape, data=alog_np)),
                    nn.Operators.Constant([], ["dtb"], value=Tensor(*dtb_np.shape, data=dtb_np)),
                    nn.Operators.Constant([], ["nw"], value=Tensor(*nw_np.shape, data=nw_np)),
                    op,
                ],
                input_name=["qkv", "z", "b", "a", "pconv", "pssm"],
                output_name=["y", "nconv", "nssm"],
            )
            pp = tmp_dir / f"gdn_{m}_c{eff_chunk}.otplan"
            export_graph_to_otplan(
                g,
                pp,
                Tensor(B, max_seq, C_qkv),
                Tensor(B, max_seq, V_tot),
                Tensor(B, max_seq, Hv),
                Tensor(B, max_seq, Hv),
                Tensor(B, C_qkv, max(1, K - 1)),
                Tensor(B, Hv, Dk, Dv),
                state_pairs=[("pconv", "nconv"), ("pssm", "nssm")],
            )
            plan_paths[m] = pp

        sessions = {m: OTPlanSession(plan_paths[m], device=eff_dev) for m in mode_list}
        try:
            for T in seq_list:
                qkv_t = np.ascontiguousarray(full_qkv[:, :T, :])
                z_t = np.ascontiguousarray(full_z[:, :T, :])
                b_t = np.ascontiguousarray(full_b[:, :T, :])
                a_t = np.ascontiguousarray(full_a[:, :T, :])

                ref_y = None
                ref_rec = None
                scalar_ms = None
                per_seq: dict[str, dict] = {}

                ordered_modes = (["scalar_seq"] + [m for m in mode_list if m != "scalar_seq"]) if "scalar_seq" in mode_list else list(mode_list)
                for m in ordered_modes:
                    sess = sessions[m]
                    for _ in range(max(0, int(warmup))):
                        sess.reset_state()
                        _ = sess.run_dynamic(qkv_t, z_t, b_t, a_t)

                    if eff_dev.startswith("cuda"):
                        cuda_gdn_wy_reset_stats()

                    lat_list = []
                    out_y = None
                    out_rec = None
                    for r_i in range(max(1, int(repeat))):
                        sess.reset_state()
                        t0 = time.perf_counter()
                        res = sess.run_dynamic(qkv_t, z_t, b_t, a_t)
                        t1 = time.perf_counter()
                        lat_list.append((t1 - t0) * 1000.0)
                        if r_i == 0:
                            out_y = np.asarray(res.data, dtype=np.float32).copy()
                            out_rec = np.frombuffer(sess.export_recurrent_state(), dtype=np.float32).copy()

                    tel = cuda_gdn_wy_stats() if eff_dev.startswith("cuda") else {}
                    med_ms = float(np.median(lat_list))
                    mean_ms = float(np.mean(lat_list))
                    tps = float((B * T * 1000.0) / med_ms) if med_ms > 0.0 else 0.0

                    if m == "scalar_seq" or ref_y is None:
                        if m == "scalar_seq":
                            ref_y = out_y
                            ref_rec = out_rec
                            scalar_ms = med_ms
                        elif ref_y is None:
                            ref_y = out_y
                            ref_rec = out_rec

                    max_err = float(np.max(np.abs(out_y - ref_y))) if ref_y is not None else 0.0
                    rmse = float(np.sqrt(np.mean((out_y.astype(np.float64) - ref_y.astype(np.float64)) ** 2))) if ref_y is not None else 0.0
                    sqnr = _compute_sqnr_db(ref_y, out_y) if ref_y is not None else 120.0
                    rec_err = float(np.max(np.abs(out_rec - ref_rec))) if (ref_rec is not None and out_rec is not None) else 0.0

                    num_chunks = (T + eff_chunk - 1) // eff_chunk
                    Dk_pad = ((Dk + 15) // 16) * 16
                    Dv_pad = ((Dv + 15) // 16) * 16
                    state_bytes_one = float(B * Hv * Dk * Dv * 4)
                    act_io_bytes = float(B * T * (C_qkv + 2 * V_tot + 2 * Hv) * 4)

                    if m == "scalar_seq":
                        flops = float(B * Hv * T * (4.0 * Dk * Dv + 6.0 * Dv + 4.0 * Dk))
                        state_io_bytes = float(4.0 * T * state_bytes_one)
                        total_io_bytes = state_io_bytes + act_io_bytes
                        ai = flops / max(1.0, total_io_bytes)
                        orin_peak_tflops = float(hw["fp32_cuda_tflops"])
                    else:
                        tc_n = eff_chunk // 16
                        tk_n = Dk_pad // 16
                        tv_n = Dv_pad // 16
                        tiles_per_chunk = tc_n * (3 * tc_n * tk_n + 2 * tc_n * tv_n + 3 * tk_n * tv_n)
                        total_tiles = int(B * Hv * num_chunks * tiles_per_chunk)
                        flops = float(total_tiles * 8192.0)
                        state_io_bytes = float(2.0 * num_chunks * state_bytes_one)
                        elem_b = 2.0 if m in {"wy_fp16_tc", "wy_bf16_tc"} else 4.0
                        wy_factor_io = float(B * Hv * num_chunks * (eff_chunk * eff_chunk + eff_chunk * Dv_pad + eff_chunk * Dk_pad) * elem_b)
                        total_io_bytes = state_io_bytes + act_io_bytes + wy_factor_io
                        ai = flops / max(1.0, total_io_bytes)
                        if m == "wy_fp16_tc":
                            orin_peak_tflops = float(hw["fp16_tc_tflops_dense"])
                        elif m == "wy_bf16_tc":
                            orin_peak_tflops = float(hw["bf16_tc_tflops_dense"])
                        else:
                            orin_peak_tflops = float(hw["fp32_cuda_tflops"])

                    orin_bw_tflops = (float(hw["lpddr5_bw_gbps"]) * 1e9 * ai) / 1e12
                    orin_attained_tflops = min(orin_peak_tflops, orin_bw_tflops)
                    orin_roofline_ms = (flops / max(1e-9, orin_attained_tflops * 1e12)) * 1000.0

                    rec = {
                        "seq_len": T,
                        "mode": m,
                        "chunk_size": 1 if m == "scalar_seq" else eff_chunk,
                        "num_chunks": T if m == "scalar_seq" else num_chunks,
                        "median_latency_ms": round(med_ms, 4),
                        "mean_latency_ms": round(mean_ms, 4),
                        "tokens_per_sec": round(tps, 2),
                        "speedup_vs_scalar": round((scalar_ms / med_ms) if (scalar_ms and med_ms > 0.0) else 1.0, 3),
                        "max_abs_err": float(f"{max_err:.6e}"),
                        "rmse": float(f"{rmse:.6e}"),
                        "sqnr_db": round(sqnr, 2),
                        "recurrent_state_max_err": float(f"{rec_err:.6e}"),
                        "state_io_bytes": int(state_io_bytes),
                        "state_io_reduction_vs_scalar": round((4.0 * T * state_bytes_one) / max(1.0, state_io_bytes), 2),
                        "arithmetic_intensity_flop_per_byte": round(ai, 2),
                        "orin_roofline_attained_tflops": round(orin_attained_tflops, 3),
                        "orin_roofline_latency_ms": round(orin_roofline_ms, 5),
                        "mma_16x16x16_tiles_per_call": int(tel.get("mma_16x16x16_tiles", 0) // max(1, int(repeat))) if tel else (0 if m == "scalar_seq" else total_tiles),
                    }
                    per_seq[m] = rec

                sc_roof = per_seq["scalar_seq"]["orin_roofline_latency_ms"] if "scalar_seq" in per_seq else None
                for m in mode_list:
                    r = per_seq[m]
                    r["orin_roofline_speedup_vs_scalar"] = round((sc_roof / r["orin_roofline_latency_ms"]) if (sc_roof and r["orin_roofline_latency_ms"] > 0.0) else 1.0, 2)
                    rows.append(r)
        finally:
            for s in sessions.values():
                s.close()

    return {
        "device": eff_dev,
        "cuda_simulated": bool(cuda_is_simulated()) if eff_dev.startswith("cuda") else False,
        "orin_hardware_profile": hw,
        "config": {
            "batch_size": B,
            "num_k_heads": Hk,
            "num_v_heads": Hv,
            "head_k_dim": Dk,
            "head_v_dim": Dv,
            "conv_kernel": K,
            "chunk_size": eff_chunk,
            "seq_lens": seq_list,
            "modes": mode_list,
        },
        "results": rows,
    }


def benchmark_nsa_block_sparse_attention(
    *,
    seq_lens: tuple[int, ...] | list[int] = (512, 1024, 2048, 4096, 8192),
    modes: tuple[str, ...] | list[str] = ("dense_full", "nsa_fp16_tc", "nsa_bf16_tc", "nsa_fp32"),
    block_size: int = 64,
    top_k_blocks: int = 4,
    init_blocks: int = 1,
    local_window_tokens: int = 128,
    batch_size: int = 1,
    q_num_heads: int = 16,
    kv_num_heads: int = 4,
    head_dim: int = 128,
    decode_q_len: int = 1,
    gate_mode: str = "swish",
    kv_dtype: str = "float16",
    device: str = "cuda",
    orin_profile: str = "agx_orin_64gb",
    warmup: int = 1,
    repeat: int = 3,
    seed: int = 20261220,
) -> dict:
    if orin_profile not in ORIN_HARDWARE_PROFILES:
        raise ValueError(f"Unknown orin_profile {orin_profile!r}; available: {sorted(ORIN_HARDWARE_PROFILES)}")
    hw = dict(ORIN_HARDWARE_PROFILES[orin_profile])
    seq_list = [int(s) for s in seq_lens if int(s) > 0]
    if not seq_list:
        raise ValueError("seq_lens must contain at least one positive sequence length")
    mode_list = [str(m).strip().lower() for m in modes]
    for m in mode_list:
        if m != "dense_full":
            resolve_nsa_tc_mode_code(m)

    Bk = max(16, min(128, ((int(block_size) + 15) // 16) * 16))
    top_k = max(1, int(top_k_blocks))
    init_b = max(0, int(init_blocks))
    win_toks = int(local_window_tokens)
    B = int(batch_size)
    QH = int(q_num_heads)
    KVH = int(kv_num_heads)
    D = int(head_dim)
    Sq_dec = max(1, int(decode_q_len))
    max_seq = max(seq_list)
    kv_dt = "float16" if str(kv_dtype).strip().lower() == "float16" else "float32"
    kv_eb = 2.0 if kv_dt == "float16" else 4.0

    eff_dev = str(device).strip().lower()
    if eff_dev.startswith("cuda") and not cuda_is_available():
        eff_dev = "cpu"

    rng = np.random.default_rng(int(seed))
    full_q = (rng.standard_normal((B, max_seq, QH * D)) * 0.25).astype(np.float32)
    full_k = (rng.standard_normal((B, max_seq, KVH * D)) * 0.25).astype(np.float32)
    full_v = (rng.standard_normal((B, max_seq, KVH * D)) * 0.25).astype(np.float32)
    full_g = (rng.standard_normal((B, max_seq, QH * D)) * 0.35).astype(np.float32)

    needle_vecs = rng.standard_normal((KVH, D)).astype(np.float32)
    needle_vecs /= np.linalg.norm(needle_vecs, axis=-1, keepdims=True) + 1e-6

    prefill_rows = []
    paged_rows = []

    with tempfile.TemporaryDirectory(prefix="orinflow_nsa_bench_") as tmp_d:
        tmp_dir = Path(tmp_d)
        pre_plans: dict[str, Path] = {}
        pag_plans: dict[str, Path] = {}
        max_blocks_pool = ((max_seq + Bk - 1) // Bk) * B + 4

        for m in mode_list:
            if m == "dense_full":
                ops_pre = [
                    FlashAttention(["q", "k", "v"], ["attn_raw"], q_num_heads=QH, kv_num_heads=KVH, is_causal=1),
                ]
                if gate_mode in {"swish", "silu"}:
                    ops_pre.append(nn.Operators.Swish(["g"], ["g_act"], dtype="float32"))
                    ops_pre.append(nn.Operators.MUL(["attn_raw", "g_act"], ["y"], "float32"))
                elif gate_mode == "sigmoid":
                    ops_pre.append(nn.Operators.SIGMOID(["g"], ["g_act"], "float32"))
                    ops_pre.append(nn.Operators.MUL(["attn_raw", "g_act"], ["y"], "float32"))
                else:
                    ops_pre.append(nn.Operators.Identity(["attn_raw"], ["y"], dtype="float32"))
                g_pre = Graph(ops_pre, input_name=["q", "k", "v", "g"], output_name=["y"])
            else:
                g_pre = Graph(
                    [
                        NSABlockSparseAttention(
                            ["q", "k", "v", "g"],
                            ["y"],
                            q_num_heads=QH,
                            kv_num_heads=KVH,
                            is_causal=1,
                            block_size=Bk,
                            top_k_blocks=top_k,
                            init_blocks=init_b,
                            local_window_tokens=win_toks,
                            gate_mode=gate_mode,
                            tc_mode=m,
                        )
                    ],
                    input_name=["q", "k", "v", "g"],
                    output_name=["y"],
                )
            pp_pre = tmp_dir / f"pre_{m}.otplan"
            export_graph_to_otplan(
                g_pre,
                pp_pre,
                Tensor(B, max_seq, QH * D),
                Tensor(B, max_seq, KVH * D),
                Tensor(B, max_seq, KVH * D),
                Tensor(B, max_seq, QH * D),
            )
            pre_plans[m] = pp_pre

            if m == "dense_full":
                ops_pag = [
                    PagedAttention(["q", "kc", "vc", "bt", "cl"], ["attn_raw"], q_num_heads=QH, kv_num_heads=KVH, is_causal=1),
                ]
                if gate_mode in {"swish", "silu"}:
                    ops_pag.append(nn.Operators.Swish(["g"], ["g_act"], dtype="float32"))
                    ops_pag.append(nn.Operators.MUL(["attn_raw", "g_act"], ["y"], "float32"))
                elif gate_mode == "sigmoid":
                    ops_pag.append(nn.Operators.SIGMOID(["g"], ["g_act"], "float32"))
                    ops_pag.append(nn.Operators.MUL(["attn_raw", "g_act"], ["y"], "float32"))
                else:
                    ops_pag.append(nn.Operators.Identity(["attn_raw"], ["y"], dtype="float32"))
                g_pag = Graph(ops_pag, input_name=["q", "kc", "vc", "bt", "cl", "ks", "vs", "g"], output_name=["y"])
            else:
                g_pag = Graph(
                    [
                        PagedNSAAttention(
                            ["q", "kc", "vc", "bt", "cl", "ks", "vs", "g"],
                            ["y"],
                            q_num_heads=QH,
                            kv_num_heads=KVH,
                            is_causal=1,
                            top_k_blocks=top_k,
                            init_blocks=init_b,
                            local_window_tokens=win_toks,
                            gate_mode=gate_mode,
                            tc_mode=m,
                        )
                    ],
                    input_name=["q", "kc", "vc", "bt", "cl", "ks", "vs", "g"],
                    output_name=["y"],
                )
            pp_pag = tmp_dir / f"pag_{m}.otplan"
            max_blks_per_seq = (max_seq + Bk - 1) // Bk
            export_graph_to_otplan(
                g_pag,
                pp_pag,
                Tensor(B, Sq_dec, QH * D),
                Tensor(max_blocks_pool, KVH, Bk, D, dtype=kv_dt),
                Tensor(max_blocks_pool, KVH, Bk, D, dtype=kv_dt),
                Tensor(B, max_blks_per_seq, dtype="int32"),
                Tensor(B, dtype="int32"),
                Tensor(max_blocks_pool, KVH, D, dtype=kv_dt),
                Tensor(max_blocks_pool, KVH, D, dtype=kv_dt),
                Tensor(B, Sq_dec, QH * D),
            )
            pag_plans[m] = pp_pag

        pre_sess = {m: OTPlanSession(pre_plans[m], device=eff_dev) for m in mode_list}
        pag_sess = {m: OTPlanSession(pag_plans[m], device=eff_dev) for m in mode_list}
        try:
            ordered = (["dense_full"] + [m for m in mode_list if m != "dense_full"]) if "dense_full" in mode_list else list(mode_list)
            for T in seq_list:
                q_t = full_q[:, :T, :].copy()
                k_t = full_k[:, :T, :].copy()
                v_t = full_v[:, :T, :].copy()
                g_t = full_g[:, :T, :].copy()

                needle_blk = max(init_b, (T // Bk) // 2)
                n_s0 = min(T - 1, needle_blk * Bk)
                n_s1 = min(T, n_s0 + min(8, Bk))
                k_4d_view = k_t.reshape(B, T, KVH, D)
                v_4d_view = v_t.reshape(B, T, KVH, D)
                q_4d_view = q_t.reshape(B, T, QH, D)
                grp = QH // KVH
                for kh_i in range(KVH):
                    rms_scale = float(np.sqrt(float(D)))
                    k_4d_view[:, n_s0:n_s1, kh_i, :] = needle_vecs[kh_i] * (1.25 * rms_scale)
                    v_4d_view[:, n_s0:n_s1, kh_i, :] = needle_vecs[kh_i] * 2.0
                    for j_i in range(grp):
                        q_4d_view[:, -Sq_dec:, kh_i * grp + j_i, :] = needle_vecs[kh_i] * (1.25 * rms_scale)

                dense_pre_ms = None
                dense_pre_y = None
                pre_by_m: dict[str, dict] = {}

                for m in ordered:
                    s_pre = pre_sess[m]
                    for _ in range(max(0, int(warmup))):
                        _ = s_pre.run_dynamic(q_t, k_t, v_t, g_t)
                    if eff_dev.startswith("cuda"):
                        cuda_nsa_reset_stats()
                    lats = []
                    out_y = None
                    for ri in range(max(1, int(repeat))):
                        t0 = time.perf_counter()
                        res = s_pre.run_dynamic(q_t, k_t, v_t, g_t)
                        t1 = time.perf_counter()
                        lats.append((t1 - t0) * 1000.0)
                        if ri == 0:
                            out_y = np.asarray(res.data, dtype=np.float32).copy()
                    tel = cuda_nsa_stats() if (eff_dev.startswith("cuda") and m != "dense_full") else {}
                    med_ms = float(np.median(lats))
                    tps = float((B * T * 1000.0) / med_ms) if med_ms > 0 else 0.0
                    if m == "dense_full" or dense_pre_y is None:
                        if m == "dense_full":
                            dense_pre_ms = med_ms
                            dense_pre_y = out_y
                        elif dense_pre_y is None:
                            dense_pre_y = out_y

                    tail_ref = dense_pre_y[:, -Sq_dec:, :]
                    tail_cur = out_y[:, -Sq_dec:, :]
                    cos_tail = float(
                        np.sum(tail_ref * tail_cur)
                        / max(1e-12, float(np.linalg.norm(tail_ref) * np.linalg.norm(tail_cur)))
                    )
                    tail_sqnr = _compute_sqnr_db(tail_ref, tail_cur)

                    num_qt = (T + 15) // 16
                    num_blks = (T + Bk - 1) // Bk
                    win_blks = (win_toks + Bk - 1) // Bk if win_toks > 0 else 0
                    avg_cand_blks = 0.5 * (num_blks + 1)
                    avg_act_blks = min(avg_cand_blks, float(init_b + top_k + win_blks))
                    if m == "dense_full":
                        kv_read_b = float(B * KVH * num_qt * (0.5 * T) * 2.0 * D * 4.0)
                        flops = float(B * QH * T * (0.5 * T) * 4.0 * D)
                        peak_tf = float(hw["fp16_tc_tflops_dense"])
                    else:
                        kv_read_b = float(tel.get("kv_bytes_actual_read", 0) // max(1, int(repeat))) if tel.get("kv_bytes_actual_read", 0) > 0 else float(B * KVH * (T * D * 4.0 + num_qt * (avg_cand_blks * D * 2.0 + avg_act_blks * Bk * 2.0 * D * 4.0)))
                        flops = float(B * QH * T * (avg_cand_blks * 2.0 * D + min(float(T), avg_act_blks * Bk) * 4.0 * D))
                        peak_tf = float(hw["fp32_cuda_tflops"]) if m == "nsa_fp32" else float(hw["fp16_tc_tflops_dense"])
                    dense_base_b = float(tel.get("kv_bytes_dense_baseline", 0) // max(1, int(repeat))) if tel.get("kv_bytes_dense_baseline", 0) > 0 else float(B * KVH * num_qt * (0.5 * T) * 2.0 * D * 4.0)
                    qo_bytes = float(B * T * QH * D * 3.0 * 2.0)
                    tot_io = kv_read_b + qo_bytes
                    ai = flops / max(1.0, tot_io)
                    att_tf = min(peak_tf, (float(hw["lpddr5_bw_gbps"]) * 1e9 * ai) / 1e12)
                    roof_ms = (flops / max(1e-9, att_tf * 1e12)) * 1000.0

                    pre_by_m[m] = {
                        "phase": "prefill",
                        "seq_len": T,
                        "mode": m,
                        "block_size": Bk,
                        "top_k_blocks": top_k,
                        "median_latency_ms": round(med_ms, 4),
                        "tokens_per_sec": round(tps, 2),
                        "speedup_vs_dense": round((dense_pre_ms / med_ms) if (dense_pre_ms and med_ms > 0) else 1.0, 3),
                        "needle_tail_cosine_sim": round(cos_tail, 6),
                        "needle_tail_sqnr_db": round(tail_sqnr, 2),
                        "kv_bytes_read": int(kv_read_b),
                        "kv_read_reduction_vs_dense": round(dense_base_b / max(1.0, kv_read_b), 2) if m != "dense_full" else 1.0,
                        "mma_16x16x16_tiles": int(tel.get("mma_16x16x16_tiles", 0) // max(1, int(repeat))),
                        "orin_roofline_latency_ms": round(roof_ms, 5),
                    }

                d_pre_roof = pre_by_m["dense_full"]["orin_roofline_latency_ms"] if "dense_full" in pre_by_m else None
                for m in mode_list:
                    r = pre_by_m[m]
                    r["orin_roofline_speedup_vs_dense"] = round((d_pre_roof / r["orin_roofline_latency_ms"]) if (d_pre_roof and r["orin_roofline_latency_ms"] > 0) else 1.0, 2)
                    prefill_rows.append(r)

                pool = PagedKVCachePool((T + Bk - 1) // Bk * B + 2, KVH, Bk, D, dtype=kv_dt)
                sids = []
                for bi in range(B):
                    sid = pool.allocate_sequence()
                    k_seq = np.ascontiguousarray(k_t[bi].reshape(T, KVH, D).transpose(1, 0, 2))
                    v_seq = np.ascontiguousarray(v_t[bi].reshape(T, KVH, D).transpose(1, 0, 2))
                    pool.append_tokens_kv(sid, list(range(T)), k_seq, v_seq)
                    sids.append(sid)
                kc_t, vc_t, bt_t, cl_t, ks_t, vs_t = pool.build_batch_tables_with_summaries(sids)
                q_dec = np.ascontiguousarray(q_t[:, -Sq_dec:, :])
                g_dec = np.ascontiguousarray(g_t[:, -Sq_dec:, :])

                dense_pag_ms = None
                dense_pag_y = None
                pag_by_m: dict[str, dict] = {}

                for m in ordered:
                    s_pag = pag_sess[m]
                    for _ in range(max(0, int(warmup))):
                        _ = s_pag.run_dynamic(q_dec, kc_t.data, vc_t.data, bt_t.data, cl_t.data, ks_t.data, vs_t.data, g_dec)
                    if eff_dev.startswith("cuda"):
                        cuda_nsa_reset_stats()
                    lats = []
                    out_y = None
                    for ri in range(max(1, int(repeat))):
                        t0 = time.perf_counter()
                        res = s_pag.run_dynamic(q_dec, kc_t.data, vc_t.data, bt_t.data, cl_t.data, ks_t.data, vs_t.data, g_dec)
                        t1 = time.perf_counter()
                        lats.append((t1 - t0) * 1000.0)
                        if ri == 0:
                            out_y = np.asarray(res.data, dtype=np.float32).copy()
                    tel = cuda_nsa_stats() if (eff_dev.startswith("cuda") and m != "dense_full") else {}
                    med_ms = float(np.median(lats))
                    tps = float((B * Sq_dec * 1000.0) / med_ms) if med_ms > 0 else 0.0
                    if m == "dense_full" or dense_pag_y is None:
                        if m == "dense_full":
                            dense_pag_ms = med_ms
                            dense_pag_y = out_y
                        elif dense_pag_y is None:
                            dense_pag_y = out_y

                    cos_sim = float(
                        np.sum(dense_pag_y * out_y)
                        / max(1e-12, float(np.linalg.norm(dense_pag_y) * np.linalg.norm(out_y)))
                    )
                    sqnr = _compute_sqnr_db(dense_pag_y, out_y)
                    dense_kv_b = float(B * KVH * T * 2.0 * D * kv_eb)
                    if m == "dense_full":
                        act_kv_b = dense_kv_b
                        flops = float(B * QH * Sq_dec * T * 4.0 * D)
                        peak_tf = float(hw["fp32_cuda_tflops"])
                    else:
                        act_kv_b = float(tel.get("kv_bytes_actual_read", 0) // max(1, int(repeat))) if tel.get("kv_bytes_actual_read", 0) > 0 else (dense_kv_b / 8.0)
                        n_sel_b = int(tel.get("selected_active_blocks", 0) // max(1, int(repeat) * B * KVH)) if tel.get("selected_active_blocks", 0) > 0 else min(num_blks, init_b + top_k + win_blks)
                        flops = float(B * QH * Sq_dec * (num_blks * 2.0 * D + min(T, n_sel_b * Bk) * 4.0 * D))
                        peak_tf = float(hw["fp32_cuda_tflops"]) if m == "nsa_fp32" else float(hw["fp16_tc_tflops_dense"])
                    tot_io = act_kv_b + float(B * Sq_dec * QH * D * 3.0 * kv_eb)
                    ai = flops / max(1.0, tot_io)
                    att_tf = min(peak_tf, (float(hw["lpddr5_bw_gbps"]) * 1e9 * ai) / 1e12)
                    roof_ms = (flops / max(1e-9, att_tf * 1e12)) * 1000.0

                    pag_by_m[m] = {
                        "phase": "paged_decode",
                        "seq_len": T,
                        "decode_q_len": Sq_dec,
                        "mode": m,
                        "block_size": Bk,
                        "top_k_blocks": top_k,
                        "candidate_pages_per_head": (T + Bk - 1) // Bk,
                        "active_pages_per_head": (T + Bk - 1) // Bk if m == "dense_full" else int(tel.get("selected_active_blocks", 0) // max(1, int(repeat) * B * KVH)),
                        "median_latency_ms": round(med_ms, 4),
                        "tokens_per_sec": round(tps, 2),
                        "speedup_vs_dense": round((dense_pag_ms / med_ms) if (dense_pag_ms and med_ms > 0) else 1.0, 3),
                        "needle_cosine_sim": round(cos_sim, 6),
                        "needle_sqnr_db": round(sqnr, 2),
                        "kv_bytes_read": int(act_kv_b),
                        "kv_bytes_saved": int(max(0.0, dense_kv_b - act_kv_b)),
                        "kv_read_reduction_vs_dense": round(dense_kv_b / max(1.0, act_kv_b), 2),
                        "mma_16x16x16_tiles": int(tel.get("mma_16x16x16_tiles", 0) // max(1, int(repeat))),
                        "orin_roofline_latency_ms": round(roof_ms, 5),
                    }

                d_pag_roof = pag_by_m["dense_full"]["orin_roofline_latency_ms"] if "dense_full" in pag_by_m else None
                for m in mode_list:
                    r = pag_by_m[m]
                    r["orin_roofline_speedup_vs_dense"] = round((d_pag_roof / r["orin_roofline_latency_ms"]) if (d_pag_roof and r["orin_roofline_latency_ms"] > 0) else 1.0, 2)
                    paged_rows.append(r)
        finally:
            for s in pre_sess.values():
                s.close()
            for s in pag_sess.values():
                s.close()

    return {
        "device": eff_dev,
        "cuda_simulated": bool(cuda_is_simulated()) if eff_dev.startswith("cuda") else False,
        "orin_hardware_profile": hw,
        "config": {
            "batch_size": B,
            "q_num_heads": QH,
            "kv_num_heads": KVH,
            "gqa_group_size": QH // KVH,
            "head_dim": D,
            "block_size": Bk,
            "top_k_blocks": top_k,
            "init_blocks": init_b,
            "local_window_tokens": win_toks,
            "decode_q_len": Sq_dec,
            "gate_mode": gate_mode,
            "kv_dtype": kv_dt,
            "seq_lens": seq_list,
            "modes": mode_list,
        },
        "prefill_results": prefill_rows,
        "paged_decode_results": paged_rows,
    }



def benchmark_int4_paged_nsa_attention(
    *,
    seq_lens: tuple[int, ...] = (1024, 2048, 4096, 8192, 16384),
    modes: tuple[str, ...] = (
        "dense_fp16_paged",
        "nsa_fp16_tc",
        "nsa_int4_plain_fp16_tc",
        "nsa_int4_hadamard_fp16_tc",
        "nsa_int4_hadamard_bf16_tc",
    ),
    batch_size: int = 1,
    q_num_heads: int = 16,
    kv_num_heads: int = 4,
    head_dim: int = 128,
    block_size: int = 64,
    top_k_blocks: int = 4,
    init_blocks: int = 1,
    local_window_tokens: int = 128,
    quant_group_size: int = 128,
    decode_q_len: int = 1,
    gate_mode: str = "swish",
    outlier_scale: float = 14.0,
    pool_budget_bytes: int = 64 * 1024 * 1024,
    orin_profile: str = "agx_orin_64gb",
    device: str = "cuda",
    warmup: int = 1,
    repeat: int = 3,
    seed: int = 20261221,
) -> dict:
    hw = ORIN_HARDWARE_PROFILES.get(str(orin_profile).strip().lower(), ORIN_HARDWARE_PROFILES["agx_orin_64gb"])
    seq_list = [max(64, int(s)) for s in seq_lens]
    mode_list = [str(m).strip().lower() for m in modes]
    B = max(1, int(batch_size))
    QH = int(q_num_heads)
    KVH = int(kv_num_heads)
    D = int(head_dim)
    Bk = max(16, min(128, ((int(block_size) + 15) // 16) * 16))
    top_k = max(1, int(top_k_blocks))
    init_b = max(0, int(init_blocks))
    win_toks = int(local_window_tokens)
    q_grp_sz = max(16, min(D, int(quant_group_size)))
    Sq_dec = max(1, int(decode_q_len))
    max_seq = max(seq_list)

    eff_dev = str(device).strip().lower()
    if eff_dev.startswith("cuda") and not cuda_is_available():
        eff_dev = "cpu"

    rng = np.random.default_rng(int(seed))
    full_k = (rng.standard_normal((B, max_seq, KVH, D)) * 0.22).astype(np.float32)
    full_v = (rng.standard_normal((B, max_seq, KVH, D)) * 0.22).astype(np.float32)
    if float(outlier_scale) > 1.0 and D >= 16:
        outlier_ch = np.array([0, D // 4, D // 2, (3 * D) // 4], dtype=np.int64)
        full_k[:, :, :, outlier_ch] += float(outlier_scale) * 1.35

    needle_vecs = rng.standard_normal((KVH, D)).astype(np.float32)
    needle_vecs /= np.linalg.norm(needle_vecs, axis=-1, keepdims=True) + 1e-6
    full_g = (rng.standard_normal((B, Sq_dec, QH * D)) * 0.35).astype(np.float32)

    cap_pool_probe = HadamardINT4PagedKVCachePool(8, KVH, Bk, D, quant_group_size=q_grp_sz, use_hadamard=True)
    cap_report = cap_pool_probe.capacity_report(int(pool_budget_bytes))
    cap_grp64 = HadamardINT4PagedKVCachePool(8, KVH, Bk, D, quant_group_size=min(D, 64), use_hadamard=True).capacity_report(int(pool_budget_bytes))

    max_blocks_pool = ((max_seq + Bk - 1) // Bk) * B + 4
    max_blks_per_seq = (max_seq + Bk - 1) // Bk
    pk_d = (D + 1) // 2
    n_groups = cap_pool_probe.num_groups
    paged_rows = []

    with tempfile.TemporaryDirectory(prefix="orinflow_nsa_int4_bench_") as tmp_d:
        tmp_dir = Path(tmp_d)
        plans: dict[str, Path] = {}
        for m in mode_list:
            if m == "dense_fp16_paged":
                ops_m = [PagedAttention(["q", "kc", "vc", "bt", "cl"], ["attn_raw"], q_num_heads=QH, kv_num_heads=KVH, is_causal=1)]
                if gate_mode in {"swish", "silu"}:
                    ops_m.append(nn.Operators.Swish(["g"], ["g_act"], dtype="float32"))
                    ops_m.append(nn.Operators.MUL(["attn_raw", "g_act"], ["y"], "float32"))
                elif gate_mode == "sigmoid":
                    ops_m.append(nn.Operators.SIGMOID(["g"], ["g_act"], "float32"))
                    ops_m.append(nn.Operators.MUL(["attn_raw", "g_act"], ["y"], "float32"))
                else:
                    ops_m.append(nn.Operators.Identity(["attn_raw"], ["y"], dtype="float32"))
                gm = Graph(ops_m, input_name=["q", "kc", "vc", "bt", "cl", "g"], output_name=["y"])
                pm = tmp_dir / f"{m}.otplan"
                export_graph_to_otplan(
                    gm, pm,
                    Tensor(B, Sq_dec, QH * D),
                    Tensor(max_blocks_pool, KVH, Bk, D, dtype="float16"),
                    Tensor(max_blocks_pool, KVH, Bk, D, dtype="float16"),
                    Tensor(B, max_blks_per_seq, dtype="int32"),
                    Tensor(B, dtype="int32"),
                    Tensor(B, Sq_dec, QH * D),
                )
            elif m in {"nsa_fp16_tc", "nsa_bf16_tc", "nsa_fp32"}:
                gm = Graph(
                    [
                        PagedNSAAttention(
                            ["q", "kc", "vc", "bt", "cl", "ks", "vs", "g"], ["y"],
                            q_num_heads=QH, kv_num_heads=KVH, is_causal=1,
                            top_k_blocks=top_k, init_blocks=init_b, local_window_tokens=win_toks,
                            gate_mode=gate_mode, tc_mode=m,
                        )
                    ],
                    input_name=["q", "kc", "vc", "bt", "cl", "ks", "vs", "g"],
                    output_name=["y"],
                )
                pm = tmp_dir / f"{m}.otplan"
                export_graph_to_otplan(
                    gm, pm,
                    Tensor(B, Sq_dec, QH * D),
                    Tensor(max_blocks_pool, KVH, Bk, D, dtype="float16"),
                    Tensor(max_blocks_pool, KVH, Bk, D, dtype="float16"),
                    Tensor(B, max_blks_per_seq, dtype="int32"),
                    Tensor(B, dtype="int32"),
                    Tensor(max_blocks_pool, KVH, D, dtype="float16"),
                    Tensor(max_blocks_pool, KVH, D, dtype="float16"),
                    Tensor(B, Sq_dec, QH * D),
                )
            else:
                use_had = 0 if "plain" in m else 1
                tc_m = "bf16_tc" if "bf16" in m else ("fp32" if "fp32" in m else "fp16_tc")
                gm = Graph(
                    [
                        PagedNSAKVInt4Attention(
                            ["q", "kc", "vc", "ksc", "vsc", "bt", "cl", "ks", "vs", "g"], ["y"],
                            q_num_heads=QH, kv_num_heads=KVH, is_causal=1,
                            top_k_blocks=top_k, init_blocks=init_b, local_window_tokens=win_toks,
                            gate_mode=gate_mode, tc_mode=tc_m, use_hadamard=use_had, value_head_dim=D,
                        )
                    ],
                    input_name=["q", "kc", "vc", "ksc", "vsc", "bt", "cl", "ks", "vs", "g"],
                    output_name=["y"],
                )
                pm = tmp_dir / f"{m}.otplan"
                export_graph_to_otplan(
                    gm, pm,
                    Tensor(B, Sq_dec, QH * D),
                    Tensor(max_blocks_pool, KVH, Bk, pk_d, dtype="uint8"),
                    Tensor(max_blocks_pool, KVH, Bk, pk_d, dtype="uint8"),
                    Tensor(max_blocks_pool, KVH, Bk, n_groups, dtype="float16"),
                    Tensor(max_blocks_pool, KVH, Bk, n_groups, dtype="float16"),
                    Tensor(B, max_blks_per_seq, dtype="int32"),
                    Tensor(B, dtype="int32"),
                    Tensor(max_blocks_pool, KVH, D, dtype="float16"),
                    Tensor(max_blocks_pool, KVH, D, dtype="float16"),
                    Tensor(B, Sq_dec, QH * D),
                )
            plans[m] = pm

        sessions = {m: OTPlanSession(plans[m], device=eff_dev) for m in mode_list}
        try:
            ordered = (
                (["dense_fp16_paged"] + [m for m in mode_list if m != "dense_fp16_paged"])
                if "dense_fp16_paged" in mode_list
                else list(mode_list)
            )
            grp = QH // KVH
            for T in seq_list:
                k_cur = full_k[:, :T, :, :].copy()
                v_cur = full_v[:, :T, :, :].copy()
                needle_blk = max(init_b + 1, (T // Bk) // 2)
                ns0 = min(T - 1, needle_blk * Bk)
                ns1 = min(T, ns0 + min(12, Bk))
                rms_s = float(np.sqrt(float(D))) * 1.45
                q_dec_4d = np.zeros((B, Sq_dec, QH, D), dtype=np.float32)
                for kh_i in range(KVH):
                    k_needle = needle_vecs[kh_i].copy() * 3.6
                    v_needle = needle_vecs[kh_i].copy() * 4.0
                    q_needle = needle_vecs[kh_i].copy() * (rms_s * 4.2)
                    if float(outlier_scale) > 1.0 and D >= 16:
                        och = np.array([0, D // 4, D // 2, (3 * D) // 4], dtype=np.int64)
                        k_needle[och] = float(outlier_scale) * 1.35
                        q_needle[och] = 0.0
                    k_cur[:, ns0:ns1, kh_i, :] = k_needle
                    v_cur[:, ns0:ns1, kh_i, :] = v_needle
                    for j_i in range(grp):
                        q_dec_4d[:, :, kh_i * grp + j_i, :] = q_needle
                q_dec = np.ascontiguousarray(q_dec_4d.reshape(B, Sq_dec, QH * D))
                g_dec = np.ascontiguousarray(full_g)

                n_blks_t = ((T + Bk - 1) // Bk) * B + 2
                pool_fp16 = PagedKVCachePool(n_blks_t, KVH, Bk, D, dtype="float16")
                pool_i4_had = HadamardINT4PagedKVCachePool(n_blks_t, KVH, Bk, D, quant_group_size=q_grp_sz, use_hadamard=True)
                pool_i4_pln = HadamardINT4PagedKVCachePool(n_blks_t, KVH, Bk, D, quant_group_size=q_grp_sz, use_hadamard=False)
                sids_f16, sids_had, sids_pln = [], [], []
                for bi in range(B):
                    ks_b = np.ascontiguousarray(k_cur[bi].transpose(1, 0, 2))
                    vs_b = np.ascontiguousarray(v_cur[bi].transpose(1, 0, 2))
                    toks = list(range(T))
                    s1 = pool_fp16.allocate_sequence()
                    pool_fp16.append_tokens_kv(s1, toks, ks_b, vs_b)
                    sids_f16.append(s1)
                    s2 = pool_i4_had.allocate_sequence()
                    pool_i4_had.append_tokens_kv(s2, toks, ks_b, vs_b)
                    sids_had.append(s2)
                    s3 = pool_i4_pln.allocate_sequence()
                    pool_i4_pln.append_tokens_kv(s3, toks, ks_b, vs_b)
                    sids_pln.append(s3)

                kc16, vc16, bt16, cl16, ksum16, vsum16 = pool_fp16.build_batch_tables_with_summaries(sids_f16)
                kch, vch, ksch, vsch, bth, clh, ksumh, vsumh = pool_i4_had.build_batch_tables_int4(sids_had)
                kcp, vcp, kscp, vscp, btp, clp, ksump, vsump = pool_i4_pln.build_batch_tables_int4(sids_pln)

                dense_ms = None
                dense_y = None
                fp16_nsa_y = None
                fp16_nsa_read_b = None
                by_m: dict[str, dict] = {}

                for m in ordered:
                    sess = sessions[m]
                    if m == "dense_fp16_paged":
                        run_args = (q_dec, kc16.data, vc16.data, bt16.data, cl16.data, g_dec)
                    elif m in {"nsa_fp16_tc", "nsa_bf16_tc", "nsa_fp32"}:
                        run_args = (q_dec, kc16.data, vc16.data, bt16.data, cl16.data, ksum16.data, vsum16.data, g_dec)
                    elif "plain" in m:
                        run_args = (q_dec, kcp.data, vcp.data, kscp.data, vscp.data, btp.data, clp.data, ksump.data, vsump.data, g_dec)
                    else:
                        run_args = (q_dec, kch.data, vch.data, ksch.data, vsch.data, bth.data, clh.data, ksumh.data, vsumh.data, g_dec)

                    for _ in range(max(0, int(warmup))):
                        _ = sess.run_dynamic(*run_args)
                    if eff_dev.startswith("cuda"):
                        cuda_nsa_reset_stats()
                        cuda_nsa_int4_reset_stats()
                    lats = []
                    out_y = None
                    for ri in range(max(1, int(repeat))):
                        t0 = time.perf_counter()
                        res = sess.run_dynamic(*run_args)
                        t1 = time.perf_counter()
                        lats.append((t1 - t0) * 1000.0)
                        if ri == 0:
                            out_y = np.asarray(res.data, dtype=np.float32).copy()
                    rep_div = max(1, int(repeat))
                    tel = cuda_nsa_stats() if (eff_dev.startswith("cuda") and m != "dense_fp16_paged") else {}
                    tel4 = cuda_nsa_int4_stats() if (eff_dev.startswith("cuda") and "int4" in m) else {}
                    med_ms = float(np.median(lats))
                    tps = float((B * Sq_dec * 1000.0) / med_ms) if med_ms > 0 else 0.0

                    if m == "dense_fp16_paged" or dense_y is None:
                        if m == "dense_fp16_paged":
                            dense_ms = med_ms
                            dense_y = out_y
                        elif dense_y is None:
                            dense_y = out_y

                    cos_sim = float(
                        np.sum(dense_y * out_y)
                        / max(1e-12, float(np.linalg.norm(dense_y) * np.linalg.norm(out_y)))
                    )
                    sqnr = _compute_sqnr_db(dense_y, out_y)
                    num_blks = (T + Bk - 1) // Bk
                    dense_kv_b = float(B * KVH * T * 2.0 * D * 2.0)

                    if m == "dense_fp16_paged":
                        act_kv_b = dense_kv_b
                        act_pages = num_blks
                        res_seq_b = int(num_blks * cap_report["fp16_dense_bytes_per_page"])
                        flops = float(B * QH * Sq_dec * T * 4.0 * D)
                        peak_tf = float(hw["fp32_cuda_tflops"])
                    elif "int4" not in m:
                        fp16_nsa_y = out_y
                        act_kv_b = float(tel.get("kv_bytes_actual_read", 0) // rep_div) if tel.get("kv_bytes_actual_read", 0) > 0 else (dense_kv_b / 8.0)
                        fp16_nsa_read_b = act_kv_b
                        act_pages = int(tel.get("selected_active_blocks", 0) // max(1, rep_div * B * KVH))
                        res_seq_b = int(num_blks * cap_report["fp16_nsa_bytes_per_page"])
                        flops = float(B * QH * Sq_dec * (num_blks * 2.0 * D + min(T, max(1, act_pages) * Bk) * 4.0 * D))
                        peak_tf = float(hw["fp32_cuda_tflops"]) if m == "nsa_fp32" else float(hw["fp16_tc_tflops_dense"])
                    else:
                        act_kv_b = float(tel4.get("int4_kv_bytes_actual_read", 0) // rep_div) if tel4.get("int4_kv_bytes_actual_read", 0) > 0 else (dense_kv_b / 32.0)
                        act_pages = int(tel.get("selected_active_blocks", 0) // max(1, rep_div * B * KVH))
                        res_seq_b = int(num_blks * cap_report["total_int4_resident_bytes_per_page"])
                        had_flops = float(2 * B * QH * Sq_dec * D * np.log2(max(2, D))) if "hadamard" in m else 0.0
                        flops = float(B * QH * Sq_dec * (num_blks * 2.0 * D + min(T, max(1, act_pages) * Bk) * 4.0 * D)) + had_flops
                        peak_tf = float(hw["fp16_tc_tflops_dense"])

                    tot_io = act_kv_b + float(B * Sq_dec * QH * D * 3.0 * 2.0)
                    ai = flops / max(1.0, tot_io)
                    att_tf = min(peak_tf, (float(hw["lpddr5_bw_gbps"]) * 1e9 * ai) / 1e12)
                    roof_ms = (flops / max(1e-9, att_tf * 1e12)) * 1000.0

                    by_m[m] = {
                        "seq_len": T,
                        "decode_q_len": Sq_dec,
                        "mode": m,
                        "use_hadamard": ("hadamard" in m),
                        "quant_group_size": q_grp_sz if "int4" in m else 0,
                        "candidate_pages_per_head": num_blks,
                        "active_pages_per_head": act_pages,
                        "median_latency_ms": round(med_ms, 4),
                        "tokens_per_sec": round(tps, 2),
                        "speedup_vs_dense": round((dense_ms / med_ms) if (dense_ms and med_ms > 0) else 1.0, 3),
                        "needle_cosine_sim": round(cos_sim, 6),
                        "needle_sqnr_db": round(sqnr, 2),
                        "sqnr_vs_fp16_nsa_db": round(_compute_sqnr_db(fp16_nsa_y if fp16_nsa_y is not None else dense_y, out_y), 2),
                        "kv_bytes_read": int(act_kv_b),
                        "kv_read_reduction_vs_dense": round(dense_kv_b / max(1.0, act_kv_b), 2),
                        "kv_read_reduction_vs_fp16_nsa": round((fp16_nsa_read_b / max(1.0, act_kv_b)), 2) if (fp16_nsa_read_b and "int4" in m) else 1.0,
                        "sequence_resident_pool_bytes": res_seq_b,
                        "sequence_pool_compression_vs_fp16_dense": round(float(num_blks * cap_report["fp16_dense_bytes_per_page"]) / float(max(1, res_seq_b)), 3),
                        "mma_16x16x16_tiles": int(tel.get("mma_16x16x16_tiles", 0) // rep_div),
                        "hadamard_rotations": int(tel4.get("hadamard_rotations", 0) // rep_div) if "int4" in m else 0,
                        "orin_roofline_latency_ms": round(roof_ms, 5),
                    }

                d_roof = by_m["dense_fp16_paged"]["orin_roofline_latency_ms"] if "dense_fp16_paged" in by_m else None
                for m in mode_list:
                    r = by_m[m]
                    r["orin_roofline_speedup_vs_dense"] = round((d_roof / r["orin_roofline_latency_ms"]) if (d_roof and r["orin_roofline_latency_ms"] > 0) else 1.0, 2)
                    paged_rows.append(r)
        finally:
            for s in sessions.values():
                s.close()

    return {
        "device": eff_dev,
        "cuda_simulated": bool(cuda_is_simulated()) if eff_dev.startswith("cuda") else False,
        "orin_hardware_profile": hw,
        "config": {
            "batch_size": B,
            "q_num_heads": QH,
            "kv_num_heads": KVH,
            "gqa_group_size": QH // KVH,
            "head_dim": D,
            "block_size": Bk,
            "top_k_blocks": top_k,
            "init_blocks": init_b,
            "local_window_tokens": win_toks,
            "quant_group_size": q_grp_sz,
            "decode_q_len": Sq_dec,
            "gate_mode": gate_mode,
            "outlier_scale": float(outlier_scale),
            "pool_budget_bytes": int(pool_budget_bytes),
            "seq_lens": seq_list,
            "modes": mode_list,
        },
        "pool_capacity_comparison": cap_report,
        "pool_capacity_group64": cap_grp64,
        "paged_decode_results": paged_rows,
    }

from orinflow.vision_benchmark import benchmark_vision_encoders_quant_tc
