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
from nn.hadamard_lora import fwht_numpy, largest_pow2_divisor
from nn.llm_ops import PagedAttention, PagedNSAAttention, PagedNSAKVInt4Attention
from nn.otplan import OTPlanSession, export_graph_to_otplan
from nn.paged_scheduler import ContinuousBatchEngine, HadamardINT4PagedKVCachePool, PagedKVCachePool


REPO_ROOT = Path(__file__).resolve().parent.parent


def _clean_compiler_env() -> dict:
    env = dict(os.environ)
    for k in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS", "TENSOR_OPS_LIB", "BASH_ENV"):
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


def _unpack_int4_page_numpy(q_u8: np.ndarray, scales: np.ndarray, head_dim: int) -> np.ndarray:
    low = (q_u8 & 0x0F).astype(np.int8)
    low = np.where((low & 0x08) != 0, low | np.int8(-16), low)
    high = ((q_u8 >> 4) & 0x0F).astype(np.int8)
    high = np.where((high & 0x08) != 0, high | np.int8(-16), high)
    inter = np.empty(q_u8.shape[:-1] + (q_u8.shape[-1] * 2,), dtype=np.float32)
    inter[..., 0::2] = low.astype(np.float32)
    inter[..., 1::2] = high.astype(np.float32)
    inter = inter[..., :head_dim]
    n_grp = scales.shape[-1] if scales.ndim == 4 else 1
    g_dim = (head_dim + n_grp - 1) // n_grp
    sc_f = scales.astype(np.float32).reshape(q_u8.shape[0], q_u8.shape[1], q_u8.shape[2], n_grp)
    out = np.empty_like(inter)
    for g in range(n_grp):
        d0 = g * g_dim
        d1 = min(head_dim, d0 + g_dim)
        out[..., d0:d1] = inter[..., d0:d1] * sc_f[..., g : g + 1]
    return out


def _numpy_reference_paged_nsa_int4(
    q_arr: np.ndarray,
    pool: HadamardINT4PagedKVCachePool,
    seq_ids: list[int],
    *,
    q_heads: int,
    kv_heads: int,
    attn_gate: np.ndarray | None = None,
    branch_gates: np.ndarray | None = None,
    top_k_blocks: int = 4,
    init_blocks: int = 1,
    local_window_tokens: int = 128,
    gate_mode: str = "none",
    cmp_weight: float = 0.0,
    is_causal: int = 1,
    softcap: float = 0.0,
) -> np.ndarray:
    rank = q_arr.ndim
    if rank == 4:
        B, QH, Sq, Dh = q_arr.shape
        q4 = q_arr.astype(np.float64)
    else:
        B, Sq, qtot = q_arr.shape
        QH = q_heads
        Dh = qtot // QH
        q4 = q_arr.reshape(B, Sq, QH, Dh).transpose(0, 2, 1, 3).astype(np.float64)
    KVH = kv_heads
    Dv = Dh
    Bk = pool.block_size
    grp = QH // KVH
    had_blk = largest_pow2_divisor(Dh) if pool.use_hadamard else 1
    eff_sc = 1.0 / np.sqrt(float(Dh))
    mode_3br = (branch_gates is not None) or (cmp_weight > 0.0)
    bg_4d = branch_gates.reshape(B, Sq, QH, 3).astype(np.float64) if branch_gates is not None else None

    k_deq_pool = _unpack_int4_page_numpy(pool.key_pool_i4, pool.key_scales, Dh).astype(np.float64)
    v_deq_pool = _unpack_int4_page_numpy(pool.value_pool_i4, pool.value_scales, Dv).astype(np.float64)
    ksum_pool = pool.key_summary_pool.astype(np.float64)
    vsum_pool = pool.value_summary_pool.astype(np.float64)

    out4 = np.zeros((B, QH, Sq, Dv), dtype=np.float64)
    Bq = 16
    num_qt = (Sq + Bq - 1) // Bq

    for b in range(B):
        sid = seq_ids[b]
        tbl = pool._seq_tables[sid]
        ctx_len = pool.context_len(sid)
        for kh in range(KVH):
            for qt in range(num_qt):
                q0 = qt * Bq
                br = min(Bq, Sq - q0)
                q_abs0 = (ctx_len - Sq + q0) if ctx_len >= Sq else q0
                lim_max = min(ctx_len, q_abs0 + br) if is_causal else ctx_len
                n_act = (lim_max + Bk - 1) // Bk

                q_rot = np.zeros((grp, br, Dh), dtype=np.float64)
                for j in range(grp):
                    for r in range(br):
                        q_row = q4[b, kh * grp + j, q0 + r, :]
                        q_rot[j, r, :] = fwht_numpy(q_row, had_blk) if had_blk > 1 else q_row

                k_cmp = np.zeros((n_act, Dh), dtype=np.float64)
                v_cmp = np.zeros((n_act, Dv), dtype=np.float64)
                for lb in range(n_act):
                    pblk = tbl[lb]
                    tcnt = min(Bk, lim_max - lb * Bk)
                    if tcnt == Bk:
                        k_cmp[lb] = ksum_pool[pblk, kh]
                        if mode_3br:
                            v_cmp[lb] = vsum_pool[pblk, kh]
                    else:
                        k_cmp[lb] = np.mean(k_deq_pool[pblk, kh, :tcnt, :], axis=0)
                        if mode_3br:
                            v_cmp[lb] = np.mean(v_deq_pool[pblk, kh, :tcnt, :], axis=0)

                imp = np.zeros((n_act,), dtype=np.float64)
                o_cmp_grp = np.zeros((grp, br, Dv), dtype=np.float64)
                for j in range(grp):
                    for r in range(br):
                        lim_q = min(ctx_len, q_abs0 + r + 1) if is_causal else ctx_len
                        nb_q = (lim_q + Bk - 1) // Bk
                        dots = (k_cmp[:nb_q] @ q_rot[j, r]) * eff_sc
                        if softcap > 0.0:
                            dots = softcap * np.tanh(dots / softcap)
                        p_c = np.exp(dots - np.max(dots))
                        p_c = p_c / np.sum(p_c)
                        imp[:nb_q] += p_c
                        if mode_3br:
                            o_cmp_grp[j, r] = p_c @ v_cmp[:nb_q]

                mask_blk = np.zeros((n_act,), dtype=np.int32)
                for lb in range(min(n_act, max(0, init_blocks))):
                    mask_blk[lb] |= 1
                if local_window_tokens > 0:
                    w_first = max(0, q_abs0 - local_window_tokens + 1) // Bk
                    mask_blk[w_first:n_act] |= 2
                for _ in range(max(1, top_k_blocks)):
                    best_lb = -1
                    best_v = -1.0
                    for lb in range(n_act):
                        if (mask_blk[lb] & 1) if mode_3br else (mask_blk[lb] != 0):
                            continue
                        if imp[lb] > best_v:
                            best_v = float(imp[lb])
                            best_lb = lb
                    if best_lb < 0:
                        break
                    mask_blk[best_lb] |= 1

                for j in range(grp):
                    qh = kh * grp + j
                    for r in range(br):
                        q_abs = q_abs0 + r
                        lim_q = min(ctx_len, q_abs + 1) if is_causal else ctx_len
                        slc_k, slc_v, win_k, win_v = [], [], [], []
                        for lb in range(n_act):
                            if mask_blk[lb] == 0:
                                continue
                            pblk = tbl[lb]
                            s0 = lb * Bk
                            tcnt = min(Bk, lim_q - s0)
                            if tcnt <= 0:
                                continue
                            if (not mode_3br) or ((mask_blk[lb] & 1) != 0):
                                slc_k.append(k_deq_pool[pblk, kh, :tcnt, :])
                                slc_v.append(v_deq_pool[pblk, kh, :tcnt, :])
                            if mode_3br and ((mask_blk[lb] & 2) != 0):
                                w_min = max(0, q_abs - local_window_tokens + 1) if local_window_tokens > 0 else 0
                                bo0 = max(0, w_min - s0)
                                if tcnt > bo0:
                                    win_k.append(k_deq_pool[pblk, kh, bo0:tcnt, :])
                                    win_v.append(v_deq_pool[pblk, kh, bo0:tcnt, :])

                        def _eval_branch(kl, vl):
                            if not kl:
                                return np.zeros((Dv,), dtype=np.float64)
                            ks_m = np.concatenate(kl, axis=0)
                            vs_m = np.concatenate(vl, axis=0)
                            sc = (ks_m @ q_rot[j, r]) * eff_sc
                            if softcap > 0.0:
                                sc = softcap * np.tanh(sc / softcap)
                            p = np.exp(sc - np.max(sc))
                            return (p / np.sum(p)) @ vs_m

                        o_slc = _eval_branch(slc_k, slc_v)
                        if mode_3br:
                            o_win = _eval_branch(win_k, win_v)
                            if bg_4d is not None:
                                gc = 1.0 / (1.0 + np.exp(-bg_4d[b, q0 + r, qh, 0]))
                                gs = 1.0 / (1.0 + np.exp(-bg_4d[b, q0 + r, qh, 1]))
                                gw = (1.0 / (1.0 + np.exp(-bg_4d[b, q0 + r, qh, 2]))) if local_window_tokens > 0 else 0.0
                            else:
                                hw = 1.0 if local_window_tokens > 0 else 0.0
                                inv_w = 1.0 / (1.0 + cmp_weight + hw)
                                gc, gs, gw = cmp_weight * inv_w, inv_w, hw * inv_w
                            val_rot = gc * o_cmp_grp[j, r] + gs * o_slc + gw * o_win
                        else:
                            val_rot = o_slc
                        out4[b, qh, q0 + r, :] = fwht_numpy(val_rot, had_blk) if had_blk > 1 else val_rot

    out_y = out4.transpose(0, 2, 1, 3).reshape(B, Sq, QH * Dv) if rank == 3 else out4
    if attn_gate is not None and gate_mode not in ("none", ""):
        g_a = attn_gate.astype(np.float64)
        sig_g = 1.0 / (1.0 + np.exp(-g_a))
        act_g = (g_a * sig_g) if gate_mode in ("swish", "silu") else sig_g
        out_y = out_y * act_g
    return out_y.astype(np.float32)


@pytest.fixture(scope="module", autouse=True)
def _phase21_isolated_cuda_sim(tmp_path_factory):
    so_dir = tmp_path_factory.mktemp("p21_cuda_sim")
    so_path = so_dir / "tensor_ops_cuda_p21.so"
    script = REPO_ROOT / "tools/commands/build_cuda_runtime.sh"
    subprocess.run(
        ["/bin/bash", "--norc", str(script), "--simulate-host", "--force", "--output", str(so_path)],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    prev_env = os.environ.get("TENSOR_OPS_CUDA_LIB")
    os.environ["TENSOR_OPS_CUDA_LIB"] = str(so_path)
    nn.load_cuda_backend(str(so_path), force_reload=True)
    of.cuda_nsa_set_policy("auto", block_size=64, top_k_blocks=4, window_tokens=-1)
    of.cuda_nsa_reset_stats()
    try:
        yield so_path
    finally:
        of.cuda_nsa_set_policy("auto", block_size=64, top_k_blocks=4, window_tokens=-1)
        nn.set_default_device("cpu")
        nn.unload_cuda_backend()
        if prev_env is None:
            os.environ.pop("TENSOR_OPS_CUDA_LIB", None)
        else:
            os.environ["TENSOR_OPS_CUDA_LIB"] = prev_env


def test_int4_paged_nsa_mode_a_and_3branch_mode_b_cpu_cuda_numerical_parity(tmp_path: Path):
    rng = np.random.default_rng(20261225)
    B, QH, KVH, Bk, Dh = 2, 8, 2, 32, 64
    Sq = 4
    ctx_lens = [192, 173]
    pool = HadamardINT4PagedKVCachePool(
        num_blocks=20, kv_num_heads=KVH, block_size=Bk, head_dim=Dh,
        quant_group_size=32, use_hadamard=True, maintain_value_summary=True,
    )
    sids = []
    for cl in ctx_lens:
        sid = pool.allocate_sequence()
        pool.append_tokens_kv(
            sid,
            list(range(cl)),
            (rng.standard_normal((KVH, cl, Dh)) * 0.35).astype(np.float32),
            (rng.standard_normal((KVH, cl, Dh)) * 0.35).astype(np.float32),
        )
        sids.append(sid)

    kc_t, vc_t, ks_t, vs_t, bt_t, cl_t, ksum_t, vsum_t = pool.build_batch_tables_int4(sids)
    q_3d = (rng.standard_normal((B, Sq, QH * Dh)) * 0.35).astype(np.float32)
    g_3d = (rng.standard_normal((B, Sq, QH * Dh)) * 0.45).astype(np.float32)
    bg_4d = (rng.standard_normal((B, Sq, QH, 3)) * 0.7).astype(np.float32)

    ref_a = _numpy_reference_paged_nsa_int4(
        q_3d, pool, sids, q_heads=QH, kv_heads=KVH, attn_gate=g_3d,
        top_k_blocks=2, init_blocks=1, local_window_tokens=64, gate_mode="swish", softcap=25.0,
    )
    for tc_m, tol, min_sqnr in (("fp32", 1e-4, 105.0), ("fp16_tc", 4e-3, 55.0), ("bf16_tc", 2.5e-2, 40.0)):
        op_a = PagedNSAKVInt4Attention(
            ["q", "kc", "vc", "ksc", "vsc", "bt", "cl", "ks", "vs", "g"], ["y"],
            q_num_heads=QH, kv_num_heads=KVH, is_causal=1,
            top_k_blocks=2, init_blocks=1, local_window_tokens=64,
            gate_mode="swish", tc_mode=tc_m, use_hadamard=1, value_head_dim=Dh, softcap=25.0,
        )
        g_a = Graph(op_a.inputs and [op_a], input_name=op_a.inputs, output_name=["y"])
        p_a = tmp_path / f"p21_mode_a_{tc_m}.otplan"
        export_graph_to_otplan(
            g_a, p_a,
            Tensor(B, Sq, QH * Dh),
            Tensor(*kc_t.size, dtype="uint8"),
            Tensor(*vc_t.size, dtype="uint8"),
            Tensor(*ks_t.size, dtype="float16"),
            Tensor(*vs_t.size, dtype="float16"),
            Tensor(*bt_t.size, dtype="int32"),
            Tensor(*cl_t.size, dtype="int32"),
            Tensor(*ksum_t.size, dtype="float16"),
            Tensor(*vsum_t.size, dtype="float16"),
            Tensor(B, Sq, QH * Dh),
        )
        y_cpu = None
        for dev in ("cpu", "cuda"):
            with OTPlanSession(p_a, device=dev) as sess:
                yo = sess.run_dynamic(
                    q_3d, kc_t.data, vc_t.data, ks_t.data, vs_t.data,
                    bt_t.data, cl_t.data, ksum_t.data, vsum_t.data, g_3d,
                ).data
                assert np.max(np.abs(yo - ref_a)) < tol
                assert _sqnr_db(ref_a, yo) >= min_sqnr
                if dev == "cpu":
                    y_cpu = yo.copy()
                else:
                    assert np.max(np.abs(yo - y_cpu)) < 1e-4

    ref_b = _numpy_reference_paged_nsa_int4(
        q_3d, pool, sids, q_heads=QH, kv_heads=KVH, attn_gate=g_3d, branch_gates=bg_4d,
        top_k_blocks=2, init_blocks=1, local_window_tokens=48, gate_mode="sigmoid",
    )
    for tc_m, tol in (("fp32", 1e-4), ("fp16_tc", 4e-3), ("bf16_tc", 2.5e-2)):
        op_b = PagedNSAKVInt4Attention(
            ["q", "kc", "vc", "ksc", "vsc", "bt", "cl", "ks", "vs", "g", "bg"], ["y"],
            q_num_heads=QH, kv_num_heads=KVH, is_causal=1,
            top_k_blocks=2, init_blocks=1, local_window_tokens=48,
            gate_mode="sigmoid", tc_mode=tc_m, use_hadamard=1, value_head_dim=Dh,
        )
        g_b = Graph([op_b], input_name=op_b.inputs, output_name=["y"])
        p_b = tmp_path / f"p21_mode_b_{tc_m}.otplan"
        export_graph_to_otplan(
            g_b, p_b,
            Tensor(B, Sq, QH * Dh),
            Tensor(*kc_t.size, dtype="uint8"),
            Tensor(*vc_t.size, dtype="uint8"),
            Tensor(*ks_t.size, dtype="float16"),
            Tensor(*vs_t.size, dtype="float16"),
            Tensor(*bt_t.size, dtype="int32"),
            Tensor(*cl_t.size, dtype="int32"),
            Tensor(*ksum_t.size, dtype="float16"),
            Tensor(*vsum_t.size, dtype="float16"),
            Tensor(B, Sq, QH * Dh),
            Tensor(B, Sq, QH, 3),
        )
        y_cpu = None
        for dev in ("cpu", "cuda"):
            with OTPlanSession(p_b, device=dev) as sess:
                yo = sess.run_dynamic(
                    q_3d, kc_t.data, vc_t.data, ks_t.data, vs_t.data,
                    bt_t.data, cl_t.data, ksum_t.data, vsum_t.data, g_3d, bg_4d,
                ).data
                assert np.max(np.abs(yo - ref_b)) < tol
                if dev == "cpu":
                    y_cpu = yo.copy()
                else:
                    assert np.max(np.abs(yo - y_cpu)) < 1e-4


def test_hadamard_fwht_outlier_suppression_rescues_long_context_needle_retrieval(tmp_path: Path):
    rng = np.random.default_rng(20261226)
    QH, KVH, Bk, Dh = 16, 4, 64, 128
    T = 4096
    n_blks = T // Bk + 2
    och = np.array([0, 32, 64, 96], dtype=np.int64)

    k_all = (rng.standard_normal((KVH, T, Dh)) * 0.22).astype(np.float32)
    v_all = (rng.standard_normal((KVH, T, Dh)) * 0.22).astype(np.float32)
    k_all[:, :, och] += 19.0

    needle_vecs = rng.standard_normal((KVH, Dh)).astype(np.float32)
    needle_vecs /= np.linalg.norm(needle_vecs, axis=-1, keepdims=True) + 1e-6
    ns0, ns1 = 27 * Bk, 27 * Bk + 10
    q_4d = np.zeros((1, 4, QH, Dh), dtype=np.float32)
    grp = QH // KVH
    rms_s = float(np.sqrt(float(Dh))) * 1.45
    for kh in range(KVH):
        kn = needle_vecs[kh].copy() * 3.6
        kn[och] = 19.0
        vn = needle_vecs[kh].copy() * 4.0
        qn = needle_vecs[kh].copy() * (rms_s * 4.2)
        qn[och] = 0.0
        k_all[kh, ns0:ns1, :] = kn
        v_all[kh, ns0:ns1, :] = vn
        for j in range(grp):
            q_4d[0, :, kh * grp + j, :] = qn
    q_3d = q_4d.reshape(1, 4, QH * Dh)
    g_3d = (rng.standard_normal((1, 4, QH * Dh)) * 0.4).astype(np.float32)

    pool_f16 = PagedKVCachePool(n_blks, KVH, Bk, Dh, dtype="float16")
    s16 = pool_f16.allocate_sequence()
    pool_f16.append_tokens_kv(s16, list(range(T)), k_all, v_all)
    kc16, vc16, bt16, cl16 = pool_f16.build_batch_tables([s16])
    y_dense_raw = PagedAttention(["q", "kc", "vc", "bt", "cl"], ["y"], q_num_heads=QH, kv_num_heads=KVH, is_causal=1).forward(
        Tensor(1, 4, QH * Dh, data=q_3d), kc16, vc16, bt16, cl16,
    )["tensor"].data
    y_ref = y_dense_raw * (g_3d / (1.0 + np.exp(-g_3d)))

    results = {}
    for label, use_had, gsz in (("plain_128", False, 128), ("had_128", True, 128), ("had_32", True, 32)):
        pool_i4 = HadamardINT4PagedKVCachePool(n_blks, KVH, Bk, Dh, quant_group_size=gsz, use_hadamard=use_had)
        si = pool_i4.allocate_sequence()
        pool_i4.append_tokens_kv(si, list(range(T)), k_all, v_all)
        kc_t, vc_t, ks_t, vs_t, bt_t, cl_t, ksum_t, vsum_t = pool_i4.build_batch_tables_int4([si])
        op = PagedNSAKVInt4Attention(
            ["q", "kc", "vc", "ksc", "vsc", "bt", "cl", "ks", "vs", "g"], ["y"],
            q_num_heads=QH, kv_num_heads=KVH, is_causal=1,
            top_k_blocks=4, init_blocks=1, local_window_tokens=128,
            gate_mode="swish", tc_mode="fp16_tc", use_hadamard=1 if use_had else 0, value_head_dim=Dh,
        )
        pl = tmp_path / f"outlier_{label}.otplan"
        export_graph_to_otplan(
            Graph([op], input_name=op.inputs, output_name=["y"]), pl,
            Tensor(1, 4, QH * Dh),
            Tensor(*kc_t.size, dtype="uint8"),
            Tensor(*vc_t.size, dtype="uint8"),
            Tensor(*ks_t.size, dtype="float16"),
            Tensor(*vs_t.size, dtype="float16"),
            Tensor(*bt_t.size, dtype="int32"),
            Tensor(*cl_t.size, dtype="int32"),
            Tensor(*ksum_t.size, dtype="float16"),
            Tensor(*vsum_t.size, dtype="float16"),
            Tensor(1, 4, QH * Dh),
        )
        with OTPlanSession(pl, device="cuda") as sess:
            yi = sess.run_dynamic(q_3d, kc_t.data, vc_t.data, ks_t.data, vs_t.data, bt_t.data, cl_t.data, ksum_t.data, vsum_t.data, g_3d).data
        cos = float(np.sum(y_ref * yi) / (np.linalg.norm(y_ref) * np.linalg.norm(yi)))
        results[label] = (cos, _sqnr_db(y_ref, yi))

    assert results["plain_128"][0] < 0.25
    assert results["plain_128"][1] < 3.0
    assert results["had_128"][0] > 0.99
    assert results["had_128"][1] > 17.5
    assert results["had_32"][0] > 0.995
    assert results["had_32"][0] > results["had_128"][0]
    assert results["had_32"][1] > 20.0
    assert results["had_32"][1] > results["had_128"][1] + 0.8


def test_int4_pool_4x_capacity_cow_fork_prefix_sharing_and_batch_engine():
    rng = np.random.default_rng(20261227)
    KVH, Bk, Dh = 4, 64, 128
    pool = HadamardINT4PagedKVCachePool(24, KVH, Bk, Dh, quant_group_size=128, use_hadamard=True)
    cap = pool.capacity_report(64 * 1024 * 1024)
    assert cap["raw_kv_compression_vs_fp16"] == 4.0
    assert cap["kv_plus_scale_compression_vs_fp16"] > 3.85
    assert cap["total_pool_capacity_gain_vs_fp16_nsa"] > 3.78
    assert cap["total_pool_capacity_gain_vs_fp32_dense"] > 7.5
    assert cap["max_tokens_int4_nsa"] == 123328
    assert cap["max_tokens_fp16_nsa"] == 32512

    sid = pool.allocate_sequence()
    T_part = 144
    k_p = (rng.standard_normal((KVH, T_part, Dh)) * 0.3).astype(np.float32)
    v_p = (rng.standard_normal((KVH, T_part, Dh)) * 0.3).astype(np.float32)
    pool.append_tokens_kv(sid, list(range(T_part)), k_p, v_p)

    sid_fork = pool.fork_sequence(sid)
    k_tail = (rng.standard_normal((KVH, 8, Dh)) * 0.3).astype(np.float32)
    v_tail = (rng.standard_normal((KVH, 8, Dh)) * 0.3).astype(np.float32)
    pool.append_tokens_kv(sid_fork, list(range(5000, 5008)), k_tail, v_tail)
    assert pool.cow_forks >= 1
    fork_blk = pool._seq_tables[sid_fork][-1]
    deq_fork_k = _unpack_int4_page_numpy(pool.key_pool_i4, pool.key_scales, Dh)[fork_blk, :, :24, :]
    exp_sum = np.mean(deq_fork_k, axis=1).astype(np.float16)
    assert np.max(np.abs(pool.key_summary_pool[fork_blk].astype(np.float32) - exp_sum.astype(np.float32))) < 2e-3

    dq_k, dq_v = pool.dequantize_sequence_kv(sid, max_tokens=128)
    assert dq_k.shape == (1, KVH, 128, Dh)
    assert _sqnr_db(k_p[:, :128, :], dq_k[0]) > 17.0

    sid_share = pool.allocate_sequence()
    matched = pool.match_shared_prefix(sid_share, list(range(128)) + [7777] * 16)
    assert matched == 128
    assert pool.shared_block_hits >= 2
    pool.free_sequence(sid_fork)
    pool.free_sequence(sid_share)
    pool.free_sequence(sid)

    cfg_cb = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 64,
        "max_position_embeddings": 256,
    }
    w_cb = {
        "model.embed_tokens.weight": (rng.standard_normal((64, 64)) * 0.1).astype(np.float32),
        "model.norm.weight": np.ones((64,), dtype=np.float32),
        "lm_head.weight": (rng.standard_normal((64, 64)) * 0.1).astype(np.float32),
    }
    for li in range(2):
        p = f"model.layers.{li}."
        w_cb[p + "input_layernorm.weight"] = np.ones((64,), dtype=np.float32)
        w_cb[p + "post_attention_layernorm.weight"] = np.ones((64,), dtype=np.float32)
        w_cb[p + "self_attn.q_proj.weight"] = (rng.standard_normal((64, 64)) * 0.1).astype(np.float32)
        w_cb[p + "self_attn.k_proj.weight"] = (rng.standard_normal((32, 64)) * 0.1).astype(np.float32)
        w_cb[p + "self_attn.v_proj.weight"] = (rng.standard_normal((32, 64)) * 0.1).astype(np.float32)
        w_cb[p + "self_attn.o_proj.weight"] = (rng.standard_normal((64, 64)) * 0.1).astype(np.float32)
        w_cb[p + "mlp.gate_proj.weight"] = (rng.standard_normal((128, 64)) * 0.1).astype(np.float32)
        w_cb[p + "mlp.up_proj.weight"] = (rng.standard_normal((128, 64)) * 0.1).astype(np.float32)
        w_cb[p + "mlp.down_proj.weight"] = (rng.standard_normal((64, 128)) * 0.1).astype(np.float32)

    eng_i4 = ContinuousBatchEngine(
        w_cb, cfg_cb, num_kv_blocks=32, block_size=16, quantize_weights=False,
        attn_mode="nsa_int4", nsa_top_k_blocks=4, nsa_init_blocks=1, nsa_window_tokens=64,
        nsa_tc_mode="fp32", kv_quant_group_size=16, kv_use_hadamard=True,
    )
    p1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
    p2 = list(p1[:16]) + [21, 22, 23]
    eng_i4.add_request("r1", p1, max_new_tokens=5)
    eng_i4.add_request("r2", p2, max_new_tokens=5)
    out_i4 = eng_i4.run_until_complete()
    assert len(out_i4["r1"].generated_ids) == 5
    assert len(out_i4["r2"].generated_ids) == 5
    assert out_i4["r2"].cached_prefix_tokens == 16


def test_16k_int4_dram_telemetry_and_c99_cpp20_sdk_surface(tmp_path: Path, _phase21_isolated_cuda_sim: Path):
    QH, KVH, Bk, Dh = 16, 4, 64, 128
    L = 16384
    num_pages = L // Bk
    pool = HadamardINT4PagedKVCachePool(num_pages + 2, KVH, Bk, Dh, quant_group_size=128, use_hadamard=True)
    sid = pool.allocate_sequence()
    rng = np.random.default_rng(20261228)
    pool.append_tokens_kv(
        sid,
        list(range(L)),
        (rng.standard_normal((KVH, L, Dh)) * 0.25).astype(np.float32),
        (rng.standard_normal((KVH, L, Dh)) * 0.25).astype(np.float32),
    )
    kc_t, vc_t, ks_t, vs_t, bt_t, cl_t, ksum_t, vsum_t = pool.build_batch_tables_int4([sid])
    op = PagedNSAKVInt4Attention(
        ["q", "kc", "vc", "ksc", "vsc", "bt", "cl", "ks", "vs"], ["y"],
        q_num_heads=QH, kv_num_heads=KVH, is_causal=1,
        top_k_blocks=4, init_blocks=1, local_window_tokens=128,
        tc_mode="auto", use_hadamard=1, value_head_dim=Dh,
    )
    plan_p = tmp_path / "paged_16k_int4_tel.otplan"
    export_graph_to_otplan(
        Graph([op], input_name=op.inputs, output_name=["y"]), plan_p,
        Tensor(1, 1, QH * Dh),
        Tensor(*kc_t.size, dtype="uint8"),
        Tensor(*vc_t.size, dtype="uint8"),
        Tensor(*ks_t.size, dtype="float16"),
        Tensor(*vs_t.size, dtype="float16"),
        Tensor(*bt_t.size, dtype="int32"),
        Tensor(*cl_t.size, dtype="int32"),
        Tensor(*ksum_t.size, dtype="float16"),
        Tensor(*vsum_t.size, dtype="float16"),
    )
    q_one = (rng.standard_normal((1, 1, QH * Dh)) * 0.2).astype(np.float32)

    of.cuda_nsa_reset_stats()
    of.cuda_nsa_set_policy("bf16_tc", block_size=64, top_k_blocks=4, window_tokens=-1)
    with OTPlanSession(plan_p, device="cuda") as sess:
        _ = sess.run_dynamic(q_one, kc_t.data, vc_t.data, ks_t.data, vs_t.data, bt_t.data, cl_t.data, ksum_t.data, vsum_t.data)
    st = of.cuda_nsa_stats()
    st4 = of.cuda_nsa_int4_stats()
    assert st["paged_decode_calls"] == 1
    assert st["bf16_tc_calls"] == 1
    assert st["total_candidate_blocks"] == 256 * KVH
    assert st["selected_active_blocks"] == 7 * KVH
    assert st["skipped_kv_blocks"] == 249 * KVH
    assert st4["available"] is True
    assert st4["int4_paged_decode_calls"] == 1
    assert st4["hadamard_rotations"] == 2 * QH
    assert st4["dram_reduction_vs_dense_fp16"] > 65.0
    assert st4["dram_reduction_vs_fp16_nsa"] > 2.3
    assert st4["pool_capacity_gain_vs_fp16"] > 3.75
    assert st4["last_use_hadamard"] == 1
    assert st4["last_key_group_size"] == 128
    assert st4["last_hadamard_block_dim"] == 128
    of.cuda_nsa_set_policy("auto", block_size=64, top_k_blocks=4, window_tokens=-1)

    mini_op = PagedNSAKVInt4Attention(
        ["q", "kc", "vc", "ksc", "vsc", "bt", "cl", "ks", "vs"], ["y"],
        q_num_heads=4, kv_num_heads=2, is_causal=1,
        top_k_blocks=2, init_blocks=1, local_window_tokens=16,
        tc_mode="auto", use_hadamard=1, value_head_dim=32,
    )
    mini_plan = tmp_path / "mini_sdk_p21.otplan"
    export_graph_to_otplan(
        Graph([mini_op], input_name=mini_op.inputs, output_name=["y"]), mini_plan,
        Tensor(1, 1, 128),
        Tensor(8, 2, 16, 16, dtype="uint8"),
        Tensor(8, 2, 16, 16, dtype="uint8"),
        Tensor(8, 2, 16, 1, dtype="float32"),
        Tensor(8, 2, 16, 1, dtype="float32"),
        Tensor(1, 8, dtype="int32"),
        Tensor(1, dtype="int32"),
        Tensor(8, 2, 32, dtype="float32"),
        Tensor(8, 2, 32, dtype="float32"),
    )

    cpp_src = tmp_path / "test_p21_sdk.cpp"
    cpp_bin = tmp_path / "test_p21_sdk_bin"
    cpp_src.write_text(
        """#include <cassert>
#include <cstdint>
#include <vector>
#include "orinflow/orinflow.h"
#include "orinflow/orinflow.hpp"

int main(int argc, char** argv) {
    assert(argc == 3);
    const char* so_path = argv[1];
    const char* plan_path = argv[2];

    std::vector<float> q(128, 0.2f), ksc(8 * 2 * 16, 0.05f), vsc(8 * 2 * 16, 0.05f);
    std::vector<float> ksum(8 * 2 * 32, 0.02f), vsum(8 * 2 * 32, 0.02f), y(128, 0.0f);
    std::vector<uint8_t> kc(8 * 2 * 16 * 16, 0x21U), vc(8 * 2 * 16 * 16, 0x31U);
    std::vector<int32_t> bt = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<int32_t> cl = {128};
    const void* ins[9] = {q.data(), kc.data(), vc.data(), ksc.data(), vsc.data(), bt.data(), cl.data(), ksum.data(), vsum.data()};
    void* outs[1] = {y.data()};

    of_runtime_t rt{};
    assert(of_runtime_open(&rt, so_path) == OF_OK);
    of_runtime_nsa_reset_stats(&rt);
    of_runtime_nsa_int4_reset_stats(&rt);
    assert(of_runtime_nsa_set_policy(&rt, OF_NSA_TC_MODE_FP16_TC, 16, 2, 16) == OF_OK);
    of_session_t c_sess{};
    assert(of_session_create(&rt, plan_path, &c_sess) == OF_OK);
    assert(of_session_run(&c_sess, ins, outs) == OF_OK);

    of_nsa_int4_stats_t c_st{};
    assert(of_runtime_nsa_int4_get_stats(&rt, &c_st) == OF_OK);
    assert(c_st.int4_paged_decode_calls == 1);
    assert(c_st.hadamard_rotations == 8);
    assert(c_st.last_use_hadamard == 1);
    assert(c_st.last_hadamard_block_dim == 32);
    assert(c_st.dense_fp16_kv_bytes_baseline > c_st.int4_kv_bytes_actual_read * 2ULL);
    of_session_destroy(&c_sess);
    of_runtime_close(&rt);

    orinflow::Session sess(plan_path, so_path);
    sess.reset_nsa_stats();
    sess.reset_nsa_int4_stats();
    assert(sess.set_nsa_policy(OF_NSA_TC_MODE_BF16_TC, 16, 2, 16));
    sess.run(std::span<const void* const>(ins, 9), std::span<void* const>(outs, 1));
    orinflow::NsaInt4TelemetryStats cpp_st = sess.nsa_int4_stats();
    assert(cpp_st.available);
    assert(cpp_st.int4_paged_decode_calls == 1);
    assert(cpp_st.dram_reduction_vs_dense_fp16() > 3.5);
    assert(cpp_st.pool_capacity_gain_vs_fp16() > 2.5);
    sess.set_nsa_policy(OF_NSA_TC_MODE_AUTO, 64, 4, -1);
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{REPO_ROOT / 'include'}", f"-I{REPO_ROOT / 'c_runtime'}",
            str(cpp_src), "-o", str(cpp_bin), "-ldl", "-lpthread", "-lm",
        ],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
    )
    subprocess.run(
        [str(cpp_bin), str(_phase21_isolated_cuda_sim), str(mini_plan)],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
    )


def test_int4_paged_nsa_long_context_benchmark_api_and_cli(tmp_path: Path):
    report = of.benchmark_int4_paged_nsa_attention(
        seq_lens=(1024, 4096, 8192),
        modes=("dense_fp16_paged", "nsa_fp16_tc", "nsa_int4_plain_fp16_tc", "nsa_int4_hadamard_fp16_tc"),
        q_num_heads=8,
        kv_num_heads=2,
        head_dim=128,
        block_size=64,
        top_k_blocks=4,
        init_blocks=1,
        local_window_tokens=128,
        quant_group_size=128,
        decode_q_len=1,
        device="cuda",
        orin_profile="agx_orin_64gb",
        warmup=0,
        repeat=1,
    )
    cap = report["pool_capacity_comparison"]
    assert cap["raw_kv_compression_vs_fp16"] == 4.0
    assert cap["total_pool_capacity_gain_vs_fp16_nsa"] > 3.75
    rmap = {(r["seq_len"], r["mode"]): r for r in report["paged_decode_results"]}
    r_pln_8k = rmap[(8192, "nsa_int4_plain_fp16_tc")]
    r_had_8k = rmap[(8192, "nsa_int4_hadamard_fp16_tc")]
    assert r_had_8k["kv_read_reduction_vs_dense"] > 44.0
    assert r_had_8k["kv_read_reduction_vs_fp16_nsa"] > 2.7
    assert r_had_8k["needle_cosine_sim"] > 0.99
    assert r_had_8k["needle_sqnr_db"] > r_pln_8k["needle_sqnr_db"] + 14.0
    assert r_had_8k["orin_roofline_speedup_vs_dense"] > 40.0

    out_json = tmp_path / "p21_cli_bench.json"
    subprocess.run(
        [
            "python3",
            str(REPO_ROOT / "tools/nsa_int4_paged_bench.py"),
            "--seq-lens", "1024,2048",
            "--modes", "dense_fp16_paged,nsa_int4_hadamard_fp16_tc",
            "--q-heads", "8",
            "--kv-heads", "2",
            "--head-dim", "128",
            "--orin-profile", "orin_nx_16gb",
            "--warmup", "0",
            "--repeat", "1",
            "--json", str(out_json),
        ],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    cli_rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_rep["orin_hardware_profile"]["tensor_cores"] == 32
    assert len(cli_rep["paged_decode_results"]) == 4
