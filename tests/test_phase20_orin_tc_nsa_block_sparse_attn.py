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
from nn.arch_ops import FlashAttention, NSABlockSparseAttention
from nn.llm_ops import PagedAttention, PagedNSAAttention
from nn.otplan import OTPlanSession, export_graph_to_otplan
from nn.paged_scheduler import ContinuousBatchEngine, PagedKVCachePool
from nn.hf_converter import SafeTensorsArchive, save_safetensors_file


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


def _numpy_reference_nsa(
    q_arr: np.ndarray,
    k_arr: np.ndarray,
    v_arr: np.ndarray,
    *,
    q_heads: int,
    kv_heads: int,
    past_k: np.ndarray | None = None,
    past_v: np.ndarray | None = None,
    attn_gate: np.ndarray | None = None,
    branch_gates: np.ndarray | None = None,
    block_size: int = 64,
    top_k_blocks: int = 4,
    init_blocks: int = 1,
    local_window_tokens: int = 128,
    gate_mode: str = "none",
    cmp_weight: float = 0.0,
    is_causal: int = 1,
    softcap: float = 0.0,
    scale: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rank = q_arr.ndim
    if rank == 4:
        B, QH, Sq, Dh = q_arr.shape
        _, KVH, Sk, _ = k_arr.shape
        Dv = v_arr.shape[3]
        q4 = q_arr.astype(np.float64)
        k4 = k_arr.astype(np.float64)
        v4 = v_arr.astype(np.float64)
    else:
        B, Sq, qtot = q_arr.shape
        QH, KVH = q_heads, kv_heads
        Dh = qtot // QH
        Sk = k_arr.shape[1]
        Dv = v_arr.shape[2] // KVH
        q4 = q_arr.reshape(B, Sq, QH, Dh).transpose(0, 2, 1, 3).astype(np.float64)
        k4 = k_arr.reshape(B, Sk, KVH, Dh).transpose(0, 2, 1, 3).astype(np.float64)
        v4 = v_arr.reshape(B, Sk, KVH, Dv).transpose(0, 2, 1, 3).astype(np.float64)

    if past_k is not None and past_k.shape[2] > 0:
        past_seq = past_k.shape[2]
        full_k = np.concatenate([past_k.astype(np.float64), k4], axis=2)
        full_v = np.concatenate([past_v.astype(np.float64), v4], axis=2)
    else:
        past_seq = 0
        full_k = k4
        full_v = v4

    tot_s = full_k.shape[2]
    eff_sc = (1.0 / np.sqrt(float(Dh))) if scale == 0.0 else float(scale)
    Bk = max(16, min(128, ((int(block_size) + 15) // 16) * 16))
    num_blks = (tot_s + Bk - 1) // Bk
    grp = QH // KVH
    mode_3br = (branch_gates is not None) or (cmp_weight > 0.0)

    k_cmp = np.zeros((B, KVH, num_blks, Dh), dtype=np.float64)
    v_cmp = np.zeros((B, KVH, num_blks, Dv), dtype=np.float64)
    for lb in range(num_blks):
        s0, s1 = lb * Bk, min(tot_s, (lb + 1) * Bk)
        k_cmp[:, :, lb, :] = np.mean(full_k[:, :, s0:s1, :], axis=2)
        v_cmp[:, :, lb, :] = np.mean(full_v[:, :, s0:s1, :], axis=2)

    out4 = np.zeros((B, QH, Sq, Dv), dtype=np.float64)
    Bq = 16
    num_qt = (Sq + Bq - 1) // Bq
    bg_4d = branch_gates.reshape(B, Sq, QH, 3).astype(np.float64) if branch_gates is not None else None

    for b in range(B):
        for kh in range(KVH):
            for qt in range(num_qt):
                q0 = qt * Bq
                br = min(Bq, Sq - q0)
                pos_min = past_seq + q0
                lim_max = min(tot_s, past_seq + q0 + br) if is_causal else tot_s
                n_act = (lim_max + Bk - 1) // Bk
                imp = np.zeros((n_act,), dtype=np.float64)
                o_cmp_grp = np.zeros((grp, br, Dv), dtype=np.float64)

                for j in range(grp):
                    qh = kh * grp + j
                    for r in range(br):
                        lim_q = min(tot_s, past_seq + q0 + r + 1) if is_causal else tot_s
                        nb_q = (lim_q + Bk - 1) // Bk
                        dots = (k_cmp[b, kh, :nb_q, :] @ q4[b, qh, q0 + r, :]) * eff_sc
                        if softcap > 0.0:
                            dots = softcap * np.tanh(dots / softcap)
                        m_c = np.max(dots)
                        p_c = np.exp(dots - m_c)
                        p_c = p_c / np.sum(p_c)
                        imp[:nb_q] += p_c
                        if mode_3br:
                            o_cmp_grp[j, r, :] = p_c @ v_cmp[b, kh, :nb_q, :]

                mask_blk = np.zeros((n_act,), dtype=np.int32)
                for lb in range(min(n_act, max(0, init_blocks))):
                    mask_blk[lb] |= 1
                if local_window_tokens > 0:
                    w_first = max(0, pos_min - local_window_tokens + 1) // Bk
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
                        pos_q = past_seq + q0 + r
                        lim_q = min(tot_s, pos_q + 1) if is_causal else tot_s
                        slc_idx = []
                        win_idx = []
                        for lb in range(n_act):
                            if mask_blk[lb] == 0:
                                continue
                            s0, s1 = lb * Bk, min(lim_q, (lb + 1) * Bk)
                            if s0 >= s1:
                                continue
                            if (not mode_3br) or ((mask_blk[lb] & 1) != 0):
                                slc_idx.extend(range(s0, s1))
                            if mode_3br and ((mask_blk[lb] & 2) != 0):
                                w_min = max(0, pos_q - local_window_tokens + 1) if local_window_tokens > 0 else 0
                                if s1 > w_min:
                                    win_idx.extend(range(max(s0, w_min), s1))

                        def _attn_indices(idxs):
                            if not idxs:
                                return np.zeros((Dv,), dtype=np.float64)
                            k_sub = full_k[b, kh, idxs, :]
                            v_sub = full_v[b, kh, idxs, :]
                            sc = (k_sub @ q4[b, qh, q0 + r, :]) * eff_sc
                            if softcap > 0.0:
                                sc = softcap * np.tanh(sc / softcap)
                            sc = sc - np.max(sc)
                            p = np.exp(sc)
                            return (p / np.sum(p)) @ v_sub

                        o_slc = _attn_indices(slc_idx)
                        if mode_3br:
                            o_win = _attn_indices(win_idx)
                            if bg_4d is not None:
                                gc = 1.0 / (1.0 + np.exp(-bg_4d[b, q0 + r, qh, 0]))
                                gs = 1.0 / (1.0 + np.exp(-bg_4d[b, q0 + r, qh, 1]))
                                gw = (1.0 / (1.0 + np.exp(-bg_4d[b, q0 + r, qh, 2]))) if local_window_tokens > 0 else 0.0
                            else:
                                hw = 1.0 if local_window_tokens > 0 else 0.0
                                inv_w = 1.0 / (1.0 + cmp_weight + hw)
                                gc, gs, gw = cmp_weight * inv_w, inv_w, hw * inv_w
                            val = gc * o_cmp_grp[j, r, :] + gs * o_slc + gw * o_win
                        else:
                            val = o_slc
                        out4[b, qh, q0 + r, :] = val

    if rank == 3:
        out_y = out4.transpose(0, 2, 1, 3).reshape(B, Sq, QH * Dv)
    else:
        out_y = out4

    if attn_gate is not None and gate_mode not in ("none", ""):
        g_a = attn_gate.astype(np.float64)
        if g_a.shape != out_y.shape:
            if rank == 4:
                g_a = g_a.reshape(B, Sq, QH, Dv).transpose(0, 2, 1, 3)
            else:
                g_a = g_a.transpose(0, 2, 1, 3).reshape(B, Sq, QH * Dv)
        sig_g = 1.0 / (1.0 + np.exp(-g_a))
        act_g = (g_a * sig_g) if gate_mode in ("swish", "silu") else sig_g
        out_y = out_y * act_g

    return out_y.astype(np.float32), full_k.astype(np.float32), full_v.astype(np.float32)


@pytest.fixture(scope="module", autouse=True)
def _phase20_isolated_cuda_sim(tmp_path_factory):
    so_dir = tmp_path_factory.mktemp("p20_cuda_sim")
    so_path = so_dir / "tensor_ops_cuda_p20.so"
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


def test_nsa_prefill_mode_a_and_3branch_mode_b_cpu_cuda_numerical_parity(tmp_path: Path):
    rng = np.random.default_rng(20261220)
    B, QH, KVH, Dh = 1, 8, 2, 32
    S_past, S_cur = 96, 160
    q_3d = (rng.standard_normal((B, S_cur, QH * Dh)) * 0.35).astype(np.float32)
    k_3d = (rng.standard_normal((B, S_cur, KVH * Dh)) * 0.35).astype(np.float32)
    v_3d = (rng.standard_normal((B, S_cur, KVH * Dh)) * 0.35).astype(np.float32)
    g_3d = (rng.standard_normal((B, S_cur, QH * Dh)) * 0.45).astype(np.float32)
    pk_4d = (rng.standard_normal((B, KVH, S_past, Dh)) * 0.35).astype(np.float32)
    pv_4d = (rng.standard_normal((B, KVH, S_past, Dh)) * 0.35).astype(np.float32)
    bg_4d = (rng.standard_normal((B, S_cur, QH, 3)) * 0.8).astype(np.float32)

    ref_a, ref_nk, ref_nv = _numpy_reference_nsa(
        q_3d, k_3d, v_3d,
        q_heads=QH, kv_heads=KVH, past_k=pk_4d, past_v=pv_4d, attn_gate=g_3d,
        block_size=32, top_k_blocks=2, init_blocks=1, local_window_tokens=64,
        gate_mode="swish", softcap=30.0,
    )
    for tc_m, tol, min_sqnr in (("fp32", 1e-4, 105.0), ("fp16_tc", 4e-3, 58.0), ("bf16_tc", 2.5e-2, 42.0)):
        op_a = NSABlockSparseAttention(
            ["q", "k", "v", "g", "pk", "pv"],
            ["y", "nk", "nv"],
            q_num_heads=QH, kv_num_heads=KVH,
            block_size=32, top_k_blocks=2, init_blocks=1, local_window_tokens=64,
            gate_mode="swish", tc_mode=tc_m, softcap=30.0,
        )
        g_a = Graph([op_a], input_name=["q", "k", "v", "g", "pk", "pv"], output_name=["y", "nk", "nv"])
        p_a = tmp_path / f"nsa_mode_a_{tc_m}.otplan"
        export_graph_to_otplan(
            g_a, p_a,
            Tensor(B, S_cur, QH * Dh), Tensor(B, S_cur, KVH * Dh), Tensor(B, S_cur, KVH * Dh),
            Tensor(B, S_cur, QH * Dh), Tensor(B, KVH, S_past, Dh), Tensor(B, KVH, S_past, Dh),
        )
        for dev in ("cpu", "cuda"):
            with OTPlanSession(p_a, device=dev) as sess:
                y_t, nk_t, nv_t = sess.run_dynamic(q_3d, k_3d, v_3d, g_3d, pk_4d, pv_4d)
                assert np.max(np.abs(y_t.data - ref_a)) < tol
                assert _sqnr_db(ref_a, y_t.data) >= min_sqnr
                assert np.max(np.abs(nk_t.data - ref_nk)) < 1e-6
                assert np.max(np.abs(nv_t.data - ref_nv)) < 1e-6

    ref_b, _, _ = _numpy_reference_nsa(
        q_3d, k_3d, v_3d,
        q_heads=QH, kv_heads=KVH, past_k=pk_4d, past_v=pv_4d, attn_gate=g_3d, branch_gates=bg_4d,
        block_size=32, top_k_blocks=2, init_blocks=1, local_window_tokens=48,
        gate_mode="sigmoid",
    )
    for tc_m, tol in (("fp32", 1e-4), ("fp16_tc", 4e-3), ("bf16_tc", 2.5e-2)):
        op_b = NSABlockSparseAttention(
            ["q", "k", "v", "g", "pk", "pv", "bg"],
            ["y"],
            q_num_heads=QH, kv_num_heads=KVH,
            block_size=32, top_k_blocks=2, init_blocks=1, local_window_tokens=48,
            gate_mode="sigmoid", tc_mode=tc_m,
        )
        g_b = Graph([op_b], input_name=["q", "k", "v", "g", "pk", "pv", "bg"], output_name=["y"])
        p_b = tmp_path / f"nsa_mode_b_{tc_m}.otplan"
        export_graph_to_otplan(
            g_b, p_b,
            Tensor(B, S_cur, QH * Dh), Tensor(B, S_cur, KVH * Dh), Tensor(B, S_cur, KVH * Dh),
            Tensor(B, S_cur, QH * Dh), Tensor(B, KVH, S_past, Dh), Tensor(B, KVH, S_past, Dh),
            Tensor(B, S_cur, QH, 3),
        )
        y_cpu = None
        for dev in ("cpu", "cuda"):
            with OTPlanSession(p_b, device=dev) as sess:
                y_out = sess.run_dynamic(q_3d, k_3d, v_3d, g_3d, pk_4d, pv_4d, bg_4d).data
                assert np.max(np.abs(y_out - ref_b)) < tol
                if dev == "cpu":
                    y_cpu = y_out.copy()
                else:
                    assert np.max(np.abs(y_out - y_cpu)) < 1e-4


def test_nsa_dense_limit_equivalence_with_flash_attention():
    rng = np.random.default_rng(20261221)
    B, QH, KVH, S, Dh = 2, 8, 2, 96, 32
    q_4d = (rng.standard_normal((B, QH, S, Dh)) * 0.3).astype(np.float32)
    k_4d = (rng.standard_normal((B, KVH, S, Dh)) * 0.3).astype(np.float32)
    v_4d = (rng.standard_normal((B, KVH, S, Dh)) * 0.3).astype(np.float32)

    fa = FlashAttention(["q", "k", "v"], ["y"], q_num_heads=QH, kv_num_heads=KVH, is_causal=1)
    nsa = NSABlockSparseAttention(
        ["q", "k", "v"], ["y"], q_num_heads=QH, kv_num_heads=KVH, is_causal=1,
        block_size=32, top_k_blocks=4, init_blocks=1, local_window_tokens=64, tc_mode="fp32",
    )
    qt, kt, vt = Tensor(*q_4d.shape, data=q_4d), Tensor(*k_4d.shape, data=k_4d), Tensor(*v_4d.shape, data=v_4d)
    y_fa = fa.forward(qt, kt, vt)["tensor"].data
    y_nsa = nsa.forward(qt, kt, vt)["tensor"].data
    assert np.max(np.abs(y_fa - y_nsa)) < 1e-5


def test_paged_nsa_summary_routing_cow_fork_needle_retrieval_and_batch_engine(tmp_path: Path):
    rng = np.random.default_rng(20261222)
    QH, KVH, Bk, Dh = 8, 2, 64, 64
    T = 2048
    pool = PagedKVCachePool(num_blocks=80, kv_num_heads=KVH, block_size=Bk, head_dim=Dh, dtype="float16")
    sid = pool.allocate_sequence()

    k_all = (rng.standard_normal((KVH, T, Dh)) * 0.25).astype(np.float32)
    v_all = (rng.standard_normal((KVH, T, Dh)) * 0.25).astype(np.float32)
    needle_dir = rng.standard_normal((KVH, Dh)).astype(np.float32)
    needle_dir /= np.linalg.norm(needle_dir, axis=-1, keepdims=True) + 1e-6
    rms_s = float(np.sqrt(float(Dh))) * 1.3
    needle_blk = 17
    ns0, ns1 = needle_blk * Bk, needle_blk * Bk + 8
    for kh in range(KVH):
        k_all[kh, ns0:ns1, :] = needle_dir[kh] * rms_s
        v_all[kh, ns0:ns1, :] = needle_dir[kh] * 3.0

    T_part = T - 48
    pool.append_tokens_kv(sid, list(range(T_part)), k_all[:, :T_part, :], v_all[:, :T_part, :])
    sid_fork = pool.fork_sequence(sid)
    tail_k = (rng.standard_normal((KVH, 8, Dh)) * 0.2).astype(np.float32)
    tail_v = (rng.standard_normal((KVH, 8, Dh)) * 0.2).astype(np.float32)
    pool.append_tokens_kv(sid_fork, list(range(90000, 90008)), tail_k, tail_v)
    assert pool.cow_forks >= 1
    fork_blk = pool._seq_tables[sid_fork][-1]
    exp_fork_ks = np.mean(pool.key_pool[fork_blk, :, :24, :].astype(np.float32), axis=1).astype(np.float16)
    assert np.max(np.abs(pool.key_summary_pool[fork_blk].astype(np.float32) - exp_fork_ks.astype(np.float32))) < 2e-3
    pool.free_sequence(sid_fork)

    pool.append_tokens_kv(sid, list(range(T_part, T)), k_all[:, T_part:, :], v_all[:, T_part:, :])

    for lb, pblk in enumerate(pool._seq_tables[sid]):
        expected_ks = np.mean(pool.key_pool[pblk].astype(np.float32), axis=1).astype(np.float16)
        assert np.max(np.abs(pool.key_summary_pool[pblk].astype(np.float32) - expected_ks.astype(np.float32))) < 2e-3

    sid2 = pool.allocate_sequence()
    matched = pool.match_shared_prefix(sid2, list(range(T - 20)) + [99999] * 20)
    assert matched == (T - Bk)
    pool.free_sequence(sid2)

    kc_t, vc_t, bt_t, cl_t, ks_t, vs_t = pool.build_batch_tables_with_summaries([sid])
    grp = QH // KVH
    for sq_len in (1, 4):
        q_dec = np.zeros((1, sq_len, QH, Dh), dtype=np.float32)
        for kh in range(KVH):
            for j in range(grp):
                q_dec[0, :, kh * grp + j, :] = needle_dir[kh] * rms_s
        q_3d = q_dec.reshape(1, sq_len, QH * Dh)
        g_3d = (rng.standard_normal((1, sq_len, QH * Dh)) * 0.4).astype(np.float32)

        dense_pa = PagedAttention(["q", "kc", "vc", "bt", "cl"], ["y"], q_num_heads=QH, kv_num_heads=KVH, is_causal=1)
        y_dense_raw = dense_pa.forward(Tensor(1, sq_len, QH * Dh, data=q_3d), kc_t, vc_t, bt_t, cl_t)["tensor"].data
        y_dense = y_dense_raw * (g_3d / (1.0 + np.exp(-g_3d)))

        g_pnsa = Graph(
            [
                PagedNSAAttention(
                    ["q", "kc", "vc", "bt", "cl", "ks", "vs", "g"],
                    ["y"],
                    q_num_heads=QH, kv_num_heads=KVH, is_causal=1,
                    top_k_blocks=4, init_blocks=1, local_window_tokens=128,
                    gate_mode="swish", tc_mode="fp16_tc",
                )
            ],
            input_name=["q", "kc", "vc", "bt", "cl", "ks", "vs", "g"],
            output_name=["y"],
        )
        p_plan = tmp_path / f"paged_nsa_sq{sq_len}.otplan"
        export_graph_to_otplan(
            g_pnsa, p_plan,
            Tensor(1, sq_len, QH * Dh),
            Tensor(*kc_t.size, dtype="float16"),
            Tensor(*vc_t.size, dtype="float16"),
            Tensor(*bt_t.size, dtype="int32"),
            Tensor(*cl_t.size, dtype="int32"),
            Tensor(*ks_t.size, dtype="float16"),
            Tensor(*vs_t.size, dtype="float16"),
            Tensor(1, sq_len, QH * Dh),
        )
        for dev in ("cpu", "cuda"):
            with OTPlanSession(p_plan, device=dev) as sess:
                y_nsa = sess.run_dynamic(q_3d, kc_t.data, vc_t.data, bt_t.data, cl_t.data, ks_t.data, vs_t.data, g_3d).data
                cos = float(np.sum(y_dense * y_nsa) / (np.linalg.norm(y_dense) * np.linalg.norm(y_nsa)))
                assert cos > 0.9999
                assert _sqnr_db(y_dense, y_nsa) > 65.0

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

    eng_dense = ContinuousBatchEngine(w_cb, cfg_cb, num_kv_blocks=64, block_size=16, quantize_weights=False, attn_mode="full")
    eng_nsa = ContinuousBatchEngine(
        w_cb, cfg_cb, num_kv_blocks=64, block_size=16, quantize_weights=False,
        attn_mode="nsa_block_sparse", nsa_top_k_blocks=4, nsa_init_blocks=2, nsa_window_tokens=64, nsa_tc_mode="fp32",
    )
    p1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
    p2 = list(p1[:16]) + [21, 22, 23]
    eng_dense.add_request("r1", p1, max_new_tokens=5)
    eng_dense.add_request("r2", p2, max_new_tokens=5)
    eng_nsa.add_request("r1", p1, max_new_tokens=5)
    eng_nsa.add_request("r2", p2, max_new_tokens=5)
    out_d = eng_dense.run_until_complete()
    out_n = eng_nsa.run_until_complete()
    assert out_n["r1"].generated_ids == out_d["r1"].generated_ids
    assert out_n["r2"].generated_ids == out_d["r2"].generated_ids
    assert out_n["r2"].cached_prefix_tokens == 16


def test_nsa_8k_kv_dram_telemetry_and_c99_cpp20_sdk_surface(tmp_path: Path, _phase20_isolated_cuda_sim: Path):
    QH, KVH, Bk, Dh = 16, 4, 64, 128
    L = 8192
    num_pages = L // Bk
    pool = PagedKVCachePool(num_blocks=num_pages + 2, kv_num_heads=KVH, block_size=Bk, head_dim=Dh, dtype="float16")
    sid = pool.allocate_sequence()
    rng = np.random.default_rng(20261223)
    pool.append_tokens_kv(
        sid,
        list(range(L)),
        (rng.standard_normal((KVH, L, Dh)) * 0.2).astype(np.float32),
        (rng.standard_normal((KVH, L, Dh)) * 0.2).astype(np.float32),
    )
    kc_t, vc_t, bt_t, cl_t, ks_t, vs_t = pool.build_batch_tables_with_summaries([sid])

    g_pag = Graph(
        [
            PagedNSAAttention(
                ["q", "kc", "vc", "bt", "cl", "ks", "vs"],
                ["y"],
                q_num_heads=QH, kv_num_heads=KVH, is_causal=1,
                top_k_blocks=4, init_blocks=1, local_window_tokens=128,
                tc_mode="auto",
            )
        ],
        input_name=["q", "kc", "vc", "bt", "cl", "ks", "vs"],
        output_name=["y"],
    )
    plan_p = tmp_path / "paged_8k_tel.otplan"
    export_graph_to_otplan(
        g_pag, plan_p,
        Tensor(1, 1, QH * Dh),
        Tensor(*kc_t.size, dtype="float16"),
        Tensor(*vc_t.size, dtype="float16"),
        Tensor(*bt_t.size, dtype="int32"),
        Tensor(*cl_t.size, dtype="int32"),
        Tensor(*ks_t.size, dtype="float16"),
        Tensor(*vs_t.size, dtype="float16"),
    )
    q_one = (rng.standard_normal((1, 1, QH * Dh)) * 0.2).astype(np.float32)

    of.cuda_nsa_reset_stats()
    of.cuda_nsa_set_policy("bf16_tc", block_size=64, top_k_blocks=4, window_tokens=-1)
    with OTPlanSession(plan_p, device="cuda") as sess:
        _ = sess.run_dynamic(q_one, kc_t.data, vc_t.data, bt_t.data, cl_t.data, ks_t.data, vs_t.data)
    st = of.cuda_nsa_stats()
    assert st["available"] is True
    assert st["paged_decode_calls"] == 1
    assert st["bf16_tc_calls"] == 1
    assert st["total_candidate_blocks"] == 128 * KVH
    assert st["selected_active_blocks"] == 7 * KVH
    assert st["skipped_kv_blocks"] == 121 * KVH
    assert st["mma_16x16x16_tiles"] > 0
    assert st["kv_read_reduction_ratio"] == 16.0
    assert st["kv_bytes_saved"] == 15 * st["kv_bytes_actual_read"]
    of.cuda_nsa_set_policy("auto", block_size=64, top_k_blocks=4, window_tokens=-1)

    g_mini = Graph(
        [
            NSABlockSparseAttention(
                ["q", "k", "v"], ["y"], q_num_heads=4, kv_num_heads=2,
                block_size=16, top_k_blocks=2, init_blocks=1, local_window_tokens=16, tc_mode="auto",
            )
        ],
        input_name=["q", "k", "v"],
        output_name=["y"],
    )
    mini_plan = tmp_path / "mini_sdk_nsa.otplan"
    export_graph_to_otplan(
        g_mini, mini_plan,
        Tensor(1, 64, 64), Tensor(1, 64, 32), Tensor(1, 64, 32),
    )

    cpp_src = tmp_path / "test_p20_sdk.cpp"
    cpp_bin = tmp_path / "test_p20_sdk_bin"
    cpp_src.write_text(
        """#include <cassert>
#include <vector>
#include "orinflow/orinflow.h"
#include "orinflow/orinflow.hpp"

int main(int argc, char** argv) {
    assert(argc == 3);
    const char* so_path = argv[1];
    const char* plan_path = argv[2];

    of_runtime_t rt{};
    assert(of_runtime_open(&rt, so_path) == OF_OK);
    of_runtime_nsa_reset_stats(&rt);
    assert(of_runtime_nsa_set_policy(&rt, OF_NSA_TC_MODE_FP16_TC, 16, 2, 16) == OF_OK);
    of_session_t c_sess{};
    assert(of_session_create(&rt, plan_path, &c_sess) == OF_OK);

    std::vector<float> q(64 * 64, 0.2f), k(64 * 32, 0.2f), v(64 * 32, 0.3f), y(64 * 64, 0.0f);
    const void* ins[3] = {q.data(), k.data(), v.data()};
    void* outs[1] = {y.data()};
    assert(of_session_run(&c_sess, ins, outs) == OF_OK);

    of_nsa_stats_t c_st{};
    assert(of_runtime_nsa_get_stats(&rt, &c_st) == OF_OK);
    assert(c_st.prefill_calls == 1);
    assert(c_st.fp16_tc_calls == 1);
    assert(c_st.mma_16x16x16_tiles > 0);
    assert(c_st.last_block_size == 16);
    of_session_destroy(&c_sess);
    of_runtime_close(&rt);

    orinflow::Session sess(plan_path, so_path);
    sess.reset_nsa_stats();
    assert(sess.set_nsa_policy(OF_NSA_TC_MODE_BF16_TC, 16, 2, 16));
    sess.run(std::span<const void* const>(ins, 3), std::span<void* const>(outs, 1));
    orinflow::NsaTelemetryStats cpp_st = sess.nsa_stats();
    assert(cpp_st.available);
    assert(cpp_st.prefill_calls == 1);
    assert(cpp_st.bf16_tc_calls == 1);
    assert(cpp_st.mma_16x16x16_tiles > 0);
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
        [str(cpp_bin), str(_phase20_isolated_cuda_sim), str(mini_plan)],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
    )


def test_qwen3_8_hybrid_wy_gdn_plus_nsa_1_4_gated_attention_and_lossless_mtp(tmp_path: Path):
    ckpt_dir = tmp_path / "qwen38_hybrid_nsa_ckpt"
    of.build_synthetic_qwen3_8_hybrid_checkpoint(
        ckpt_dir,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        vocab_size=112,
        mtp_mode="aligned",
        mtp_layer_type="full_attention",
        output_gate_type="swish",
    )

    bundle_dense = of.export_qwen_hybrid_and_mtp_bundle(
        ckpt_dir,
        tmp_path / "bundle_dense",
        bits=4,
        max_seq_len=256,
        gdn_chunk_size=64,
        gdn_tc_mode="wy_fp16_tc",
        attn_mode="full",
    )
    bundle_nsa = of.export_qwen_hybrid_and_mtp_bundle(
        ckpt_dir,
        tmp_path / "bundle_nsa",
        bits=4,
        max_seq_len=256,
        gdn_chunk_size=64,
        gdn_tc_mode="wy_fp16_tc",
        attn_mode="nsa_block_sparse",
        nsa_block_size=16,
        nsa_top_k_blocks=2,
        nsa_init_blocks=1,
        nsa_window_tokens=32,
        nsa_tc_mode="fp16_tc",
    )
    assert bundle_nsa["backbone"]["gated_deltanet_layers"] == 3
    assert bundle_nsa["backbone"]["nsa_attention_layers"] == 1
    assert bundle_nsa["backbone"]["attn_mode"] == "nsa_block_sparse"
    assert bundle_nsa["mtp"]["nsa_attention_layers"] == 1
    assert bundle_nsa["backbone"]["otplan"]["num_steps"] == bundle_dense["backbone"]["otplan"]["num_steps"] - 2

    prompt = [int((i * 5 + 3) % 100) + 4 for i in range(160)]
    of.cuda_gdn_wy_reset_stats()
    of.cuda_nsa_reset_stats()
    with of.QwenHybridMTPSession(bundle_nsa["backbone_path"], bundle_nsa["mtp_path"], device="cuda") as sess:
        ar_ids, ar_st = sess.generate(prompt, 10, use_mtp=False)
        gdn_st = of.cuda_gdn_wy_stats()
        nsa_st = of.cuda_nsa_stats()
        assert gdn_st["wy_fp16_tc_calls"] >= 3
        assert gdn_st["mma_16x16x16_tiles"] > 0
        assert nsa_st["prefill_calls"] >= 1
        assert nsa_st["fp16_tc_calls"] >= 1
        assert nsa_st["mma_16x16x16_tiles"] > 0
        assert nsa_st["skipped_kv_blocks"] > 0

        mtp_ids, mtp_st = sess.generate(prompt, 10, use_mtp=True, spec_k=2)
        assert mtp_ids == ar_ids
        assert mtp_st["backbone_forward_passes"] <= ar_st["backbone_forward_passes"]

    with SafeTensorsArchive(ckpt_dir) as arch:
        tensors_3br = {k: arch.get_float32(k).copy() for k in arch.keys()}
    rng = np.random.default_rng(20261224)
    tensors_3br["model.language_model.layers.3.self_attn.nsa_branch_gate.weight"] = (rng.standard_normal((12, 64)) * 0.1).astype(np.float32)
    ckpt_3br = tmp_path / "qwen4_3br_ckpt"
    ckpt_3br.mkdir(parents=True, exist_ok=True)
    (ckpt_3br / "config.json").write_text((ckpt_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    save_safetensors_file(ckpt_3br / "model.safetensors", tensors_3br)

    plan_3br = tmp_path / "qwen4_3br.otplan"
    meta_3br = of.convert_hf(
        ckpt_3br,
        plan_3br,
        bits=4,
        max_seq_len=128,
        stateful_kv=True,
        attn_mode="nsa_block_sparse",
        nsa_block_size=32,
        nsa_top_k_blocks=2,
        nsa_window_tokens=32,
        nsa_tc_mode="fp16_tc",
    )
    assert meta_3br["nsa_attention_layers"] == 1
    with OTPlanSession(plan_3br, device="cuda") as s3:
        toks_in = np.asarray([prompt[:96]], dtype=np.int64)
        out_logits = s3.run_dynamic(toks_in).data
        assert out_logits.shape == (1, 96, 112)
        assert np.all(np.isfinite(out_logits))


def test_nsa_long_context_benchmark_api_and_cli(tmp_path: Path):
    report = of.benchmark_nsa_block_sparse_attention(
        seq_lens=(512, 1024, 2048),
        modes=("dense_full", "nsa_fp16_tc", "nsa_bf16_tc", "nsa_fp32"),
        block_size=64,
        top_k_blocks=4,
        init_blocks=1,
        local_window_tokens=128,
        q_num_heads=8,
        kv_num_heads=2,
        head_dim=128,
        device="cuda",
        orin_profile="agx_orin_64gb",
        warmup=0,
        repeat=1,
    )
    assert report["device"] == "cuda"
    assert report["orin_hardware_profile"]["sm_arch"] == "sm_87"
    pre_map = {(r["seq_len"], r["mode"]): r for r in report["prefill_results"]}
    pag_map = {(r["seq_len"], r["mode"]): r for r in report["paged_decode_results"]}

    r_pre_2k = pre_map[(2048, "nsa_fp16_tc")]
    assert r_pre_2k["speedup_vs_dense"] > 1.8
    assert r_pre_2k["kv_read_reduction_vs_dense"] > 2.0
    assert r_pre_2k["needle_tail_cosine_sim"] > 0.999
    assert r_pre_2k["needle_tail_sqnr_db"] >= 55.0
    assert r_pre_2k["mma_16x16x16_tiles"] > 0
    assert r_pre_2k["orin_roofline_speedup_vs_dense"] > 1.8

    r_pag_2k = pag_map[(2048, "nsa_fp16_tc")]
    assert r_pag_2k["speedup_vs_dense"] > 1.8
    assert r_pag_2k["kv_read_reduction_vs_dense"] > 4.0
    assert r_pag_2k["active_pages_per_head"] == 7
    assert r_pag_2k["candidate_pages_per_head"] == 32
    assert r_pag_2k["needle_cosine_sim"] > 0.999
    assert r_pag_2k["orin_roofline_speedup_vs_dense"] > 4.0

    out_json = tmp_path / "nsa_cli_bench.json"
    subprocess.run(
        [
            "python3",
            str(REPO_ROOT / "tools/nsa_sparse_attn_bench.py"),
            "--seq-lens", "512,1024",
            "--modes", "dense_full,nsa_fp16_tc",
            "--q-heads", "8",
            "--kv-heads", "2",
            "--head-dim", "64",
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
    assert len(cli_rep["prefill_results"]) == 4
    assert len(cli_rep["paged_decode_results"]) == 4
