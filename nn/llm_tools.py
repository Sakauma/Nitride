from dataclasses import dataclass, field
import math
import time
from typing import Callable
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

import nn
from nn import CTensor, DTYPE_TO_NUMPY, Graph, Ops, Tensor
from nn.llm_ops import LogitsSampler, MatMulNBits


ORIN_BANDWIDTH_PRESETS_GBPS = {
    "orin_nano_8gb": 68.0,
    "orin_nx_16gb": 102.4,
    "agx_orin_64gb": 204.8,
    "x86_ddr5_dual": 89.6,
}

ORIN_FP16_TFLOPS_PRESETS = {
    "orin_nano_8gb": 20.0,
    "orin_nx_16gb": 39.0,
    "agx_orin_64gb": 85.0,
    "x86_ddr5_dual": 4.0,
}


def pack_weights_nbits(
    weight_kn: np.ndarray,
    *,
    block_size: int = 32,
    bits: int = 4,
    symmetric: bool = True,
    scale_dtype: str = "float32",
    clip_ratio: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    w = np.asarray(weight_kn, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"pack_weights_nbits expects 2D [K, N] weight, got {w.shape}")
    if bits not in (4, 8) or block_size <= 0 or (block_size % 2 != 0 and bits == 4):
        raise ValueError(f"Invalid block_size={block_size}, bits={bits}")
    k_dim, n_dim = w.shape
    w_nk = np.ascontiguousarray(w.T)
    n_blocks = (k_dim + block_size - 1) // block_size
    pad_k = n_blocks * block_size - k_dim
    if pad_k > 0:
        w_padded = np.pad(w_nk, ((0, 0), (0, pad_k)), mode="constant", constant_values=0.0)
    else:
        w_padded = w_nk
    blocks = w_padded.reshape(n_dim, n_blocks, block_size)
    qmax = (1 << bits) - 1
    mid = 8.0 if bits == 4 else 128.0

    if symmetric:
        amax = np.max(np.abs(blocks), axis=-1) * float(clip_ratio)
        denom = 7.0 if bits == 4 else 127.0
        scales = np.where(amax > 0.0, amax / denom, 1.0).astype(np.float32)
        q_vals = np.clip(np.round(blocks / scales[:, :, None] + mid), 0, qmax).astype(np.uint8)
        zp_packed = None
    else:
        w_min = np.min(blocks, axis=-1)
        w_max = np.max(blocks, axis=-1)
        span = w_max - w_min
        scales = np.where(span > 1e-12, span / float(qmax), 1.0).astype(np.float32)
        zp_raw = np.clip(np.round(-w_min / scales), 0, qmax).astype(np.uint8)
        q_vals = np.clip(np.round(blocks / scales[:, :, None] + zp_raw[:, :, None].astype(np.float32)), 0, qmax).astype(np.uint8)
        if bits == 4:
            zp_cols = (n_blocks + 1) // 2
            if n_blocks % 2 != 0:
                zp_pad = np.pad(zp_raw, ((0, 0), (0, 1)), mode="constant", constant_values=8)
            else:
                zp_pad = zp_raw
            zp_pairs = zp_pad.reshape(n_dim, zp_cols, 2)
            zp_packed = np.ascontiguousarray((zp_pairs[:, :, 0] & 0x0F) | ((zp_pairs[:, :, 1] & 0x0F) << 4), dtype=np.uint8)
        else:
            zp_packed = np.ascontiguousarray(zp_raw, dtype=np.uint8)

    if bits == 4:
        blob_size = block_size // 2
        pairs = q_vals.reshape(n_dim, n_blocks, blob_size, 2)
        b_quant = np.ascontiguousarray((pairs[:, :, :, 0] & 0x0F) | ((pairs[:, :, :, 1] & 0x0F) << 4), dtype=np.uint8)
    else:
        b_quant = np.ascontiguousarray(q_vals, dtype=np.uint8)

    sc_np_dt = DTYPE_TO_NUMPY.get(scale_dtype, np.float32)
    scales_out = np.ascontiguousarray(scales.astype(sc_np_dt))
    return b_quant, scales_out, zp_packed


def pack_weights_q4_k(
    weight_kn: np.ndarray,
    *,
    refine_iters: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    w = np.asarray(weight_kn, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"pack_weights_q4_k expects 2D [K, N] weight, got {w.shape}")
    k_dim, n_dim = w.shape
    w_nk = np.ascontiguousarray(w.T)
    n_sup = (k_dim + 255) // 256
    pad_k = n_sup * 256 - k_dim
    if pad_k > 0:
        w_pad = np.pad(w_nk, ((0, 0), (0, pad_k)), mode="constant", constant_values=0.0)
    else:
        w_pad = w_nk

    subs = w_pad.reshape(n_dim, n_sup, 8, 32)
    lo = np.minimum(0.0, np.min(subs, axis=-1))
    hi = np.maximum(0.0, np.max(subs, axis=-1))
    s_raw = (hi - lo) / 15.0
    m_raw = -lo

    for _ in range(max(0, int(refine_iters))):
        safe_s = np.where(s_raw > 1e-16, s_raw, 1.0)
        q_tmp = np.where(
            s_raw[:, :, :, None] > 1e-16,
            np.clip(np.round((subs + m_raw[:, :, :, None]) / safe_s[:, :, :, None]), 0.0, 15.0),
            0.0,
        )
        sum_q = np.sum(q_tmp, axis=-1)
        sum_q2 = np.sum(q_tmp * q_tmp, axis=-1)
        sum_w = np.sum(subs, axis=-1)
        sum_qw = np.sum(q_tmp * subs, axis=-1)
        det = 32.0 * sum_q2 - sum_q * sum_q
        valid_det = det > 1e-6
        s_ls = np.where(valid_det, (32.0 * sum_qw - sum_q * sum_w) / np.where(valid_det, det, 1.0), s_raw)
        m_ls = np.where(valid_det, (s_ls * sum_q - sum_w) / 32.0, m_raw)
        use_ls = valid_det & (s_ls >= 0.0) & (m_ls >= 0.0)
        s_raw = np.where(use_ls, s_ls, s_raw)
        m_raw = np.where(use_ls, m_ls, m_raw)

    max_s = np.max(s_raw, axis=-1)
    max_m = np.max(m_raw, axis=-1)
    d_f16 = (max_s / 63.0).astype(np.float16)
    dmin_f16 = (max_m / 63.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    dmin_f32 = dmin_f16.astype(np.float32)

    sc_q = np.where(
        d_f32[:, :, None] > 0.0,
        np.clip(np.round(s_raw / np.where(d_f32[:, :, None] > 0.0, d_f32[:, :, None], 1.0)), 0, 63),
        0,
    ).astype(np.uint8)
    min_q = np.where(
        dmin_f32[:, :, None] > 0.0,
        np.clip(np.round(m_raw / np.where(dmin_f32[:, :, None] > 0.0, dmin_f32[:, :, None], 1.0)), 0, 63),
        0,
    ).astype(np.uint8)

    eff_sc = d_f32[:, :, None] * sc_q.astype(np.float32)
    eff_min = dmin_f32[:, :, None] * min_q.astype(np.float32)
    q_vals = np.where(
        eff_sc[:, :, :, None] > 1e-16,
        np.clip(np.round((subs + eff_min[:, :, :, None]) / np.where(eff_sc[:, :, :, None] > 1e-16, eff_sc[:, :, :, None], 1.0)), 0, 15),
        0,
    ).astype(np.uint8)

    pairs = q_vals.reshape(n_dim, n_sup, 128, 2)
    b_quant = np.ascontiguousarray((pairs[:, :, :, 0] & 0x0F) | ((pairs[:, :, :, 1] & 0x0F) << 4), dtype=np.uint8)

    meta = np.zeros((n_dim, n_sup, 16), dtype=np.uint8)
    meta[:, :, 0:2] = d_f16.view(np.uint8).reshape(n_dim, n_sup, 2)
    meta[:, :, 2:4] = dmin_f16.view(np.uint8).reshape(n_dim, n_sup, 2)
    for j in range(4):
        meta[:, :, 4 + j] = (sc_q[:, :, j] & 63) | ((sc_q[:, :, j + 4] >> 4) << 6)
        meta[:, :, 8 + j] = (min_q[:, :, j] & 63) | ((min_q[:, :, j + 4] >> 4) << 6)
        meta[:, :, 12 + j] = (sc_q[:, :, j + 4] & 0x0F) | ((min_q[:, :, j + 4] & 0x0F) << 4)

    return b_quant, np.ascontiguousarray(meta)


def dequantize_weights_q4_k(
    b_quant: np.ndarray,
    super_meta: np.ndarray,
    *,
    K: int,
    N: int,
) -> np.ndarray:
    n_sup = (K + 255) // 256
    q_raw = np.ascontiguousarray(np.asarray(b_quant, dtype=np.uint8)).reshape(N, n_sup, 128)
    meta = np.ascontiguousarray(np.asarray(super_meta, dtype=np.uint8)).reshape(N, n_sup, 16)

    low = (q_raw & 0x0F).astype(np.float32)
    high = ((q_raw >> 4) & 0x0F).astype(np.float32)
    q_unp = np.stack([low, high], axis=-1).reshape(N, n_sup, 8, 32)

    d = np.ascontiguousarray(meta[:, :, 0:2]).view(np.float16).reshape(N, n_sup).astype(np.float32)
    dmin = np.ascontiguousarray(meta[:, :, 2:4]).view(np.float16).reshape(N, n_sup).astype(np.float32)
    sm = meta[:, :, 4:16]

    sc_q = np.zeros((N, n_sup, 8), dtype=np.float32)
    min_q = np.zeros((N, n_sup, 8), dtype=np.float32)
    for j in range(4):
        sc_q[:, :, j] = (sm[:, :, j] & 63).astype(np.float32)
        min_q[:, :, j] = (sm[:, :, j + 4] & 63).astype(np.float32)
        sc_q[:, :, j + 4] = ((sm[:, :, j + 8] & 0x0F) | ((sm[:, :, j] >> 6) << 4)).astype(np.float32)
        min_q[:, :, j + 4] = ((sm[:, :, j + 8] >> 4) | ((sm[:, :, j + 4] >> 6) << 4)).astype(np.float32)

    eff_sc = d[:, :, None] * sc_q
    eff_min = dmin[:, :, None] * min_q
    deq_nk = (q_unp * eff_sc[:, :, :, None] - eff_min[:, :, :, None]).reshape(N, n_sup * 256)[:, :K]
    return np.ascontiguousarray(deq_nk.T, dtype=np.float32)


KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.int8,
)


def pack_weights_iq4_nl(
    weight_kn: np.ndarray,
    *,
    refine_iters: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    w = np.asarray(weight_kn, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"pack_weights_iq4_nl expects 2D [K, N] weight, got {w.shape}")
    k_dim, n_dim = w.shape
    w_nk = np.ascontiguousarray(w.T)
    n_blk = (k_dim + 31) // 32
    pad_k = n_blk * 32 - k_dim
    w_pad = np.pad(w_nk, ((0, 0), (0, pad_k)), mode="constant", constant_values=0.0) if pad_k > 0 else w_nk
    blks = w_pad.reshape(n_dim, n_blk, 32)
    lut = KVALUES_IQ4NL.astype(np.float32)

    amax_neg = np.max(np.maximum(0.0, -blks), axis=-1) / 127.0
    amax_pos = np.max(np.maximum(0.0, blks), axis=-1) / 113.0
    d_cur = np.maximum(amax_neg, amax_pos)

    for _ in range(max(1, int(refine_iters))):
        safe_d = np.where(d_cur[:, :, None] > 1e-16, d_cur[:, :, None], 1.0)
        scaled = blks / safe_d
        idx = np.argmin(np.abs(scaled[:, :, :, None] - lut[None, None, None, :]), axis=-1)
        kv = lut[idx]
        denom = np.sum(kv * kv, axis=-1)
        numer = np.sum(kv * blks, axis=-1)
        d_ls = np.where(denom > 1e-8, numer / np.where(denom > 1e-8, denom, 1.0), d_cur)
        d_cur = np.where((d_cur > 1e-16) & (d_ls > 0.0), d_ls, d_cur)

    d_f16 = d_cur.astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    safe_d = np.where(d_f32[:, :, None] > 1e-16, d_f32[:, :, None], 1.0)
    idx = np.where(
        d_f32[:, :, :, None] > 1e-16 if d_f32.ndim == 3 else (d_f32[:, :, None, None] > 1e-16),
        np.abs((blks / safe_d)[:, :, :, None] - lut[None, None, None, :]),
        np.abs(lut[None, None, None, :]),
    )
    q_idx = np.argmin(idx, axis=-1).astype(np.uint8)
    q_idx = np.where(d_f32[:, :, None] > 1e-16, q_idx, np.uint8(8))
    lo = q_idx[:, :, :16] & 0x0F
    hi = (q_idx[:, :, 16:] & 0x0F) << 4
    b_quant = np.ascontiguousarray(lo | hi, dtype=np.uint8)
    meta = np.ascontiguousarray(d_f16.view(np.uint8).reshape(n_dim, n_blk, 2))
    return b_quant, meta


def dequantize_weights_iq4_nl(
    b_quant: np.ndarray,
    scales_u8: np.ndarray,
    *,
    K: int,
    N: int,
) -> np.ndarray:
    n_blk = (K + 31) // 32
    qb = np.ascontiguousarray(np.asarray(b_quant, dtype=np.uint8)).reshape(N, n_blk, 16)
    sb = np.ascontiguousarray(np.asarray(scales_u8, dtype=np.uint8)).reshape(N, n_blk, 2)
    d = sb.view(np.float16).reshape(N, n_blk).astype(np.float32)
    lut = KVALUES_IQ4NL.astype(np.float32)
    v_lo = lut[qb & 0x0F]
    v_hi = lut[(qb >> 4) & 0x0F]
    vals = np.concatenate([v_lo, v_hi], axis=-1) * d[:, :, None]
    deq_nk = vals.reshape(N, n_blk * 32)[:, :K]
    return np.ascontiguousarray(deq_nk.T, dtype=np.float32)


def pack_weights_q3_k(
    weight_kn: np.ndarray,
    *,
    refine_iters: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    w = np.asarray(weight_kn, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"pack_weights_q3_k expects 2D [K, N] weight, got {w.shape}")
    k_dim, n_dim = w.shape
    w_nk = np.ascontiguousarray(w.T)
    n_sup = (k_dim + 255) // 256
    pad_k = n_sup * 256 - k_dim
    w_pad = np.pad(w_nk, ((0, 0), (0, pad_k)), mode="constant", constant_values=0.0) if pad_k > 0 else w_nk
    subs = w_pad.reshape(n_dim, n_sup, 16, 16)

    idx_max = np.argmax(np.abs(subs), axis=-1, keepdims=True)
    max_signed = np.take_along_axis(subs, idx_max, axis=-1).squeeze(-1)
    s_raw = max_signed / -4.0

    for _ in range(max(1, int(refine_iters))):
        safe_s = np.where(np.abs(s_raw) > 1e-16, s_raw, 1.0)
        q_c = np.where(
            np.abs(s_raw)[:, :, :, None] > 1e-16,
            np.clip(np.round(subs / safe_s[:, :, :, None]), -4.0, 3.0),
            0.0,
        )
        sum_q2 = np.sum(q_c * q_c, axis=-1)
        sum_qw = np.sum(q_c * subs, axis=-1)
        s_raw = np.where(sum_q2 > 1e-8, sum_qw / np.where(sum_q2 > 1e-8, sum_q2, 1.0), s_raw)

    max_abs_s = np.max(np.abs(s_raw), axis=-1)
    d_f16 = (max_abs_s / 31.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    safe_d = np.where(d_f32[:, :, None] > 1e-16, d_f32[:, :, None], 1.0)
    sc_i = np.where(
        d_f32[:, :, None] > 1e-16,
        np.clip(np.round(s_raw / safe_d), -32.0, 31.0),
        0.0,
    ).astype(np.int32)
    u_sc = (sc_i + 32).astype(np.uint8)
    eff_sc = d_f32[:, :, None] * sc_i.astype(np.float32)
    safe_eff = np.where(np.abs(eff_sc[:, :, :, None]) > 1e-16, eff_sc[:, :, :, None], 1.0)
    q_u = np.where(
        np.abs(eff_sc[:, :, :, None]) > 1e-16,
        np.clip(np.round(subs / safe_eff) + 4.0, 0.0, 7.0),
        4.0,
    ).astype(np.uint8)

    q_256 = q_u.reshape(n_dim, n_sup, 256)
    b_quant = np.zeros((n_dim, n_sup, 96), dtype=np.uint8)
    for hf in range(2):
        for grp in range(4):
            seg = q_256[:, :, hf * 128 + grp * 32 : hf * 128 + (grp + 1) * 32]
            b_quant[:, :, hf * 32 : (hf + 1) * 32] |= (seg & 3) << (grp * 2)
            b_quant[:, :, 64:96] |= ((seg >> 2) & 1) << (hf * 4 + grp)

    meta = np.zeros((n_dim, n_sup, 14), dtype=np.uint8)
    for j in range(4):
        meta[:, :, j] = (u_sc[:, :, j] & 0x0F) | ((u_sc[:, :, j + 8] & 0x0F) << 4)
        meta[:, :, 4 + j] = (u_sc[:, :, j + 4] & 0x0F) | ((u_sc[:, :, j + 12] & 0x0F) << 4)
        meta[:, :, 8 + j] = (
            ((u_sc[:, :, j] >> 4) & 3)
            | (((u_sc[:, :, j + 4] >> 4) & 3) << 2)
            | (((u_sc[:, :, j + 8] >> 4) & 3) << 4)
            | (((u_sc[:, :, j + 12] >> 4) & 3) << 6)
        )
    meta[:, :, 12:14] = d_f16.view(np.uint8).reshape(n_dim, n_sup, 2)
    return np.ascontiguousarray(b_quant), np.ascontiguousarray(meta)


def dequantize_weights_q3_k(
    b_quant: np.ndarray,
    super_meta: np.ndarray,
    *,
    K: int,
    N: int,
) -> np.ndarray:
    n_sup = (K + 255) // 256
    qb = np.ascontiguousarray(np.asarray(b_quant, dtype=np.uint8)).reshape(N, n_sup, 96)
    meta = np.ascontiguousarray(np.asarray(super_meta, dtype=np.uint8)).reshape(N, n_sup, 14)

    q_256 = np.zeros((N, n_sup, 256), dtype=np.float32)
    for hf in range(2):
        qs_h = qb[:, :, hf * 32 : (hf + 1) * 32]
        hm = qb[:, :, 64:96]
        for grp in range(4):
            low2 = (qs_h >> (grp * 2)) & 3
            hbit = (hm >> (hf * 4 + grp)) & 1
            q_256[:, :, hf * 128 + grp * 32 : hf * 128 + (grp + 1) * 32] = (low2 | (hbit << 2)).astype(np.float32) - 4.0

    sc_i = np.zeros((N, n_sup, 16), dtype=np.float32)
    for j in range(4):
        h = meta[:, :, 8 + j]
        sc_i[:, :, j] = ((meta[:, :, j] & 0x0F) | (((h >> 0) & 3) << 4)).astype(np.float32) - 32.0
        sc_i[:, :, j + 4] = ((meta[:, :, 4 + j] & 0x0F) | (((h >> 2) & 3) << 4)).astype(np.float32) - 32.0
        sc_i[:, :, j + 8] = (((meta[:, :, j] >> 4) & 0x0F) | (((h >> 4) & 3) << 4)).astype(np.float32) - 32.0
        sc_i[:, :, j + 12] = (((meta[:, :, 4 + j] >> 4) & 0x0F) | (((h >> 6) & 3) << 4)).astype(np.float32) - 32.0
    d = np.ascontiguousarray(meta[:, :, 12:14]).view(np.float16).reshape(N, n_sup).astype(np.float32)
    eff_sc = d[:, :, None] * sc_i
    deq_nk = (q_256.reshape(N, n_sup, 16, 16) * eff_sc[:, :, :, None]).reshape(N, n_sup * 256)[:, :K]
    return np.ascontiguousarray(deq_nk.T, dtype=np.float32)


def dequantize_weights_nbits(
    b_quant: np.ndarray,
    scales: np.ndarray,
    zero_points: np.ndarray | None = None,
    *,
    K: int,
    N: int,
    block_size: int = 32,
    bits: int = 4,
) -> np.ndarray:
    n_blocks = (K + block_size - 1) // block_size
    sc_raw = np.asarray(scales)
    if bits == 4 and zero_points is None and sc_raw.dtype == np.uint8:
        if block_size == 256 and sc_raw.size == N * n_blocks * 16:
            return dequantize_weights_q4_k(b_quant, sc_raw, K=K, N=N)
        if block_size == 256 and sc_raw.size == N * n_blocks * 14:
            return dequantize_weights_q3_k(b_quant, sc_raw, K=K, N=N)
        if block_size == 32 and sc_raw.size == N * n_blocks * 2:
            return dequantize_weights_iq4_nl(b_quant, sc_raw, K=K, N=N)
    blob_size = (block_size + 1) // 2 if bits == 4 else block_size
    q_raw = np.asarray(b_quant, dtype=np.uint8).reshape(N, n_blocks, blob_size)
    if bits == 4:
        low = (q_raw & 0x0F).astype(np.float32)
        high = ((q_raw >> 4) & 0x0F).astype(np.float32)
        unpacked = np.stack([low, high], axis=-1).reshape(N, n_blocks, blob_size * 2)[:, :, :block_size]
    else:
        unpacked = q_raw.astype(np.float32)

    sc = np.asarray(scales, dtype=np.float32).reshape(N, n_blocks)
    if zero_points is None:
        zp = np.full((N, n_blocks), 8.0 if bits == 4 else 128.0, dtype=np.float32)
    else:
        zp_arr = np.asarray(zero_points)
        packed_cols = (n_blocks + 1) // 2
        if bits == 4 and zp_arr.dtype == np.uint8 and zp_arr.size == N * packed_cols and zp_arr.size != N * n_blocks:
            z2 = zp_arr.reshape(N, packed_cols)
            zl = (z2 & 0x0F).astype(np.float32)
            zh = ((z2 >> 4) & 0x0F).astype(np.float32)
            zp = np.stack([zl, zh], axis=-1).reshape(N, packed_cols * 2)[:, :n_blocks]
        else:
            zp = zp_arr.astype(np.float32).reshape(N, n_blocks)

    deq_nk = ((unpacked - zp[:, :, None]) * sc[:, :, None]).reshape(N, n_blocks * block_size)[:, :K]
    return np.ascontiguousarray(deq_nk.T, dtype=np.float32)


def _compute_sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    r = np.asarray(ref, dtype=np.float64)
    a = np.asarray(approx, dtype=np.float64)
    sig = float(np.sum(r * r))
    err = float(np.sum((r - a) ** 2))
    if err <= 1e-24:
        return 99.0
    if sig <= 1e-24:
        return 0.0
    return float(10.0 * math.log10(sig / err))


def quantize_graph_weights_nbits(
    graph: Graph,
    *,
    bits: int = 4,
    block_size: int = 32,
    symmetric: bool = True,
    min_elements: int = 64,
    exclude_names: set[str] | tuple[str, ...] = (),
    clip_ratio: float = 1.0,
    act_quant: bool = False,
    quant_format: str = "standard",
) -> tuple[Graph, dict]:
    from nn.Operators import Constant

    raw_ops = list(graph.ops.values())
    input_set = set(graph.input_name)
    output_set = set(graph.output_name)
    exclude_set = set(exclude_names or ())

    const_by_edge = {}
    consumers = {}
    used_edges = set(input_set) | set(output_set)
    for op in raw_ops:
        for i in op.inputs:
            if i:
                used_edges.add(i)
                consumers[i] = consumers.get(i, 0) + 1
        for o in op.outputs:
            if o:
                used_edges.add(o)
        if (
            op.__class__.__name__ == "Constant"
            and not op.inputs
            and len(op.outputs) == 1
            and op.outputs[0]
            and op.outputs[0] not in input_set
            and not getattr(op, "is_overridable_initializer", False)
            and hasattr(op, "static_tensor")
        ):
            const_by_edge[op.outputs[0]] = op

    uid = 0

    def fresh(base: str) -> str:
        nonlocal uid
        while True:
            cand = f"__qnb_{base}_{uid}"
            uid += 1
            if cand not in used_edges:
                used_edges.add(cand)
                return cand

    new_ops = []
    dead_const_edges = set()
    layer_reports = []
    orig_weight_bytes = 0
    quant_weight_bytes = 0

    for op in raw_ops:
        cls_name = op.__class__.__name__
        op_label = op.name or ""
        if any(ex in op_label for ex in exclude_set):
            new_ops.append(op)
            continue

        can_quant = False
        bias_edge = ""
        trans_b = 0
        if (
            cls_name == "MatMul"
            and len(op.inputs) == 2
            and op.inputs[0] not in const_by_edge
            and op.inputs[1] in const_by_edge
        ):
            can_quant = True
        elif (
            cls_name == "Gemm"
            and 2 <= len(op.inputs) <= 3
            and getattr(op, "transA", 0) == 0
            and float(getattr(op, "alpha", 1.0)) == 1.0
            and float(getattr(op, "beta", 1.0)) in (0.0, 1.0)
            and op.inputs[0] not in const_by_edge
            and op.inputs[1] in const_by_edge
        ):
            can_quant = True
            trans_b = int(getattr(op, "transB", 0))
            if len(op.inputs) == 3 and op.inputs[2] and float(getattr(op, "beta", 1.0)) == 1.0:
                bias_edge = op.inputs[2]

        if not can_quant:
            new_ops.append(op)
            continue

        w_edge = op.inputs[1]
        w_const = const_by_edge[w_edge]
        st = w_const.static_tensor()
        if st.dtype not in {"float32", "float16", "bfloat16", "float64"} or len(st.size) != 2:
            new_ops.append(op)
            continue
        w_arr = np.asarray(nn.storage_to_onnx_array(st.data, st.dtype), dtype=np.float32)
        if trans_b:
            w_arr = np.ascontiguousarray(w_arr.T)
        k_dim, n_dim = w_arr.shape
        if k_dim * n_dim < min_elements:
            new_ops.append(op)
            continue

        qf_mode = str(quant_format).lower()
        if qf_mode in {"q4_k", "q3_k", "iq4_nl"}:
            if bits != 4:
                raise ValueError(f"quant_format={qf_mode!r} requires bits=4")
            if qf_mode == "q4_k":
                eff_bs = 256
                b_quant, sc_arr = pack_weights_q4_k(w_arr)
            elif qf_mode == "q3_k":
                eff_bs = 256
                b_quant, sc_arr = pack_weights_q3_k(w_arr)
            else:
                eff_bs = 32
                b_quant, sc_arr = pack_weights_iq4_nl(w_arr)
            zp_arr = None
            sc_const_dt = "uint8"
        else:
            eff_bs = block_size
            if bits == 4 and eff_bs % 2 != 0:
                eff_bs += 1
            sc_const_dt = "float32" if st.dtype != "float16" else "float16"
            b_quant, sc_arr, zp_arr = pack_weights_nbits(
                w_arr,
                block_size=eff_bs,
                bits=bits,
                symmetric=symmetric,
                scale_dtype=sc_const_dt,
                clip_ratio=clip_ratio,
            )
        w_deq = dequantize_weights_nbits(b_quant, sc_arr, zp_arr, K=k_dim, N=n_dim, block_size=eff_bs, bits=bits)
        sqnr = _compute_sqnr_db(w_arr, w_deq)

        bq_edge = fresh(f"{w_edge}_b{bits}")
        sc_edge = fresh(f"{w_edge}_sc")
        sc_dt = "uint8" if sc_arr.dtype == np.uint8 else ("float16" if sc_arr.dtype == np.float16 else "float32")
        new_ops.append(Constant([], [bq_edge], value=b_quant, dtype="uint8", version="17"))
        new_ops.append(Constant([], [sc_edge], value=sc_arr, dtype=sc_dt, version="17"))

        q_ins = [op.inputs[0], bq_edge, sc_edge]
        zp_bytes = 0
        if zp_arr is not None:
            zp_edge = fresh(f"{w_edge}_zp")
            new_ops.append(Constant([], [zp_edge], value=zp_arr, dtype="uint8", version="17"))
            q_ins.append(zp_edge)
            zp_bytes = int(zp_arr.nbytes)
        elif bias_edge:
            q_ins.append("")

        if bias_edge:
            q_ins.extend(["", bias_edge])

        q_op = MatMulNBits(
            q_ins,
            list(op.outputs),
            K=k_dim,
            N=n_dim,
            block_size=eff_bs,
            bits=bits,
            act_quant=1 if act_quant else 0,
            dtype=getattr(op, "dtype", None) or st.dtype,
        )
        q_op.name = op.name
        new_ops.append(q_op)

        if consumers.get(w_edge, 0) == 1 and w_edge not in output_set:
            dead_const_edges.add(w_edge)

        ob = int(st.data.nbytes)
        qb = int(b_quant.nbytes + sc_arr.nbytes + zp_bytes)
        orig_weight_bytes += ob
        quant_weight_bytes += qb
        layer_reports.append({
            "name": op.name or w_edge,
            "shape": (k_dim, n_dim),
            "bits": bits,
            "block_size": eff_bs,
            "symmetric": symmetric,
            "sqnr_db": round(sqnr, 3),
            "orig_bytes": ob,
            "quant_bytes": qb,
            "compression_ratio": round(ob / max(1, qb), 3),
        })

    filtered_ops = [
        op for op in new_ops
        if not (op.__class__.__name__ == "Constant" and len(op.outputs) == 1 and op.outputs[0] in dead_const_edges)
    ]
    q_graph = Graph(
        filtered_ops,
        list(graph.input_name),
        list(graph.output_name),
        model_name=f"{graph.model_name or 'llm'}_w{bits}",
        optimize_ir=getattr(graph, "optimize_ir", True),
        device=getattr(graph, "device", "cpu"),
    )
    report = {
        "num_quantized_layers": len(layer_reports),
        "bits": bits,
        "block_size": block_size,
        "symmetric": symmetric,
        "orig_weight_bytes": orig_weight_bytes,
        "quant_weight_bytes": quant_weight_bytes,
        "compression_ratio": round(orig_weight_bytes / max(1, quant_weight_bytes), 4) if quant_weight_bytes > 0 else 1.0,
        "mean_sqnr_db": round(float(np.mean([r["sqnr_db"] for r in layer_reports])), 3) if layer_reports else 0.0,
        "layers": layer_reports,
    }
    return q_graph, report


class PagedKVCacheManager:
    def __init__(
        self,
        *,
        num_layers: int,
        num_blocks: int,
        kv_num_heads: int,
        block_size: int = 16,
        head_dim: int,
        v_head_dim: int | None = None,
        dtype: str = "float32",
    ):
        if num_layers <= 0 or num_blocks <= 0 or kv_num_heads <= 0 or block_size <= 0 or head_dim <= 0:
            raise ValueError("Invalid PagedKVCacheManager configuration")
        self.num_layers = int(num_layers)
        self.num_blocks = int(num_blocks)
        self.kv_num_heads = int(kv_num_heads)
        self.block_size = int(block_size)
        self.head_dim = int(head_dim)
        self.v_head_dim = int(head_dim if v_head_dim is None else v_head_dim)
        self.dtype = dtype
        np_dt = DTYPE_TO_NUMPY[dtype]
        self.key_pools = [
            np.zeros((self.num_blocks, self.kv_num_heads, self.block_size, self.head_dim), dtype=np_dt)
            for _ in range(self.num_layers)
        ]
        self.value_pools = [
            np.zeros((self.num_blocks, self.kv_num_heads, self.block_size, self.v_head_dim), dtype=np_dt)
            for _ in range(self.num_layers)
        ]
        self._free_blocks = list(range(self.num_blocks - 1, -1, -1))
        self._ref_counts = [0] * self.num_blocks
        self._seq_tables: dict[int, list[int]] = {}
        self._seq_lens: dict[int, int] = {}
        self._next_seq_id = 1

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks)

    def _acquire_block(self) -> int:
        if not self._free_blocks:
            raise RuntimeError("PagedKVCacheManager exhausted physical KV blocks")
        b = self._free_blocks.pop()
        self._ref_counts[b] = 1
        return b

    def _release_block(self, b: int) -> None:
        if self._ref_counts[b] > 0:
            self._ref_counts[b] -= 1
            if self._ref_counts[b] == 0:
                self._free_blocks.append(b)

    def allocate_sequence(self) -> int:
        sid = self._next_seq_id
        self._next_seq_id += 1
        self._seq_tables[sid] = []
        self._seq_lens[sid] = 0
        return sid

    def fork_sequence(self, src_seq_id: int) -> int:
        if src_seq_id not in self._seq_tables:
            raise KeyError(f"Unknown sequence id {src_seq_id}")
        sid = self._next_seq_id
        self._next_seq_id += 1
        tbl = list(self._seq_tables[src_seq_id])
        for b in tbl:
            self._ref_counts[b] += 1
        self._seq_tables[sid] = tbl
        self._seq_lens[sid] = self._seq_lens[src_seq_id]
        return sid

    def free_sequence(self, seq_id: int) -> None:
        tbl = self._seq_tables.pop(seq_id, None)
        self._seq_lens.pop(seq_id, None)
        if tbl:
            for b in tbl:
                self._release_block(b)

    def sequence_length(self, seq_id: int) -> int:
        return self._seq_lens[seq_id]

    def truncate_sequence(self, seq_id: int, new_length: int) -> None:
        if seq_id not in self._seq_tables:
            raise KeyError(f"Unknown sequence id {seq_id}")
        cur_len = self._seq_lens[seq_id]
        if new_length < 0 or new_length > cur_len:
            raise ValueError(f"Invalid truncate length {new_length} for current length {cur_len}")
        needed_blocks = (new_length + self.block_size - 1) // self.block_size
        tbl = self._seq_tables[seq_id]
        while len(tbl) > needed_blocks:
            self._release_block(tbl.pop())
        self._seq_lens[seq_id] = int(new_length)

    def append_kv(self, seq_id: int, layer_idx: int, k_new, v_new, *, advance_len: bool | None = None) -> None:
        if seq_id not in self._seq_tables:
            raise KeyError(f"Unknown sequence id {seq_id}")
        ka = k_new.data if isinstance(k_new, Tensor) else np.asarray(k_new)
        va = v_new.data if isinstance(v_new, Tensor) else np.asarray(v_new)
        if ka.ndim == 3:
            s_add = ka.shape[1]
            k4 = ka.reshape(1, s_add, self.kv_num_heads, self.head_dim).transpose(0, 2, 1, 3)[0]
            v4 = va.reshape(1, s_add, self.kv_num_heads, self.v_head_dim).transpose(0, 2, 1, 3)[0]
        elif ka.ndim == 4:
            s_add = ka.shape[2]
            k4 = ka[0]
            v4 = va[0]
        else:
            raise ValueError(f"append_kv expects rank-3 or rank-4 single-seq K/V, got {ka.shape}")

        cur_len = self._seq_lens[seq_id]
        tbl = self._seq_tables[seq_id]
        for t in range(s_add):
            pos = cur_len + t
            lb = pos // self.block_size
            bo = pos % self.block_size
            if lb >= len(tbl):
                tbl.append(self._acquire_block())
            elif self._ref_counts[tbl[lb]] > 1:
                old_b = tbl[lb]
                new_b = self._acquire_block()
                for l_i in range(self.num_layers):
                    self.key_pools[l_i][new_b] = self.key_pools[l_i][old_b]
                    self.value_pools[l_i][new_b] = self.value_pools[l_i][old_b]
                self._release_block(old_b)
                tbl[lb] = new_b
            pblk = tbl[lb]
            self.key_pools[layer_idx][pblk, :, bo, :] = k4[:, t, :]
            self.value_pools[layer_idx][pblk, :, bo, :] = v4[:, t, :]

        do_adv = (layer_idx == self.num_layers - 1) if advance_len is None else bool(advance_len)
        if do_adv:
            self._seq_lens[seq_id] = cur_len + s_add

    def get_paged_tensors(self, layer_idx: int, seq_ids: list[int] | tuple[int, ...]):
        if not seq_ids:
            raise ValueError("seq_ids must be non-empty")
        max_blks = max(1, max(len(self._seq_tables[sid]) for sid in seq_ids))
        bt = np.full((len(seq_ids), max_blks), -1, dtype=np.int32)
        cl = np.zeros((len(seq_ids),), dtype=np.int32)
        for bi, sid in enumerate(seq_ids):
            tbl = self._seq_tables[sid]
            if tbl:
                bt[bi, : len(tbl)] = np.asarray(tbl, dtype=np.int32)
            cl[bi] = self._seq_lens[sid]
        kp = self.key_pools[layer_idx]
        vp = self.value_pools[layer_idx]
        return (
            Tensor(*kp.shape, dtype=self.dtype, data=kp),
            Tensor(*vp.shape, dtype=self.dtype, data=vp),
            Tensor(*bt.shape, dtype="int32", data=bt),
            Tensor(*cl.shape, dtype="int32", data=cl),
        )


class StaticRingKVCache:
    def __init__(
        self,
        *,
        batch_size: int = 1,
        kv_num_heads: int,
        head_dim: int,
        sink_tokens: int = 4,
        window_tokens: int = 124,
        dtype: str = "float32",
    ):
        if sink_tokens < 0 or window_tokens <= 0:
            raise ValueError("Invalid sink_tokens or window_tokens")
        self.batch_size = int(batch_size)
        self.kv_num_heads = int(kv_num_heads)
        self.head_dim = int(head_dim)
        self.sink_tokens = int(sink_tokens)
        self.window_tokens = int(window_tokens)
        self.max_cache_tokens = self.sink_tokens + self.window_tokens
        self.dtype = dtype
        np_dt = DTYPE_TO_NUMPY[dtype]
        self._k = np.zeros((self.batch_size, self.kv_num_heads, 0, self.head_dim), dtype=np_dt)
        self._v = np.zeros((self.batch_size, self.kv_num_heads, 0, self.head_dim), dtype=np_dt)
        self.total_seen_tokens = 0

    @property
    def current_length(self) -> int:
        return int(self._k.shape[2])

    def reset(self) -> None:
        np_dt = DTYPE_TO_NUMPY[self.dtype]
        self._k = np.zeros((self.batch_size, self.kv_num_heads, 0, self.head_dim), dtype=np_dt)
        self._v = np.zeros((self.batch_size, self.kv_num_heads, 0, self.head_dim), dtype=np_dt)
        self.total_seen_tokens = 0

    def update(self, present_k: Tensor, present_v: Tensor) -> tuple[Tensor, Tensor]:
        ka = np.asarray(present_k.data)
        va = np.asarray(present_v.data)
        added = int(ka.shape[2]) - int(self._k.shape[2])
        if added > 0:
            self.total_seen_tokens += added
        if ka.shape[2] > self.max_cache_tokens:
            if self.sink_tokens > 0:
                ka = np.concatenate([ka[:, :, : self.sink_tokens, :], ka[:, :, -self.window_tokens :, :]], axis=2)
                va = np.concatenate([va[:, :, : self.sink_tokens, :], va[:, :, -self.window_tokens :, :]], axis=2)
            else:
                ka = ka[:, :, -self.window_tokens :, :]
                va = va[:, :, -self.window_tokens :, :]
        self._k = np.ascontiguousarray(ka)
        self._v = np.ascontiguousarray(va)
        return (
            Tensor(*self._k.shape, dtype=self.dtype, data=self._k),
            Tensor(*self._v.shape, dtype=self.dtype, data=self._v),
        )


def parse_hf_rope_scaling(cfg: dict | None) -> dict:
    if not cfg:
        return {"scaling_type": "none", "scaling_factor": 1.0}
    rs = cfg.get("rope_scaling")
    if rs is None and ("rope_type" in cfg or "type" in cfg):
        rs = cfg
    if not isinstance(rs, dict):
        return {"scaling_type": "none", "scaling_factor": 1.0}
    raw_t = str(rs.get("rope_type") or rs.get("type") or "none").strip().lower()
    alias = {
        "default": "none",
        "none": "none",
        "linear": "linear",
        "dynamic": "dynamic_ntk",
        "ntk": "ntk",
        "dynamic_ntk": "dynamic_ntk",
        "yarn": "yarn",
        "llama3": "llama3",
    }
    st = alias.get(raw_t, raw_t)
    orig_max = int(
        rs.get("original_max_position_embeddings")
        or cfg.get("original_max_position_embeddings")
        or cfg.get("max_position_embeddings")
        or 2048
    )
    return {
        "scaling_type": st,
        "scaling_factor": float(rs.get("factor", 1.0)),
        "original_max_position_embeddings": orig_max,
        "beta_fast": float(rs.get("beta_fast", 32.0)),
        "beta_slow": float(rs.get("beta_slow", 1.0)),
        "low_freq_factor": float(rs.get("low_freq_factor", 1.0)),
        "high_freq_factor": float(rs.get("high_freq_factor", 4.0)),
        "attention_factor": None if rs.get("attention_factor") is None else float(rs["attention_factor"]),
        "mscale": None if rs.get("mscale") is None else float(rs["mscale"]),
        "mscale_all_dim": None if rs.get("mscale_all_dim") is None else float(rs["mscale_all_dim"]),
    }


def _yarn_mscale(scale: float, mscale_coef: float = 1.0) -> float:
    if scale <= 1.0:
        return 1.0
    return 0.1 * float(mscale_coef) * math.log(float(scale)) + 1.0


def build_rope_cos_sin_cache(
    max_seq_len: int,
    rotary_dim: int,
    *,
    base: float = 10000.0,
    scaling_type: str = "none",
    scaling_factor: float = 1.0,
    original_max_position_embeddings: int = 2048,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 4.0,
    attention_factor: float | None = None,
    mscale: float | None = None,
    mscale_all_dim: float | None = None,
    rope_scaling: dict | None = None,
    dtype: str = "float32",
) -> tuple[Tensor, Tensor]:
    if max_seq_len <= 0 or rotary_dim <= 0 or rotary_dim % 2 != 0:
        raise ValueError(f"Invalid RoPE max_seq_len={max_seq_len}, rotary_dim={rotary_dim}")
    if rope_scaling is not None:
        parsed = parse_hf_rope_scaling({"rope_scaling": rope_scaling, "max_position_embeddings": original_max_position_embeddings})
        scaling_type = parsed["scaling_type"]
        scaling_factor = parsed["scaling_factor"]
        original_max_position_embeddings = parsed["original_max_position_embeddings"]
        beta_fast = parsed["beta_fast"]
        beta_slow = parsed["beta_slow"]
        low_freq_factor = parsed["low_freq_factor"]
        high_freq_factor = parsed["high_freq_factor"]
        attention_factor = parsed["attention_factor"]
        mscale = parsed["mscale"]
        mscale_all_dim = parsed["mscale_all_dim"]

    half = rotary_dim // 2
    dim_idx = np.arange(0, rotary_dim, 2, dtype=np.float64)
    st = scaling_type.lower()
    if st in {"default", ""}:
        st = "none"
    if st == "dynamic":
        st = "dynamic_ntk"
    eff_mscale = 1.0

    if st == "none" or (scaling_factor <= 1.0 and st not in {"llama3", "yarn"}):
        inv_freq = 1.0 / (float(base) ** (dim_idx / float(rotary_dim)))
        positions = np.arange(max_seq_len, dtype=np.float64)
    elif st == "linear":
        inv_freq = 1.0 / (float(base) ** (dim_idx / float(rotary_dim)))
        positions = np.arange(max_seq_len, dtype=np.float64) / float(scaling_factor)
    elif st in {"ntk", "dynamic_ntk"}:
        eff_factor = float(scaling_factor)
        if st == "dynamic_ntk":
            seq_eff = max(max_seq_len, original_max_position_embeddings)
            if seq_eff > original_max_position_embeddings:
                eff_factor = (eff_factor * seq_eff / float(original_max_position_embeddings)) - (eff_factor - 1.0)
        scaled_base = float(base) * (eff_factor ** (float(rotary_dim) / float(max(1, rotary_dim - 2))))
        inv_freq = 1.0 / (scaled_base ** (dim_idx / float(rotary_dim)))
        positions = np.arange(max_seq_len, dtype=np.float64)
    elif st == "llama3":
        inv_base = 1.0 / (float(base) ** (dim_idx / float(rotary_dim)))
        wavelen = (2.0 * math.pi) / inv_base
        old_ctx = float(original_max_position_embeddings)
        low_wl = old_ctx / float(low_freq_factor)
        high_wl = old_ctx / float(high_freq_factor)
        inv_scaled = np.where(wavelen > low_wl, inv_base / float(scaling_factor), inv_base)
        denom = float(high_freq_factor) - float(low_freq_factor)
        if abs(denom) < 1e-12:
            denom = 1e-12
        smooth = (old_ctx / wavelen - float(low_freq_factor)) / denom
        is_med = (wavelen >= high_wl) & (wavelen <= low_wl)
        inv_freq = np.where(is_med, (1.0 - smooth) * (inv_base / float(scaling_factor)) + smooth * inv_base, inv_scaled)
        positions = np.arange(max_seq_len, dtype=np.float64)
    elif st == "yarn":
        pos_freq = float(base) ** (dim_idx / float(rotary_dim))
        inv_extrap = 1.0 / pos_freq
        inv_interp = 1.0 / (float(scaling_factor) * pos_freq)

        def find_corr_dim(num_rot):
            return (rotary_dim * math.log(original_max_position_embeddings / (num_rot * 2.0 * math.pi))) / (2.0 * math.log(base))

        low = max(math.floor(find_corr_dim(beta_fast)), 0)
        high = min(math.ceil(find_corr_dim(beta_slow)), half - 1)
        if low == high:
            high += 0.001
        ramp = np.clip((np.arange(half, dtype=np.float64) - low) / (high - low), 0.0, 1.0)
        inv_freq = inv_interp * ramp + inv_extrap * (1.0 - ramp)
        positions = np.arange(max_seq_len, dtype=np.float64)
        if attention_factor is not None:
            eff_mscale = float(attention_factor)
        elif mscale is not None and mscale_all_dim is not None:
            eff_mscale = _yarn_mscale(float(scaling_factor), float(mscale)) / _yarn_mscale(float(scaling_factor), float(mscale_all_dim))
        elif mscale is not None:
            eff_mscale = _yarn_mscale(float(scaling_factor), float(mscale))
        else:
            eff_mscale = _yarn_mscale(float(scaling_factor), 1.0)
    else:
        raise ValueError(f"Unsupported RoPE scaling_type {scaling_type!r}")

    freqs = np.outer(positions, inv_freq)
    cos_arr = np.cos(freqs) * eff_mscale
    sin_arr = np.sin(freqs) * eff_mscale
    np_dt = DTYPE_TO_NUMPY.get(dtype, np.float32)
    cos_st = nn.normalize_onnx_array_to_storage(cos_arr.astype(np_dt), dtype)
    sin_st = nn.normalize_onnx_array_to_storage(sin_arr.astype(np_dt), dtype)
    return Tensor(max_seq_len, half, dtype=dtype, data=cos_st), Tensor(max_seq_len, half, dtype=dtype, data=sin_st)


def compute_alibi_slopes(num_heads: int, *, dtype: str = "float32") -> Tensor:
    if num_heads <= 0:
        raise ValueError("num_heads must be positive")

    def slopes_pow2(n):
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3)))
        return [start * (start ** i) for i in range(n)]

    if (num_heads & (num_heads - 1)) == 0:
        vals = slopes_pow2(num_heads)
    else:
        closest = 1 << int(math.floor(math.log2(num_heads)))
        vals = slopes_pow2(closest) + slopes_pow2(2 * closest)[0::2][: num_heads - closest]
    np_dt = DTYPE_TO_NUMPY.get(dtype, np.float32)
    arr = nn.normalize_onnx_array_to_storage(np.asarray(vals, dtype=np_dt), dtype)
    return Tensor(num_heads, dtype=dtype, data=arr)


def apply_lora_adapters_to_graph(
    graph: Graph,
    adapters: dict[str, dict],
    *,
    inplace: bool = False,
) -> tuple[Graph, dict]:
    from nn.Operators import Constant

    new_ops = []
    merged_layers = []
    for op in graph.ops.values():
        if (
            op.__class__.__name__ == "Constant"
            and len(op.outputs) == 1
            and op.outputs[0] in adapters
            and hasattr(op, "static_tensor")
        ):
            edge = op.outputs[0]
            spec = adapters[edge]
            st = op.static_tensor()
            w = np.asarray(nn.storage_to_onnx_array(st.data, st.dtype), dtype=np.float64)
            lora_a = np.asarray(spec["lora_A"], dtype=np.float64)
            lora_b = np.asarray(spec["lora_B"], dtype=np.float64)
            rank = int(spec.get("rank", lora_a.shape[-1] if lora_a.shape[0] == w.shape[0] else lora_a.shape[0]))
            alpha = float(spec.get("alpha", rank))
            scale = float(spec.get("scale", alpha / max(1, rank)))
            transpose_ab = bool(spec.get("transpose", False))
            delta = (lora_b @ lora_a).T if transpose_ab else (lora_a @ lora_b)
            if delta.shape != w.shape:
                if delta.T.shape == w.shape:
                    delta = delta.T
                else:
                    raise ValueError(f"LoRA delta shape {delta.shape} incompatible with weight {edge!r} shape {w.shape}")
            w_merged = w + scale * delta

            if "dora_magnitude" in spec and spec["dora_magnitude"] is not None:
                mag = np.asarray(spec["dora_magnitude"], dtype=np.float64).reshape(-1)
                norm_axis = int(spec.get("dora_axis", 0))
                col_norms = np.linalg.norm(w_merged, axis=norm_axis, keepdims=True)
                col_norms = np.where(col_norms > 1e-12, col_norms, 1.0)
                mag_view = mag.reshape((1, -1) if norm_axis == 0 else (-1, 1))
                w_merged = (w_merged / col_norms) * mag_view

            np_dt = DTYPE_TO_NUMPY.get(st.dtype, np.float32)
            st_merged = nn.normalize_onnx_array_to_storage(w_merged.astype(np_dt), st.dtype)
            if inplace:
                st.data[...] = st_merged
                new_ops.append(op)
            else:
                c_new = Constant([], [edge], value=st_merged, dtype=st.dtype, version=getattr(op, "version", "17"))
                c_new.name = op.name
                c_new.is_initializer = getattr(op, "is_initializer", True)
                c_new.is_overridable_initializer = getattr(op, "is_overridable_initializer", False)
                new_ops.append(c_new)
            merged_layers.append({
                "weight": edge,
                "shape": tuple(w.shape),
                "rank": rank,
                "scale": scale,
                "is_dora": bool("dora_magnitude" in spec and spec["dora_magnitude"] is not None),
            })
        else:
            new_ops.append(op)

    if inplace:
        graph._compile_execution_plan()
        out_graph = graph
    else:
        out_graph = Graph(
            new_ops,
            list(graph.input_name),
            list(graph.output_name),
            model_name=f"{graph.model_name or 'llm'}_lora",
            optimize_ir=getattr(graph, "optimize_ir", True),
            device=getattr(graph, "device", "cpu"),
        )
    return out_graph, {"num_merged_adapters": len(merged_layers), "adapters": merged_layers}


@dataclass
class SamplingConfig:
    max_new_tokens: int = 32
    temperature: float = 0.0
    top_k: int = 50
    top_p: float = 0.9
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    eos_token_ids: tuple[int, ...] = ()
    seed: int = 42


def sample_logits(
    logits: Tensor | np.ndarray,
    config: SamplingConfig | None = None,
    *,
    token_history: list[int] | np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    device: str = "cpu",
) -> int:
    cfg = config or SamplingConfig()
    if isinstance(logits, Tensor):
        l_t = logits
    else:
        arr = np.asarray(logits, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        l_t = Tensor(*arr.shape, dtype="float32", data=np.ascontiguousarray(arr))

    h_t = None
    if token_history is not None:
        h_arr = np.asarray(token_history, dtype=np.int64)
        if h_arr.size > 0:
            if h_arr.ndim == 1:
                h_arr = h_arr[None, :]
            h_t = Tensor(*h_arr.shape, dtype="int64", data=np.ascontiguousarray(h_arr))

    u_val = float(rng.random()) if rng is not None else 0.0
    r_t = Tensor(1, dtype="float32", data=np.array([u_val], dtype=np.float32))

    op = LogitsSampler(
        ["l", "h", "r"],
        ["o"],
        top_k=cfg.top_k,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        min_p=cfg.min_p,
        repetition_penalty=cfg.repetition_penalty,
        presence_penalty=cfg.presence_penalty,
        frequency_penalty=cfg.frequency_penalty,
    )
    if device != "cpu":
        g_tmp = Graph([op], ["l", "h", "r"], ["o"], optimize_ir=False, device=device, use_c_vm=False)
        op = list(g_tmp.ops.values())[0]
    res = op.forward(l_t, h_t, r_t)["tensor"]
    return int(np.asarray(res.data).reshape(-1)[0])


class LLMGenerator:
    def __init__(self, step_fn: Callable, *, device: str = "cpu"):
        self.step_fn = step_fn
        self.device = device

    def generate(
        self,
        prompt_ids: list[int] | np.ndarray,
        config: SamplingConfig | None = None,
        *,
        initial_state=None,
        stream_callback: Callable[[int], None] | None = None,
    ) -> dict:
        cfg = config or SamplingConfig()
        rng = np.random.default_rng(cfg.seed)
        prompt = [int(x) for x in np.asarray(prompt_ids).reshape(-1)]
        if not prompt:
            raise ValueError("prompt_ids must contain at least 1 token")
        eos_set = set(int(e) for e in (cfg.eos_token_ids or ()))

        history = list(prompt)
        generated = []

        t0 = time.perf_counter()
        logits, state = self.step_fn(np.asarray([prompt], dtype=np.int64), initial_state)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        next_tok = sample_logits(logits, cfg, token_history=history, rng=rng, device=self.device)
        generated.append(next_tok)
        history.append(next_tok)
        if stream_callback is not None:
            stream_callback(next_tok)

        decode_times = []
        if next_tok not in eos_set:
            for _ in range(cfg.max_new_tokens - 1):
                td0 = time.perf_counter()
                logits, state = self.step_fn(np.asarray([[next_tok]], dtype=np.int64), state)
                decode_times.append((time.perf_counter() - td0) * 1000.0)
                next_tok = sample_logits(logits, cfg, token_history=history, rng=rng, device=self.device)
                generated.append(next_tok)
                history.append(next_tok)
                if stream_callback is not None:
                    stream_callback(next_tok)
                if next_tok in eos_set:
                    break

        tpot_ms = float(np.mean(decode_times)) if decode_times else 0.0
        return {
            "prompt_ids": prompt,
            "generated_ids": generated,
            "all_ids": history,
            "final_state": state,
            "ttft_ms": round(ttft_ms, 4),
            "tpot_ms": round(tpot_ms, 4),
            "tokens_per_sec": round(1000.0 / tpot_ms, 2) if tpot_ms > 0.0 else 0.0,
        }


def _logits_row_to_probs(logits_1d: np.ndarray, temperature: float) -> np.ndarray:
    arr = np.asarray(logits_1d, dtype=np.float64).reshape(-1)
    if temperature <= 0.0:
        probs = np.zeros_like(arr)
        probs[int(np.argmax(arr))] = 1.0
        return probs
    scaled = arr / float(temperature)
    scaled -= np.max(scaled)
    ex = np.exp(scaled)
    return ex / np.sum(ex)


class SpeculativeDecoder:
    def __init__(
        self,
        target_step_fn: Callable,
        draft_step_fn: Callable,
        *,
        gamma: int = 4,
        rollback_state_fn: Callable | None = None,
    ):
        if gamma <= 0:
            raise ValueError("gamma must be >= 1")
        self.target_step_fn = target_step_fn
        self.draft_step_fn = draft_step_fn
        self.gamma = int(gamma)
        self.rollback_state_fn = rollback_state_fn

    def generate(
        self,
        prompt_ids: list[int] | np.ndarray,
        config: SamplingConfig | None = None,
        *,
        target_state=None,
        draft_state=None,
    ) -> dict:
        cfg = config or SamplingConfig()
        rng = np.random.default_rng(cfg.seed)
        prompt = [int(x) for x in np.asarray(prompt_ids).reshape(-1)]
        if not prompt:
            raise ValueError("prompt_ids must be non-empty")
        eos_set = set(int(e) for e in (cfg.eos_token_ids or ()))

        p_arr = np.asarray([prompt], dtype=np.int64)
        t_logits_pre, t_state = self.target_step_fn(p_arr, target_state)
        if len(prompt) > 1:
            _, d_state = self.draft_step_fn(p_arr[:, :-1], draft_state)
        else:
            d_state = draft_state

        t_raw = t_logits_pre.data if isinstance(t_logits_pre, Tensor) else np.asarray(t_logits_pre)
        first_probs = _logits_row_to_probs(t_raw[0, -1] if t_raw.ndim == 3 else t_raw[0], cfg.temperature)
        first_tok = int(np.argmax(first_probs)) if cfg.temperature <= 0.0 else int(rng.choice(first_probs.size, p=first_probs))

        generated = [first_tok]
        history = prompt + [first_tok]
        target_forwards = 1
        draft_proposed = 0
        draft_accepted = 0
        last_verified_tok = first_tok

        while len(generated) < cfg.max_new_tokens and last_verified_tok not in eos_set:
            rem_budget = cfg.max_new_tokens - len(generated)
            cur_gamma = min(self.gamma, rem_budget)

            draft_tokens = []
            draft_probs_list = []
            cur_in = last_verified_tok
            pre_draft_len = len(history) - 1

            for _ in range(cur_gamma):
                dl, d_state = self.draft_step_fn(np.asarray([[cur_in]], dtype=np.int64), d_state)
                d_raw = dl.data if isinstance(dl, Tensor) else np.asarray(dl)
                dp = _logits_row_to_probs(d_raw[0, -1] if d_raw.ndim == 3 else d_raw[0], cfg.temperature)
                dtok = int(np.argmax(dp)) if cfg.temperature <= 0.0 else int(rng.choice(dp.size, p=dp))
                draft_tokens.append(dtok)
                draft_probs_list.append(dp)
                cur_in = dtok

            draft_proposed += cur_gamma
            verify_seq = [last_verified_tok] + draft_tokens
            tl, t_state = self.target_step_fn(np.asarray([verify_seq], dtype=np.int64), t_state)
            target_forwards += 1
            t_arr = tl.data if isinstance(tl, Tensor) else np.asarray(tl)
            if t_arr.ndim == 2:
                t_arr = t_arr[None, :, :]

            accepted_here = 0
            stopped = False
            resampled_tok = None

            for i in range(cur_gamma):
                dtok = draft_tokens[i]
                dp = draft_probs_list[i]
                tp = _logits_row_to_probs(t_arr[0, i], cfg.temperature)
                if cfg.temperature <= 0.0:
                    t_greedy = int(np.argmax(tp))
                    if dtok == t_greedy:
                        accepted_here += 1
                        generated.append(dtok)
                        history.append(dtok)
                        if dtok in eos_set or len(generated) >= cfg.max_new_tokens:
                            stopped = True
                            break
                    else:
                        resampled_tok = t_greedy
                        break
                else:
                    p_d = max(float(dp[dtok]), 1e-12)
                    p_t = float(tp[dtok])
                    if float(rng.random()) < min(1.0, p_t / p_d):
                        accepted_here += 1
                        generated.append(dtok)
                        history.append(dtok)
                        if dtok in eos_set or len(generated) >= cfg.max_new_tokens:
                            stopped = True
                            break
                    else:
                        diff = np.maximum(0.0, tp - dp)
                        d_sum = float(np.sum(diff))
                        resid = (diff / d_sum) if d_sum > 1e-12 else tp
                        resampled_tok = int(rng.choice(resid.size, p=resid))
                        break

            draft_accepted += accepted_here
            valid_target_len = pre_draft_len + 1 + accepted_here

            if stopped:
                if self.rollback_state_fn is not None:
                    t_state, d_state = self.rollback_state_fn(t_state, d_state, len(history), len(history) - 1)
                break

            if accepted_here == cur_gamma:
                if len(generated) < cfg.max_new_tokens:
                    bonus_p = _logits_row_to_probs(t_arr[0, cur_gamma], cfg.temperature)
                    bonus_tok = int(np.argmax(bonus_p)) if cfg.temperature <= 0.0 else int(rng.choice(bonus_p.size, p=bonus_p))
                    _, d_state = self.draft_step_fn(np.asarray([[draft_tokens[-1]]], dtype=np.int64), d_state)
                    generated.append(bonus_tok)
                    history.append(bonus_tok)
                    last_verified_tok = bonus_tok
                else:
                    last_verified_tok = draft_tokens[-1]
            else:
                if self.rollback_state_fn is not None:
                    t_state, d_state = self.rollback_state_fn(t_state, d_state, valid_target_len, valid_target_len)
                generated.append(resampled_tok)
                history.append(resampled_tok)
                last_verified_tok = resampled_tok

        acc_rate = (float(draft_accepted) / float(draft_proposed)) if draft_proposed > 0 else 1.0
        return {
            "prompt_ids": prompt,
            "generated_ids": generated[: cfg.max_new_tokens],
            "all_ids": prompt + generated[: cfg.max_new_tokens],
            "target_forwards": target_forwards,
            "draft_proposed": draft_proposed,
            "draft_accepted": draft_accepted,
            "acceptance_rate": round(acc_rate, 4),
            "tokens_per_target_forward": round(len(generated[: cfg.max_new_tokens]) / max(1, target_forwards), 3),
        }


def profile_llm_graph(
    graph: Graph,
    *,
    seq_len: int = 128,
    hardware: str = "agx_orin_64gb",
) -> dict:
    bw_gbps = ORIN_BANDWIDTH_PRESETS_GBPS.get(hardware, 204.8)
    peak_tflops = ORIN_FP16_TFLOPS_PRESETS.get(hardware, 85.0)
    ridge_point = (peak_tflops * 1e12) / (bw_gbps * 1e9)

    ops = list(getattr(graph, "_optimized_exec_ops", None) or graph.ops.values())
    const_map = {}
    total_weight_bytes = 0
    total_params = 0
    active_params = 0
    nbits_layers = 0
    moe_layers = 0

    for op in ops:
        if op.__class__.__name__ == "Constant" and hasattr(op, "static_tensor") and len(op.outputs) == 1:
            st = op.static_tensor()
            const_map[op.outputs[0]] = st
            total_weight_bytes += int(st.data.nbytes)

    decode_flops = 0
    prefill_flops = 0

    for op in ops:
        cls = op.__class__.__name__
        if cls == "MatMulNBits":
            nbits_layers += 1
            p = op.K * op.N
            total_params += p
            active_params += p
            decode_flops += 2 * p
            prefill_flops += 2 * seq_len * p
        elif cls in {"MatMul", "Gemm"} and len(op.inputs) >= 2 and op.inputs[1] in const_map:
            st = const_map[op.inputs[1]]
            if len(st.size) == 2:
                p = int(st.size[0]) * int(st.size[1])
                total_params += p
                active_params += p
                decode_flops += 2 * p
                prefill_flops += 2 * seq_len * p
        elif cls == "FusedHorizontalMatMul" and len(op.inputs) == 2 and op.inputs[1] in const_map:
            st = const_map[op.inputs[1]]
            p = int(st.size[0]) * int(st.size[1])
            total_params += p
            active_params += p
            decode_flops += 2 * p
            prefill_flops += 2 * seq_len * p
        elif cls == "MoEGatedFFN" and len(op.inputs) >= 4 and op.inputs[2] in const_map and op.inputs[3] in const_map:
            moe_layers += 1
            gu = const_map[op.inputs[2]]
            dn = const_map[op.inputs[3]]
            e_cnt = int(gu.size[0])
            per_exp = int(gu.size[1]) * int(gu.size[2]) + int(dn.size[1]) * int(dn.size[2])
            k_sel = min(op.top_k, e_cnt)
            total_params += e_cnt * per_exp
            active_params += k_sel * per_exp
            decode_flops += 2 * k_sel * per_exp
            prefill_flops += 2 * seq_len * k_sel * per_exp

    active_ratio = (active_params / total_params) if total_params > 0 else 1.0
    decode_bytes = max(1, int(total_weight_bytes * active_ratio))
    decode_ai = decode_flops / float(decode_bytes)
    prefill_ai = prefill_flops / float(max(1, total_weight_bytes))
    theo_decode_ms = (decode_bytes / (bw_gbps * 1e9)) * 1000.0
    theo_tok_per_s = 1000.0 / theo_decode_ms if theo_decode_ms > 0.0 else 0.0

    return {
        "hardware": hardware,
        "bandwidth_gbps": bw_gbps,
        "peak_tflops": peak_tflops,
        "ridge_point_flops_per_byte": round(ridge_point, 2),
        "total_parameters": int(total_params),
        "active_parameters_per_token": int(active_params),
        "total_weight_bytes": int(total_weight_bytes),
        "active_decode_bytes": int(decode_bytes),
        "nbits_quantized_layers": nbits_layers,
        "moe_layers": moe_layers,
        "decode_flops_per_token": int(decode_flops),
        "prefill_flops": int(prefill_flops),
        "decode_arithmetic_intensity": round(decode_ai, 3),
        "prefill_arithmetic_intensity": round(prefill_ai, 3),
        "decode_bound": "memory_bandwidth" if decode_ai < ridge_point else "compute",
        "prefill_bound": "memory_bandwidth" if prefill_ai < ridge_point else "compute",
        "theoretical_max_decode_tokens_per_sec": round(theo_tok_per_s, 2),
    }
