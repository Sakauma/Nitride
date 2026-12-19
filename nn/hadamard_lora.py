from __future__ import annotations

import ctypes
import json
from pathlib import Path
import shutil
import struct
import numpy as np

import nn
from nn import DTYPE_MAP, Tensor
from nn.c_graph_executor import (
    CGraphExecStep,
    GOP_MATMUL,
    GOP_MATMUL_NBITS,
    GOP_MATMUL_TRANSB,
)
from nn.cuda_backend import get_backend_lib_for_device
from nn.hf_converter import SafeTensorsArchive
from nn.llm_tools import dequantize_weights_nbits, pack_weights_nbits
from nn.operators.common import Ops
from nn.otplan import (
    OTPLAN_MAGIC,
    OTPLAN_STORAGE_CONSTANT_BLOB,
    OTPLAN_VERSION,
    _HEADER_STRUCT,
    _IO_DESC_STRUCT,
    _SLOT_DESC_STRUCT,
)


OTLORA_MAGIC = b"OTLORA01"
OTLORA_VERSION = 1


def largest_pow2_divisor(dim: int) -> int:
    d = int(dim)
    if d <= 0:
        raise ValueError("dim must be positive")
    p = 1
    while (p << 1) <= d and (d % (p << 1)) == 0:
        p <<= 1
    return p


def fwht_numpy(x: np.ndarray, block_size: int | None = None) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError("fwht_numpy expects at least 1D array")
    dim = int(arr.shape[-1])
    blk = largest_pow2_divisor(dim) if (block_size is None or int(block_size) <= 0) else int(block_size)
    if blk <= 0 or (blk & (blk - 1)) != 0 or (dim % blk) != 0:
        raise ValueError(f"Invalid FWHT block_size={blk} for dim={dim}")
    if blk == 1:
        return arr.astype(np.float32 if x.dtype == np.float32 else arr.dtype, copy=True)
    orig_shape = arr.shape
    work = arr.reshape(-1, dim // blk, blk).copy()
    h = 1
    while h < blk:
        work = work.reshape(-1, dim // blk, blk // (2 * h), 2, h)
        a = work[..., 0, :].copy()
        b = work[..., 1, :].copy()
        work[..., 0, :] = a + b
        work[..., 1, :] = a - b
        work = work.reshape(-1, dim // blk, blk)
        h <<= 1
    work /= np.sqrt(float(blk))
    out = work.reshape(orig_shape)
    return out.astype(np.float32 if x.dtype == np.float32 else np.float64)


def fwht_tensor(x: Tensor | np.ndarray, *, block_size: int = 0, device: str = "cpu") -> Tensor:
    t_in = x if isinstance(x, Tensor) else Tensor(*np.asarray(x).shape, dtype="float32", data=np.asarray(x, dtype=np.float32))
    in_arr = np.ascontiguousarray(t_in.data)
    out_arr = np.zeros_like(in_arr)
    cpu_lib = Ops._get_lib()
    cpu_lib.fwht_last_dim_forward.argtypes = [ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor), ctypes.c_int]
    cpu_lib.fwht_last_dim_forward.restype = None
    target_lib = get_backend_lib_for_device(device, cpu_lib, nn.CTensor)[0]
    shp_arr = (ctypes.c_int * len(t_in.size))(*[int(d) for d in t_in.size])
    c_in = nn.CTensor(in_arr.ctypes.data, shp_arr, len(t_in.size), int(in_arr.size), int(DTYPE_MAP[t_in.dtype]))
    c_out = nn.CTensor(out_arr.ctypes.data, shp_arr, len(t_in.size), int(out_arr.size), int(DTYPE_MAP[t_in.dtype]))
    target_lib.fwht_last_dim_forward(ctypes.byref(c_in), ctypes.byref(c_out), int(block_size))
    return Tensor(*t_in.size, dtype=t_in.dtype, data=out_arr)


def _write_safetensors_file(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, object] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        c_arr = np.ascontiguousarray(arr)
        if c_arr.dtype == np.float16:
            dt_str = "F16"
        elif c_arr.dtype == np.float32:
            dt_str = "F32"
        else:
            c_arr = np.ascontiguousarray(c_arr, dtype=np.float32)
            dt_str = "F32"
        raw = c_arr.tobytes()
        header[name] = {
            "dtype": dt_str,
            "shape": list(c_arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def calibrate_awq_pair_scales(
    w_prev_out_in: np.ndarray,
    w_next_out_in: np.ndarray,
    act_samples: np.ndarray | None = None,
    *,
    bits: int = 4,
    block_size: int = 32,
    alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    wp = np.asarray(w_prev_out_in, dtype=np.float64)
    wn = np.asarray(w_next_out_in, dtype=np.float64)
    mid_dim = int(wn.shape[1])
    if int(wp.shape[0]) != mid_dim:
        raise ValueError(f"AWQ pair dim mismatch: {wp.shape} vs {wn.shape}")
    if act_samples is not None:
        xa = np.asarray(act_samples, dtype=np.float64).reshape(-1, mid_dim)
        salience = np.mean(np.abs(xa), axis=0)
    else:
        salience = np.linalg.norm(wp, axis=1) * np.maximum(np.max(np.abs(wn), axis=0), 1e-8)
    salience = np.maximum(salience, 1e-6)
    salience = salience / np.exp(np.mean(np.log(salience)))

    ref_x = (
        np.asarray(act_samples, dtype=np.float64).reshape(-1, mid_dim)
        if act_samples is not None
        else np.random.default_rng(20261216).standard_normal((32, mid_dim)) * salience[None, :]
    )
    ref_y = ref_x @ wn.T

    best_alpha = 0.0
    best_mse = float("inf")
    best_s = np.ones((mid_dim,), dtype=np.float64)

    for alpha in alphas:
        s = np.clip(np.power(salience, float(alpha)), 0.125, 8.0)
        wn_scaled = (wn * s[None, :]).astype(np.float32)
        w_kn = np.ascontiguousarray(wn_scaled.T)
        bq, sc, zp = pack_weights_nbits(w_kn, block_size=block_size, bits=bits, symmetric=True)
        deq_kn = dequantize_weights_nbits(bq, sc, zp, K=mid_dim, N=int(wn.shape[0]), block_size=block_size, bits=bits)
        y_hat = (ref_x / s[None, :]) @ deq_kn.astype(np.float64)
        mse = float(np.mean((ref_y - y_hat) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)
            best_s = s

    wp_new = (wp / best_s[:, None]).astype(np.float32)
    wn_new = (wn * best_s[None, :]).astype(np.float32)
    return wp_new, wn_new, best_s.astype(np.float32), best_alpha


def apply_offline_hadamard_rotation(
    src_model_dir: str | Path,
    dst_model_dir: str | Path,
    *,
    hadamard_block: int | None = None,
    rotate_v_heads: bool = True,
    awq_calibrate_ffn: bool = True,
    calib_bits: int = 4,
    calib_block_size: int = 32,
) -> dict:
    src_p = Path(src_model_dir).expanduser().resolve()
    dst_p = Path(dst_model_dir).expanduser().resolve()
    dst_p.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src_p / "config.json").read_text(encoding="utf-8"))

    model_type = str(cfg.get("model_type", "llama")).lower()
    is_gemma = model_type in {"gemma", "gemma2", "gemma3"}
    unit_offset = bool(cfg.get("rmsnorm_unit_offset", is_gemma))
    hidden = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    q_heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg.get("num_key_value_heads", q_heads))
    head_dim = int(cfg.get("head_dim", hidden // q_heads))
    h_blk = largest_pow2_divisor(hidden) if not hadamard_block else int(hadamard_block)
    vh_blk = largest_pow2_divisor(head_dim) if rotate_v_heads else 1

    with SafeTensorsArchive(src_p) as arch:
        p_fx = "model." if "model.embed_tokens.weight" in arch else ""
        has_4_norms = f"{p_fx}layers.0.pre_feedforward_layernorm.weight" in arch
        if has_4_norms:
            raise ValueError("Offline residual Hadamard rotation requires standard 2-norm Pre-LN architecture")

        out_tensors: dict[str, np.ndarray] = {}
        for k in arch.keys():
            out_tensors[k] = arch.get_float32(k, copy=True)

    def _eff_gamma(w_key: str) -> np.ndarray:
        g = out_tensors[w_key].astype(np.float64)
        return (1.0 + g) if unit_offset else g

    def _set_identity_gamma(w_key: str) -> None:
        dt = out_tensors[w_key].dtype
        out_tensors[w_key] = np.zeros_like(out_tensors[w_key], dtype=dt) if unit_offset else np.ones_like(out_tensors[w_key], dtype=dt)

    emb_k = f"{p_fx}embed_tokens.weight"
    lm_k = "lm_head.weight" if "lm_head.weight" in out_tensors else (f"{p_fx}lm_head.weight" if f"{p_fx}lm_head.weight" in out_tensors else None)
    was_tied = bool(cfg.get("tie_word_embeddings", lm_k is None))
    raw_emb = out_tensors[emb_k].astype(np.float64)
    if lm_k is None or was_tied:
        lm_k = "lm_head.weight"
        raw_lm = raw_emb.copy()
        cfg["tie_word_embeddings"] = False
    else:
        raw_lm = out_tensors[lm_k].astype(np.float64)

    out_tensors[emb_k] = fwht_numpy(raw_emb, h_blk).astype(np.float32)

    rotated_layers = 0
    awq_alphas: list[float] = []

    for l_idx in range(n_layers):
        lp = f"{p_fx}layers.{l_idx}."
        g1 = _eff_gamma(f"{lp}input_layernorm.weight")
        _set_identity_gamma(f"{lp}input_layernorm.weight")

        for proj in ("q_proj", "k_proj", "v_proj"):
            wk = f"{lp}self_attn.{proj}.weight"
            w = out_tensors[wk].astype(np.float64) * g1[None, :]
            w = fwht_numpy(w, h_blk)
            out_tensors[wk] = w.astype(np.float32)

        ok = f"{lp}self_attn.o_proj.weight"
        wo = out_tensors[ok].astype(np.float64)
        if vh_blk > 1 and (q_heads % kv_heads == 0):
            wv = out_tensors[f"{lp}self_attn.v_proj.weight"].astype(np.float64).reshape(kv_heads, head_dim, hidden)
            wv = np.transpose(fwht_numpy(np.transpose(wv, (0, 2, 1)), vh_blk), (0, 2, 1))
            out_tensors[f"{lp}self_attn.v_proj.weight"] = wv.reshape(kv_heads * head_dim, hidden).astype(np.float32)
            wo_h = wo.reshape(hidden, q_heads, head_dim)
            wo = fwht_numpy(wo_h, vh_blk).reshape(hidden, q_heads * head_dim)

        wo_rot = fwht_numpy(wo.T, h_blk).T
        out_tensors[ok] = wo_rot.astype(np.float32)
        ob_k = f"{lp}self_attn.o_proj.bias"
        if ob_k in out_tensors:
            out_tensors[ob_k] = fwht_numpy(out_tensors[ob_k].astype(np.float64), h_blk).astype(np.float32)

        g2 = _eff_gamma(f"{lp}post_attention_layernorm.weight")
        _set_identity_gamma(f"{lp}post_attention_layernorm.weight")

        for proj in ("gate_proj", "up_proj"):
            wk = f"{lp}mlp.{proj}.weight"
            w = out_tensors[wk].astype(np.float64) * g2[None, :]
            w = fwht_numpy(w, h_blk)
            out_tensors[wk] = w.astype(np.float32)

        dk = f"{lp}mlp.down_proj.weight"
        wd = fwht_numpy(out_tensors[dk].astype(np.float64).T, h_blk).T
        out_tensors[dk] = wd.astype(np.float32)
        db_k = f"{lp}mlp.down_proj.bias"
        if db_k in out_tensors:
            out_tensors[db_k] = fwht_numpy(out_tensors[db_k].astype(np.float64), h_blk).astype(np.float32)

        if awq_calibrate_ffn and f"{lp}mlp.up_proj.bias" not in out_tensors:
            up_k = f"{lp}mlp.up_proj.weight"
            wp_n, wn_n, _, best_a = calibrate_awq_pair_scales(
                out_tensors[up_k], out_tensors[dk], bits=calib_bits, block_size=calib_block_size
            )
            out_tensors[up_k] = wp_n
            out_tensors[dk] = wn_n
            awq_alphas.append(best_a)

        rotated_layers += 1

    gf = _eff_gamma(f"{p_fx}norm.weight")
    _set_identity_gamma(f"{p_fx}norm.weight")
    out_tensors[lm_k] = fwht_numpy(raw_lm * gf[None, :], h_blk).astype(np.float32)

    _write_safetensors_file(dst_p / "model.safetensors", out_tensors)
    (dst_p / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    for extra_name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.otbpe"):
        sp = src_p / extra_name
        if sp.exists() and sp.resolve() != (dst_p / extra_name).resolve():
            shutil.copy2(sp, dst_p / extra_name)

    return {
        "output_dir": str(dst_p),
        "hadamard_block": h_blk,
        "head_hadamard_block": vh_blk,
        "rotated_layers": rotated_layers,
        "awq_ffn_calibrated": bool(awq_calibrate_ffn),
        "awq_mean_alpha": float(np.mean(awq_alphas)) if awq_alphas else 0.0,
    }


def _parse_otplan_linear_steps(otplan_path: str | Path) -> list[tuple[int, int, int, int]]:
    raw = Path(otplan_path).read_bytes()
    magic, ver, _, n_slots, n_steps, n_in, n_out, n_arena, _, _, _, _ = _HEADER_STRUCT.unpack_from(raw, 0)
    if magic != OTPLAN_MAGIC or ver != OTPLAN_VERSION:
        raise ValueError("Invalid .otplan header for LoRA step inspection")
    hdr_sz = _HEADER_STRUCT.size
    io_sz = _IO_DESC_STRUCT.size
    slot_sz = _SLOT_DESC_STRUCT.size
    step_sz = ctypes.sizeof(CGraphExecStep)
    slots_off = hdr_sz + (n_in + n_out) * io_sz + n_arena * 8
    steps_off = slots_off + n_slots * slot_sz

    slot_shapes: list[tuple[int, ...]] = []
    slot_kinds: list[int] = []
    for s in range(n_slots):
        unpacked = _SLOT_DESC_STRUCT.unpack_from(raw, slots_off + s * slot_sz)
        ndim = int(unpacked[1])
        dims = unpacked[2:10]
        kind = int(unpacked[12])
        slot_shapes.append(tuple(int(dims[d]) for d in range(max(0, min(8, ndim)))))
        slot_kinds.append(kind)

    linear_steps: list[tuple[int, int, int, int]] = []
    occ_counts: dict[tuple[int, int], int] = {}
    for st_idx in range(n_steps):
        st = CGraphExecStep.from_buffer_copy(raw, steps_off + st_idx * step_sz)
        op = int(st.opcode)
        if op not in (GOP_MATMUL_NBITS, GOP_MATMUL, GOP_MATMUL_TRANSB):
            continue
        in0 = int(st.inputs[0])
        in1 = int(st.inputs[1])
        out0 = int(st.outputs[0])
        if in0 < 0 or in1 < 0 or out0 < 0:
            continue
        if slot_kinds[in1] != OTPLAN_STORAGE_CONSTANT_BLOB:
            continue
        in_shp = slot_shapes[in0]
        out_shp = slot_shapes[out0]
        if not in_shp or not out_shp:
            continue
        k_dim = int(in_shp[-1])
        n_dim = int(out_shp[-1])
        occ = occ_counts.get((k_dim, n_dim), 0)
        occ_counts[(k_dim, n_dim)] = occ + 1
        linear_steps.append((st_idx, k_dim, n_dim, occ))
    return linear_steps


def _normalize_ab(a_arr: np.ndarray, b_arr: np.ndarray, k_exp: int | None = None, n_exp: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a_arr, dtype=np.float32)
    b = np.asarray(b_arr, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("LoRA A and B must be 2D matrices")
    if k_exp is not None and a.shape[0] != k_exp and a.shape[1] == k_exp:
        a = a.T
    if n_exp is not None and b.shape[1] != n_exp and b.shape[0] == n_exp:
        b = b.T
    if a.shape[1] != b.shape[0]:
        if a.T.shape[1] == b.T.shape[0]:
            a = a.T
            b = b.T
        else:
            raise ValueError(f"Incompatible LoRA rank shapes A={a.shape}, B={b.shape}")
    return np.ascontiguousarray(a, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32)


def export_lora_to_otlora(
    lora_tensors: dict[str, tuple[np.ndarray, np.ndarray]] | list[dict],
    output_otlora_path: str | Path,
    *,
    base_otplan_path: str | Path | None = None,
    base_config: dict | str | Path | None = None,
    alpha: float | None = None,
    dtype: str = "float32",
    fuse_qkv_gateup: bool = True,
) -> dict:
    dt_str = str(dtype).lower()
    if dt_str not in {"float32", "float16"}:
        raise ValueError("LoRA dtype must be float32 or float16")
    dt_code = DTYPE_MAP[dt_str]
    np_dt = np.float16 if dt_str == "float16" else np.float32

    resolved_entries: list[dict] = []

    if isinstance(lora_tensors, list):
        for item in lora_tensors:
            a, b = _normalize_ab(item["A"], item["B"])
            r = int(a.shape[1])
            eff_alpha = float(item.get("alpha", alpha if alpha is not None else r))
            resolved_entries.append(
                {
                    "step_index": int(item.get("step_index", -1)),
                    "occurrence_index": int(item.get("occurrence_index", -1)),
                    "A": a,
                    "B": b,
                    "scale": float(item.get("scale", eff_alpha / max(1, r))),
                }
            )
    else:
        if base_config is None or base_otplan_path is None:
            raise ValueError("Dict-based named LoRA export requires base_otplan_path and base_config")
        cfg = json.loads(Path(base_config).read_text(encoding="utf-8")) if not isinstance(base_config, dict) else dict(base_config)
        hidden = int(cfg["hidden_size"])
        inter = int(cfg.get("intermediate_size", hidden * 4))
        n_layers = int(cfg["num_hidden_layers"])
        q_heads = int(cfg["num_attention_heads"])
        kv_heads = int(cfg.get("num_key_value_heads", q_heads))
        hd = int(cfg.get("head_dim", hidden // q_heads))
        nq, nkv = q_heads * hd, kv_heads * hd

        clean_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for k, pair in lora_tensors.items():
            ck = k
            for pfx in ("base_model.model.model.", "base_model.model.", "model."):
                if ck.startswith(pfx):
                    ck = ck[len(pfx) :]
                    break
            if ck.endswith(".weight"):
                ck = ck[: -len(".weight")]
            clean_map[ck] = pair

        lin_steps = _parse_otplan_linear_steps(base_otplan_path)
        cursor = 0

        def _next_step_with_kn(k_req: int, n_req: int) -> int:
            nonlocal cursor
            for idx in range(cursor, len(lin_steps)):
                st_i, kd, nd, _ = lin_steps[idx]
                if kd == k_req and nd == n_req:
                    cursor = idx + 1
                    return st_i
            raise ValueError(f"Could not match linear step ({k_req}, {n_req}) in {base_otplan_path}")

        def _combine_horizontal(parts: list[tuple[str, int]], k_in: int) -> tuple[np.ndarray, np.ndarray, float] | None:
            a_list, b_blocks = [], []
            total_cols = sum( ncols for _, ncols in parts )
            active_any = False
            for sub_key, ncols in parts:
                if sub_key in clean_map:
                    a_i, b_i = _normalize_ab(clean_map[sub_key][0], clean_map[sub_key][1], k_in, ncols)
                    r_i = int(a_i.shape[1])
                    sc_i = (float(alpha) / max(1, r_i)) if alpha is not None else 1.0
                    a_list.append(a_i * sc_i)
                    b_blocks.append((b_i, ncols))
                    active_any = True
                else:
                    b_blocks.append((None, ncols))
            if not active_any:
                return None
            a_cat = np.concatenate(a_list, axis=1)
            total_r = int(a_cat.shape[1])
            b_full = np.zeros((total_r, total_cols), dtype=np.float32)
            r_off, c_off = 0, 0
            for b_mat, ncols in b_blocks:
                if b_mat is not None:
                    ri = int(b_mat.shape[0])
                    b_full[r_off : r_off + ri, c_off : c_off + ncols] = b_mat
                    r_off += ri
                c_off += ncols
            return a_cat, b_full, 1.0

        for l_idx in range(n_layers):
            lp = f"layers.{l_idx}."
            if fuse_qkv_gateup:
                st_qkv = _next_step_with_kn(hidden, nq + 2 * nkv)
                comb_qkv = _combine_horizontal(
                    [(f"{lp}self_attn.q_proj", nq), (f"{lp}self_attn.k_proj", nkv), (f"{lp}self_attn.v_proj", nkv)],
                    hidden,
                )
                if comb_qkv is not None:
                    resolved_entries.append({"step_index": st_qkv, "occurrence_index": -1, "A": comb_qkv[0], "B": comb_qkv[1], "scale": comb_qkv[2]})
            else:
                for p_nm, n_out in (("q_proj", nq), ("k_proj", nkv), ("v_proj", nkv)):
                    st_p = _next_step_with_kn(hidden, n_out)
                    key_p = f"{lp}self_attn.{p_nm}"
                    if key_p in clean_map:
                        ai, bi = _normalize_ab(clean_map[key_p][0], clean_map[key_p][1], hidden, n_out)
                        ri = int(ai.shape[1])
                        sci = (float(alpha) / max(1, ri)) if alpha is not None else 1.0
                        resolved_entries.append({"step_index": st_p, "occurrence_index": -1, "A": ai, "B": bi, "scale": sci})

            st_o = _next_step_with_kn(nq, hidden)
            if f"{lp}self_attn.o_proj" in clean_map:
                ao, bo = _normalize_ab(clean_map[f"{lp}self_attn.o_proj"][0], clean_map[f"{lp}self_attn.o_proj"][1], nq, hidden)
                ro = int(ao.shape[1])
                resolved_entries.append({"step_index": st_o, "occurrence_index": -1, "A": ao, "B": bo, "scale": (float(alpha) / max(1, ro)) if alpha is not None else 1.0})

            if fuse_qkv_gateup:
                st_gu = _next_step_with_kn(hidden, 2 * inter)
                comb_gu = _combine_horizontal([(f"{lp}mlp.gate_proj", inter), (f"{lp}mlp.up_proj", inter)], hidden)
                if comb_gu is not None:
                    resolved_entries.append({"step_index": st_gu, "occurrence_index": -1, "A": comb_gu[0], "B": comb_gu[1], "scale": comb_gu[2]})
            else:
                for p_nm in ("gate_proj", "up_proj"):
                    st_p = _next_step_with_kn(hidden, inter)
                    key_p = f"{lp}mlp.{p_nm}"
                    if key_p in clean_map:
                        ai, bi = _normalize_ab(clean_map[key_p][0], clean_map[key_p][1], hidden, inter)
                        ri = int(ai.shape[1])
                        resolved_entries.append({"step_index": st_p, "occurrence_index": -1, "A": ai, "B": bi, "scale": (float(alpha) / max(1, ri)) if alpha is not None else 1.0})

            st_d = _next_step_with_kn(inter, hidden)
            if f"{lp}mlp.down_proj" in clean_map:
                ad, bd = _normalize_ab(clean_map[f"{lp}mlp.down_proj"][0], clean_map[f"{lp}mlp.down_proj"][1], inter, hidden)
                rd = int(ad.shape[1])
                resolved_entries.append({"step_index": st_d, "occurrence_index": -1, "A": ad, "B": bd, "scale": (float(alpha) / max(1, rd)) if alpha is not None else 1.0})

    entry_fmt = "<iiiiiifIQQQQ"
    assert struct.calcsize(entry_fmt) == 64
    hdr_fmt = "<8sIIIfQ32s"
    assert struct.calcsize(hdr_fmt) == 64

    blob_parts: list[bytes] = []
    blob_cursor = 0
    entry_bytes = bytearray()
    def_rank = int(resolved_entries[0]["A"].shape[1]) if resolved_entries else 0
    def_alpha = float(alpha if alpha is not None else def_rank)

    for ent in resolved_entries:
        a_c = np.ascontiguousarray(ent["A"], dtype=np_dt)
        b_c = np.ascontiguousarray(ent["B"], dtype=np_dt)
        k_d, r_d = int(a_c.shape[0]), int(a_c.shape[1])
        n_d = int(b_c.shape[1])
        a_raw = a_raw_bytes = a_c.tobytes()
        pad_a = (16 - (len(a_raw_bytes) % 16)) % 16
        a_off = blob_cursor
        blob_parts.append(a_raw)
        if pad_a:
            blob_parts.append(b"\x00" * pad_a)
        blob_cursor += len(a_raw) + pad_a

        b_raw = b_c.tobytes()
        pad_b = (16 - (len(b_raw) % 16)) % 16
        b_off = blob_cursor
        blob_parts.append(b_raw)
        if pad_b:
            blob_parts.append(b"\x00" * pad_b)
        blob_cursor += len(b_raw) + pad_b

        entry_bytes.extend(
            struct.pack(
                entry_fmt,
                int(ent["step_index"]),
                int(ent["occurrence_index"]),
                k_d,
                n_d,
                r_d,
                int(dt_code),
                float(ent["scale"]),
                0,
                a_off,
                b_off,
                0,
                0,
            )
        )

    pre_blob_len = 64 + len(entry_bytes)
    align_pad = (64 - (pre_blob_len % 64)) % 64
    hdr = struct.pack(hdr_fmt, OTLORA_MAGIC, OTLORA_VERSION, len(resolved_entries), def_rank, def_alpha, blob_cursor, b"\x00" * 32)

    out_p = Path(output_otlora_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as f:
        f.write(hdr)
        f.write(entry_bytes)
        if align_pad:
            f.write(b"\x00" * align_pad)
        for bp in blob_parts:
            f.write(bp)

    return {
        "path": str(out_p),
        "num_entries": len(resolved_entries),
        "dtype": dt_str,
        "blob_bytes": blob_cursor,
        "file_bytes": int(out_p.stat().st_size),
    }
