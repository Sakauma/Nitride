from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

import nn
from nn import Graph, Tensor
from nn.Operators import ADD as Add, Constant, Erf, LayerNormalization, MUL as Mul, MatMul, Pow, TANH as Tanh
from nn.arch_ops import FlashAttention
from nn.hf_converter import SafeTensorsArchive, convert_hf_safetensors_to_otplan
from nn.llm_tools import build_rope_cos_sin_cache
from nn.otplan import OTPlanSession, export_graph_to_otplan
from nn.vlm_ops import DARTVisualPrune, MultimodalRoPE, QwenPatchEmbed3D, VisionTokenMerge, emit_vision_linear_op, normalize_vision_quant_mode


QWEN_VISION_START_ID = 248053
QWEN_VISION_END_ID = 248054
QWEN_IMAGE_TOKEN_ID = 248056
QWEN_VIDEO_TOKEN_ID = 248057


def _bilinear_resize_chw(chw: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    c, in_h, in_w = chw.shape
    if in_h == out_h and in_w == out_w:
        return np.ascontiguousarray(chw, dtype=np.float32)
    ys = np.linspace(0.0, max(0.0, float(in_h - 1)), out_h, dtype=np.float32) if out_h > 1 else np.zeros((1,), dtype=np.float32)
    xs = np.linspace(0.0, max(0.0, float(in_w - 1)), out_w, dtype=np.float32) if out_w > 1 else np.zeros((1,), dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0.astype(np.float32))[:, None]
    wx = (xs - x0.astype(np.float32))[None, :]
    out = np.empty((c, out_h, out_w), dtype=np.float32)
    for ch in range(c):
        plane = chw[ch]
        v00 = plane[y0[:, None], x0[None, :]]
        v01 = plane[y0[:, None], x1[None, :]]
        v10 = plane[y1[:, None], x0[None, :]]
        v11 = plane[y1[:, None], x1[None, :]]
        out[ch] = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11)
    return np.ascontiguousarray(out, dtype=np.float32)


def smart_resize_hw(
    height: int,
    width: int,
    *,
    factor: int = 32,
    min_pixels: int = 1024,
    max_pixels: int = 1048576,
) -> tuple[int, int]:
    if height <= 0 or width <= 0 or factor <= 0:
        raise ValueError("Invalid height, width, or factor for smart_resize_hw")
    h_bar = max(factor, int(round(height / factor)) * factor)
    w_bar = max(factor, int(round(width / factor)) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / float(max_pixels))
        h_bar = max(factor, int(math.floor((height / beta) / factor)) * factor)
        w_bar = max(factor, int(math.floor((width / beta) / factor)) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / float(height * width))
        h_bar = max(factor, int(math.ceil((height * beta) / factor)) * factor)
        w_bar = max(factor, int(math.ceil((width * beta) / factor)) * factor)
    return int(h_bar), int(w_bar)


def build_vit_2d_rotary_pos_ids(grid_thw: tuple[int, int, int], spatial_merge_size: int = 2) -> np.ndarray:
    gt, gh, gw = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
    ms = int(spatial_merge_size)
    if gt <= 0 or gh <= 0 or gw <= 0 or (gh % ms) != 0 or (gw % ms) != 0:
        raise ValueError(f"Invalid grid_thw={grid_thw} for spatial_merge_size={ms}")
    n_patches = gt * gh * gw
    pos = np.zeros((3, 1, n_patches), dtype=np.int64)
    hb = gh // ms
    wb = gw // ms
    idx = 0
    for tt in range(gt):
        for bh in range(hb):
            for bw in range(wb):
                for mh in range(ms):
                    for mw in range(ms):
                        ih = bh * ms + mh
                        iw = bw * ms + mw
                        pos[0, 0, idx] = tt
                        pos[1, 0, idx] = ih
                        pos[2, 0, idx] = iw
                        idx += 1
    return pos


class QwenVLMediaProcessor:
    def __init__(
        self,
        *,
        patch_size: int = 16,
        temporal_patch_size: int = 2,
        spatial_merge_size: int = 2,
        min_pixels: int | None = None,
        max_pixels: int = 1048576,
        mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        std: tuple[float, float, float] = (0.5, 0.5, 0.5),
    ):
        self.patch_size = int(patch_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.spatial_merge_size = int(spatial_merge_size)
        self.factor = self.patch_size * self.spatial_merge_size
        self.min_pixels = int(min_pixels) if min_pixels is not None else (self.factor * self.factor)
        self.max_pixels = int(max_pixels)
        self.mean = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)

    def _to_chw_float(self, img: np.ndarray) -> np.ndarray:
        arr = np.asarray(img)
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D image array, got shape {arr.shape}")
        is_u8 = arr.dtype == np.uint8
        f_arr = arr.astype(np.float32)
        if is_u8 or float(np.max(f_arr)) > 2.0:
            f_arr = f_arr / 255.0
        if f_arr.shape[0] == 3 and f_arr.shape[2] != 3:
            chw = f_arr
        elif f_arr.shape[2] == 3:
            chw = np.transpose(f_arr, (2, 0, 1))
        else:
            chw = f_arr
        return np.ascontiguousarray(chw, dtype=np.float32)

    def preprocess_image(
        self,
        image: np.ndarray,
        *,
        target_hw: tuple[int, int] | None = None,
        normalize: bool = True,
    ) -> dict:
        chw = self._to_chw_float(image)
        _, in_h, in_w = chw.shape
        if target_hw is not None:
            out_h, out_w = int(target_hw[0]), int(target_hw[1])
            if (out_h % self.factor) != 0 or (out_w % self.factor) != 0:
                raise ValueError(f"target_hw {target_hw} must be divisible by factor={self.factor}")
        else:
            out_h, out_w = smart_resize_hw(
                in_h,
                in_w,
                factor=self.factor,
                min_pixels=self.min_pixels,
                max_pixels=self.max_pixels,
            )
        resized = _bilinear_resize_chw(chw, out_h, out_w)
        if normalize:
            resized = (resized - self.mean) / self.std
        frames = np.ascontiguousarray(resized[None, :, :, :], dtype=np.float32)
        gh = out_h // self.patch_size
        gw = out_w // self.patch_size
        grid_thw = (1, gh, gw)
        merged_thw = (1, gh // self.spatial_merge_size, gw // self.spatial_merge_size)
        return {
            "frames": frames,
            "grid_thw": grid_thw,
            "merged_thw": merged_thw,
            "num_patches": gh * gw,
            "num_merged_tokens": merged_thw[1] * merged_thw[2],
            "vit_pos_ids": build_vit_2d_rotary_pos_ids(grid_thw, self.spatial_merge_size),
        }

    def preprocess_video(
        self,
        video_frames: np.ndarray | list[np.ndarray],
        *,
        target_hw: tuple[int, int] | None = None,
        max_pixels_per_frame: int | None = None,
        normalize: bool = True,
    ) -> dict:
        if isinstance(video_frames, list):
            chw_list = [self._to_chw_float(fr) for fr in video_frames]
        else:
            va = np.asarray(video_frames)
            if va.ndim != 4:
                raise ValueError(f"Expected 4D video array, got shape {va.shape}")
            chw_list = [self._to_chw_float(va[t]) for t in range(va.shape[0])]
        if not chw_list:
            raise ValueError("Empty video_frames")
        while (len(chw_list) % self.temporal_patch_size) != 0:
            chw_list.append(chw_list[-1].copy())
        _, in_h, in_w = chw_list[0].shape
        eff_max_px = int(max_pixels_per_frame) if max_pixels_per_frame is not None else self.max_pixels
        if target_hw is not None:
            out_h, out_w = int(target_hw[0]), int(target_hw[1])
            if (out_h % self.factor) != 0 or (out_w % self.factor) != 0:
                raise ValueError(f"target_hw {target_hw} must be divisible by factor={self.factor}")
        else:
            out_h, out_w = smart_resize_hw(
                in_h,
                in_w,
                factor=self.factor,
                min_pixels=self.min_pixels,
                max_pixels=eff_max_px,
            )
        proc = []
        for fr in chw_list:
            r = _bilinear_resize_chw(fr, out_h, out_w)
            if normalize:
                r = (r - self.mean) / self.std
            proc.append(r)
        frames = np.ascontiguousarray(np.stack(proc, axis=0), dtype=np.float32)
        gt = frames.shape[0] // self.temporal_patch_size
        gh = out_h // self.patch_size
        gw = out_w // self.patch_size
        grid_thw = (gt, gh, gw)
        merged_thw = (gt, gh // self.spatial_merge_size, gw // self.spatial_merge_size)
        return {
            "frames": frames,
            "grid_thw": grid_thw,
            "merged_thw": merged_thw,
            "num_patches": gt * gh * gw,
            "num_merged_tokens": gt * merged_thw[1] * merged_thw[2],
            "vit_pos_ids": build_vit_2d_rotary_pos_ids(grid_thw, self.spatial_merge_size),
        }


def prune_visual_tokens_dart(
    vis_tokens: np.ndarray,
    *,
    keep_ratio: float = 0.5,
    keep_tokens: int | None = None,
    num_pivots: int = 4,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.ascontiguousarray(vis_tokens, dtype=np.float32)
    squeeze_b = False
    if arr.ndim == 2:
        arr = arr[None, :, :]
        squeeze_b = True
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D vis_tokens, got {vis_tokens.shape}")
    b, n, d = arr.shape
    if keep_tokens is not None:
        k = max(1, min(n, int(keep_tokens)))
    else:
        ratio = float(keep_ratio)
        if ratio >= 1.0:
            idx_full = np.broadcast_to(np.arange(n, dtype=np.int64)[None, :], (b, n)).copy()
            return (arr[0] if squeeze_b else arr), (idx_full[0] if squeeze_b else idx_full)
        k = max(1, min(n, int(math.floor(n * max(0.0, ratio) + 0.5))))

    prev_dev = nn.get_default_device()
    try:
        nn.set_default_device(device)
        op = DARTVisualPrune(["vis"], ["pruned", "idx"], keep_tokens=k, num_pivots=num_pivots, dtype="float32")
        res = op.forward(Tensor(*arr.shape, dtype="float32", data=arr))["tensor"]
        pruned_arr = np.ascontiguousarray(res[0].data, dtype=np.float32)
        kept_idx = np.ascontiguousarray(res[1].data, dtype=np.int64)
    finally:
        nn.set_default_device(prev_dev)

    if squeeze_b:
        return pruned_arr[0], kept_idx[0]
    return pruned_arr, kept_idx


def build_qwen_vl_mrope_position_ids(
    token_ids: list[int] | np.ndarray,
    media_specs: list[dict],
    *,
    image_token_id: int = QWEN_IMAGE_TOKEN_ID,
    video_token_id: int = QWEN_VIDEO_TOKEN_ID,
) -> np.ndarray:
    ids = [int(t) for t in np.asarray(token_ids, dtype=np.int64).reshape(-1).tolist()]
    media_toks = {int(image_token_id), int(video_token_id)}
    pos_list: list[tuple[int, int, int]] = []
    cur_pos = 0
    m_cursor = 0
    i = 0
    while i < len(ids):
        if ids[i] in media_toks and m_cursor < len(media_specs):
            run_tok = ids[i]
            run_end = i
            while run_end < len(ids) and ids[run_end] == run_tok:
                run_end += 1
            spec = media_specs[m_cursor]
            m_cursor += 1
            gt, mh, mw = map(int, spec["merged_thw"])
            raw_total = gt * mh * mw
            kept_idx = spec.get("kept_indices", None)
            if kept_idx is None:
                indices = list(range(min(run_end - i, raw_total)))
            else:
                indices = [int(v) for v in np.asarray(kept_idx, dtype=np.int64).reshape(-1).tolist()]
                indices = indices[: (run_end - i)]
            sp_area = mh * mw
            for flat_idx in indices:
                tt = flat_idx // sp_area
                rem = flat_idx % sp_area
                hh = rem // mw
                ww = rem % mw
                pos_list.append((cur_pos + tt, cur_pos + hh, cur_pos + ww))
            cur_pos += max(gt, mh, mw)
            i = run_end
        else:
            pos_list.append((cur_pos, cur_pos, cur_pos))
            cur_pos += 1
            i += 1
    out = np.zeros((3, 1, len(pos_list)), dtype=np.int64)
    for idx, (pt, ph, pw) in enumerate(pos_list):
        out[0, 0, idx] = pt
        out[1, 0, idx] = ph
        out[2, 0, idx] = pw
    return out


def _append_gelu_tanh(ops: list, in_name: str, out_name: str, pfx: str) -> None:
    c_half = Constant([], [f"{pfx}_half"], value=np.array([0.5], dtype=np.float32), dtype="float32")
    c_one = Constant([], [f"{pfx}_one"], value=np.array([1.0], dtype=np.float32), dtype="float32")
    c_three = Constant([], [f"{pfx}_three"], value=np.array([3.0], dtype=np.float32), dtype="float32")
    c_coef = Constant([], [f"{pfx}_coef"], value=np.array([0.044715], dtype=np.float32), dtype="float32")
    c_k = Constant([], [f"{pfx}_k"], value=np.array([math.sqrt(2.0 / math.pi)], dtype=np.float32), dtype="float32")
    ops.extend([c_half, c_one, c_three, c_coef, c_k])
    ops.append(Pow([in_name, f"{pfx}_three"], [f"{pfx}_x3"], dtype="float32"))
    ops.append(Mul([f"{pfx}_x3", f"{pfx}_coef"], [f"{pfx}_cx3"], dtype="float32"))
    ops.append(Add([in_name, f"{pfx}_cx3"], [f"{pfx}_inner"], dtype="float32"))
    ops.append(Mul([f"{pfx}_inner", f"{pfx}_k"], [f"{pfx}_arg"], dtype="float32"))
    ops.append(Tanh([f"{pfx}_arg"], [f"{pfx}_th"], dtype="float32"))
    ops.append(Add([f"{pfx}_th", f"{pfx}_one"], [f"{pfx}_th1"], dtype="float32"))
    ops.append(Mul([in_name, f"{pfx}_half"], [f"{pfx}_xh"], dtype="float32"))
    ops.append(Mul([f"{pfx}_xh", f"{pfx}_th1"], [out_name], dtype="float32"))


def _append_gelu_erf(ops: list, in_name: str, out_name: str, pfx: str) -> None:
    c_half = Constant([], [f"{pfx}_half"], value=np.array([0.5], dtype=np.float32), dtype="float32")
    c_one = Constant([], [f"{pfx}_one"], value=np.array([1.0], dtype=np.float32), dtype="float32")
    c_inv = Constant([], [f"{pfx}_inv"], value=np.array([1.0 / math.sqrt(2.0)], dtype=np.float32), dtype="float32")
    ops.extend([c_half, c_one, c_inv])
    ops.append(Mul([in_name, f"{pfx}_inv"], [f"{pfx}_xs"], dtype="float32"))
    ops.append(Erf([f"{pfx}_xs"], [f"{pfx}_ef"], dtype="float32"))
    ops.append(Add([f"{pfx}_ef", f"{pfx}_one"], [f"{pfx}_ef1"], dtype="float32"))
    ops.append(Mul([in_name, f"{pfx}_half"], [f"{pfx}_xh"], dtype="float32"))
    ops.append(Mul([f"{pfx}_xh", f"{pfx}_ef1"], [out_name], dtype="float32"))


def _sim_ln_samples(ln_w: np.ndarray, ln_b: np.ndarray, seed: int, n_samples: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = int(ln_w.size)
    z = rng.standard_normal((n_samples, d))
    z = (z - np.mean(z, axis=-1, keepdims=True)) / np.sqrt(np.var(z, axis=-1, keepdims=True) + 1e-6)
    return (z * np.asarray(ln_w, dtype=np.float64)[None, :] + np.asarray(ln_b, dtype=np.float64)[None, :]).astype(np.float32)


def _sim_gelu_np(x: np.ndarray, use_tanh: bool) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    if use_tanh:
        return (0.5 * x64 * (1.0 + np.tanh(0.7978845608028654 * (x64 + 0.044715 * (x64 ** 3))))).astype(np.float32)
    from scipy.special import erf as sp_erf
    return (0.5 * x64 * (1.0 + sp_erf(x64 * (1.0 / math.sqrt(2.0))))).astype(np.float32)


def export_qwen_vl_vision_tower_to_otplan(
    output_otplan_path: str | Path,
    weights: dict[str, np.ndarray],
    *,
    depth: int = 2,
    hidden_size: int = 64,
    num_heads: int = 4,
    intermediate_size: int = 192,
    out_hidden_size: int = 128,
    in_channels: int = 3,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    spatial_merge_size: int = 2,
    base_grid_h: int = 0,
    hidden_act: str = "gelu_pytorch_tanh",
    rope_theta: float = 10000.0,
    max_temporal_frames: int = 8,
    max_image_h: int = 128,
    max_image_w: int = 128,
    ln_eps: float = 1e-6,
    vision_quant_mode: str = "fp32",
    vision_quant_group_size: int = 32,
    vision_hadamard_block: int = 0,
    vision_tc_mode: str = "auto",
) -> dict:
    if hidden_size % num_heads != 0:
        raise ValueError(f"hidden_size={hidden_size} must be divisible by num_heads={num_heads}")
    head_dim = hidden_size // num_heads
    if (head_dim % 4) != 0:
        raise ValueError(f"ViT head_dim={head_dim} must be divisible by 4 for 2D Axial RoPE")
    factor = patch_size * spatial_merge_size
    if (max_image_h % factor) != 0 or (max_image_w % factor) != 0:
        raise ValueError(f"max_image_hw=({max_image_h}, {max_image_w}) must be divisible by {factor}")
    if max_temporal_frames != 1 and (max_temporal_frames % temporal_patch_size) != 0:
        raise ValueError("max_temporal_frames must be 1 or divisible by temporal_patch_size")

    max_gt = 1 if max_temporal_frames == 1 else (max_temporal_frames // temporal_patch_size)
    max_gh = max_image_h // patch_size
    max_gw = max_image_w // patch_size
    max_patches = max_gt * max_gh * max_gw
    max_grid_coord = max(64, max_gh * 2, max_gw * 2)

    rhalf = head_dim // 2
    sec_h = rhalf // 2
    sec_w = rhalf - sec_h
    cos_2d, sin_2d = build_rope_cos_sin_cache(max_grid_coord, head_dim, base=rope_theta)

    ops: list = []

    qmode = normalize_vision_quant_mode(vision_quant_mode)
    pw_dt = "bfloat16" if qmode == "bf16_tc" else ("float16" if qmode not in ("fp32", "fp32_fused") else "float32")

    def add_c(name: str, arr: np.ndarray | Tensor, dt: str = "float32") -> str:
        raw_arr = arr.data if isinstance(arr, Tensor) else arr
        np_dt = np.float16 if dt == "float16" else np.float32
        c = Constant([], [name], value=np.ascontiguousarray(raw_arr, dtype=np_dt), dtype=dt)
        c.name = f"c_{name}"
        ops.append(c)
        return name

    pw_name = add_c("patch_w", weights["patch_weight"], dt=pw_dt)
    pb_name = add_c("patch_b", weights["patch_bias"]) if "patch_bias" in weights and weights["patch_bias"] is not None else ""
    pos_name = add_c("base_pos", weights["pos_embed"]) if "pos_embed" in weights and weights["pos_embed"] is not None else ""
    cos_name = add_c("vit_cos", cos_2d)
    sin_name = add_c("vit_sin", sin_2d)

    pe_inputs = ["frames", pw_name]
    if pb_name or pos_name:
        pe_inputs.append(pb_name)
    if pos_name:
        pe_inputs.append(pos_name)

    ops.append(
        QwenPatchEmbed3D(
            pe_inputs,
            ["h_0"],
            temporal_patch_size=temporal_patch_size,
            patch_h=patch_size,
            patch_w=patch_size,
            spatial_merge_size=spatial_merge_size,
            base_grid_h=base_grid_h,
            dtype="float32",
        )
    )

    use_tanh_gelu = "tanh" in str(hidden_act).lower()
    act_str = "gelu_tanh" if use_tanh_gelu else "gelu_erf"
    cur_h = "h_0"
    for l_idx in range(depth):
        pfx = f"blocks.{l_idx}."
        w_ln1 = weights[f"{pfx}norm1.weight"]
        b_ln1 = weights[f"{pfx}norm1.bias"]
        ln1_w = add_c(f"l{l_idx}_ln1_w", w_ln1)
        ln1_b = add_c(f"l{l_idx}_ln1_b", b_ln1)
        ops.append(LayerNormalization([cur_h, ln1_w, ln1_b], [f"l{l_idx}_n1"], axis=-1, epsilon=ln_eps))

        n1_sim = _sim_ln_samples(w_ln1, b_ln1, 20261223 + l_idx * 11) if "awq" in qmode else None
        bq_arr = weights.get(f"{pfx}attn.bq")
        bk_arr = weights.get(f"{pfx}attn.bk")
        bv_arr = weights.get(f"{pfx}attn.bv")
        q_in, k_in, v_in = f"l{l_idx}_qin", f"l{l_idx}_kin", f"l{l_idx}_vin"
        emit_vision_linear_op(
            ops, f"l{l_idx}_n1", weights[f"{pfx}attn.wq"], bq_arr, q_in, f"l{l_idx}_q",
            quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block,
            act_mode="none", tc_mode=vision_tc_mode, act_samples=n1_sim,
        )
        emit_vision_linear_op(
            ops, f"l{l_idx}_n1", weights[f"{pfx}attn.wk"], bk_arr, k_in, f"l{l_idx}_k",
            quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block,
            act_mode="none", tc_mode=vision_tc_mode, act_samples=n1_sim,
        )
        emit_vision_linear_op(
            ops, f"l{l_idx}_n1", weights[f"{pfx}attn.wv"], bv_arr, v_in, f"l{l_idx}_v",
            quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block,
            act_mode="none", tc_mode=vision_tc_mode, act_samples=n1_sim,
        )

        ops.append(
            MultimodalRoPE(
                [q_in, cos_name, sin_name, "vit_pos_ids"],
                [f"l{l_idx}_qr"],
                num_heads=num_heads,
                mrope_section=(0, sec_h, sec_w),
                interleaved=0,
                freq_interleaved=1,
                dtype="float32",
            )
        )
        ops.append(
            MultimodalRoPE(
                [k_in, cos_name, sin_name, "vit_pos_ids"],
                [f"l{l_idx}_kr"],
                num_heads=num_heads,
                mrope_section=(0, sec_h, sec_w),
                interleaved=0,
                freq_interleaved=1,
                dtype="float32",
            )
        )
        ops.append(
            FlashAttention(
                [f"l{l_idx}_qr", f"l{l_idx}_kr", v_in],
                [f"l{l_idx}_fa"],
                q_num_heads=num_heads,
                kv_num_heads=num_heads,
                is_causal=0,
                dtype="float32",
            )
        )
        fa_sim = None
        if n1_sim is not None:
            fa_sim = (n1_sim @ np.asarray(weights[f"{pfx}attn.wv"], dtype=np.float32))
            if bv_arr is not None:
                fa_sim = fa_sim + np.asarray(bv_arr, dtype=np.float32)[None, :]
        ao_name = f"l{l_idx}_ao"
        emit_vision_linear_op(
            ops, f"l{l_idx}_fa", weights[f"{pfx}attn.wo"], weights.get(f"{pfx}attn.bo"), ao_name, f"l{l_idx}_o",
            quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block,
            act_mode="none", tc_mode=vision_tc_mode, act_samples=fa_sim,
        )
        ops.append(Add([cur_h, ao_name], [f"l{l_idx}_r1"], dtype="float32"))

        w_ln2 = weights[f"{pfx}norm2.weight"]
        b_ln2 = weights[f"{pfx}norm2.bias"]
        ln2_w = add_c(f"l{l_idx}_ln2_w", w_ln2)
        ln2_b = add_c(f"l{l_idx}_ln2_b", b_ln2)
        ops.append(LayerNormalization([f"l{l_idx}_r1", ln2_w, ln2_b], [f"l{l_idx}_n2"], axis=-1, epsilon=ln_eps))

        n2_sim = _sim_ln_samples(w_ln2, b_ln2, 20261301 + l_idx * 13) if "awq" in qmode else None
        fc1_b_arr = weights.get(f"{pfx}mlp.fc1.bias")
        emit_vision_linear_op(
            ops, f"l{l_idx}_n2", weights[f"{pfx}mlp.fc1.weight"], fc1_b_arr, f"l{l_idx}_act", f"l{l_idx}_fc1",
            quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block,
            act_mode=act_str, tc_mode=vision_tc_mode, act_samples=n2_sim,
        )
        act_sim = None
        if n2_sim is not None:
            pre_fc1 = n2_sim @ np.asarray(weights[f"{pfx}mlp.fc1.weight"], dtype=np.float32)
            if fc1_b_arr is not None:
                pre_fc1 = pre_fc1 + np.asarray(fc1_b_arr, dtype=np.float32)[None, :]
            act_sim = _sim_gelu_np(pre_fc1, use_tanh_gelu)
        ff2_out = f"l{l_idx}_ff2"
        emit_vision_linear_op(
            ops, f"l{l_idx}_act", weights[f"{pfx}mlp.fc2.weight"], weights.get(f"{pfx}mlp.fc2.bias"), ff2_out, f"l{l_idx}_fc2",
            quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block,
            act_mode="none", tc_mode=vision_tc_mode, act_samples=act_sim,
        )

        nxt_h = f"h_{l_idx + 1}"
        ops.append(Add([f"l{l_idx}_r1", ff2_out], [nxt_h], dtype="float32"))
        cur_h = nxt_h

    w_mln = weights["merger.ln_q.weight"]
    b_mln = weights["merger.ln_q.bias"]
    mln_w = add_c("merger_ln_w", w_mln)
    mln_b = add_c("merger_ln_b", b_mln)
    ops.append(LayerNormalization([cur_h, mln_w, mln_b], ["vit_normed"], axis=-1, epsilon=ln_eps))
    ops.append(
        VisionTokenMerge(
            ["vit_normed"],
            ["vit_merged"],
            grid_h=0,
            grid_w=0,
            merge_h=spatial_merge_size,
            merge_w=spatial_merge_size,
            mode="concat",
            dtype="float32",
        )
    )
    m_sim = None
    m_act_sim = None
    if "awq" in qmode:
        ms2 = spatial_merge_size * spatial_merge_size
        sub_ln = _sim_ln_samples(w_mln, b_mln, 20261501, n_samples=64 * ms2)
        m_sim = sub_ln.reshape(64, -1)
        m_pre = m_sim @ np.asarray(weights["merger.mlp.0.weight"], dtype=np.float32) + np.asarray(weights["merger.mlp.0.bias"], dtype=np.float32)[None, :]
        m_act_sim = _sim_gelu_np(m_pre, use_tanh_gelu)
    emit_vision_linear_op(
        ops, "vit_merged", weights["merger.mlp.0.weight"], weights["merger.mlp.0.bias"], "m_act", "merger_fc1",
        quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block,
        act_mode=act_str, tc_mode=vision_tc_mode, act_samples=m_sim,
    )
    emit_vision_linear_op(
        ops, "m_act", weights["merger.mlp.2.weight"], weights["merger.mlp.2.bias"], "vision_embeds", "merger_fc2",
        quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block,
        act_mode="none", tc_mode=vision_tc_mode, act_samples=m_act_sim,
    )

    g = Graph(ops, ["frames", "vit_pos_ids"], ["vision_embeds"], optimize_ir=False)
    sample_frames = Tensor(max_temporal_frames, in_channels, max_image_h, max_image_w, dtype="float32")
    sample_pos = Tensor(3, 1, max_patches, dtype="int64", data=np.zeros((3, 1, max_patches), dtype=np.int64))
    meta = export_graph_to_otplan(g, output_otplan_path, sample_frames, sample_pos)
    return {
        "depth": depth,
        "hidden_size": hidden_size,
        "num_heads": num_heads,
        "intermediate_size": intermediate_size,
        "out_hidden_size": out_hidden_size,
        "patch_size": patch_size,
        "temporal_patch_size": temporal_patch_size,
        "spatial_merge_size": spatial_merge_size,
        "max_patches": max_patches,
        "max_merged_tokens": max_patches // (spatial_merge_size * spatial_merge_size),
        "vision_quant_mode": qmode,
        "vision_quant_group_size": int(vision_quant_group_size),
        "vision_hadamard_block": int(vision_hadamard_block),
        "otplan": meta,
    }


def convert_hf_qwen_vision_tower_to_otplan(
    model_dir: str | Path,
    output_otplan_path: str | Path,
    *,
    max_temporal_frames: int = 8,
    max_image_h: int = 128,
    max_image_w: int = 128,
    vision_quant_mode: str = "fp32",
    vision_quant_group_size: int = 32,
    vision_hadamard_block: int = 0,
    vision_tc_mode: str = "auto",
) -> dict:
    src = Path(model_dir).expanduser().resolve()
    cfg_raw = json.loads((src / "config.json").read_text(encoding="utf-8"))
    vcfg = dict(cfg_raw.get("vision_config") or cfg_raw)
    tcfg = dict(cfg_raw.get("text_config") or cfg_raw)

    depth = int(vcfg.get("depth", vcfg.get("num_hidden_layers", 27)))
    D = int(vcfg.get("hidden_size", vcfg.get("embed_dim", 1152)))
    heads = int(vcfg.get("num_heads", vcfg.get("num_attention_heads", 16)))
    inter = int(vcfg.get("intermediate_size", D * 4))
    out_D = int(vcfg.get("out_hidden_size", tcfg.get("hidden_size", D)))
    in_ch = int(vcfg.get("in_channels", 3))
    ps = int(vcfg.get("patch_size", 16))
    pt = int(vcfg.get("temporal_patch_size", 2))
    ms = int(vcfg.get("spatial_merge_size", 2))
    act = str(vcfg.get("hidden_act", "gelu_pytorch_tanh"))

    with SafeTensorsArchive(src) as arch:
        def pick(*cands: str) -> str | None:
            for c in cands:
                if c in arch:
                    return c
            return None

        pfx = ""
        for cand_p in ("visual.", "model.visual.", "vision_tower.", ""):
            if f"{cand_p}patch_embed.proj.weight" in arch:
                pfx = cand_p
                break

        w_dict: dict[str, np.ndarray] = {}
        w_dict["patch_weight"] = arch.get_float32(f"{pfx}patch_embed.proj.weight")
        pb_k = pick(f"{pfx}patch_embed.proj.bias")
        if pb_k:
            w_dict["patch_bias"] = arch.get_float32(pb_k)
        pe_k = pick(f"{pfx}pos_embed.weight", f"{pfx}pos_embed")
        if pe_k:
            w_dict["pos_embed"] = arch.get_float32(pe_k)

        for l_i in range(depth):
            bp = f"{pfx}blocks.{l_i}."
            dp = f"blocks.{l_i}."
            w_dict[f"{dp}norm1.weight"] = arch.get_float32(f"{bp}norm1.weight")
            w_dict[f"{dp}norm1.bias"] = arch.get_float32(f"{bp}norm1.bias")
            qkv_k = pick(f"{bp}attn.qkv.weight")
            if qkv_k:
                qkv_w = arch.get_float32(qkv_k)
                wq, wk, wv = np.split(qkv_w, 3, axis=0)
                w_dict[f"{dp}attn.wq"] = np.ascontiguousarray(wq.T)
                w_dict[f"{dp}attn.wk"] = np.ascontiguousarray(wk.T)
                w_dict[f"{dp}attn.wv"] = np.ascontiguousarray(wv.T)
                qkv_bk = pick(f"{bp}attn.qkv.bias")
                if qkv_bk:
                    bq, bk, bv = np.split(arch.get_float32(qkv_bk), 3, axis=0)
                    w_dict[f"{dp}attn.bq"] = np.ascontiguousarray(bq)
                    w_dict[f"{dp}attn.bk"] = np.ascontiguousarray(bk)
                    w_dict[f"{dp}attn.bv"] = np.ascontiguousarray(bv)
            else:
                w_dict[f"{dp}attn.wq"] = np.ascontiguousarray(arch.get_float32(f"{bp}attn.q_proj.weight").T)
                w_dict[f"{dp}attn.wk"] = np.ascontiguousarray(arch.get_float32(f"{bp}attn.k_proj.weight").T)
                w_dict[f"{dp}attn.wv"] = np.ascontiguousarray(arch.get_float32(f"{bp}attn.v_proj.weight").T)
                if f"{bp}attn.q_proj.bias" in arch:
                    w_dict[f"{dp}attn.bq"] = arch.get_float32(f"{bp}attn.q_proj.bias")
                    w_dict[f"{dp}attn.bk"] = arch.get_float32(f"{bp}attn.k_proj.bias")
                    w_dict[f"{dp}attn.bv"] = arch.get_float32(f"{bp}attn.v_proj.bias")

            proj_k = pick(f"{bp}attn.proj.weight", f"{bp}attn.o_proj.weight")
            w_dict[f"{dp}attn.wo"] = np.ascontiguousarray(arch.get_float32(proj_k).T)
            proj_bk = pick(f"{bp}attn.proj.bias", f"{bp}attn.o_proj.bias")
            if proj_bk:
                w_dict[f"{dp}attn.bo"] = arch.get_float32(proj_bk)

            w_dict[f"{dp}norm2.weight"] = arch.get_float32(f"{bp}norm2.weight")
            w_dict[f"{dp}norm2.bias"] = arch.get_float32(f"{bp}norm2.bias")
            fc1_k = pick(f"{bp}mlp.linear_fc1.weight", f"{bp}mlp.fc1.weight")
            fc2_k = pick(f"{bp}mlp.linear_fc2.weight", f"{bp}mlp.fc2.weight")
            w_dict[f"{dp}mlp.fc1.weight"] = np.ascontiguousarray(arch.get_float32(fc1_k).T)
            w_dict[f"{dp}mlp.fc2.weight"] = np.ascontiguousarray(arch.get_float32(fc2_k).T)
            fc1_bk = pick(f"{bp}mlp.linear_fc1.bias", f"{bp}mlp.fc1.bias")
            fc2_bk = pick(f"{bp}mlp.linear_fc2.bias", f"{bp}mlp.fc2.bias")
            if fc1_bk:
                w_dict[f"{dp}mlp.fc1.bias"] = arch.get_float32(fc1_bk)
            if fc2_bk:
                w_dict[f"{dp}mlp.fc2.bias"] = arch.get_float32(fc2_bk)

        lnq_wk = pick(f"{pfx}merger.norm.weight", f"{pfx}merger.ln_q.weight")
        lnq_bk = pick(f"{pfx}merger.norm.bias", f"{pfx}merger.ln_q.bias")
        w_dict["merger.ln_q.weight"] = arch.get_float32(lnq_wk)
        w_dict["merger.ln_q.bias"] = arch.get_float32(lnq_bk)
        m1_wk = pick(f"{pfx}merger.linear_fc1.weight", f"{pfx}merger.mlp.0.weight")
        m1_bk = pick(f"{pfx}merger.linear_fc1.bias", f"{pfx}merger.mlp.0.bias")
        m2_wk = pick(f"{pfx}merger.linear_fc2.weight", f"{pfx}merger.mlp.2.weight")
        m2_bk = pick(f"{pfx}merger.linear_fc2.bias", f"{pfx}merger.mlp.2.bias")
        w_dict["merger.mlp.0.weight"] = np.ascontiguousarray(arch.get_float32(m1_wk).T)
        w_dict["merger.mlp.0.bias"] = arch.get_float32(m1_bk)
        w_dict["merger.mlp.2.weight"] = np.ascontiguousarray(arch.get_float32(m2_wk).T)
        w_dict["merger.mlp.2.bias"] = arch.get_float32(m2_bk)

    return export_qwen_vl_vision_tower_to_otplan(
        output_otplan_path,
        w_dict,
        depth=depth,
        hidden_size=D,
        num_heads=heads,
        intermediate_size=inter,
        out_hidden_size=out_D,
        in_channels=in_ch,
        patch_size=ps,
        temporal_patch_size=pt,
        spatial_merge_size=ms,
        hidden_act=act,
        max_temporal_frames=max_temporal_frames,
        max_image_h=max_image_h,
        max_image_w=max_image_w,
        vision_quant_mode=vision_quant_mode,
        vision_quant_group_size=vision_quant_group_size,
        vision_hadamard_block=vision_hadamard_block,
        vision_tc_mode=vision_tc_mode,
    )


def export_qwen_vl_language_backbone_to_otplan(
    hf_model_dir: str | Path,
    output_llm_otplan_path: str | Path,
    output_embed_bin_path: str | Path,
    *,
    bits: int | None = 4,
    quant_format: str = "q4_k",
    max_seq_len: int = 128,
    kv_dtype: str = "float16",
    logits_tail_k: int = 0,
) -> dict:
    model_p = Path(hf_model_dir).expanduser().resolve()
    with SafeTensorsArchive(model_p) as arch:
        emb_key = None
        for k in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight", "embed_tokens.weight"):
            if k in arch:
                emb_key = k
                break
        if emb_key is None:
            raise KeyError("Could not locate embed_tokens.weight in SafeTensors archive")
        emb_w = np.ascontiguousarray(arch.get_float32(emb_key), dtype=np.float32)

    emb_out = Path(output_embed_bin_path)
    emb_out.parent.mkdir(parents=True, exist_ok=True)
    if emb_out.suffix == ".npy":
        np.save(emb_out, emb_w)
    else:
        emb_out.write_bytes(emb_w.tobytes())

    llm_meta = convert_hf_safetensors_to_otplan(
        model_p,
        output_llm_otplan_path,
        bits=bits,
        quant_format=quant_format,
        max_seq_len=max_seq_len,
        input_mode="inputs_embeds_mrope",
        stateful_kv=True,
        kv_dtype=kv_dtype,
        logits_tail_k=logits_tail_k,
        fuse_qkv_gateup=True,
    )
    return {
        "embed_shape": tuple(int(d) for d in emb_w.shape),
        "embed_path": str(emb_out),
        "llm_otplan": llm_meta,
    }


class QwenVLMultimodalSession:
    def __init__(
        self,
        llm_otplan_path: str | Path,
        vision_otplan_path: str | Path,
        embed_table_source: str | Path | np.ndarray,
        *,
        processor: QwenVLMediaProcessor | None = None,
        image_token_id: int = QWEN_IMAGE_TOKEN_ID,
        video_token_id: int = QWEN_VIDEO_TOKEN_ID,
        vision_start_id: int = QWEN_VISION_START_ID,
        vision_end_id: int = QWEN_VISION_END_ID,
        visual_keep_ratio: float = 1.0,
        dart_num_pivots: int = 4,
        device: str = "cpu",
        vision_device: str | None = None,
    ):
        v_dev = vision_device or device
        self.device = device
        self.vision_device = v_dev
        self.llm = OTPlanSession(str(llm_otplan_path), device=device)
        self.vision = OTPlanSession(str(vision_otplan_path), device=v_dev)
        self.processor = processor or QwenVLMediaProcessor()
        self.hidden_size = int(self.llm.input_specs[0]["shape"][2])
        self.vocab_size = int(self.llm.output_specs[0]["shape"][2])
        self.has_mrope_input = len(self.llm.input_specs) >= 2

        if isinstance(embed_table_source, np.ndarray):
            self.embed_table = np.ascontiguousarray(embed_table_source, dtype=np.float32)
        else:
            ep = Path(embed_table_source)
            if ep.suffix == ".npy":
                self.embed_table = np.ascontiguousarray(np.load(str(ep)), dtype=np.float32)
            else:
                raw = np.frombuffer(ep.read_bytes(), dtype=np.float32)
                self.embed_table = np.ascontiguousarray(raw.reshape(self.vocab_size, self.hidden_size), dtype=np.float32)

        self.image_token_id = int(image_token_id)
        self.video_token_id = int(video_token_id)
        self.vision_start_id = int(vision_start_id)
        self.vision_end_id = int(vision_end_id)
        self.visual_keep_ratio = float(visual_keep_ratio)
        self.dart_num_pivots = int(dart_num_pivots)
        self._cur_mrope_pos = 0

    def reset_state(self) -> None:
        self.llm.reset_state()
        self._cur_mrope_pos = 0

    def encode_media_item(
        self,
        media: np.ndarray | list[np.ndarray],
        *,
        kind: str = "image",
        target_hw: tuple[int, int] | None = None,
        keep_ratio: float | None = None,
    ) -> dict:
        if kind == "video":
            prep = self.processor.preprocess_video(media, target_hw=target_hw)
        else:
            prep = self.processor.preprocess_image(media, target_hw=target_hw)
        raw_emb = np.ascontiguousarray(
            self.vision.run_dynamic(prep["frames"], prep["vit_pos_ids"]).data[0],
            dtype=np.float32,
        )
        eff_ratio = self.visual_keep_ratio if keep_ratio is None else float(keep_ratio)
        if eff_ratio < 1.0 and raw_emb.shape[0] > 1:
            kept_emb, kept_idx = prune_visual_tokens_dart(
                raw_emb,
                keep_ratio=eff_ratio,
                num_pivots=self.dart_num_pivots,
                device=self.vision_device,
            )
        else:
            kept_emb = raw_emb
            kept_idx = np.arange(raw_emb.shape[0], dtype=np.int64)
        return {
            "kind": kind,
            "grid_thw": prep["grid_thw"],
            "merged_thw": prep["merged_thw"],
            "raw_tokens": int(raw_emb.shape[0]),
            "kept_tokens": int(kept_emb.shape[0]),
            "pruned_tokens": int(raw_emb.shape[0] - kept_emb.shape[0]),
            "embeds": kept_emb,
            "kept_indices": kept_idx,
        }

    def prepare_multimodal_inputs(
        self,
        prompt_ids: list[int] | np.ndarray,
        *,
        images: list[np.ndarray] | None = None,
        videos: list[np.ndarray | list[np.ndarray]] | None = None,
        target_hw: tuple[int, int] | None = None,
        keep_ratio: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        base_ids = [int(t) for t in np.asarray(prompt_ids, dtype=np.int64).reshape(-1).tolist()]
        enc_imgs = [self.encode_media_item(im, kind="image", target_hw=target_hw, keep_ratio=keep_ratio) for im in (images or [])]
        enc_vids = [self.encode_media_item(vd, kind="video", target_hw=target_hw, keep_ratio=keep_ratio) for vd in (videos or [])]

        expanded_ids: list[int] = []
        rows: list[np.ndarray] = []
        ordered_specs: list[dict] = []
        img_i = 0
        vid_i = 0
        i = 0
        while i < len(base_ids):
            tid = base_ids[i]
            if tid == self.image_token_id and img_i < len(enc_imgs):
                while i < len(base_ids) and base_ids[i] == self.image_token_id:
                    i += 1
                item = enc_imgs[img_i]
                img_i += 1
                ordered_specs.append(item)
                for r in range(item["kept_tokens"]):
                    expanded_ids.append(self.image_token_id)
                    rows.append(item["embeds"][r])
                continue
            if tid == self.video_token_id and vid_i < len(enc_vids):
                while i < len(base_ids) and base_ids[i] == self.video_token_id:
                    i += 1
                item = enc_vids[vid_i]
                vid_i += 1
                ordered_specs.append(item)
                for r in range(item["kept_tokens"]):
                    expanded_ids.append(self.video_token_id)
                    rows.append(item["embeds"][r])
                continue
            expanded_ids.append(tid)
            rows.append(self.embed_table[tid % self.vocab_size])
            i += 1

        inputs_embeds = np.ascontiguousarray(np.stack(rows, axis=0)[None, :, :], dtype=np.float32)
        pos_3d = build_qwen_vl_mrope_position_ids(
            expanded_ids,
            ordered_specs,
            image_token_id=self.image_token_id,
            video_token_id=self.video_token_id,
        )
        if self._cur_mrope_pos > 0:
            pos_3d = pos_3d + self._cur_mrope_pos

        pos_advance = 0
        s_idx = 0
        k_spec = 0
        media_set = {self.image_token_id, self.video_token_id}
        while s_idx < len(expanded_ids):
            if expanded_ids[s_idx] in media_set and k_spec < len(ordered_specs):
                rt = expanded_ids[s_idx]
                while s_idx < len(expanded_ids) and expanded_ids[s_idx] == rt:
                    s_idx += 1
                gt, mh, mw = ordered_specs[k_spec]["merged_thw"]
                pos_advance += max(gt, mh, mw)
                k_spec += 1
            else:
                pos_advance += 1
                s_idx += 1

        raw_vis = sum(it["raw_tokens"] for it in ordered_specs)
        kept_vis = sum(it["kept_tokens"] for it in ordered_specs)
        meta = {
            "raw_vision_tokens": raw_vis,
            "kept_vision_tokens": kept_vis,
            "pruned_vision_tokens": raw_vis - kept_vis,
            "total_prefill_tokens": int(inputs_embeds.shape[1]),
            "mrope_next_pos": int(self._cur_mrope_pos + pos_advance),
            "media_items": [
                {
                    "kind": it["kind"],
                    "grid_thw": it["grid_thw"],
                    "merged_thw": it["merged_thw"],
                    "raw_tokens": it["raw_tokens"],
                    "kept_tokens": it["kept_tokens"],
                    "kept_indices": it["kept_indices"].tolist(),
                }
                for it in ordered_specs
            ],
        }
        return inputs_embeds, pos_3d, meta

    def generate(
        self,
        prompt_ids: list[int] | np.ndarray,
        *,
        images: list[np.ndarray] | None = None,
        videos: list[np.ndarray | list[np.ndarray]] | None = None,
        target_hw: tuple[int, int] | None = None,
        keep_ratio: float | None = None,
        max_new_tokens: int = 12,
        stop_token_ids: set[int] | None = None,
        grammar_constraint=None,
        reset_kv: bool = True,
    ) -> tuple[list[int], dict]:
        if reset_kv:
            self.reset_state()
        if grammar_constraint is not None and hasattr(grammar_constraint, "reset"):
            grammar_constraint.reset()
        stops = set(stop_token_ids or ())

        mm_embeds, pos_3d, meta = self.prepare_multimodal_inputs(
            prompt_ids,
            images=images,
            videos=videos,
            target_hw=target_hw,
            keep_ratio=keep_ratio,
        )
        if self.has_mrope_input:
            out_logits = self.llm.run_dynamic(mm_embeds, pos_3d).data
        else:
            out_logits = self.llm.run_dynamic(mm_embeds).data
        self._cur_mrope_pos = meta["mrope_next_pos"]

        def _pick(logits_row: np.ndarray) -> int:
            row = np.array(logits_row[: self.vocab_size], dtype=np.float32, copy=True)
            if grammar_constraint is not None:
                bm = np.asarray(grammar_constraint.compute_bitmask(), dtype=np.uint32)
                vi = np.arange(row.shape[0], dtype=np.uint32)
                ok = ((bm[vi >> 5] >> (vi & 31)) & 1) != 0
                if np.any(ok):
                    row[~ok] = -1e30
            return int(np.argmax(row))

        gen: list[int] = []
        next_tok = _pick(out_logits[0, -1])
        for _ in range(max(1, int(max_new_tokens))):
            if next_tok in stops:
                break
            if grammar_constraint is not None and not grammar_constraint.commit_token(next_tok):
                break
            gen.append(next_tok)
            if grammar_constraint is not None and getattr(grammar_constraint, "is_complete", lambda: False)():
                break
            if len(gen) >= int(max_new_tokens):
                break
            step_emb = np.ascontiguousarray(
                self.embed_table[next_tok % self.vocab_size].reshape(1, 1, self.hidden_size),
                dtype=np.float32,
            )
            if self.has_mrope_input:
                step_pos = np.full((3, 1, 1), self._cur_mrope_pos, dtype=np.int64)
                step_logits = self.llm.run_dynamic(step_emb, step_pos).data
            else:
                step_logits = self.llm.run_dynamic(step_emb).data
            self._cur_mrope_pos += 1
            next_tok = _pick(step_logits[0, -1])

        meta["generated_tokens"] = len(gen)
        meta["final_kv_seq_len"] = int(self.llm.state_seq_len)
        meta["position_ids_3d"] = pos_3d
        return gen, meta
