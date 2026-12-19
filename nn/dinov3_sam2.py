from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from nn import Graph, Tensor
from nn.Operators import (
    ADD as Add,
    Concat,
    Constant,
    Gather,
    LayerNormalization,
    MUL as Mul,
    MatMul,
    Pow,
    SIGMOID as Sigmoid,
    TANH as Tanh,
)
from nn.arch_ops import FlashAttention
from nn.hf_converter import SafeTensorsArchive
from nn.otplan import OTPlanSession, export_graph_to_otplan
from nn.vlm_ops import DinoV3AxialRoPE, DinoV3PatchEmbed, Sam2DecodeMasks, VisionPatchEmbed, emit_vision_linear_op, normalize_vision_quant_mode


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _bilinear_resize_chw_f32(chw: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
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
        p = chw[ch]
        v00 = p[y0[:, None], x0[None, :]]
        v01 = p[y0[:, None], x1[None, :]]
        v10 = p[y1[:, None], x0[None, :]]
        v11 = p[y1[:, None], x1[None, :]]
        out[ch] = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11)
    return np.ascontiguousarray(out, dtype=np.float32)


def _append_gelu_tanh(ops: list, in_name: str, out_name: str, pfx: str) -> None:
    ops.append(Constant([], [f"{pfx}_half"], value=np.array([0.5], dtype=np.float32), dtype="float32"))
    ops.append(Constant([], [f"{pfx}_one"], value=np.array([1.0], dtype=np.float32), dtype="float32"))
    ops.append(Constant([], [f"{pfx}_three"], value=np.array([3.0], dtype=np.float32), dtype="float32"))
    ops.append(Constant([], [f"{pfx}_coef"], value=np.array([0.044715], dtype=np.float32), dtype="float32"))
    ops.append(Constant([], [f"{pfx}_k"], value=np.array([math.sqrt(2.0 / math.pi)], dtype=np.float32), dtype="float32"))
    ops.append(Pow([in_name, f"{pfx}_three"], [f"{pfx}_x3"], dtype="float32"))
    ops.append(Mul([f"{pfx}_x3", f"{pfx}_coef"], [f"{pfx}_cx3"], dtype="float32"))
    ops.append(Add([in_name, f"{pfx}_cx3"], [f"{pfx}_in"], dtype="float32"))
    ops.append(Mul([f"{pfx}_in", f"{pfx}_k"], [f"{pfx}_arg"], dtype="float32"))
    ops.append(Tanh([f"{pfx}_arg"], [f"{pfx}_th"], dtype="float32"))
    ops.append(Add([f"{pfx}_th", f"{pfx}_one"], [f"{pfx}_th1"], dtype="float32"))
    ops.append(Mul([in_name, f"{pfx}_half"], [f"{pfx}_xh"], dtype="float32"))
    ops.append(Mul([f"{pfx}_xh", f"{pfx}_th1"], [out_name], dtype="float32"))


def _append_silu(ops: list, in_name: str, out_name: str, pfx: str) -> None:
    ops.append(Sigmoid([in_name], [f"{pfx}_sig"], dtype="float32"))
    ops.append(Mul([in_name, f"{pfx}_sig"], [out_name], dtype="float32"))


def build_dinov3_inv_freq(head_dim: int, rope_theta: float = 100.0, pi_scaled: bool = True) -> np.ndarray:
    if head_dim <= 0 or (head_dim % 4) != 0:
        raise ValueError(f"DINOv3 head_dim={head_dim} must be divisible by 4")
    nbands = head_dim // 4
    exps = np.arange(nbands, dtype=np.float64) / float(nbands)
    inv = 1.0 / (float(rope_theta) ** exps)
    if pi_scaled:
        inv = inv * math.pi
    return np.ascontiguousarray(inv.astype(np.float32))


class DinoV3ImageProcessor:
    def __init__(
        self,
        *,
        patch_size: int = 16,
        max_side: int = 1024,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
    ):
        self.patch_size = int(patch_size)
        self.max_side = int(max_side)
        self.mean = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)

    def _to_chw(self, img: np.ndarray) -> np.ndarray:
        arr = np.asarray(img)
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D image, got {arr.shape}")
        f_arr = arr.astype(np.float32)
        if arr.dtype == np.uint8 or float(np.max(f_arr)) > 2.0:
            f_arr = f_arr / 255.0
        if f_arr.shape[0] == 3 and f_arr.shape[2] != 3:
            return np.ascontiguousarray(f_arr, dtype=np.float32)
        if f_arr.shape[2] == 3:
            return np.ascontiguousarray(np.transpose(f_arr, (2, 0, 1)), dtype=np.float32)
        return np.ascontiguousarray(f_arr, dtype=np.float32)

    def preprocess(
        self,
        image: np.ndarray,
        *,
        target_hw: tuple[int, int] | None = None,
        normalize: bool = True,
    ) -> dict:
        chw = self._to_chw(image)
        _, in_h, in_w = chw.shape
        ps = self.patch_size
        if target_hw is not None:
            out_h, out_w = int(target_hw[0]), int(target_hw[1])
            if (out_h % ps) != 0 or (out_w % ps) != 0:
                raise ValueError(f"target_hw={target_hw} must be divisible by patch_size={ps}")
        else:
            scale = min(1.0, float(self.max_side) / float(max(in_h, in_w)))
            out_h = max(ps, int(round((in_h * scale) / ps)) * ps)
            out_w = max(ps, int(round((in_w * scale) / ps)) * ps)
        resized = _bilinear_resize_chw_f32(chw, out_h, out_w)
        if normalize:
            resized = (resized - self.mean) / self.std
        return {
            "pixel_values": np.ascontiguousarray(resized[None, :, :, :], dtype=np.float32),
            "grid_hw": (out_h // ps, out_w // ps),
            "resized_hw": (out_h, out_w),
        }


def _sim_dino_ln(ln_w: np.ndarray, ln_b: np.ndarray, seed: int, n_samples: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = int(ln_w.size)
    z = rng.standard_normal((n_samples, d))
    z = (z - np.mean(z, axis=-1, keepdims=True)) / np.sqrt(np.var(z, axis=-1, keepdims=True) + 1e-6)
    return (z * np.asarray(ln_w, dtype=np.float64)[None, :] + np.asarray(ln_b, dtype=np.float64)[None, :]).astype(np.float32)


def _sim_gelu_tanh_np(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return (0.5 * x64 * (1.0 + np.tanh(0.7978845608028654 * (x64 + 0.044715 * (x64 ** 3))))).astype(np.float32)


def _sim_silu_np(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return (x64 / (1.0 + np.exp(-np.clip(x64, -80.0, 80.0)))).astype(np.float32)


def export_dinov3_to_otplan(
    output_otplan_path: str | Path,
    weights: dict[str, np.ndarray],
    *,
    depth: int = 4,
    hidden_size: int = 64,
    num_heads: int = 4,
    intermediate_size: int = 192,
    patch_size: int = 16,
    num_register_tokens: int = 4,
    rope_theta: float = 100.0,
    rope_coord_mode: int = 0,
    rope_interleaved: int = 0,
    use_gated_mlp: bool = False,
    base_grid_h: int = 0,
    max_image_h: int = 128,
    max_image_w: int = 128,
    ln_eps: float = 1e-6,
    vision_quant_mode: str = "fp32",
    vision_quant_group_size: int = 32,
    vision_hadamard_block: int = 0,
    vision_tc_mode: str = "auto",
) -> dict:
    if hidden_size % num_heads != 0:
        raise ValueError("hidden_size must be divisible by num_heads")
    head_dim = hidden_size // num_heads
    if (head_dim % 4) != 0:
        raise ValueError("DINOv3 head_dim must be divisible by 4")
    if (max_image_h % patch_size) != 0 or (max_image_w % patch_size) != 0:
        raise ValueError("max_image_h and max_image_w must be divisible by patch_size")

    ops: list = []

    qmode = normalize_vision_quant_mode(vision_quant_mode)
    pw_dt = "bfloat16" if qmode == "bf16_tc" else ("float16" if qmode not in ("fp32", "fp32_fused") else "float32")

    def add_c(name: str, arr: np.ndarray, dt: str = "float32") -> str:
        np_dt = np.float16 if dt == "float16" else np.float32
        c = Constant([], [name], value=np.ascontiguousarray(arr, dtype=np_dt), dtype=dt)
        c.name = f"c_{name}"
        ops.append(c)
        return name

    pw = add_c("patch_w", weights["patch_weight"], dt=pw_dt)
    pb = add_c("patch_b", weights["patch_bias"]) if weights.get("patch_bias") is not None else ""
    cls_n = add_c("cls_tok", weights["cls_token"])
    has_reg = num_register_tokens > 0 and weights.get("register_tokens") is not None
    reg_n = add_c("reg_tok", weights["register_tokens"]) if has_reg else ""
    pos_n = add_c("base_pos", weights["pos_embed"]) if weights.get("pos_embed") is not None else ""
    inv_f = add_c("rope_inv_freq", weights.get("inv_freq", build_dinov3_inv_freq(head_dim, rope_theta=rope_theta)))

    pe_ins = ["pixel_values", pw, pb, cls_n]
    if reg_n or pos_n:
        pe_ins.append(reg_n)
    if pos_n:
        pe_ins.append(pos_n)

    eff_regs = int(num_register_tokens) if has_reg else 0
    prefix_len = 1 + eff_regs
    ops.append(
        DinoV3PatchEmbed(
            pe_ins,
            ["h_0"],
            patch_h=patch_size,
            patch_w=patch_size,
            num_registers=eff_regs,
            base_grid_h=base_grid_h,
            dtype="float32",
        )
    )

    cur_h = "h_0"
    for l_i in range(depth):
        p = f"blocks.{l_i}."
        w_ln1 = weights[f"{p}norm1.weight"]
        b_ln1 = weights[f"{p}norm1.bias"]
        ln1_w = add_c(f"l{l_i}_ln1_w", w_ln1)
        ln1_b = add_c(f"l{l_i}_ln1_b", b_ln1)
        ops.append(LayerNormalization([cur_h, ln1_w, ln1_b], [f"l{l_i}_n1"], axis=-1, epsilon=ln_eps))

        n1_sim = _sim_dino_ln(w_ln1, b_ln1, 20262101 + l_i * 7) if "awq" in qmode else None
        qin, kin, vin = f"l{l_i}_qin", f"l{l_i}_kin", f"l{l_i}_vin"
        emit_vision_linear_op(
            ops, f"l{l_i}_n1", weights[f"{p}attn.wq"], weights.get(f"{p}attn.bq"), qin, f"l{l_i}_q",
            quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block,
            act_mode="none", tc_mode=vision_tc_mode, act_samples=n1_sim,
        )
        emit_vision_linear_op(
            ops, f"l{l_i}_n1", weights[f"{p}attn.wk"], weights.get(f"{p}attn.bk"), kin, f"l{l_i}_k",
            quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block,
            act_mode="none", tc_mode=vision_tc_mode, act_samples=n1_sim,
        )
        emit_vision_linear_op(
            ops, f"l{l_i}_n1", weights[f"{p}attn.wv"], weights.get(f"{p}attn.bv"), vin, f"l{l_i}_v",
            quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block,
            act_mode="none", tc_mode=vision_tc_mode, act_samples=n1_sim,
        )

        ops.append(
            DinoV3AxialRoPE(
                [qin, inv_f, "pixel_values"],
                [f"l{l_i}_qr"],
                num_heads=num_heads,
                prefix_len=prefix_len,
                patch_h=patch_size,
                patch_w=patch_size,
                coord_mode=rope_coord_mode,
                interleaved=rope_interleaved,
                dtype="float32",
            )
        )
        ops.append(
            DinoV3AxialRoPE(
                [kin, inv_f, "pixel_values"],
                [f"l{l_i}_kr"],
                num_heads=num_heads,
                prefix_len=prefix_len,
                patch_h=patch_size,
                patch_w=patch_size,
                coord_mode=rope_coord_mode,
                interleaved=rope_interleaved,
                dtype="float32",
            )
        )
        ops.append(
            FlashAttention(
                [f"l{l_i}_qr", f"l{l_i}_kr", vin],
                [f"l{l_i}_fa"],
                q_num_heads=num_heads,
                kv_num_heads=num_heads,
                is_causal=0,
                dtype="float32",
            )
        )
        fa_sim = None
        if n1_sim is not None:
            fa_sim = n1_sim @ np.asarray(weights[f"{p}attn.wv"], dtype=np.float32)
            if weights.get(f"{p}attn.bv") is not None:
                fa_sim = fa_sim + np.asarray(weights[f"{p}attn.bv"], dtype=np.float32)[None, :]
        ao = f"l{l_i}_ao1"
        emit_vision_linear_op(
            ops, f"l{l_i}_fa", weights[f"{p}attn.wo"], weights.get(f"{p}attn.bo"), ao, f"l{l_i}_o",
            quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block,
            act_mode="none", tc_mode=vision_tc_mode, act_samples=fa_sim,
        )
        if weights.get(f"{p}ls1") is not None:
            ls1 = add_c(f"l{l_i}_ls1", weights[f"{p}ls1"])
            ops.append(Mul([ao, ls1], [f"l{l_i}_aols"], dtype="float32"))
            ao = f"l{l_i}_aols"
        ops.append(Add([cur_h, ao], [f"l{l_i}_r1"], dtype="float32"))

        w_ln2 = weights[f"{p}norm2.weight"]
        b_ln2 = weights[f"{p}norm2.bias"]
        ln2_w = add_c(f"l{l_i}_ln2_w", w_ln2)
        ln2_b = add_c(f"l{l_i}_ln2_b", b_ln2)
        ops.append(LayerNormalization([f"l{l_i}_r1", ln2_w, ln2_b], [f"l{l_i}_n2"], axis=-1, epsilon=ln_eps))

        n2_sim = _sim_dino_ln(w_ln2, b_ln2, 20262201 + l_i * 11) if "awq" in qmode else None
        if use_gated_mlp and weights.get(f"{p}mlp.gate.weight") is not None:
            emit_vision_linear_op(
                ops, f"l{l_i}_n2", weights[f"{p}mlp.gate.weight"], weights.get(f"{p}mlp.gate.bias"), f"l{l_i}_gs", f"l{l_i}_gate",
                quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block,
                act_mode="silu", tc_mode=vision_tc_mode, act_samples=n2_sim,
            )
            emit_vision_linear_op(
                ops, f"l{l_i}_n2", weights[f"{p}mlp.up.weight"], weights.get(f"{p}mlp.up.bias"), f"l{l_i}_uin", f"l{l_i}_up",
                quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block,
                act_mode="none", tc_mode=vision_tc_mode, act_samples=n2_sim,
            )
            ops.append(Mul([f"l{l_i}_gs", f"l{l_i}_uin"], [f"l{l_i}_act"], dtype="float32"))
            act_sim = None
            if n2_sim is not None:
                g_pre = n2_sim @ np.asarray(weights[f"{p}mlp.gate.weight"], dtype=np.float32)
                if weights.get(f"{p}mlp.gate.bias") is not None:
                    g_pre = g_pre + np.asarray(weights[f"{p}mlp.gate.bias"], dtype=np.float32)[None, :]
                u_pre = n2_sim @ np.asarray(weights[f"{p}mlp.up.weight"], dtype=np.float32)
                if weights.get(f"{p}mlp.up.bias") is not None:
                    u_pre = u_pre + np.asarray(weights[f"{p}mlp.up.bias"], dtype=np.float32)[None, :]
                act_sim = _sim_silu_np(g_pre) * u_pre
            ff_out = f"l{l_i}_ff21"
            emit_vision_linear_op(
                ops, f"l{l_i}_act", weights[f"{p}mlp.down.weight"], weights.get(f"{p}mlp.down.bias"), ff_out, f"l{l_i}_down",
                quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block,
                act_mode="none", tc_mode=vision_tc_mode, act_samples=act_sim,
            )
        else:
            emit_vision_linear_op(
                ops, f"l{l_i}_n2", weights[f"{p}mlp.fc1.weight"], weights.get(f"{p}mlp.fc1.bias"), f"l{l_i}_act", f"l{l_i}_fc1",
                quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block,
                act_mode="gelu_tanh", tc_mode=vision_tc_mode, act_samples=n2_sim,
            )
            act_sim = None
            if n2_sim is not None:
                f1_pre = n2_sim @ np.asarray(weights[f"{p}mlp.fc1.weight"], dtype=np.float32)
                if weights.get(f"{p}mlp.fc1.bias") is not None:
                    f1_pre = f1_pre + np.asarray(weights[f"{p}mlp.fc1.bias"], dtype=np.float32)[None, :]
                act_sim = _sim_gelu_tanh_np(f1_pre)
            ff_out = f"l{l_i}_ff21"
            emit_vision_linear_op(
                ops, f"l{l_i}_act", weights[f"{p}mlp.fc2.weight"], weights.get(f"{p}mlp.fc2.bias"), ff_out, f"l{l_i}_fc2",
                quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block,
                act_mode="none", tc_mode=vision_tc_mode, act_samples=act_sim,
            )

        if weights.get(f"{p}ls2") is not None:
            ls2 = add_c(f"l{l_i}_ls2", weights[f"{p}ls2"])
            ops.append(Mul([ff_out, ls2], [f"l{l_i}_ffls"], dtype="float32"))
            ff_out = f"l{l_i}_ffls"

        nxt = f"h_{l_i + 1}"
        ops.append(Add([f"l{l_i}_r1", ff_out], [nxt], dtype="float32"))
        cur_h = nxt

    fn_w = add_c("final_ln_w", weights["norm.weight"])
    fn_b = add_c("final_ln_b", weights["norm.bias"])
    ops.append(LayerNormalization([cur_h, fn_w, fn_b], ["tokens_out"], axis=-1, epsilon=ln_eps))

    g = Graph(ops, ["pixel_values"], ["tokens_out"], optimize_ir=False)
    sample = Tensor(1, 3, max_image_h, max_image_w, dtype="float32")
    meta = export_graph_to_otplan(g, output_otplan_path, sample)
    return {
        "depth": depth,
        "hidden_size": hidden_size,
        "num_heads": num_heads,
        "intermediate_size": intermediate_size,
        "patch_size": patch_size,
        "num_register_tokens": eff_regs,
        "prefix_len": prefix_len,
        "rope_theta": rope_theta,
        "vision_quant_mode": qmode,
        "vision_quant_group_size": int(vision_quant_group_size),
        "vision_hadamard_block": int(vision_hadamard_block),
        "otplan": meta,
    }


def convert_hf_dinov3_to_otplan(
    model_dir: str | Path,
    output_otplan_path: str | Path,
    *,
    max_image_h: int = 128,
    max_image_w: int = 128,
    vision_quant_mode: str = "fp32",
    vision_quant_group_size: int = 32,
    vision_hadamard_block: int = 0,
    vision_tc_mode: str = "auto",
) -> dict:
    src = Path(model_dir).expanduser().resolve()
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    depth = int(cfg.get("num_hidden_layers", cfg.get("depth", 12)))
    D = int(cfg.get("hidden_size", 384))
    heads = int(cfg.get("num_attention_heads", cfg.get("num_heads", 6)))
    inter = int(cfg.get("intermediate_size", D * 4))
    ps = int(cfg.get("patch_size", 16))
    n_reg = int(cfg.get("num_register_tokens", 4))
    theta = float(cfg.get("rope_theta", 100.0))
    gated = bool(cfg.get("use_gated_mlp", cfg.get("use_swiglu_ffn", False)))
    ln_eps = float(cfg.get("layer_norm_eps", 1e-6))

    with SafeTensorsArchive(src) as arch:
        def pick(*cands: str) -> str | None:
            for c in cands:
                if c in arch:
                    return c
            return None

        pfx = ""
        for cp in ("dinov3.", "model.", "backbone.", ""):
            if (
                f"{cp}embeddings.patch_embeddings.weight" in arch
                or f"{cp}patch_embed.proj.weight" in arch
            ):
                pfx = cp
                break

        w: dict[str, np.ndarray] = {}
        pw_k = pick(f"{pfx}embeddings.patch_embeddings.weight", f"{pfx}patch_embed.proj.weight")
        pb_k = pick(f"{pfx}embeddings.patch_embeddings.bias", f"{pfx}patch_embed.proj.bias")
        w["patch_weight"] = arch.get_float32(pw_k)
        if pb_k:
            w["patch_bias"] = arch.get_float32(pb_k)
        cls_k = pick(f"{pfx}embeddings.cls_token", f"{pfx}cls_token")
        w["cls_token"] = arch.get_float32(cls_k).reshape(-1)
        reg_k = pick(
            f"{pfx}embeddings.register_tokens",
            f"{pfx}embeddings.storage_tokens",
            f"{pfx}register_tokens",
            f"{pfx}storage_tokens",
        )
        if reg_k and n_reg > 0:
            w["register_tokens"] = arch.get_float32(reg_k).reshape(n_reg, D)
        pos_k = pick(f"{pfx}embeddings.position_embeddings", f"{pfx}pos_embed")
        if pos_k:
            w["pos_embed"] = arch.get_float32(pos_k).reshape(-1, D)

        for l_i in range(depth):
            lp = (
                f"{pfx}encoder.layer.{l_i}."
                if f"{pfx}encoder.layer.{l_i}.norm1.weight" in arch
                else (f"{pfx}layer.{l_i}." if f"{pfx}layer.{l_i}.norm1.weight" in arch else f"{pfx}blocks.{l_i}.")
            )
            dp = f"blocks.{l_i}."
            w[f"{dp}norm1.weight"] = arch.get_float32(f"{lp}norm1.weight")
            w[f"{dp}norm1.bias"] = arch.get_float32(f"{lp}norm1.bias")

            qkv_k = pick(f"{lp}attention.qkv.weight", f"{lp}attn.qkv.weight")
            if qkv_k:
                wq, wk, wv = np.split(arch.get_float32(qkv_k), 3, axis=0)
                w[f"{dp}attn.wq"] = np.ascontiguousarray(wq.T)
                w[f"{dp}attn.wk"] = np.ascontiguousarray(wk.T)
                w[f"{dp}attn.wv"] = np.ascontiguousarray(wv.T)
                qkv_bk = pick(f"{lp}attention.qkv.bias", f"{lp}attn.qkv.bias")
                if qkv_bk:
                    bq, bk, bv = np.split(arch.get_float32(qkv_bk), 3, axis=0)
                    w[f"{dp}attn.bq"] = np.ascontiguousarray(bq)
                    w[f"{dp}attn.bk"] = np.ascontiguousarray(bk)
                    w[f"{dp}attn.bv"] = np.ascontiguousarray(bv)
            else:
                qk = pick(f"{lp}attention.q_proj.weight", f"{lp}attn.q_proj.weight")
                kk = pick(f"{lp}attention.k_proj.weight", f"{lp}attn.k_proj.weight")
                vk = pick(f"{lp}attention.v_proj.weight", f"{lp}attn.v_proj.weight")
                w[f"{dp}attn.wq"] = np.ascontiguousarray(arch.get_float32(qk).T)
                w[f"{dp}attn.wk"] = np.ascontiguousarray(arch.get_float32(kk).T)
                w[f"{dp}attn.wv"] = np.ascontiguousarray(arch.get_float32(vk).T)
                qbk = pick(f"{lp}attention.q_proj.bias", f"{lp}attn.q_proj.bias")
                kbk = pick(f"{lp}attention.k_proj.bias", f"{lp}attn.k_proj.bias")
                vbk = pick(f"{lp}attention.v_proj.bias", f"{lp}attn.v_proj.bias")
                if qbk:
                    w[f"{dp}attn.bq"] = arch.get_float32(qbk)
                    w[f"{dp}attn.bk"] = arch.get_float32(kbk)
                    w[f"{dp}attn.bv"] = arch.get_float32(vbk)

            ok = pick(f"{lp}attention.o_proj.weight", f"{lp}attention.proj.weight", f"{lp}attn.proj.weight")
            obk = pick(f"{lp}attention.o_proj.bias", f"{lp}attention.proj.bias", f"{lp}attn.proj.bias")
            w[f"{dp}attn.wo"] = np.ascontiguousarray(arch.get_float32(ok).T)
            if obk:
                w[f"{dp}attn.bo"] = arch.get_float32(obk)

            ls1_k = pick(f"{lp}layer_scale1.lambda1", f"{lp}ls1.gamma")
            if ls1_k:
                w[f"{dp}ls1"] = arch.get_float32(ls1_k).reshape(-1)

            w[f"{dp}norm2.weight"] = arch.get_float32(f"{lp}norm2.weight")
            w[f"{dp}norm2.bias"] = arch.get_float32(f"{lp}norm2.bias")

            gk = pick(f"{lp}mlp.gate_proj.weight", f"{lp}mlp.w1.weight")
            if gated and gk:
                uk = pick(f"{lp}mlp.up_proj.weight", f"{lp}mlp.w2.weight")
                dk = pick(f"{lp}mlp.down_proj.weight", f"{lp}mlp.w3.weight")
                w[f"{dp}mlp.gate.weight"] = np.ascontiguousarray(arch.get_float32(gk).T)
                w[f"{dp}mlp.up.weight"] = np.ascontiguousarray(arch.get_float32(uk).T)
                w[f"{dp}mlp.down.weight"] = np.ascontiguousarray(arch.get_float32(dk).T)
                gbk = pick(f"{lp}mlp.gate_proj.bias", f"{lp}mlp.w1.bias")
                ubk = pick(f"{lp}mlp.up_proj.bias", f"{lp}mlp.w2.bias")
                dbk = pick(f"{lp}mlp.down_proj.bias", f"{lp}mlp.w3.bias")
                if gbk:
                    w[f"{dp}mlp.gate.bias"] = arch.get_float32(gbk)
                if ubk:
                    w[f"{dp}mlp.up.bias"] = arch.get_float32(ubk)
                if dbk:
                    w[f"{dp}mlp.down.bias"] = arch.get_float32(dbk)
            else:
                fc1_k = pick(f"{lp}mlp.up_proj.weight", f"{lp}mlp.fc1.weight")
                fc2_k = pick(f"{lp}mlp.down_proj.weight", f"{lp}mlp.fc2.weight")
                w[f"{dp}mlp.fc1.weight"] = np.ascontiguousarray(arch.get_float32(fc1_k).T)
                w[f"{dp}mlp.fc2.weight"] = np.ascontiguousarray(arch.get_float32(fc2_k).T)
                fc1_bk = pick(f"{lp}mlp.up_proj.bias", f"{lp}mlp.fc1.bias")
                fc2_bk = pick(f"{lp}mlp.down_proj.bias", f"{lp}mlp.fc2.bias")
                if fc1_bk:
                    w[f"{dp}mlp.fc1.bias"] = arch.get_float32(fc1_bk)
                if fc2_bk:
                    w[f"{dp}mlp.fc2.bias"] = arch.get_float32(fc2_bk)

            ls2_k = pick(f"{lp}layer_scale2.lambda1", f"{lp}ls2.gamma")
            if ls2_k:
                w[f"{dp}ls2"] = arch.get_float32(ls2_k).reshape(-1)

        fn_wk = pick(f"{pfx}norm.weight", f"{pfx}layernorm.weight")
        fn_bk = pick(f"{pfx}norm.bias", f"{pfx}layernorm.bias")
        w["norm.weight"] = arch.get_float32(fn_wk)
        w["norm.bias"] = arch.get_float32(fn_bk)

    return export_dinov3_to_otplan(
        output_otplan_path,
        w,
        depth=depth,
        hidden_size=D,
        num_heads=heads,
        intermediate_size=inter,
        patch_size=ps,
        num_register_tokens=n_reg,
        rope_theta=theta,
        use_gated_mlp=gated,
        max_image_h=max_image_h,
        max_image_w=max_image_w,
        ln_eps=ln_eps,
        vision_quant_mode=vision_quant_mode,
        vision_quant_group_size=vision_quant_group_size,
        vision_hadamard_block=vision_hadamard_block,
        vision_tc_mode=vision_tc_mode,
    )


class DinoV3FeatureSession:
    def __init__(
        self,
        otplan_path: str | Path,
        *,
        patch_size: int = 16,
        num_register_tokens: int = 4,
        processor: DinoV3ImageProcessor | None = None,
        device: str = "cpu",
    ):
        self.session = OTPlanSession(str(otplan_path), device=device)
        self.patch_size = int(patch_size)
        self.num_register_tokens = int(num_register_tokens)
        self.processor = processor or DinoV3ImageProcessor(patch_size=self.patch_size)
        self.hidden_size = int(self.session.output_specs[0]["shape"][2])

    def extract_features(
        self,
        image: np.ndarray,
        *,
        target_hw: tuple[int, int] | None = None,
        normalize: bool = True,
        already_preprocessed: bool = False,
    ) -> dict:
        if already_preprocessed:
            pv = np.ascontiguousarray(image, dtype=np.float32)
            if pv.ndim == 3:
                pv = pv[None, :, :, :]
            gh = pv.shape[2] // self.patch_size
            gw = pv.shape[3] // self.patch_size
        else:
            prep = self.processor.preprocess(image, target_hw=target_hw, normalize=normalize)
            pv = prep["pixel_values"]
            gh, gw = prep["grid_hw"]

        tokens = np.ascontiguousarray(self.session.run_dynamic(pv).data, dtype=np.float32)
        b = tokens.shape[0]
        r = self.num_register_tokens
        cls_tok = np.ascontiguousarray(tokens[:, 0, :])
        reg_tok = np.ascontiguousarray(tokens[:, 1 : 1 + r, :])
        patch_tok = np.ascontiguousarray(tokens[:, 1 + r :, :])
        fmap = np.ascontiguousarray(np.transpose(patch_tok.reshape(b, gh, gw, self.hidden_size), (0, 3, 1, 2)))
        return {
            "tokens": tokens,
            "cls_token": cls_tok,
            "register_tokens": reg_tok,
            "patch_tokens": patch_tok,
            "feature_map": fmap,
            "grid_hw": (gh, gw),
        }

    @staticmethod
    def patch_cosine_similarity_map(patch_tokens: np.ndarray, query_yx: tuple[int, int], grid_hw: tuple[int, int]) -> np.ndarray:
        pt = np.asarray(patch_tokens, dtype=np.float32)
        if pt.ndim == 3:
            pt = pt[0]
        gh, gw = int(grid_hw[0]), int(grid_hw[1])
        qy, qx = int(query_yx[0]), int(query_yx[1])
        norms = np.linalg.norm(pt, axis=-1, keepdims=True) + 1e-8
        normed = pt / norms
        q_vec = normed[qy * gw + qx]
        sim = normed @ q_vec
        return np.ascontiguousarray(sim.reshape(gh, gw), dtype=np.float32)


def encode_sam2_sparse_prompts(
    pe_matrix: np.ndarray,
    point_label_embeds: np.ndarray,
    *,
    image_hw: tuple[int, int],
    points: list[tuple[float, float, int]] | None = None,
    boxes: list[tuple[float, float, float, float]] | None = None,
    append_pad_point: bool = True,
) -> np.ndarray:
    img_h, img_w = float(image_hw[0]), float(image_hw[1])
    coords: list[tuple[float, float, int]] = []
    for x, y, lbl in (points or []):
        coords.append((float(x), float(y), int(lbl)))
    for x0, y0, x1, y1 in (boxes or []):
        coords.append((float(x0), float(y0), 2))
        coords.append((float(x1), float(y1), 3))
    if not coords or append_pad_point:
        coords.append((0.0, 0.0, -1))

    c_dim = int(point_label_embeds.shape[1])
    out = np.zeros((1, len(coords), c_dim), dtype=np.float32)
    for idx, (px, py, lbl) in enumerate(coords):
        if lbl < 0:
            out[0, idx] = point_label_embeds[4]
        else:
            nx = (px + 0.5) / max(1.0, img_w)
            ny = (py + 0.5) / max(1.0, img_h)
            xy = np.array([2.0 * nx - 1.0, 2.0 * ny - 1.0], dtype=np.float32)
            ang = (2.0 * math.pi) * (xy @ pe_matrix.astype(np.float32))
            pe = np.concatenate([np.sin(ang), np.cos(ang)], axis=0).astype(np.float32)
            lbl_idx = min(3, max(0, int(lbl)))
            out[0, idx] = pe + point_label_embeds[lbl_idx]
    return np.ascontiguousarray(out, dtype=np.float32)


def export_sam2_pipeline_to_otplan_bundle(
    bundle_dir: str | Path,
    weights: dict[str, np.ndarray],
    *,
    image_size: int = 64,
    patch_size: int = 8,
    hidden_dim: int = 64,
    num_heads: int = 4,
    encoder_depth: int = 2,
    mem_attn_depth: int = 2,
    decoder_depth: int = 2,
    num_masks: int = 3,
    upscale_factor: int = 4,
    hyper_dim: int = 16,
    max_prompted_frames: int = 2,
    max_recent_frames: int = 4,
    max_obj_ptrs: int = 6,
    max_prompts: int = 8,
    max_tpos: int = 8,
    ln_eps: float = 1e-6,
    vision_quant_mode: str = "fp32",
    vision_quant_group_size: int = 32,
    vision_hadamard_block: int = 0,
    vision_tc_mode: str = "auto",
) -> dict:
    bdir = Path(bundle_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    if (image_size % patch_size) != 0:
        raise ValueError("image_size must be divisible by patch_size")
    gh = image_size // patch_size
    gw = image_size // patch_size
    s_feat = gh * gw
    mask_h = gh * upscale_factor
    mask_w = gw * upscale_factor
    max_mem_frames = max_prompted_frames + max_recent_frames
    max_mem_tokens = max(1, max_mem_frames * s_feat + max_obj_ptrs)

    qmode = normalize_vision_quant_mode(vision_quant_mode)
    pw_dt = "bfloat16" if qmode == "bf16_tc" else ("float16" if qmode not in ("fp32", "fp32_fused") else "float32")
    ve_ops: list = []

    def ve_c(n: str, a: np.ndarray, dt: str = "float32") -> str:
        np_dt = np.float16 if dt == "float16" else np.float32
        c = Constant([], [n], value=np.ascontiguousarray(a, dtype=np_dt), dtype=dt)
        c.name = f"c_{n}"
        ve_ops.append(c)
        return n

    v_pw = ve_c("ve_pw", weights["vision.patch_weight"], dt=pw_dt)
    v_pb = ve_c("ve_pb", weights["vision.patch_bias"])
    v_pos = ve_c("ve_pos", weights["vision.pos_embed"])
    ve_ops.append(VisionPatchEmbed(["image", v_pw, v_pb, v_pos], ["ve_h0"], patch_h=patch_size, patch_w=patch_size, dtype="float32"))
    cur = "ve_h0"
    for i in range(encoder_depth):
        p = f"vision.blocks.{i}."
        w1, b1 = weights[f"{p}norm1.weight"], weights[f"{p}norm1.bias"]
        ve_ops.append(LayerNormalization([cur, ve_c(f"ve_l{i}_nw1", w1), ve_c(f"ve_l{i}_nb1", b1)], [f"ve_l{i}_n1"], axis=-1, epsilon=ln_eps))
        s1 = _sim_dino_ln(w1, b1, 20263101 + i * 7) if "awq" in qmode else None
        emit_vision_linear_op(ve_ops, f"ve_l{i}_n1", weights[f"{p}wq"], None, f"ve_l{i}_q", f"ve_l{i}_wq", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=s1)
        emit_vision_linear_op(ve_ops, f"ve_l{i}_n1", weights[f"{p}wk"], None, f"ve_l{i}_k", f"ve_l{i}_wk", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=s1)
        emit_vision_linear_op(ve_ops, f"ve_l{i}_n1", weights[f"{p}wv"], None, f"ve_l{i}_v", f"ve_l{i}_wv", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=s1)
        ve_ops.append(FlashAttention([f"ve_l{i}_q", f"ve_l{i}_k", f"ve_l{i}_v"], [f"ve_l{i}_fa"], q_num_heads=num_heads, kv_num_heads=num_heads, is_causal=0, dtype="float32"))
        fa_s = (s1 @ np.asarray(weights[f"{p}wv"], dtype=np.float32)) if s1 is not None else None
        emit_vision_linear_op(ve_ops, f"ve_l{i}_fa", weights[f"{p}wo"], None, f"ve_l{i}_ao", f"ve_l{i}_wo", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=fa_s)
        ve_ops.append(Add([cur, f"ve_l{i}_ao"], [f"ve_l{i}_r1"], dtype="float32"))

        w2, b2 = weights[f"{p}norm2.weight"], weights[f"{p}norm2.bias"]
        ve_ops.append(LayerNormalization([f"ve_l{i}_r1", ve_c(f"ve_l{i}_nw2", w2), ve_c(f"ve_l{i}_nb2", b2)], [f"ve_l{i}_n2"], axis=-1, epsilon=ln_eps))
        s2 = _sim_dino_ln(w2, b2, 20263201 + i * 11) if "awq" in qmode else None
        emit_vision_linear_op(ve_ops, f"ve_l{i}_n2", weights[f"{p}fc1"], None, f"ve_l{i}_act", f"ve_l{i}_fc1", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="gelu_tanh", tc_mode=vision_tc_mode, act_samples=s2)
        act_s = _sim_gelu_tanh_np(s2 @ np.asarray(weights[f"{p}fc1"], dtype=np.float32)) if s2 is not None else None
        emit_vision_linear_op(ve_ops, f"ve_l{i}_act", weights[f"{p}fc2"], None, f"ve_l{i}_f2", f"ve_l{i}_fc2", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=act_s)
        nxt = f"ve_h{i + 1}"
        ve_ops.append(Add([f"ve_l{i}_r1", f"ve_l{i}_f2"], [nxt], dtype="float32"))
        cur = nxt
    ve_ops.append(LayerNormalization([cur, ve_c("ve_fnw", weights["vision.norm.weight"]), ve_c("ve_fnb", weights["vision.norm.bias"])], ["pix_feat"], axis=-1, epsilon=ln_eps))
    ve_g = Graph(ve_ops, ["image"], ["pix_feat"], optimize_ir=False)
    export_graph_to_otplan(ve_g, bdir / "vision_encoder.otplan", Tensor(1, 3, image_size, image_size, dtype="float32"))

    ma_ops: list = []

    def ma_c(n: str, a: np.ndarray) -> str:
        c = Constant([], [n], value=np.ascontiguousarray(a, dtype=np.float32), dtype="float32")
        c.name = f"c_{n}"
        ma_ops.append(c)
        return n

    cur_m = "curr_feat"
    for i in range(mem_attn_depth):
        p = f"mem_attn.layers.{i}."
        w1, b1 = weights[f"{p}norm1.weight"], weights[f"{p}norm1.bias"]
        ma_ops.append(LayerNormalization([cur_m, ma_c(f"ma_l{i}_nw1", w1), ma_c(f"ma_l{i}_nb1", b1)], [f"ma_l{i}_n1"], axis=-1, epsilon=ln_eps))
        ms1 = _sim_dino_ln(w1, b1, 20263301 + i * 7) if "awq" in qmode else None
        emit_vision_linear_op(ma_ops, f"ma_l{i}_n1", weights[f"{p}self_wq"], None, f"ma_l{i}_sq", f"ma_l{i}_swq", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=ms1)
        emit_vision_linear_op(ma_ops, f"ma_l{i}_n1", weights[f"{p}self_wk"], None, f"ma_l{i}_sk", f"ma_l{i}_swk", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=ms1)
        emit_vision_linear_op(ma_ops, f"ma_l{i}_n1", weights[f"{p}self_wv"], None, f"ma_l{i}_sv", f"ma_l{i}_swv", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=ms1)
        ma_ops.append(FlashAttention([f"ma_l{i}_sq", f"ma_l{i}_sk", f"ma_l{i}_sv"], [f"ma_l{i}_sfa"], q_num_heads=num_heads, kv_num_heads=num_heads, is_causal=0, dtype="float32"))
        sfa_s = (ms1 @ np.asarray(weights[f"{p}self_wv"], dtype=np.float32)) if ms1 is not None else None
        emit_vision_linear_op(ma_ops, f"ma_l{i}_sfa", weights[f"{p}self_wo"], None, f"ma_l{i}_sao", f"ma_l{i}_swo", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=sfa_s)
        ma_ops.append(Add([cur_m, f"ma_l{i}_sao"], [f"ma_l{i}_r1"], dtype="float32"))

        w2, b2 = weights[f"{p}norm2.weight"], weights[f"{p}norm2.bias"]
        wk2, bk2 = weights[f"{p}norm_kv.weight"], weights[f"{p}norm_kv.bias"]
        ma_ops.append(LayerNormalization([f"ma_l{i}_r1", ma_c(f"ma_l{i}_nw2", w2), ma_c(f"ma_l{i}_nb2", b2)], [f"ma_l{i}_nq"], axis=-1, epsilon=ln_eps))
        ma_ops.append(LayerNormalization(["memory_kv", ma_c(f"ma_l{i}_nwk", wk2), ma_c(f"ma_l{i}_nbk", bk2)], [f"ma_l{i}_nkv"], axis=-1, epsilon=ln_eps))
        ms_q = _sim_dino_ln(w2, b2, 20263401 + i * 7) if "awq" in qmode else None
        ms_kv = _sim_dino_ln(wk2, bk2, 20263501 + i * 7) if "awq" in qmode else None
        emit_vision_linear_op(ma_ops, f"ma_l{i}_nq", weights[f"{p}cross_wq"], None, f"ma_l{i}_cq", f"ma_l{i}_cwq", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=ms_q)
        emit_vision_linear_op(ma_ops, f"ma_l{i}_nkv", weights[f"{p}cross_wk"], None, f"ma_l{i}_ck", f"ma_l{i}_cwk", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=ms_kv)
        emit_vision_linear_op(ma_ops, f"ma_l{i}_nkv", weights[f"{p}cross_wv"], None, f"ma_l{i}_cv", f"ma_l{i}_cwv", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=ms_kv)
        ma_ops.append(FlashAttention([f"ma_l{i}_cq", f"ma_l{i}_ck", f"ma_l{i}_cv"], [f"ma_l{i}_cfa"], q_num_heads=num_heads, kv_num_heads=num_heads, is_causal=0, dtype="float32"))
        cfa_s = (ms_kv @ np.asarray(weights[f"{p}cross_wv"], dtype=np.float32)) if ms_kv is not None else None
        emit_vision_linear_op(ma_ops, f"ma_l{i}_cfa", weights[f"{p}cross_wo"], None, f"ma_l{i}_cao", f"ma_l{i}_cwo", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=cfa_s)
        ma_ops.append(Add([f"ma_l{i}_r1", f"ma_l{i}_cao"], [f"ma_l{i}_r2"], dtype="float32"))

        w3, b3 = weights[f"{p}norm3.weight"], weights[f"{p}norm3.bias"]
        ma_ops.append(LayerNormalization([f"ma_l{i}_r2", ma_c(f"ma_l{i}_nw3", w3), ma_c(f"ma_l{i}_nb3", b3)], [f"ma_l{i}_n3"], axis=-1, epsilon=ln_eps))
        ms3 = _sim_dino_ln(w3, b3, 20263601 + i * 7) if "awq" in qmode else None
        emit_vision_linear_op(ma_ops, f"ma_l{i}_n3", weights[f"{p}fc1"], None, f"ma_l{i}_act", f"ma_l{i}_fc1", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="gelu_tanh", tc_mode=vision_tc_mode, act_samples=ms3)
        mact_s = _sim_gelu_tanh_np(ms3 @ np.asarray(weights[f"{p}fc1"], dtype=np.float32)) if ms3 is not None else None
        emit_vision_linear_op(ma_ops, f"ma_l{i}_act", weights[f"{p}fc2"], None, f"ma_l{i}_f2", f"ma_l{i}_fc2", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=mact_s)
        nxt_m = f"ma_h{i + 1}"
        ma_ops.append(Add([f"ma_l{i}_r2", f"ma_l{i}_f2"], [nxt_m], dtype="float32"))
        cur_m = nxt_m
    ma_ops.append(LayerNormalization([cur_m, ma_c("ma_fnw", weights["mem_attn.norm.weight"]), ma_c("ma_fnb", weights["mem_attn.norm.bias"])], ["cond_feat"], axis=-1, epsilon=ln_eps))
    ma_g = Graph(ma_ops, ["curr_feat", "memory_kv"], ["cond_feat"], optimize_ir=False)
    export_graph_to_otplan(
        ma_g,
        bdir / "memory_attention.otplan",
        Tensor(1, s_feat, hidden_dim, dtype="float32"),
        Tensor(1, max_mem_tokens, hidden_dim, dtype="float32"),
    )

    md_ops: list = []

    def md_c(n: str, a: np.ndarray, dt: str = "float32") -> str:
        np_dt = np.int64 if dt == "int64" else np.float32
        c = Constant([], [n], value=np.ascontiguousarray(a, dtype=np_dt), dtype=dt)
        c.name = f"c_{n}"
        md_ops.append(c)
        return n

    out_tok_c = md_c("md_out_tokens", weights["decoder.output_tokens"].reshape(1, 2 + num_masks, hidden_dim))
    img_pe_c = md_c("md_image_pe", weights["decoder.image_pe"].reshape(1, s_feat, hidden_dim))
    md_ops.append(Concat([out_tok_c, "sparse_prompts"], ["md_t0"], axis=1))
    cur_t = "md_t0"
    cur_img = "cond_feat"

    for i in range(decoder_depth):
        p = f"decoder.layers.{i}."
        tw1, tb1 = weights[f"{p}tnorm1.weight"], weights[f"{p}tnorm1.bias"]
        md_ops.append(LayerNormalization([cur_t, md_c(f"md_l{i}_tnw1", tw1), md_c(f"md_l{i}_tnb1", tb1)], [f"md_l{i}_tn1"], axis=-1, epsilon=ln_eps))
        ts1 = _sim_dino_ln(tw1, tb1, 20263701 + i * 7) if "awq" in qmode else None
        emit_vision_linear_op(md_ops, f"md_l{i}_tn1", weights[f"{p}self_wq"], None, f"md_l{i}_sq", f"md_l{i}_swq", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=ts1)
        emit_vision_linear_op(md_ops, f"md_l{i}_tn1", weights[f"{p}self_wk"], None, f"md_l{i}_sk", f"md_l{i}_swk", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=ts1)
        emit_vision_linear_op(md_ops, f"md_l{i}_tn1", weights[f"{p}self_wv"], None, f"md_l{i}_sv", f"md_l{i}_swv", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=ts1)
        md_ops.append(FlashAttention([f"md_l{i}_sq", f"md_l{i}_sk", f"md_l{i}_sv"], [f"md_l{i}_sfa"], q_num_heads=num_heads, kv_num_heads=num_heads, is_causal=0, dtype="float32"))
        emit_vision_linear_op(md_ops, f"md_l{i}_sfa", weights[f"{p}self_wo"], None, f"md_l{i}_sao", f"md_l{i}_swo", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode)
        md_ops.append(Add([cur_t, f"md_l{i}_sao"], [f"md_l{i}_tr1"], dtype="float32"))

        md_ops.append(Add([cur_img, img_pe_c], [f"md_l{i}_ik"], dtype="float32"))
        emit_vision_linear_op(md_ops, f"md_l{i}_tr1", weights[f"{p}t2i_wq"], None, f"md_l{i}_t2i_q", f"md_l{i}_t2iq", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode)
        emit_vision_linear_op(md_ops, f"md_l{i}_ik", weights[f"{p}t2i_wk"], None, f"md_l{i}_t2i_k", f"md_l{i}_t2ik", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode)
        emit_vision_linear_op(md_ops, cur_img, weights[f"{p}t2i_wv"], None, f"md_l{i}_t2i_v", f"md_l{i}_t2iv", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode)
        md_ops.append(FlashAttention([f"md_l{i}_t2i_q", f"md_l{i}_t2i_k", f"md_l{i}_t2i_v"], [f"md_l{i}_t2i_fa"], q_num_heads=num_heads, kv_num_heads=num_heads, is_causal=0, dtype="float32"))
        emit_vision_linear_op(md_ops, f"md_l{i}_t2i_fa", weights[f"{p}t2i_wo"], None, f"md_l{i}_t2i_ao", f"md_l{i}_t2io", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode)
        md_ops.append(Add([f"md_l{i}_tr1", f"md_l{i}_t2i_ao"], [f"md_l{i}_tr2"], dtype="float32"))
        tw2, tb2 = weights[f"{p}tnorm2.weight"], weights[f"{p}tnorm2.bias"]
        md_ops.append(LayerNormalization([f"md_l{i}_tr2", md_c(f"md_l{i}_tnw2", tw2), md_c(f"md_l{i}_tnb2", tb2)], [f"md_l{i}_tn2"], axis=-1, epsilon=ln_eps))

        ts2 = _sim_dino_ln(tw2, tb2, 20263801 + i * 7) if "awq" in qmode else None
        emit_vision_linear_op(md_ops, f"md_l{i}_tn2", weights[f"{p}fc1"], None, f"md_l{i}_act", f"md_l{i}_fc1", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="gelu_tanh", tc_mode=vision_tc_mode, act_samples=ts2)
        tact_s = _sim_gelu_tanh_np(ts2 @ np.asarray(weights[f"{p}fc1"], dtype=np.float32)) if ts2 is not None else None
        emit_vision_linear_op(md_ops, f"md_l{i}_act", weights[f"{p}fc2"], None, f"md_l{i}_f2", f"md_l{i}_fc2", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=tact_s)
        md_ops.append(Add([f"md_l{i}_tn2", f"md_l{i}_f2"], [f"md_l{i}_tr3"], dtype="float32"))
        nxt_t = f"md_t{i + 1}"
        md_ops.append(LayerNormalization([f"md_l{i}_tr3", md_c(f"md_l{i}_tnw3", weights[f"{p}tnorm3.weight"]), md_c(f"md_l{i}_tnb3", weights[f"{p}tnorm3.bias"])], [nxt_t], axis=-1, epsilon=ln_eps))

        md_ops.append(Add([cur_img, img_pe_c], [f"md_l{i}_iq"], dtype="float32"))
        emit_vision_linear_op(md_ops, f"md_l{i}_iq", weights[f"{p}i2t_wq"], None, f"md_l{i}_i2t_q", f"md_l{i}_i2tq", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode)
        emit_vision_linear_op(md_ops, nxt_t, weights[f"{p}i2t_wk"], None, f"md_l{i}_i2t_k", f"md_l{i}_i2tk", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode)
        emit_vision_linear_op(md_ops, nxt_t, weights[f"{p}i2t_wv"], None, f"md_l{i}_i2t_v", f"md_l{i}_i2tv", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode)
        md_ops.append(FlashAttention([f"md_l{i}_i2t_q", f"md_l{i}_i2t_k", f"md_l{i}_i2t_v"], [f"md_l{i}_i2t_fa"], q_num_heads=num_heads, kv_num_heads=num_heads, is_causal=0, dtype="float32"))
        emit_vision_linear_op(md_ops, f"md_l{i}_i2t_fa", weights[f"{p}i2t_wo"], None, f"md_l{i}_i2t_ao", f"md_l{i}_i2to", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode)
        md_ops.append(Add([cur_img, f"md_l{i}_i2t_ao"], [f"md_l{i}_ir1"], dtype="float32"))
        nxt_img = f"md_img{i + 1}"
        md_ops.append(LayerNormalization([f"md_l{i}_ir1", md_c(f"md_l{i}_inw", weights[f"{p}inorm.weight"]), md_c(f"md_l{i}_inb", weights[f"{p}inorm.bias"])], [nxt_img], axis=-1, epsilon=ln_eps))
        cur_t, cur_img = nxt_t, nxt_img

    md_ops.append(LayerNormalization([cur_t, md_c("md_ftnw", weights["decoder.final_norm.weight"]), md_c("md_ftnb", weights["decoder.final_norm.bias"])], ["md_tf"], axis=-1, epsilon=ln_eps))

    idx_iou = md_c("idx_iou", np.array([0], dtype=np.int64), dt="int64")
    idx_obj = md_c("idx_obj", np.array([1], dtype=np.int64), dt="int64")
    md_ops.append(Gather(["md_tf", idx_iou], ["tok_iou"], axis=1))
    md_ops.append(Gather(["md_tf", idx_obj], ["tok_obj"], axis=1))
    md_ops.append(MatMul(["tok_iou", md_c("iou_w1", weights["decoder.iou_head.w1"])], ["iou_h1"], dtype="float32"))
    _append_gelu_tanh(md_ops, "iou_h1", "iou_a1", "md_iou_gt")
    md_ops.append(MatMul(["iou_a1", md_c("iou_w2", weights["decoder.iou_head.w2"])], ["iou_scores0"], dtype="float32"))
    md_ops.append(Add(["iou_scores0", md_c("iou_b2", weights["decoder.iou_head.b2"])], ["iou_scores"], dtype="float32"))

    md_ops.append(MatMul(["tok_obj", md_c("obj_w1", weights["decoder.obj_score_head.w"])], ["obj_s0"], dtype="float32"))
    md_ops.append(Add(["obj_s0", md_c("obj_b1", weights["decoder.obj_score_head.b"])], ["obj_score_logit"], dtype="float32"))

    hyper_names: list[str] = []
    ptr_names: list[str] = []
    obj_ptr_w = md_c("ptr_w", weights["decoder.obj_ptr_proj.w"])
    obj_ptr_b = md_c("ptr_b", weights["decoder.obj_ptr_proj.b"])
    for m in range(num_masks):
        im_c = md_c(f"idx_m{m}", np.array([2 + m], dtype=np.int64), dt="int64")
        md_ops.append(Gather(["md_tf", im_c], [f"tok_m{m}"], axis=1))
        md_ops.append(MatMul([f"tok_m{m}", md_c(f"hyp_w1_{m}", weights[f"decoder.hyper.{m}.w1"])], [f"hyp_h1_{m}"], dtype="float32"))
        _append_gelu_tanh(md_ops, f"hyp_h1_{m}", f"hyp_a1_{m}", f"md_hyp_gt_{m}")
        md_ops.append(MatMul([f"hyp_a1_{m}", md_c(f"hyp_w2_{m}", weights[f"decoder.hyper.{m}.w2"])], [f"hyp_o0_{m}"], dtype="float32"))
        md_ops.append(Add([f"hyp_o0_{m}", md_c(f"hyp_b2_{m}", weights[f"decoder.hyper.{m}.b2"])], [f"hyp_out_{m}"], dtype="float32"))
        hyper_names.append(f"hyp_out_{m}")

        md_ops.append(MatMul([f"tok_m{m}", obj_ptr_w], [f"ptr_o0_{m}"], dtype="float32"))
        md_ops.append(Add([f"ptr_o0_{m}", obj_ptr_b], [f"ptr_out_{m}"], dtype="float32"))
        ptr_names.append(f"ptr_out_{m}")

    md_ops.append(Concat(hyper_names, ["hyper_in"], axis=1))
    md_ops.append(Concat(ptr_names, ["obj_ptrs"], axis=1))
    up_w_c = md_c("md_up_w", weights["decoder.upscale.weight"])
    up_b_c = md_c("md_up_b", weights["decoder.upscale.bias"])
    md_ops.append(
        Sam2DecodeMasks(
            [cur_img, "hyper_in", up_w_c, up_b_c],
            ["low_res_masks"],
            grid_h=gh,
            grid_w=gw,
            scale_factor=upscale_factor,
            act_gelu=1,
            dtype="float32",
        )
    )
    md_g = Graph(md_ops, ["cond_feat", "sparse_prompts"], ["low_res_masks", "iou_scores", "obj_score_logit", "obj_ptrs"], optimize_ir=False)
    export_graph_to_otplan(
        md_g,
        bdir / "mask_decoder.otplan",
        Tensor(1, s_feat, hidden_dim, dtype="float32"),
        Tensor(1, max_prompts, hidden_dim, dtype="float32"),
    )

    me_ops: list = []

    def me_c(n: str, a: np.ndarray, dt: str = "float32") -> str:
        np_dt = np.float16 if dt == "float16" else np.float32
        c = Constant([], [n], value=np.ascontiguousarray(a, dtype=np_dt), dtype=dt)
        c.name = f"c_{n}"
        me_ops.append(c)
        return n

    md_pw = me_c("me_mpw", weights["mem_enc.mask_down_weight"], dt=pw_dt)
    md_pb = me_c("me_mpb", weights["mem_enc.mask_down_bias"])
    me_ops.append(VisionPatchEmbed(["pred_mask_prob", md_pw, md_pb], ["me_mdown"], patch_h=upscale_factor, patch_w=upscale_factor, dtype="float32"))
    me_ops.append(Add(["pix_feat", "me_mdown"], ["me_sum0"], dtype="float32"))
    me_w1, me_b1 = weights["mem_enc.norm1.weight"], weights["mem_enc.norm1.bias"]
    me_ops.append(LayerNormalization(["me_sum0", me_c("me_nw1", me_w1), me_c("me_nb1", me_b1)], ["me_n1"], axis=-1, epsilon=ln_eps))
    mes1 = _sim_dino_ln(me_w1, me_b1, 20263901) if "awq" in qmode else None
    emit_vision_linear_op(me_ops, "me_n1", weights["mem_enc.fc1"], None, "me_act", "me_fc1", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="gelu_tanh", tc_mode=vision_tc_mode, act_samples=mes1)
    meact_s = _sim_gelu_tanh_np(mes1 @ np.asarray(weights["mem_enc.fc1"], dtype=np.float32)) if mes1 is not None else None
    emit_vision_linear_op(me_ops, "me_act", weights["mem_enc.fc2"], None, "me_f2", "me_fc2", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=meact_s)
    me_ops.append(Add(["me_sum0", "me_f2"], ["me_res"], dtype="float32"))
    me_w2, me_b2 = weights["mem_enc.norm2.weight"], weights["mem_enc.norm2.bias"]
    me_ops.append(LayerNormalization(["me_res", me_c("me_nw2", me_w2), me_c("me_nb2", me_b2)], ["me_n2"], axis=-1, epsilon=ln_eps))
    mes2 = _sim_dino_ln(me_w2, me_b2, 20263907) if "awq" in qmode else None
    emit_vision_linear_op(me_ops, "me_n2", weights["mem_enc.out_proj.w"], weights["mem_enc.out_proj.b"], "maskmem_feat", "me_op", quant_mode=qmode, group_size=vision_quant_group_size, hadamard_block=vision_hadamard_block, act_mode="none", tc_mode=vision_tc_mode, act_samples=mes2)
    me_g = Graph(me_ops, ["pix_feat", "pred_mask_prob"], ["maskmem_feat"], optimize_ir=False)
    export_graph_to_otplan(
        me_g,
        bdir / "memory_encoder.otplan",
        Tensor(1, s_feat, hidden_dim, dtype="float32"),
        Tensor(1, 1, mask_h, mask_w, dtype="float32"),
    )

    no_mem = np.ascontiguousarray(weights["aux.no_mem_embed"].reshape(hidden_dim), dtype=np.float32)
    tpos = np.ascontiguousarray(weights["aux.tpos_enc"].reshape(max_tpos, hidden_dim), dtype=np.float32)
    pe_mat = np.ascontiguousarray(weights["aux.pe_matrix"].reshape(2, hidden_dim // 2), dtype=np.float32)
    pt_lbl = np.ascontiguousarray(weights["aux.point_label_embeds"].reshape(5, hidden_dim), dtype=np.float32)
    aux_blob = b"".join([no_mem.tobytes(), tpos.tobytes(), pe_mat.tobytes(), pt_lbl.tobytes()])
    (bdir / "sam2_aux_weights.bin").write_bytes(aux_blob)

    cfg = {
        "format": "orinflow_sam2_v1",
        "image_size": image_size,
        "patch_size": patch_size,
        "grid_h": gh,
        "grid_w": gw,
        "s_feat": s_feat,
        "hidden_dim": hidden_dim,
        "num_heads": num_heads,
        "num_masks": num_masks,
        "upscale_factor": upscale_factor,
        "hyper_dim": hyper_dim,
        "mask_h": mask_h,
        "mask_w": mask_w,
        "max_mem_tokens": max_mem_tokens,
        "max_prompts": max_prompts,
        "max_tpos": max_tpos,
        "max_prompted_frames": max_prompted_frames,
        "max_recent_frames": max_recent_frames,
        "max_obj_ptrs": max_obj_ptrs,
        "vision_quant_mode": qmode,
        "vision_quant_group_size": int(vision_quant_group_size),
        "vision_hadamard_block": int(vision_hadamard_block),
    }
    (bdir / "sam2_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


class Sam2StreamingMemoryBank:
    def __init__(
        self,
        *,
        s_feat: int,
        hidden_dim: int,
        no_mem_embed: np.ndarray,
        tpos_enc: np.ndarray,
        max_prompted_frames: int = 2,
        max_recent_frames: int = 4,
        max_obj_ptrs: int = 6,
    ):
        self.s_feat = int(s_feat)
        self.hidden_dim = int(hidden_dim)
        self.no_mem_embed = np.ascontiguousarray(no_mem_embed.reshape(1, 1, self.hidden_dim), dtype=np.float32)
        self.tpos_enc = np.ascontiguousarray(tpos_enc.reshape(-1, self.hidden_dim), dtype=np.float32)
        self.max_prompted_frames = int(max_prompted_frames)
        self.max_recent_frames = int(max_recent_frames)
        self.max_obj_ptrs = int(max_obj_ptrs)
        self.prompted_memories: list[tuple[int, np.ndarray]] = []
        self.recent_memories: list[tuple[int, np.ndarray]] = []
        self.obj_ptrs: list[tuple[int, np.ndarray]] = []

    def reset(self) -> None:
        self.prompted_memories.clear()
        self.recent_memories.clear()
        self.obj_ptrs.clear()

    @property
    def num_frames_stored(self) -> int:
        return len(self.prompted_memories) + len(self.recent_memories)

    @property
    def num_obj_ptrs_stored(self) -> int:
        return len(self.obj_ptrs)

    def build_memory_kv(self, current_frame_idx: int) -> np.ndarray:
        if not self.prompted_memories and not self.recent_memories and not self.obj_ptrs:
            return self.no_mem_embed.copy()
        chunks: list[np.ndarray] = []
        max_t = self.tpos_enc.shape[0]
        for _, feat in self.prompted_memories:
            chunks.append(feat + self.tpos_enc[0].reshape(1, 1, self.hidden_dim))
        for f_idx, feat in self.recent_memories:
            lag = max(1, min(max_t - 1, int(current_frame_idx - f_idx)))
            chunks.append(feat + self.tpos_enc[lag].reshape(1, 1, self.hidden_dim))
        for f_idx, ptr in self.obj_ptrs:
            lag = 0 if any(pf == f_idx for pf, _ in self.prompted_memories) else max(1, min(max_t - 1, int(current_frame_idx - f_idx)))
            chunks.append(ptr + self.tpos_enc[lag].reshape(1, 1, self.hidden_dim))
        return np.ascontiguousarray(np.concatenate(chunks, axis=1), dtype=np.float32)

    def commit(self, frame_idx: int, maskmem_feat: np.ndarray, obj_ptr: np.ndarray, is_prompted: bool) -> None:
        mf = np.ascontiguousarray(maskmem_feat.reshape(1, self.s_feat, self.hidden_dim), dtype=np.float32)
        op = np.ascontiguousarray(obj_ptr.reshape(1, 1, self.hidden_dim), dtype=np.float32)
        if is_prompted:
            self.prompted_memories = [(fi, x) for (fi, x) in self.prompted_memories if fi != frame_idx]
            self.prompted_memories.append((int(frame_idx), mf))
            if len(self.prompted_memories) > self.max_prompted_frames:
                self.prompted_memories.pop(0)
        else:
            if self.max_recent_frames > 0:
                self.recent_memories = [(fi, x) for (fi, x) in self.recent_memories if fi != frame_idx]
                self.recent_memories.append((int(frame_idx), mf))
                if len(self.recent_memories) > self.max_recent_frames:
                    self.recent_memories.pop(0)
        if self.max_obj_ptrs > 0:
            self.obj_ptrs = [(fi, x) for (fi, x) in self.obj_ptrs if fi != frame_idx]
            self.obj_ptrs.append((int(frame_idx), op))
            if len(self.obj_ptrs) > self.max_obj_ptrs:
                self.obj_ptrs.pop(0)


class Sam2VideoSession:
    def __init__(self, bundle_dir: str | Path, *, device: str = "cpu"):
        bdir = Path(bundle_dir).expanduser().resolve()
        self.cfg = json.loads((bdir / "sam2_config.json").read_text(encoding="utf-8"))
        self.device = device
        self.image_size = int(self.cfg["image_size"])
        self.s_feat = int(self.cfg["s_feat"])
        self.hidden_dim = int(self.cfg["hidden_dim"])
        self.num_masks = int(self.cfg["num_masks"])
        self.mask_h = int(self.cfg["mask_h"])
        self.mask_w = int(self.cfg["mask_w"])
        self.max_tpos = int(self.cfg["max_tpos"])

        self.vision_encoder = OTPlanSession(str(bdir / "vision_encoder.otplan"), device=device)
        self.memory_attention = OTPlanSession(str(bdir / "memory_attention.otplan"), device=device)
        self.mask_decoder = OTPlanSession(str(bdir / "mask_decoder.otplan"), device=device)
        self.memory_encoder = OTPlanSession(str(bdir / "memory_encoder.otplan"), device=device)

        raw = np.frombuffer((bdir / "sam2_aux_weights.bin").read_bytes(), dtype=np.float32)
        c = self.hidden_dim
        o1 = c
        o2 = o1 + self.max_tpos * c
        o3 = o2 + 2 * (c // 2)
        o4 = o3 + 5 * c
        self.no_mem_embed = raw[:o1].copy()
        self.tpos_enc = raw[o1:o2].reshape(self.max_tpos, c).copy()
        self.pe_matrix = raw[o2:o3].reshape(2, c // 2).copy()
        self.point_label_embeds = raw[o3:o4].reshape(5, c).copy()

        self.memory_bank = Sam2StreamingMemoryBank(
            s_feat=self.s_feat,
            hidden_dim=self.hidden_dim,
            no_mem_embed=self.no_mem_embed,
            tpos_enc=self.tpos_enc,
            max_prompted_frames=int(self.cfg["max_prompted_frames"]),
            max_recent_frames=int(self.cfg["max_recent_frames"]),
            max_obj_ptrs=int(self.cfg["max_obj_ptrs"]),
        )
        self._frame_cursor = 0
        self._mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
        self._std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)

    def reset_tracking(self) -> None:
        self.memory_bank.reset()
        self._frame_cursor = 0

    def _prepare_frame(self, frame: np.ndarray, normalize: bool) -> tuple[np.ndarray, tuple[int, int]]:
        arr = np.asarray(frame)
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D frame, got {arr.shape}")
        f = arr.astype(np.float32)
        if arr.dtype == np.uint8 or float(np.max(f)) > 2.0:
            f = f / 255.0
        chw = f if (f.shape[0] == 3 and f.shape[2] != 3) else np.transpose(f, (2, 0, 1))
        orig_hw = (int(chw.shape[1]), int(chw.shape[2]))
        rsz = _bilinear_resize_chw_f32(np.ascontiguousarray(chw, dtype=np.float32), self.image_size, self.image_size)
        if normalize:
            rsz = (rsz - self._mean) / self._std
        return np.ascontiguousarray(rsz[None, :, :, :], dtype=np.float32), orig_hw

    def step_frame(
        self,
        frame: np.ndarray,
        *,
        points: list[tuple[float, float, int]] | None = None,
        boxes: list[tuple[float, float, float, float]] | None = None,
        frame_idx: int | None = None,
        normalize: bool = True,
        mask_index: int = -1,
        update_memory: bool = True,
    ) -> dict:
        f_idx = self._frame_cursor if frame_idx is None else int(frame_idx)
        self._frame_cursor = f_idx + 1
        img_in, orig_hw = self._prepare_frame(frame, normalize=normalize)

        pix_feat = np.ascontiguousarray(self.vision_encoder.run(img_in).data, dtype=np.float32)
        mem_kv = self.memory_bank.build_memory_kv(f_idx)
        cond_feat = np.ascontiguousarray(self.memory_attention.run_dynamic(pix_feat, mem_kv).data, dtype=np.float32)

        has_prompt = bool(points) or bool(boxes)
        sparse_prompts = encode_sam2_sparse_prompts(
            self.pe_matrix,
            self.point_label_embeds,
            image_hw=orig_hw,
            points=points,
            boxes=boxes,
            append_pad_point=True,
        )
        dec_outs = self.mask_decoder.run_dynamic(cond_feat, sparse_prompts)
        low_masks = np.ascontiguousarray(dec_outs[0].data, dtype=np.float32)
        iou_scores = np.ascontiguousarray(dec_outs[1].data.reshape(-1), dtype=np.float32)
        obj_logit = float(dec_outs[2].data.reshape(-1)[0])
        obj_ptrs = np.ascontiguousarray(dec_outs[3].data, dtype=np.float32)

        best_idx = int(mask_index) if 0 <= int(mask_index) < self.num_masks else int(np.argmax(iou_scores))
        sel_low_logit = low_masks[0, best_idx]
        sel_prob_low = (1.0 / (1.0 + np.exp(-np.clip(sel_low_logit, -40.0, 40.0)))).astype(np.float32)

        if update_memory:
            mask_in = np.ascontiguousarray(sel_prob_low.reshape(1, 1, self.mask_h, self.mask_w), dtype=np.float32)
            maskmem = np.ascontiguousarray(self.memory_encoder.run(pix_feat, mask_in).data, dtype=np.float32)
            self.memory_bank.commit(f_idx, maskmem, obj_ptrs[:, best_idx : best_idx + 1, :], is_prompted=has_prompt)

        up_logit = _bilinear_resize_chw_f32(sel_low_logit[None, :, :], orig_hw[0], orig_hw[1])[0]
        binary_mask = (up_logit > 0.0).astype(np.uint8)
        return {
            "frame_idx": f_idx,
            "selected_mask_idx": best_idx,
            "iou_scores": iou_scores,
            "best_iou": float(iou_scores[best_idx]),
            "obj_score_logit": obj_logit,
            "is_occluded": bool(obj_logit < 0.0),
            "low_res_masks": low_masks,
            "mask_logits": up_logit,
            "binary_mask": binary_mask,
            "memory_kv_tokens": int(mem_kv.shape[1]),
            "stored_frames": self.memory_bank.num_frames_stored,
            "stored_obj_ptrs": self.memory_bank.num_obj_ptrs_stored,
        }
