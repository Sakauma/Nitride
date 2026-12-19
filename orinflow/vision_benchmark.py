from __future__ import annotations

from pathlib import Path
import tempfile
import time
import numpy as np

from nn.cuda_backend import (
    cuda_is_available,
    cuda_is_simulated,
    cuda_vision_tc_reset_stats,
    cuda_vision_tc_stats,
)
from nn.dinov3_sam2 import (
    DinoV3FeatureSession,
    Sam2VideoSession,
    build_dinov3_inv_freq,
    export_dinov3_to_otplan,
    export_sam2_pipeline_to_otplan_bundle,
)
from nn.otplan import OTPlanSession
from nn.qwen_vl_tower import (
    QwenVLMediaProcessor,
    export_qwen_vl_vision_tower_to_otplan,
    prune_visual_tokens_dart,
)
from nn.vision_quant_tc import normalize_vision_quant_mode, resolve_vision_hadamard_block
from orinflow.benchmark import ORIN_HARDWARE_PROFILES, _compute_sqnr_db


def _build_qwen_vl_outlier_weights(
    *,
    depth: int,
    hidden_size: int,
    intermediate_size: int,
    out_hidden_size: int,
    patch_size: int,
    temporal_patch_size: int,
    spatial_merge_size: int,
    outlier_scale: float,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    D = int(hidden_size)
    I = int(intermediate_size)
    O = int(out_hidden_size)
    ms2 = int(spatial_merge_size) * int(spatial_merge_size)
    base_s = 0.25 / np.sqrt(float(D))
    w: dict[str, np.ndarray] = {}
    w["patch_weight"] = (rng.standard_normal((D, 3, temporal_patch_size, patch_size, patch_size)) * 0.04).astype(np.float32)
    w["patch_bias"] = (rng.standard_normal((D,)) * 0.01).astype(np.float32)

    act_sp = np.array([0, D // 4, D // 2, (3 * D) // 4], dtype=int)
    w_sp = np.array([5 % D, (D // 4 + 7) % D, (D // 2 + 9) % D, ((3 * D) // 4 + 11) % D], dtype=int)

    def _mk_w(k_in: int, n_out: int, scale: float, spike_idx: np.ndarray, w_spike: float = 7.5) -> np.ndarray:
        mat = (rng.standard_normal((k_in, n_out)) * scale).astype(np.float32)
        mat[spike_idx % k_in, :] *= float(w_spike)
        return mat

    for li in range(depth):
        p = f"blocks.{li}."
        ln1 = np.ones((D,), dtype=np.float32)
        ln2 = np.ones((D,), dtype=np.float32)
        ln1[act_sp] = float(outlier_scale)
        ln2[(act_sp + 2) % D] = float(outlier_scale)
        w[f"{p}norm1.weight"] = ln1
        w[f"{p}norm1.bias"] = (rng.standard_normal((D,)) * 0.01).astype(np.float32)
        qk_s = 0.14 / np.sqrt(float(D))
        w[f"{p}attn.wq"] = _mk_w(D, D, qk_s, w_sp, 5.5)
        w[f"{p}attn.wk"] = _mk_w(D, D, qk_s, (w_sp + 3) % D, 5.5)
        w[f"{p}attn.wv"] = _mk_w(D, D, base_s, w_sp, 7.5)
        w[f"{p}attn.bq"] = (rng.standard_normal((D,)) * 0.01).astype(np.float32)
        w[f"{p}attn.bk"] = (rng.standard_normal((D,)) * 0.01).astype(np.float32)
        w[f"{p}attn.bv"] = (rng.standard_normal((D,)) * 0.01).astype(np.float32)
        w[f"{p}attn.wo"] = _mk_w(D, D, base_s, (w_sp + 6) % D, 8.0)
        w[f"{p}attn.bo"] = (rng.standard_normal((D,)) * 0.01).astype(np.float32)

        w[f"{p}norm2.weight"] = ln2
        w[f"{p}norm2.bias"] = (rng.standard_normal((D,)) * 0.01).astype(np.float32)
        fc1 = _mk_w(D, I, base_s, w_sp, 7.0)
        fc1_b = (rng.standard_normal((I,)) * 0.01).astype(np.float32)
        sp_i_act = np.array([1, I // 4 + 1, I // 2 + 1, (3 * I) // 4 + 1], dtype=int)
        sp_i_w = np.array([9 % I, (I // 4 + 11) % I, (I // 2 + 13) % I, ((3 * I) // 4 + 15) % I], dtype=int)
        fc1_b[sp_i_act] += float(outlier_scale * 0.6)
        w[f"{p}mlp.fc1.weight"] = fc1
        w[f"{p}mlp.fc1.bias"] = fc1_b
        w[f"{p}mlp.fc2.weight"] = _mk_w(I, D, 0.22 / np.sqrt(float(I)), sp_i_w, 8.5)
        w[f"{p}mlp.fc2.bias"] = (rng.standard_normal((D,)) * 0.01).astype(np.float32)

    mln = np.ones((D,), dtype=np.float32)
    mln[act_sp] = float(outlier_scale)
    w["merger.ln_q.weight"] = mln
    w["merger.ln_q.bias"] = (rng.standard_normal((D,)) * 0.01).astype(np.float32)
    m_dim = D * ms2
    m_w_sp = np.array([7, m_dim // 4 + 7, m_dim // 2 + 7, (3 * m_dim) // 4 + 7], dtype=int) % m_dim
    m_act_sp = np.array([2, m_dim // 4 + 2, m_dim // 2 + 2, (3 * m_dim) // 4 + 2], dtype=int) % m_dim
    m_fc1 = _mk_w(m_dim, m_dim, 0.22 / np.sqrt(float(m_dim)), m_w_sp, 8.0)
    m_fc1_b = (rng.standard_normal((m_dim,)) * 0.01).astype(np.float32)
    m_fc1_b[m_act_sp] += float(outlier_scale * 0.6)
    w["merger.mlp.0.weight"] = m_fc1
    w["merger.mlp.0.bias"] = m_fc1_b
    w["merger.mlp.2.weight"] = _mk_w(m_dim, O, 0.22 / np.sqrt(float(m_dim)), (m_w_sp + 5) % m_dim, 8.5)
    w["merger.mlp.2.bias"] = (rng.standard_normal((O,)) * 0.01).astype(np.float32)
    return w


def _build_dinov3_outlier_weights(
    *,
    depth: int,
    hidden_size: int,
    num_heads: int,
    intermediate_size: int,
    patch_size: int,
    num_registers: int,
    outlier_scale: float,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    D = int(hidden_size)
    I = int(intermediate_size)
    hd = D // int(num_heads)
    base_s = 0.25 / np.sqrt(float(D))
    qk_s = 0.14 / np.sqrt(float(D))
    act_sp = np.array([0, D // 4, D // 2, (3 * D) // 4], dtype=int)
    w_sp = np.array([6 % D, (D // 4 + 8) % D, (D // 2 + 10) % D, ((3 * D) // 4 + 12) % D], dtype=int)

    def _mk_w(k_in: int, n_out: int, scale: float, spike_idx: np.ndarray, w_spike: float = 7.5) -> np.ndarray:
        mat = (rng.standard_normal((k_in, n_out)) * scale).astype(np.float32)
        mat[spike_idx % k_in, :] *= float(w_spike)
        return mat

    w: dict[str, np.ndarray] = {}
    w["patch_weight"] = (rng.standard_normal((D, 3, patch_size, patch_size)) * 0.04).astype(np.float32)
    w["patch_bias"] = (rng.standard_normal((D,)) * 0.01).astype(np.float32)
    w["cls_token"] = (rng.standard_normal((D,)) * 0.05).astype(np.float32)
    w["register_tokens"] = (rng.standard_normal((num_registers, D)) * 0.05).astype(np.float32)
    w["inv_freq"] = build_dinov3_inv_freq(hd, rope_theta=100.0)

    for li in range(depth):
        p = f"blocks.{li}."
        ln1 = np.ones((D,), dtype=np.float32)
        ln2 = np.ones((D,), dtype=np.float32)
        ln1[act_sp] = float(outlier_scale)
        ln2[(act_sp + 3) % D] = float(outlier_scale)
        w[f"{p}norm1.weight"] = ln1
        w[f"{p}norm1.bias"] = (rng.standard_normal((D,)) * 0.01).astype(np.float32)
        w[f"{p}attn.wq"] = _mk_w(D, D, qk_s, w_sp, 5.5)
        w[f"{p}attn.wk"] = _mk_w(D, D, qk_s, (w_sp + 3) % D, 5.5)
        w[f"{p}attn.wv"] = _mk_w(D, D, base_s, w_sp, 7.5)
        w[f"{p}attn.wo"] = _mk_w(D, D, base_s, (w_sp + 5) % D, 8.0)
        w[f"{p}attn.bq"] = (rng.standard_normal((D,)) * 0.01).astype(np.float32)
        w[f"{p}attn.bk"] = (rng.standard_normal((D,)) * 0.01).astype(np.float32)
        w[f"{p}attn.bv"] = (rng.standard_normal((D,)) * 0.01).astype(np.float32)
        w[f"{p}attn.bo"] = (rng.standard_normal((D,)) * 0.01).astype(np.float32)
        w[f"{p}ls1"] = np.full((D,), 0.85, dtype=np.float32)
        w[f"{p}norm2.weight"] = ln2
        w[f"{p}norm2.bias"] = (rng.standard_normal((D,)) * 0.01).astype(np.float32)
        fc1 = _mk_w(D, I, base_s, w_sp, 7.0)
        fc1_b = (rng.standard_normal((I,)) * 0.01).astype(np.float32)
        sp_i_act = np.array([1, I // 4 + 1, I // 2 + 1, (3 * I) // 4 + 1], dtype=int)
        sp_i_w = np.array([9 % I, (I // 4 + 11) % I, (I // 2 + 13) % I, ((3 * I) // 4 + 15) % I], dtype=int)
        fc1_b[sp_i_act] += float(outlier_scale * 0.6)
        w[f"{p}mlp.fc1.weight"] = fc1
        w[f"{p}mlp.fc1.bias"] = fc1_b
        w[f"{p}mlp.fc2.weight"] = _mk_w(I, D, 0.22 / np.sqrt(float(I)), sp_i_w, 8.5)
        w[f"{p}mlp.fc2.bias"] = (rng.standard_normal((D,)) * 0.01).astype(np.float32)
        w[f"{p}ls2"] = np.full((D,), 0.85, dtype=np.float32)

    w["norm.weight"] = np.ones((D,), dtype=np.float32)
    w["norm.bias"] = np.zeros((D,), dtype=np.float32)
    return w


def _build_sam2_outlier_weights(
    *,
    image_size: int,
    patch_size: int,
    hidden_dim: int,
    encoder_depth: int,
    mem_attn_depth: int,
    decoder_depth: int,
    num_masks: int,
    upscale_factor: int,
    hyper_dim: int,
    max_tpos: int,
    outlier_scale: float,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    D = int(hidden_dim)
    gh = image_size // patch_size
    s_feat = gh * gh
    base_s = 0.22 / np.sqrt(float(D))
    qk_s = 0.12 / np.sqrt(float(D))
    act_sp = np.array([0, D // 4, D // 2, (3 * D) // 4], dtype=int)
    w_sp = np.array([5 % D, (D // 4 + 7) % D, (D // 2 + 9) % D, ((3 * D) // 4 + 11) % D], dtype=int)
    w: dict[str, np.ndarray] = {}
    w["vision.patch_weight"] = (rng.standard_normal((D, 3, patch_size, patch_size)) * 0.05).astype(np.float32)
    w["vision.patch_bias"] = (rng.standard_normal((D,)) * 0.01).astype(np.float32)
    w["vision.pos_embed"] = (rng.standard_normal((s_feat, D)) * 0.03).astype(np.float32)

    def _mk_ln() -> np.ndarray:
        ln = np.ones((D,), dtype=np.float32)
        ln[act_sp] = float(outlier_scale)
        return ln

    def _mk_lin(k_in: int, n_out: int, sc: float, w_spike: float = 7.0) -> np.ndarray:
        m = (rng.standard_normal((k_in, n_out)) * sc).astype(np.float32)
        sp_k = np.array([5, k_in // 4 + 7, k_in // 2 + 9, (3 * k_in) // 4 + 11], dtype=int) % k_in
        m[sp_k, :] *= float(w_spike)
        return m

    for i in range(encoder_depth):
        p = f"vision.blocks.{i}."
        w[f"{p}norm1.weight"] = _mk_ln()
        w[f"{p}norm1.bias"] = np.zeros((D,), dtype=np.float32)
        w[f"{p}wq"] = _mk_lin(D, D, qk_s, 5.0)
        w[f"{p}wk"] = _mk_lin(D, D, qk_s, 5.0)
        w[f"{p}wv"] = _mk_lin(D, D, base_s, 7.5)
        w[f"{p}wo"] = _mk_lin(D, D, base_s, 7.5)
        w[f"{p}norm2.weight"] = _mk_ln()
        w[f"{p}norm2.bias"] = np.zeros((D,), dtype=np.float32)
        w[f"{p}fc1"] = _mk_lin(D, D * 3, base_s, 7.0)
        w[f"{p}fc2"] = _mk_lin(D * 3, D, 0.20 / np.sqrt(float(D * 3)), 8.0)
    w["vision.norm.weight"] = np.ones((D,), dtype=np.float32)
    w["vision.norm.bias"] = np.zeros((D,), dtype=np.float32)

    for i in range(mem_attn_depth):
        p = f"mem_attn.layers.{i}."
        for nm in ("norm1", "norm2", "norm_kv", "norm3"):
            w[f"{p}{nm}.weight"] = _mk_ln()
            w[f"{p}{nm}.bias"] = np.zeros((D,), dtype=np.float32)
        for nm in ("self_wq", "self_wk", "cross_wq", "cross_wk"):
            w[f"{p}{nm}"] = _mk_lin(D, D, qk_s, 5.0)
        for nm in ("self_wv", "self_wo", "cross_wv", "cross_wo"):
            w[f"{p}{nm}"] = _mk_lin(D, D, base_s, 7.5)
        w[f"{p}fc1"] = _mk_lin(D, D * 2, base_s, 7.0)
        w[f"{p}fc2"] = _mk_lin(D * 2, D, 0.20 / np.sqrt(float(D * 2)), 8.0)
    w["mem_attn.norm.weight"] = np.ones((D,), dtype=np.float32)
    w["mem_attn.norm.bias"] = np.zeros((D,), dtype=np.float32)

    w["decoder.output_tokens"] = (rng.standard_normal((2 + num_masks, D)) * 0.08).astype(np.float32)
    w["decoder.image_pe"] = (rng.standard_normal((s_feat, D)) * 0.03).astype(np.float32)
    for i in range(decoder_depth):
        p = f"decoder.layers.{i}."
        for nm in ("tnorm1", "tnorm2", "tnorm3", "inorm"):
            w[f"{p}{nm}.weight"] = _mk_ln()
            w[f"{p}{nm}.bias"] = np.zeros((D,), dtype=np.float32)
        for nm in ("self_wq", "self_wk", "t2i_wq", "t2i_wk", "i2t_wq", "i2t_wk"):
            w[f"{p}{nm}"] = _mk_lin(D, D, qk_s, 5.0)
        for nm in ("self_wv", "self_wo", "t2i_wv", "t2i_wo", "i2t_wv", "i2t_wo"):
            w[f"{p}{nm}"] = _mk_lin(D, D, base_s, 7.5)
        w[f"{p}fc1"] = _mk_lin(D, D * 2, base_s, 7.0)
        w[f"{p}fc2"] = _mk_lin(D * 2, D, 0.20 / np.sqrt(float(D * 2)), 8.0)
    w["decoder.final_norm.weight"] = np.ones((D,), dtype=np.float32)
    w["decoder.final_norm.bias"] = np.zeros((D,), dtype=np.float32)
    w["decoder.iou_head.w1"] = (rng.standard_normal((D, D)) * base_s).astype(np.float32)
    w["decoder.iou_head.w2"] = (rng.standard_normal((D, num_masks)) * base_s).astype(np.float32)
    w["decoder.iou_head.b2"] = np.zeros((num_masks,), dtype=np.float32)
    w["decoder.obj_score_head.w"] = (rng.standard_normal((D, 1)) * base_s).astype(np.float32)
    w["decoder.obj_score_head.b"] = np.array([0.8], dtype=np.float32)
    w["decoder.obj_ptr_proj.w"] = (rng.standard_normal((D, D)) * base_s).astype(np.float32)
    w["decoder.obj_ptr_proj.b"] = np.zeros((D,), dtype=np.float32)
    for m in range(num_masks):
        w[f"decoder.hyper.{m}.w1"] = (rng.standard_normal((D, D)) * base_s).astype(np.float32)
        w[f"decoder.hyper.{m}.w2"] = (rng.standard_normal((D, hyper_dim)) * base_s).astype(np.float32)
        w[f"decoder.hyper.{m}.b2"] = np.zeros((hyper_dim,), dtype=np.float32)
    up_cols = upscale_factor * upscale_factor * hyper_dim
    w["decoder.upscale.weight"] = (rng.standard_normal((D, up_cols)) * 0.10).astype(np.float32)
    w["decoder.upscale.bias"] = np.zeros((up_cols,), dtype=np.float32)

    w["mem_enc.mask_down_weight"] = (rng.standard_normal((D, 1, upscale_factor, upscale_factor)) * 0.06).astype(np.float32)
    w["mem_enc.mask_down_bias"] = np.zeros((D,), dtype=np.float32)
    w["mem_enc.norm1.weight"] = _mk_ln()
    w["mem_enc.norm1.bias"] = np.zeros((D,), dtype=np.float32)
    w["mem_enc.fc1"] = _mk_lin(D, D * 2, base_s, 7.0)
    w["mem_enc.fc2"] = _mk_lin(D * 2, D, 0.20 / np.sqrt(float(D * 2)), 8.0)
    w["mem_enc.norm2.weight"] = np.ones((D,), dtype=np.float32)
    w["mem_enc.norm2.bias"] = np.zeros((D,), dtype=np.float32)
    w["mem_enc.out_proj.w"] = _mk_lin(D, D, base_s, 7.0)
    w["mem_enc.out_proj.b"] = np.zeros((D,), dtype=np.float32)

    w["aux.no_mem_embed"] = (rng.standard_normal((D,)) * 0.04).astype(np.float32)
    w["aux.tpos_enc"] = (rng.standard_normal((max_tpos, D)) * 0.04).astype(np.float32)
    w["aux.pe_matrix"] = (rng.standard_normal((2, D // 2)) * 0.5).astype(np.float32)
    w["aux.point_label_embeds"] = (rng.standard_normal((5, D)) * 0.08).astype(np.float32)
    return w


def _compute_roofline(flops: float, total_io_bytes: float, mode: str, hw: dict) -> float:
    ai = float(flops) / max(1.0, float(total_io_bytes))
    peak_tf = float(hw["fp32_cuda_tflops"]) if mode in ("fp32", "fp32_fused") else float(hw["fp16_tc_tflops_dense"])
    att_tf = min(peak_tf, (float(hw["lpddr5_bw_gbps"]) * 1e9 * ai) / 1e12)
    return (float(flops) / max(1e-9, att_tf * 1e12)) * 1000.0


def benchmark_vision_encoders_quant_tc(
    *,
    encoders: tuple[str, ...] | list[str] = ("qwen_vl_3d", "dinov3", "sam2"),
    modes: tuple[str, ...] | list[str] = (
        "fp32",
        "fp16_tc",
        "bf16_tc",
        "int4_plain",
        "int4_awq",
        "int4_hadamard",
        "int4_awq_hadamard",
    ),
    quant_group_size: int = 32,
    hadamard_block: int = 0,
    qwen_image_hw: tuple[int, int] = (256, 256),
    qwen_video_frames: int = 2,
    qwen_hidden_size: int = 128,
    qwen_depth: int = 3,
    dinov3_image_hw: tuple[int, int] = (256, 256),
    dinov3_hidden_size: int = 128,
    dinov3_depth: int = 3,
    sam2_image_size: int = 128,
    sam2_hidden_dim: int = 128,
    sam2_depth: int = 2,
    outlier_scale: float = 12.0,
    orin_profile: str = "agx_orin_64gb",
    device: str = "cuda",
    warmup: int = 1,
    repeat: int = 3,
    seed: int = 20261223,
) -> dict:
    if orin_profile not in ORIN_HARDWARE_PROFILES:
        raise ValueError(f"Unknown orin_profile {orin_profile!r}; available: {sorted(ORIN_HARDWARE_PROFILES)}")
    hw = dict(ORIN_HARDWARE_PROFILES[orin_profile])
    enc_list = [str(e).strip().lower() for e in encoders if str(e).strip()]
    for e in enc_list:
        if e not in ("qwen_vl_3d", "dinov3", "sam2"):
            raise ValueError(f"Unknown encoder {e!r}; expected 'qwen_vl_3d', 'dinov3', or 'sam2'")
    mode_list = [normalize_vision_quant_mode(m) for m in modes]
    ordered_modes = (["fp32"] + [m for m in mode_list if m != "fp32"]) if "fp32" in mode_list else list(mode_list)

    eff_dev = str(device).strip().lower()
    if eff_dev.startswith("cuda") and not cuda_is_available():
        eff_dev = "cpu"
    rep = max(1, int(repeat))
    rng = np.random.default_rng(int(seed))
    results: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="orinflow_vision_quant_bench_") as tmp_d:
        tmp_dir = Path(tmp_d)

        if "qwen_vl_3d" in enc_list:
            qh, qw = int(qwen_image_hw[0]), int(qwen_image_hw[1])
            qd = int(qwen_hidden_size)
            qi = qd * 3
            qo = qd * 2
            q_heads = max(2, qd // 32)
            q_tf = max(1, int(qwen_video_frames))
            w_qvl = _build_qwen_vl_outlier_weights(
                depth=int(qwen_depth),
                hidden_size=qd,
                intermediate_size=qi,
                out_hidden_size=qo,
                patch_size=16,
                temporal_patch_size=2,
                spatial_merge_size=2,
                outlier_scale=float(outlier_scale),
                seed=int(seed) + 11,
            )
            proc = QwenVLMediaProcessor(patch_size=16, temporal_patch_size=2, spatial_merge_size=2)
            if q_tf > 1:
                raw_vid = [rng.integers(0, 255, size=(qh, qw, 3), dtype=np.uint8) for _ in range(q_tf)]
                prep = proc.preprocess_video(raw_vid, target_hw=(qh, qw))
            else:
                raw_img = rng.integers(0, 255, size=(qh, qw, 3), dtype=np.uint8)
                prep = proc.preprocess_image(raw_img, target_hw=(qh, qw))
            frames_in = prep["frames"]
            pos_in = prep["vit_pos_ids"]
            n_patches = int(prep["num_patches"])
            n_merged = int(prep["num_merged_tokens"])

            ref_y = None
            ref_dart_idx = None
            fp32_ms = None
            fp32_bytes = None
            fp32_steps = None
            fp32_roof = None
            by_m: dict[str, dict] = {}

            for m in ordered_modes:
                plan_p = tmp_dir / f"qwen_vl_{m}.otplan"
                export_qwen_vl_vision_tower_to_otplan(
                    plan_p,
                    w_qvl,
                    depth=int(qwen_depth),
                    hidden_size=qd,
                    num_heads=q_heads,
                    intermediate_size=qi,
                    out_hidden_size=qo,
                    patch_size=16,
                    temporal_patch_size=2,
                    spatial_merge_size=2,
                    max_temporal_frames=max(2, q_tf),
                    max_image_h=qh,
                    max_image_w=qw,
                    vision_quant_mode=m,
                    vision_quant_group_size=int(quant_group_size),
                    vision_hadamard_block=int(hadamard_block),
                )
                f_bytes = int(plan_p.stat().st_size)
                with OTPlanSession(plan_p, device=eff_dev) as sess:
                    n_steps = int(sess.num_steps)
                    for _ in range(max(0, int(warmup))):
                        _ = sess.run_dynamic(frames_in, pos_in)
                    if eff_dev.startswith("cuda"):
                        cuda_vision_tc_reset_stats()
                    lats = []
                    out_y = None
                    for ri in range(rep):
                        t0 = time.perf_counter()
                        res = sess.run_dynamic(frames_in, pos_in)
                        t1 = time.perf_counter()
                        lats.append((t1 - t0) * 1000.0)
                        if ri == 0:
                            out_y = np.asarray(res.data, dtype=np.float32).copy()
                    tel = cuda_vision_tc_stats() if eff_dev.startswith("cuda") else {}

                med_ms = float(np.median(lats))
                _, kept_idx = prune_visual_tokens_dart(out_y, keep_ratio=0.5, num_pivots=4, device="cpu")
                if m == "fp32" or ref_y is None:
                    if m == "fp32":
                        ref_y = out_y
                        ref_dart_idx = set(int(x) for x in kept_idx.reshape(-1).tolist())
                        fp32_ms = med_ms
                        fp32_bytes = f_bytes
                        fp32_steps = n_steps
                    elif ref_y is None:
                        ref_y = out_y
                        ref_dart_idx = set(int(x) for x in kept_idx.reshape(-1).tolist())

                cur_dart = set(int(x) for x in kept_idx.reshape(-1).tolist())
                dart_ov = float(len(ref_dart_idx & cur_dart)) / float(max(1, len(ref_dart_idx)))
                sqnr = _compute_sqnr_db(ref_y, out_y)
                cos_sim = float(np.sum(ref_y * out_y) / max(1e-12, float(np.linalg.norm(ref_y) * np.linalg.norm(out_y))))

                k_patch = 3 * 2 * 16 * 16
                lin_flops = float(qwen_depth) * (
                    4.0 * 2.0 * n_patches * qd * qd
                    + 2.0 * 2.0 * n_patches * qd * qi
                    + 4.0 * n_patches * n_patches * qd
                ) + 2.0 * n_patches * k_patch * qd + 2.0 * n_merged * (4 * qd) * (4 * qd) + 2.0 * n_merged * (4 * qd) * qo
                had_b = resolve_vision_hadamard_block(qd, hadamard_block)
                had_fl = (float(qwen_depth) * 6.0 * n_patches * qd * np.log2(max(2, had_b))) if "hadamard" in m else 0.0
                fp32_w_b = float(qwen_depth * (4 * qd * qd + 2 * qd * qi) + k_patch * qd + (4 * qd) * (4 * qd) + (4 * qd) * qo) * 4.0
                act_w_b = float(tel.get("weight_bytes_actual_read", 0) // rep) if tel.get("weight_bytes_actual_read", 0) > 0 else (
                    fp32_w_b if m in ("fp32", "fp32_fused") else (fp32_w_b * 0.5 if m in ("fp16_tc", "bf16_tc") else fp32_w_b * 0.141)
                )
                unfused_act_b = float((qwen_depth * n_patches * qi + n_merged * 4 * qd) * 9 * 8) if m == "fp32" else 0.0
                base_act_b = float(qwen_depth * n_patches * qd * 10 * 2) + unfused_act_b
                roof_ms = _compute_roofline(lin_flops + had_fl, act_w_b + base_act_b, m, hw)
                if m == "fp32":
                    fp32_roof = roof_ms

                by_m[m] = {
                    "encoder": "qwen_vl_3d",
                    "mode": m,
                    "input_desc": f"{q_tf}x{qh}x{qw}",
                    "num_patches": n_patches,
                    "output_tokens": n_merged,
                    "otplan_file_bytes": f_bytes,
                    "file_compression_vs_fp32": round(float(fp32_bytes or f_bytes) / float(max(1, f_bytes)), 3),
                    "num_graph_steps": n_steps,
                    "first_frame_latency_ms": round(med_ms, 4),
                    "host_speedup_vs_fp32": round((fp32_ms / med_ms) if (fp32_ms and med_ms > 0) else 1.0, 3),
                    "visual_tokens_per_sec": round((n_patches * 1000.0) / max(1e-6, med_ms), 1),
                    "sqnr_db": round(sqnr, 2),
                    "cosine_sim": round(cos_sim, 6),
                    "dart_top_token_overlap": round(dart_ov, 4),
                    "weight_bytes_read": int(act_w_b),
                    "weight_dram_reduction_vs_fp32": round(fp32_w_b / max(1.0, act_w_b), 2),
                    "mma_16x16x16_tiles": int(tel.get("mma_16x16x16_tiles", 0) // rep),
                    "hadamard_rotated_rows": int(tel.get("hadamard_rotated_rows", 0) // rep),
                    "awq_scaled_calls": int(tel.get("awq_scaled_calls", 0) // rep),
                    "fused_activation_calls": int(tel.get("fused_activation_calls", 0) // rep),
                    "orin_roofline_latency_ms": round(roof_ms, 4),
                    "orin_roofline_speedup_vs_fp32": round((fp32_roof / roof_ms) if (fp32_roof and roof_ms > 0) else 1.0, 2),
                }
            for m in mode_list:
                r = by_m[m]
                if fp32_bytes:
                    r["file_compression_vs_fp32"] = round(float(fp32_bytes) / float(max(1, r["otplan_file_bytes"])), 3)
                if fp32_ms and r["first_frame_latency_ms"] > 0:
                    r["host_speedup_vs_fp32"] = round(fp32_ms / r["first_frame_latency_ms"], 3)
                if fp32_roof and r["orin_roofline_latency_ms"] > 0:
                    r["orin_roofline_speedup_vs_fp32"] = round(fp32_roof / r["orin_roofline_latency_ms"], 2)
                if fp32_steps:
                    r["step_reduction_vs_fp32"] = round(float(fp32_steps) / float(max(1, r["num_graph_steps"])), 2)
                results.append(r)

        if "dinov3" in enc_list:
            dh, dw = int(dinov3_image_hw[0]), int(dinov3_image_hw[1])
            dd = int(dinov3_hidden_size)
            di = dd * 3
            d_heads = max(2, dd // 32)
            w_dino = _build_dinov3_outlier_weights(
                depth=int(dinov3_depth),
                hidden_size=dd,
                num_heads=d_heads,
                intermediate_size=di,
                patch_size=16,
                num_registers=4,
                outlier_scale=float(outlier_scale),
                seed=int(seed) + 29,
            )
            raw_dimg = rng.integers(0, 255, size=(dh, dw, 3), dtype=np.uint8)
            n_sp = (dh // 16) * (dw // 16)
            s_tot = 1 + 4 + n_sp

            ref_toks = None
            ref_sim_map = None
            fp32_ms = None
            fp32_bytes = None
            fp32_steps = None
            fp32_roof = None
            by_m = {}

            for m in ordered_modes:
                plan_p = tmp_dir / f"dinov3_{m}.otplan"
                export_dinov3_to_otplan(
                    plan_p,
                    w_dino,
                    depth=int(dinov3_depth),
                    hidden_size=dd,
                    num_heads=d_heads,
                    intermediate_size=di,
                    patch_size=16,
                    num_register_tokens=4,
                    max_image_h=dh,
                    max_image_w=dw,
                    vision_quant_mode=m,
                    vision_quant_group_size=int(quant_group_size),
                    vision_hadamard_block=int(hadamard_block),
                )
                f_bytes = int(plan_p.stat().st_size)
                dsess = DinoV3FeatureSession(plan_p, patch_size=16, num_register_tokens=4, device=eff_dev)
                try:
                    n_steps = int(dsess.session.num_steps)
                    prep = dsess.processor.preprocess(raw_dimg, target_hw=(dh, dw))
                    pv = prep["pixel_values"]
                    for _ in range(max(0, int(warmup))):
                        _ = dsess.extract_features(pv, already_preprocessed=True)
                    if eff_dev.startswith("cuda"):
                        cuda_vision_tc_reset_stats()
                    lats = []
                    feat = None
                    for ri in range(rep):
                        t0 = time.perf_counter()
                        cur_f = dsess.extract_features(pv, already_preprocessed=True)
                        t1 = time.perf_counter()
                        lats.append((t1 - t0) * 1000.0)
                        if ri == 0:
                            feat = cur_f
                    tel = cuda_vision_tc_stats() if eff_dev.startswith("cuda") else {}
                finally:
                    dsess.session.close()

                med_ms = float(np.median(lats))
                out_toks = feat["tokens"]
                gh, gw = feat["grid_hw"]
                smap = DinoV3FeatureSession.patch_cosine_similarity_map(feat["patch_tokens"], (gh // 2, gw // 2), (gh, gw))
                if m == "fp32" or ref_toks is None:
                    if m == "fp32":
                        ref_toks = out_toks
                        ref_sim_map = smap
                        fp32_ms = med_ms
                        fp32_bytes = f_bytes
                        fp32_steps = n_steps
                    elif ref_toks is None:
                        ref_toks = out_toks
                        ref_sim_map = smap

                sqnr = _compute_sqnr_db(ref_toks, out_toks)
                cos_sim = float(np.sum(ref_toks * out_toks) / max(1e-12, float(np.linalg.norm(ref_toks) * np.linalg.norm(out_toks))))
                r_flat = ref_sim_map.reshape(-1) - float(np.mean(ref_sim_map))
                c_flat = smap.reshape(-1) - float(np.mean(smap))
                map_corr = float(np.sum(r_flat * c_flat) / max(1e-12, float(np.linalg.norm(r_flat) * np.linalg.norm(c_flat))))

                k_patch = 3 * 16 * 16
                lin_flops = float(dinov3_depth) * (
                    4.0 * 2.0 * s_tot * dd * dd
                    + 2.0 * 2.0 * s_tot * dd * di
                    + 4.0 * s_tot * s_tot * dd
                ) + 2.0 * n_sp * k_patch * dd
                had_b = resolve_vision_hadamard_block(dd, hadamard_block)
                had_fl = (float(dinov3_depth) * 6.0 * s_tot * dd * np.log2(max(2, had_b))) if "hadamard" in m else 0.0
                fp32_w_b = float(dinov3_depth * (4 * dd * dd + 2 * dd * di) + k_patch * dd) * 4.0
                act_w_b = float(tel.get("weight_bytes_actual_read", 0) // rep) if tel.get("weight_bytes_actual_read", 0) > 0 else (
                    fp32_w_b if m in ("fp32", "fp32_fused") else (fp32_w_b * 0.5 if m in ("fp16_tc", "bf16_tc") else fp32_w_b * 0.141)
                )
                unfused_act_b = float(dinov3_depth * s_tot * di * 9 * 8) if m == "fp32" else 0.0
                roof_ms = _compute_roofline(lin_flops + had_fl, act_w_b + float(dinov3_depth * s_tot * dd * 10 * 2) + unfused_act_b, m, hw)
                if m == "fp32":
                    fp32_roof = roof_ms

                by_m[m] = {
                    "encoder": "dinov3",
                    "mode": m,
                    "input_desc": f"1x{dh}x{dw}",
                    "num_patches": n_sp,
                    "output_tokens": s_tot,
                    "otplan_file_bytes": f_bytes,
                    "file_compression_vs_fp32": round(float(fp32_bytes or f_bytes) / float(max(1, f_bytes)), 3),
                    "num_graph_steps": n_steps,
                    "first_frame_latency_ms": round(med_ms, 4),
                    "host_speedup_vs_fp32": round((fp32_ms / med_ms) if (fp32_ms and med_ms > 0) else 1.0, 3),
                    "visual_tokens_per_sec": round((s_tot * 1000.0) / max(1e-6, med_ms), 1),
                    "sqnr_db": round(sqnr, 2),
                    "cosine_sim": round(cos_sim, 6),
                    "dense_map_corr": round(map_corr, 6),
                    "weight_bytes_read": int(act_w_b),
                    "weight_dram_reduction_vs_fp32": round(fp32_w_b / max(1.0, act_w_b), 2),
                    "mma_16x16x16_tiles": int(tel.get("mma_16x16x16_tiles", 0) // rep),
                    "hadamard_rotated_rows": int(tel.get("hadamard_rotated_rows", 0) // rep),
                    "awq_scaled_calls": int(tel.get("awq_scaled_calls", 0) // rep),
                    "fused_activation_calls": int(tel.get("fused_activation_calls", 0) // rep),
                    "orin_roofline_latency_ms": round(roof_ms, 4),
                    "orin_roofline_speedup_vs_fp32": round((fp32_roof / roof_ms) if (fp32_roof and roof_ms > 0) else 1.0, 2),
                }
            for m in mode_list:
                r = by_m[m]
                if fp32_bytes:
                    r["file_compression_vs_fp32"] = round(float(fp32_bytes) / float(max(1, r["otplan_file_bytes"])), 3)
                if fp32_ms and r["first_frame_latency_ms"] > 0:
                    r["host_speedup_vs_fp32"] = round(fp32_ms / r["first_frame_latency_ms"], 3)
                if fp32_roof and r["orin_roofline_latency_ms"] > 0:
                    r["orin_roofline_speedup_vs_fp32"] = round(fp32_roof / r["orin_roofline_latency_ms"], 2)
                if fp32_steps:
                    r["step_reduction_vs_fp32"] = round(float(fp32_steps) / float(max(1, r["num_graph_steps"])), 2)
                results.append(r)

        if "sam2" in enc_list:
            sz = int(sam2_image_size)
            sd = int(sam2_hidden_dim)
            s_heads = max(2, sd // 32)
            s_ps = 8
            s_feat = (sz // s_ps) * (sz // s_ps)
            w_sam = _build_sam2_outlier_weights(
                image_size=sz,
                patch_size=s_ps,
                hidden_dim=sd,
                encoder_depth=int(sam2_depth),
                mem_attn_depth=int(sam2_depth),
                decoder_depth=int(sam2_depth),
                num_masks=3,
                upscale_factor=4,
                hyper_dim=16,
                max_tpos=8,
                outlier_scale=float(outlier_scale),
                seed=int(seed) + 47,
            )
            raw_simg = rng.integers(0, 255, size=(sz, sz, 3), dtype=np.uint8)
            pts = [(float(sz // 2), float(sz // 2), 1)]

            ref_logits = None
            ref_iou = None
            fp32_ms = None
            fp32_bytes = None
            fp32_steps = None
            fp32_roof = None
            by_m = {}

            for m in ordered_modes:
                bdir = tmp_dir / f"sam2_{m}"
                export_sam2_pipeline_to_otplan_bundle(
                    bdir,
                    w_sam,
                    image_size=sz,
                    patch_size=s_ps,
                    hidden_dim=sd,
                    num_heads=s_heads,
                    encoder_depth=int(sam2_depth),
                    mem_attn_depth=int(sam2_depth),
                    decoder_depth=int(sam2_depth),
                    vision_quant_mode=m,
                    vision_quant_group_size=int(quant_group_size),
                    vision_hadamard_block=int(hadamard_block),
                )
                f_bytes = sum(int((bdir / fn).stat().st_size) for fn in ("vision_encoder.otplan", "memory_attention.otplan", "mask_decoder.otplan", "memory_encoder.otplan"))
                ssess = Sam2VideoSession(bdir, device=eff_dev)
                try:
                    n_steps = (
                        int(ssess.vision_encoder.num_steps)
                        + int(ssess.memory_attention.num_steps)
                        + int(ssess.mask_decoder.num_steps)
                        + int(ssess.memory_encoder.num_steps)
                    )
                    for _ in range(max(0, int(warmup))):
                        ssess.reset_tracking()
                        _ = ssess.step_frame(raw_simg, frame_idx=0, points=pts)
                    if eff_dev.startswith("cuda"):
                        cuda_vision_tc_reset_stats()
                    lats = []
                    f_res = None
                    for ri in range(rep):
                        ssess.reset_tracking()
                        t0 = time.perf_counter()
                        cur_r = ssess.step_frame(raw_simg, frame_idx=0, points=pts)
                        t1 = time.perf_counter()
                        lats.append((t1 - t0) * 1000.0)
                        if ri == 0:
                            f_res = cur_r
                    tel = cuda_vision_tc_stats() if eff_dev.startswith("cuda") else {}
                finally:
                    ssess.vision_encoder.close()
                    ssess.memory_attention.close()
                    ssess.mask_decoder.close()
                    ssess.memory_encoder.close()

                med_ms = float(np.median(lats))
                logits = np.asarray(f_res["low_res_masks"], dtype=np.float32)
                best_iou_sc = float(f_res["best_iou"])
                if m == "fp32" or ref_logits is None:
                    if m == "fp32":
                        ref_logits = logits
                        ref_iou = best_iou_sc
                        fp32_ms = med_ms
                        fp32_bytes = f_bytes
                        fp32_steps = n_steps
                    elif ref_logits is None:
                        ref_logits = logits
                        ref_iou = best_iou_sc

                sqnr = _compute_sqnr_db(ref_logits, logits)
                cos_sim = float(np.sum(ref_logits * logits) / max(1e-12, float(np.linalg.norm(ref_logits) * np.linalg.norm(logits))))
                m_ref = ref_logits >= float(np.median(ref_logits))
                m_cur = logits >= float(np.median(logits))
                inter = int(np.sum(m_ref & m_cur))
                union = int(np.sum(m_ref | m_cur))
                mask_iou = float(inter) / float(max(1, union))

                fp32_w_b = float(
                    sam2_depth * (10 * sd * sd)
                    + sam2_depth * (12 * sd * sd)
                    + sam2_depth * (16 * sd * sd)
                    + 5 * sd * sd
                    + 3 * s_ps * s_ps * sd
                ) * 4.0
                act_w_b = float(tel.get("weight_bytes_actual_read", 0) // rep) if tel.get("weight_bytes_actual_read", 0) > 0 else (
                    fp32_w_b if m in ("fp32", "fp32_fused") else (fp32_w_b * 0.5 if m in ("fp16_tc", "bf16_tc") else fp32_w_b * 0.145)
                )
                lin_flops = 2.0 * float(s_feat) * (fp32_w_b / 4.0)
                unfused_act_b = float(sam2_depth * s_feat * sd * 3 * 9 * 8) if m == "fp32" else 0.0
                roof_ms = _compute_roofline(lin_flops, act_w_b + float(sam2_depth * s_feat * sd * 14 * 2) + unfused_act_b, m, hw)
                if m == "fp32":
                    fp32_roof = roof_ms

                by_m[m] = {
                    "encoder": "sam2",
                    "mode": m,
                    "input_desc": f"1x{sz}x{sz}",
                    "num_patches": s_feat,
                    "output_tokens": s_feat,
                    "otplan_file_bytes": f_bytes,
                    "file_compression_vs_fp32": round(float(fp32_bytes or f_bytes) / float(max(1, f_bytes)), 3),
                    "num_graph_steps": n_steps,
                    "first_frame_latency_ms": round(med_ms, 4),
                    "host_speedup_vs_fp32": round((fp32_ms / med_ms) if (fp32_ms and med_ms > 0) else 1.0, 3),
                    "visual_tokens_per_sec": round((s_feat * 1000.0) / max(1e-6, med_ms), 1),
                    "sqnr_db": round(sqnr, 2),
                    "cosine_sim": round(cos_sim, 6),
                    "mask_iou_vs_fp32": round(mask_iou, 6),
                    "iou_score_abs_err": round(abs(best_iou_sc - float(ref_iou or best_iou_sc)), 6),
                    "weight_bytes_read": int(act_w_b),
                    "weight_dram_reduction_vs_fp32": round(fp32_w_b / max(1.0, act_w_b), 2),
                    "mma_16x16x16_tiles": int(tel.get("mma_16x16x16_tiles", 0) // rep),
                    "hadamard_rotated_rows": int(tel.get("hadamard_rotated_rows", 0) // rep),
                    "awq_scaled_calls": int(tel.get("awq_scaled_calls", 0) // rep),
                    "fused_activation_calls": int(tel.get("fused_activation_calls", 0) // rep),
                    "orin_roofline_latency_ms": round(roof_ms, 4),
                    "orin_roofline_speedup_vs_fp32": round((fp32_roof / roof_ms) if (fp32_roof and roof_ms > 0) else 1.0, 2),
                }
            for m in mode_list:
                r = by_m[m]
                if fp32_bytes:
                    r["file_compression_vs_fp32"] = round(float(fp32_bytes) / float(max(1, r["otplan_file_bytes"])), 3)
                if fp32_ms and r["first_frame_latency_ms"] > 0:
                    r["host_speedup_vs_fp32"] = round(fp32_ms / r["first_frame_latency_ms"], 3)
                if fp32_roof and r["orin_roofline_latency_ms"] > 0:
                    r["orin_roofline_speedup_vs_fp32"] = round(fp32_roof / r["orin_roofline_latency_ms"], 2)
                if fp32_steps:
                    r["step_reduction_vs_fp32"] = round(float(fp32_steps) / float(max(1, r["num_graph_steps"])), 2)
                results.append(r)

    return {
        "device": eff_dev,
        "cuda_simulated": bool(cuda_is_simulated()) if eff_dev.startswith("cuda") else False,
        "orin_hardware_profile": hw,
        "config": {
            "encoders": enc_list,
            "modes": mode_list,
            "quant_group_size": int(quant_group_size),
            "hadamard_block": int(hadamard_block),
            "outlier_scale": float(outlier_scale),
            "qwen_image_hw": tuple(int(x) for x in qwen_image_hw),
            "qwen_video_frames": int(qwen_video_frames),
            "dinov3_image_hw": tuple(int(x) for x in dinov3_image_hw),
            "sam2_image_size": int(sam2_image_size),
        },
        "vision_encoder_results": results,
    }
