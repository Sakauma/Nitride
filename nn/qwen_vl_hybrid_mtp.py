from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterator
import numpy as np

from nn.hf_converter import (
    SafeTensorsArchive,
    convert_hf_safetensors_to_otplan,
    convert_hf_tokenizer_json_to_otbpe,
    save_safetensors_file,
)
from nn.llm_tools import SamplingConfig, sample_logits
from nn.otplan import OTPlanSession
from nn.qwen_hybrid_mtp import convert_hf_qwen_mtp_to_otplan
from nn.qwen_vl_tower import (
    QWEN_IMAGE_TOKEN_ID,
    QWEN_VIDEO_TOKEN_ID,
    QWEN_VISION_END_ID,
    QWEN_VISION_START_ID,
    QwenVLMediaProcessor,
    build_qwen_vl_mrope_position_ids,
    convert_hf_qwen_vision_tower_to_otplan,
    prune_visual_tokens_dart,
)


@dataclass(frozen=True)
class QwenVLHybridMTPStreamEvent:
    step_index: int
    token_id: int
    source: str
    burst_index: int
    burst_size: int
    committed_seq_len: int
    mrope_pos: int
    vision_hibernated: bool

    def to_dict(self) -> dict:
        return asdict(self)


def build_synthetic_qwen3_8_vl_hybrid_checkpoint(
    out_dir: str | Path,
    *,
    vit_depth: int = 2,
    vit_hidden_size: int = 32,
    vit_num_heads: int = 4,
    vit_intermediate_size: int = 64,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    spatial_merge_size: int = 2,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_hidden_layers: int = 4,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 16,
    linear_num_key_heads: int = 2,
    linear_num_value_heads: int = 4,
    linear_key_head_dim: int = 16,
    linear_value_head_dim: int = 16,
    linear_conv_kernel_dim: int = 4,
    partial_rotary_factor: float = 0.5,
    mrope_section: list[int] | None = None,
    vocab_size: int = 96,
    mtp_mode: str = "aligned",
    mtp_layer_type: str = "full_attention",
    output_gate_type: str = "swish",
    seed: int = 20261218,
) -> dict:
    dst = Path(out_dir).expanduser().resolve()
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    rot_dim = max(2, (int(round(head_dim * float(partial_rotary_factor))) // 2) * 2)
    if rot_dim > head_dim:
        rot_dim = head_dim
    rhalf = rot_dim // 2
    if mrope_section is not None and len(mrope_section) == 3 and sum(int(x) for x in mrope_section) == rhalf:
        eff_mrope_sec = [int(x) for x in mrope_section]
    else:
        s0 = rhalf // 3
        s1 = (rhalf - s0) // 2
        eff_mrope_sec = [s0, s1, rhalf - s0 - s1]

    layer_types = [
        "full_attention" if ((i + 1) % 4 == 0) else "linear_attention"
        for i in range(num_hidden_layers)
    ]
    if "full_attention" not in layer_types:
        layer_types[-1] = "full_attention"

    cfg = {
        "architectures": ["Qwen3_8VLForConditionalGeneration"],
        "model_type": "qwen3_5",
        "image_token_id": int(QWEN_IMAGE_TOKEN_ID),
        "video_token_id": int(QWEN_VIDEO_TOKEN_ID),
        "vision_start_token_id": int(QWEN_VISION_START_ID),
        "vision_end_token_id": int(QWEN_VISION_END_ID),
        "vision_config": {
            "depth": int(vit_depth),
            "hidden_size": int(vit_hidden_size),
            "num_heads": int(vit_num_heads),
            "intermediate_size": int(vit_intermediate_size),
            "out_hidden_size": int(hidden_size),
            "in_channels": 3,
            "patch_size": int(patch_size),
            "temporal_patch_size": int(temporal_patch_size),
            "spatial_merge_size": int(spatial_merge_size),
            "hidden_act": "gelu_pytorch_tanh",
        },
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": int(hidden_size),
            "intermediate_size": int(intermediate_size),
            "num_hidden_layers": int(num_hidden_layers),
            "full_attention_interval": 4,
            "layer_types": layer_types,
            "num_attention_heads": int(num_attention_heads),
            "num_key_value_heads": int(num_key_value_heads),
            "head_dim": int(head_dim),
            "attn_output_gate": True,
            "output_gate_type": str(output_gate_type),
            "linear_conv_kernel_dim": int(linear_conv_kernel_dim),
            "linear_num_key_heads": int(linear_num_key_heads),
            "linear_num_value_heads": int(linear_num_value_heads),
            "linear_key_head_dim": int(linear_key_head_dim),
            "linear_value_head_dim": int(linear_value_head_dim),
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": False,
            "partial_rotary_factor": float(partial_rotary_factor),
            "rope_parameters": {
                "partial_rotary_factor": float(partial_rotary_factor),
                "mrope_section": eff_mrope_sec,
                "mrope_interleaved": True,
            },
            "rope_theta": 10000000.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": False,
            "vocab_size": int(vocab_size),
        },
    }

    tensors: dict[str, np.ndarray] = {}
    vd = int(vit_hidden_size)
    vi = int(vit_intermediate_size)
    ms = int(spatial_merge_size)
    H = int(hidden_size)
    V = int(vocab_size)

    tensors["visual.patch_embed.proj.weight"] = (
        rng.standard_normal((vd, 3, int(temporal_patch_size), int(patch_size), int(patch_size))) * 0.08
    ).astype(np.float32)
    tensors["visual.patch_embed.proj.bias"] = (rng.standard_normal((vd,)) * 0.01).astype(np.float32)
    for bi in range(int(vit_depth)):
        vp = f"visual.blocks.{bi}."
        tensors[f"{vp}norm1.weight"] = np.ones((vd,), dtype=np.float32)
        tensors[f"{vp}norm1.bias"] = np.zeros((vd,), dtype=np.float32)
        tensors[f"{vp}attn.qkv.weight"] = (rng.standard_normal((3 * vd, vd)) * 0.08).astype(np.float32)
        tensors[f"{vp}attn.qkv.bias"] = (rng.standard_normal((3 * vd,)) * 0.01).astype(np.float32)
        tensors[f"{vp}attn.proj.weight"] = (rng.standard_normal((vd, vd)) * 0.08).astype(np.float32)
        tensors[f"{vp}attn.proj.bias"] = np.zeros((vd,), dtype=np.float32)
        tensors[f"{vp}norm2.weight"] = np.ones((vd,), dtype=np.float32)
        tensors[f"{vp}norm2.bias"] = np.zeros((vd,), dtype=np.float32)
        tensors[f"{vp}mlp.linear_fc1.weight"] = (rng.standard_normal((vi, vd)) * 0.08).astype(np.float32)
        tensors[f"{vp}mlp.linear_fc1.bias"] = np.zeros((vi,), dtype=np.float32)
        tensors[f"{vp}mlp.linear_fc2.weight"] = (rng.standard_normal((vd, vi)) * 0.08).astype(np.float32)
        tensors[f"{vp}mlp.linear_fc2.bias"] = np.zeros((vd,), dtype=np.float32)

    m_in = vd * ms * ms
    tensors["visual.merger.norm.weight"] = np.ones((vd,), dtype=np.float32)
    tensors["visual.merger.norm.bias"] = np.zeros((vd,), dtype=np.float32)
    tensors["visual.merger.linear_fc1.weight"] = (rng.standard_normal((m_in, m_in)) * 0.08).astype(np.float32)
    tensors["visual.merger.linear_fc1.bias"] = np.zeros((m_in,), dtype=np.float32)
    tensors["visual.merger.linear_fc2.weight"] = (rng.standard_normal((H, m_in)) * 0.08).astype(np.float32)
    tensors["visual.merger.linear_fc2.bias"] = np.zeros((H,), dtype=np.float32)

    emb = (rng.standard_normal((V, H)) * 0.25).astype(np.float32)
    lm_head = np.zeros((V, H), dtype=np.float32)
    for tok_i in range(V):
        nxt_i = (((tok_i + 1 - 4) % max(1, V - 4)) + 4) if V > 8 else ((tok_i + 1) % V)
        lm_head[nxt_i] = emb[tok_i] * 6.0
    lm_head += (rng.standard_normal((V, H)) * 0.03).astype(np.float32)

    p_fx = "model.language_model."
    tensors[f"{p_fx}embed_tokens.weight"] = emb
    tensors[f"{p_fx}norm.weight"] = np.ones((H,), dtype=np.float32)
    tensors["lm_head.weight"] = lm_head

    c_qkv = 2 * linear_num_key_heads * linear_key_head_dim + linear_num_value_heads * linear_value_head_dim
    v_tot = linear_num_value_heads * linear_value_head_dim
    w_scale = 0.02 if mtp_mode in {"aligned", "mixed"} else 0.08

    def _populate_layer(lp: str, kind: str, scale: float) -> None:
        tensors[f"{lp}input_layernorm.weight"] = np.ones((H,), dtype=np.float32)
        tensors[f"{lp}post_attention_layernorm.weight"] = np.ones((H,), dtype=np.float32)
        if kind == "linear_attention":
            la = f"{lp}linear_attn."
            tensors[f"{la}in_proj_qkv.weight"] = (rng.standard_normal((c_qkv, H)) * scale).astype(np.float32)
            tensors[f"{la}in_proj_z.weight"] = (rng.standard_normal((v_tot, H)) * scale).astype(np.float32)
            tensors[f"{la}in_proj_b.weight"] = (rng.standard_normal((linear_num_value_heads, H)) * scale).astype(np.float32)
            tensors[f"{la}in_proj_a.weight"] = (rng.standard_normal((linear_num_value_heads, H)) * scale).astype(np.float32)
            tensors[f"{la}conv1d.weight"] = (rng.standard_normal((c_qkv, 1, linear_conv_kernel_dim)) * 0.12).astype(np.float32)
            tensors[f"{la}conv1d.bias"] = (rng.standard_normal((c_qkv,)) * 0.01).astype(np.float32)
            tensors[f"{la}A_log"] = rng.uniform(-1.2, 0.2, size=(linear_num_value_heads,)).astype(np.float32)
            tensors[f"{la}dt_bias"] = rng.uniform(-0.1, 0.1, size=(linear_num_value_heads,)).astype(np.float32)
            tensors[f"{la}norm.weight"] = np.ones((linear_value_head_dim,), dtype=np.float32)
            tensors[f"{la}out_proj.weight"] = (rng.standard_normal((H, v_tot)) * scale).astype(np.float32)
        else:
            sa = f"{lp}self_attn."
            tensors[f"{sa}q_proj.weight"] = (rng.standard_normal((2 * num_attention_heads * head_dim, H)) * scale).astype(np.float32)
            tensors[f"{sa}k_proj.weight"] = (rng.standard_normal((num_key_value_heads * head_dim, H)) * scale).astype(np.float32)
            tensors[f"{sa}v_proj.weight"] = (rng.standard_normal((num_key_value_heads * head_dim, H)) * scale).astype(np.float32)
            tensors[f"{sa}q_norm.weight"] = np.ones((head_dim,), dtype=np.float32)
            tensors[f"{sa}k_norm.weight"] = np.ones((head_dim,), dtype=np.float32)
            tensors[f"{sa}o_proj.weight"] = (rng.standard_normal((H, num_attention_heads * head_dim)) * scale).astype(np.float32)

        tensors[f"{lp}mlp.gate_proj.weight"] = (rng.standard_normal((intermediate_size, H)) * scale).astype(np.float32)
        tensors[f"{lp}mlp.up_proj.weight"] = (rng.standard_normal((intermediate_size, H)) * scale).astype(np.float32)
        tensors[f"{lp}mlp.down_proj.weight"] = (rng.standard_normal((H, intermediate_size)) * scale).astype(np.float32)

    for l_i, l_kind in enumerate(layer_types):
        _populate_layer(f"{p_fx}layers.{l_i}.", l_kind, w_scale)

    tensors["mtp.pre_fc_norm_embedding.weight"] = np.ones((H,), dtype=np.float32)
    tensors["mtp.pre_fc_norm_hidden.weight"] = np.ones((H,), dtype=np.float32)
    fc_w = np.zeros((H, 2 * H), dtype=np.float32)
    if mtp_mode == "aligned":
        fc_w[:, :H] = np.eye(H, dtype=np.float32) * 1.0
        fc_w[:, H:] = (rng.standard_normal((H, H)) * 0.01).astype(np.float32)
        _populate_layer("mtp.layers.0.", mtp_layer_type, 0.01)
    elif mtp_mode == "mixed":
        fc_w[:, :H] = np.eye(H, dtype=np.float32) * 0.65
        fc_w[:, H:] = (rng.standard_normal((H, H)) * 0.45).astype(np.float32)
        _populate_layer("mtp.layers.0.", mtp_layer_type, 0.09)
    elif mtp_mode == "adversarial":
        fc_w[:, :H] = -np.eye(H, dtype=np.float32) * 2.5
        fc_w[:, H:] = -np.eye(H, dtype=np.float32) * 1.5
        _populate_layer("mtp.layers.0.", mtp_layer_type, 0.25)
    else:
        fc_w = (rng.standard_normal((H, 2 * H)) * 0.06).astype(np.float32)
        _populate_layer("mtp.layers.0.", mtp_layer_type, 0.06)
    tensors["mtp.fc.weight"] = fc_w
    tensors["mtp.norm.weight"] = np.ones((H,), dtype=np.float32)

    (dst / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    st_meta = save_safetensors_file(dst / "model.safetensors", tensors)
    return {"model_dir": str(dst), "config": cfg, "mrope_section": eff_mrope_sec, "safetensors": st_meta}


def export_qwen_vl_hybrid_mtp_bundle(
    model_dir: str | Path,
    bundle_dir: str | Path,
    *,
    bits: int | None = 4,
    quant_format: str = "standard",
    block_size: int = 32,
    max_seq_len: int = 128,
    max_temporal_frames: int = 8,
    max_image_h: int = 128,
    max_image_w: int = 128,
    kv_dtype: str = "int4_hadamard",
    vocab_dtype: str = "auto",
    gdn_chunk_size: int = 64,
    gdn_tc_mode: str | int = "auto",
    attn_mode: str = "nsa_int4_hadamard",
    nsa_block_size: int = 32,
    nsa_top_k_blocks: int = 2,
    nsa_init_blocks: int = 1,
    nsa_window_tokens: int = 32,
    nsa_tc_mode: str | int = "fp16_tc",
    nsa_cmp_weight: float = 0.0,
    visual_keep_ratio: float = 1.0,
    dart_num_pivots: int = 4,
    vision_quant_mode: str = "fp32",
    vision_quant_group_size: int = 32,
    vision_hadamard_block: int = 0,
    vision_tc_mode: str = "auto",
) -> dict:
    src_p = Path(model_dir).expanduser().resolve()
    out_dir = Path(bundle_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_cfg = json.loads((src_p / "config.json").read_text(encoding="utf-8"))
    vcfg = dict(raw_cfg.get("vision_config") or {})

    vision_path = out_dir / "vision.otplan"
    backbone_path = out_dir / "model.otplan"
    mtp_path = out_dir / "mtp.otplan"
    embed_bin_path = out_dir / "embed_tokens.bin"

    vision_meta = convert_hf_qwen_vision_tower_to_otplan(
        src_p,
        vision_path,
        max_temporal_frames=max_temporal_frames,
        max_image_h=max_image_h,
        max_image_w=max_image_w,
        vision_quant_mode=vision_quant_mode,
        vision_quant_group_size=vision_quant_group_size,
        vision_hadamard_block=vision_hadamard_block,
        vision_tc_mode=vision_tc_mode,
    )

    with SafeTensorsArchive(src_p) as arch:
        emb_key = None
        for k in ("model.language_model.embed_tokens.weight", "language_model.embed_tokens.weight", "model.embed_tokens.weight", "embed_tokens.weight"):
            if k in arch:
                emb_key = k
                break
        if emb_key is None:
            raise KeyError("Could not locate embed_tokens.weight in multimodal archive")
        emb_w = np.ascontiguousarray(arch.get_float32(emb_key), dtype=np.float32)
    embed_bin_path.write_bytes(emb_w.tobytes())

    backbone_meta = convert_hf_safetensors_to_otplan(
        src_p,
        backbone_path,
        bits=bits,
        quant_format=quant_format,
        block_size=block_size,
        max_seq_len=max_seq_len,
        stateful_kv=True,
        kv_dtype=kv_dtype,
        vocab_dtype=vocab_dtype,
        input_mode="inputs_embeds_mrope",
        return_hidden_states=True,
        gdn_chunk_size=gdn_chunk_size,
        gdn_tc_mode=gdn_tc_mode,
        attn_mode=attn_mode,
        nsa_block_size=nsa_block_size,
        nsa_top_k_blocks=nsa_top_k_blocks,
        nsa_init_blocks=nsa_init_blocks,
        nsa_window_tokens=nsa_window_tokens,
        nsa_tc_mode=nsa_tc_mode,
        nsa_cmp_weight=nsa_cmp_weight,
    )

    mtp_meta = convert_hf_qwen_mtp_to_otplan(
        src_p,
        mtp_path,
        bits=bits,
        quant_format=quant_format,
        block_size=block_size,
        max_seq_len=max_seq_len,
        stateful_kv=True,
        kv_dtype=kv_dtype,
        vocab_dtype=vocab_dtype,
        input_mode="inputs_embeds_mrope",
        gdn_chunk_size=gdn_chunk_size,
        gdn_tc_mode=gdn_tc_mode,
        attn_mode=attn_mode,
        nsa_block_size=nsa_block_size,
        nsa_top_k_blocks=nsa_top_k_blocks,
        nsa_init_blocks=nsa_init_blocks,
        nsa_window_tokens=nsa_window_tokens,
        nsa_tc_mode=nsa_tc_mode,
        nsa_cmp_weight=nsa_cmp_weight,
    )

    tok_meta = None
    tok_json = src_p / "tokenizer.json"
    if tok_json.exists():
        tok_meta = convert_hf_tokenizer_json_to_otbpe(tok_json, out_dir / "tokenizer.otbpe")

    bundle_manifest = {
        "bundle_dir": str(out_dir),
        "vision_path": str(vision_path),
        "backbone_path": str(backbone_path),
        "mtp_path": str(mtp_path),
        "embed_bin_path": str(embed_bin_path),
        "patch_size": int(vcfg.get("patch_size", 16)),
        "temporal_patch_size": int(vcfg.get("temporal_patch_size", 2)),
        "spatial_merge_size": int(vcfg.get("spatial_merge_size", 2)),
        "image_token_id": int(raw_cfg.get("image_token_id", QWEN_IMAGE_TOKEN_ID)),
        "video_token_id": int(raw_cfg.get("video_token_id", QWEN_VIDEO_TOKEN_ID)),
        "visual_keep_ratio": float(visual_keep_ratio),
        "dart_num_pivots": int(dart_num_pivots),
        "max_seq_len": int(max_seq_len),
        "max_image_h": int(max_image_h),
        "max_image_w": int(max_image_w),
        "max_temporal_frames": int(max_temporal_frames),
        "vision_quant_mode": str(vision_meta.get("vision_quant_mode", vision_quant_mode)),
        "vision": vision_meta,
        "backbone": backbone_meta,
        "mtp": mtp_meta,
        "tokenizer": tok_meta,
    }
    (out_dir / "bundle_config.json").write_text(json.dumps(bundle_manifest, indent=2), encoding="utf-8")
    return bundle_manifest


class QwenVLHybridMTPSession:
    def __init__(
        self,
        bundle_or_backbone_path: str | Path,
        vision_otplan_path: str | Path | None = None,
        embed_tokens: np.ndarray | str | Path | None = None,
        mtp_otplan_path: str | Path | None = None,
        *,
        device: str = "cpu",
        vision_device: str | None = None,
        mtp_device: str | None = None,
        enable_uma: bool = False,
        auto_hibernate_vision: bool = True,
        visual_keep_ratio: float | None = None,
        dart_num_pivots: int | None = None,
        media_processor: QwenVLMediaProcessor | None = None,
        image_token_id: int | None = None,
        video_token_id: int | None = None,
    ):
        base_p = Path(bundle_or_backbone_path).expanduser().resolve()
        manifest: dict = {}
        if base_p.is_dir():
            cfg_f = base_p / "bundle_config.json"
            if cfg_f.exists():
                manifest = json.loads(cfg_f.read_text(encoding="utf-8"))
            bb_p = base_p / "model.otplan"
            vis_p = Path(vision_otplan_path) if vision_otplan_path is not None else (base_p / "vision.otplan")
            emb_src = embed_tokens if embed_tokens is not None else (base_p / "embed_tokens.bin")
            cand_mtp = base_p / "mtp.otplan"
            mtp_p = Path(mtp_otplan_path) if mtp_otplan_path is not None else (cand_mtp if cand_mtp.exists() else None)
        else:
            bb_p = base_p
            if vision_otplan_path is None or embed_tokens is None:
                raise ValueError("vision_otplan_path and embed_tokens are required when passing a backbone .otplan file directly")
            vis_p = Path(vision_otplan_path).expanduser().resolve()
            emb_src = embed_tokens
            mtp_p = Path(mtp_otplan_path).expanduser().resolve() if mtp_otplan_path is not None else None

        self.device = device
        self.vision_device = vision_device or device
        self.mtp_device = mtp_device or device
        self.enable_uma = bool(enable_uma)
        self.auto_hibernate_vision = bool(auto_hibernate_vision)

        def _open_sess(plan_p: Path, dev: str) -> OTPlanSession:
            if self.enable_uma and str(dev).startswith("cuda") and hasattr(OTPlanSession, "from_uma_file"):
                return OTPlanSession.from_uma_file(str(plan_p), device=dev)
            return OTPlanSession(str(plan_p), device=dev)

        self.backbone = _open_sess(bb_p, self.device)
        self.vision = _open_sess(vis_p, self.vision_device)
        self.mtp = _open_sess(mtp_p, self.mtp_device) if mtp_p is not None else None

        if self.backbone.num_inputs not in (1, 2) or self.backbone.num_outputs < 1:
            raise ValueError("QwenVLHybridMTPSession expects 1 or 2 backbone inputs (inputs_embeds [, position_ids])")
        self.has_mrope_input = (self.backbone.num_inputs == 2)
        self.has_hidden_output = (self.backbone.num_outputs >= 2)
        if self.mtp is not None and not self.has_hidden_output:
            raise ValueError("MTP speculative decoding requires backbone exported with return_hidden_states=True")

        in_sp = self.backbone.input_specs[0]["shape"]
        out_sp = self.backbone.output_specs[0]["shape"]
        self.max_seq_len = int(in_sp[1])
        self.hidden_size = int(in_sp[2])
        self.max_out_seq = int(out_sp[1]) if len(out_sp) >= 2 and int(out_sp[1]) > 0 else self.max_seq_len
        self.vocab_size = int(out_sp[-1])

        if self.mtp is not None:
            self.mtp_num_inputs = int(self.mtp.num_inputs)
            m_in0 = self.mtp.input_specs[0]
            self.mtp_uses_embeds = (len(m_in0["shape"]) == 3)
            self.mtp_has_mrope = (self.mtp_num_inputs == 3)
            self.mtp_max_seq_len = int(m_in0["shape"][1])
        else:
            self.mtp_num_inputs = 0
            self.mtp_uses_embeds = False
            self.mtp_has_mrope = False
            self.mtp_max_seq_len = 0

        if isinstance(emb_src, (str, Path)):
            ep = Path(emb_src)
            if ep.suffix == ".npy":
                emb_arr = np.load(ep)
            else:
                raw_f = np.frombuffer(ep.read_bytes(), dtype=np.float32)
                emb_arr = raw_f.reshape(self.vocab_size, self.hidden_size)
        else:
            emb_arr = np.asarray(emb_src, dtype=np.float32)
        if emb_arr.shape != (self.vocab_size, self.hidden_size):
            raise ValueError(f"embed_tokens shape {emb_arr.shape} != ({self.vocab_size}, {self.hidden_size})")
        self.embed_table = np.ascontiguousarray(emb_arr, dtype=np.float32)

        if media_processor is not None:
            self.processor = media_processor
        else:
            ps = int(manifest.get("patch_size", 16))
            pt = int(manifest.get("temporal_patch_size", 2))
            ms = int(manifest.get("spatial_merge_size", 2))
            max_h = int(manifest.get("max_image_h", 128))
            max_w = int(manifest.get("max_image_w", 128))
            factor = ps * ms
            self.processor = QwenVLMediaProcessor(
                patch_size=ps,
                temporal_patch_size=pt,
                spatial_merge_size=ms,
                min_pixels=factor * factor,
                max_pixels=max(factor * factor, max_h * max_w),
            )

        self.visual_keep_ratio = float(
            manifest.get("visual_keep_ratio", 1.0) if visual_keep_ratio is None else visual_keep_ratio
        )
        self.dart_num_pivots = int(
            manifest.get("dart_num_pivots", 4) if dart_num_pivots is None else dart_num_pivots
        )
        self.image_token_id = int(
            manifest.get("image_token_id", QWEN_IMAGE_TOKEN_ID) if image_token_id is None else image_token_id
        )
        self.video_token_id = int(
            manifest.get("video_token_id", QWEN_VIDEO_TOKEN_ID) if video_token_id is None else video_token_id
        )
        self._cur_mrope_pos = 0
        self._prev_tail_h: np.ndarray | None = None
        self.last_stats: dict = {}

    def close(self) -> None:
        if getattr(self, "mtp", None) is not None:
            self.mtp.close()
            self.mtp = None
        if getattr(self, "vision", None) is not None:
            self.vision.close()
            self.vision = None
        if getattr(self, "backbone", None) is not None:
            self.backbone.close()
            self.backbone = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    @property
    def cur_mrope_pos(self) -> int:
        return int(self._cur_mrope_pos)

    @property
    def active_resident_bytes(self) -> int:
        vis_b = self.vision.active_resident_bytes if self.vision is not None else 0
        bb_b = self.backbone.active_resident_bytes if self.backbone is not None else 0
        mtp_b = self.mtp.active_resident_bytes if self.mtp is not None else 0
        return int(vis_b + bb_b + mtp_b + self.embed_table.nbytes)

    def hibernate_vision(self) -> None:
        if self.vision is not None and not self.vision.is_hibernated:
            self.vision.hibernate()

    def wake_vision(self, *, prefetch_weights: bool = True) -> None:
        if self.vision is not None and self.vision.is_hibernated:
            self.vision.wake(prefetch=prefetch_weights)

    def reset_state(self) -> None:
        self.backbone.reset_state()
        if self.mtp is not None:
            self.mtp.reset_state()
        self._cur_mrope_pos = 0
        self._prev_tail_h = None

    def _embed_tokens_1d(self, tok_seq: list[int]) -> np.ndarray:
        idx = [int(t) % self.vocab_size for t in tok_seq]
        return np.ascontiguousarray(self.embed_table[idx][None, :, :], dtype=np.float32)

    @staticmethod
    def _build_text_mrope_span(start_mrope_pos: int, length: int) -> np.ndarray:
        vals = np.arange(int(start_mrope_pos), int(start_mrope_pos) + int(length), dtype=np.int64)
        return np.ascontiguousarray(np.broadcast_to(vals.reshape(1, 1, int(length)), (3, 1, int(length))).copy())

    def _run_backbone_embeds(self, embeds_3d: np.ndarray, pos_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        emb_c = np.ascontiguousarray(embeds_3d, dtype=np.float32)
        if self.has_mrope_input:
            res = self.backbone.run_dynamic(emb_c, np.ascontiguousarray(pos_3d, dtype=np.int64))
        else:
            res = self.backbone.run_dynamic(emb_c)
        if isinstance(res, tuple):
            return res[0].data, res[1].data
        return res.data, None

    def _run_mtp_step(
        self,
        embeds_3d: np.ndarray,
        tok_ids_2d: np.ndarray,
        hidden_3d: np.ndarray,
        pos_3d: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        assert self.mtp is not None
        hid_c = np.ascontiguousarray(hidden_3d, dtype=np.float32)
        if self.mtp_uses_embeds:
            emb_c = np.ascontiguousarray(embeds_3d, dtype=np.float32)
            if self.mtp_has_mrope:
                res = self.mtp.run_dynamic(emb_c, hid_c, np.ascontiguousarray(pos_3d, dtype=np.int64))
            else:
                res = self.mtp.run_dynamic(emb_c, hid_c)
        else:
            res = self.mtp.run_dynamic(np.ascontiguousarray(tok_ids_2d, dtype=np.int64), hid_c)
        if isinstance(res, tuple):
            return res[0].data, res[1].data
        return res.data, None

    def encode_media_item(
        self,
        media: np.ndarray | list[np.ndarray],
        *,
        kind: str = "image",
        target_hw: tuple[int, int] | None = None,
        keep_ratio: float | None = None,
    ) -> dict:
        if self.vision.is_hibernated:
            self.vision.wake(prefetch=True)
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        base_ids = [int(t) for t in np.asarray(prompt_ids, dtype=np.int64).reshape(-1).tolist()]
        has_media = bool(images) or bool(videos)
        vis_bytes_before = int(self.vision.active_resident_bytes)
        enc_imgs = [self.encode_media_item(im, kind="image", target_hw=target_hw, keep_ratio=keep_ratio) for im in (images or [])]
        enc_vids = [self.encode_media_item(vd, kind="video", target_hw=target_hw, keep_ratio=keep_ratio) for vd in (videos or [])]
        vis_bytes_peak = max(vis_bytes_before, int(self.vision.active_resident_bytes))
        if has_media and self.auto_hibernate_vision:
            self.vision.hibernate()
        vis_bytes_after = int(self.vision.active_resident_bytes)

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

        if not rows:
            raise ValueError("Multimodal prompt produced 0 tokens")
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
        exp_arr = np.asarray([expanded_ids], dtype=np.int64)
        meta = {
            "raw_vision_tokens": int(raw_vis),
            "kept_vision_tokens": int(kept_vis),
            "pruned_vision_tokens": int(raw_vis - kept_vis),
            "prefill_tokens": int(inputs_embeds.shape[1]),
            "mrope_start_pos": int(self._cur_mrope_pos),
            "mrope_prefill_end_pos": int(self._cur_mrope_pos + pos_advance),
            "vision_resident_bytes_peak": int(vis_bytes_peak),
            "vision_resident_bytes_decode": int(vis_bytes_after),
            "vision_hibernated": bool(self.vision.is_hibernated),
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
        return inputs_embeds, pos_3d, exp_arr, meta

    @staticmethod
    def _sample_one(
        logits_1d: np.ndarray,
        history_ids: list[int],
        cfg: SamplingConfig,
        rng: np.random.Generator,
        grammar_constraint=None,
    ) -> int:
        row = np.array(logits_1d, dtype=np.float32, copy=True)
        if grammar_constraint is not None:
            bm = np.asarray(grammar_constraint.compute_bitmask(), dtype=np.uint32)
            vi = np.arange(row.shape[0], dtype=np.uint32)
            ok = ((bm[vi >> 5] >> (vi & 31)) & 1) != 0
            if np.any(ok):
                row[~ok] = -1e30
        if cfg.temperature <= 0.0 or cfg.top_k == 1:
            if (
                history_ids
                and (cfg.repetition_penalty != 1.0 or cfg.presence_penalty != 0.0 or cfg.frequency_penalty != 0.0)
            ):
                return int(sample_logits(row, config=cfg, history_ids=history_ids, rng=rng)[0])
            return int(np.argmax(row))
        return int(sample_logits(row, config=cfg, history_ids=history_ids, rng=rng)[0])

    def stream_generate(
        self,
        prompt_ids: list[int] | np.ndarray,
        *,
        images: list[np.ndarray] | None = None,
        videos: list[np.ndarray | list[np.ndarray]] | None = None,
        target_hw: tuple[int, int] | None = None,
        keep_ratio: float | None = None,
        max_new_tokens: int = 16,
        use_mtp: bool = True,
        spec_k: int = 2,
        temperature: float = 0.0,
        top_k: int = 1,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        stop_token_ids: set[int] | list[int] | None = None,
        grammar_constraint=None,
        reset_kv: bool = True,
        chunk_size: int = 256,
        seed: int = 20261218,
    ) -> Iterator[QwenVLHybridMTPStreamEvent]:
        if reset_kv:
            self.reset_state()
        if grammar_constraint is not None and hasattr(grammar_constraint, "reset"):
            grammar_constraint.reset()

        mm_embeds, pos_3d, exp_ids_2d, meta = self.prepare_multimodal_inputs(
            prompt_ids,
            images=images,
            videos=videos,
            target_hw=target_hw,
            keep_ratio=keep_ratio,
        )
        total_s = int(mm_embeds.shape[1])
        if self.backbone.state_seq_len + total_s > self.max_seq_len:
            raise ValueError(
                f"Multimodal prefill ({self.backbone.state_seq_len} + {total_s}) exceeds max_seq_len={self.max_seq_len}"
            )
        if max_new_tokens <= 0:
            self._cur_mrope_pos = meta["mrope_prefill_end_pos"]
            meta["generated_tokens"] = 0
            self.last_stats = meta
            return

        eff_mtp = bool(use_mtp and self.mtp is not None and spec_k >= 1 and grammar_constraint is None)
        eff_k = int(spec_k) if eff_mtp else 0
        stop_set = set(int(x) for x in (stop_token_ids or ()))
        samp_cfg = SamplingConfig(
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=float(top_p),
            min_p=float(min_p),
            repetition_penalty=float(repetition_penalty),
            presence_penalty=float(presence_penalty),
            frequency_penalty=float(frequency_penalty),
        )
        rng = np.random.default_rng(seed)

        turn_start_seq = int(self.backbone.state_seq_len)
        csz = max(1, int(chunk_size))
        backbone_passes = 0
        mtp_passes = 0
        last_logits = None
        h_chunks: list[np.ndarray] = []
        for s in range(0, total_s, csz):
            e = min(total_s, s + csz)
            lg, hd = self._run_backbone_embeds(mm_embeds[:, s:e, :], pos_3d[:, :, s:e])
            backbone_passes += 1
            last_logits = lg
            if hd is not None:
                h_chunks.append(hd)
        assert last_logits is not None
        full_h = np.concatenate(h_chunks, axis=1) if h_chunks else None
        if eff_mtp and self.mtp is not None and full_h is not None:
            if turn_start_seq > 0 and self._prev_tail_h is not None and self.mtp.state_seq_len == turn_start_seq - 1:
                mtp_in_h = np.concatenate([self._prev_tail_h, full_h[:, : total_s - 1, :]], axis=1) if total_s > 1 else self._prev_tail_h
                for s in range(0, total_s, csz):
                    e = min(total_s, s + csz)
                    _ = self._run_mtp_step(
                        mm_embeds[:, s:e, :],
                        exp_ids_2d[:, s:e],
                        mtp_in_h[:, s:e, :],
                        pos_3d[:, :, s:e],
                    )
                    mtp_passes += 1
            elif total_s > 1:
                for s in range(0, total_s - 1, csz):
                    e = min(total_s - 1, s + csz)
                    _ = self._run_mtp_step(
                        mm_embeds[:, s + 1 : e + 1, :],
                        exp_ids_2d[:, s + 1 : e + 1],
                        full_h[:, s:e, :],
                        pos_3d[:, :, s + 1 : e + 1],
                    )
                    mtp_passes += 1
        last_h = full_h[:, -1:, :].copy() if full_h is not None else None

        turn_prefill_end_seq = int(self.backbone.state_seq_len)
        turn_end_mrope_pos = int(meta["mrope_prefill_end_pos"])

        def _mrope_for_seq(seq_idx: int) -> int:
            return turn_end_mrope_pos + (int(seq_idx) - turn_prefill_end_seq)

        history_ids = [int(t) for t in exp_ids_2d[0].tolist() if int(t) not in {self.image_token_id, self.video_token_id}]
        gen_ids: list[int] = []
        next_tok = self._sample_one(last_logits[0, -1], history_ids, samp_cfg, rng, grammar_constraint)
        next_source = "prefill"

        committed_seq = turn_prefill_end_seq
        uncommitted: list[int] = []
        saved_rec_snap: bytes | None = None
        saved_rec_seq = -1

        spec_drafted = 0
        spec_accepted = 0
        spec_rollbacks = 0
        decode_steps = 0
        stop_reason = "max_new_tokens"

        has_bb_rec = self.backbone.recurrent_state_bytes > 0
        has_mtp_rec = (self.mtp.recurrent_state_bytes > 0) if self.mtp is not None else False

        while len(gen_ids) < max_new_tokens:
            if next_tok in stop_set and (grammar_constraint is None or getattr(grammar_constraint, "is_complete", lambda: True)()):
                stop_reason = "stop_token"
                break
            if grammar_constraint is not None and not grammar_constraint.commit_token(int(next_tok)):
                stop_reason = "grammar_stop"
                break

            cur_logical_seq = committed_seq + len(uncommitted)
            cur_tok_mrope = _mrope_for_seq(cur_logical_seq)
            gen_ids.append(int(next_tok))
            history_ids.append(int(next_tok))
            primary_evt_step = decode_steps
            decode_steps += 1

            if grammar_constraint is not None and getattr(grammar_constraint, "is_complete", lambda: False)():
                yield QwenVLHybridMTPStreamEvent(
                    step_index=primary_evt_step,
                    token_id=int(next_tok),
                    source=next_source,
                    burst_index=0,
                    burst_size=1,
                    committed_seq_len=committed_seq,
                    mrope_pos=cur_tok_mrope,
                    vision_hibernated=bool(self.vision.is_hibernated),
                )
                stop_reason = "grammar_complete"
                break

            if len(gen_ids) >= max_new_tokens:
                yield QwenVLHybridMTPStreamEvent(
                    step_index=primary_evt_step,
                    token_id=int(next_tok),
                    source=next_source,
                    burst_index=0,
                    burst_size=1,
                    committed_seq_len=committed_seq,
                    mrope_pos=cur_tok_mrope,
                    vision_hibernated=bool(self.vision.is_hibernated),
                )
                break

            if cur_logical_seq + 1 > self.max_seq_len:
                yield QwenVLHybridMTPStreamEvent(
                    step_index=primary_evt_step,
                    token_id=int(next_tok),
                    source=next_source,
                    burst_index=0,
                    burst_size=1,
                    committed_seq_len=committed_seq,
                    mrope_pos=cur_tok_mrope,
                    vision_hibernated=bool(self.vision.is_hibernated),
                )
                stop_reason = "context_limit"
                break

            if not eff_mtp:
                yield QwenVLHybridMTPStreamEvent(
                    step_index=primary_evt_step,
                    token_id=int(next_tok),
                    source=next_source,
                    burst_index=0,
                    burst_size=1,
                    committed_seq_len=committed_seq,
                    mrope_pos=cur_tok_mrope,
                    vision_hibernated=bool(self.vision.is_hibernated),
                )
                step_emb = self._embed_tokens_1d([int(next_tok)])
                step_pos = self._build_text_mrope_span(cur_tok_mrope, 1)
                lg, hd_ar = self._run_backbone_embeds(step_emb, step_pos)
                backbone_passes += 1
                if hd_ar is not None:
                    last_h = hd_ar[:, -1:, :].copy()
                committed_seq = int(self.backbone.state_seq_len)
                next_tok = self._sample_one(lg[0, -1], history_ids, samp_cfg, rng, grammar_constraint)
                next_source = "ar"
                continue

            if len(uncommitted) >= 6 or (len(uncommitted) + 1 + eff_k > self.max_out_seq):
                fl_emb = self._embed_tokens_1d(uncommitted)
                fl_pos = self._build_text_mrope_span(_mrope_for_seq(committed_seq), len(uncommitted))
                _, _ = self._run_backbone_embeds(fl_emb, fl_pos)
                backbone_passes += 1
                committed_seq = int(self.backbone.state_seq_len)
                uncommitted.clear()
                saved_rec_snap = None
                saved_rec_seq = -1
                cur_logical_seq = committed_seq

            rem_gen = max_new_tokens - len(gen_ids)
            rem_ctx = self.max_seq_len - cur_logical_seq - 1
            cur_k = min(eff_k, rem_gen, rem_ctx, max(0, self.max_out_seq - len(uncommitted) - 1))
            if self.mtp is not None and (self.mtp.state_seq_len + 1 + cur_k > self.mtp_max_seq_len):
                cur_k = 0

            if cur_k <= 0 or last_h is None or self.mtp is None:
                yield QwenVLHybridMTPStreamEvent(
                    step_index=primary_evt_step,
                    token_id=int(next_tok),
                    source=next_source,
                    burst_index=0,
                    burst_size=1,
                    committed_seq_len=committed_seq,
                    mrope_pos=cur_tok_mrope,
                    vision_hibernated=bool(self.vision.is_hibernated),
                )
                step_seq = uncommitted + [int(next_tok)]
                step_pos = self._build_text_mrope_span(_mrope_for_seq(committed_seq), len(step_seq))
                uncommitted.clear()
                lg, hd = self._run_backbone_embeds(self._embed_tokens_1d(step_seq), step_pos)
                backbone_passes += 1
                committed_seq = int(self.backbone.state_seq_len)
                saved_rec_snap = None
                saved_rec_seq = -1
                if self.mtp is not None and last_h is not None and self.mtp.state_seq_len + 1 <= self.mtp_max_seq_len:
                    _ = self._run_mtp_step(
                        self._embed_tokens_1d([int(next_tok)]),
                        np.array([[int(next_tok)]], dtype=np.int64),
                        last_h,
                        self._build_text_mrope_span(cur_tok_mrope, 1),
                    )
                    mtp_passes += 1
                last_h = hd[:, -1:, :].copy() if hd is not None else None
                next_tok = self._sample_one(lg[0, -1], history_ids, samp_cfg, rng)
                next_source = "ar"
                continue

            m_lg0, m_h0 = self._run_mtp_step(
                self._embed_tokens_1d([int(next_tok)]),
                np.array([[int(next_tok)]], dtype=np.int64),
                last_h,
                self._build_text_mrope_span(cur_tok_mrope, 1),
            )
            mtp_passes += 1
            mtp_base_seq = int(self.mtp.state_seq_len)
            d1 = int(np.argmax(m_lg0[0, -1]))
            drafts = [d1]

            if cur_k > 1 and m_h0 is not None:
                mtp_rec_snap = self.mtp.export_recurrent_state() if has_mtp_rec else b""
                cur_d = d1
                cur_mh = m_h0[:, -1:, :]
                for step_d in range(1, cur_k):
                    d_mrope = cur_tok_mrope + step_d
                    mlg_i, mh_i = self._run_mtp_step(
                        self._embed_tokens_1d([cur_d]),
                        np.array([[cur_d]], dtype=np.int64),
                        cur_mh,
                        self._build_text_mrope_span(d_mrope, 1),
                    )
                    mtp_passes += 1
                    nxt_d = int(np.argmax(mlg_i[0, -1]))
                    drafts.append(nxt_d)
                    cur_d = nxt_d
                    if mh_i is None:
                        break
                    cur_mh = mh_i[:, -1:, :]
                self.mtp.set_state_seq_len(mtp_base_seq)
                if has_mtp_rec:
                    self.mtp.import_recurrent_state(mtp_rec_snap)

            m_cnt = len(drafts)
            spec_drafted += m_cnt
            if has_bb_rec and (saved_rec_snap is None or saved_rec_seq != committed_seq):
                saved_rec_snap = self.backbone.export_recurrent_state()
                saved_rec_seq = committed_seq

            u_len = len(uncommitted)
            verify_seq = uncommitted + [int(next_tok)] + drafts
            verify_pos = self._build_text_mrope_span(_mrope_for_seq(committed_seq), len(verify_seq))
            v_lg, v_hd = self._run_backbone_embeds(self._embed_tokens_1d(verify_seq), verify_pos)
            backbone_passes += 1
            assert v_hd is not None

            accepted = 0
            accepted_toks: list[tuple[int, int]] = []
            hit_stop = False
            replacement_tok = 0
            for j in range(m_cnt):
                cand_t = self._sample_one(v_lg[0, u_len + j], history_ids, samp_cfg, rng)
                if cand_t == drafts[j]:
                    accepted += 1
                    spec_accepted += 1
                    if cand_t in stop_set:
                        next_tok = cand_t
                        hit_stop = True
                        break
                    d_mrope_j = cur_tok_mrope + 1 + j
                    gen_ids.append(int(cand_t))
                    history_ids.append(int(cand_t))
                    accepted_toks.append((int(cand_t), d_mrope_j))
                    if len(gen_ids) >= max_new_tokens:
                        hit_stop = True
                        break
                else:
                    replacement_tok = cand_t
                    break

            burst_sz = 1 + len(accepted_toks)
            if hit_stop:
                self.backbone.set_state_seq_len(committed_seq)
                if has_bb_rec and saved_rec_snap is not None:
                    self.backbone.import_recurrent_state(saved_rec_snap)
                keep_tail = ([int(next_tok)] + [int(x) for x in drafts])[:accepted]
                uncommitted.extend(keep_tail)
                if accepted < m_cnt:
                    spec_rollbacks += 1
                yield QwenVLHybridMTPStreamEvent(
                    step_index=primary_evt_step,
                    token_id=int(next_tok) if not (accepted > 0 and next_tok in stop_set) else gen_ids[-burst_sz],
                    source=next_source,
                    burst_index=0,
                    burst_size=burst_sz,
                    committed_seq_len=committed_seq,
                    mrope_pos=cur_tok_mrope,
                    vision_hibernated=bool(self.vision.is_hibernated),
                )
                for b_idx, (acc_t, acc_mp) in enumerate(accepted_toks, start=1):
                    yield QwenVLHybridMTPStreamEvent(
                        step_index=primary_evt_step,
                        token_id=acc_t,
                        source="mtp_draft_accepted",
                        burst_index=b_idx,
                        burst_size=burst_sz,
                        committed_seq_len=committed_seq,
                        mrope_pos=acc_mp,
                        vision_hibernated=bool(self.vision.is_hibernated),
                    )
                if len(gen_ids) < max_new_tokens:
                    stop_reason = "stop_token"
                break

            if accepted == m_cnt:
                committed_seq = int(self.backbone.state_seq_len)
                uncommitted.clear()
                saved_rec_snap = None
                saved_rec_seq = -1
                if m_cnt > 0:
                    _ = self._run_mtp_step(
                        self._embed_tokens_1d(drafts),
                        np.array([drafts], dtype=np.int64),
                        v_hd[:, u_len : u_len + m_cnt, :],
                        self._build_text_mrope_span(cur_tok_mrope + 1, m_cnt),
                    )
                    mtp_passes += 1
                last_h = v_hd[:, u_len + m_cnt : u_len + m_cnt + 1, :].copy()
                bonus_tok = self._sample_one(v_lg[0, u_len + m_cnt], history_ids, samp_cfg, rng)
                yield QwenVLHybridMTPStreamEvent(
                    step_index=primary_evt_step,
                    token_id=int(next_tok),
                    source=next_source,
                    burst_index=0,
                    burst_size=burst_sz,
                    committed_seq_len=committed_seq,
                    mrope_pos=cur_tok_mrope,
                    vision_hibernated=bool(self.vision.is_hibernated),
                )
                for b_idx, (acc_t, acc_mp) in enumerate(accepted_toks, start=1):
                    yield QwenVLHybridMTPStreamEvent(
                        step_index=primary_evt_step,
                        token_id=acc_t,
                        source="mtp_draft_accepted",
                        burst_index=b_idx,
                        burst_size=burst_sz,
                        committed_seq_len=committed_seq,
                        mrope_pos=acc_mp,
                        vision_hibernated=bool(self.vision.is_hibernated),
                    )
                next_tok = bonus_tok
                next_source = "mtp_bonus"
            else:
                self.backbone.set_state_seq_len(committed_seq)
                if has_bb_rec and saved_rec_snap is not None:
                    self.backbone.import_recurrent_state(saved_rec_snap)
                spec_rollbacks += 1
                if accepted > 0:
                    acc_slice = drafts[:accepted]
                    _ = self._run_mtp_step(
                        self._embed_tokens_1d(acc_slice),
                        np.array([acc_slice], dtype=np.int64),
                        v_hd[:, u_len : u_len + accepted, :],
                        self._build_text_mrope_span(cur_tok_mrope + 1, accepted),
                    )
                    mtp_passes += 1
                uncommitted.append(int(next_tok))
                for acc_d in drafts[:accepted]:
                    uncommitted.append(int(acc_d))
                yield QwenVLHybridMTPStreamEvent(
                    step_index=primary_evt_step,
                    token_id=int(next_tok),
                    source=next_source,
                    burst_index=0,
                    burst_size=burst_sz,
                    committed_seq_len=committed_seq,
                    mrope_pos=cur_tok_mrope,
                    vision_hibernated=bool(self.vision.is_hibernated),
                )
                for b_idx, (acc_t, acc_mp) in enumerate(accepted_toks, start=1):
                    yield QwenVLHybridMTPStreamEvent(
                        step_index=primary_evt_step,
                        token_id=acc_t,
                        source="mtp_draft_accepted",
                        burst_index=b_idx,
                        burst_size=burst_sz,
                        committed_seq_len=committed_seq,
                        mrope_pos=acc_mp,
                        vision_hibernated=bool(self.vision.is_hibernated),
                    )
                last_h = v_hd[:, u_len + accepted : u_len + accepted + 1, :].copy()
                next_tok = replacement_tok
                next_source = "mtp_verify_corrected"

        if uncommitted:
            fl_emb = self._embed_tokens_1d(uncommitted)
            fl_pos = self._build_text_mrope_span(_mrope_for_seq(committed_seq), len(uncommitted))
            _, fl_hd = self._run_backbone_embeds(fl_emb, fl_pos)
            backbone_passes += 1
            if fl_hd is not None:
                last_h = fl_hd[:, -1:, :].copy()
            committed_seq = int(self.backbone.state_seq_len)
            uncommitted.clear()

        self._prev_tail_h = last_h.copy() if last_h is not None else None
        self._cur_mrope_pos = _mrope_for_seq(committed_seq)
        meta.update(
            {
                "generated_tokens": len(gen_ids),
                "decode_steps": decode_steps,
                "backbone_forward_passes": backbone_passes,
                "mtp_forward_passes": mtp_passes,
                "spec_drafted_tokens": spec_drafted,
                "spec_accepted_tokens": spec_accepted,
                "spec_rollbacks": spec_rollbacks,
                "acceptance_rate": round(float(spec_accepted) / float(max(1, spec_drafted)), 4) if spec_drafted > 0 else 0.0,
                "committed_seq_len": committed_seq,
                "final_kv_seq_len": int(self.backbone.state_seq_len),
                "mrope_next_pos": int(self._cur_mrope_pos),
                "stop_reason": stop_reason,
                "use_mtp": eff_mtp,
            }
        )
        self.last_stats = meta

    def generate(
        self,
        prompt_ids: list[int] | np.ndarray,
        *,
        images: list[np.ndarray] | None = None,
        videos: list[np.ndarray | list[np.ndarray]] | None = None,
        target_hw: tuple[int, int] | None = None,
        keep_ratio: float | None = None,
        max_new_tokens: int = 16,
        use_mtp: bool = True,
        spec_k: int = 2,
        temperature: float = 0.0,
        top_k: int = 1,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        stop_token_ids: set[int] | list[int] | None = None,
        grammar_constraint=None,
        reset_kv: bool = True,
        chunk_size: int = 256,
        seed: int = 20261218,
    ) -> tuple[list[int], dict]:
        events = list(
            self.stream_generate(
                prompt_ids,
                images=images,
                videos=videos,
                target_hw=target_hw,
                keep_ratio=keep_ratio,
                max_new_tokens=max_new_tokens,
                use_mtp=use_mtp,
                spec_k=spec_k,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                stop_token_ids=stop_token_ids,
                grammar_constraint=grammar_constraint,
                reset_kv=reset_kv,
                chunk_size=chunk_size,
                seed=seed,
            )
        )
        gen_ids = [int(ev.token_id) for ev in events]
        stats = dict(self.last_stats)
        stats["stream_events"] = len(events)
        stats["max_burst_size"] = max((int(ev.burst_size) for ev in events), default=0)
        return gen_ids, stats
