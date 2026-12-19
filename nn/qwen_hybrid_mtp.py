from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from nn import DTYPE_MAP, Tensor
from nn.arch_ops import NSA_GATE_NONE, NSA_GATE_SIGMOID, NSA_GATE_SWISH, resolve_gdn_tc_mode_code, resolve_nsa_tc_mode_code
from nn.c_graph_executor import (
    GOP_ADD,
    GOP_CONCAT,
    GOP_FLASH_ATTENTION,
    GOP_FLASH_ATTN_KV_INT4,
    GOP_FLASH_ATTN_KV_QUANT,
    GOP_GATED_DELTANET,
    GOP_MULTIMODAL_ROPE,
    GOP_NSA_BLOCK_SPARSE_ATTN,
    GOP_PAGED_KV_INT4_APPEND,
    GOP_PAGED_NSA_KV_INT4,
    GOP_GATHER,
    GOP_GATHER_BLOCK_QUANT,
    GOP_GEGLU,
    GOP_MATMUL,
    GOP_MATMUL_NBITS,
    GOP_MATMUL_TRANSB,
    GOP_MUL,
    GOP_RMS_NORM,
    GOP_ROTARY_EMBEDDING,
    GOP_SIGMOID,
    GOP_SPLIT_COLS,
    GOP_SWIGLU,
    GOP_SWISH,
)
from nn.hf_converter import (
    SafeTensorsArchive,
    _OTPlanStreamBuilder,
    convert_hf_safetensors_to_otplan,
    convert_hf_tokenizer_json_to_otbpe,
    save_safetensors_file,
)
from nn.llm_tools import (
    SamplingConfig,
    build_rope_cos_sin_cache,
    pack_weights_iq4_nl,
    pack_weights_nbits,
    pack_weights_q3_k,
    pack_weights_q4_k,
    parse_hf_rope_scaling,
    sample_logits,
)
from nn.otplan import (
    OTPLAN_STORAGE_AUTO_POS_IDS,
    OTPLAN_STORAGE_PERSISTENT_KV_SEQ,
    OTPLAN_STORAGE_PERSISTENT_PAGED_KV,
    OTPLAN_STORAGE_PERSISTENT_STATE,
    OTPlanSession,
    PrefixKVCache,
    _hash_token_block,
)


def _resolve_qwen_text_config(raw_cfg: dict) -> dict:
    cfg = dict(raw_cfg)
    if isinstance(cfg.get("text_config"), dict) and "hidden_size" not in cfg:
        top_q = cfg.get("quantization_config")
        top_mtp = cfg.get("mtp_num_hidden_layers", cfg.get("num_nextn_predict_layers"))
        top_mtp_ded = cfg.get("mtp_use_dedicated_embeddings")
        cfg = dict(cfg["text_config"])
        if top_q and "quantization_config" not in cfg:
            cfg["quantization_config"] = top_q
        if top_mtp is not None and "mtp_num_hidden_layers" not in cfg:
            cfg["mtp_num_hidden_layers"] = top_mtp
        if top_mtp_ded is not None and "mtp_use_dedicated_embeddings" not in cfg:
            cfg["mtp_use_dedicated_embeddings"] = top_mtp_ded
    return cfg


def convert_hf_qwen_mtp_to_otplan(
    model_dir_or_safetensors: str | Path,
    output_mtp_otplan_path: str | Path,
    *,
    config: dict | str | Path | None = None,
    bits: int | None = 4,
    block_size: int = 32,
    symmetric: bool = True,
    act_quant: bool = False,
    batch_size: int = 1,
    max_seq_len: int = 64,
    stateful_kv: bool = True,
    quantize_lm_head: bool = False,
    vocab_dtype: str = "auto",
    tie_word_embeddings: bool | None = None,
    kv_dtype: str = "float32",
    quant_format: str = "standard",
    fuse_qkv_gateup: bool = True,
    gdn_chunk_size: int = 64,
    gdn_tc_mode: str | int = 'auto',
    attn_mode: str = 'full',
    nsa_block_size: int = 64,
    nsa_top_k_blocks: int = 4,
    nsa_init_blocks: int = 1,
    nsa_window_tokens: int = 128,
    nsa_tc_mode: str | int = 'auto',
    nsa_cmp_weight: float = 0.0,
    input_mode: str = 'token_ids',
) -> dict:
    src_p = Path(model_dir_or_safetensors).expanduser().resolve()
    if config is None:
        cfg_p = (src_p / "config.json") if src_p.is_dir() else (src_p.parent / "config.json")
        raw_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    elif isinstance(config, dict):
        raw_cfg = dict(config)
    else:
        raw_cfg = json.loads(Path(config).read_text(encoding="utf-8"))

    cfg = _resolve_qwen_text_config(raw_cfg)
    mtp_layers = int(cfg.get("mtp_num_hidden_layers", cfg.get("num_nextn_predict_layers", 1)))
    if mtp_layers <= 0:
        raise ValueError("Config has mtp_num_hidden_layers <= 0")

    hidden_size = int(cfg["hidden_size"])
    inter_size = int(cfg.get("intermediate_size", hidden_size * 4))
    q_heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg.get("num_key_value_heads", q_heads))
    head_dim = int(cfg.get("head_dim", hidden_size // q_heads))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", 10000.0))
    vocab_size = int(cfg.get("vocab_size", 32000))
    hidden_act = str(cfg.get("hidden_activation", cfg.get("hidden_act", "silu"))).lower()
    rmsnorm_offset = bool(cfg.get("rmsnorm_unit_offset", False))
    cfg_attn_output_gate = bool(cfg.get("attn_output_gate", False))
    output_gate_type = str(cfg.get("output_gate_type", "sigmoid")).lower()
    lin_num_k_heads = int(cfg.get("linear_num_key_heads", kv_heads))
    lin_num_v_heads = int(cfg.get("linear_num_value_heads", q_heads))
    lin_k_dim = int(cfg.get("linear_key_head_dim", head_dim))
    lin_v_dim = int(cfg.get("linear_value_head_dim", head_dim))
    gdn_eff_chunk = max(16, min(128, ((int(gdn_chunk_size) + 15) // 16) * 16)) if int(gdn_chunk_size) > 0 else 64
    gdn_eff_tc_mode = resolve_gdn_tc_mode_code(gdn_tc_mode)
    raw_attn_m = str(attn_mode).strip().lower()
    kv_dt_early = str(kv_dtype).lower()
    if raw_attn_m in {'full', 'dense', 'flash'}:
        eff_attn_mode = 'full'
    elif raw_attn_m in {'nsa', 'nsa_block_sparse', 'block_sparse'}:
        eff_attn_mode = 'nsa_int4_hadamard' if (stateful_kv and kv_dt_early == 'int4_hadamard') else ('nsa_int4' if (stateful_kv and kv_dt_early == 'int4') else 'nsa_block_sparse')
    elif raw_attn_m in {'nsa_int4', 'int4_paged_nsa_plain'}:
        eff_attn_mode = 'nsa_int4_hadamard' if kv_dt_early == 'int4_hadamard' else 'nsa_int4'
    elif raw_attn_m in {'nsa_int4_hadamard', 'int4_paged_nsa'}:
        eff_attn_mode = 'nsa_int4_hadamard'
    else:
        raise ValueError(f'Unsupported attn_mode {attn_mode!r}')
    nsa_eff_bs = max(16, min(128, ((int(nsa_block_size) + 15) // 16) * 16)) if int(nsa_block_size) > 0 else 64
    nsa_eff_top_k = max(1, int(nsa_top_k_blocks))
    nsa_eff_init = max(0, int(nsa_init_blocks))
    nsa_eff_win = int(nsa_window_tokens)
    nsa_eff_tc_mode = resolve_nsa_tc_mode_code(nsa_tc_mode)
    nsa_cnt = 0
    nsa_int4_cnt = 0
    if input_mode not in {'token_ids', 'inputs_embeds', 'inputs_embeds_mrope'}:
        raise ValueError(f'Unsupported MTP input_mode {input_mode!r}')
    use_mrope_ext = (input_mode == 'inputs_embeds_mrope')

    kv_dt = str(kv_dtype).lower()
    if kv_dt not in {"float32", "float16", "int8", "int4", "int4_hadamard"}:
        raise ValueError(f"Unsupported kv_dtype {kv_dtype!r}")

    qf_mode = str(quant_format).lower()
    if qf_mode not in {"standard", "q4_k", "q3_k", "iq4_nl"}:
        raise ValueError(f"Unsupported quant_format {quant_format!r}")

    rope_meta_raw = dict(cfg.get("rope_parameters") or cfg.get("rope_scaling") or {})
    partial_rotary_factor = float(cfg.get("partial_rotary_factor", rope_meta_raw.get("partial_rotary_factor", 1.0)))
    rotary_dim = int(cfg.get("rotary_dim", max(2, (int(round(head_dim * partial_rotary_factor)) // 2) * 2)))
    if rotary_dim > head_dim:
        rotary_dim = head_dim
    rot_iparam = rotary_dim if rotary_dim < head_dim else 0
    raw_mrope_sec = rope_meta_raw.get("mrope_section", cfg.get("mrope_section", None))
    mrope_interleaved = int(bool(rope_meta_raw.get("mrope_interleaved", cfg.get("mrope_interleaved", False))))
    rhalf_mrope = rotary_dim // 2
    if isinstance(raw_mrope_sec, (list, tuple)) and len(raw_mrope_sec) == 3 and sum(int(x) for x in raw_mrope_sec) == rhalf_mrope:
        mrope_sec = tuple(int(x) for x in raw_mrope_sec)
    else:
        st_m = rhalf_mrope // 3
        sh_m = (rhalf_mrope - st_m) // 2
        mrope_sec = (st_m, sh_m, rhalf_mrope - st_m - sh_m)

    rope_params = parse_hf_rope_scaling(cfg)
    cos_t, sin_t = build_rope_cos_sin_cache(
        max_seq_len * 2,
        rotary_dim,
        base=rope_theta,
        scaling_type=rope_params["scaling_type"],
        scaling_factor=rope_params["scaling_factor"],
        original_max_position_embeddings=rope_params.get("original_max_position_embeddings", 2048),
        beta_fast=rope_params.get("beta_fast", 32.0),
        beta_slow=rope_params.get("beta_slow", 1.0),
        low_freq_factor=rope_params.get("low_freq_factor", 1.0),
        high_freq_factor=rope_params.get("high_freq_factor", 4.0),
        attention_factor=rope_params.get("attention_factor"),
        mscale=rope_params.get("mscale"),
        mscale_all_dim=rope_params.get("mscale_all_dim"),
    )

    builder = _OTPlanStreamBuilder()

    def _pack_custom_qformat(w_kn: np.ndarray, fmt_m: str):
        if fmt_m == "q4_k":
            return pack_weights_q4_k(w_kn) + (256,)
        if fmt_m == "q3_k":
            return pack_weights_q3_k(w_kn) + (256,)
        return pack_weights_iq4_nl(w_kn) + (32,)

    def _custom_qformat_specs(k_d: int, n_d: int, fmt_m: str):
        if fmt_m == "q4_k":
            ns = (k_d + 255) // 256
            return [((n_d, ns, 128), "uint8"), ((n_d, ns, 16), "uint8")], 256
        if fmt_m == "q3_k":
            ns = (k_d + 255) // 256
            return [((n_d, ns, 96), "uint8"), ((n_d, ns, 14), "uint8")], 256
        nb = (k_d + 31) // 32
        return [((n_d, nb, 16), "uint8"), ((n_d, nb, 2), "uint8")], 32

    with SafeTensorsArchive(src_p) as arch:
        mtp_pfx = None
        for cand in ("mtp.", "model.mtp.", "model.language_model.mtp.", "language_model.mtp."):
            if f"{cand}fc.weight" in arch and f"{cand}pre_fc_norm_hidden.weight" in arch:
                mtp_pfx = cand
                break
        if mtp_pfx is None:
            raise KeyError("Could not locate mtp.fc.weight and mtp.pre_fc_norm_hidden.weight in archive")

        base_pfx = ""
        for cand_b in ("model.language_model.", "language_model.", "model.", ""):
            if f"{cand_b}embed_tokens.weight" in arch:
                base_pfx = cand_b
                break

        ded_emb = bool(cfg.get("mtp_use_dedicated_embeddings", False))
        if ded_emb and f"{mtp_pfx}embed_tokens.weight" in arch:
            emb_key = f"{mtp_pfx}embed_tokens.weight"
        else:
            emb_key = f"{base_pfx}embed_tokens.weight"
        if emb_key not in arch:
            raise KeyError(f"MTP embedding weight {emb_key!r} not found in archive")

        sep_lm_head_key = next(
            (
                k
                for k in (
                    f"{mtp_pfx}lm_head.weight",
                    f"{mtp_pfx}shared_head.head.weight",
                    "lm_head.weight",
                    "language_model.lm_head.weight",
                    "model.language_model.lm_head.weight",
                )
                if k in arch
            ),
            None,
        )
        has_sep_lm = sep_lm_head_key is not None
        is_tied = bool(cfg.get("tie_word_embeddings", False) or not has_sep_lm) if tie_word_embeddings is None else bool(tie_word_embeddings)

        vd = vocab_dtype.lower()
        if vd == "auto":
            vd = ("q8" if bits in (4, 8) else "float16") if is_tied else "float32"
        if vd not in {"q8", "q4", "float16", "float32"}:
            raise ValueError(f"Unsupported vocab_dtype {vocab_dtype!r}")

        cos_s, sin_s = builder.add_const_group(
            [(tuple(cos_t.size), "float32"), (tuple(sin_t.size), "float32")],
            lambda: [cos_t.data, sin_t.data],
        )

        def plan_rmsnorm(w_key: str, expected_dim: int | None = None) -> int:
            w_shp, _ = arch.get_tensor_meta(w_key)
            dim = int(w_shp[0])
            if expected_dim is not None and dim != expected_dim:
                raise ValueError(f"RMSNorm {w_key} shape {w_shp} != ({expected_dim},)")

            def _ld(wk=w_key):
                arr = arch.get_float32(wk)
                if rmsnorm_offset:
                    arr = np.ascontiguousarray(arr + np.float32(1.0))
                return [arr]

            return builder.add_const_group([((dim,), "float32")], _ld)[0]

        def plan_quant_slots(k_dim: int, n_dim: int, qbits: int, w_key: str, qfmt: str = "standard"):
            if qfmt in {"q4_k", "q3_k", "iq4_nl"} and qbits == 4:
                specs, out_bs = _custom_qformat_specs(k_dim, n_dim, qfmt)

                def _ld_c(wk=w_key, fm=qfmt):
                    w_kn = np.ascontiguousarray(arch.get_float32(wk, copy=False).T)
                    bq, meta, _ = _pack_custom_qformat(w_kn, fm)
                    return [bq, meta]

                s_ids = builder.add_const_group(specs, _ld_c)
                return s_ids[0], s_ids[1], -1, out_bs

            eff_bs = block_size + (1 if (qbits == 4 and block_size % 2 != 0) else 0)
            n_blks = (k_dim + eff_bs - 1) // eff_bs
            blob_sz = (eff_bs // 2) if qbits == 4 else eff_bs
            specs = [((n_dim, n_blks, blob_sz), "uint8"), ((n_dim, n_blks), "float32")]
            if not symmetric:
                specs.append(((n_dim, ((n_blks + 1) // 2) if qbits == 4 else n_blks), "uint8"))

            def _ld_q(wk=w_key, eb=eff_bs, qb=qbits):
                w_kn = np.ascontiguousarray(arch.get_float32(wk, copy=False).T)
                bq, qsc, qzp = pack_weights_nbits(w_kn, block_size=eb, bits=qb, symmetric=symmetric)
                return [bq, qsc] if qzp is None else [bq, qsc, qzp]

            s_ids = builder.add_const_group(specs, _ld_q)
            return s_ids[0], s_ids[1], (s_ids[2] if len(s_ids) >= 3 else -1), eff_bs

        def plan_linear(weight_key: str, bias_key: str | None, x_slot: int, *, allow_quant: bool = True) -> int:
            w_shp, _ = arch.get_tensor_meta(weight_key)
            n_dim, k_dim = int(w_shp[0]), int(w_shp[1])
            b_slot = -1
            if bias_key and bias_key in arch:
                b_shp, _ = arch.get_tensor_meta(bias_key)
                b_slot = builder.add_const_group([((int(b_shp[0]),), "float32")], lambda bk=bias_key: [arch.get_float32(bk)])[0]
            out_shp = builder.slot_shapes[x_slot][:-1] + (n_dim,)
            y_slot = builder.add_slot(out_shp, "float32")
            if allow_quant and bits in (4, 8):
                eff_qf = qf_mode if int(bits) == 4 else "standard"
                bq_s, sc_s, zp_s, eff_bs = plan_quant_slots(k_dim, n_dim, int(bits), weight_key, qfmt=eff_qf)
                builder.add_step(
                    GOP_MATMUL_NBITS,
                    [x_slot, bq_s, sc_s, zp_s, b_slot],
                    [y_slot],
                    iparams=[k_dim, n_dim, eff_bs, int(bits), 1 if act_quant else 0],
                )
            else:
                w_slot = builder.add_const_group(
                    [((k_dim, n_dim), "float32")],
                    lambda wk=weight_key: [np.ascontiguousarray(arch.get_float32(wk, copy=False).T)],
                )[0]
                if b_slot >= 0:
                    mm_s = builder.add_slot(out_shp, "float32")
                    builder.add_step(GOP_MATMUL, [x_slot, w_slot], [mm_s])
                    builder.add_step(GOP_ADD, [mm_s, b_slot], [y_slot])
                else:
                    builder.add_step(GOP_MATMUL, [x_slot, w_slot], [y_slot])
            return y_slot

        def plan_deinterleaved_gated_q(weight_key: str, bias_key: str | None, x_slot: int) -> tuple[int, int]:
            w_shp, _ = arch.get_tensor_meta(weight_key)
            n_dim, k_dim = int(w_shp[0]), int(w_shp[1])
            q_full = q_heads * head_dim

            def _deint(arr_2d: np.ndarray) -> np.ndarray:
                v4 = arr_2d.reshape(q_heads, 2, head_dim, k_dim)
                return np.ascontiguousarray(np.concatenate([v4[:, 0].reshape(q_full, k_dim), v4[:, 1].reshape(q_full, k_dim)], axis=0), dtype=np.float32)

            b_slot = -1
            if bias_key and bias_key in arch:
                def _ld_b(bk=bias_key):
                    rb = arch.get_float32(bk).reshape(q_heads, 2, head_dim)
                    return [np.ascontiguousarray(np.concatenate([rb[:, 0].reshape(q_full), rb[:, 1].reshape(q_full)], axis=0), dtype=np.float32)]
                b_slot = builder.add_const_group([((n_dim,), "float32")], _ld_b)[0]

            qg_out = builder.add_slot(builder.slot_shapes[x_slot][:-1] + (n_dim,), "float32")
            w_slot = builder.add_const_group(
                [((k_dim, n_dim), "float32")],
                lambda wk=weight_key: [np.ascontiguousarray(_deint(arch.get_float32(wk, copy=False)).T)],
            )[0]
            if b_slot >= 0:
                mm_s = builder.add_slot(builder.slot_shapes[qg_out], "float32")
                builder.add_step(GOP_MATMUL, [x_slot, w_slot], [mm_s])
                builder.add_step(GOP_ADD, [mm_s, b_slot], [qg_out])
            else:
                builder.add_step(GOP_MATMUL, [x_slot, w_slot], [qg_out])
            q_only = builder.add_slot((batch_size, max_seq_len, q_full), "float32")
            g_only = builder.add_slot((batch_size, max_seq_len, q_full), "float32")
            builder.add_step(GOP_SPLIT_COLS, [qg_out], [q_only, g_only], iparams=[q_full, q_full])
            return q_only, g_only

        e_shp, _ = arch.get_tensor_meta(emb_key)
        v_cnt, h_cnt = int(e_shp[0]), int(e_shp[1])
        shared_vocab_slots = None
        if input_mode == "token_ids":
            in_tok_s = builder.add_ext_input("token_ids", (batch_size, max_seq_len), "int64")
            in_hid_s = builder.add_ext_input("pre_norm_hidden", (batch_size, max_seq_len, hidden_size), "float32")
            tok_emb = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
            if vd in {"q8", "q4"}:
                v_bits = 8 if vd == "q8" else 4
                bq_s, sc_s, zp_s, v_bs = plan_quant_slots(h_cnt, v_cnt, v_bits, emb_key)
                builder.add_step(GOP_GATHER_BLOCK_QUANT, [bq_s, sc_s, zp_s, in_tok_s], [tok_emb], iparams=[h_cnt, v_bs, v_bits])
                shared_vocab_slots = ("quant", bq_s, sc_s, zp_s, v_bs, v_bits, v_cnt, h_cnt)
            elif vd == "float16":
                emb_f16_s = builder.add_const_group(
                    [((v_cnt, h_cnt), "float16")],
                    lambda ek=emb_key: [np.ascontiguousarray(arch.get_float32(ek).astype(np.float16))],
                )[0]
                builder.add_step(GOP_GATHER_BLOCK_QUANT, [emb_f16_s, -1, -1, in_tok_s], [tok_emb], iparams=[h_cnt, 32, 16])
                shared_vocab_slots = ("float16", emb_f16_s, v_cnt, h_cnt)
            else:
                emb_f32_s = builder.add_const_group([((v_cnt, h_cnt), "float32")], lambda ek=emb_key: [arch.get_float32(ek)])[0]
                builder.add_step(GOP_GATHER, [emb_f32_s, in_tok_s], [tok_emb], iparams=[0])
                shared_vocab_slots = ("float32", emb_f32_s, v_cnt, h_cnt)
        else:
            tok_emb = builder.add_ext_input("inputs_embeds", (batch_size, max_seq_len, hidden_size), "float32")
            in_hid_s = builder.add_ext_input("pre_norm_hidden", (batch_size, max_seq_len, hidden_size), "float32")

        ne_w = plan_rmsnorm(f"{mtp_pfx}pre_fc_norm_embedding.weight", hidden_size)
        nh_w = plan_rmsnorm(f"{mtp_pfx}pre_fc_norm_hidden.weight", hidden_size)
        emb_normed = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
        hid_normed = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
        builder.add_step(GOP_RMS_NORM, [tok_emb, ne_w], [emb_normed], iparams=[2, 1], fparams=[rms_eps])
        builder.add_step(GOP_RMS_NORM, [in_hid_s, nh_w], [hid_normed], iparams=[2, 1], fparams=[rms_eps])

        cat_eh = builder.add_slot((batch_size, max_seq_len, 2 * hidden_size), "float32")
        builder.add_step(GOP_CONCAT, [emb_normed, hid_normed], [cat_eh], iparams=[2])
        cur_h = plan_linear(f"{mtp_pfx}fc.weight", f"{mtp_pfx}fc.bias", cat_eh, allow_quant=False)

        pos_slot = -1
        auto_seq_slot = -1
        bt_paged_const_s = -1
        if use_mrope_ext:
            pos_slot = builder.add_ext_input("position_ids", (3, batch_size, max_seq_len), "int64")
            if stateful_kv and eff_attn_mode in {"nsa_int4", "nsa_int4_hadamard"}:
                auto_seq_slot = builder.add_state_pair((batch_size, max_seq_len), "int64", OTPLAN_STORAGE_AUTO_POS_IDS)
        elif stateful_kv:
            pos_slot = builder.add_state_pair((batch_size, max_seq_len), "int64", OTPLAN_STORAGE_AUTO_POS_IDS)
            auto_seq_slot = pos_slot
        eff_fa_scale = float(1.0 / np.sqrt(float(head_dim)))
        gdn_cnt = 0
        fa_cnt = 0

        for l_idx in range(mtp_layers):
            lp = f"{mtp_pfx}layers.{l_idx}."
            ln1_w = plan_rmsnorm(f"{lp}input_layernorm.weight", hidden_size)
            ln1_out = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
            builder.add_step(GOP_RMS_NORM, [cur_h, ln1_w], [ln1_out], iparams=[2, 1], fparams=[rms_eps])

            la_pfx = f"{lp}linear_attn."
            is_gdn = (
                f"{la_pfx}conv1d.weight" in arch
                or f"{la_pfx}in_proj_qkv.weight" in arch
                or f"{la_pfx}in_proj_qkvz.weight" in arch
            )
            if is_gdn:
                gdn_cnt += 1
                c_qkv = 2 * lin_num_k_heads * lin_k_dim + lin_num_v_heads * lin_v_dim
                v_tot = lin_num_v_heads * lin_v_dim
                if f"{la_pfx}in_proj_qkvz.weight" in arch:
                    qkvz_s = plan_linear(f"{la_pfx}in_proj_qkvz.weight", f"{la_pfx}in_proj_qkvz.bias", ln1_out)
                    gdn_qkv = builder.add_slot((batch_size, max_seq_len, c_qkv), "float32")
                    gdn_z = builder.add_slot((batch_size, max_seq_len, v_tot), "float32")
                    builder.add_step(GOP_SPLIT_COLS, [qkvz_s], [gdn_qkv, gdn_z], iparams=[c_qkv, v_tot])
                else:
                    gdn_qkv = plan_linear(f"{la_pfx}in_proj_qkv.weight", f"{la_pfx}in_proj_qkv.bias", ln1_out)
                    gdn_z = plan_linear(f"{la_pfx}in_proj_z.weight", f"{la_pfx}in_proj_z.bias", ln1_out)
                if f"{la_pfx}in_proj_ba.weight" in arch:
                    ba_s = plan_linear(f"{la_pfx}in_proj_ba.weight", f"{la_pfx}in_proj_ba.bias", ln1_out, allow_quant=False)
                    gdn_b = builder.add_slot((batch_size, max_seq_len, lin_num_v_heads), "float32")
                    gdn_a = builder.add_slot((batch_size, max_seq_len, lin_num_v_heads), "float32")
                    builder.add_step(GOP_SPLIT_COLS, [ba_s], [gdn_b, gdn_a], iparams=[lin_num_v_heads, lin_num_v_heads])
                else:
                    gdn_b = plan_linear(f"{la_pfx}in_proj_b.weight", f"{la_pfx}in_proj_b.bias", ln1_out, allow_quant=False)
                    gdn_a = plan_linear(f"{la_pfx}in_proj_a.weight", f"{la_pfx}in_proj_a.bias", ln1_out, allow_quant=False)

                cw_key = f"{la_pfx}conv1d.weight"
                kw = int(arch.get_tensor_meta(cw_key)[0][-1])
                cw_s = builder.add_const_group(
                    [((c_qkv, 1, kw), "float32")],
                    lambda ck=cw_key, cq=c_qkv, k=kw: [np.ascontiguousarray(arch.get_float32(ck).reshape(cq, 1, k), dtype=np.float32)],
                )[0]
                cb_s = (
                    builder.add_const_group([((c_qkv,), "float32")], lambda bk=f"{la_pfx}conv1d.bias": [arch.get_float32(bk).reshape(-1)])[0]
                    if f"{la_pfx}conv1d.bias" in arch
                    else -1
                )
                alog_s = builder.add_const_group([((lin_num_v_heads,), "float32")], lambda ak=f"{la_pfx}A_log": [arch.get_float32(ak).reshape(-1)])[0]
                dtb_s = (
                    builder.add_const_group([((lin_num_v_heads,), "float32")], lambda dk=f"{la_pfx}dt_bias": [arch.get_float32(dk).reshape(-1)])[0]
                    if f"{la_pfx}dt_bias" in arch
                    else -1
                )
                gnw_s = builder.add_const_group([((lin_v_dim,), "float32")], lambda nk=f"{la_pfx}norm.weight": [arch.get_float32(nk).reshape(-1)])[0]
                gdn_out = builder.add_slot((batch_size, max_seq_len, v_tot), "float32")
                if stateful_kv:
                    st_l = max(1, kw - 1)
                    pconv_s = builder.add_state_pair((batch_size, c_qkv, st_l), "float32", OTPLAN_STORAGE_PERSISTENT_STATE)
                    pssm_s = builder.add_state_pair((batch_size, lin_num_v_heads, lin_k_dim, lin_v_dim), "float32", OTPLAN_STORAGE_PERSISTENT_STATE)
                    nconv_s = builder.add_slot((batch_size, c_qkv, st_l), "float32")
                    nssm_s = builder.add_slot((batch_size, lin_num_v_heads, lin_k_dim, lin_v_dim), "float32")
                    builder.bind_state_present(pconv_s, nconv_s, 0)
                    builder.bind_state_present(pssm_s, nssm_s, 0)
                    builder.add_step(
                        GOP_GATED_DELTANET,
                        [gdn_qkv, gdn_z, gdn_b, gdn_a, cw_s, cb_s, alog_s, dtb_s, gnw_s, pconv_s, pssm_s],
                        [gdn_out, nconv_s, nssm_s],
                        iparams=[lin_num_k_heads, lin_num_v_heads, lin_k_dim, lin_v_dim, kw, gdn_eff_chunk, gdn_eff_tc_mode],
                        fparams=[rms_eps],
                    )
                else:
                    builder.add_step(
                        GOP_GATED_DELTANET,
                        [gdn_qkv, gdn_z, gdn_b, gdn_a, cw_s, cb_s, alog_s, dtb_s, gnw_s, -1, -1],
                        [gdn_out, -1, -1],
                        iparams=[lin_num_k_heads, lin_num_v_heads, lin_k_dim, lin_v_dim, kw, gdn_eff_chunk, gdn_eff_tc_mode],
                        fparams=[rms_eps],
                    )
                o_proj = plan_linear(f"{la_pfx}out_proj.weight", f"{la_pfx}out_proj.bias", gdn_out)
            else:
                fa_cnt += 1
                q_shp, _ = arch.get_tensor_meta(f"{lp}self_attn.q_proj.weight")
                has_gate = cfg_attn_output_gate or (int(q_shp[0]) == 2 * q_heads * head_dim)
                attn_gate_s = -1
                if has_gate:
                    q_raw, attn_gate_s = plan_deinterleaved_gated_q(f"{lp}self_attn.q_proj.weight", f"{lp}self_attn.q_proj.bias", ln1_out)
                else:
                    q_raw = plan_linear(f"{lp}self_attn.q_proj.weight", f"{lp}self_attn.q_proj.bias", ln1_out)
                k_raw = plan_linear(f"{lp}self_attn.k_proj.weight", f"{lp}self_attn.k_proj.bias", ln1_out)
                v_s = plan_linear(f"{lp}self_attn.v_proj.weight", f"{lp}self_attn.v_proj.bias", ln1_out)

                qn_key, kn_key = f"{lp}self_attn.q_norm.weight", f"{lp}self_attn.k_norm.weight"
                if qn_key in arch and kn_key in arch:
                    qn_w = plan_rmsnorm(qn_key, head_dim)
                    kn_w = plan_rmsnorm(kn_key, head_dim)
                    qn_s = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                    kn_s = builder.add_slot((batch_size, max_seq_len, kv_heads * head_dim), "float32")
                    builder.add_step(GOP_RMS_NORM, [q_raw, qn_w], [qn_s], iparams=[2, -1], fparams=[rms_eps])
                    builder.add_step(GOP_RMS_NORM, [k_raw, kn_w], [kn_s], iparams=[2, -1], fparams=[rms_eps])
                    q_raw, k_raw = qn_s, kn_s

                q_s = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                k_s = builder.add_slot((batch_size, max_seq_len, kv_heads * head_dim), "float32")
                if use_mrope_ext:
                    il_code = (mrope_interleaved << 1)
                    builder.add_step(
                        GOP_MULTIMODAL_ROPE,
                        [q_raw, cos_s, sin_s, pos_slot],
                        [q_s],
                        iparams=[q_heads, mrope_sec[0], mrope_sec[1], mrope_sec[2], il_code],
                    )
                    builder.add_step(
                        GOP_MULTIMODAL_ROPE,
                        [k_raw, cos_s, sin_s, pos_slot],
                        [k_s],
                        iparams=[kv_heads, mrope_sec[0], mrope_sec[1], mrope_sec[2], il_code],
                    )
                else:
                    builder.add_step(GOP_ROTARY_EMBEDDING, [q_raw, cos_s, sin_s, pos_slot], [q_s], iparams=[q_heads, rot_iparam, 0])
                    builder.add_step(GOP_ROTARY_EMBEDDING, [k_raw, cos_s, sin_s, pos_slot], [k_s], iparams=[kv_heads, rot_iparam, 0])

                attn_out = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                if stateful_kv and eff_attn_mode in {"nsa_int4", "nsa_int4_hadamard"}:
                    nsa_cnt += 1
                    nsa_int4_cnt += 1
                    use_had_i4 = 1 if eff_attn_mode == "nsa_int4_hadamard" else 0
                    max_blks_p = max(1, (max_seq_len + nsa_eff_bs - 1) // nsa_eff_bs)
                    num_blks_p = batch_size * max_blks_p
                    p_hd = (head_dim + 1) // 2
                    n_grp_p = max(1, (head_dim + 31) // 32)
                    if bt_paged_const_s < 0:
                        bt_arr = np.arange(num_blks_p, dtype=np.int32).reshape(batch_size, max_blks_p)
                        bt_paged_const_s = builder.add_const_group([((batch_size, max_blks_p), "int32")], lambda a=bt_arr: [a])[0]
                    bg_w_key = f"{lp}self_attn.nsa_branch_gate.weight"
                    bg_s = plan_linear(bg_w_key, f"{lp}self_attn.nsa_branch_gate.bias", ln1_out, allow_quant=False) if bg_w_key in arch else -1
                    nsa_gate_code = (
                        (NSA_GATE_SWISH if output_gate_type in {"swish", "silu"} else NSA_GATE_SIGMOID)
                        if attn_gate_s >= 0
                        else NSA_GATE_NONE
                    )
                    pkp_s = builder.add_state_pair((num_blks_p, kv_heads, nsa_eff_bs, p_hd), "uint8", OTPLAN_STORAGE_PERSISTENT_PAGED_KV)
                    pvp_s = builder.add_state_pair((num_blks_p, kv_heads, nsa_eff_bs, p_hd), "uint8", OTPLAN_STORAGE_PERSISTENT_PAGED_KV)
                    pks_s = builder.add_state_pair((num_blks_p, kv_heads, nsa_eff_bs, n_grp_p), "float16", OTPLAN_STORAGE_PERSISTENT_PAGED_KV)
                    pvs_s = builder.add_state_pair((num_blks_p, kv_heads, nsa_eff_bs, n_grp_p), "float16", OTPLAN_STORAGE_PERSISTENT_PAGED_KV)
                    pksm_s = builder.add_state_pair((num_blks_p, kv_heads, head_dim), "float16", OTPLAN_STORAGE_PERSISTENT_PAGED_KV)
                    pvsm_s = builder.add_state_pair((num_blks_p, kv_heads, head_dim), "float16", OTPLAN_STORAGE_PERSISTENT_PAGED_KV)
                    nkp_s = builder.add_slot((num_blks_p, kv_heads, nsa_eff_bs, p_hd), "uint8")
                    nvp_s = builder.add_slot((num_blks_p, kv_heads, nsa_eff_bs, p_hd), "uint8")
                    nks_s = builder.add_slot((num_blks_p, kv_heads, nsa_eff_bs, n_grp_p), "float16")
                    nvs_s = builder.add_slot((num_blks_p, kv_heads, nsa_eff_bs, n_grp_p), "float16")
                    nksm_s = builder.add_slot((num_blks_p, kv_heads, head_dim), "float16")
                    nvsm_s = builder.add_slot((num_blks_p, kv_heads, head_dim), "float16")
                    for ps_i, ns_i in ((pkp_s, nkp_s), (pvp_s, nvp_s), (pks_s, nks_s), (pvs_s, nvs_s), (pksm_s, nksm_s), (pvsm_s, nvsm_s)):
                        builder.bind_state_present(ps_i, ns_i, max_seq_len)
                    cl_s = builder.add_slot((batch_size,), "int32")
                    builder.add_step(
                        GOP_PAGED_KV_INT4_APPEND,
                        [k_s, v_s, auto_seq_slot, bt_paged_const_s, pkp_s, pvp_s, pks_s, pvs_s, pksm_s, pvsm_s],
                        [cl_s, nkp_s, nvp_s, nks_s, nvs_s, nksm_s, nvsm_s],
                        iparams=[kv_heads, use_had_i4],
                    )
                    builder.add_step(
                        GOP_PAGED_NSA_KV_INT4,
                        [q_s, nkp_s, nvp_s, nks_s, nvs_s, bt_paged_const_s, cl_s, nksm_s, nvsm_s, attn_gate_s, bg_s],
                        [attn_out],
                        iparams=[q_heads, kv_heads, 2, nsa_eff_win, nsa_eff_top_k, nsa_eff_init, nsa_gate_code, nsa_eff_tc_mode, use_had_i4, head_dim],
                        fparams=[eff_fa_scale, 0.0, float(nsa_cmp_weight)],
                    )
                    attn_gate_s = -1
                elif stateful_kv and kv_dt == "int8" and eff_attn_mode == "full":
                    pk_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, head_dim), "int8", OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    pv_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, head_dim), "int8", OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    pks_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, 1), "float32", OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    pvs_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, 1), "float32", OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    nk_s = builder.add_slot((batch_size, kv_heads, max_seq_len, head_dim), "int8")
                    nv_s = builder.add_slot((batch_size, kv_heads, max_seq_len, head_dim), "int8")
                    nks_s = builder.add_slot((batch_size, kv_heads, max_seq_len, 1), "float32")
                    nvs_s = builder.add_slot((batch_size, kv_heads, max_seq_len, 1), "float32")
                    builder.bind_state_present(pk_s, nk_s, max_seq_len)
                    builder.bind_state_present(pv_s, nv_s, max_seq_len)
                    builder.bind_state_present(pks_s, nks_s, max_seq_len)
                    builder.bind_state_present(pvs_s, nvs_s, max_seq_len)
                    builder.add_step(
                        GOP_FLASH_ATTN_KV_QUANT,
                        [q_s, k_s, v_s, -1, pk_s, pv_s, pks_s, pvs_s],
                        [attn_out, nk_s, nv_s, nks_s, nvs_s],
                        iparams=[q_heads, kv_heads, 1, -1, max_seq_len],
                        fparams=[eff_fa_scale, 0.0],
                    )
                elif stateful_kv and kv_dt in {"int4", "int4_hadamard"} and eff_attn_mode == "full":
                    p_hd = (head_dim + 1) // 2
                    pk_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, p_hd), "uint8", OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    pv_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, p_hd), "uint8", OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    pks_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, 1), "float32", OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    pvs_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, 1), "float32", OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    nk_s = builder.add_slot((batch_size, kv_heads, max_seq_len, p_hd), "uint8")
                    nv_s = builder.add_slot((batch_size, kv_heads, max_seq_len, p_hd), "uint8")
                    nks_s = builder.add_slot((batch_size, kv_heads, max_seq_len, 1), "float32")
                    nvs_s = builder.add_slot((batch_size, kv_heads, max_seq_len, 1), "float32")
                    builder.bind_state_present(pk_s, nk_s, max_seq_len)
                    builder.bind_state_present(pv_s, nv_s, max_seq_len)
                    builder.bind_state_present(pks_s, nks_s, max_seq_len)
                    builder.bind_state_present(pvs_s, nvs_s, max_seq_len)
                    builder.add_step(
                        GOP_FLASH_ATTN_KV_INT4,
                        [q_s, k_s, v_s, -1, pk_s, pv_s, pks_s, pvs_s],
                        [attn_out, nk_s, nv_s, nks_s, nvs_s],
                        iparams=[q_heads, kv_heads, 1, -1, max_seq_len, 1 if kv_dt == "int4_hadamard" else 0],
                        fparams=[eff_fa_scale, 0.0],
                    )
                elif eff_attn_mode == "nsa_block_sparse":
                    nsa_cnt += 1
                    bg_w_key = f"{lp}self_attn.nsa_branch_gate.weight"
                    bg_s = plan_linear(bg_w_key, f"{lp}self_attn.nsa_branch_gate.bias", ln1_out, allow_quant=False) if bg_w_key in arch else -1
                    nsa_gate_code = (
                        (NSA_GATE_SWISH if output_gate_type in {"swish", "silu"} else NSA_GATE_SIGMOID)
                        if attn_gate_s >= 0
                        else NSA_GATE_NONE
                    )
                    if stateful_kv:
                        pk_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, head_dim), kv_dt, OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                        pv_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, head_dim), kv_dt, OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                        nk_s = builder.add_slot((batch_size, kv_heads, max_seq_len, head_dim), kv_dt)
                        nv_s = builder.add_slot((batch_size, kv_heads, max_seq_len, head_dim), kv_dt)
                        builder.bind_state_present(pk_s, nk_s, max_seq_len)
                        builder.bind_state_present(pv_s, nv_s, max_seq_len)
                        builder.add_step(
    GOP_NSA_BLOCK_SPARSE_ATTN,
                            [q_s, k_s, v_s, attn_gate_s, pk_s, pv_s, bg_s],
                            [attn_out, nk_s, nv_s],
                            iparams=[q_heads, kv_heads, 2, nsa_eff_win, max_seq_len, nsa_eff_bs, nsa_eff_top_k, nsa_eff_init, nsa_gate_code, nsa_eff_tc_mode],
                            fparams=[eff_fa_scale, 0.0, float(nsa_cmp_weight)],
                        )
                    else:
                        builder.add_step(
    GOP_NSA_BLOCK_SPARSE_ATTN,
                            [q_s, k_s, v_s, attn_gate_s, -1, -1, bg_s],
                            [attn_out, -1, -1],
                            iparams=[q_heads, kv_heads, 1, nsa_eff_win, 0, nsa_eff_bs, nsa_eff_top_k, nsa_eff_init, nsa_gate_code, nsa_eff_tc_mode],
                            fparams=[eff_fa_scale, 0.0, float(nsa_cmp_weight)],
                        )
                    attn_gate_s = -1
                elif stateful_kv:
                    pk_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, head_dim), kv_dt, OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    pv_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, head_dim), kv_dt, OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    nk_s = builder.add_slot((batch_size, kv_heads, max_seq_len, head_dim), kv_dt)
                    nv_s = builder.add_slot((batch_size, kv_heads, max_seq_len, head_dim), kv_dt)
                    builder.bind_state_present(pk_s, nk_s, max_seq_len)
                    builder.bind_state_present(pv_s, nv_s, max_seq_len)
                    builder.add_step(
                        GOP_FLASH_ATTENTION,
                        [q_s, k_s, v_s, -1, pk_s, pv_s],
                        [attn_out, nk_s, nv_s],
                        iparams=[q_heads, kv_heads, 1, -1, max_seq_len],
                        fparams=[eff_fa_scale, 0.0],
                    )
                else:
                    builder.add_step(
                        GOP_FLASH_ATTENTION,
                        [q_s, k_s, v_s, -1, -1, -1],
                        [attn_out, -1, -1],
                        iparams=[q_heads, kv_heads, 1, -1],
                        fparams=[eff_fa_scale, 0.0],
                    )

                if attn_gate_s >= 0:
                    ga_s = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                    if output_gate_type in {"swish", "silu"}:
                        builder.add_step(GOP_SWISH, [attn_gate_s], [ga_s], fparams=[1.0])
                    else:
                        builder.add_step(GOP_SIGMOID, [attn_gate_s], [ga_s])
                    gy_s = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                    builder.add_step(GOP_MUL, [attn_out, ga_s], [gy_s])
                    attn_out = gy_s

                o_proj = plan_linear(f"{lp}self_attn.o_proj.weight", f"{lp}self_attn.o_proj.bias", attn_out)

            h_res1 = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
            builder.add_step(GOP_ADD, [cur_h, o_proj], [h_res1])
            ln2_w = plan_rmsnorm(f"{lp}post_attention_layernorm.weight", hidden_size)
            ffn_in = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
            builder.add_step(GOP_RMS_NORM, [h_res1, ln2_w], [ffn_in], iparams=[2, 1], fparams=[rms_eps])

            g_k = f"{lp}mlp.gate_proj.weight"
            u_k = f"{lp}mlp.up_proj.weight"
            d_k = f"{lp}mlp.down_proj.weight"
            loc_inter = int(arch.get_tensor_meta(g_k)[0][0])
            gate_s = plan_linear(g_k, f"{lp}mlp.gate_proj.bias", ffn_in)
            up_s = plan_linear(u_k, f"{lp}mlp.up_proj.bias", ffn_in)
            ffn_act = builder.add_slot((batch_size, max_seq_len, loc_inter), "float32")
            if "gelu" in hidden_act:
                builder.add_step(GOP_GEGLU, [gate_s, up_s], [ffn_act], iparams=[1 if "tanh" in hidden_act else 0])
            else:
                builder.add_step(GOP_SWIGLU, [gate_s, up_s], [ffn_act], fparams=[1.0])
            ffn_out = plan_linear(d_k, f"{lp}mlp.down_proj.bias", ffn_act)

            h_next = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
            builder.add_step(GOP_ADD, [h_res1, ffn_out], [h_next])
            cur_h = h_next

        mtp_norm_key = f"{mtp_pfx}norm.weight" if f"{mtp_pfx}norm.weight" in arch else f"{mtp_pfx}shared_head.norm.weight"
        fn_w = plan_rmsnorm(mtp_norm_key, hidden_size)
        h_final = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
        builder.add_step(GOP_RMS_NORM, [cur_h, fn_w], [h_final], iparams=[2, 1], fparams=[rms_eps])

        if is_tied and shared_vocab_slots is not None:
            v_kind = shared_vocab_slots[0]
            if v_kind == "quant":
                _, bq_s, sc_s, zp_s, v_bs, v_bits, v_cnt, h_cnt = shared_vocab_slots
                logits_s = builder.add_slot((batch_size, max_seq_len, v_cnt), "float32")
                builder.add_step(
                    GOP_MATMUL_NBITS,
                    [h_final, bq_s, sc_s, zp_s, -1],
                    [logits_s],
                    iparams=[h_cnt, v_cnt, v_bs, v_bits, 1 if act_quant else 0],
                )
            else:
                _, emb_s, v_cnt, _ = shared_vocab_slots
                logits_s = builder.add_slot((batch_size, max_seq_len, v_cnt), "float32")
                builder.add_step(GOP_MATMUL_TRANSB, [h_final, emb_s, -1], [logits_s])
        else:
            lm_key = sep_lm_head_key if has_sep_lm else emb_key
            if vd in {"q8", "q4"} and not quantize_lm_head:
                w_shp, _ = arch.get_tensor_meta(lm_key)
                vc, hc = int(w_shp[0]), int(w_shp[1])
                vb = 8 if vd == "q8" else 4
                bq_s, sc_s, zp_s, v_bs = plan_quant_slots(hc, vc, vb, lm_key)
                logits_s = builder.add_slot((batch_size, max_seq_len, vc), "float32")
                builder.add_step(
                    GOP_MATMUL_NBITS,
                    [h_final, bq_s, sc_s, zp_s, -1],
                    [logits_s],
                    iparams=[hc, vc, v_bs, vb, 1 if act_quant else 0],
                )
            elif vd == "float16" and not quantize_lm_head:
                w_shp, _ = arch.get_tensor_meta(lm_key)
                vc, hc = int(w_shp[0]), int(w_shp[1])
                lm_f16_s = builder.add_const_group(
                    [((vc, hc), "float16")],
                    lambda lk=lm_key: [np.ascontiguousarray(arch.get_float32(lk).astype(np.float16))],
                )[0]
                logits_s = builder.add_slot((batch_size, max_seq_len, vc), "float32")
                builder.add_step(GOP_MATMUL_TRANSB, [h_final, lm_f16_s, -1], [logits_s])
            else:
                logits_s = plan_linear(lm_key, None, h_final, allow_quant=quantize_lm_head)

        builder.add_ext_output("logits", logits_s)
        builder.add_ext_output("pre_norm_hidden", cur_h)
        plan_meta = builder.write_streaming_otplan(output_mtp_otplan_path)

    return {
        "mtp_num_hidden_layers": mtp_layers,
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "vocab_size": vocab_size,
        "gated_deltanet_layers": gdn_cnt,
        "full_attention_layers": fa_cnt,
        "attn_mode": eff_attn_mode,
        "nsa_attention_layers": nsa_cnt,
        "nsa_int4_attention_layers": nsa_int4_cnt,
        "input_mode": input_mode,
        "mrope_section": list(mrope_sec) if use_mrope_ext else None,
        "unquantized_fusion_fc": True,
        "otplan": plan_meta,
    }


def export_qwen_hybrid_and_mtp_bundle(
    model_dir_or_safetensors: str | Path,
    bundle_dir: str | Path,
    *,
    config: dict | str | Path | None = None,
    bits: int | None = 4,
    quant_format: str = "standard",
    block_size: int = 32,
    max_seq_len: int = 64,
    kv_dtype: str = "float32",
    vocab_dtype: str = "auto",
    gdn_chunk_size: int = 64,
    gdn_tc_mode: str | int = "auto",
    attn_mode: str = "full",
    nsa_block_size: int = 64,
    nsa_top_k_blocks: int = 4,
    nsa_init_blocks: int = 1,
    nsa_window_tokens: int = 128,
    nsa_tc_mode: str | int = "auto",
    nsa_cmp_weight: float = 0.0,
) -> dict:
    src_p = Path(model_dir_or_safetensors).expanduser().resolve()
    out_dir = Path(bundle_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    backbone_path = out_dir / "model.otplan"
    mtp_path = out_dir / "mtp.otplan"

    backbone_meta = convert_hf_safetensors_to_otplan(
        src_p,
        backbone_path,
        config=config,
        bits=bits,
        quant_format=quant_format,
        block_size=block_size,
        max_seq_len=max_seq_len,
        stateful_kv=True,
        kv_dtype=kv_dtype,
        vocab_dtype=vocab_dtype,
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
        config=config,
        bits=bits,
        quant_format=quant_format,
        block_size=block_size,
        max_seq_len=max_seq_len,
        stateful_kv=True,
        kv_dtype=kv_dtype,
        vocab_dtype=vocab_dtype,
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
    tok_json = (src_p / "tokenizer.json") if src_p.is_dir() else (src_p.parent / "tokenizer.json")
    if tok_json.exists():
        tok_meta = convert_hf_tokenizer_json_to_otbpe(tok_json, out_dir / "tokenizer.otbpe")

    return {
        "bundle_dir": str(out_dir),
        "backbone_path": str(backbone_path),
        "mtp_path": str(mtp_path),
        "backbone": backbone_meta,
        "mtp": mtp_meta,
        "tokenizer": tok_meta,
    }


def build_synthetic_qwen3_8_hybrid_checkpoint(
    out_dir: str | Path,
    *,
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
    vocab_size: int = 96,
    mtp_mode: str = "aligned",
    mtp_layer_type: str = "full_attention",
    output_gate_type: str = "sigmoid",
    seed: int = 20261217,
) -> dict:
    dst = Path(out_dir).expanduser().resolve()
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    layer_types = [
        "full_attention" if ((i + 1) % 4 == 0) else "linear_attention"
        for i in range(num_hidden_layers)
    ]
    if "full_attention" not in layer_types:
        layer_types[-1] = "full_attention"

    cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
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
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": False,
            "vocab_size": int(vocab_size),
        },
    }

    tensors: dict[str, np.ndarray] = {}
    H = int(hidden_size)
    V = int(vocab_size)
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
    w_scale = 0.02 if mtp_mode == "aligned" else 0.08

    def _populate_layer(lp: str, kind: str, scale: float) -> None:
        tensors[f"{lp}input_layernorm.weight"] = np.ones((H,), dtype=np.float32)
        tensors[f"{lp}post_attention_layernorm.weight"] = np.ones((H,), dtype=np.float32)
        if kind == "linear_attention":
            la = f"{lp}linear_attn."
            tensors[f"{la}in_proj_qkv.weight"] = (rng.standard_normal((c_qkv, H)) * scale).astype(np.float32)
            tensors[f"{la}in_proj_z.weight"] = (rng.standard_normal((v_tot, H)) * scale).astype(np.float32)
            tensors[f"{la}in_proj_b.weight"] = (rng.standard_normal((linear_num_value_heads, H)) * scale).astype(np.float32)
            tensors[f"{la}in_proj_a.weight"] = (rng.standard_normal((linear_num_value_heads, H)) * scale).astype(np.float32)
            tensors[f"{la}conv1d.weight"] = (rng.standard_normal((c_qkv, 1, linear_conv_kernel_dim)) * 0.15).astype(np.float32)
            tensors[f"{la}conv1d.bias"] = (rng.standard_normal((c_qkv,)) * 0.02).astype(np.float32)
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
    return {"model_dir": str(dst), "config": cfg, "safetensors": st_meta}


class QwenHybridMTPSession:
    def __init__(
        self,
        backbone_otplan_path: str | Path,
        mtp_otplan_path: str | Path | None = None,
        *,
        device: str = "cpu",
        mtp_device: str | None = None,
    ):
        self.device = device
        self.mtp_device = mtp_device or device
        self.backbone = OTPlanSession(str(backbone_otplan_path), device=device)
        self.mtp = OTPlanSession(str(mtp_otplan_path), device=self.mtp_device) if mtp_otplan_path is not None else None
        if self.backbone.num_inputs != 1 or self.backbone.num_outputs < 1:
            raise ValueError("QwenHybridMTPSession requires 1-input backbone .otplan")
        self.has_hidden_output = self.backbone.num_outputs >= 2
        if self.mtp is not None and not self.has_hidden_output:
            raise ValueError("MTP speculative decoding requires backbone .otplan exported with return_hidden_states=True")

        in_sp = self.backbone.input_specs[0]["shape"]
        out_sp = self.backbone.output_specs[0]["shape"]
        self.max_seq_len = int(in_sp[1])
        self.max_out_seq = int(out_sp[1]) if len(out_sp) >= 2 and int(out_sp[1]) > 0 else self.max_seq_len
        self.vocab_size = int(out_sp[-1])
        self.hidden_size = int(self.backbone.output_specs[1]["shape"][-1]) if self.has_hidden_output else 0
        self.prefix_cache: PrefixKVCache | None = None
        self._mtp_boundary_cache: dict[int, tuple[tuple[int, ...], int, bytes, bytes, np.ndarray]] = {}

    def close(self) -> None:
        if getattr(self, "mtp", None) is not None:
            self.mtp.close()
            self.mtp = None
        if getattr(self, "backbone", None) is not None:
            self.backbone.close()
            self.backbone = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def enable_prefix_cache(self, *, block_tokens: int = 4, max_entries: int = 64) -> PrefixKVCache:
        self.prefix_cache = PrefixKVCache(block_tokens=block_tokens, max_entries=max_entries)
        self._mtp_boundary_cache.clear()
        return self.prefix_cache

    def reset_state(self) -> None:
        self.backbone.reset_state()
        if self.mtp is not None:
            self.mtp.reset_state()

    def _run_backbone(self, token_ids_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        res = self.backbone.run_dynamic(np.ascontiguousarray(token_ids_2d, dtype=np.int64))
        if isinstance(res, tuple):
            return res[0].data, res[1].data
        return res.data, None

    def _run_mtp(self, token_ids_2d: np.ndarray, hidden_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        assert self.mtp is not None
        res = self.mtp.run_dynamic(
            np.ascontiguousarray(token_ids_2d, dtype=np.int64),
            np.ascontiguousarray(hidden_3d, dtype=np.float32),
        )
        if isinstance(res, tuple):
            return res[0].data, res[1].data
        return res.data, None

    @staticmethod
    def _sample_one(
        logits_1d: np.ndarray,
        history_ids: list[int],
        cfg: SamplingConfig,
        rng: np.random.Generator,
    ) -> int:
        if cfg.temperature <= 0.0 or cfg.top_k == 1:
            if (
                history_ids
                and (cfg.repetition_penalty != 1.0 or cfg.presence_penalty != 0.0 or cfg.frequency_penalty != 0.0)
            ):
                return int(sample_logits(logits_1d, config=cfg, history_ids=history_ids, rng=rng)[0])
            return int(np.argmax(logits_1d))
        return int(sample_logits(logits_1d, config=cfg, history_ids=history_ids, rng=rng)[0])

    def _prefill(
        self,
        prompt_arr: np.ndarray,
        *,
        use_mtp: bool,
        chunk_size: int = 256,
    ) -> tuple[np.ndarray, np.ndarray | None, int, int]:
        total_s = int(prompt_arr.shape[1])
        backbone_passes = 0
        mtp_passes = 0
        hit_len = 0

        if self.prefix_cache is None:
            self.reset_state()
            csz = max(1, int(chunk_size))
            last_logits = None
            h_chunks = []
            for s in range(0, total_s, csz):
                e = min(total_s, s + csz)
                lg, hd = self._run_backbone(prompt_arr[:, s:e])
                backbone_passes += 1
                last_logits = lg
                if use_mtp and hd is not None:
                    h_chunks.append(hd)
            full_h = np.concatenate(h_chunks, axis=1) if h_chunks else None
            if use_mtp and self.mtp is not None and total_s > 1 and full_h is not None:
                _ = self._run_mtp(prompt_arr[:, 1:total_s], full_h[:, : total_s - 1, :])
                mtp_passes += 1
            last_h = full_h[:, -1:, :] if full_h is not None else None
            return last_logits[:, -1, :], last_h, 0, backbone_passes + (mtp_passes << 20)

        bt = self.prefix_cache.block_tokens
        toks = tuple(int(t) for t in prompt_arr[0].tolist())
        has_kv = self.backbone.kv_bytes_per_token > 0
        has_rec = self.backbone.recurrent_state_bytes > 0
        cand_len, kv_blob, rec_blob = self.prefix_cache.lookup_longest_hybrid_prefix(
            toks,
            leave_tail_tokens=1,
            require_recurrent=has_rec,
        )
        mtp_hit_entry = None
        if cand_len > 0 and use_mtp and self.mtp is not None:
            n_blks = cand_len // bt
            h_cur = 0
            best_m_len = 0
            for bi in range(n_blks):
                h_cur = _hash_token_block(h_cur, toks[bi * bt : (bi + 1) * bt])
                me = self._mtp_boundary_cache.get(h_cur)
                if me is None or me[0] != toks[: (bi + 1) * bt]:
                    break
                best_m_len = (bi + 1) * bt
                mtp_hit_entry = me
            if best_m_len < cand_len:
                if best_m_len > 0:
                    cand_len, kv_blob, rec_blob = self.prefix_cache.lookup_longest_hybrid_prefix(
                        toks[: best_m_len + 1],
                        leave_tail_tokens=1,
                        require_recurrent=has_rec,
                    )
                else:
                    cand_len = 0

        prev_boundary_h = None
        if cand_len > 0 and (kv_blob is not None or not has_kv) and (rec_blob is not None or not has_rec):
            hit_len = cand_len
            if has_kv and kv_blob is not None:
                self.backbone.import_kv_prefix(hit_len, kv_blob)
            else:
                self.backbone.reset_state()
                self.backbone.set_state_seq_len(hit_len)
            if has_rec and rec_blob is not None:
                self.backbone.import_recurrent_state(rec_blob)
            self.prefix_cache.hits += 1
            self.prefix_cache.saved_prefill_tokens += hit_len
            if use_mtp and self.mtp is not None and mtp_hit_entry is not None:
                _, mtp_seq, m_kv, m_rec, b_h = mtp_hit_entry
                if self.mtp.kv_bytes_per_token > 0 and mtp_seq > 0:
                    self.mtp.import_kv_prefix(mtp_seq, m_kv)
                else:
                    self.mtp.reset_state()
                    self.mtp.set_state_seq_len(mtp_seq)
                if self.mtp.recurrent_state_bytes > 0 and len(m_rec) > 0:
                    self.mtp.import_recurrent_state(m_rec)
                prev_boundary_h = b_h.copy()
        else:
            self.reset_state()
            self.prefix_cache.misses += 1

        chain = self.prefix_cache._block_chain(toks, total_s)
        cur = hit_len
        last_logits = None
        last_h = None

        for end_pos, bh in chain:
            if end_pos <= cur:
                continue
            seg_toks = prompt_arr[:, cur:end_pos]
            lg, hd = self._run_backbone(seg_toks)
            backbone_passes += 1
            last_logits = lg
            if use_mtp and self.mtp is not None and hd is not None:
                if cur == 0:
                    if end_pos > 1:
                        _ = self._run_mtp(seg_toks[:, 1:], hd[:, :-1, :])
                        mtp_passes += 1
                else:
                    assert prev_boundary_h is not None
                    m_toks = seg_toks
                    m_h = np.concatenate([prev_boundary_h, hd[:, :-1, :]], axis=1) if seg_toks.shape[1] > 1 else prev_boundary_h
                    _ = self._run_mtp(m_toks, m_h)
                    mtp_passes += 1
                prev_boundary_h = hd[:, -1:, :].copy()
                last_h = prev_boundary_h
                m_seq = self.mtp.state_seq_len
                m_kv_b = self.mtp.export_kv_prefix(m_seq) if (self.mtp.kv_bytes_per_token > 0 and m_seq > 0) else b""
                m_rec_b = self.mtp.export_recurrent_state() if self.mtp.recurrent_state_bytes > 0 else b""
                self._mtp_boundary_cache[bh] = (toks[:end_pos], m_seq, m_kv_b, m_rec_b, prev_boundary_h.copy())

            kv_b = self.backbone.export_kv_prefix(end_pos) if has_kv else b""
            rec_b = self.backbone.export_recurrent_state() if has_rec else None
            self.prefix_cache._store_boundary_entry(bh, toks[:end_pos], kv_b, rec_b)
            cur = end_pos

        if cur < total_s:
            tail_toks = prompt_arr[:, cur:total_s]
            lg, hd = self._run_backbone(tail_toks)
            backbone_passes += 1
            last_logits = lg
            if use_mtp and self.mtp is not None and hd is not None:
                if cur == 0:
                    if total_s > 1:
                        _ = self._run_mtp(tail_toks[:, 1:], hd[:, :-1, :])
                        mtp_passes += 1
                else:
                    assert prev_boundary_h is not None
                    m_h = np.concatenate([prev_boundary_h, hd[:, :-1, :]], axis=1) if tail_toks.shape[1] > 1 else prev_boundary_h
                    _ = self._run_mtp(tail_toks, m_h)
                    mtp_passes += 1
                last_h = hd[:, -1:, :].copy()

        return last_logits[:, -1, :], last_h, hit_len, backbone_passes + (mtp_passes << 20)

    def generate(
        self,
        prompt_ids: list[int] | np.ndarray,
        max_new_tokens: int,
        *,
        use_mtp: bool = True,
        spec_k: int = 1,
        temperature: float = 0.0,
        top_k: int = 1,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        stop_token_ids: set[int] | list[int] | None = None,
        chunk_size: int = 256,
        seed: int = 20261217,
    ) -> tuple[list[int], dict]:
        arr = np.asarray(prompt_ids, dtype=np.int64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[0] != 1 or arr.shape[1] < 1:
            raise ValueError(f"Expected [1, S] or [S] prompt_ids with S >= 1, got {arr.shape}")
        p_len = int(arr.shape[1])
        if max_new_tokens <= 0:
            return [], {"prefill_tokens": p_len, "generated_tokens": 0}

        eff_mtp = bool(use_mtp and self.mtp is not None and spec_k >= 1)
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

        last_logits, last_h, hit_len, packed_passes = self._prefill(arr, use_mtp=eff_mtp, chunk_size=chunk_size)
        backbone_passes = packed_passes & 0xFFFFF
        mtp_passes = packed_passes >> 20

        history_ids = [int(t) for t in arr[0].tolist()]
        gen_ids: list[int] = []
        next_tok = self._sample_one(last_logits[0], history_ids, samp_cfg, rng)

        committed_seq = self.backbone.state_seq_len
        uncommitted: list[int] = []
        saved_rec_snap: bytes | None = None
        saved_rec_seq = -1

        spec_drafted = 0
        spec_accepted = 0
        spec_rollbacks = 0
        stop_reason = "max_new_tokens"

        has_bb_rec = self.backbone.recurrent_state_bytes > 0
        has_mtp_rec = (self.mtp.recurrent_state_bytes > 0) if self.mtp is not None else False

        while len(gen_ids) < max_new_tokens:
            if next_tok in stop_set:
                stop_reason = "stop_token"
                break
            gen_ids.append(int(next_tok))
            history_ids.append(int(next_tok))
            if len(gen_ids) >= max_new_tokens:
                break

            cur_logical_seq = committed_seq + len(uncommitted)
            if cur_logical_seq + 1 > self.max_seq_len:
                stop_reason = "context_limit"
                break

            if not eff_mtp:
                tok_in = np.array([[next_tok]], dtype=np.int64)
                lg, _ = self._run_backbone(tok_in)
                backbone_passes += 1
                committed_seq = self.backbone.state_seq_len
                next_tok = self._sample_one(lg[0, -1], history_ids, samp_cfg, rng)
                continue

            if len(uncommitted) >= 6 or (len(uncommitted) + 1 + eff_k > self.max_out_seq):
                fl_arr = np.array([uncommitted], dtype=np.int64)
                _, _ = self._run_backbone(fl_arr)
                backbone_passes += 1
                committed_seq = self.backbone.state_seq_len
                uncommitted.clear()
                saved_rec_snap = None
                saved_rec_seq = -1
                cur_logical_seq = committed_seq

            rem_gen = max_new_tokens - len(gen_ids)
            rem_ctx = self.max_seq_len - cur_logical_seq - 1
            cur_k = min(eff_k, rem_gen, rem_ctx, max(0, self.max_out_seq - len(uncommitted) - 1))
            if self.mtp is not None and (self.mtp.state_seq_len + 1 + cur_k > int(self.mtp.input_specs[0]["shape"][1])):
                cur_k = 0

            if cur_k <= 0 or last_h is None or self.mtp is None:
                step_seq = uncommitted + [int(next_tok)]
                uncommitted.clear()
                lg, hd = self._run_backbone(np.array([step_seq], dtype=np.int64))
                backbone_passes += 1
                committed_seq = self.backbone.state_seq_len
                saved_rec_snap = None
                saved_rec_seq = -1
                if self.mtp is not None and last_h is not None and self.mtp.state_seq_len + 1 <= int(self.mtp.input_specs[0]["shape"][1]):
                    _ = self._run_mtp(np.array([[next_tok]], dtype=np.int64), last_h)
                    mtp_passes += 1
                last_h = hd[:, -1:, :].copy() if hd is not None else None
                next_tok = self._sample_one(lg[0, -1], history_ids, samp_cfg, rng)
                continue

            m_lg0, m_h0 = self._run_mtp(np.array([[next_tok]], dtype=np.int64), last_h)
            mtp_passes += 1
            mtp_base_seq = self.mtp.state_seq_len
            d1 = int(np.argmax(m_lg0[0, -1]))
            drafts = [d1]

            if cur_k > 1 and m_h0 is not None:
                mtp_rec_snap = self.mtp.export_recurrent_state() if has_mtp_rec else b""
                cur_d = d1
                cur_mh = m_h0[:, -1:, :]
                for _ in range(1, cur_k):
                    mlg_i, mh_i = self._run_mtp(np.array([[cur_d]], dtype=np.int64), cur_mh)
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
            v_lg, v_hd = self._run_backbone(np.array([verify_seq], dtype=np.int64))
            backbone_passes += 1
            assert v_hd is not None

            accepted = 0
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
                    gen_ids.append(int(cand_t))
                    history_ids.append(int(cand_t))
                    if len(gen_ids) >= max_new_tokens:
                        hit_stop = True
                        break
                else:
                    replacement_tok = cand_t
                    break

            if hit_stop:
                if accepted < m_cnt:
                    self.backbone.set_state_seq_len(committed_seq)
                    if has_bb_rec and saved_rec_snap is not None:
                        self.backbone.import_recurrent_state(saved_rec_snap)
                    uncommitted.extend([int(next_tok)] + [int(x) for x in drafts[:accepted]])
                    spec_rollbacks += 1
                else:
                    committed_seq = self.backbone.state_seq_len
                    uncommitted.clear()
                    saved_rec_snap = None
                    saved_rec_seq = -1
                if len(gen_ids) < max_new_tokens:
                    stop_reason = "stop_token"
                break

            if accepted == m_cnt:
                committed_seq = self.backbone.state_seq_len
                uncommitted.clear()
                saved_rec_snap = None
                saved_rec_seq = -1
                if m_cnt > 0:
                    _ = self._run_mtp(
                        np.array([drafts], dtype=np.int64),
                        v_hd[:, u_len : u_len + m_cnt, :],
                    )
                    mtp_passes += 1
                last_h = v_hd[:, u_len + m_cnt : u_len + m_cnt + 1, :].copy()
                next_tok = self._sample_one(v_lg[0, u_len + m_cnt], history_ids, samp_cfg, rng)
            else:
                self.backbone.set_state_seq_len(committed_seq)
                if has_bb_rec and saved_rec_snap is not None:
                    self.backbone.import_recurrent_state(saved_rec_snap)
                spec_rollbacks += 1
                if accepted > 0:
                    _ = self._run_mtp(
                        np.array([drafts[:accepted]], dtype=np.int64),
                        v_hd[:, u_len : u_len + accepted, :],
                    )
                    mtp_passes += 1
                uncommitted.append(int(next_tok))
                for acc_d in drafts[:accepted]:
                    uncommitted.append(int(acc_d))
                last_h = v_hd[:, u_len + accepted : u_len + accepted + 1, :].copy()
                next_tok = replacement_tok

        stats = {
            "prefill_tokens": p_len,
            "cached_tokens": hit_len,
            "generated_tokens": len(gen_ids),
            "backbone_forward_passes": backbone_passes,
            "mtp_forward_passes": mtp_passes,
            "spec_drafted_tokens": spec_drafted,
            "spec_accepted_tokens": spec_accepted,
            "spec_rollbacks": spec_rollbacks,
            "acceptance_rate": round(float(spec_accepted) / float(max(1, spec_drafted)), 4) if spec_drafted > 0 else 0.0,
            "committed_seq_len": committed_seq,
            "active_seq_len": committed_seq + len(uncommitted),
            "stop_reason": stop_reason,
        }
        return gen_ids, stats
