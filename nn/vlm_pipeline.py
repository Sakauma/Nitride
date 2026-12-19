from __future__ import annotations

from pathlib import Path
import numpy as np

from nn import Graph, Tensor
from nn.Operators import ADD as Add, Constant, LayerNormalization, MatMul, RELU as Relu, Transpose
from nn.arch_ops import FlashAttention
from nn.hf_converter import convert_hf_safetensors_to_otplan
from nn.llm_ops import GeGLU, LogitsSampler, MatMulNBits
from nn.otplan import OTPlanSession, export_graph_to_otplan
from nn.vlm_ops import LogMelFilterbank, MultimodalRoPE, VisionPatchEmbed, VisionTokenMerge


def build_vlm_3d_position_ids(
    token_ids: list[int] | np.ndarray,
    *,
    image_token_id: int,
    grid_thw: tuple[int, int, int],
) -> np.ndarray:
    ids = [int(t) for t in np.asarray(token_ids, dtype=np.int64).reshape(-1).tolist()]
    gt, gh, gw = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
    n_vis = gt * gh * gw
    pos_list: list[tuple[int, int, int]] = []
    cur_pos = 0
    i = 0
    inserted = False
    while i < len(ids):
        if ids[i] == int(image_token_id) and not inserted:
            run_end = i
            while run_end < len(ids) and ids[run_end] == int(image_token_id) and (run_end - i) < n_vis:
                run_end += 1
            for tt in range(gt):
                for hh in range(gh):
                    for ww in range(gw):
                        if len(pos_list) - i >= (run_end - i):
                            break
                        pos_list.append((cur_pos + tt, cur_pos + hh, cur_pos + ww))
            cur_pos += max(gt, gh, gw)
            inserted = True
            i = run_end
        else:
            pos_list.append((cur_pos, cur_pos, cur_pos))
            cur_pos += 1
            i += 1
    arr = np.zeros((3, 1, len(pos_list)), dtype=np.int64)
    for idx, (pt, ph, pw) in enumerate(pos_list):
        arr[0, 0, idx] = pt
        arr[1, 0, idx] = ph
        arr[2, 0, idx] = pw
    return arr


def apply_vlm_multimodal_rope(
    x: np.ndarray,
    cos_cache: np.ndarray,
    sin_cache: np.ndarray,
    position_ids_3d: np.ndarray,
    *,
    num_heads: int,
    mrope_section: tuple[int, int, int],
) -> np.ndarray:
    op = MultimodalRoPE(
        ["x", "cos", "sin", "pos"],
        ["y"],
        num_heads=int(num_heads),
        mrope_section=tuple(int(s) for s in mrope_section),
    )
    xt = Tensor(*x.shape, dtype="float32", data=np.ascontiguousarray(x, dtype=np.float32))
    ct = Tensor(*cos_cache.shape, dtype="float32", data=np.ascontiguousarray(cos_cache, dtype=np.float32))
    st = Tensor(*sin_cache.shape, dtype="float32", data=np.ascontiguousarray(sin_cache, dtype=np.float32))
    pt = Tensor(*position_ids_3d.shape, dtype="int64", data=np.ascontiguousarray(position_ids_3d, dtype=np.int64))
    return op.forward(xt, ct, st, pt)["tensor"].data


def export_vision_encoder_to_otplan(
    output_otplan_path: str | Path,
    weights: dict[str, np.ndarray],
    *,
    image_channels: int = 3,
    image_h: int = 16,
    image_w: int = 16,
    patch_size: int = 4,
    embed_dim: int = 32,
    num_heads: int = 4,
    merge_size: int = 2,
    llm_hidden_size: int = 64,
) -> dict:
    grid_h = image_h // patch_size
    grid_w = image_w // patch_size
    num_patches = grid_h * grid_w
    merged_tokens = (grid_h // merge_size) * (grid_w // merge_size)
    merge_in_dim = embed_dim * merge_size * merge_size

    ops = []
    def add_c(name: str, arr: np.ndarray):
        c = Constant([], [name], value=np.ascontiguousarray(arr, dtype=np.float32), dtype="float32")
        c.name = f"c_{name}"
        ops.append(c)

    add_c("patch_w", weights["patch_weight"])
    add_c("patch_b", weights["patch_bias"])
    add_c("pos_emb", weights["pos_embed"])
    add_c("ln1_s", weights["ln1_scale"])
    add_c("ln1_b", weights["ln1_bias"])
    add_c("wq", weights["wq"])
    add_c("wk", weights["wk"])
    add_c("wv", weights["wv"])
    add_c("wo", weights["wo"])
    add_c("ln2_s", weights["ln2_scale"])
    add_c("ln2_b", weights["ln2_bias"])
    add_c("fc1", weights["fc1"])
    add_c("fc2", weights["fc2"])
    add_c("merge_w", weights["merge_proj_weight"])
    add_c("merge_b", weights["merge_proj_bias"])

    pe = VisionPatchEmbed(["pixel_values", "patch_w", "patch_b", "pos_emb"], ["p_out"], patch_h=patch_size, patch_w=patch_size)
    ln1 = LayerNormalization(["p_out", "ln1_s", "ln1_b"], ["ln1_out"], axis=-1, epsilon=1e-5)
    mq = MatMul(["ln1_out", "wq"], ["q_out"], dtype="float32")
    mk = MatMul(["ln1_out", "wk"], ["k_out"], dtype="float32")
    mv = MatMul(["ln1_out", "wv"], ["v_out"], dtype="float32")
    fa = FlashAttention(["q_out", "k_out", "v_out"], ["fa_out"], q_num_heads=num_heads, kv_num_heads=num_heads, is_causal=0)
    mo = MatMul(["fa_out", "wo"], ["attn_proj"], dtype="float32")
    r1 = Add(["p_out", "attn_proj"], ["h1"], dtype="float32")
    ln2 = LayerNormalization(["h1", "ln2_s", "ln2_b"], ["ln2_out"], axis=-1, epsilon=1e-5)
    m1 = MatMul(["ln2_out", "fc1"], ["ff1"], dtype="float32")
    act = Relu(["ff1"], ["ff_act"], dtype="float32")
    m2 = MatMul(["ff_act", "fc2"], ["ff2"], dtype="float32")
    r2 = Add(["h1", "ff2"], ["vit_out"], dtype="float32")
    vm = VisionTokenMerge(
        ["vit_out"],
        ["vm_merged"],
        grid_h=grid_h,
        grid_w=grid_w,
        merge_h=merge_size,
        merge_w=merge_size,
    )
    pm = MatMul(["vm_merged", "merge_w"], ["vm_proj"], dtype="float32")
    pb = Add(["vm_proj", "merge_b"], ["vision_embeds"], dtype="float32")
    ops.extend([pe, ln1, mq, mk, mv, fa, mo, r1, ln2, m1, act, m2, r2, vm, pm, pb])

    g = Graph(ops, ["pixel_values"], ["vision_embeds"], optimize_ir=False)
    meta = export_graph_to_otplan(g, output_otplan_path, Tensor(1, image_channels, image_h, image_w, dtype="float32"))
    return {
        "grid_hw": (grid_h, grid_w),
        "raw_patches": num_patches,
        "merged_vision_tokens": merged_tokens,
        "merge_in_dim": merge_in_dim,
        "llm_hidden_size": llm_hidden_size,
        "otplan": meta,
    }


def export_audio_encoder_to_otplan(
    output_otplan_path: str | Path,
    weights: dict[str, np.ndarray],
    *,
    num_samples: int = 320,
    n_fft: int = 64,
    hop_length: int = 32,
    n_mels: int = 16,
    llm_hidden_size: int = 64,
) -> dict:
    n_bins = n_fft // 2 + 1
    n_frames = (num_samples + 2 * (n_fft // 2) - n_fft) // hop_length + 1
    win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float32) / float(n_fft))).astype(np.float32)

    ops = []
    def add_c(name: str, arr: np.ndarray, dt: str = "float32"):
        c = Constant([], [name], value=np.ascontiguousarray(arr), dtype=dt)
        ops.append(c)

    add_c("hann_win", win)
    add_c("mel_fb", weights["mel_fb"].reshape(n_mels, n_bins))
    add_c("proj_w1", weights["proj_w1"])
    add_c("proj_b1", weights["proj_b1"])
    add_c("proj_w2", weights["proj_w2"])
    add_c("proj_b2", weights["proj_b2"])

    mel_op = LogMelFilterbank(
        ["waveform", "hann_win", "mel_fb"],
        ["mel_spec"],
        n_fft=n_fft,
        hop_length=hop_length,
        center_pad=1,
    )
    tr_op = Transpose(["mel_spec"], ["mel_frames"], perm=[0, 2, 1], dtype="float32")
    fc1 = MatMul(["mel_frames", "proj_w1"], ["h1_raw"], dtype="float32")
    b1 = Add(["h1_raw", "proj_b1"], ["h1_b"], dtype="float32")
    act = Relu(["h1_b"], ["h1_act"], dtype="float32")
    fc2 = MatMul(["h1_act", "proj_w2"], ["h2_raw"], dtype="float32")
    b2 = Add(["h2_raw", "proj_b2"], ["audio_embeds"], dtype="float32")
    ops.extend([mel_op, tr_op, fc1, b1, act, fc2, b2])

    g = Graph(ops, ["waveform"], ["audio_embeds"], optimize_ir=False)
    meta = export_graph_to_otplan(g, output_otplan_path, Tensor(1, num_samples, dtype="float32"))
    return {
        "num_samples": num_samples,
        "audio_frames": n_frames,
        "n_mels": n_mels,
        "llm_hidden_size": llm_hidden_size,
        "otplan": meta,
    }


def export_multimodal_llm_to_otplan(
    hf_model_dir: str | Path,
    output_llm_otplan_path: str | Path,
    output_embed_npy_path: str | Path,
    *,
    bits: int = 4,
    quant_format: str = "q4_k",
    max_seq_len: int = 64,
    kv_dtype: str = "float16",
    logits_tail_k: int = 8,
    act_quant: bool = False,
) -> dict:
    from nn.hf_converter import SafeTensorsArchive

    model_p = Path(hf_model_dir)
    with SafeTensorsArchive(model_p) as arch:
        emb_key = "model.embed_tokens.weight" if "model.embed_tokens.weight" in arch else "embed_tokens.weight"
        emb_w = np.ascontiguousarray(arch.get_float32(emb_key), dtype=np.float32)
    emb_out = Path(output_embed_npy_path)
    emb_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(emb_out, emb_w)

    llm_meta = convert_hf_safetensors_to_otplan(
        model_p,
        output_llm_otplan_path,
        bits=bits,
        quant_format=quant_format,
        max_seq_len=max_seq_len,
        input_mode="inputs_embeds",
        stateful_kv=True,
        kv_dtype=kv_dtype,
        logits_tail_k=logits_tail_k,
        act_quant=act_quant,
        fuse_qkv_gateup=True,
    )
    return {
        "embed_shape": tuple(int(d) for d in emb_w.shape),
        "embed_path": str(emb_out),
        "llm_otplan": llm_meta,
    }


class MultimodalVLMSession:
    def __init__(
        self,
        llm_otplan_path: str | Path,
        embed_table_source: str | Path | np.ndarray,
        *,
        vision_otplan_path: str | Path | None = None,
        audio_otplan_path: str | Path | None = None,
        image_token_id: int = 100,
        audio_token_id: int = 101,
        device: str = "cpu",
        encoder_device: str | None = None,
    ):
        enc_dev = encoder_device or device
        self.llm = OTPlanSession(str(llm_otplan_path), device=device)
        self.vision = OTPlanSession(str(vision_otplan_path), device=enc_dev) if vision_otplan_path is not None else None
        self.audio = OTPlanSession(str(audio_otplan_path), device=enc_dev) if audio_otplan_path is not None else None
        if isinstance(embed_table_source, np.ndarray):
            self.embed_table = np.ascontiguousarray(embed_table_source, dtype=np.float32)
        else:
            self.embed_table = np.ascontiguousarray(np.load(str(embed_table_source)), dtype=np.float32)
        self.vocab_size, self.hidden_size = int(self.embed_table.shape[0]), int(self.embed_table.shape[1])
        self.image_token_id = int(image_token_id)
        self.audio_token_id = int(audio_token_id)

    def reset_state(self) -> None:
        self.llm.reset_state()

    def build_multimodal_embeddings(
        self,
        prompt_ids: list[int] | np.ndarray,
        *,
        pixel_values: np.ndarray | None = None,
        waveform: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict]:
        ids = [int(t) for t in np.asarray(prompt_ids, dtype=np.int64).reshape(-1).tolist()]
        vis_emb = None
        aud_emb = None
        if pixel_values is not None:
            if self.vision is None:
                raise RuntimeError("No vision encoder .otplan configured")
            vis_emb = np.ascontiguousarray(self.vision.run(np.ascontiguousarray(pixel_values, dtype=np.float32)).data[0], dtype=np.float32)
        if waveform is not None:
            if self.audio is None:
                raise RuntimeError("No audio encoder .otplan configured")
            aud_emb = np.ascontiguousarray(self.audio.run(np.ascontiguousarray(waveform, dtype=np.float32)).data[0], dtype=np.float32)

        rows: list[np.ndarray] = []
        vis_used = False
        aud_used = False
        for tid in ids:
            if tid == self.image_token_id and vis_emb is not None:
                if not vis_used:
                    for r in range(vis_emb.shape[0]):
                        rows.append(vis_emb[r])
                    vis_used = True
                continue
            if tid == self.audio_token_id and aud_emb is not None:
                if not aud_used:
                    for r in range(aud_emb.shape[0]):
                        rows.append(aud_emb[r])
                    aud_used = True
                continue
            safe_id = tid % self.vocab_size
            rows.append(self.embed_table[safe_id])

        full_emb = np.ascontiguousarray(np.stack(rows, axis=0)[None, :, :], dtype=np.float32)
        return full_emb, {
            "text_tokens": len(ids),
            "vision_tokens": int(vis_emb.shape[0]) if (vis_emb is not None and vis_used) else 0,
            "audio_tokens": int(aud_emb.shape[0]) if (aud_emb is not None and aud_used) else 0,
            "total_embedded_tokens": int(full_emb.shape[1]),
        }

    def generate(
        self,
        prompt_ids: list[int] | np.ndarray,
        *,
        pixel_values: np.ndarray | None = None,
        waveform: np.ndarray | None = None,
        max_new_tokens: int = 8,
        stop_token_ids: set[int] | None = None,
        grammar_constraint=None,
    ) -> tuple[list[int], dict]:
        self.llm.reset_state()
        if grammar_constraint is not None and hasattr(grammar_constraint, "reset"):
            grammar_constraint.reset()
        stops = set(stop_token_ids or ())
        mm_embeds, meta = self.build_multimodal_embeddings(prompt_ids, pixel_values=pixel_values, waveform=waveform)
        out_logits = self.llm.run_dynamic(mm_embeds).data

        def _pick(logits_row: np.ndarray) -> int:
            row = np.array(logits_row, dtype=np.float32, copy=True)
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
            if grammar_constraint is not None:
                grammar_constraint.commit_token(next_tok)
            gen.append(next_tok)
            if grammar_constraint is not None and getattr(grammar_constraint, "is_complete", lambda: False)():
                break
            if len(gen) >= int(max_new_tokens):
                break
            step_emb = np.ascontiguousarray(self.embed_table[next_tok % self.vocab_size].reshape(1, 1, self.hidden_size), dtype=np.float32)
            step_logits = self.llm.run_dynamic(step_emb).data
            next_tok = _pick(step_logits[0, -1])

        meta["generated_tokens"] = len(gen)
        meta["final_kv_seq_len"] = self.llm.state_seq_len
        return gen, meta


class DraftSpeculativeSession:
    def __init__(
        self,
        target_otplan_path: str | Path,
        draft_otplan_path: str | Path,
        *,
        target_device: str = "cuda",
        draft_device: str = "cpu",
        draft_k: int = 4,
    ):
        self.target = OTPlanSession(str(target_otplan_path), device=target_device)
        self.draft = OTPlanSession(str(draft_otplan_path), device=draft_device)
        self.draft_k = max(1, int(draft_k))
        self.target_max_out = int(self.target.output_specs[0]["shape"][1])
        self.vocab_size = int(self.target.output_specs[0]["shape"][2])

    def reset_state(self) -> None:
        self.target.reset_state()
        self.draft.reset_state()

    def generate(
        self,
        prompt_ids: list[int] | np.ndarray,
        *,
        max_new_tokens: int = 16,
        stop_token_ids: set[int] | None = None,
        grammar_constraint=None,
    ) -> tuple[list[int], dict]:
        self.reset_state()
        if grammar_constraint is not None and hasattr(grammar_constraint, "reset"):
            grammar_constraint.reset()
        stops = set(stop_token_ids or ())
        p_arr = np.ascontiguousarray(np.asarray(prompt_ids, dtype=np.int64).reshape(1, -1))

        t_logits = self.target.run_dynamic(p_arr).data
        self.draft.run_dynamic(p_arr)
        target_forwards = 1
        draft_forwards = 1
        drafted_total = 0
        accepted_total = 0

        def _pick_greedy(row_1d: np.ndarray, bm_words: np.ndarray | None = None) -> int:
            row = np.array(row_1d[: self.vocab_size], dtype=np.float32, copy=True)
            if bm_words is not None:
                vi = np.arange(self.vocab_size, dtype=np.uint32)
                ok = ((bm_words[vi >> 5] >> (vi & 31)) & 1) != 0
                if np.any(ok):
                    row[~ok] = -1e30
            return int(np.argmax(row))

        def _cur_bm() -> np.ndarray | None:
            if grammar_constraint is None:
                return None
            return np.asarray(grammar_constraint.compute_bitmask(), dtype=np.uint32)

        gen: list[int] = []
        next_tok = _pick_greedy(t_logits[0, -1], _cur_bm())
        eff_k = min(self.draft_k, max(0, self.target_max_out - 1))

        while len(gen) < int(max_new_tokens):
            if next_tok in stops:
                break
            if grammar_constraint is not None:
                grammar_constraint.commit_token(next_tok)
            gen.append(next_tok)
            if grammar_constraint is not None and getattr(grammar_constraint, "is_complete", lambda: False)():
                break
            if len(gen) >= int(max_new_tokens):
                break

            rem = int(max_new_tokens) - len(gen)
            k_step = min(eff_k, rem - 1) if (eff_k > 0 and rem > 1 and grammar_constraint is None) else 0

            if k_step <= 0:
                one = np.array([[next_tok]], dtype=np.int64)
                tl = self.target.run_dynamic(one).data
                self.draft.run_dynamic(one)
                target_forwards += 1
                draft_forwards += 1
                next_tok = _pick_greedy(tl[0, -1], _cur_bm())
                continue

            base_t_kv = self.target.state_seq_len
            base_d_kv = self.draft.state_seq_len
            drafts: list[int] = []
            d_in = next_tok
            for _ in range(k_step):
                dl = self.draft.run_dynamic(np.array([[d_in]], dtype=np.int64)).data
                draft_forwards += 1
                cand = _pick_greedy(dl[0, -1], None)
                drafts.append(cand)
                d_in = cand

            verify_ids = np.array([[next_tok] + drafts], dtype=np.int64)
            v_logits = self.target.run_dynamic(verify_ids).data
            target_forwards += 1
            drafted_total += len(drafts)

            accepted = 0
            replacement = 0
            hit_stop = False
            for j, d_tok in enumerate(drafts):
                t_cand = _pick_greedy(v_logits[0, j], None)
                if t_cand == d_tok:
                    accepted += 1
                    accepted_total += 1
                    if t_cand in stops:
                        next_tok = t_cand
                        hit_stop = True
                        break
                    gen.append(t_cand)
                    if len(gen) >= int(max_new_tokens):
                        hit_stop = True
                        break
                else:
                    replacement = t_cand
                    break

            if hit_stop:
                self.target.set_state_seq_len(base_t_kv + 1 + accepted)
                self.draft.set_state_seq_len(base_d_kv + 1 + accepted)
                break

            if accepted < len(drafts):
                self.target.set_state_seq_len(base_t_kv + 1 + accepted)
                self.draft.set_state_seq_len(base_d_kv + 1 + accepted)
                next_tok = replacement
            else:
                self.draft.run_dynamic(np.array([[drafts[-1]]], dtype=np.int64))
                draft_forwards += 1
                next_tok = _pick_greedy(v_logits[0, len(drafts)], None)

        return gen, {
            "generated_tokens": len(gen),
            "target_forward_passes": target_forwards,
            "draft_forward_passes": draft_forwards,
            "drafted_tokens": drafted_total,
            "accepted_tokens": accepted_total,
            "acceptance_rate": (accepted_total / drafted_total) if drafted_total > 0 else 0.0,
        }
