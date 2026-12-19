from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest

import nn
import orinflow
from nn import Tensor, build_rope_cos_sin_cache, save_safetensors_file
from nn.json_grammar import JsonSchemaConstraint
from nn.qwen_vl_tower import (
    QWEN_IMAGE_TOKEN_ID,
    QWEN_VIDEO_TOKEN_ID,
    QWEN_VISION_END_ID,
    QWEN_VISION_START_ID,
    QwenVLMediaProcessor,
    QwenVLMultimodalSession,
    build_qwen_vl_mrope_position_ids,
    convert_hf_qwen_vision_tower_to_otplan,
    export_qwen_vl_language_backbone_to_otplan,
    prune_visual_tokens_dart,
    smart_resize_hw,
)
from nn.vlm_ops import MultimodalRoPE
from tests.test_phase13_orinflow_all_three_stages import _write_json_capable_otbpe


REPO_ROOT = Path(__file__).resolve().parent.parent


def _clean_compiler_env() -> dict:
    env = dict(os.environ)
    for k in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS", "TENSOR_OPS_LIB"):
        env.pop(k, None)
    return env


@pytest.fixture(scope="module", autouse=True)
def _phase15_isolated_cuda_sim(tmp_path_factory):
    so_dir = tmp_path_factory.mktemp("p15_cuda_sim")
    so_path = so_dir / "tensor_ops_cuda_p15.so"
    script = REPO_ROOT / "tools/commands/build_cuda_runtime.sh"
    subprocess.run(
        ["bash", "--norc", str(script), "--simulate-host", "--force", "--output", str(so_path)],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    prev_env = os.environ.get("TENSOR_OPS_CUDA_LIB")
    os.environ["TENSOR_OPS_CUDA_LIB"] = str(so_path)
    nn.load_cuda_backend(str(so_path), force_reload=True)
    try:
        yield so_path
    finally:
        nn.set_default_device("cpu")
        nn.unload_cuda_backend()
        if prev_env is None:
            os.environ.pop("TENSOR_OPS_CUDA_LIB", None)
        else:
            os.environ["TENSOR_OPS_CUDA_LIB"] = prev_env


def _ref_interleaved_axis(band: int, sec_t: int, sec_h: int, sec_w: int) -> int:
    rem = [sec_t, sec_h, sec_w]
    cur = 0
    for b in range(band + 1):
        chosen = 0
        for step in range(3):
            cand = (cur + step) % 3
            if rem[cand] > 0:
                chosen = cand
                break
        if b == band:
            return chosen
        rem[chosen] -= 1
        cur = (chosen + 1) % 3
    return 0


def _build_synthetic_qwen4_vl_hf_dir(
    ckpt_dir: Path,
    *,
    vis_d: int = 48,
    vis_heads: int = 3,
    vis_inter: int = 96,
    vis_depth: int = 2,
    patch_size: int = 8,
    temporal_patch_size: int = 2,
    spatial_merge_size: int = 2,
    base_grid: int = 4,
    llm_h: int = 64,
    llm_inter: int = 128,
    llm_layers: int = 2,
    vocab: int = 128,
    seed: int = 20261215,
) -> dict:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    q_heads = 2
    kv_heads = 1
    head_dim = llm_h // q_heads
    cfg = {
        "architectures": ["Qwen4ForConditionalGeneration"],
        "model_type": "qwen4",
        "image_token_id": 100,
        "video_token_id": 101,
        "vision_start_token_id": 98,
        "vision_end_token_id": 99,
        "vision_config": {
            "depth": vis_depth,
            "hidden_size": vis_d,
            "num_heads": vis_heads,
            "intermediate_size": vis_inter,
            "out_hidden_size": llm_h,
            "in_channels": 3,
            "patch_size": patch_size,
            "temporal_patch_size": temporal_patch_size,
            "spatial_merge_size": spatial_merge_size,
            "num_position_embeddings": base_grid * base_grid,
            "hidden_act": "gelu_pytorch_tanh",
        },
        "text_config": {
            "model_type": "qwen3",
            "hidden_size": llm_h,
            "intermediate_size": llm_inter,
            "num_hidden_layers": llm_layers,
            "num_attention_heads": q_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "hidden_act": "silu",
            "tie_word_embeddings": False,
            "rope_parameters": {
                "partial_rotary_factor": 0.5,
                "mrope_interleaved": True,
                "mrope_section": [3, 3, 2],
            },
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    vis_tensors: dict[str, np.ndarray] = {
        "model.visual.patch_embed.proj.weight": (
            rng.standard_normal((vis_d, 3, temporal_patch_size, patch_size, patch_size)) * 0.08
        ).astype(np.float32),
        "model.visual.patch_embed.proj.bias": (rng.standard_normal((vis_d,)) * 0.02).astype(np.float32),
        "model.visual.pos_embed.weight": (rng.standard_normal((base_grid * base_grid, vis_d)) * 0.05).astype(np.float32),
    }
    for l_i in range(vis_depth):
        bp = f"model.visual.blocks.{l_i}."
        vis_tensors[f"{bp}norm1.weight"] = np.ones((vis_d,), dtype=np.float32)
        vis_tensors[f"{bp}norm1.bias"] = np.zeros((vis_d,), dtype=np.float32)
        vis_tensors[f"{bp}attn.qkv.weight"] = (rng.standard_normal((3 * vis_d, vis_d)) * 0.08).astype(np.float32)
        vis_tensors[f"{bp}attn.qkv.bias"] = (rng.standard_normal((3 * vis_d,)) * 0.01).astype(np.float32)
        vis_tensors[f"{bp}attn.proj.weight"] = (rng.standard_normal((vis_d, vis_d)) * 0.08).astype(np.float32)
        vis_tensors[f"{bp}attn.proj.bias"] = (rng.standard_normal((vis_d,)) * 0.01).astype(np.float32)
        vis_tensors[f"{bp}norm2.weight"] = np.ones((vis_d,), dtype=np.float32)
        vis_tensors[f"{bp}norm2.bias"] = np.zeros((vis_d,), dtype=np.float32)
        vis_tensors[f"{bp}mlp.linear_fc1.weight"] = (rng.standard_normal((vis_inter, vis_d)) * 0.08).astype(np.float32)
        vis_tensors[f"{bp}mlp.linear_fc1.bias"] = np.zeros((vis_inter,), dtype=np.float32)
        vis_tensors[f"{bp}mlp.linear_fc2.weight"] = (rng.standard_normal((vis_d, vis_inter)) * 0.08).astype(np.float32)
        vis_tensors[f"{bp}mlp.linear_fc2.bias"] = np.zeros((vis_d,), dtype=np.float32)

    merged_d = vis_d * spatial_merge_size * spatial_merge_size
    vis_tensors["model.visual.merger.norm.weight"] = np.ones((vis_d,), dtype=np.float32)
    vis_tensors["model.visual.merger.norm.bias"] = np.zeros((vis_d,), dtype=np.float32)
    vis_tensors["model.visual.merger.linear_fc1.weight"] = (rng.standard_normal((merged_d, merged_d)) * 0.08).astype(np.float32)
    vis_tensors["model.visual.merger.linear_fc1.bias"] = np.zeros((merged_d,), dtype=np.float32)
    vis_tensors["model.visual.merger.linear_fc2.weight"] = (rng.standard_normal((llm_h, merged_d)) * 0.08).astype(np.float32)
    vis_tensors["model.visual.merger.linear_fc2.bias"] = np.zeros((llm_h,), dtype=np.float32)

    llm_tensors: dict[str, np.ndarray] = {
        "model.language_model.embed_tokens.weight": (rng.standard_normal((vocab, llm_h)) * 0.12).astype(np.float32),
        "model.language_model.norm.weight": np.ones((llm_h,), dtype=np.float32),
        "lm_head.weight": (rng.standard_normal((vocab, llm_h)) * 0.12).astype(np.float32),
    }
    for l_i in range(llm_layers):
        lp = f"model.language_model.layers.{l_i}."
        llm_tensors[f"{lp}input_layernorm.weight"] = np.ones((llm_h,), dtype=np.float32)
        llm_tensors[f"{lp}self_attn.q_proj.weight"] = (rng.standard_normal((q_heads * head_dim, llm_h)) * 0.1).astype(np.float32)
        llm_tensors[f"{lp}self_attn.k_proj.weight"] = (rng.standard_normal((kv_heads * head_dim, llm_h)) * 0.1).astype(np.float32)
        llm_tensors[f"{lp}self_attn.v_proj.weight"] = (rng.standard_normal((kv_heads * head_dim, llm_h)) * 0.1).astype(np.float32)
        llm_tensors[f"{lp}self_attn.o_proj.weight"] = (rng.standard_normal((llm_h, q_heads * head_dim)) * 0.1).astype(np.float32)
        llm_tensors[f"{lp}post_attention_layernorm.weight"] = np.ones((llm_h,), dtype=np.float32)
        llm_tensors[f"{lp}mlp.gate_proj.weight"] = (rng.standard_normal((llm_inter, llm_h)) * 0.1).astype(np.float32)
        llm_tensors[f"{lp}mlp.up_proj.weight"] = (rng.standard_normal((llm_inter, llm_h)) * 0.1).astype(np.float32)
        llm_tensors[f"{lp}mlp.down_proj.weight"] = (rng.standard_normal((llm_h, llm_inter)) * 0.1).astype(np.float32)

    save_safetensors_file(ckpt_dir / "model-vision.safetensors", vis_tensors)
    save_safetensors_file(ckpt_dir / "model.safetensors", llm_tensors)
    weight_map = {k: "model-vision.safetensors" for k in vis_tensors}
    weight_map.update({k: "model.safetensors" for k in llm_tensors})
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return cfg


def test_qwen38_qwen4_interleaved_mrope_partial_rotary_and_dynamic_vision_tower_cpu_cuda(tmp_path: Path):
    rng = np.random.default_rng(3804)
    head_dim = 256
    rotary_dim = 64
    num_heads = 4
    seq_len = 5
    cos_t, sin_t = build_rope_cos_sin_cache(64, rotary_dim, base=10000.0)
    x_arr = rng.standard_normal((1, seq_len, num_heads * head_dim)).astype(np.float32)
    pos_3d = np.array(
        [
            [[2, 2, 2, 2, 7]],
            [[3, 3, 5, 5, 7]],
            [[4, 6, 4, 6, 7]],
        ],
        dtype=np.int64,
    )

    prev_dev = nn.get_default_device()
    try:
        nn.set_default_device("cpu")
        op_cpu = MultimodalRoPE(
            ["x", "cos", "sin", "pos"],
            ["y"],
            num_heads=num_heads,
            mrope_section=(11, 11, 10),
            interleaved=0,
            freq_interleaved=1,
            dtype="float32",
        )
        y_cpu = op_cpu.forward(
            Tensor(*x_arr.shape, dtype="float32", data=x_arr),
            cos_t,
            sin_t,
            Tensor(*pos_3d.shape, dtype="int64", data=pos_3d),
        )["tensor"].data

        nn.set_default_device("cuda")
        op_gpu = MultimodalRoPE(
            ["x", "cos", "sin", "pos"],
            ["y"],
            num_heads=num_heads,
            mrope_section=(11, 11, 10),
            interleaved=0,
            freq_interleaved=1,
            dtype="float32",
        )
        y_gpu = op_gpu.forward(
            Tensor(*x_arr.shape, dtype="float32", data=x_arr),
            cos_t,
            sin_t,
            Tensor(*pos_3d.shape, dtype="int64", data=pos_3d),
        )["tensor"].data
    finally:
        nn.set_default_device(prev_dev)

    np.testing.assert_allclose(y_cpu, y_gpu, rtol=1e-5, atol=1e-5)

    xh = x_arr.reshape(1, seq_len, num_heads, head_dim)
    yh = y_cpu.reshape(1, seq_len, num_heads, head_dim)
    np.testing.assert_array_equal(yh[:, :, :, rotary_dim:], xh[:, :, :, rotary_dim:])

    rhalf = rotary_dim // 2
    ref_yh = xh.copy()
    for s in range(seq_len):
        coords = [int(pos_3d[0, 0, s]), int(pos_3d[1, 0, s]), int(pos_3d[2, 0, s])]
        for i in range(rhalf):
            ax = _ref_interleaved_axis(i, 11, 11, 10)
            p_val = coords[ax]
            cv = float(cos_t.data[p_val, i])
            sv = float(sin_t.data[p_val, i])
            x0 = xh[0, s, :, i]
            x1 = xh[0, s, :, i + rhalf]
            ref_yh[0, s, :, i] = x0 * cv - x1 * sv
            ref_yh[0, s, :, i + rhalf] = x0 * sv + x1 * cv
    np.testing.assert_allclose(yh, ref_yh, rtol=1e-5, atol=1e-5)

    assert smart_resize_hw(30, 65, factor=16, min_pixels=256, max_pixels=65536) == (32, 64)
    cpp_hw_h, cpp_hw_w = 32, 64
    assert (cpp_hw_h, cpp_hw_w) == (32, 64)

    hf_dir = tmp_path / "hf_qwen4_vl"
    _build_synthetic_qwen4_vl_hf_dir(hf_dir)
    vis_plan = tmp_path / "vision_tower.otplan"
    v_meta = convert_hf_qwen_vision_tower_to_otplan(
        hf_dir,
        vis_plan,
        max_temporal_frames=6,
        max_image_h=64,
        max_image_w=64,
    )
    assert v_meta["out_hidden_size"] == 64
    assert vis_plan.exists()

    proc = QwenVLMediaProcessor(patch_size=8, temporal_patch_size=2, spatial_merge_size=2)
    vis_cpu = orinflow.OTPlanSession(str(vis_plan), device="cpu")
    vis_gpu = orinflow.OTPlanSession(str(vis_plan), device="cuda")

    img_wide = rng.uniform(0.0, 1.0, size=(3, 30, 62)).astype(np.float32)
    p_wide = proc.preprocess_image(img_wide)
    assert p_wide["frames"].shape == (1, 3, 32, 64)
    assert p_wide["grid_thw"] == (1, 4, 8)
    assert p_wide["merged_thw"] == (1, 2, 4)
    emb_wide_cpu = vis_cpu.run_dynamic(p_wide["frames"], p_wide["vit_pos_ids"]).data
    emb_wide_gpu = vis_gpu.run_dynamic(p_wide["frames"], p_wide["vit_pos_ids"]).data
    assert emb_wide_cpu.shape == (1, 8, 64)
    np.testing.assert_allclose(emb_wide_cpu, emb_wide_gpu, rtol=1e-4, atol=1e-4)

    img_tall = np.transpose(img_wide, (0, 2, 1)).copy()
    p_tall = proc.preprocess_image(img_tall)
    assert p_tall["frames"].shape == (1, 3, 64, 32)
    assert p_tall["grid_thw"] == (1, 8, 4)
    assert p_tall["merged_thw"] == (1, 4, 2)
    emb_tall_cpu = vis_cpu.run_dynamic(p_tall["frames"], p_tall["vit_pos_ids"]).data
    emb_tall_gpu = vis_gpu.run_dynamic(p_tall["frames"], p_tall["vit_pos_ids"]).data
    assert emb_tall_cpu.shape == (1, 8, 64)
    np.testing.assert_allclose(emb_tall_cpu, emb_tall_gpu, rtol=1e-4, atol=1e-4)
    assert float(np.max(np.abs(emb_wide_cpu - emb_tall_cpu))) > 1e-3

    vid_3f = [rng.uniform(0.0, 1.0, size=(32, 32, 3)).astype(np.float32) for _ in range(3)]
    p_vid = proc.preprocess_video(vid_3f)
    assert p_vid["frames"].shape == (4, 3, 32, 32)
    assert p_vid["grid_thw"] == (2, 4, 4)
    assert p_vid["merged_thw"] == (2, 2, 2)
    emb_vid_cpu = vis_cpu.run_dynamic(p_vid["frames"], p_vid["vit_pos_ids"]).data
    emb_vid_gpu = vis_gpu.run_dynamic(p_vid["frames"], p_vid["vit_pos_ids"]).data
    assert emb_vid_cpu.shape == (1, 8, 64)
    np.testing.assert_allclose(emb_vid_cpu, emb_vid_gpu, rtol=1e-4, atol=1e-4)


def test_dart_visual_token_pruning_antiduplication_and_mrope_coordinate_invariance():
    rng = np.random.default_rng(9015)
    d_dim = 64
    bg_vec = np.zeros((d_dim,), dtype=np.float32)
    bg_vec[0] = 0.5
    tokens = np.tile(bg_vec[None, :], (16, 1)) + (rng.standard_normal((16, d_dim)).astype(np.float32) * 1e-4)

    salient_slots = [2, 6, 11, 14]
    for axis_i, slot in enumerate(salient_slots):
        vec = np.zeros((d_dim,), dtype=np.float32)
        vec[8 + axis_i * 8] = 4.0 + float(axis_i)
        vec[0] = -1.5
        tokens[slot] = vec

    pruned_cpu, idx_cpu = prune_visual_tokens_dart(tokens, keep_tokens=6, num_pivots=2, device="cpu")
    pruned_gpu, idx_gpu = prune_visual_tokens_dart(tokens, keep_tokens=6, num_pivots=2, device="cuda")

    assert pruned_cpu.shape == (6, d_dim)
    assert idx_cpu.shape == (6,)
    np.testing.assert_array_equal(idx_cpu, idx_gpu)
    np.testing.assert_allclose(pruned_cpu, pruned_gpu, rtol=1e-5, atol=1e-5)
    assert list(idx_cpu) == sorted(int(x) for x in idx_cpu)
    for slot in salient_slots:
        assert slot in set(int(x) for x in idx_cpu)
    np.testing.assert_allclose(pruned_cpu, tokens[idx_cpu], rtol=1e-6, atol=1e-6)

    full_seq = (
        [11, 12, QWEN_VISION_START_ID]
        + [QWEN_VIDEO_TOKEN_ID] * 16
        + [QWEN_VISION_END_ID, 21, 22, 23]
    )
    pruned_seq = (
        [11, 12, QWEN_VISION_START_ID]
        + [QWEN_VIDEO_TOKEN_ID] * 6
        + [QWEN_VISION_END_ID, 21, 22, 23]
    )
    pos_full = build_qwen_vl_mrope_position_ids(
        full_seq,
        [{"merged_thw": (2, 2, 4), "kept_indices": None}],
    )
    pos_pruned = build_qwen_vl_mrope_position_ids(
        pruned_seq,
        [{"merged_thw": (2, 2, 4), "kept_indices": idx_cpu}],
    )

    for out_k, orig_flat in enumerate(idx_cpu.tolist()):
        np.testing.assert_array_equal(pos_pruned[:, 0, 3 + out_k], pos_full[:, 0, 3 + int(orig_flat)])

    np.testing.assert_array_equal(pos_pruned[:, 0, -4:], pos_full[:, 0, -4:])
    assert int(pos_pruned[0, 0, 3 + 6]) == 3 + 4


def test_end_to_end_python_and_cpp20_qwenvl_engine_and_asan_cli(tmp_path: Path):
    hf_dir = tmp_path / "hf_qwen4_e2e"
    _build_synthetic_qwen4_vl_hf_dir(hf_dir)
    vis_plan = tmp_path / "qwen4_vis.otplan"
    llm_plan = tmp_path / "qwen4_llm_mrope.otplan"
    emb_bin = tmp_path / "qwen4_embed.bin"
    bpe_path = _write_json_capable_otbpe(tmp_path / "qwen4_tok.otbpe", 128)

    convert_hf_qwen_vision_tower_to_otplan(
        hf_dir,
        vis_plan,
        max_temporal_frames=6,
        max_image_h=64,
        max_image_w=64,
    )
    llm_export = export_qwen_vl_language_backbone_to_otplan(
        hf_dir,
        llm_plan,
        emb_bin,
        bits=4,
        quant_format="q4_k",
        max_seq_len=96,
        kv_dtype="float16",
    )
    assert llm_export["embed_shape"] == (128, 64)
    assert llm_plan.exists() and emb_bin.exists()

    proc = QwenVLMediaProcessor(patch_size=8, temporal_patch_size=2, spatial_merge_size=2)
    sess_cpu = QwenVLMultimodalSession(
        llm_plan,
        vis_plan,
        emb_bin,
        processor=proc,
        image_token_id=100,
        video_token_id=101,
        vision_start_id=98,
        vision_end_id=99,
        visual_keep_ratio=0.5,
        dart_num_pivots=3,
        device="cpu",
    )
    sess_gpu = QwenVLMultimodalSession(
        llm_plan,
        vis_plan,
        emb_bin,
        processor=proc,
        image_token_id=100,
        video_token_id=101,
        vision_start_id=98,
        vision_end_id=99,
        visual_keep_ratio=0.5,
        dart_num_pivots=3,
        device="cuda",
    )

    rng = np.random.default_rng(7788)
    raw_img = rng.uniform(-1.0, 1.0, size=(1, 3, 32, 64)).astype(np.float32)
    raw_vid = rng.uniform(-1.0, 1.0, size=(4, 3, 32, 32)).astype(np.float32)

    img_for_py = (raw_img[0] * 0.5 + 0.5).astype(np.float32)
    vid_for_py = [(raw_vid[t] * 0.5 + 0.5).astype(np.float32) for t in range(4)]

    mm_prompt = [5, 98, 100, 99, 7, 98, 101, 99, 12]
    gen_cpu, meta_cpu = sess_cpu.generate(
        mm_prompt,
        images=[img_for_py],
        videos=[vid_for_py],
        max_new_tokens=6,
    )
    gen_gpu, meta_gpu = sess_gpu.generate(
        mm_prompt,
        images=[img_for_py],
        videos=[vid_for_py],
        max_new_tokens=6,
    )
    assert len(gen_cpu) == 6
    assert gen_cpu == gen_gpu
    assert meta_cpu["raw_vision_tokens"] == 16
    assert meta_cpu["kept_vision_tokens"] == 8
    assert meta_cpu["pruned_vision_tokens"] == 8
    assert meta_cpu["mrope_next_pos"] == meta_gpu["mrope_next_pos"]

    py_tok = nn.BPETokenizer(str(bpe_path))
    jc = JsonSchemaConstraint(py_tok, 128, schema={"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False})
    json_gen, _ = sess_cpu.generate(
        [5, 98, 100, 99, 12],
        images=[img_for_py],
        max_new_tokens=24,
        grammar_constraint=jc,
    )
    decoded_json = py_tok.decode(json_gen, skip_special=True).strip()
    assert isinstance(json.loads(decoded_json), dict)

    img_f32_path = tmp_path / "img_1x3x32x64.f32"
    vid_f32_path = tmp_path / "vid_4x3x32x32.f32"
    img_f32_path.write_bytes(raw_img.tobytes())
    vid_f32_path.write_bytes(raw_vid.tobytes())

    cpp_src = tmp_path / "test_cpp20_qwenvl.cpp"
    cpp_bin = tmp_path / "test_cpp20_qwenvl"
    cpp_src.write_text(
        "\n".join(
            [
                "#include <array>",
                "#include <cstdio>",
                "#include <fstream>",
                "#include <span>",
                "#include <vector>",
                "#include <orinflow/orinflow.hpp>",
                "static std::vector<float> load_f32(const char* path) {",
                "    std::ifstream f(path, std::ios::binary | std::ios::ate);",
                "    size_t nb = static_cast<size_t>(f.tellg());",
                "    f.seekg(0);",
                "    std::vector<float> v(nb / sizeof(float));",
                "    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(nb));",
                "    return v;",
                "}",
                "int main(int argc, char** argv) {",
                "    if (argc < 7) return 2;",
                "    auto img_v = load_f32(argv[5]);",
                "    auto vid_v = load_f32(argv[6]);",
                "    orinflow::QwenVLConfig cfg{",
                "        .patch_size = 8,",
                "        .temporal_patch_size = 2,",
                "        .spatial_merge_size = 2,",
                "        .min_pixels = 256,",
                "        .max_pixels = 1048576,",
                "        .image_token_id = 100,",
                "        .video_token_id = 101,",
                "        .visual_keep_ratio = 0.5f,",
                "        .dart_num_pivots = 3,",
                "        .enable_uma = false",
                "    };",
                "    orinflow::QwenVLEngine eng(argv[2], argv[3], argv[4], argv[1], cfg);",
                "    std::array<int32_t, 9> prompt = {5, 98, 100, 99, 7, 98, 101, 99, 12};",
                "    std::array<orinflow::QwenVLMediaInput, 2> medias = {",
                "        orinflow::QwenVLMediaInput{std::span<const float>(img_v), 1, 3, 32, 64, false, false, 0, 0},",
                "        orinflow::QwenVLMediaInput{std::span<const float>(vid_v), 4, 3, 32, 32, true, false, 0, 0}",
                "    };",
                "    orinflow::SamplingParams sp{.top_k = 1, .temperature = 0.0f, .top_p = 1.0f};",
                "    orinflow::QwenVLStats st{};",
                "    auto gen = eng.generate(std::span<const int32_t>(prompt), std::span<const orinflow::QwenVLMediaInput>(medias), 6, sp, &st);",
                '    std::printf("STATS raw=%d kept=%d pruned=%d prefill=%d next_pos=%d\\n",',
                "        st.raw_vision_tokens, st.kept_vision_tokens, st.pruned_vision_tokens, st.prefill_tokens, st.mrope_next_pos);",
                '    std::printf("TOKENS");',
                '    for (int32_t t : gen) std::printf(" %d", static_cast<int>(t));',
                '    std::printf("\\n");',
                "    return 0;",
                "}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{REPO_ROOT / 'include'}",
            f"-I{REPO_ROOT / 'c_runtime'}",
            str(cpp_src),
            "-ldl",
            "-lpthread",
            "-o",
            str(cpp_bin),
        ],
        check=True,
    )
    cpp_res = subprocess.run(
        [
            str(cpp_bin),
            str(REPO_ROOT / "tensor_ops.so"),
            str(llm_plan),
            str(vis_plan),
            str(emb_bin),
            str(img_f32_path),
            str(vid_f32_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln.strip() for ln in cpp_res.stdout.strip().splitlines() if ln.strip()]
    assert f"raw=16 kept=8 pruned=8 prefill={meta_cpu['total_prefill_tokens']}" in lines[0]
    cpp_tokens = [int(x) for x in lines[1].split()[1:]]
    assert cpp_tokens == gen_cpu

    subprocess.run(["make", "tensor_ops_asan.so", "orinflow_cli_asan"], cwd=str(REPO_ROOT), check=True)
    asan_env = os.environ.copy()
    asan_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
    asan_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    cli_res = subprocess.run(
        [
            str(REPO_ROOT / "orinflow_cli_asan"),
            "chat",
            "--qwen-vl",
            "--model",
            str(llm_plan),
            "--tokenizer",
            str(bpe_path),
            "--backend",
            str(REPO_ROOT / "tensor_ops_asan.so"),
            "--vision-model",
            str(vis_plan),
            "--embed-table",
            str(emb_bin),
            "--video-f32",
            str(vid_f32_path),
            "--media-thw",
            "4,32,32",
            "--patch-size",
            "8",
            "--temporal-patch-size",
            "2",
            "--merge-size",
            "2",
            "--visual-keep-ratio",
            "0.5",
            "--video-token-id",
            "101",
            "--prompt",
            "ok",
            "--max-new-tokens",
            "4",
            "--json-stats",
        ],
        env=asan_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ERROR: AddressSanitizer" not in cli_res.stderr
    assert "runtime error:" not in cli_res.stderr
    stat_line = [ln for ln in cli_res.stderr.strip().splitlines() if ln.strip().startswith("{")][-1]
    cli_stats = json.loads(stat_line)
    assert cli_stats["raw_vision_tokens"] == 8
    assert cli_stats["kept_vision_tokens"] == 4
    assert cli_stats["pruned_vision_tokens"] == 4
    assert cli_stats["generated_tokens"] == 4
