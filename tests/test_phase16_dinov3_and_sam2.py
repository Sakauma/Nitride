from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest

import nn
import orinflow
from nn import Tensor, save_safetensors_file
from nn.dinov3_sam2 import (
    DinoV3FeatureSession,
    Sam2VideoSession,
    build_dinov3_inv_freq,
    convert_hf_dinov3_to_otplan,
    export_sam2_pipeline_to_otplan_bundle,
)
from nn.vlm_ops import DinoV3AxialRoPE


REPO_ROOT = Path(__file__).resolve().parent.parent


def _clean_compiler_env() -> dict:
    env = dict(os.environ)
    for k in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS", "TENSOR_OPS_LIB"):
        env.pop(k, None)
    return env


@pytest.fixture(scope="module", autouse=True)
def _phase16_isolated_cuda_sim(tmp_path_factory):
    so_dir = tmp_path_factory.mktemp("p16_cuda_sim")
    so_path = so_dir / "tensor_ops_cuda_p16.so"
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
    try:
        yield so_path
    finally:
        nn.set_default_device("cpu")
        nn.unload_cuda_backend()
        if prev_env is None:
            os.environ.pop("TENSOR_OPS_CUDA_LIB", None)
        else:
            os.environ["TENSOR_OPS_CUDA_LIB"] = prev_env


def _build_synthetic_hf_dinov3_dir(
    ckpt_dir: Path,
    *,
    hidden: int = 48,
    heads: int = 3,
    inter: int = 96,
    depth: int = 2,
    patch_size: int = 8,
    num_regs: int = 4,
    seed: int = 20261216,
) -> dict:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cfg = {
        "architectures": ["DINOv3ViTModel"],
        "model_type": "dinov3_vit",
        "hidden_size": hidden,
        "num_attention_heads": heads,
        "intermediate_size": inter,
        "num_hidden_layers": depth,
        "patch_size": patch_size,
        "num_register_tokens": num_regs,
        "rope_theta": 100.0,
        "use_gated_mlp": True,
        "layer_norm_eps": 1e-6,
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    tensors: dict[str, np.ndarray] = {
        "embeddings.patch_embeddings.weight": (rng.standard_normal((hidden, 3, patch_size, patch_size)) * 0.08).astype(np.float32),
        "embeddings.patch_embeddings.bias": (rng.standard_normal((hidden,)) * 0.02).astype(np.float32),
        "embeddings.cls_token": (rng.standard_normal((1, 1, hidden)) * 0.05).astype(np.float32),
        "embeddings.register_tokens": (rng.standard_normal((1, num_regs, hidden)) * 0.05).astype(np.float32),
        "norm.weight": np.ones((hidden,), dtype=np.float32),
        "norm.bias": np.zeros((hidden,), dtype=np.float32),
    }
    for i in range(depth):
        lp = f"encoder.layer.{i}."
        tensors[f"{lp}norm1.weight"] = np.ones((hidden,), dtype=np.float32)
        tensors[f"{lp}norm1.bias"] = np.zeros((hidden,), dtype=np.float32)
        tensors[f"{lp}attention.qkv.weight"] = (rng.standard_normal((3 * hidden, hidden)) * 0.08).astype(np.float32)
        tensors[f"{lp}attention.qkv.bias"] = (rng.standard_normal((3 * hidden,)) * 0.01).astype(np.float32)
        tensors[f"{lp}attention.o_proj.weight"] = (rng.standard_normal((hidden, hidden)) * 0.08).astype(np.float32)
        tensors[f"{lp}attention.o_proj.bias"] = (rng.standard_normal((hidden,)) * 0.01).astype(np.float32)
        tensors[f"{lp}layer_scale1.lambda1"] = np.full((hidden,), 0.85, dtype=np.float32)
        tensors[f"{lp}norm2.weight"] = np.ones((hidden,), dtype=np.float32)
        tensors[f"{lp}norm2.bias"] = np.zeros((hidden,), dtype=np.float32)
        tensors[f"{lp}mlp.gate_proj.weight"] = (rng.standard_normal((inter, hidden)) * 0.08).astype(np.float32)
        tensors[f"{lp}mlp.up_proj.weight"] = (rng.standard_normal((inter, hidden)) * 0.08).astype(np.float32)
        tensors[f"{lp}mlp.down_proj.weight"] = (rng.standard_normal((hidden, inter)) * 0.08).astype(np.float32)
        tensors[f"{lp}layer_scale2.lambda1"] = np.full((hidden,), 0.85, dtype=np.float32)

    save_safetensors_file(ckpt_dir / "model.safetensors", tensors)
    return cfg


def _build_synthetic_sam2_weights(
    *,
    image_size: int = 64,
    patch_size: int = 8,
    hidden_dim: int = 64,
    encoder_depth: int = 2,
    mem_attn_depth: int = 2,
    decoder_depth: int = 2,
    num_masks: int = 3,
    upscale_factor: int = 4,
    hyper_dim: int = 16,
    max_tpos: int = 8,
    seed: int = 20261217,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    gh = image_size // patch_size
    s_feat = gh * gh
    c = hidden_dim
    inter = c * 2
    w: dict[str, np.ndarray] = {
        "vision.patch_weight": (rng.standard_normal((c, 3, patch_size, patch_size)) * 0.08).astype(np.float32),
        "vision.patch_bias": (rng.standard_normal((c,)) * 0.02).astype(np.float32),
        "vision.pos_embed": (rng.standard_normal((1, s_feat, c)) * 0.04).astype(np.float32),
        "vision.norm.weight": np.ones((c,), dtype=np.float32),
        "vision.norm.bias": np.zeros((c,), dtype=np.float32),
    }
    for i in range(encoder_depth):
        p = f"vision.blocks.{i}."
        w[f"{p}norm1.weight"] = np.ones((c,), dtype=np.float32)
        w[f"{p}norm1.bias"] = np.zeros((c,), dtype=np.float32)
        for k in ("wq", "wk", "wv", "wo"):
            w[f"{p}{k}"] = (rng.standard_normal((c, c)) * 0.08).astype(np.float32)
        w[f"{p}norm2.weight"] = np.ones((c,), dtype=np.float32)
        w[f"{p}norm2.bias"] = np.zeros((c,), dtype=np.float32)
        w[f"{p}fc1"] = (rng.standard_normal((c, inter)) * 0.08).astype(np.float32)
        w[f"{p}fc2"] = (rng.standard_normal((inter, c)) * 0.08).astype(np.float32)

    for i in range(mem_attn_depth):
        p = f"mem_attn.layers.{i}."
        for nk in ("norm1", "norm2", "norm_kv", "norm3"):
            w[f"{p}{nk}.weight"] = np.ones((c,), dtype=np.float32)
            w[f"{p}{nk}.bias"] = np.zeros((c,), dtype=np.float32)
        for ak in ("self_wq", "self_wk", "self_wv", "self_wo", "cross_wq", "cross_wk", "cross_wv", "cross_wo"):
            w[f"{p}{ak}"] = (rng.standard_normal((c, c)) * 0.08).astype(np.float32)
        w[f"{p}fc1"] = (rng.standard_normal((c, inter)) * 0.08).astype(np.float32)
        w[f"{p}fc2"] = (rng.standard_normal((inter, c)) * 0.08).astype(np.float32)
    w["mem_attn.norm.weight"] = np.ones((c,), dtype=np.float32)
    w["mem_attn.norm.bias"] = np.zeros((c,), dtype=np.float32)

    w["decoder.output_tokens"] = (rng.standard_normal((2 + num_masks, c)) * 0.06).astype(np.float32)
    w["decoder.image_pe"] = (rng.standard_normal((1, s_feat, c)) * 0.04).astype(np.float32)
    for i in range(decoder_depth):
        p = f"decoder.layers.{i}."
        for nk in ("tnorm1", "tnorm2", "tnorm3", "inorm"):
            w[f"{p}{nk}.weight"] = np.ones((c,), dtype=np.float32)
            w[f"{p}{nk}.bias"] = np.zeros((c,), dtype=np.float32)
        for ak in (
            "self_wq", "self_wk", "self_wv", "self_wo",
            "t2i_wq", "t2i_wk", "t2i_wv", "t2i_wo",
            "i2t_wq", "i2t_wk", "i2t_wv", "i2t_wo",
        ):
            w[f"{p}{ak}"] = (rng.standard_normal((c, c)) * 0.08).astype(np.float32)
        w[f"{p}fc1"] = (rng.standard_normal((c, inter)) * 0.08).astype(np.float32)
        w[f"{p}fc2"] = (rng.standard_normal((inter, c)) * 0.08).astype(np.float32)
    w["decoder.final_norm.weight"] = np.ones((c,), dtype=np.float32)
    w["decoder.final_norm.bias"] = np.zeros((c,), dtype=np.float32)
    w["decoder.iou_head.w1"] = (rng.standard_normal((c, c)) * 0.08).astype(np.float32)
    w["decoder.iou_head.w2"] = (rng.standard_normal((c, num_masks)) * 0.08).astype(np.float32)
    w["decoder.iou_head.b2"] = np.array([0.2, 0.7, 0.4][:num_masks], dtype=np.float32)
    w["decoder.obj_score_head.w"] = (rng.standard_normal((c, 1)) * 0.08).astype(np.float32)
    w["decoder.obj_score_head.b"] = np.array([1.25], dtype=np.float32)
    w["decoder.obj_ptr_proj.w"] = (rng.standard_normal((c, c)) * 0.08).astype(np.float32)
    w["decoder.obj_ptr_proj.b"] = np.zeros((c,), dtype=np.float32)
    for m in range(num_masks):
        w[f"decoder.hyper.{m}.w1"] = (rng.standard_normal((c, c)) * 0.08).astype(np.float32)
        w[f"decoder.hyper.{m}.w2"] = (rng.standard_normal((c, hyper_dim)) * 0.1).astype(np.float32)
        w[f"decoder.hyper.{m}.b2"] = (rng.standard_normal((hyper_dim,)) * 0.02).astype(np.float32)
    up_cols = upscale_factor * upscale_factor * hyper_dim
    w["decoder.upscale.weight"] = (rng.standard_normal((c, up_cols)) * 0.1).astype(np.float32)
    w["decoder.upscale.bias"] = (rng.standard_normal((up_cols,)) * 0.05).astype(np.float32)

    w["mem_enc.mask_down_weight"] = (rng.standard_normal((c, 1, upscale_factor, upscale_factor)) * 0.08).astype(np.float32)
    w["mem_enc.mask_down_bias"] = np.zeros((c,), dtype=np.float32)
    w["mem_enc.norm1.weight"] = np.ones((c,), dtype=np.float32)
    w["mem_enc.norm1.bias"] = np.zeros((c,), dtype=np.float32)
    w["mem_enc.fc1"] = (rng.standard_normal((c, inter)) * 0.08).astype(np.float32)
    w["mem_enc.fc2"] = (rng.standard_normal((inter, c)) * 0.08).astype(np.float32)
    w["mem_enc.norm2.weight"] = np.ones((c,), dtype=np.float32)
    w["mem_enc.norm2.bias"] = np.zeros((c,), dtype=np.float32)
    w["mem_enc.out_proj.w"] = (rng.standard_normal((c, c)) * 0.08).astype(np.float32)
    w["mem_enc.out_proj.b"] = np.zeros((c,), dtype=np.float32)

    w["aux.no_mem_embed"] = (rng.standard_normal((c,)) * 0.05).astype(np.float32)
    w["aux.tpos_enc"] = (rng.standard_normal((max_tpos, c)) * 0.05).astype(np.float32)
    w["aux.pe_matrix"] = (rng.standard_normal((2, c // 2)) * 0.5).astype(np.float32)
    w["aux.point_label_embeds"] = (rng.standard_normal((5, c)) * 0.08).astype(np.float32)
    return w


def test_dinov3_2d_axial_rope_register_invariance_and_dynamic_cpu_cuda_cpp20_parity(tmp_path: Path):
    rng = np.random.default_rng(1601)
    heads = 3
    head_dim = 16
    pfx = 5
    inv_f = build_dinov3_inv_freq(head_dim, rope_theta=100.0)
    x_in = rng.standard_normal((1, pfx + 8, heads * head_dim)).astype(np.float32)
    ref_wide = np.zeros((1, 3, 16, 32), dtype=np.float32)
    ref_tall = np.zeros((1, 3, 32, 16), dtype=np.float32)

    prev = nn.get_default_device()
    try:
        nn.set_default_device("cpu")
        op_c_w = DinoV3AxialRoPE(["x", "f", "img"], ["y"], num_heads=heads, prefix_len=pfx, patch_h=8, patch_w=8, interleaved=0)
        y_cpu_w = op_c_w.forward(
            Tensor(*x_in.shape, dtype="float32", data=x_in),
            Tensor(*inv_f.shape, dtype="float32", data=inv_f),
            Tensor(*ref_wide.shape, dtype="float32", data=ref_wide),
        )["tensor"].data
        y_cpu_t = op_c_w.forward(
            Tensor(*x_in.shape, dtype="float32", data=x_in),
            Tensor(*inv_f.shape, dtype="float32", data=inv_f),
            Tensor(*ref_tall.shape, dtype="float32", data=ref_tall),
        )["tensor"].data

        nn.set_default_device("cuda")
        op_g_w = DinoV3AxialRoPE(["x", "f", "img"], ["y"], num_heads=heads, prefix_len=pfx, patch_h=8, patch_w=8, interleaved=0)
        y_gpu_w = op_g_w.forward(
            Tensor(*x_in.shape, dtype="float32", data=x_in),
            Tensor(*inv_f.shape, dtype="float32", data=inv_f),
            Tensor(*ref_wide.shape, dtype="float32", data=ref_wide),
        )["tensor"].data
    finally:
        nn.set_default_device(prev)

    np.testing.assert_allclose(y_cpu_w, y_gpu_w, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(y_cpu_w[:, :pfx, :], x_in[:, :pfx, :])
    np.testing.assert_array_equal(y_cpu_t[:, :pfx, :], x_in[:, :pfx, :])
    assert float(np.max(np.abs(y_cpu_w[:, pfx:, :] - y_cpu_t[:, pfx:, :]))) > 1e-2

    hf_dir = tmp_path / "hf_dinov3"
    _build_synthetic_hf_dinov3_dir(hf_dir)
    dino_plan = tmp_path / "dinov3.otplan"
    meta = convert_hf_dinov3_to_otplan(hf_dir, dino_plan, max_image_h=64, max_image_w=64)
    assert meta["num_register_tokens"] == 4
    assert meta["prefix_len"] == 5

    dino_cpu = DinoV3FeatureSession(dino_plan, patch_size=8, num_register_tokens=4, device="cpu")
    dino_gpu = DinoV3FeatureSession(dino_plan, patch_size=8, num_register_tokens=4, device="cuda")

    img_30x62 = rng.uniform(0.0, 1.0, size=(3, 30, 62)).astype(np.float32)
    f_cpu_w = dino_cpu.extract_features(img_30x62)
    f_gpu_w = dino_gpu.extract_features(img_30x62)
    assert f_cpu_w["grid_hw"] == (4, 8)
    assert f_cpu_w["cls_token"].shape == (1, 48)
    assert f_cpu_w["register_tokens"].shape == (1, 4, 48)
    assert f_cpu_w["patch_tokens"].shape == (1, 32, 48)
    assert f_cpu_w["feature_map"].shape == (1, 48, 4, 8)
    np.testing.assert_allclose(f_cpu_w["tokens"], f_gpu_w["tokens"], rtol=1e-4, atol=1e-4)

    img_62x30 = np.transpose(img_30x62, (0, 2, 1)).copy()
    f_cpu_t = dino_cpu.extract_features(img_62x30)
    f_gpu_t = dino_gpu.extract_features(img_62x30)
    assert f_cpu_t["grid_hw"] == (8, 4)
    assert f_cpu_t["feature_map"].shape == (1, 48, 8, 4)
    np.testing.assert_allclose(f_cpu_t["tokens"], f_gpu_t["tokens"], rtol=1e-4, atol=1e-4)

    sim_py = DinoV3FeatureSession.patch_cosine_similarity_map(f_cpu_w["patch_tokens"], (1, 2), (4, 8))
    assert sim_py.shape == (4, 8)
    assert math.isclose(float(sim_py[1, 2]), 1.0, rel_tol=1e-4, abs_tol=1e-4)

    img_f32_path = tmp_path / "dino_in.f32"
    img_f32_path.write_bytes(img_30x62.tobytes())
    out_patch_f32 = tmp_path / "cpp_dino_patches.f32"

    cpp_src = tmp_path / "test_cpp20_dinov3.cpp"
    cpp_bin = tmp_path / "test_cpp20_dinov3"
    cpp_src.write_text(
        "\n".join(
            [
                "#include <cmath>",
                "#include <cstdio>",
                "#include <fstream>",
                "#include <span>",
                "#include <vector>",
                "#include <orinflow/orinflow.hpp>",
                "int main(int argc, char** argv) {",
                "    if (argc < 5) return 2;",
                "    std::ifstream ifs(argv[3], std::ios::binary | std::ios::ate);",
                "    size_t nb = static_cast<size_t>(ifs.tellg());",
                "    ifs.seekg(0);",
                "    std::vector<float> img(nb / sizeof(float));",
                "    ifs.read(reinterpret_cast<char*>(img.data()), static_cast<std::streamsize>(nb));",
                "    orinflow::DinoV3Engine eng(argv[2], argv[1], orinflow::DinoV3Config{8, 4, 1024, false});",
                "    auto feat = eng.extract(std::span<const float>(img), 30, 62, true);",
                "    if (feat.grid_h != 4 || feat.grid_w != 8 || feat.num_register_tokens != 4) return 3;",
                "    auto sim = orinflow::DinoV3Engine::patch_cosine_similarity_map(",
                "        std::span<const float>(feat.patch_tokens), feat.grid_h, feat.grid_w, feat.hidden_size, 1, 2);",
                "    std::ofstream ofs(argv[4], std::ios::binary);",
                "    ofs.write(reinterpret_cast<const char*>(feat.cls_token.data()), static_cast<std::streamsize>(feat.cls_token.size() * sizeof(float)));",
                "    ofs.write(reinterpret_cast<const char*>(feat.register_tokens.data()), static_cast<std::streamsize>(feat.register_tokens.size() * sizeof(float)));",
                "    ofs.write(reinterpret_cast<const char*>(feat.patch_tokens.data()), static_cast<std::streamsize>(feat.patch_tokens.size() * sizeof(float)));",
                "    ofs.write(reinterpret_cast<const char*>(sim.data()), static_cast<std::streamsize>(sim.size() * sizeof(float)));",
                '    std::printf("CPP20_DINOV3_OK self_sim=%.6f\\n", sim[1 * 8 + 2]);',
                "    return 0;",
                "}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{REPO_ROOT / 'include'}", f"-I{REPO_ROOT / 'c_runtime'}",
            str(cpp_src), "-ldl", "-lpthread", "-o", str(cpp_bin),
        ],
        check=True,
    )
    subprocess.run(
        [str(cpp_bin), str(REPO_ROOT / "tensor_ops.so"), str(dino_plan), str(img_f32_path), str(out_patch_f32)],
        check=True,
    )
    cpp_blob = np.frombuffer(out_patch_f32.read_bytes(), dtype=np.float32)
    cpp_toks = cpp_blob[: (1 + 4 + 32) * 48].reshape(1, 37, 48)
    cpp_sim = cpp_blob[(1 + 4 + 32) * 48 :].reshape(4, 8)
    np.testing.assert_allclose(cpp_toks, f_cpu_w["tokens"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cpp_sim, sim_py, rtol=1e-4, atol=1e-4)

    asan_env = os.environ.copy()
    asan_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
    asan_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    cli_res = subprocess.run(
        [
            str(REPO_ROOT / "orinflow_cli_asan"),
            "vision", "dinov3",
            "--model", str(dino_plan),
            "--backend", str(REPO_ROOT / "tensor_ops_asan.so"),
            "--image-f32", str(img_f32_path),
            "--image-hw", "30,62",
            "--patch-size", "8",
            "--num-registers", "4",
            "--json",
        ],
        env=asan_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ERROR: AddressSanitizer" not in cli_res.stderr
    cli_j = json.loads(cli_res.stdout.strip())
    assert cli_j["grid_h"] == 4 and cli_j["grid_w"] == 8 and cli_j["num_register_tokens"] == 4


def test_sam2_streaming_memory_bank_cross_attention_cpu_cuda_and_cpp20_asan_parity(tmp_path: Path):
    bundle_dir = tmp_path / "sam2_bundle"
    w = _build_synthetic_sam2_weights()
    cfg = export_sam2_pipeline_to_otplan_bundle(
        bundle_dir,
        w,
        image_size=64,
        patch_size=8,
        hidden_dim=64,
        num_heads=4,
        encoder_depth=2,
        mem_attn_depth=2,
        decoder_depth=2,
        num_masks=3,
        upscale_factor=4,
        hyper_dim=16,
        max_prompted_frames=2,
        max_recent_frames=2,
        max_obj_ptrs=4,
        max_prompts=8,
        max_tpos=8,
    )
    assert cfg["s_feat"] == 64
    assert cfg["mask_h"] == 32 and cfg["mask_w"] == 32

    sam_cpu = Sam2VideoSession(bundle_dir, device="cpu")
    sam_gpu = Sam2VideoSession(bundle_dir, device="cuda")

    rng = np.random.default_rng(1602)
    frames = [rng.uniform(0.0, 1.0, size=(3, 48, 48)).astype(np.float32) for _ in range(6)]

    cpu_results = []
    gpu_results = []
    for t in range(6):
        pts = [(22.0, 24.0, 1)] if t == 0 else ([(14.0, 18.0, 1)] if t == 4 else None)
        bxs = [(8.0, 10.0, 38.0, 40.0)] if t == 0 else None
        rc = sam_cpu.step_frame(frames[t], points=pts, boxes=bxs)
        rg = sam_gpu.step_frame(frames[t], points=pts, boxes=bxs)
        cpu_results.append(rc)
        gpu_results.append(rg)
        np.testing.assert_allclose(rc["iou_scores"], rg["iou_scores"], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(rc["mask_logits"], rg["mask_logits"], rtol=1e-4, atol=1e-4)
        assert math.isclose(rc["obj_score_logit"], rg["obj_score_logit"], rel_tol=1e-4, abs_tol=1e-4)
        assert rc["memory_kv_tokens"] == rg["memory_kv_tokens"]
        assert rc["stored_frames"] == rg["stored_frames"]
        assert rc["stored_obj_ptrs"] == rg["stored_obj_ptrs"]

    assert cpu_results[0]["memory_kv_tokens"] == 1
    assert cpu_results[0]["stored_frames"] == 1
    assert cpu_results[1]["memory_kv_tokens"] == 64 + 1
    assert cpu_results[2]["memory_kv_tokens"] == 2 * 64 + 2
    assert cpu_results[3]["memory_kv_tokens"] == 3 * 64 + 3
    assert cpu_results[3]["stored_frames"] == 3
    assert [fi for fi, _ in sam_cpu.memory_bank.prompted_memories] == [0, 4]
    assert len(sam_cpu.memory_bank.recent_memories) == 2
    assert cpu_results[5]["memory_kv_tokens"] == 4 * 64 + 4

    vid_blob = np.stack(frames, axis=0)
    vid_f32_path = tmp_path / "video_6x3x48x48.f32"
    vid_f32_path.write_bytes(vid_blob.tobytes())
    cpp_logits_path = tmp_path / "cpp_sam2_logits.f32"

    cpp_src = tmp_path / "test_cpp20_sam2.cpp"
    cpp_bin = tmp_path / "test_cpp20_sam2"
    cpp_src.write_text(
        "\n".join(
            [
                "#include <array>",
                "#include <cstdio>",
                "#include <fstream>",
                "#include <span>",
                "#include <vector>",
                "#include <orinflow/orinflow.hpp>",
                "int main(int argc, char** argv) {",
                "    if (argc < 5) return 2;",
                "    std::ifstream ifs(argv[3], std::ios::binary | std::ios::ate);",
                "    size_t nb = static_cast<size_t>(ifs.tellg());",
                "    ifs.seekg(0);",
                "    std::vector<float> vid(nb / sizeof(float));",
                "    ifs.read(reinterpret_cast<char*>(vid.data()), static_cast<std::streamsize>(nb));",
                "    orinflow::Sam2VideoEngine eng(argv[2], argv[1], false);",
                "    size_t fsz = 3ULL * 48ULL * 48ULL;",
                "    std::ofstream ofs(argv[4], std::ios::binary);",
                "    for (int t = 0; t < 6; ++t) {",
                "        std::span<const float> fspan(vid.data() + static_cast<size_t>(t) * fsz, fsz);",
                "        orinflow::Sam2FrameResult r;",
                "        if (t == 0) {",
                "            std::array<orinflow::Sam2PointPrompt, 1> pts = {{{22.0f, 24.0f, 1}}};",
                "            std::array<orinflow::Sam2BoxPrompt, 1> bxs = {{{8.0f, 10.0f, 38.0f, 40.0f}}};",
                "            r = eng.step_frame(fspan, 48, 48, pts, bxs, true);",
                "        } else if (t == 4) {",
                "            std::array<orinflow::Sam2PointPrompt, 1> pts = {{{14.0f, 18.0f, 1}}};",
                "            r = eng.step_frame(fspan, 48, 48, pts, {}, true);",
                "        } else {",
                "            r = eng.step_frame(fspan, 48, 48, {}, {}, true);",
                "        }",
                '        std::printf("F%d mem=%d stored=%d ptrs=%d sel=%d\\n",',
                "            t, r.memory_kv_tokens, r.stored_frames, r.stored_obj_ptrs, r.selected_mask_idx);",
                "        ofs.write(reinterpret_cast<const char*>(r.mask_logits.data()),",
                "                  static_cast<std::streamsize>(r.mask_logits.size() * sizeof(float)));",
                "    }",
                "    return 0;",
                "}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{REPO_ROOT / 'include'}", f"-I{REPO_ROOT / 'c_runtime'}",
            str(cpp_src), "-ldl", "-lpthread", "-o", str(cpp_bin),
        ],
        check=True,
    )
    cpp_run = subprocess.run(
        [str(cpp_bin), str(REPO_ROOT / "tensor_ops.so"), str(bundle_dir), str(vid_f32_path), str(cpp_logits_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    out_lines = [ln.strip() for ln in cpp_run.stdout.strip().splitlines() if ln.strip()]
    assert len(out_lines) == 6
    cpp_all_logits = np.frombuffer(cpp_logits_path.read_bytes(), dtype=np.float32).reshape(6, 48, 48)
    for t in range(6):
        rc = cpu_results[t]
        expect_line = f"F{t} mem={rc['memory_kv_tokens']} stored={rc['stored_frames']} ptrs={rc['stored_obj_ptrs']} sel={rc['selected_mask_idx']}"
        assert out_lines[t] == expect_line
        np.testing.assert_allclose(cpp_all_logits[t], rc["mask_logits"], rtol=1e-4, atol=1e-4)

    asan_env = os.environ.copy()
    asan_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
    asan_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    out_masks_u8 = tmp_path / "cli_masks.u8"
    cli_res = subprocess.run(
        [
            str(REPO_ROOT / "orinflow_cli_asan"),
            "vision", "sam2",
            "--bundle-dir", str(bundle_dir),
            "--backend", str(REPO_ROOT / "tensor_ops_asan.so"),
            "--video-f32", str(vid_f32_path),
            "--frames", "6,48,48",
            "--point", "22,24,1",
            "--box", "8,10,38,40",
            "--out-masks-u8", str(out_masks_u8),
            "--json",
        ],
        env=asan_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ERROR: AddressSanitizer" not in cli_res.stderr
    assert "runtime error:" not in cli_res.stderr
    cli_j = json.loads(cli_res.stdout.strip())
    assert cli_j["frames"] == 6
    assert cli_j["stored_frames"] == 3
    assert out_masks_u8.stat().st_size == 6 * 48 * 48
