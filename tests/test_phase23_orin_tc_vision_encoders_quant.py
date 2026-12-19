from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest

import nn
import orinflow as of
from nn import Graph, Tensor
from nn.dinov3_sam2 import (
    DinoV3FeatureSession,
    Sam2VideoSession,
    export_dinov3_to_otplan,
    export_sam2_pipeline_to_otplan_bundle,
)
from nn.otplan import OTPlanSession, export_graph_to_otplan
from nn.qwen_vl_hybrid_mtp import (
    QwenVLHybridMTPSession,
    build_synthetic_qwen3_8_vl_hybrid_checkpoint,
    export_qwen_vl_hybrid_mtp_bundle,
)
from nn.qwen_vl_tower import QwenVLMediaProcessor, export_qwen_vl_vision_tower_to_otplan
from nn.vision_quant_tc import (
    VisionLinearTC,
    calibrate_vision_awq_scales,
    pack_vision_int4_weights,
)
from orinflow.benchmark import _compute_sqnr_db
from orinflow.vision_benchmark import (
    _build_dinov3_outlier_weights,
    _build_qwen_vl_outlier_weights,
    _build_sam2_outlier_weights,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


def _clean_compiler_env() -> dict:
    env = dict(os.environ)
    for k in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS", "TENSOR_OPS_LIB", "BASH_ENV"):
        env.pop(k, None)
    return env


@pytest.fixture(scope="module")
def _phase23_isolated_cuda_sim(tmp_path_factory):
    build_dir = tmp_path_factory.mktemp("phase23_cuda_sim")
    so_out = build_dir / "tensor_ops_cuda_p23_sim.so"
    subprocess.run(
        [
            "/bin/bash",
            "--norc",
            str(REPO_ROOT / "tools/commands/build_cuda_runtime.sh"),
            "--simulate-host",
            "--force",
            "--output",
            str(so_out),
        ],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
    )
    of.load_cuda_backend(str(so_out), force_reload=True)
    yield so_out
    of.unload_cuda_backend()


def test_vision_linear_tc_fp16_bf16_int4_awq_hadamard_and_irregular_shapes(
    tmp_path: Path, _phase23_isolated_cuda_sim: Path
):
    rng = np.random.default_rng(20261223)
    M, K, N = 69, 192, 77
    ln_scale = np.ones((K,), dtype=np.float32)
    ln_scale[[0, 33, 65, 97, 129, 161]] = 15.0
    x = (rng.standard_normal((1, M, K)).astype(np.float32)) * ln_scale[None, None, :]
    w_kn = (rng.standard_normal((K, N)) * 0.03).astype(np.float32)
    w_kn[[7, 41, 79, 115, 151], :] *= 9.0
    w_nk = np.ascontiguousarray(w_kn.T)
    bias = (rng.standard_normal((N,)) * 0.05).astype(np.float32)

    raw_ref = x.reshape(M, K).astype(np.float64) @ w_kn.astype(np.float64) + bias.astype(np.float64)[None, :]
    ref_gelu = (0.5 * raw_ref * (1.0 + np.tanh(0.7978845608028654 * (raw_ref + 0.044715 * (raw_ref ** 3))))).reshape(1, M, N).astype(np.float32)

    op_f16 = VisionLinearTC(
        ["x", "w", "", "", "b"],
        ["y"],
        in_features=K,
        out_features=N,
        act_mode="gelu_tanh",
        tc_mode="fp16_tc",
    )
    g_f16 = Graph(
        [
            nn.Operators.Constant([], ["w"], value=w_nk.astype(np.float16), dtype="float16"),
            nn.Operators.Constant([], ["b"], value=bias, dtype="float32"),
            op_f16,
        ],
        input_name=["x"],
        output_name=["y"],
    )
    p_f16 = tmp_path / "lin_f16.otplan"
    export_graph_to_otplan(g_f16, p_f16, Tensor(1, 96, K))
    with OTPlanSession(p_f16, device="cpu") as scpu, OTPlanSession(p_f16, device="cuda") as scuda:
        y_cpu = scpu.run_dynamic(x).data
        y_cuda = scuda.run_dynamic(x).data
    assert y_cpu.shape == (1, M, N)
    assert np.allclose(y_cpu, y_cuda, atol=1e-4)
    assert _compute_sqnr_db(ref_gelu, y_cuda) > 55.0

    sqnrs: dict[str, float] = {}
    for m_name, use_awq, had_blk in [
        ("int4_plain", False, 0),
        ("int4_awq", True, 0),
        ("int4_hadamard", False, 64),
        ("int4_awq_hadamard", True, 64),
    ]:
        awq_s = None
        if use_awq:
            awq_s, _ = calibrate_vision_awq_scales(w_nk, act_samples=x.reshape(M, K), group_size=32, hadamard_block=had_blk)
        q4, sc16, inv_s, eff_h = pack_vision_int4_weights(w_nk, group_size=32, hadamard_block=had_blk, awq_scale=awq_s)
        c_ops = [
            nn.Operators.Constant([], ["wq4"], value=q4, dtype="uint8"),
            nn.Operators.Constant([], ["wsc"], value=sc16, dtype="float16"),
            nn.Operators.Constant([], ["b"], value=bias, dtype="float32"),
        ]
        pre_n = ""
        if inv_s is not None:
            c_ops.append(nn.Operators.Constant([], ["pre"], value=inv_s, dtype="float32"))
            pre_n = "pre"
        c_ops.append(
            VisionLinearTC(
                ["x", "wq4", "wsc", pre_n, "b"],
                ["y"],
                in_features=K,
                out_features=N,
                group_size=32,
                hadamard_block=eff_h if eff_h > 1 else 0,
                act_mode="gelu_tanh",
                tc_mode="fp16_tc",
            )
        )
        p_i4 = tmp_path / f"lin_{m_name}.otplan"
        export_graph_to_otplan(Graph(c_ops, input_name=["x"], output_name=["y"]), p_i4, Tensor(1, 96, K))
        of.cuda_vision_tc_reset_stats()
        with OTPlanSession(p_i4, device="cpu") as scpu, OTPlanSession(p_i4, device="cuda") as scuda:
            yc = scpu.run_dynamic(x).data
            yg = scuda.run_dynamic(x).data
        assert np.allclose(yc, yg, atol=2e-4)
        sqnrs[m_name] = _compute_sqnr_db(ref_gelu, yg)

    assert sqnrs["int4_awq"] > sqnrs["int4_plain"] + 4.5
    assert sqnrs["int4_hadamard"] > sqnrs["int4_plain"] + 4.5
    assert sqnrs["int4_awq_hadamard"] > max(sqnrs["int4_awq"], sqnrs["int4_hadamard"]) + 2.0
    assert sqnrs["int4_awq_hadamard"] > sqnrs["int4_plain"] + 9.0


def test_qwen_vl_3d_vision_tower_quant_tc_image_video_and_telemetry(
    tmp_path: Path, _phase23_isolated_cuda_sim: Path
):
    rng = np.random.default_rng(20261224)
    w_qvl = _build_qwen_vl_outlier_weights(
        depth=2,
        hidden_size=64,
        intermediate_size=192,
        out_hidden_size=128,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
        outlier_scale=12.0,
        seed=20261224,
    )
    proc = QwenVLMediaProcessor(patch_size=16, temporal_patch_size=2, spatial_merge_size=2)
    img_prep = proc.preprocess_image(rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8), target_hw=(128, 128))
    vid_prep = proc.preprocess_video(
        [rng.integers(0, 255, size=(96, 96, 3), dtype=np.uint8) for _ in range(4)],
        target_hw=(96, 96),
    )

    plans: dict[str, Path] = {}
    for m in ("fp32", "fp16_tc", "bf16_tc", "int4_plain", "int4_awq_hadamard"):
        pp = tmp_path / f"qvl_{m}.otplan"
        export_qwen_vl_vision_tower_to_otplan(
            pp,
            w_qvl,
            depth=2,
            hidden_size=64,
            num_heads=4,
            intermediate_size=192,
            out_hidden_size=128,
            max_temporal_frames=4,
            max_image_h=128,
            max_image_w=128,
            vision_quant_mode=m,
            vision_quant_group_size=32,
        )
        plans[m] = pp

    assert plans["fp32"].stat().st_size > plans["int4_awq_hadamard"].stat().st_size * 3.4

    outs_img: dict[str, np.ndarray] = {}
    outs_vid: dict[str, np.ndarray] = {}
    for m, pp in plans.items():
        of.cuda_vision_tc_reset_stats()
        with OTPlanSession(pp, device="cuda") as sess:
            if m == "int4_awq_hadamard":
                steps_i4 = sess.num_steps
            elif m == "fp32":
                steps_f32 = sess.num_steps
            outs_img[m] = np.asarray(sess.run_dynamic(img_prep["frames"], img_prep["vit_pos_ids"]).data, dtype=np.float32)
            outs_vid[m] = np.asarray(sess.run_dynamic(vid_prep["frames"], vid_prep["vit_pos_ids"]).data, dtype=np.float32)
        if m == "int4_awq_hadamard":
            tel = of.cuda_vision_tc_stats()
            assert tel["available"] is True
            assert tel["patch_tc_calls"] == 2
            assert tel["int4_linear_calls"] == 2 * (2 * 6 + 2)
            assert tel["awq_scaled_calls"] > 0
            assert tel["hadamard_rotated_rows"] > 0
            assert tel["fused_activation_calls"] == 2 * (2 + 1)
            assert tel["mma_16x16x16_tiles"] > 0
            assert tel["weight_dram_reduction_vs_fp32"] > 3.5

    assert steps_i4 < int(steps_f32 * 0.55)
    assert _compute_sqnr_db(outs_img["fp32"], outs_img["fp16_tc"]) > 55.0
    assert _compute_sqnr_db(outs_vid["fp32"], outs_vid["bf16_tc"]) > 40.0
    sq_pln = _compute_sqnr_db(outs_img["fp32"], outs_img["int4_plain"])
    sq_ah = _compute_sqnr_db(outs_img["fp32"], outs_img["int4_awq_hadamard"])
    assert sq_ah > sq_pln + 8.0
    assert _compute_sqnr_db(outs_vid["fp32"], outs_vid["int4_awq_hadamard"]) > _compute_sqnr_db(outs_vid["fp32"], outs_vid["int4_plain"]) + 7.0


def test_dinov3_standard_and_swiglu_quant_tc(tmp_path: Path, _phase23_isolated_cuda_sim: Path):
    rng = np.random.default_rng(20261225)
    raw_img = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    w_std = _build_dinov3_outlier_weights(
        depth=2,
        hidden_size=64,
        num_heads=4,
        intermediate_size=192,
        patch_size=16,
        num_registers=4,
        outlier_scale=12.0,
        seed=20261225,
    )
    res_map: dict[str, dict] = {}
    for m in ("fp32", "fp16_tc", "int4_plain", "int4_awq_hadamard"):
        pp = tmp_path / f"dino_{m}.otplan"
        export_dinov3_to_otplan(
            pp,
            w_std,
            depth=2,
            hidden_size=64,
            num_heads=4,
            intermediate_size=192,
            patch_size=16,
            num_register_tokens=4,
            max_image_h=128,
            max_image_w=128,
            vision_quant_mode=m,
            vision_quant_group_size=32,
        )
        ds = DinoV3FeatureSession(pp, patch_size=16, num_register_tokens=4, device="cuda")
        try:
            res_map[m] = ds.extract_features(raw_img, target_hw=(128, 128))
        finally:
            ds.session.close()

    assert _compute_sqnr_db(res_map["fp32"]["tokens"], res_map["fp16_tc"]["tokens"]) > 55.0
    sq_p = _compute_sqnr_db(res_map["fp32"]["tokens"], res_map["int4_plain"]["tokens"])
    sq_h = _compute_sqnr_db(res_map["fp32"]["tokens"], res_map["int4_awq_hadamard"]["tokens"])
    assert sq_h > sq_p + 8.0

    w_sw = dict(w_std)
    for li in range(2):
        p = f"blocks.{li}."
        w_sw[f"{p}mlp.gate.weight"] = (rng.standard_normal((64, 128)) * 0.04).astype(np.float32)
        w_sw[f"{p}mlp.up.weight"] = (rng.standard_normal((64, 128)) * 0.04).astype(np.float32)
        w_sw[f"{p}mlp.down.weight"] = (rng.standard_normal((128, 64)) * 0.04).astype(np.float32)
    p_sw_ref = tmp_path / "dino_sw_fp32.otplan"
    p_sw_i4 = tmp_path / "dino_sw_i4.otplan"
    export_dinov3_to_otplan(p_sw_ref, w_sw, depth=2, hidden_size=64, num_heads=4, intermediate_size=128, use_gated_mlp=True, max_image_h=128, max_image_w=128, vision_quant_mode="fp32")
    export_dinov3_to_otplan(p_sw_i4, w_sw, depth=2, hidden_size=64, num_heads=4, intermediate_size=128, use_gated_mlp=True, max_image_h=128, max_image_w=128, vision_quant_mode="int4_awq_hadamard")
    d0 = DinoV3FeatureSession(p_sw_ref, device="cuda")
    d1 = DinoV3FeatureSession(p_sw_i4, device="cuda")
    try:
        t0 = d0.extract_features(raw_img, target_hw=(128, 128))["tokens"]
        t1 = d1.extract_features(raw_img, target_hw=(128, 128))["tokens"]
    finally:
        d0.session.close()
        d1.session.close()
    assert _compute_sqnr_db(t0, t1) > 22.0


def test_sam2_streaming_video_pipeline_quant_tc_and_mask_iou(
    tmp_path: Path, _phase23_isolated_cuda_sim: Path
):
    rng = np.random.default_rng(20261226)
    w_sam = _build_sam2_outlier_weights(
        image_size=64,
        patch_size=8,
        hidden_dim=64,
        encoder_depth=2,
        mem_attn_depth=2,
        decoder_depth=2,
        num_masks=3,
        upscale_factor=4,
        hyper_dim=16,
        max_tpos=8,
        outlier_scale=12.0,
        seed=20261226,
    )
    fr0 = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    fr1 = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    pts = [(32.0, 32.0, 1)]

    frames_out: dict[str, tuple[dict, dict]] = {}
    for m in ("fp32", "fp16_tc", "int4_plain", "int4_awq_hadamard"):
        bdir = tmp_path / f"sam2_{m}"
        export_sam2_pipeline_to_otplan_bundle(
            bdir,
            w_sam,
            image_size=64,
            patch_size=8,
            hidden_dim=64,
            num_heads=4,
            encoder_depth=2,
            mem_attn_depth=2,
            decoder_depth=2,
            vision_quant_mode=m,
            vision_quant_group_size=32,
        )
        of.cuda_vision_tc_reset_stats()
        ss = Sam2VideoSession(bdir, device="cuda")
        try:
            r0 = ss.step_frame(fr0, frame_idx=0, points=pts)
            r1 = ss.step_frame(fr1, frame_idx=1)
            frames_out[m] = (r0, r1)
        finally:
            ss.vision_encoder.close()
            ss.memory_attention.close()
            ss.mask_decoder.close()
            ss.memory_encoder.close()
        if m == "int4_awq_hadamard":
            tel = of.cuda_vision_tc_stats()
            assert tel["weight_dram_reduction_vs_fp32"] > 4.5

    ref0, ref1 = frames_out["fp32"]
    assert _compute_sqnr_db(ref0["low_res_masks"], frames_out["fp16_tc"][0]["low_res_masks"]) > 50.0
    sq0_p = _compute_sqnr_db(ref0["low_res_masks"], frames_out["int4_plain"][0]["low_res_masks"])
    sq0_h = _compute_sqnr_db(ref0["low_res_masks"], frames_out["int4_awq_hadamard"][0]["low_res_masks"])
    sq1_p = _compute_sqnr_db(ref1["low_res_masks"], frames_out["int4_plain"][1]["low_res_masks"])
    sq1_h = _compute_sqnr_db(ref1["low_res_masks"], frames_out["int4_awq_hadamard"][1]["low_res_masks"])
    assert sq0_h > sq0_p + 7.0
    assert sq1_h > sq1_p + 6.0


def test_end_to_end_qwen_vl_hybrid_mtp_and_c99_cpp20_sdk_with_quant_vision_tower(
    tmp_path: Path, _phase23_isolated_cuda_sim: Path
):
    ckpt_dir = tmp_path / "qwen_vl_hybrid_ckpt"
    build_synthetic_qwen3_8_vl_hybrid_checkpoint(
        ckpt_dir,
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        vit_depth=2,
        vit_hidden_size=64,
        vit_num_heads=4,
        vit_intermediate_size=128,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
        mtp_mode="aligned",
    )
    bdir = tmp_path / "qwen_vl_hybrid_p23_bundle"
    manifest = export_qwen_vl_hybrid_mtp_bundle(
        ckpt_dir,
        bdir,
        bits=4,
        block_size=32,
        max_seq_len=96,
        max_temporal_frames=4,
        max_image_h=64,
        max_image_w=64,
        visual_keep_ratio=0.5,
        vision_quant_mode="int4_awq_hadamard",
        vision_quant_group_size=32,
    )
    assert manifest["vision_quant_mode"] == "int4_awq_hadamard"

    dino_p = tmp_path / "dino_p23_pool.otplan"
    w_dino = _build_dinov3_outlier_weights(
        depth=2,
        hidden_size=64,
        num_heads=4,
        intermediate_size=192,
        patch_size=16,
        num_registers=4,
        outlier_scale=12.0,
        seed=20261228,
    )
    export_dinov3_to_otplan(
        dino_p,
        w_dino,
        depth=2,
        hidden_size=64,
        num_heads=4,
        intermediate_size=192,
        patch_size=16,
        num_register_tokens=4,
        max_image_h=64,
        max_image_w=64,
        vision_quant_mode="int4_awq_hadamard",
    )

    rng = np.random.default_rng(20261227)
    img_tchw = rng.uniform(0.0, 1.0, size=(1, 3, 64, 64)).astype(np.float32)
    prompt = [10, 248053, manifest["image_token_id"], 248054, 12, 13]

    use_san = ("libasan" in os.environ.get("LD_PRELOAD", "")) or (
        os.environ.get("ORINFLOW_SANITIZE", "0") == "1"
    )
    py_dev = "cpu" if use_san else "cuda"

    of.cuda_vision_tc_reset_stats()
    with QwenVLHybridMTPSession(bdir, device=py_dev, auto_hibernate_vision=True) as sess:
        mtp_ids, _ = sess.generate(
            prompt, images=[img_tchw[0]], target_hw=(64, 64), max_new_tokens=6, use_mtp=True, spec_k=2
        )
        ar_ids, _ = sess.generate(
            prompt, images=[img_tchw[0]], target_hw=(64, 64), max_new_tokens=6, use_mtp=False
        )
    assert mtp_ids == ar_ids
    if not use_san:
        vtel = of.cuda_vision_tc_stats()
        assert vtel["int4_linear_calls"] > 0
        assert vtel["patch_tc_calls"] >= 2

    img_bin = tmp_path / "img_chw.bin"
    img_bin.write_bytes(np.ascontiguousarray(img_tchw, dtype=np.float32).tobytes())

    backend_so = (REPO_ROOT / "tensor_ops_asan.so") if use_san else _phase23_isolated_cuda_sim

    cpp_src = tmp_path / "test_p23_sdk.cpp"
    cpp_bin = tmp_path / "test_p23_sdk_bin"
    cpp_src.write_text(
        r"""
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <vector>
#include "orinflow/orinflow.h"
#include "orinflow/orinflow.hpp"

int main(int argc, char** argv) {
    assert(argc == 6);
    std::string so_path = argv[1];
    std::string bnd = argv[2];
    std::string dino_p = argv[3];
    std::string img_bin_path = argv[4];
    int check_cuda_tel = std::stoi(argv[5]);

    of_runtime_t rt{};
    assert(of_runtime_open(&rt, so_path.c_str()) == OF_OK);
    of_runtime_vision_tc_reset_stats(&rt);
    if (check_cuda_tel) {
        assert(of_runtime_vision_tc_set_policy(&rt, OF_VISION_TC_MODE_FP16_TC, 1) == OF_OK);
    }

    std::vector<float> img_chw(3 * 64 * 64, 0.0f);
    {
        std::ifstream ifs(img_bin_path, std::ios::binary);
        ifs.read(reinterpret_cast<char*>(img_chw.data()), static_cast<std::streamsize>(img_chw.size() * sizeof(float)));
    }

    orinflow::QwenVLHybridMTPConfig qcfg{};
    qcfg.visual_keep_ratio = 0.5f;
    qcfg.spec_k = 2;
    qcfg.auto_hibernate_vision = true;

    orinflow::ModelPool pool(orinflow::ModelPoolConfig{
        .uma_budget_bytes = 0,
        .strict_exclusive = true,
        .eviction_mode = orinflow::EvictionMode::ParkMmap
    });
    pool.register_qwen_vl_hybrid_mtp(
        "qwen_vl_p23",
        bnd + "/model.otplan",
        bnd + "/vision.otplan",
        bnd + "/embed_tokens.bin",
        bnd + "/mtp.otplan",
        so_path,
        qcfg
    );
    pool.register_dinov3("dinov3_p23", dino_p, so_path, orinflow::DinoV3Config{.patch_size = 16, .num_register_tokens = 4});

    std::vector<int32_t> prompt = {10, 248053, 248056, 248054, 12, 13};
    orinflow::QwenVLMediaInput mi{std::span<const float>(img_chw), 1, 3, 64, 64, false, true, 64, 64};
    std::vector<orinflow::QwenVLMediaInput> medias = {mi};

    std::vector<int32_t> ids;
    {
        auto lease = pool.acquire_exclusive<orinflow::QwenVLHybridMTPEngine>("qwen_vl_p23");
        orinflow::QwenVLHybridMTPStats st{};
        ids = lease->generate(
            prompt, medias, 6,
            orinflow::SamplingParams{.top_k = 1, .temperature = 0.0f},
            &st, true
        );
        assert(ids.size() == 6);
        assert(st.vision_hibernated);
    }
    {
        auto dlease = pool.acquire_exclusive<orinflow::DinoV3Engine>("dinov3_p23");
        assert(dlease.was_hot_swapped());
        auto feats = dlease->extract(std::span<const float>(img_chw), 64, 64, true, 64, 64);
        assert(feats.grid_h == 4 && feats.grid_w == 4);
    }

    if (check_cuda_tel) {
        of_vision_tc_stats_t cst{};
        assert(of_runtime_vision_tc_get_stats(&rt, &cst) == OF_OK);
        assert(cst.linear_tc_calls > 0);
        assert(cst.int4_linear_calls > 0);
        assert(cst.mma_16x16x16_tiles > 0);
        assert(cst.weight_bytes_fp32_baseline > cst.weight_bytes_actual_read * 3ULL);
        of_runtime_vision_tc_set_policy(&rt, OF_VISION_TC_MODE_AUTO, 1);

        orinflow::Session vsess(dino_p, so_path);
        orinflow::VisionTcTelemetryStats cpp_vst = vsess.vision_tc_stats();
        assert(cpp_vst.available);
        assert(cpp_vst.weight_dram_reduction_vs_fp32() > 3.0);
    }
    of_runtime_close(&rt);

    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << ids[i];
    }
    std::cout << std::endl;
    return 0;
}
""",
        encoding="utf-8",
    )
    cxx_cmd = [
        "g++",
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{REPO_ROOT / 'include'}",
        f"-I{REPO_ROOT / 'c_runtime'}",
        str(cpp_src),
        "-o",
        str(cpp_bin),
        "-ldl",
        "-lpthread",
        "-lm",
    ]
    if use_san:
        cxx_cmd[2:2] = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
    subprocess.run(cxx_cmd, cwd=str(REPO_ROOT), env=_clean_compiler_env(), check=True)

    run_env = _clean_compiler_env()
    if use_san:
        run_env["ASAN_OPTIONS"] = "detect_leaks=0"
    out_str = subprocess.check_output(
        [
            str(cpp_bin),
            str(backend_so),
            str(bdir),
            str(dino_p),
            str(img_bin),
            "0" if use_san else "1",
        ],
        cwd=str(REPO_ROOT),
        env=run_env,
        text=True,
    ).strip()
    cpp_ids = [int(v) for v in out_str.split(",")]
    assert cpp_ids == mtp_ids


def test_vision_encoders_quant_tc_benchmark_api_and_cli(
    tmp_path: Path, _phase23_isolated_cuda_sim: Path
):
    rep = of.benchmark_vision_encoders_quant_tc(
        encoders=("qwen_vl_3d", "dinov3", "sam2"),
        modes=("fp32", "fp16_tc", "int4_plain", "int4_awq_hadamard"),
        quant_group_size=32,
        qwen_image_hw=(128, 128),
        qwen_video_frames=2,
        qwen_hidden_size=64,
        qwen_depth=2,
        dinov3_image_hw=(128, 128),
        dinov3_hidden_size=64,
        dinov3_depth=2,
        sam2_image_size=64,
        sam2_hidden_dim=64,
        sam2_depth=2,
        outlier_scale=12.0,
        orin_profile="agx_orin_64gb",
        device="cuda",
        warmup=0,
        repeat=1,
    )
    rmap = {(r["encoder"], r["mode"]): r for r in rep["vision_encoder_results"]}
    for enc in ("qwen_vl_3d", "dinov3", "sam2"):
        r_f16 = rmap[(enc, "fp16_tc")]
        r_pln = rmap[(enc, "int4_plain")]
        r_ah = rmap[(enc, "int4_awq_hadamard")]
        assert r_f16["sqnr_db"] > 50.0
        assert r_ah["sqnr_db"] > r_pln["sqnr_db"] + 6.0
        assert r_ah["weight_dram_reduction_vs_fp32"] > 3.5
        assert r_ah["orin_roofline_speedup_vs_fp32"] > 5.0

    out_json = tmp_path / "p23_vision_cli.json"
    subprocess.run(
        [
            "python3",
            str(REPO_ROOT / "tools/vision_quant_tc_bench.py"),
            "--encoders",
            "qwen_vl_3d,dinov3",
            "--modes",
            "fp32,int4_awq_hadamard",
            "--qwen-hw",
            "128,128",
            "--qwen-hidden",
            "64",
            "--qwen-depth",
            "2",
            "--dinov3-hw",
            "128,128",
            "--dinov3-hidden",
            "64",
            "--dinov3-depth",
            "2",
            "--orin-profile",
            "orin_nx_16gb",
            "--device",
            "cpu",
            "--warmup",
            "0",
            "--repeat",
            "1",
            "--json",
            str(out_json),
        ],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
    )
    cli_rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_rep["orin_hardware_profile"]["tensor_cores"] == 32
    assert len(cli_rep["vision_encoder_results"]) == 4
