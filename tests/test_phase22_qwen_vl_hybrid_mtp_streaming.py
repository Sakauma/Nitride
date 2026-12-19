from __future__ import annotations

import os
from pathlib import Path
import subprocess
import numpy as np
import pytest

import orinflow as of


REPO_ROOT = Path(__file__).resolve().parent.parent

def _clean_compiler_env() -> dict:
    env = dict(os.environ)
    for k in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS", "TENSOR_OPS_LIB", "BASH_ENV"):
        env.pop(k, None)
    return env


@pytest.fixture(scope="module", autouse=True)
def _phase22_isolated_cuda_sim(tmp_path_factory):
    so_dir = tmp_path_factory.mktemp("p22_cuda_sim")
    so_path = so_dir / "tensor_ops_cuda_p22.so"
    script = REPO_ROOT / "tools/commands/build_cuda_runtime.sh"
    subprocess.run(
        ["/bin/bash", "--norc", str(script), "--simulate-host", "--force", "--output", str(so_path)],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    of.load_cuda_backend(str(so_path), force_reload=True)
    yield so_path
    of.unload_cuda_backend()


def _make_media_pair(seed: int = 101) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    img = rng.uniform(0.0, 1.0, size=(64, 64, 3)).astype(np.float32)
    vid = rng.uniform(0.0, 1.0, size=(4, 3, 64, 64)).astype(np.float32)
    return img, vid


def test_bundle_export_3_to_1_hybrid_mrope_int4_nsa_and_mtp(tmp_path: Path):
    ckpt_dir = tmp_path / "ckpt_p22"
    bnd_dir = tmp_path / "bundle_p22"
    ckpt = of.build_synthetic_qwen3_8_vl_hybrid_checkpoint(
        ckpt_dir,
        num_hidden_layers=4,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        partial_rotary_factor=0.5,
        mrope_section=[3, 3, 2],
        mtp_mode="aligned",
    )
    assert ckpt["mrope_section"] == [3, 3, 2]

    manifest = of.export_qwen_vl_hybrid_mtp_bundle(
        ckpt_dir,
        bnd_dir,
        bits=4,
        max_seq_len=128,
        max_temporal_frames=4,
        max_image_h=64,
        max_image_w=64,
        kv_dtype="int4_hadamard",
        gdn_chunk_size=16,
        gdn_tc_mode="auto",
        attn_mode="nsa_int4_hadamard",
        nsa_block_size=16,
        nsa_top_k_blocks=1,
        nsa_init_blocks=1,
        nsa_window_tokens=16,
        nsa_tc_mode="fp16_tc",
        visual_keep_ratio=0.5,
    )

    for fname in ("vision.otplan", "model.otplan", "mtp.otplan", "embed_tokens.bin", "bundle_config.json"):
        assert (bnd_dir / fname).is_file()

    bb_meta = manifest["backbone"]
    mtp_meta = manifest["mtp"]
    assert bb_meta["gated_deltanet_layers"] == 3
    assert bb_meta["gated_attention_layers"] == 1
    assert bb_meta["nsa_int4_attention_layers"] == 1
    assert bb_meta["mrope_section"] == [3, 3, 2]
    assert mtp_meta["input_mode"] == "inputs_embeds_mrope"
    assert mtp_meta["nsa_int4_attention_layers"] == 1
    assert mtp_meta["mrope_section"] == [3, 3, 2]

    with of.QwenVLHybridMTPSession(bnd_dir, device="cpu") as sess:
        rec_bytes = sess.backbone.recurrent_state_bytes
        assert 0 < rec_bytes < 64 * 1024


def test_image_and_video_dart_pruning_mrope_and_all_cuda_kernels_telemetry(tmp_path: Path):
    ckpt_dir = tmp_path / "ckpt_tel"
    bnd_dir = tmp_path / "bnd_tel"
    of.build_synthetic_qwen3_8_vl_hybrid_checkpoint(
        ckpt_dir,
        num_hidden_layers=4,
        hidden_size=64,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        mtp_mode="aligned",
    )
    of.export_qwen_vl_hybrid_mtp_bundle(
        ckpt_dir,
        bnd_dir,
        max_seq_len=160,
        max_temporal_frames=4,
        max_image_h=64,
        max_image_w=64,
        gdn_chunk_size=16,
        gdn_tc_mode="auto",
        attn_mode="nsa_int4_hadamard",
        nsa_block_size=16,
        nsa_top_k_blocks=1,
        nsa_init_blocks=1,
        nsa_window_tokens=16,
        nsa_tc_mode="fp16_tc",
        visual_keep_ratio=0.5,
    )

    img, vid = _make_media_pair(202)
    tail_text = list(range(15, 85))
    prompt = [
        8,
        of.QWEN_VISION_START_ID,
        of.QWEN_IMAGE_TOKEN_ID,
        of.QWEN_VISION_END_ID,
        9,
        of.QWEN_VISION_START_ID,
        of.QWEN_VIDEO_TOKEN_ID,
        of.QWEN_VISION_END_ID,
    ] + tail_text

    of.cuda_gdn_wy_reset_stats()
    of.cuda_nsa_int4_reset_stats()
    of.cuda_nsa_reset_stats()

    with of.QwenVLHybridMTPSession(bnd_dir, device="cuda", auto_hibernate_vision=True) as sess:
        ids_mtp, st = sess.generate(prompt, images=[img], videos=[vid], max_new_tokens=10, use_mtp=True, spec_k=2)
        ids_ar, _ = sess.generate(prompt, images=[img], videos=[vid], max_new_tokens=10, use_mtp=False)

    assert ids_mtp == ids_ar
    assert st["raw_vision_tokens"] == 12
    assert st["kept_vision_tokens"] == 6
    assert st["pruned_vision_tokens"] == 6

    gdn_st = of.cuda_gdn_wy_stats()
    i4_st = of.cuda_nsa_int4_stats()
    nsa_st = of.cuda_nsa_stats()

    assert gdn_st["wy_fp16_tc_calls"] > 0
    assert gdn_st["scalar_seq_calls"] > 0
    assert i4_st["int4_paged_decode_calls"] > 0
    assert i4_st["hadamard_rotations"] > 0
    assert i4_st["int4_unpacked_vectors"] > 0
    assert i4_st["last_use_hadamard"] == 1
    assert nsa_st["mma_16x16x16_tiles"] > 0
    assert nsa_st["skipped_kv_blocks"] > 0


@pytest.mark.parametrize("mtp_mode", ["aligned", "mixed", "adversarial"])
def test_strict_lossless_mtp_streaming_equivalence_across_regimes(tmp_path: Path, mtp_mode: str):
    ckpt_dir = tmp_path / f"ckpt_{mtp_mode}"
    bnd_dir = tmp_path / f"bnd_{mtp_mode}"
    of.build_synthetic_qwen3_8_vl_hybrid_checkpoint(
        ckpt_dir,
        num_hidden_layers=4,
        hidden_size=64,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        mtp_mode=mtp_mode,
        seed=20261218,
    )
    of.export_qwen_vl_hybrid_mtp_bundle(
        ckpt_dir,
        bnd_dir,
        max_seq_len=144,
        max_temporal_frames=4,
        max_image_h=64,
        max_image_w=64,
        nsa_block_size=16,
        nsa_top_k_blocks=1,
        nsa_init_blocks=1,
        nsa_window_tokens=16,
        visual_keep_ratio=0.5,
    )

    img, vid = _make_media_pair(303)
    prompt = [
        5,
        of.QWEN_VISION_START_ID,
        of.QWEN_IMAGE_TOKEN_ID,
        of.QWEN_VISION_END_ID,
        7,
        of.QWEN_VISION_START_ID,
        of.QWEN_VIDEO_TOKEN_ID,
        of.QWEN_VISION_END_ID,
    ] + list(range(20, 62))

    for dev in ("cpu", "cuda"):
        with of.QwenVLHybridMTPSession(bnd_dir, device=dev) as sess:
            ar_ids, ar_st = sess.generate(prompt, images=[img], videos=[vid], max_new_tokens=12, use_mtp=False)
            events = list(
                sess.stream_generate(prompt, images=[img], videos=[vid], max_new_tokens=12, use_mtp=True, spec_k=3)
            )
            mtp_ids = [ev.token_id for ev in events]
            mtp_st = dict(sess.last_stats)

        assert mtp_ids == ar_ids
        assert mtp_st["final_kv_seq_len"] == ar_st["final_kv_seq_len"]
        assert mtp_st["mrope_next_pos"] == ar_st["mrope_next_pos"]
        assert len(events) == 12
        for idx in range(1, len(events)):
            assert events[idx].mrope_pos == events[idx - 1].mrope_pos + 1
        if mtp_mode == "aligned":
            assert mtp_st["acceptance_rate"] >= 0.75
            assert max(ev.burst_size for ev in events) >= 2
            assert mtp_st["backbone_forward_passes"] < ar_st["backbone_forward_passes"]
        elif mtp_mode == "adversarial":
            assert mtp_st["spec_rollbacks"] >= 3


def test_vision_tower_auto_hibernation_and_multiturn_multimodal_continuation(tmp_path: Path):
    ckpt_dir = tmp_path / "ckpt_mt"
    bnd_dir = tmp_path / "bnd_mt"
    of.build_synthetic_qwen3_8_vl_hybrid_checkpoint(
        ckpt_dir,
        num_hidden_layers=4,
        hidden_size=64,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        mtp_mode="mixed",
    )
    of.export_qwen_vl_hybrid_mtp_bundle(
        ckpt_dir,
        bnd_dir,
        max_seq_len=160,
        max_temporal_frames=4,
        max_image_h=64,
        max_image_w=64,
        nsa_block_size=16,
        nsa_top_k_blocks=1,
        nsa_init_blocks=1,
        nsa_window_tokens=16,
        visual_keep_ratio=0.5,
    )
    img1, vid1 = _make_media_pair(404)
    img2, _ = _make_media_pair(505)

    p_turn1 = [6, of.QWEN_VISION_START_ID, of.QWEN_IMAGE_TOKEN_ID, of.QWEN_VISION_END_ID, 11, 14, 17]
    p_turn2_suffix = [25, 28, 31, 34]
    p_turn3_suffix = [40, of.QWEN_VISION_START_ID, of.QWEN_IMAGE_TOKEN_ID, of.QWEN_VISION_END_ID, 44, 47]

    with of.QwenVLHybridMTPSession(bnd_dir, device="cuda", auto_hibernate_vision=True) as sess_mtp, \
         of.QwenVLHybridMTPSession(bnd_dir, device="cuda", auto_hibernate_vision=False) as sess_ar:
        vis_full_bytes = sess_ar.vision.active_resident_bytes
        assert vis_full_bytes > 0

        m1, st1 = sess_mtp.generate(p_turn1, images=[img1], max_new_tokens=6, use_mtp=True, spec_k=2, reset_kv=True)
        a1, _ = sess_ar.generate(p_turn1, images=[img1], max_new_tokens=6, use_mtp=False, reset_kv=True)
        assert m1 == a1
        assert st1["vision_resident_bytes_peak"] == vis_full_bytes
        assert st1["vision_resident_bytes_decode"] == 0
        assert sess_mtp.vision.is_hibernated
        assert sess_mtp.active_resident_bytes + vis_full_bytes <= sess_ar.active_resident_bytes + 4096

        t2_in_m = [m1[-1]] + p_turn2_suffix
        t2_in_a = [a1[-1]] + p_turn2_suffix
        m2, st2 = sess_mtp.generate(t2_in_m, max_new_tokens=6, use_mtp=True, spec_k=2, reset_kv=False)
        a2, _ = sess_ar.generate(t2_in_a, max_new_tokens=6, use_mtp=False, reset_kv=False)
        assert m2 == a2
        assert sess_mtp.vision.is_hibernated
        assert st2["vision_resident_bytes_peak"] == 0

        t3_in_m = [m2[-1]] + p_turn3_suffix
        t3_in_a = [a2[-1]] + p_turn3_suffix
        m3, st3 = sess_mtp.generate(t3_in_m, images=[img2], max_new_tokens=6, use_mtp=True, spec_k=2, reset_kv=False)
        a3, _ = sess_ar.generate(t3_in_a, images=[img2], max_new_tokens=6, use_mtp=False, reset_kv=False)
        assert m3 == a3
        assert st3["vision_resident_bytes_peak"] == vis_full_bytes
        assert st3["vision_resident_bytes_decode"] == 0
        assert sess_mtp.vision.is_hibernated


def test_cpp20_qwen_vl_hybrid_mtp_engine_and_model_pool_hot_swap(tmp_path: Path, _phase22_isolated_cuda_sim: Path):
    ckpt_dir = tmp_path / "ckpt_cpp"
    bnd_dir = tmp_path / "bnd_cpp"
    of.build_synthetic_qwen3_8_vl_hybrid_checkpoint(
        ckpt_dir,
        num_hidden_layers=4,
        hidden_size=64,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        mtp_mode="mixed",
    )
    of.export_qwen_vl_hybrid_mtp_bundle(
        ckpt_dir,
        bnd_dir,
        max_seq_len=128,
        max_temporal_frames=4,
        max_image_h=64,
        max_image_w=64,
        nsa_block_size=16,
        nsa_top_k_blocks=1,
        nsa_init_blocks=1,
        nsa_window_tokens=16,
        visual_keep_ratio=0.5,
    )

    dino_path = tmp_path / "dino.otplan"
    rng = np.random.default_rng(99)
    d_h = 32
    dino_w = {
        "patch_weight": rng.standard_normal((d_h, 3, 16, 16)).astype(np.float32) * 0.05,
        "patch_bias": np.zeros((d_h,), dtype=np.float32),
        "cls_token": rng.standard_normal((1, 1, d_h)).astype(np.float32) * 0.02,
        "register_tokens": rng.standard_normal((1, 2, d_h)).astype(np.float32) * 0.02,
        "norm.weight": np.ones((d_h,), dtype=np.float32),
        "norm.bias": np.zeros((d_h,), dtype=np.float32),
        "blocks.0.norm1.weight": np.ones((d_h,), dtype=np.float32),
        "blocks.0.norm1.bias": np.zeros((d_h,), dtype=np.float32),
        "blocks.0.attn.wq": rng.standard_normal((d_h, d_h)).astype(np.float32) * 0.05,
        "blocks.0.attn.wk": rng.standard_normal((d_h, d_h)).astype(np.float32) * 0.05,
        "blocks.0.attn.wv": rng.standard_normal((d_h, d_h)).astype(np.float32) * 0.05,
        "blocks.0.attn.wo": rng.standard_normal((d_h, d_h)).astype(np.float32) * 0.05,
        "blocks.0.norm2.weight": np.ones((d_h,), dtype=np.float32),
        "blocks.0.norm2.bias": np.zeros((d_h,), dtype=np.float32),
        "blocks.0.mlp.fc1.weight": rng.standard_normal((d_h, d_h * 2)).astype(np.float32) * 0.05,
        "blocks.0.mlp.fc1.bias": np.zeros((d_h * 2,), dtype=np.float32),
        "blocks.0.mlp.fc2.weight": rng.standard_normal((d_h * 2, d_h)).astype(np.float32) * 0.05,
        "blocks.0.mlp.fc2.bias": np.zeros((d_h,), dtype=np.float32),
    }
    of.export_dinov3_to_otplan(
        dino_path,
        dino_w,
        depth=1,
        hidden_size=d_h,
        num_heads=4,
        intermediate_size=d_h * 2,
        num_register_tokens=2,
        patch_size=16,
        max_image_h=64,
        max_image_w=64,
    )

    img_tchw = rng.uniform(0.0, 1.0, size=(1, 3, 64, 64)).astype(np.float32)
    vid_tchw = rng.uniform(0.0, 1.0, size=(4, 3, 64, 64)).astype(np.float32)
    img_bin = tmp_path / "img.bin"
    vid_bin = tmp_path / "vid.bin"
    img_bin.write_bytes(img_tchw.tobytes())
    vid_bin.write_bytes(vid_tchw.tobytes())

    use_san = os.environ.get("ORINFLOW_SANITIZE", "0") == "1"
    backend_so = Path(os.environ.get("TENSOR_OPS_LIB", str(REPO_ROOT / "tensor_ops_asan.so"))) if use_san else _phase22_isolated_cuda_sim
    py_dev = "cpu" if use_san else "cuda"

    prompt = [
        10,
        of.QWEN_VISION_START_ID,
        of.QWEN_IMAGE_TOKEN_ID,
        of.QWEN_VISION_END_ID,
        12,
        of.QWEN_VISION_START_ID,
        of.QWEN_VIDEO_TOKEN_ID,
        of.QWEN_VISION_END_ID,
        15,
        18,
        21,
    ]
    with of.QwenVLHybridMTPSession(bnd_dir, device=py_dev) as py_sess:
        py_ids, _ = py_sess.generate(
            prompt,
            images=[img_tchw[0]],
            videos=[vid_tchw],
            target_hw=(64, 64),
            max_new_tokens=10,
            use_mtp=True,
            spec_k=2,
        )

    cpp_src = tmp_path / "p22_cpp_verify.cpp"
    cpp_bin = tmp_path / "p22_cpp_verify"
    cpp_src.write_text(
        r"""
#include <cassert>
#include <fstream>
#include <iostream>
#include <vector>
#include "orinflow/orinflow.hpp"

static std::vector<float> load_f32(const std::string& p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    size_t nb = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::vector<float> v(nb / sizeof(float));
    ifs.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(nb));
    return v;
}

int main(int argc, char** argv) {
    assert(argc == 6);
    std::string bnd = argv[1];
    std::string dino_p = argv[2];
    std::string so_p = argv[3];
    auto img = load_f32(argv[4]);
    auto vid = load_f32(argv[5]);

    orinflow::QwenVLHybridMTPConfig cfg{};
    cfg.visual_keep_ratio = 0.5f;
    cfg.spec_k = 2;
    cfg.auto_hibernate_vision = true;

    orinflow::ModelPool pool(orinflow::ModelPoolConfig{
        .uma_budget_bytes = 0,
        .strict_exclusive = true,
        .eviction_mode = orinflow::EvictionMode::ParkMmap
    });
    pool.register_qwen_vl_hybrid_mtp(
        "qwen3_8_vl",
        bnd + "/model.otplan",
        bnd + "/vision.otplan",
        bnd + "/embed_tokens.bin",
        bnd + "/mtp.otplan",
        so_p,
        cfg
    );
    pool.register_dinov3("dinov3", dino_p, so_p, orinflow::DinoV3Config{.patch_size = 16, .num_register_tokens = 2});

    std::vector<int32_t> prompt = {10, 248053, 248056, 248054, 12, 248053, 248057, 248054, 15, 18, 21};
    orinflow::QwenVLMediaInput mi_img{std::span<const float>(img), 1, 3, 64, 64, false, true, 64, 64};
    orinflow::QwenVLMediaInput mi_vid{std::span<const float>(vid), 4, 3, 64, 64, true, true, 64, 64};
    std::vector<orinflow::QwenVLMediaInput> media = {mi_img, mi_vid};

    std::vector<int32_t> mtp_ids;
    {
        auto lease = pool.acquire_exclusive<orinflow::QwenVLHybridMTPEngine>("qwen3_8_vl");
        orinflow::QwenVLHybridMTPStats st_ar{};
        auto ar_ids = lease->generate(prompt, media, 10, orinflow::SamplingParams{.top_k = 1, .temperature = 0.0f}, &st_ar, false);

        std::vector<int32_t> streamed;
        orinflow::QwenVLHybridMTPStats st_mtp{};
        mtp_ids = lease->stream_generate(
            prompt, media, 10,
            [&](const orinflow::QwenVLHybridMTPStreamToken& ev) {
                assert(ev.vision_hibernated);
                streamed.push_back(ev.token_id);
                return true;
            },
            orinflow::SamplingParams{.top_k = 1, .temperature = 0.0f},
            &st_mtp, true
        );
        assert(mtp_ids == ar_ids);
        assert(streamed == mtp_ids);
        assert(st_mtp.vision_hibernated);
        assert(st_mtp.vision_resident_bytes_decode == 0);
        assert(st_mtp.kept_vision_tokens == 6);
        assert(st_mtp.pruned_vision_tokens == 6);

        std::vector<int32_t> partial;
        (void)lease->stream_generate(
            prompt, media, 10,
            [&](const orinflow::QwenVLHybridMTPStreamToken& ev) {
                partial.push_back(ev.token_id);
                return partial.size() < 4;
            },
            orinflow::SamplingParams{.top_k = 1, .temperature = 0.0f},
            nullptr, true
        );
        assert(partial.size() == 4);
    }

    {
        auto d_lease = pool.acquire_exclusive<orinflow::DinoV3Engine>("dinov3");
        assert(d_lease.was_hot_swapped());
        auto snap = pool.snapshot();
        for (const auto& ws : snap.workloads) {
            if (ws.id == "qwen3_8_vl") {
                assert(ws.residency == orinflow::WorkloadResidency::ParkedMmap);
                assert(ws.resident_bytes == 0);
            }
        }
        auto feats = d_lease->extract(std::span<const float>(img), 64, 64, false, 64, 64);
        assert(feats.grid_h == 4 && feats.grid_w == 4);
    }

    {
        auto lease2 = pool.acquire_exclusive<orinflow::QwenVLHybridMTPEngine>("qwen3_8_vl");
        assert(lease2.was_hot_swapped());
        auto wake_ids = lease2->generate(prompt, media, 10, orinflow::SamplingParams{.top_k = 1, .temperature = 0.0f}, nullptr, true);
        assert(wake_ids == mtp_ids);
    }

    for (size_t i = 0; i < mtp_ids.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << mtp_ids[i];
    }
    std::cout << "\n";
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
        "-ldl",
        "-lpthread",
        "-o",
        str(cpp_bin),
    ]
    if use_san:
        cxx_cmd[2:2] = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
    subprocess.run(cxx_cmd, check=True)

    env = dict(os.environ)
    if use_san:
        env["ASAN_OPTIONS"] = "detect_leaks=0"
    out = subprocess.check_output(
        [str(cpp_bin), str(bnd_dir), str(dino_path), str(backend_so), str(img_bin), str(vid_bin)],
        text=True,
        env=env,
    ).strip()
    cpp_ids = [int(x) for x in out.split(",")]
    assert cpp_ids == py_ids
