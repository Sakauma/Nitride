from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import numpy as np
import pytest

import nn
from nn.dinov3_sam2 import (
    convert_hf_dinov3_to_otplan,
    export_sam2_pipeline_to_otplan_bundle,
)
from nn.hf_converter import convert_hf_safetensors_to_otplan
from nn.otplan import OTPlanSession
from nn.qwen_vl_tower import (
    convert_hf_qwen_vision_tower_to_otplan,
    export_qwen_vl_language_backbone_to_otplan,
)
from tests.test_phase13_orinflow_all_three_stages import (
    _build_synthetic_llama_dir,
    _write_json_capable_otbpe,
)
from tests.test_phase15_qwen_vl_vision_tower import _build_synthetic_qwen4_vl_hf_dir
from tests.test_phase16_dinov3_and_sam2 import (
    _build_synthetic_hf_dinov3_dir,
    _build_synthetic_sam2_weights,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


def _clean_compiler_env() -> dict:
    env = dict(os.environ)
    for k in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS", "TENSOR_OPS_LIB"):
        env.pop(k, None)
    if not env.get("CXX"):
        for candidate in ("g++", "g++-14", "g++-13", "g++-12", "g++-11", "g++-10", "clang++"):
            exe = shutil.which(candidate)
            if not exe:
                continue
            probe = subprocess.run(
                [exe, "-std=c++20", "-x", "c++", "-", "-fsyntax-only"],
                input="int main() { return 0; }\n",
                text=True,
                capture_output=True,
            )
            if probe.returncode == 0:
                env["CXX"] = candidate
                break
    return env


@pytest.fixture(scope="module", autouse=True)
def _phase17_isolated_cuda_sim(tmp_path_factory):
    prev_env = os.environ.get("TENSOR_OPS_CUDA_LIB")
    if os.environ.get("PHASE17_USE_EXISTING_CUDA_LIB") == "1" and prev_env and Path(prev_env).exists():
        so_path = Path(prev_env)
        nn.load_cuda_backend(str(so_path), force_reload=True)
        try:
            yield so_path
        finally:
            nn.set_default_device("cpu")
            nn.unload_cuda_backend()
        return

    so_dir = tmp_path_factory.mktemp("p17_cuda_sim")
    so_path = so_dir / "tensor_ops_cuda_p17.so"
    script = REPO_ROOT / "tools/commands/build_cuda_runtime.sh"
    subprocess.run(
        ["/bin/bash", "--norc", str(script), "--simulate-host", "--force", "--output", str(so_path)],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
        capture_output=True,
        text=True,
    )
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


def _http_json(url: str, payload: dict | None = None, timeout: float = 30.0) -> tuple[int, dict]:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        raw = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            return int(exc.code), json.loads(body)
        except Exception:
            return int(exc.code), {"raw_error": body}


def _http_sse_text(url: str, payload: dict, timeout: float = 30.0) -> str:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    pieces: list[str] = []
    saw_done = False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                saw_done = True
                break
            obj = json.loads(data_str)
            delta = obj["choices"][0].get("delta", {})
            if "content" in delta and delta["content"]:
                pieces.append(delta["content"])
    assert saw_done
    return "".join(pieces)


def _export_all_four_orin_workloads(base_dir: Path) -> dict:
    chat_hf = base_dir / "hf_chat"
    _build_synthetic_llama_dir(chat_hf, H=64, I=128, V=128, L=2, seed=1701)
    chat_plan = base_dir / "chat_llm.otplan"
    convert_hf_safetensors_to_otplan(
        chat_hf,
        chat_plan,
        bits=4,
        quant_format="q4_k",
        max_seq_len=64,
        stateful_kv=True,
        kv_dtype="float16",
    )
    tok_path = _write_json_capable_otbpe(base_dir / "shared_tok.otbpe", 128)

    qwen_hf = base_dir / "hf_qwen4_vl"
    _build_synthetic_qwen4_vl_hf_dir(qwen_hf, seed=1702)
    qwen_vis_plan = base_dir / "qwen4_vis.otplan"
    qwen_llm_plan = base_dir / "qwen4_llm.otplan"
    qwen_emb_bin = base_dir / "qwen4_embed.bin"
    convert_hf_qwen_vision_tower_to_otplan(
        qwen_hf,
        qwen_vis_plan,
        max_temporal_frames=4,
        max_image_h=64,
        max_image_w=64,
    )
    export_qwen_vl_language_backbone_to_otplan(
        qwen_hf,
        qwen_llm_plan,
        qwen_emb_bin,
        bits=4,
        quant_format="q4_k",
        max_seq_len=96,
        kv_dtype="float16",
    )

    dino_hf = base_dir / "hf_dinov3"
    _build_synthetic_hf_dinov3_dir(dino_hf, hidden=64, heads=4, inter=128, depth=2, patch_size=8, num_regs=4, seed=1703)
    dino_plan = base_dir / "dinov3.otplan"
    convert_hf_dinov3_to_otplan(dino_hf, dino_plan, max_image_h=64, max_image_w=64)

    sam2_dir = base_dir / "sam2_bundle"
    sam2_w = _build_synthetic_sam2_weights(image_size=64, patch_size=8, hidden_dim=64, seed=1704)
    export_sam2_pipeline_to_otplan_bundle(
        sam2_dir,
        sam2_w,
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

    return {
        "chat_plan": chat_plan,
        "tok_path": tok_path,
        "qwen_llm_plan": qwen_llm_plan,
        "qwen_vis_plan": qwen_vis_plan,
        "qwen_emb_bin": qwen_emb_bin,
        "dino_plan": dino_plan,
        "sam2_dir": sam2_dir,
    }


def test_c99_python_and_cuda_otplan_hibernate_wake_and_static_cache_unpin(
    tmp_path: Path, _phase17_isolated_cuda_sim: Path
):
    hf_dir = tmp_path / "hf_llama_p17"
    _build_synthetic_llama_dir(hf_dir, H=64, I=128, V=128, L=2, seed=2027)
    plan_path = tmp_path / "llama_p17.otplan"
    convert_hf_safetensors_to_otplan(
        hf_dir,
        plan_path,
        bits=4,
        quant_format="q4_k",
        max_seq_len=64,
        stateful_kv=True,
        kv_dtype="float16",
    )

    prefill_ids = np.array([[2, 5, 9, 14]], dtype=np.int64)
    decode_id = np.array([[19]], dtype=np.int64)

    cuda_raw = ctypes.CDLL(str(_phase17_isolated_cuda_sim))
    cuda_raw.cuda_backend_cached_weight_count.argtypes = []
    cuda_raw.cuda_backend_cached_weight_count.restype = ctypes.c_size_t
    cuda_raw.cuda_backend_reset_pool.argtypes = []
    cuda_raw.cuda_backend_reset_pool.restype = None
    cuda_raw.cuda_backend_reset_pool()

    for dev in ("cpu", "cuda"):
        sess = OTPlanSession(plan_path, device=dev)
        assert sess.is_mmapped
        assert not sess.is_hibernated
        fp = sess.footprint_bytes
        assert fp > sess.arena_bytes > 0
        assert sess.active_resident_bytes == fp

        out_pre_1 = sess.run_dynamic(prefill_ids).data.copy()
        out_dec_1 = sess.run_dynamic(decode_id).data.copy()
        assert sess.state_seq_len == 5
        if dev == "cuda":
            assert int(cuda_raw.cuda_backend_cached_weight_count()) > 0

        sess.hibernate()
        assert sess.is_hibernated
        assert sess.active_resident_bytes == 0
        assert sess.footprint_bytes == fp
        assert sess.state_seq_len == 0
        if dev == "cuda":
            assert int(cuda_raw.cuda_backend_cached_weight_count()) == 0

        sess.wake(prefetch=True)
        assert not sess.is_hibernated
        assert sess.active_resident_bytes == fp
        assert sess.state_seq_len == 0

        out_pre_2 = sess.run_dynamic(prefill_ids).data.copy()
        out_dec_2 = sess.run_dynamic(decode_id).data.copy()
        np.testing.assert_allclose(out_pre_1, out_pre_2, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(out_dec_1, out_dec_2, rtol=1e-6, atol=1e-6)

        sess.hibernate()
        assert sess.is_hibernated
        out_pre_auto = sess.run_dynamic(prefill_ids).data.copy()
        assert not sess.is_hibernated
        assert sess.active_resident_bytes == fp
        np.testing.assert_allclose(out_pre_1, out_pre_auto, rtol=1e-6, atol=1e-6)

    c99_src = tmp_path / "test_c99_hibernate.c"
    c99_bin = tmp_path / "test_c99_hibernate"
    c99_src.write_text(
        "\n".join(
            [
                "#include <stdio.h>",
                "#include <stdint.h>",
                "#include <orinflow/orinflow.h>",
                "int main(int argc, char** argv) {",
                "    if (argc < 3) return 2;",
                "    of_runtime_t rt;",
                "    if (of_runtime_open(&rt, argv[1]) != OF_OK) return 3;",
                "    of_session_t s = {0};",
                "    if (of_session_create(&rt, argv[2], &s) != OF_OK || !s.handle) return 4;",
                "    size_t fp = of_session_footprint_bytes(&s);",
                "    size_t r0 = of_session_active_resident_bytes(&s);",
                "    if (fp == 0 || r0 != fp || of_session_is_hibernated(&s) != 0) return 5;",
                "    if (of_session_hibernate(&s) != OF_OK) return 6;",
                "    if (of_session_is_hibernated(&s) != 1 || of_session_active_resident_bytes(&s) != 0) return 7;",
                "    if (of_session_wake(&s, 1) != OF_OK) return 8;",
                "    if (of_session_is_hibernated(&s) != 0 || of_session_active_resident_bytes(&s) != fp) return 9;",
                "    int64_t tok[2] = {3, 7};",
                "    int shp0[2] = {1, 2};",
                "    const void* ins[1] = {tok};",
                "    int in_nd[1] = {2};",
                "    const int* in_sh[1] = {shp0};",
                "    float logits[2 * 128];",
                "    void* outs[1] = {logits};",
                "    int out_nd[1] = {0};",
                "    int osh0[8] = {0};",
                "    int* out_sh[1] = {osh0};",
                "    size_t out_nb[1] = {0};",
                "    if (of_session_run_dynamic(&s, ins, in_nd, in_sh, outs, out_nd, out_sh, out_nb) != OF_OK) return 10;",
                "    of_session_destroy(&s);",
                "    of_runtime_close(&rt);",
                '    printf("C99_HIBERNATE_OK fp=%zu\\n", fp);',
                "    return 0;",
                "}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "gcc",
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{REPO_ROOT / 'include'}",
            f"-I{REPO_ROOT / 'c_runtime'}",
            str(c99_src),
            "-ldl",
            "-o",
            str(c99_bin),
        ],
        env=_clean_compiler_env(),
        check=True,
    )
    c99_res = subprocess.run(
        [str(c99_bin), str(REPO_ROOT / "tensor_ops.so"), str(plan_path)],
        env=_clean_compiler_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "C99_HIBERNATE_OK" in c99_res.stdout


def test_cpp20_model_pool_exclusive_lease_uma_budget_and_multithread_contention(tmp_path: Path):
    paths = _export_all_four_orin_workloads(tmp_path / "models_mt")
    rng = np.random.default_rng(1717)
    qwen_img = rng.uniform(-1.0, 1.0, size=(1, 3, 32, 32)).astype(np.float32)
    dino_img = rng.uniform(0.0, 1.0, size=(3, 32, 32)).astype(np.float32)
    sam2_vid = rng.uniform(0.0, 1.0, size=(2, 3, 48, 48)).astype(np.float32)

    qwen_img_p = tmp_path / "qwen_img.f32"
    dino_img_p = tmp_path / "dino_img.f32"
    sam2_vid_p = tmp_path / "sam2_vid.f32"
    qwen_img_p.write_bytes(qwen_img.tobytes())
    dino_img_p.write_bytes(dino_img.tobytes())
    sam2_vid_p.write_bytes(sam2_vid.tobytes())

    cpp_src = tmp_path / "test_model_pool_mt.cpp"
    cpp_bin = tmp_path / "test_model_pool_mt"
    cpp_src.write_text(
        "\n".join(
            [
                "#include <algorithm>",
                "#include <array>",
                "#include <atomic>",
                "#include <cstdio>",
                "#include <fstream>",
                "#include <span>",
                "#include <stdexcept>",
                "#include <string>",
                "#include <thread>",
                "#include <vector>",
                "#include <orinflow/orinflow.hpp>",
                "static std::vector<float> load_f32(const char* p) {",
                "    std::ifstream f(p, std::ios::binary | std::ios::ate);",
                "    size_t nb = static_cast<size_t>(f.tellg());",
                "    f.seekg(0);",
                "    std::vector<float> v(nb / sizeof(float));",
                "    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(nb));",
                "    return v;",
                "}",
                "int main(int argc, char** argv) {",
                "    if (argc < 10) return 2;",
                "    std::string backend = argv[1];",
                "    std::string q_llm = argv[2];",
                "    std::string q_vis = argv[3];",
                "    std::string q_emb = argv[4];",
                "    std::string tok = argv[5];",
                "    std::string dino_p = argv[6];",
                "    std::string sam2_d = argv[7];",
                "    auto q_img = load_f32(argv[8]);",
                "    auto d_img = load_f32(argv[9]);",
                "    auto s_vid = load_f32(argv[10]);",
                "    orinflow::QwenVLConfig qcfg{",
                "        .patch_size = 8,",
                "        .temporal_patch_size = 2,",
                "        .spatial_merge_size = 2,",
                "        .min_pixels = 256,",
                "        .max_pixels = 262144,",
                "        .image_token_id = 100,",
                "        .video_token_id = 101,",
                "        .visual_keep_ratio = 0.5f,",
                "        .dart_num_pivots = 3,",
                "        .enable_uma = false",
                "    };",
                "    orinflow::DinoV3Config dcfg{8, 4, 512, false};",
                "    size_t f_q = 0, f_d = 0, f_s = 0;",
                "    {",
                "        orinflow::QwenVLBundle qb(q_llm, q_vis, q_emb, tok, backend, qcfg);",
                "        f_q = qb.footprint_bytes();",
                "    }",
                "    {",
                "        orinflow::DinoV3Engine de(dino_p, backend, dcfg);",
                "        f_d = de.footprint_bytes();",
                "    }",
                "    {",
                "        orinflow::Sam2VideoEngine se(sam2_d, backend, false);",
                "        f_s = se.footprint_bytes();",
                "    }",
                "    size_t max_single = std::max({f_q, f_d, f_s});",
                "    size_t min_single = std::min({f_q, f_d, f_s});",
                "    size_t budget = max_single + (min_single / 2ULL);",
                "    if (budget <= max_single || budget >= max_single + min_single) return 3;",
                "    orinflow::ModelPool pool(orinflow::ModelPoolConfig{",
                "        .uma_budget_bytes = budget,",
                "        .strict_exclusive = true,",
                "        .eviction_mode = orinflow::EvictionMode::ParkMmap,",
                "        .prefetch_on_wake = true",
                "    });",
                '    pool.register_qwen_vl("qwen4-vl", q_llm, q_vis, q_emb, tok, backend, qcfg);',
                '    pool.register_dinov3("dinov3", dino_p, backend, dcfg);',
                '    pool.register_sam2("sam2", sam2_d, backend, false);',
                "    std::atomic<int> failures{0};",
                "    std::atomic<int> completed_ops{0};",
                "    std::vector<std::jthread> workers;",
                "    for (int tid = 0; tid < 6; ++tid) {",
                "        workers.emplace_back([&, tid]() {",
                "            try {",
                "                for (int r = 0; r < 3; ++r) {",
                "                    int pick = (tid + r) % 3;",
                "                    if (pick == 0) {",
                '                        auto lease = pool.acquire_exclusive<orinflow::QwenVLBundle>("qwen4-vl");',
                "                        if (pool.active_resident_bytes() > budget) failures.fetch_add(1);",
                "                        std::array<int32_t, 5> pids = {5, 98, 100, 99, 12};",
                "                        std::array<orinflow::QwenVLMediaInput, 1> mi = {{",
                "                            {std::span<const float>(q_img), 1, 3, 32, 32, false, false, 0, 0}",
                "                        }};",
                "                        auto gen = lease->engine.generate(pids, mi, 3);",
                "                        if (gen.size() != 3) failures.fetch_add(1);",
                "                    } else if (pick == 1) {",
                '                        auto lease = pool.acquire_exclusive<orinflow::DinoV3Engine>("dinov3");',
                "                        if (pool.active_resident_bytes() > budget) failures.fetch_add(1);",
                "                        auto feat = lease->extract(std::span<const float>(d_img), 32, 32, true);",
                "                        if (feat.grid_h != 4 || feat.grid_w != 4 || feat.num_register_tokens != 4) failures.fetch_add(1);",
                "                    } else {",
                '                        auto lease = pool.acquire_exclusive<orinflow::Sam2VideoEngine>("sam2");',
                "                        if (pool.active_resident_bytes() > budget) failures.fetch_add(1);",
                "                        lease->reset_tracking();",
                "                        size_t fsz = 3ULL * 48ULL * 48ULL;",
                "                        std::array<orinflow::Sam2PointPrompt, 1> pts = {{{20.0f, 22.0f, 1}}};",
                "                        auto r0 = lease->step_frame(std::span<const float>(s_vid.data(), fsz), 48, 48, pts, {}, true);",
                "                        auto r1 = lease->step_frame(std::span<const float>(s_vid.data() + fsz, fsz), 48, 48, {}, {}, true);",
                "                        if (r1.stored_frames != 2 || r0.binary_mask.size() != 48ULL * 48ULL) failures.fetch_add(1);",
                "                    }",
                "                    completed_ops.fetch_add(1);",
                "                }",
                "            } catch (const std::exception& e) {",
                '                std::fprintf(stderr, "MT_EX: %s\\n", e.what());',
                "                failures.fetch_add(1);",
                "            }",
                "        });",
                "    }",
                "    workers.clear();",
                '    if (failures.load() != 0 || completed_ops.load() != 18) { std::fprintf(stderr, "MT_FAIL fails=%d ops=%d\\n", failures.load(), completed_ops.load()); return 4; }',
                "    auto snap = pool.snapshot();",
                "    if (snap.peak_resident_bytes > budget || snap.park_evictions == 0 || snap.hot_swap_count < 3) return 5;",
                "    int active_cnt = 0, parked_cnt = 0;",
                "    for (const auto& w : snap.workloads) {",
                "        if (w.residency == orinflow::WorkloadResidency::Active) active_cnt++;",
                "        if (w.residency == orinflow::WorkloadResidency::ParkedMmap) {",
                "            parked_cnt++;",
                "            if (w.resident_bytes != 0) return 6;",
                "        }",
                "    }",
                "    if (active_cnt != 1 || parked_cnt != 2) return 7;",
                "    pool.park_all_idle();",
                "    if (pool.active_resident_bytes() != 0) return 8;",
                "    pool.set_uma_budget_bytes(512);",
                "    bool caught_budget = false;",
                "    try {",
                '        auto bad = pool.acquire_exclusive<orinflow::DinoV3Engine>("dinov3");',
                "    } catch (const std::runtime_error&) {",
                "        caught_budget = true;",
                "    }",
                "    if (!caught_budget) return 9;",
                '    std::printf("POOL_MT_OK budget=%zu peak=%zu swaps=%llu parks=%llu last_ms=%.4f\\n",',
                "        budget, snap.peak_resident_bytes,",
                "        static_cast<unsigned long long>(snap.hot_swap_count),",
                "        static_cast<unsigned long long>(snap.park_evictions),",
                "        snap.last_swap_ms);",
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
            "-O1",
            "-g",
            "-fno-omit-frame-pointer",
            "-fsanitize=address,undefined",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{REPO_ROOT / 'include'}",
            f"-I{REPO_ROOT / 'c_runtime'}",
            str(cpp_src),
            "-ldl",
            "-lpthread",
            "-lm",
            "-o",
            str(cpp_bin),
        ],
        env=_clean_compiler_env(),
        check=True,
    )

    asan_env = _clean_compiler_env()
    asan_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
    asan_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    res = subprocess.run(
        [
            str(cpp_bin),
            str(REPO_ROOT / "tensor_ops_asan.so"),
            str(paths["qwen_llm_plan"]),
            str(paths["qwen_vis_plan"]),
            str(paths["qwen_emb_bin"]),
            str(paths["tok_path"]),
            str(paths["dino_plan"]),
            str(paths["sam2_dir"]),
            str(qwen_img_p),
            str(dino_img_p),
            str(sam2_vid_p),
        ],
        env=asan_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "POOL_MT_OK" in res.stdout
    assert "ERROR: AddressSanitizer" not in res.stderr


def test_single_orinflow_serve_asan_hotswap_chatllm_qwenvl_dinov3_sam2(tmp_path: Path):
    paths = _export_all_four_orin_workloads(tmp_path / "models_serve")
    rng = np.random.default_rng(1729)
    qwen_img = rng.uniform(-1.0, 1.0, size=(1, 3, 32, 64)).astype(np.float32)
    dino_img = rng.uniform(0.0, 1.0, size=(3, 30, 62)).astype(np.float32)
    sam2_vid = rng.uniform(0.0, 1.0, size=(3, 3, 48, 48)).astype(np.float32)

    qwen_img_p = tmp_path / "srv_qwen_img.f32"
    dino_img_p = tmp_path / "srv_dino_img.f32"
    sam2_vid_p = tmp_path / "srv_sam2_vid.f32"
    sam2_out_masks = tmp_path / "srv_sam2_masks.u8"
    qwen_img_p.write_bytes(qwen_img.tobytes())
    dino_img_p.write_bytes(dino_img.tobytes())
    sam2_vid_p.write_bytes(sam2_vid.tobytes())

    chat_sess = OTPlanSession(paths["chat_plan"], device="cpu")
    q_llm_s = OTPlanSession(paths["qwen_llm_plan"], device="cpu")
    q_vis_s = OTPlanSession(paths["qwen_vis_plan"], device="cpu")
    dino_s = OTPlanSession(paths["dino_plan"], device="cpu")
    sam2_fp = (
        sum(
            OTPlanSession(paths["sam2_dir"] / fn, device="cpu").footprint_bytes
            for fn in ("vision_encoder.otplan", "memory_attention.otplan", "mask_decoder.otplan", "memory_encoder.otplan")
        )
        + ((2 + 2) * 64 + 4) * 64 * 4
    )

    chat_est = chat_sess.footprint_bytes + 2 * (chat_sess.arena_bytes + 64 * 128 * 4) + 32 * 4 * max(64, chat_sess.kv_bytes_per_token)
    qwen_est = q_llm_s.footprint_bytes + q_vis_s.footprint_bytes + paths["qwen_emb_bin"].stat().st_size + 96 * 128 * 4
    dino_est = dino_s.footprint_bytes
    footprints = sorted([chat_est, qwen_est, dino_est, sam2_fp])
    uma_budget = max(footprints) + 16384
    assert uma_budget < footprints[-1] + footprints[-2]

    port_file = tmp_path / "serve_port.txt"
    qwen_spec = (
        f"qwen4-vl={paths['qwen_llm_plan']},{paths['qwen_vis_plan']},"
        f"{paths['qwen_emb_bin']},{paths['tok_path']},8,2,2,0.5,100,101"
    )
    dino_spec = f"dinov3-vit={paths['dino_plan']},8,4,512"
    sam2_spec = f"sam2-video={paths['sam2_dir']},2"

    total_http_requests = 9
    asan_env = _clean_compiler_env()
    asan_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
    asan_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"

    cli_asan = REPO_ROOT / "orinflow_cli_asan"
    assert cli_asan.exists()
    proc = subprocess.Popen(
        [
            str(cli_asan),
            "serve",
            "--model",
            str(paths["chat_plan"]),
            "--tokenizer",
            str(paths["tok_path"]),
            "--model-id",
            "tiny-chat",
            "--max-batch",
            "2",
            "--page-size",
            "4",
            "--paged-blocks",
            "32",
            "--qwen-vl-spec",
            qwen_spec,
            "--dinov3-spec",
            dino_spec,
            "--sam2-spec",
            sam2_spec,
            "--uma-budget-bytes",
            str(uma_budget),
            "--lazy-load",
            "--backend",
            str(REPO_ROOT / "tensor_ops_asan.so"),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--port-file",
            str(port_file),
            "--max-requests",
            str(total_http_requests),
            "--quiet",
        ],
        cwd=str(REPO_ROOT),
        env=asan_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        deadline = time.time() + 15.0
        while not port_file.exists() or not port_file.read_text().strip():
            assert proc.poll() is None, f"Server exited prematurely: {proc.stderr.read() if proc.stderr else ''}"
            assert time.time() < deadline, "Timed out waiting for server port_file"
            time.sleep(0.05)
        port = int(port_file.read_text().strip())
        base = f"http://127.0.0.1:{port}"

        code, models_j = _http_json(f"{base}/v1/models")
        assert code == 200
        by_id = {m["id"]: m for m in models_j["data"]}
        assert set(by_id.keys()) == {"tiny-chat", "qwen4-vl", "dinov3-vit", "sam2-video"}
        assert all(m["residency"] == "unloaded" for m in models_j["data"])

        code, qwen_r1 = _http_json(
            f"{base}/v1/chat/completions",
            {
                "model": "qwen4-vl",
                "messages": [{"role": "user", "content": "inspect orin camera frame"}],
                "image_f32_path": str(qwen_img_p),
                "media_thw": [1, 32, 64],
                "visual_keep_ratio": 0.5,
                "max_tokens": 5,
                "temperature": 0.0,
            },
        )
        assert code == 200, qwen_r1
        assert qwen_r1["model"] == "qwen4-vl"
        assert qwen_r1["usage"]["raw_vision_tokens"] == 8
        assert qwen_r1["usage"]["kept_vision_tokens"] == 4
        assert qwen_r1["usage"]["pruned_vision_tokens"] == 4
        assert qwen_r1["usage"]["active_resident_bytes"] <= uma_budget
        reply_qwen_1 = qwen_r1["choices"][0]["message"]["content"]

        code, dino_r = _http_json(
            f"{base}/v1/vision/dinov3",
            {
                "model": "dinov3-vit",
                "image_f32_path": str(dino_img_p),
                "height": 30,
                "width": 62,
                "query_yx": [1, 2],
            },
        )
        assert code == 200, dino_r
        assert dino_r["grid_h"] == 4 and dino_r["grid_w"] == 8
        assert dino_r["num_register_tokens"] == 4
        assert len(dino_r["similarity_map"]) == 32
        assert dino_r["was_hot_swapped"] is True
        assert dino_r["active_resident_bytes"] <= uma_budget

        code, st_after_dino = _http_json(f"{base}/v1/pool/status")
        assert code == 200
        w_dino = {w["id"]: w for w in st_after_dino["workloads"]}
        assert w_dino["qwen4-vl"]["residency"] == "parked_mmap"
        assert w_dino["qwen4-vl"]["resident_bytes"] == 0
        assert w_dino["dinov3-vit"]["residency"] == "active"

        code, sam2_r = _http_json(
            f"{base}/v1/vision/sam2",
            {
                "model": "sam2-video",
                "video_f32_path": str(sam2_vid_p),
                "num_frames": 3,
                "height": 48,
                "width": 48,
                "points": [{"x": 22.0, "y": 24.0, "label": 1}],
                "boxes": [{"x0": 8.0, "y0": 10.0, "x1": 38.0, "y1": 40.0}],
                "out_masks_u8_path": str(sam2_out_masks),
            },
        )
        assert code == 200, sam2_r
        assert sam2_r["num_frames"] == 3
        assert sam2_r["stored_frames"] == 3
        assert sam2_r["last_memory_kv_tokens"] == 2 * 64 + 2
        assert sam2_r["was_hot_swapped"] is True
        assert sam2_r["active_resident_bytes"] <= uma_budget
        assert sam2_out_masks.stat().st_size == 3 * 48 * 48

        sse_reply = _http_sse_text(
            f"{base}/v1/chat/completions",
            {
                "model": "tiny-chat",
                "messages": [{"role": "user", "content": "edge status"}],
                "max_tokens": 5,
                "temperature": 0.0,
                "stream": True,
            },
        )
        assert isinstance(sse_reply, str)

        code, qwen_r2 = _http_json(
            f"{base}/v1/chat/completions",
            {
                "model": "qwen4-vl",
                "messages": [{"role": "user", "content": "inspect orin camera frame"}],
                "image_f32_path": str(qwen_img_p),
                "media_thw": [1, 32, 64],
                "visual_keep_ratio": 0.5,
                "max_tokens": 5,
                "temperature": 0.0,
            },
        )
        assert code == 200, qwen_r2
        assert qwen_r2["choices"][0]["message"]["content"] == reply_qwen_1

        code, park_r = _http_json(f"{base}/v1/pool/park", {})
        assert code == 200, park_r
        assert park_r["status"] == "parked"
        assert park_r["pool"]["active_resident_bytes"] == 0
        assert park_r["pool"]["peak_resident_bytes"] <= uma_budget
        assert park_r["pool"]["hot_swap_count"] >= 5

        code, health_r = _http_json(f"{base}/health")
        assert code == 200
        assert health_r["pool"]["active_resident_bytes"] == 0
        assert health_r["pool"]["peak_resident_bytes"] <= uma_budget
        w_final = {w["id"]: w for w in health_r["pool"]["workloads"]}
        assert all(w["residency"] == "parked_mmap" for w in w_final.values())
        assert w_final["qwen4-vl"]["wake_count"] >= 1

        out_s, err_s = proc.communicate(timeout=20.0)
        assert proc.returncode == 0, f"ASan/UBSan server failed (rc={proc.returncode}):\n{err_s}\n{out_s}"
        assert "ERROR: AddressSanitizer" not in err_s
        assert "runtime error:" not in err_s
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)



# ---------------------------------------------------------------------------
# BUG-04C: CUDA shared weights, single-layer locking, three-way lifecycle,
# cache/pool protection, and decode-graph invalidation & rebuild.
# ---------------------------------------------------------------------------


def _bind_cuda_cache_api(so_path: Path):
    raw = ctypes.CDLL(str(so_path))
    raw.cuda_backend_cached_weight_count.argtypes = []
    raw.cuda_backend_cached_weight_count.restype = ctypes.c_size_t
    raw.cuda_clear_static_cache.argtypes = []
    raw.cuda_clear_static_cache.restype = None
    raw.cuda_backend_reset_pool.argtypes = []
    raw.cuda_backend_reset_pool.restype = None
    raw.cuda_pin_static_tensor.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    raw.cuda_pin_static_tensor.restype = ctypes.c_int
    raw.cuda_unpin_static_tensor.argtypes = [ctypes.c_void_p]
    raw.cuda_unpin_static_tensor.restype = None
    raw.cuda_backend_set_uma_zero_copy.argtypes = [ctypes.c_int]
    raw.cuda_backend_set_uma_zero_copy.restype = None
    raw.cuda_backend_get_uma_zero_copy.argtypes = []
    raw.cuda_backend_get_uma_zero_copy.restype = ctypes.c_int
    raw.cuda_backend_uma_zero_copy_hits.argtypes = []
    raw.cuda_backend_uma_zero_copy_hits.restype = ctypes.c_size_t
    return raw


class _DeadlockAlarm:
    """Deadlock guard (S1_FINAL_PATCH.md#L52): fails loudly if any lock reenters."""

    def __init__(self, seconds: int = 60):
        self._seconds = seconds
        self._prev = None

    def __enter__(self):
        import signal

        def _handler(_signum, _frame):
            raise TimeoutError(f"BUG-04C deadlock guard triggered after {self._seconds}s")

        self._prev = signal.signal(signal.SIGALRM, _handler)
        signal.alarm(self._seconds)
        return self

    def __exit__(self, exc_type, exc, tb):
        import signal

        signal.alarm(0)
        if self._prev is not None:
            signal.signal(signal.SIGALRM, self._prev)
        return False


def _make_bug04c_llama_plan(tmp_path: Path, name: str = "llama_4c.otplan") -> Path:
    hf_dir = tmp_path / f"hf_{name}"
    _build_synthetic_llama_dir(hf_dir, H=64, I=128, V=128, L=2, seed=2043)
    plan_path = tmp_path / name
    convert_hf_safetensors_to_otplan(
        hf_dir,
        plan_path,
        bits=4,
        quant_format="q4_k",
        max_seq_len=32,
        stateful_kv=True,
        kv_dtype="float16",
    )
    return plan_path


def test_bug04c_cuda_clone_lifetime_parent_first_multi_child_and_nested(
    tmp_path: Path, _phase17_isolated_cuda_sim: Path
):
    """Verify parent-first close, child-first close, multi-child KV isolation, and nested p->c1->c2
    on BOTH mmap file load and in-memory buffer load, with exact cached-weight refcounting.
    """
    raw = _bind_cuda_cache_api(_phase17_isolated_cuda_sim)
    if os.environ.get("PHASE17_REQUIRE_REAL_CUDA") == "1":
        assert nn.cuda_is_available() and not nn.cuda_is_simulated()
    raw.cuda_backend_reset_pool()
    assert int(raw.cuda_backend_cached_weight_count()) == 0

    plan_path = _make_bug04c_llama_plan(tmp_path, "llama_4c_life.otplan")
    plan_bytes = plan_path.read_bytes()
    prefill_a = np.array([[2, 5, 9]], dtype=np.int64)
    decode_a = np.array([[11]], dtype=np.int64)
    prefill_b = np.array([[3, 7]], dtype=np.int64)
    decode_b = np.array([[13]], dtype=np.int64)

    with _DeadlockAlarm(60):
        # Reference outputs from standalone session
        with OTPlanSession(plan_path, device="cuda") as ref_s:
            ref_pre_a = ref_s.run_dynamic(prefill_a).data.copy()
            ref_dec_a = ref_s.run_dynamic(decode_a).data.copy()
        with OTPlanSession(plan_path, device="cuda") as ref_s2:
            ref_pre_b = ref_s2.run_dynamic(prefill_b).data.copy()
            ref_dec_b = ref_s2.run_dynamic(decode_b).data.copy()
        assert int(raw.cuda_backend_cached_weight_count()) == 0

        for label, src in (("mmap_file", plan_path), ("load_buffer", plan_bytes)):
            # 1. Parent closes FIRST -> child executes cleanly & releases pins only on child close
            p = OTPlanSession(src, device="cuda")
            assert int(raw.cuda_backend_cached_weight_count()) > 0, f"{label}: must pin on load"
            c = p.clone_workspace()
            c_pinned = int(raw.cuda_backend_cached_weight_count())
            assert c_pinned > 0
            p.close()
            assert int(raw.cuda_backend_cached_weight_count()) == c_pinned
            np.testing.assert_allclose(c.run_dynamic(prefill_a).data, ref_pre_a, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(c.run_dynamic(decode_a).data, ref_dec_a, rtol=1e-5, atol=1e-5)
            c.close()
            assert int(raw.cuda_backend_cached_weight_count()) == 0

            # 2. Child closes FIRST -> parent still executes cleanly
            p = OTPlanSession(src, device="cuda")
            c = p.clone_workspace()
            c_pinned = int(raw.cuda_backend_cached_weight_count())
            c.close()
            assert int(raw.cuda_backend_cached_weight_count()) == c_pinned
            np.testing.assert_allclose(p.run_dynamic(prefill_a).data, ref_pre_a, rtol=1e-5, atol=1e-5)
            p.close()
            assert int(raw.cuda_backend_cached_weight_count()) == 0

            # 3. Multi-child with independent KV states + nested p -> c1 -> c2 (close p, close c1 -> c2 runs)
            p = OTPlanSession(src, device="cuda")
            c1 = p.clone_workspace()
            c2 = c1.clone_workspace()
            c_pinned = int(raw.cuda_backend_cached_weight_count())
            assert c_pinned > 0

            # Advance c1 and c2 on distinct prompts to prove KV isolation
            np.testing.assert_allclose(c1.run_dynamic(prefill_a).data, ref_pre_a, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(c2.run_dynamic(prefill_b).data, ref_pre_b, rtol=1e-5, atol=1e-5)
            assert c1.state_seq_len == 3 and c2.state_seq_len == 2

            p.close()
            assert int(raw.cuda_backend_cached_weight_count()) == c_pinned
            np.testing.assert_allclose(c1.run_dynamic(decode_a).data, ref_dec_a, rtol=1e-5, atol=1e-5)
            c1.close()
            assert int(raw.cuda_backend_cached_weight_count()) == c_pinned
            np.testing.assert_allclose(c2.run_dynamic(decode_b).data, ref_dec_b, rtol=1e-5, atol=1e-5)
            c2.close()
            assert int(raw.cuda_backend_cached_weight_count()) == 0


def test_bug04c_cuda_interleaved_hibernate_wake_clone_and_failure_rollbacks(
    tmp_path: Path, _phase17_isolated_cuda_sim: Path, monkeypatch
):
    """Covers S1_FINAL_REVIEW.md#L9-11 & S1_FINAL_PATCH.md#L53:
    - P -> clone A -> P.hibernate() -> A runs (incl. decode graph) -> clone B from hibernated P
      (active: 1->2->1->2(P wake)->3(B created)) -> close P & A -> B runs -> B hibernate/close -> 0.
    - Full-family hibernate -> 0 -> clone B from hibernated P (0->1->2) -> close P,A -> B runs -> close B -> 0.
    - Wake-succeeds / clone-fails rollback (active_sessions stays exact; hibernating P drops cached to 0).
    - Wake-fails rollback (both 'pin' and 'state' alloc failures leave is_hibernated=True & cached=0) + retry succeeds.
    """
    raw = _bind_cuda_cache_api(_phase17_isolated_cuda_sim)
    raw.cuda_backend_reset_pool()
    assert int(raw.cuda_backend_cached_weight_count()) == 0

    plan_path = _make_bug04c_llama_plan(tmp_path, "llama_4c_hib.otplan")
    prefill = np.array([[2, 5, 9, 14]], dtype=np.int64)
    decode = np.array([[19]], dtype=np.int64)

    with _DeadlockAlarm(60):
        with OTPlanSession(plan_path, device="cuda") as ref_s:
            ref_pre = ref_s.run_dynamic(prefill).data.copy()
            ref_dec = ref_s.run_dynamic(decode).data.copy()
        assert int(raw.cuda_backend_cached_weight_count()) == 0

        # 1. Exact S1_FINAL_REVIEW.md#L11 sequence: P -> clone A -> P.hibernate() -> clone B from P
        p = OTPlanSession(plan_path, device="cuda")
        pinned_cnt = int(raw.cuda_backend_cached_weight_count())
        assert pinned_cnt > 0  # prove pin actually happened!

        a = p.clone_workspace()
        assert int(raw.cuda_backend_cached_weight_count()) == pinned_cnt

        p.hibernate()
        assert p.is_hibernated is True
        assert int(raw.cuda_backend_cached_weight_count()) == pinned_cnt  # A is still active!

        # A runs prefill + decode (exercises L2573 decode graph setup under single-layer ws.mtx!)
        np.testing.assert_allclose(a.run_dynamic(prefill).data, ref_pre, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(a.run_dynamic(decode).data, ref_dec, rtol=1e-5, atol=1e-5)
        assert int(raw.cuda_backend_cached_weight_count()) == pinned_cnt

        # Clone B from hibernated P (wakes P: active 1->2, creates B: 2->3)
        b = p.clone_workspace()
        assert p.is_hibernated is False
        assert b.is_hibernated is False
        assert int(raw.cuda_backend_cached_weight_count()) == pinned_cnt

        # Close P and A -> B must continue running with exact parity and active pins
        p.close()
        assert int(raw.cuda_backend_cached_weight_count()) == pinned_cnt
        a.close()
        assert int(raw.cuda_backend_cached_weight_count()) == pinned_cnt
        np.testing.assert_allclose(b.run_dynamic(prefill).data, ref_pre, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(b.run_dynamic(decode).data, ref_dec, rtol=1e-5, atol=1e-5)

        # Last active session hibernates -> cached drops to 0; wakes -> rebuilds pin; closes -> 0
        b.hibernate()
        assert b.is_hibernated is True
        assert int(raw.cuda_backend_cached_weight_count()) == 0
        b.wake(prefetch=True)
        assert b.is_hibernated is False
        assert int(raw.cuda_backend_cached_weight_count()) == pinned_cnt
        np.testing.assert_allclose(b.run_dynamic(prefill).data, ref_pre, rtol=1e-5, atol=1e-5)
        b.close()
        assert int(raw.cuda_backend_cached_weight_count()) == 0

        # 2. All-hibernated family -> clone from hibernated P (0->1->2) -> close P & hibernated A -> B runs -> close B -> 0
        p2 = OTPlanSession(plan_path, device="cuda")
        a2 = p2.clone_workspace()
        p2.hibernate()
        assert int(raw.cuda_backend_cached_weight_count()) == pinned_cnt
        a2.hibernate()
        assert int(raw.cuda_backend_cached_weight_count()) == 0  # all hibernated!
        b2 = p2.clone_workspace()
        assert p2.is_hibernated is False and b2.is_hibernated is False
        assert int(raw.cuda_backend_cached_weight_count()) == pinned_cnt
        p2.close()
        a2.close()  # closing already-hibernated session must not decrement active_sessions!
        assert int(raw.cuda_backend_cached_weight_count()) == pinned_cnt
        np.testing.assert_allclose(b2.run_dynamic(prefill).data, ref_pre, rtol=1e-5, atol=1e-5)
        b2.close()
        assert int(raw.cuda_backend_cached_weight_count()) == 0

        # 3. Parent hibernated -> clone wakes P, then clone alloc fails -> active_sessions must equal 1 (not 2!)
        p3 = OTPlanSession(plan_path, device="cuda")
        p3.hibernate()
        assert int(raw.cuda_backend_cached_weight_count()) == 0
        monkeypatch.setenv("ONNX_CUDA_SIMULATE_CLONE_ALLOC_FAIL", "1")
        with pytest.raises(RuntimeError, match="otplan_clone_workspace failed"):
            p3.clone_workspace()
        monkeypatch.delenv("ONNX_CUDA_SIMULATE_CLONE_ALLOC_FAIL", raising=False)
        assert p3.is_hibernated is False
        assert int(raw.cuda_backend_cached_weight_count()) == pinned_cnt
        # Hibernating P must drop cached count cleanly back to 0 (proving no leaked +1 active_sessions!)
        p3.hibernate()
        assert int(raw.cuda_backend_cached_weight_count()) == 0

        # 4. Wake failure rollback ('pin' and 'state') leaves is_hibernated=True & cached=0, then retry succeeds!
        for fail_mode in ("pin", "state"):
            monkeypatch.setenv("ONNX_CUDA_SIMULATE_WAKE_ALLOC_FAIL", fail_mode)
            with pytest.raises(RuntimeError, match="otplan_wake failed"):
                p3.wake(prefetch=True)
            monkeypatch.delenv("ONNX_CUDA_SIMULATE_WAKE_ALLOC_FAIL", raising=False)
            assert p3.is_hibernated is True
            assert int(raw.cuda_backend_cached_weight_count()) == 0

        # Retry wake cleanly
        p3.wake(prefetch=True)
        assert p3.is_hibernated is False
        assert int(raw.cuda_backend_cached_weight_count()) == pinned_cnt
        np.testing.assert_allclose(p3.run_dynamic(prefill).data, ref_pre, rtol=1e-5, atol=1e-5)
        p3.close()
        assert int(raw.cuda_backend_cached_weight_count()) == 0


def test_bug04c_cuda_cache_clear_reset_pool_decode_replay_and_uma_subslot_safety(
    tmp_path: Path, _phase17_isolated_cuda_sim: Path, monkeypatch
):
    """Covers S1_FINAL_REVIEW.md#L12-13:
    - Public cuda_pin_static_tensor (Graph/executor) stays idempotent & clearable by cuda_clear_static_cache,
      while active OTPlan family protected_refs survive cuda_clear_static_cache, public unpin, and reset_pool.
    - Active decode graph survives cuda_clear_static_cache (no rebuild needed) AND cleanly invalidates &
      rebuilds on cuda_backend_reset_pool (via ws.pool_epoch) with exact numerical replay parity.
    - Whole-section mmap UMA registration (ONNX_CUDA_FORCE_UMA=1): sub-slot unpin on hibernate removes
      only the static_cache alias and does NOT prematurely unregister the whole mmap UMA range.
    """
    raw = _bind_cuda_cache_api(_phase17_isolated_cuda_sim)
    if os.environ.get("PHASE17_REQUIRE_REAL_CUDA") == "1":
        assert nn.cuda_is_available() and not nn.cuda_is_simulated()
    raw.cuda_backend_reset_pool()
    assert int(raw.cuda_backend_cached_weight_count()) == 0

    plan_path = _make_bug04c_llama_plan(tmp_path, "llama_4c_pool.otplan")
    prefill = np.array([[2, 5, 9]], dtype=np.int64)
    dec1 = np.array([[11]], dtype=np.int64)
    dec2 = np.array([[13]], dtype=np.int64)
    dec3 = np.array([[17]], dtype=np.int64)

    with _DeadlockAlarm(60):
        # 1. Public pin idempotency & clearability vs protected OTPlan family pin
        pub_buf = np.arange(16, dtype=np.float32)
        assert raw.cuda_pin_static_tensor(pub_buf.ctypes.data, pub_buf.nbytes) == 1
        assert raw.cuda_pin_static_tensor(pub_buf.ctypes.data, pub_buf.nbytes) == 1  # idempotent
        assert int(raw.cuda_backend_cached_weight_count()) == 1
        raw.cuda_clear_static_cache()
        assert int(raw.cuda_backend_cached_weight_count()) == 0  # public pin cleared!

        # 2. Reference 3-step decode sequence
        with OTPlanSession(plan_path, device="cuda") as ref:
            ref_pre = ref.run_dynamic(prefill).data.copy()
            ref_d1 = ref.run_dynamic(dec1).data.copy()
            ref_d2 = ref.run_dynamic(dec2).data.copy()
            ref_d3 = ref.run_dynamic(dec3).data.copy()
        assert int(raw.cuda_backend_cached_weight_count()) == 0

        # 3. Live decode session + clear_static_cache + reset_pool + replay verification
        sess = OTPlanSession(plan_path, device="cuda")
        fam_cnt = int(raw.cuda_backend_cached_weight_count())
        assert fam_cnt > 0
        # Also pin an unprotected public buffer alongside the active session
        assert raw.cuda_pin_static_tensor(pub_buf.ctypes.data, pub_buf.nbytes) == 1
        assert int(raw.cuda_backend_cached_weight_count()) == fam_cnt + 1

        np.testing.assert_allclose(sess.run_dynamic(prefill).data, ref_pre, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(sess.run_dynamic(dec1).data, ref_d1, rtol=1e-5, atol=1e-5)
        assert sess.cuda_graph_captured is True
        assert sess.cuda_graph_captures == 1
        assert sess.cuda_graph_launches == 1

        # Clear static cache: drops ONLY unprotected public pin, preserves family pins & decode graph!
        raw.cuda_clear_static_cache()
        assert int(raw.cuda_backend_cached_weight_count()) == fam_cnt
        np.testing.assert_allclose(sess.run_dynamic(dec2).data, ref_d2, rtol=1e-5, atol=1e-5)
        assert sess.cuda_graph_captured is True
        assert sess.cuda_graph_captures == 1
        assert sess.cuda_graph_launches == 2

        # Reset entire pool: frees scratch_ptrs & bumps pool_epoch, preserves family pins,
        # and next decode step cleanly invalidates & rebuilds the decode graph with exact parity!
        raw.cuda_backend_reset_pool()
        assert int(raw.cuda_backend_cached_weight_count()) == fam_cnt
        np.testing.assert_allclose(sess.run_dynamic(dec3).data, ref_d3, rtol=1e-5, atol=1e-5)
        assert sess.cuda_graph_captured is True
        assert sess.cuda_graph_captures == 2
        assert sess.cuda_graph_launches == 3

        sess.close()
        assert int(raw.cuda_backend_cached_weight_count()) == 0

        # 4. Whole-section mmap UMA registration safety on sub-slot unpin/hibernate/wake (host-sim & UMA)
        prev_uma = int(raw.cuda_backend_get_uma_zero_copy())
        try:
            raw.cuda_backend_set_uma_zero_copy(1)
            u_sess = OTPlanSession(plan_path, device="cuda")
            assert u_sess.is_mmapped is True
            u_cnt = int(raw.cuda_backend_cached_weight_count())
            assert u_cnt > 0
            u_out1 = u_sess.run_dynamic(prefill).data.copy()
            np.testing.assert_allclose(u_out1, ref_pre, rtol=1e-5, atol=1e-5)

            # Hibernate unpins sub-slot aliases without unregistering the whole-section mmap UMA range
            u_sess.hibernate()
            assert int(raw.cuda_backend_cached_weight_count()) == 0

            # Wake re-binds sub-slots to the still-registered whole-section mmap UMA range cleanly!
            hits_before = int(raw.cuda_backend_uma_zero_copy_hits())
            u_sess.wake(prefetch=True)
            assert int(raw.cuda_backend_cached_weight_count()) == u_cnt
            u_out2 = u_sess.run_dynamic(prefill).data.copy()
            np.testing.assert_allclose(u_out2, ref_pre, rtol=1e-5, atol=1e-5)
            assert int(raw.cuda_backend_uma_zero_copy_hits()) > hits_before
            u_sess.close()
            assert int(raw.cuda_backend_cached_weight_count()) == 0
        finally:
            raw.cuda_backend_set_uma_zero_copy(prev_uma)
