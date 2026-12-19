from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import numpy as np
import pytest

import nn
import orinflow as of
from nn import Graph, Tensor
from nn.dinov3_sam2 import export_dinov3_to_otplan, export_sam2_pipeline_to_otplan_bundle
from nn.otplan import OTPlanSession, export_graph_to_otplan
from nn.qwen_vl_hybrid_mtp import (
    build_synthetic_qwen3_8_vl_hybrid_checkpoint,
    export_qwen_vl_hybrid_mtp_bundle,
)
from nn.vision_quant_tc import VisionLinearTC, pack_vision_int4_weights
from orinflow.vision_benchmark import _build_dinov3_outlier_weights, _build_sam2_outlier_weights


REPO_ROOT = Path(__file__).resolve().parent.parent


def _clean_compiler_env() -> dict:
    env = dict(os.environ)
    for k in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS", "TENSOR_OPS_LIB", "BASH_ENV", "ORINFLOW_SYSFS_ROOT"):
        env.pop(k, None)
    return env


def _is_sanitized_env() -> bool:
    return ("libasan" in os.environ.get("LD_PRELOAD", "")) or (
        os.environ.get("ORINFLOW_SANITIZE", "0") == "1"
    )


@pytest.fixture(scope="module")
def _phase24_isolated_cuda_sim(tmp_path_factory):
    if _is_sanitized_env():
        yield REPO_ROOT / "tensor_ops_asan.so"
        return
    build_dir = tmp_path_factory.mktemp("phase24_cuda_sim")
    so_out = build_dir / "tensor_ops_cuda_p24_sim.so"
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


def test_jetpack6_one_click_build_bundle_tarball_and_cross_probe(tmp_path: Path):
    tc_cmake = REPO_ROOT / "cmake/toolchains/jetpack6-orin-aarch64.cmake"
    assert tc_cmake.is_file()
    tc_txt = tc_cmake.read_text(encoding="utf-8")
    assert "cortex-a78ae" in tc_txt
    assert '"87"' in tc_txt

    probe_json = tmp_path / "cross_probe.json"
    subprocess.run(
        [
            "/bin/bash",
            "--norc",
            str(REPO_ROOT / "tools/commands/build_jetpack6_orin.sh"),
            "--mode",
            "cross-aarch64",
            "--arch",
            "sm_87",
            "--probe-only",
            "--json",
            str(probe_json),
        ],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
    )
    probe = json.loads(probe_json.read_text(encoding="utf-8"))
    assert probe["mode"] == "cross-aarch64"
    assert probe["target_arch"] == "aarch64"
    assert probe["cuda_arch"] == "sm_87"

    sdk_dir = tmp_path / "dist_jetpack6_orin"
    tar_path = tmp_path / "orinflow_jetpack6_sdk.tar.gz"
    manifest_json = tmp_path / "manifest_copy.json"
    subprocess.run(
        [
            "/bin/bash",
            "--norc",
            str(REPO_ROOT / "tools/commands/build_jetpack6_orin.sh"),
            "--mode",
            "host-sim",
            "--prefix",
            str(sdk_dir),
            "--tarball",
            str(tar_path),
            "--json",
            str(manifest_json),
        ],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
    )
    manifest = json.loads((sdk_dir / "jetpack6_build_manifest.json").read_text(encoding="utf-8"))
    assert manifest["abi_version"] == 13
    assert len(manifest["artifacts"]) == 8
    for art in manifest["artifacts"]:
        fp = sdk_dir / art["path"]
        assert fp.is_file()
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == art["sha256"]

    assert tar_path.is_file()
    with tarfile.open(tar_path, "r:gz") as tf:
        names = set(tf.getnames())
        assert "dist_jetpack6_orin/bin/orinflow" in names
        assert "dist_jetpack6_orin/lib/tensor_ops_cuda.so" in names

    pf_out = subprocess.check_output(
        ["/bin/bash", "--norc", str(sdk_dir / "bin/jetson_orin_preflight.sh")],
        env=_clean_compiler_env(),
        text=True,
    ).strip()
    pf_data = json.loads(pf_out)
    assert pf_data["mem_total_kb"] > 0

    ver_out = subprocess.check_output(
        [
            str(sdk_dir / "bin/orinflow"),
            "version",
            "--backend",
            str(sdk_dir / "lib/tensor_ops_cuda.so"),
            "--json",
        ],
        env=_clean_compiler_env(),
        text=True,
    ).strip()
    ver_data = json.loads(ver_out)
    assert ver_data["backend_loaded"] is True
    assert ver_data["device"] == "cuda"


def test_uma_watermark_probe_jetpack6_sysfs_and_pressure_transitions(
    tmp_path: Path, _phase24_isolated_cuda_sim: Path, monkeypatch
):
    fake_root = tmp_path / "fake_jetpack6_root"
    (fake_root / "proc/device-tree").mkdir(parents=True)
    (fake_root / "etc").mkdir(parents=True)
    (fake_root / "sys/devices/platform/17000000.ga10b/devfreq/17000000.ga10b").mkdir(parents=True)
    (fake_root / "sys/devices/virtual/thermal/thermal_zone0").mkdir(parents=True)
    (fake_root / "sys/bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon0").mkdir(parents=True)

    (fake_root / "proc/device-tree/compatible").write_bytes(b"nvidia,p3737-0000+p3701-0005\x00nvidia,tegra234\x00")
    (fake_root / "etc/nv_tegra_release").write_text(
        "# R36 (release), REVISION: 4.3, GCID: 38968081, BOARD: generic, EABI: aarch64\n",
        encoding="utf-8",
    )
    (fake_root / "proc/meminfo").write_text(
        "MemTotal:       65884160 kB\nMemFree:        48000000 kB\nMemAvailable:   54120000 kB\nCached:          6120000 kB\nCmaFree:          524288 kB\n",
        encoding="utf-8",
    )
    (fake_root / "sys/devices/platform/17000000.ga10b/devfreq/17000000.ga10b/cur_freq").write_text(
        "1300000000\n", encoding="utf-8"
    )
    (fake_root / "sys/devices/virtual/thermal/thermal_zone0/temp").write_text("48500\n", encoding="utf-8")
    (fake_root / "sys/bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon0/in1_input").write_text("19960\n", encoding="utf-8")
    (fake_root / "sys/bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon0/curr1_input").write_text("1420\n", encoding="utf-8")

    monkeypatch.setenv("ORINFLOW_SYSFS_ROOT", str(fake_root))
    dev = "cpu" if _is_sanitized_env() else "cuda"
    env_info = of.probe_jetpack6_environment(device=dev)
    assert env_info["is_tegra_orin"] is True
    assert env_info["is_jetpack6_l4t_r36"] is True
    assert env_info["l4t_release"] == "R36.4.3"
    assert env_info["inferred_orin_profile"] == "agx_orin_64gb"

    wm = env_info["uma_watermark"]
    assert wm["gpu_freq_mhz"] == 1300
    assert wm["soc_temp_celsius"] == 48.5
    assert abs(wm["vdd_in_power_watts"] - 28.343) < 0.01
    assert wm["sys_cma_free_bytes"] == 524288 * 1024
    assert wm["proc_rss_bytes"] > 0

    rng = np.random.default_rng(20261230)
    w_f16 = (rng.standard_normal((64, 64)) * 0.05).astype(np.float16)
    g = Graph(
        [
            nn.Operators.Constant([], ["w"], value=w_f16, dtype="float16"),
            VisionLinearTC(["x", "w", "", "", ""], ["y"], in_features=64, out_features=64, act_mode="silu", tc_mode="fp16_tc"),
        ],
        input_name=["x"],
        output_name=["y"],
    )
    plan_p = tmp_path / "uma_res_test.otplan"
    export_graph_to_otplan(g, plan_p, Tensor(1, 32, 64))

    of.reset_uma_peak(device=dev)
    sess = OTPlanSession(plan_p, device=dev)
    try:
        fp_b = sess.footprint_bytes
        wm_active = of.sample_uma_watermark(device=dev, uma_budget_bytes=int(fp_b * 1.08))
        assert wm_active["runtime_active_resident_bytes"] >= fp_b
        assert wm_active["pressure"] in ("high", "critical")

        sess.hibernate()
        wm_park = of.sample_uma_watermark(device=dev, uma_budget_bytes=int(fp_b * 1.08))
        assert wm_park["runtime_parked_mmap_bytes"] >= fp_b
        assert wm_park["hibernated_sessions"] >= 1

        sess.wake(prefetch=True)
        wm_woke = of.sample_uma_watermark(device=dev, uma_budget_bytes=int((fp_b + wm_active["device_alloc_current_bytes"]) * 2.0 + 65536))
        assert wm_woke["pressure"] == "nominal"
    finally:
        sess.close()


def test_per_operator_nanosecond_profiler_cpu_and_cuda(
    tmp_path: Path, _phase24_isolated_cuda_sim: Path
):
    rng = np.random.default_rng(20261231)
    w_nk = (rng.standard_normal((96, 64)) * 0.04).astype(np.float32)
    q4, sc16, _, eff_h = pack_vision_int4_weights(w_nk, group_size=32, hadamard_block=64)
    bias = np.zeros((96,), dtype=np.float32)
    g = Graph(
        [
            nn.Operators.Constant([], ["wq4"], value=q4, dtype="uint8"),
            nn.Operators.Constant([], ["wsc"], value=sc16, dtype="float16"),
            nn.Operators.Constant([], ["b"], value=bias, dtype="float32"),
            VisionLinearTC(
                ["x", "wq4", "wsc", "", "b"],
                ["y"],
                in_features=64,
                out_features=96,
                group_size=32,
                hadamard_block=eff_h,
                act_mode="gelu_tanh",
                tc_mode="fp16_tc",
            ),
        ],
        input_name=["x"],
        output_name=["y"],
    )
    p = tmp_path / "prof_op.otplan"
    export_graph_to_otplan(g, p, Tensor(1, 32, 64))
    x = rng.standard_normal((1, 24, 64)).astype(np.float32)

    devs = ("cpu",) if _is_sanitized_env() else ("cpu", "cuda")
    for dev in devs:
        of.set_operator_profiler(False, device=dev)
        of.reset_operator_profiler(device=dev)
        assert of.is_operator_profiler_enabled(device=dev) is False
        with OTPlanSession(p, device=dev) as sess:
            _ = sess.run_dynamic(x)
            assert of.collect_operator_hotspots(device=dev) == []

            of.set_operator_profiler(True, device=dev)
            assert of.is_operator_profiler_enabled(device=dev) is True
            for _ in range(3):
                _ = sess.run_dynamic(x)
            of.set_operator_profiler(False, device=dev)

        hotspots = of.collect_operator_hotspots(device=dev)
        by_name = {e["name"]: e for e in hotspots}
        assert "VisionLinearTC" in by_name
        assert by_name["VisionLinearTC"]["opcode"] == 97
        assert by_name["VisionLinearTC"]["calls"] == 3
        assert by_name["VisionLinearTC"]["total_ns"] > 0


def test_python_e2e_multimodal_chain_profiler_and_perfetto_trace(
    tmp_path: Path, _phase24_isolated_cuda_sim: Path
):
    dev = "cpu" if _is_sanitized_env() else "cuda"
    trace_p = tmp_path / "multimodal_perfetto.json"
    rep = of.profile_multimodal_e2e_chain(
        device=dev,
        orin_profile="orin_nx_16gb",
        vision_quant_mode="int4_awq_hadamard",
        visual_keep_ratio=0.5,
        max_new_tokens=5,
        spec_k=2,
        verify_lossless=True,
        sample_interval_ms=3,
        chrome_trace_path=trace_p,
    )
    assert rep["acceptance"]["all_passed"] is True
    for g_ok in rep["acceptance"]["gates"].values():
        assert g_ok is True
    assert len(rep["stages"]) == 7
    assert rep["qwen_vl_hybrid_mtp"]["vision_resident_bytes_decode"] == 0
    assert rep["qwen_vl_hybrid_mtp"]["lossless_mtp_verified"] is True
    assert rep["uma_summary"]["peak"]["runtime_peak_resident_bytes"] < rep["uma_summary"]["sum_all_workloads_footprint_bytes"]

    assert trace_p.is_file()
    tr = json.loads(trace_p.read_text(encoding="utf-8"))
    ph_set = {ev["ph"] for ev in tr["traceEvents"]}
    assert "X" in ph_set
    assert "C" in ph_set
    op_names = {e["name"] for e in rep["operator_hotspots"]}
    assert "VisionLinearTC" in op_names
    assert "QwenPatchEmbed3D" in op_names
    assert "Sam2DecodeMasks" in op_names


def test_c99_and_cpp20_sdk_uma_monitor_and_multimodal_chain_profiler(
    tmp_path: Path, _phase24_isolated_cuda_sim: Path
):
    ckpt_dir = tmp_path / "ckpt_p24"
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
    qvl_dir = tmp_path / "qvl_p24_bundle"
    export_qwen_vl_hybrid_mtp_bundle(
        ckpt_dir,
        qvl_dir,
        bits=4,
        block_size=32,
        max_seq_len=96,
        max_temporal_frames=4,
        max_image_h=64,
        max_image_w=64,
        visual_keep_ratio=0.5,
        vision_quant_mode="int4_awq_hadamard",
    )
    dino_p = tmp_path / "dino_p24.otplan"
    export_dinov3_to_otplan(
        dino_p,
        _build_dinov3_outlier_weights(depth=2, hidden_size=64, num_heads=4, intermediate_size=192, patch_size=16, num_registers=4, outlier_scale=10.0, seed=41),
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
    sam2_dir = tmp_path / "sam2_p24_bundle"
    export_sam2_pipeline_to_otplan_bundle(
        sam2_dir,
        _build_sam2_outlier_weights(image_size=64, patch_size=8, hidden_dim=64, encoder_depth=2, mem_attn_depth=2, decoder_depth=2, num_masks=3, upscale_factor=4, hyper_dim=16, max_tpos=8, outlier_scale=10.0, seed=42),
        image_size=64,
        patch_size=8,
        hidden_dim=64,
        num_heads=4,
        encoder_depth=2,
        mem_attn_depth=2,
        decoder_depth=2,
        vision_quant_mode="int4_awq_hadamard",
    )

    use_san = _is_sanitized_env()
    backend_so = (REPO_ROOT / "tensor_ops_asan.so") if use_san else _phase24_isolated_cuda_sim

    if use_san and (REPO_ROOT / "orinflow_cli_asan").is_file():
        cli_bin = REPO_ROOT / "orinflow_cli_asan"
    else:
        cli_bin = tmp_path / "orinflow_cli_p24"
        cli_cmd = [
            "g++",
            "-std=c++20",
            "-O1" if use_san else "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{REPO_ROOT / 'include'}",
            f"-I{REPO_ROOT / 'c_runtime'}",
            str(REPO_ROOT / "c_runtime/orinflow_cli.cpp"),
            "-o",
            str(cli_bin),
            "-ldl",
            "-lpthread",
            "-lm",
        ]
        if use_san:
            cli_cmd[2:2] = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
        subprocess.run(cli_cmd, cwd=str(REPO_ROOT), env=_clean_compiler_env(), check=True)

    run_env = _clean_compiler_env()
    if use_san:
        run_env["ASAN_OPTIONS"] = "detect_leaks=0"

    uma_json_str = subprocess.check_output(
        [str(cli_bin), "uma", "--backend", str(backend_so), "--duration-ms", "15", "--interval-ms", "4", "--json"],
        cwd=str(REPO_ROOT),
        env=run_env,
        text=True,
    ).strip()
    uma_data = json.loads(uma_json_str)
    assert uma_data["sys_mem_total_bytes"] > 0
    assert uma_data["samples"] >= 2

    cpp_trace = tmp_path / "cpp_chain_trace.json"
    prof_json_str = subprocess.check_output(
        [
            str(cli_bin),
            "profile",
            "--backend",
            str(backend_so),
            "--qwen-vl-bundle",
            str(qvl_dir),
            "--dinov3-plan",
            str(dino_p),
            "--sam2-bundle",
            str(sam2_dir),
            "--max-new-tokens",
            "5",
            "--spec-k",
            "2",
            "--verify-lossless",
            "--chrome-trace",
            str(cpp_trace),
            "--json",
        ],
        cwd=str(REPO_ROOT),
        env=run_env,
        text=True,
    ).strip()
    prof_data = json.loads(prof_json_str)
    assert prof_data["mode"] == "multimodal_chain"
    assert prof_data["generated_tokens"] == 5
    assert prof_data["vision_hibernated"] is True
    assert prof_data["vision_resident_bytes_decode"] == 0
    assert prof_data["lossless_mtp_verified"] is True
    assert prof_data["pool_hot_swaps"] >= 2
    assert prof_data["op_hotspot_count"] >= 4
    assert cpp_trace.is_file()
    tr_cpp = json.loads(cpp_trace.read_text(encoding="utf-8"))
    assert len(tr_cpp["traceEvents"]) >= 6


def test_orin_multimodal_profile_cli_and_python_orinflow_cli(
    tmp_path: Path, _phase24_isolated_cuda_sim: Path
):
    out_rep = tmp_path / "cli_prof_rep.json"
    out_tr = tmp_path / "cli_prof_trace.json"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools/orin_multimodal_profile.py"),
            "--device",
            "cpu",
            "--orin-profile",
            "orin_nano_8gb",
            "--max-new-tokens",
            "4",
            "--chrome-trace",
            str(out_tr),
            "--json",
            str(out_rep),
            "--require-pass",
        ],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
    )
    rep = json.loads(out_rep.read_text(encoding="utf-8"))
    assert rep["acceptance"]["all_passed"] is True
    assert rep["orin_profile"] == "orin_nano_8gb"
    assert out_tr.is_file()

    uma_cli_out = subprocess.check_output(
        [sys.executable, "-m", "orinflow.cli", "uma", "--device", "cpu", "--json"],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        text=True,
    ).strip()
    assert json.loads(uma_cli_out)["sys_mem_total_bytes"] > 0
