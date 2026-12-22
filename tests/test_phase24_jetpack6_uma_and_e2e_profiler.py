from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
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
    assert env_info["sysfs_override_active"] is True
    assert env_info["is_tegra_orin"] is False
    assert env_info["verified_orin_hardware"] is False
    assert env_info["is_jetpack6_l4t_r36"] is True
    assert env_info["l4t_release"] == "R36.4.3"
    assert env_info["inferred_orin_profile"] == "unknown"
    assert env_info["orin_spec"] is None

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
    acc = rep["acceptance"]
    assert acc["all_passed"] is True
    assert acc["functional_smoke_passed"] is True
    assert acc["orin_hardware_passed"] is False
    for g_val in acc["gates"].values():
        assert isinstance(g_val, bool)
    for gname in acc["functional_gate_names"]:
        assert acc["gate_statuses"][gname] == "pass"
        assert acc["gates"][gname] is True
    assert acc["gate_statuses"]["tensor_core_telemetries_active"] == "not_applicable"
    assert acc["gates"]["tensor_core_telemetries_active"] is False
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
    assert rep["acceptance"]["functional_smoke_passed"] is True
    assert rep["acceptance"]["orin_hardware_passed"] is False
    assert rep["acceptance"]["gate_statuses"]["tensor_core_telemetries_active"] == "not_applicable"
    assert rep["acceptance"]["gates"]["tensor_core_telemetries_active"] is False
    assert rep["orin_profile"] == "orin_nano_8gb"
    assert out_tr.is_file()

    uma_cli_out = subprocess.check_output(
        [sys.executable, "-m", "orinflow.cli", "uma", "--device", "cpu", "--json"],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        text=True,
    ).strip()
    assert json.loads(uma_cli_out)["sys_mem_total_bytes"] > 0



def test_bug14_probe_tightening_and_sku_verification(tmp_path: Path, _phase24_isolated_cuda_sim: Path, monkeypatch):
    from orinflow.orin_profiler import _infer_verified_orin_profile

    dev = "cpu" if _is_sanitized_env() else "cuda"

    # 1. Generic "tegra" string and /etc/nv_tegra_release alone must NOT set native is_tegra_orin
    generic_root = tmp_path / "generic_tegra"
    (generic_root / "proc/device-tree").mkdir(parents=True)
    (generic_root / "etc").mkdir(parents=True)
    (generic_root / "proc/device-tree/compatible").write_bytes(b"nvidia,tegra\x00")
    (generic_root / "etc/nv_tegra_release").write_text("# R36 (release), REVISION: 4.3\n", encoding="utf-8")
    (generic_root / "proc/meminfo").write_text("MemTotal:       65884160 kB\nMemAvailable:   54120000 kB\n", encoding="utf-8")
    monkeypatch.setenv("ORINFLOW_SYSFS_ROOT", str(generic_root))
    for d in ("cpu", dev):
        wm = of.sample_uma_watermark(device=d)
        assert wm["sysfs_override_active"] is True
        assert wm["is_tegra_orin"] is False
        assert wm["l4t_release"] == "R36.4.3"
        env_g = of.probe_jetpack6_environment(device=d)
        assert env_g["inferred_orin_profile"] == "unknown"
        assert env_g["orin_spec"] is None
        assert env_g["verified_orin_hardware"] is False

    # 2. tegra234 without concrete board SKU must NOT set native is_tegra_orin
    bare234_root = tmp_path / "bare_tegra234"
    (bare234_root / "proc/device-tree").mkdir(parents=True)
    (bare234_root / "proc/device-tree/compatible").write_bytes(b"nvidia,tegra234\x00")
    (bare234_root / "proc/meminfo").write_text("MemTotal:       65884160 kB\nMemAvailable:   54120000 kB\n", encoding="utf-8")
    monkeypatch.setenv("ORINFLOW_SYSFS_ROOT", str(bare234_root))
    assert of.sample_uma_watermark(device="cpu")["is_tegra_orin"] is False
    assert of.sample_uma_watermark(device=dev)["is_tegra_orin"] is False
    monkeypatch.delenv("ORINFLOW_SYSFS_ROOT", raising=False)

    # 3. Direct SKU verifier negative & boundary checks (no KeyError on unknown / zero capacity)
    gb64 = 64 * (1024 ** 3)
    assert _infer_verified_orin_profile(
        sysfs_override_active=False, is_aarch64=True,
        dt_compatible=["nvidia,tegra234"], dt_model="", sys_mem_total_bytes=gb64,
    ) == "unknown"
    assert _infer_verified_orin_profile(
        sysfs_override_active=False, is_aarch64=True,
        dt_compatible=["nvidia,p3737-0000+p3701-0005", "nvidia,tegra234"], dt_model="", sys_mem_total_bytes=gb64,
    ) == "unknown"
    assert _infer_verified_orin_profile(
        sysfs_override_active=False, is_aarch64=False,
        dt_compatible=["nvidia,p3737-0000+p3701-0005", "nvidia,tegra234"],
        dt_model="NVIDIA Jetson AGX Orin Developer Kit", sys_mem_total_bytes=gb64,
    ) == "unknown"
    assert _infer_verified_orin_profile(
        sysfs_override_active=True, is_aarch64=True,
        dt_compatible=["nvidia,p3737-0000+p3701-0005", "nvidia,tegra234"],
        dt_model="NVIDIA Jetson AGX Orin Developer Kit", sys_mem_total_bytes=gb64,
    ) == "unknown"
    assert _infer_verified_orin_profile(
        sysfs_override_active=False, is_aarch64=True,
        dt_compatible=["nvidia,p3737-0000+p3701-0005", "nvidia,tegra234"],
        dt_model="NVIDIA Jetson AGX Orin Developer Kit", sys_mem_total_bytes=0,
    ) == "unknown"
    assert _infer_verified_orin_profile(
        sysfs_override_active=False, is_aarch64=True,
        dt_compatible=["nvidia,p3737-0000+p3701-0005", "nvidia,tegra234"],
        dt_model="NVIDIA Jetson AGX Orin Developer Kit", sys_mem_total_bytes=8 * (1024 ** 3),
    ) == "unknown"
    assert _infer_verified_orin_profile(
        sysfs_override_active=False, is_aarch64=True,
        dt_compatible=["nvidia,p3737-0000+p3701-0005", "nvidia,tegra234"],
        dt_model="NVIDIA Jetson AGX Orin Developer Kit", sys_mem_total_bytes=gb64,
    ) == "agx_orin_64gb"

    # 4. On x86 host without override, probe must return unknown & orin_spec is None
    env_host = of.probe_jetpack6_environment(device="cpu")
    if env_host["host_machine"] not in {"aarch64", "arm64"}:
        assert env_host["inferred_orin_profile"] == "unknown"
        assert env_host["orin_spec"] is None
        assert env_host["verified_orin_hardware"] is False


def test_bug14_vision_tc_patch_linear_separation_fp32_and_early_exit(
    tmp_path: Path, _phase24_isolated_cuda_sim: Path
):
    if _is_sanitized_env():
        pytest.skip("CUDA telemetry test requires CUDA runtime library")

    from nn.vlm_ops import DinoV3PatchEmbed, VisionPatchEmbed
    import ctypes

    rng = np.random.default_rng(20261240)
    # 1. Patch-only with FP16 weights (DinoV3PatchEmbed AND VisionPatchEmbed opcode 76) MUST increment patch_tc_calls ONLY
    img = rng.standard_normal((1, 3, 16, 16)).astype(np.float32)
    pw_f16 = (rng.standard_normal((16, 3, 16, 16)) * 0.05).astype(np.float16)
    pb_f32 = np.zeros((16,), dtype=np.float32)
    g_patch = Graph(
        [
            nn.Operators.Constant([], ["w"], value=pw_f16, dtype="float16"),
            nn.Operators.Constant([], ["b"], value=pb_f32, dtype="float32"),
            DinoV3PatchEmbed(["x", "w", "b", "", "", ""], ["y"], patch_h=16, patch_w=16, num_registers=0, dtype="float32"),
        ],
        input_name=["x"],
        output_name=["y"],
    )
    p_patch = tmp_path / "patch_only.otplan"
    export_graph_to_otplan(g_patch, p_patch, Tensor(1, 3, 16, 16))

    g_vpatch = Graph(
        [
            nn.Operators.Constant([], ["w"], value=pw_f16, dtype="float16"),
            nn.Operators.Constant([], ["b"], value=pb_f32, dtype="float32"),
            VisionPatchEmbed(["x", "w", "b", ""], ["y"], patch_h=16, patch_w=16, normalize_norm=0, dtype="float32"),
        ],
        input_name=["x"],
        output_name=["y"],
    )
    p_vpatch = tmp_path / "vpatch_only.otplan"
    export_graph_to_otplan(g_vpatch, p_vpatch, Tensor(1, 3, 16, 16))

    of.cuda_vision_tc_reset_stats()
    with OTPlanSession(p_patch, device="cuda") as sess_p, OTPlanSession(p_vpatch, device="cuda") as sess_vp:
        _ = sess_p.run_dynamic(img)
        _ = sess_vp.run_dynamic(img)
    st_patch = of.cuda_vision_tc_stats()
    assert st_patch["patch_tc_calls"] == 2
    assert st_patch["linear_tc_calls"] == 0
    assert st_patch["fp16_tc_calls"] == 0
    assert st_patch["bf16_tc_calls"] == 0
    assert st_patch["fp32_calls"] == 0

    # 2. FP32 linear + FP16 patch MUST keep fp16_tc_calls + bf16_tc_calls == 0
    w_f32 = (rng.standard_normal((32, 32)) * 0.05).astype(np.float32)
    g_fp32 = Graph(
        [
            nn.Operators.Constant([], ["w"], value=w_f32, dtype="float32"),
            VisionLinearTC(["x", "w", "", "", ""], ["y"], in_features=32, out_features=32, tc_mode="fp32"),
        ],
        input_name=["x"],
        output_name=["y"],
    )
    p_fp32 = tmp_path / "linear_fp32.otplan"
    export_graph_to_otplan(g_fp32, p_fp32, Tensor(1, 16, 32))
    with OTPlanSession(p_fp32, device="cuda") as sess_l:
        _ = sess_l.run_dynamic(rng.standard_normal((1, 16, 32)).astype(np.float32))
    st_mixed = of.cuda_vision_tc_stats()
    assert st_mixed["patch_tc_calls"] == 2
    assert st_mixed["linear_tc_calls"] == 1
    assert st_mixed["fp32_calls"] == 1
    assert st_mixed["fp16_tc_calls"] == 0
    assert st_mixed["bf16_tc_calls"] == 0

    # 3. Post-validation early exit (upload/scratch allocation OOM at L766) must record 0 calls
    #    (on unmodified code, L739 telemetry ran BEFORE L766 and falsely recorded linear_tc_calls==1).
    of.cuda_vision_tc_reset_stats()
    cuda_lib = nn.load_cuda_backend()
    assert cuda_lib is not None and hasattr(cuda_lib, "vision_linear_tc_forward")
    oom_m, oom_k, oom_n = 1 << 29, 4096, 32  # X needs 8 TiB -> instant NULL from malloc/cudaMalloc
    dummy_x = np.zeros((16,), dtype=np.float32)
    dummy_w = np.zeros((oom_n * oom_k,), dtype=np.float16)
    dummy_y = np.zeros((16,), dtype=np.float32)
    shape_x = (ctypes.c_int * 3)(1, oom_m, oom_k)
    shape_w = (ctypes.c_int * 2)(oom_n, oom_k)
    shape_y = (ctypes.c_int * 3)(1, oom_m, oom_n)
    tx = nn.CTensor(dummy_x.ctypes.data, shape_x, 3, oom_m * oom_k, nn.DTYPE_MAP["float32"])
    tw = nn.CTensor(dummy_w.ctypes.data, shape_w, 2, oom_n * oom_k, nn.DTYPE_MAP["float16"])
    ty = nn.CTensor(dummy_y.ctypes.data, shape_y, 3, oom_m * oom_n, nn.DTYPE_MAP["float32"])
    cuda_lib.vision_linear_tc_forward.argtypes = [
        ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor),
        ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    cuda_lib.vision_linear_tc_forward(
        ctypes.byref(tx), ctypes.byref(tw), None, None, None, ctypes.byref(ty),
        oom_k, oom_n, 0, 0, 0, 1,
    )
    st_early = of.cuda_vision_tc_stats()
    assert st_early["linear_tc_calls"] == 0
    assert st_early["fp16_tc_calls"] == 0
    assert st_early["bf16_tc_calls"] == 0

    # 4. Subsequent valid FP16 VisionLinearTC call MUST succeed and increment counters (no sticky error poison)
    w_f16 = (rng.standard_normal((32, 32)) * 0.05).astype(np.float16)
    g_fp16 = Graph(
        [
            nn.Operators.Constant([], ["w"], value=w_f16, dtype="float16"),
            VisionLinearTC(["x", "w", "", "", ""], ["y"], in_features=32, out_features=32, tc_mode="fp16_tc"),
        ],
        input_name=["x"],
        output_name=["y"],
    )
    p_fp16 = tmp_path / "linear_fp16.otplan"
    export_graph_to_otplan(g_fp16, p_fp16, Tensor(1, 16, 32))
    with OTPlanSession(p_fp16, device="cuda") as sess_ok:
        _ = sess_ok.run_dynamic(rng.standard_normal((1, 16, 32)).astype(np.float32))
    st_ok = of.cuda_vision_tc_stats()
    assert st_ok["linear_tc_calls"] == 1
    assert st_ok["fp16_tc_calls"] == 1
    assert st_ok["patch_tc_calls"] == 0

    # 5. GDN scalar fallback early exit (upload OOM -> crt_gated_deltanet_scalar_seq_forward returns 0) must record 0 calls
    of.cuda_gdn_wy_reset_stats()
    assert hasattr(cuda_lib, "gated_deltanet_chunk_wy_forward")
    gdn_t = 1
    gdn_hk, gdn_hv, gdn_dk, gdn_dv, gdn_k = 1, 1, 16, 16, 4
    gdn_cqkv = 2 * gdn_hk * gdn_dk + gdn_hv * gdn_dv
    dummy_buf = np.zeros((gdn_cqkv * gdn_k,), dtype=np.float32)
    sh_qkv = (ctypes.c_int * 3)(1, gdn_t, gdn_cqkv)
    sh_z = (ctypes.c_int * 3)(1, gdn_t, gdn_hv * gdn_dv)
    sh_g = (ctypes.c_int * 3)(1, gdn_t, gdn_hv)
    sh_cw = (ctypes.c_int * 2)(gdn_cqkv, gdn_k)
    sh_al = (ctypes.c_int * 1)(gdn_hv)
    sh_nw = (ctypes.c_int * 1)(gdn_dv)
    tqkv_oom = nn.CTensor(dummy_buf.ctypes.data, sh_qkv, 3, 1 << 41, nn.DTYPE_MAP["float32"])
    tz = nn.CTensor(dummy_buf.ctypes.data, sh_z, 3, gdn_hv * gdn_dv, nn.DTYPE_MAP["float32"])
    tbg = nn.CTensor(dummy_buf.ctypes.data, sh_g, 3, gdn_hv, nn.DTYPE_MAP["float32"])
    tag = nn.CTensor(dummy_buf.ctypes.data, sh_g, 3, gdn_hv, nn.DTYPE_MAP["float32"])
    tcw = nn.CTensor(dummy_buf.ctypes.data, sh_cw, 2, gdn_cqkv * gdn_k, nn.DTYPE_MAP["float32"])
    tal = nn.CTensor(dummy_buf.ctypes.data, sh_al, 1, gdn_hv, nn.DTYPE_MAP["float32"])
    tnw = nn.CTensor(dummy_buf.ctypes.data, sh_nw, 1, gdn_dv, nn.DTYPE_MAP["float32"])
    tout = nn.CTensor(dummy_buf.ctypes.data, sh_z, 3, gdn_hv * gdn_dv, nn.DTYPE_MAP["float32"])
    cuda_lib.gated_deltanet_chunk_wy_forward.argtypes = (
        [ctypes.POINTER(nn.CTensor)] * 14
        + [ctypes.c_int] * 5
        + [ctypes.c_float]
        + [ctypes.c_int] * 2
    )
    cuda_lib.gated_deltanet_chunk_wy_forward(
        ctypes.byref(tqkv_oom), ctypes.byref(tz), ctypes.byref(tbg), ctypes.byref(tag),
        ctypes.byref(tcw), None, ctypes.byref(tal), None, ctypes.byref(tnw),
        None, None, ctypes.byref(tout), None, None,
        gdn_hk, gdn_hv, gdn_dk, gdn_dv, gdn_k, 1e-6, 16, 1,
    )
    st_gdn = of.cuda_gdn_wy_stats()
    assert st_gdn["total_calls"] == 0
    assert st_gdn["scalar_seq_calls"] == 0


def test_bug14_acceptance_gate_counterexamples_and_cli_semantics(
    tmp_path: Path, _phase24_isolated_cuda_sim: Path
):
    from orinflow.orin_profiler import evaluate_orin_acceptance_gates
    from tools.orin_multimodal_profile import _format_table

    def _base_real_cuda_report():
        return {
            "version": "1.0.0",
            "abi_version": 13,
            "device": "cuda",
            "orin_profile": "agx_orin_64gb",
            "workload_provenance": {
                "weight_source": "real",
                "sample_source": "real",
            },
            "environment": {
                "host_machine": "aarch64",
                "is_aarch64": True,
                "sysfs_override_active": False,
                "is_tegra_orin": True,
                "verified_orin_hardware": True,
                "l4t_release": "R36.4.3",
                "inferred_orin_profile": "agx_orin_64gb",
                "cuda_backend_available": True,
                "cuda_backend_simulated": False,
            },
            "stages": [{"name": "s1", "category": "test", "latency_ms": 1.0}],
            "qwen_vl_hybrid_mtp": {
                "vision_quant_mode": "int4_awq_hadamard",
                "vision_standalone_ms": 1.0,
                "ttft_ms": 1.0,
                "decode_tokens_per_sec": 10.0,
                "itl_p50_ms": 1.0,
                "itl_p95_ms": 1.0,
                "mtp_acceptance_rate": 1.0,
                "vision_resident_bytes_decode": 0,
                "lossless_mtp_verified": True,
            },
            "uma_summary": {
                "uma_budget_bytes": 10000,
                "sum_all_workloads_footprint_bytes": 10000,
                "peak": {"runtime_peak_resident_bytes": 5000, "pressure": "nominal"},
            },
            "operator_hotspots": [
                {"opcode": i, "name": f"Op{i}", "calls": 2, "total_ms": 1.0, "share_pct": 25.0, "avg_us": 500.0}
                for i in range(4)
            ],
            "kernel_telemetry": {
                "vision_tc": {"available": True, "linear_tc_calls": 4, "patch_tc_calls": 1, "fp16_tc_calls": 4, "bf16_tc_calls": 0, "fp32_calls": 0},
                "gdn_wy": {"available": True, "total_calls": 4, "wy_fp16_tc_calls": 4, "wy_bf16_tc_calls": 0, "scalar_seq_calls": 0},
                "nsa_int4": {"available": True, "int4_paged_decode_calls": 4, "last_effective_tc_mode": 1},
                "cuda_runtime": {"available": True, "simulated": False},
                "target_completion_verified": False,
            },
        }

    # Counterexample A: submission/counters alone without S5 completion proof -> not_tested, orin_hardware_passed=False
    r = _base_real_cuda_report()
    acc = evaluate_orin_acceptance_gates(r)
    assert acc["functional_smoke_passed"] is True
    assert acc["gate_statuses"]["tensor_core_telemetries_active"] == "not_tested"
    assert acc["gates"]["tensor_core_telemetries_active"] is False
    assert acc["orin_hardware_passed"] is False

    # Counterexample A2: malformed/string completion evidence cannot certify.
    for bad_completion in ("false", "true", 1, 0):
        r = _base_real_cuda_report()
        r["kernel_telemetry"]["target_completion_verified"] = bad_completion
        acc = evaluate_orin_acceptance_gates(r)
        assert acc["gate_statuses"]["tensor_core_telemetries_active"] == "fail"
        assert acc["orin_hardware_passed"] is False

    # Counterexample B: patch-only or FP32 linear + FP16 patch -> fail
    for vtc_case in (
        {"available": True, "linear_tc_calls": 0, "patch_tc_calls": 2, "fp16_tc_calls": 0, "bf16_tc_calls": 0, "fp32_calls": 0},
        {"available": True, "linear_tc_calls": 4, "patch_tc_calls": 2, "fp16_tc_calls": 0, "bf16_tc_calls": 0, "fp32_calls": 4},
    ):
        r = _base_real_cuda_report()
        r["kernel_telemetry"]["vision_tc"] = vtc_case
        acc = evaluate_orin_acceptance_gates(r)
        assert acc["gate_statuses"]["tensor_core_telemetries_active"] == "fail"
        assert acc["orin_hardware_passed"] is False

    # Counterexample C: missing GDN, scalar-only GDN, missing NSA INT4, or FP32-fallback NSA INT4 -> fail
    for mut in (
        lambda rep: rep["kernel_telemetry"]["gdn_wy"].update({"total_calls": 0, "wy_fp16_tc_calls": 0}),
        lambda rep: rep["kernel_telemetry"]["gdn_wy"].update({"total_calls": 4, "wy_fp16_tc_calls": 0, "wy_bf16_tc_calls": 0, "scalar_seq_calls": 4}),
        lambda rep: rep["kernel_telemetry"]["nsa_int4"].update({"int4_paged_decode_calls": 0}),
        lambda rep: rep["kernel_telemetry"]["nsa_int4"].update({"last_effective_tc_mode": 3}),
    ):
        r = _base_real_cuda_report()
        mut(r)
        acc = evaluate_orin_acceptance_gates(r)
        assert acc["gate_statuses"]["tensor_core_telemetries_active"] == "fail"
        assert acc["orin_hardware_passed"] is False

    # Counterexample D: real weights + synthetic random sample -> real_workload_evidence=not_tested
    r = _base_real_cuda_report()
    r["workload_provenance"]["sample_source"] = "synthetic_random"
    acc = evaluate_orin_acceptance_gates(r)
    assert acc["gate_statuses"]["real_workload_evidence"] == "not_tested"
    assert acc["orin_hardware_passed"] is False

    # Counterexample E: desktop x86 non-simulated CUDA (e.g. RTX 4060 sm_89) -> orin_platform_verified=fail
    r = _base_real_cuda_report()
    r["environment"].update({"host_machine": "x86_64", "is_aarch64": False, "is_tegra_orin": False, "verified_orin_hardware": False, "inferred_orin_profile": "unknown"})
    acc = evaluate_orin_acceptance_gates(r)
    assert acc["gate_statuses"]["orin_platform_verified"] == "fail"
    assert acc["orin_hardware_passed"] is False

    # Counterexample E2: contradictory x86_64/non-Tegra flags cannot pass merely by setting True fields.
    r = _base_real_cuda_report()
    r["environment"].update({"host_machine": "x86_64", "is_aarch64": False, "is_tegra_orin": False})
    r["kernel_telemetry"]["target_completion_verified"] = True
    acc = evaluate_orin_acceptance_gates(r)
    assert acc["gate_statuses"]["orin_platform_verified"] == "fail"
    assert acc["orin_hardware_passed"] is False

    # Counterexample E3: cleared/missing UMA peak is not zero pass; unavailable telemetry is not_tested.
    r = _base_real_cuda_report()
    r["uma_summary"]["peak"] = {}
    r["kernel_telemetry"]["vision_tc"].pop("available")
    r["environment"]["cuda_backend_simulated"] = "false"
    acc = evaluate_orin_acceptance_gates(r)
    assert acc["gate_statuses"]["uma_budget_respected"] == "not_tested"
    assert acc["gate_statuses"]["exclusive_hotswap_residency_bounded"] == "not_tested"
    assert acc["gate_statuses"]["tensor_core_telemetries_active"] == "not_tested"
    assert acc["orin_hardware_passed"] is False

    # Counterexample E4: missing workload provenance -> not_tested, not pass.
    r = _base_real_cuda_report()
    r.pop("workload_provenance")
    acc = evaluate_orin_acceptance_gates(r)
    assert acc["gate_statuses"]["real_workload_evidence"] == "not_tested"
    assert acc["orin_hardware_passed"] is False

    # R3-G: real source labels require concrete artifact identity evidence.
    r = _base_real_cuda_report()
    r["kernel_telemetry"]["target_completion_verified"] = True
    acc = evaluate_orin_acceptance_gates(r)
    assert acc["functional_smoke_passed"] is True
    assert acc["gate_statuses"]["tensor_core_telemetries_active"] == "pass"
    assert acc["gate_statuses"]["real_workload_evidence"] == "not_tested"
    assert acc["orin_hardware_passed"] is False

    r = _base_real_cuda_report()
    r["kernel_telemetry"]["target_completion_verified"] = True
    r["workload_provenance"].update(
        weight_artifacts={"qwen_vl_bundle": "synthetic", "dinov3_plan": "synthetic", "sam2_bundle": "synthetic"},
        sample_artifacts={"image": "synthetic_random", "video": "synthetic_random"},
    )
    acc = evaluate_orin_acceptance_gates(r)
    assert acc["gate_statuses"]["real_workload_evidence"] == "fail"
    assert acc["orin_hardware_passed"] is False

    valid_weight_artifacts = {
        "qwen_vl_bundle": "/models/qwen_bundle",
        "dinov3_plan": "/models/dinov3.otplan",
        "sam2_bundle": "/models/sam2_bundle",
    }
    valid_sample_artifacts = {
        "image": {"path": "/data/fake_news_detection/real/image.png", "sha256": "a" * 64, "shape": [1, 1, 3]},
        "video": {"path": "/samples/video.npy", "sha256": "b" * 64, "shape": [2, 1, 1, 3]},
    }

    r = _base_real_cuda_report()
    r["kernel_telemetry"]["target_completion_verified"] = True
    r["workload_provenance"].update(
        weight_artifacts=valid_weight_artifacts,
        sample_artifacts=valid_sample_artifacts,
    )
    acc = evaluate_orin_acceptance_gates(r)
    assert acc["gate_statuses"]["real_workload_evidence"] == "pass"
    assert acc["orin_hardware_passed"] is True

    def _with_artifact_edit(edit):
        rep = _base_real_cuda_report()
        rep["kernel_telemetry"]["target_completion_verified"] = True
        rep["workload_provenance"].update(
            weight_artifacts=dict(valid_weight_artifacts),
            sample_artifacts={
                "image": dict(valid_sample_artifacts["image"]),
                "video": dict(valid_sample_artifacts["video"]),
            },
        )
        edit(rep["workload_provenance"])
        return evaluate_orin_acceptance_gates(rep)

    for edit in (
        lambda p: p["weight_artifacts"].__setitem__("dinov3_plan", {}),
        lambda p: p["weight_artifacts"].__setitem__("sam2_bundle", ""),
        lambda p: p["weight_artifacts"].__setitem__("sam2_bundle", 1),
        lambda p: p["weight_artifacts"].__setitem__("sam2_bundle", "synthetic"),
        lambda p: p["sample_artifacts"].__setitem__("image", {}),
        lambda p: p["sample_artifacts"].__setitem__("video", "real"),
        lambda p: p["sample_artifacts"]["image"].__setitem__("path", " "),
        lambda p: p["sample_artifacts"]["image"].__setitem__("sha256", "?"),
        lambda p: p["sample_artifacts"]["image"].__setitem__("sha256", "z" * 64),
    ):
        acc = _with_artifact_edit(edit)
        assert acc["gate_statuses"]["real_workload_evidence"] == "fail"
        assert acc["orin_hardware_passed"] is False

    def _all_placeholders(p):
        for key in p["weight_artifacts"]:
            p["weight_artifacts"][key] = {}
        for key in p["sample_artifacts"]:
            p["sample_artifacts"][key] = "real"

    acc = _with_artifact_edit(_all_placeholders)
    assert acc["gate_statuses"]["real_workload_evidence"] == "fail"
    assert acc["orin_hardware_passed"] is False

    acc = _with_artifact_edit(lambda p: p.pop("sample_artifacts"))
    assert acc["gate_statuses"]["real_workload_evidence"] == "not_tested"
    assert acc["orin_hardware_passed"] is False

    r = _base_real_cuda_report()
    r["kernel_telemetry"]["target_completion_verified"] = True
    r["workload_provenance"].update(
        weight_artifacts={
            "qwen_vl_bundle": "/models/qwen_bundle",
            "dinov3_plan": "/models/dinov3.otplan",
            "sam2_bundle": "/models/sam2_bundle",
        },
        sample_artifacts={
            "image": {"path": "/samples/image.png", "sha256": "a" * 64, "shape": [1, 1, 3]},
            "video": {"path": "/samples/video.npy", "sha256": "b" * 64, "shape": [2, 1, 1, 3]},
        },
    )
    r["device"] = "cuda_simulated"
    acc = evaluate_orin_acceptance_gates(r)
    assert acc["gate_statuses"]["orin_platform_verified"] == "fail"
    assert acc["orin_hardware_passed"] is False

    # Counterexample F: explicit failure renders FAIL (never PASS) in table formatter
    r = _base_real_cuda_report()
    r["qwen_vl_hybrid_mtp"]["lossless_mtp_verified"] = False
    r["acceptance"] = evaluate_orin_acceptance_gates(r)
    assert r["acceptance"]["gate_statuses"]["lossless_mtp_speculative_parity"] == "fail"
    assert r["acceptance"]["all_passed"] is False
    tbl = _format_table(r)
    assert "lossless_mtp_speculative_parity         : FAIL" in tbl
    assert "Functional Smoke: FAIL" in tbl

    # Counterexample G: CLI --probe-only mutually exclusive with --require-pass & --require-orin-hardware (exit 2)
    for flag in ("--require-pass", "--require-orin-hardware"):
        res_mutex = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools/orin_multimodal_profile.py"), "--device", "cpu", "--probe-only", flag],
            cwd=str(REPO_ROOT),
            env=_clean_compiler_env(),
            capture_output=True,
            text=True,
        )
        assert res_mutex.returncode == 2

    # Counterexample H: CLI --device cpu --require-pass exits 0 (N/A hardware), --require-orin-hardware exits 1, --skip-lossless-check exits 1
    cpu_ok = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools/orin_multimodal_profile.py"), "--device", "cpu", "--max-new-tokens", "2", "--require-pass"],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        capture_output=True,
        text=True,
    )
    assert cpu_ok.returncode == 0
    assert "tensor_core_telemetries_active          : N/A" in cpu_ok.stdout
    assert "Orin Hardware: FAIL" in cpu_ok.stdout

    cpu_hw = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools/orin_multimodal_profile.py"), "--device", "cpu", "--max-new-tokens", "2", "--require-orin-hardware"],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        capture_output=True,
        text=True,
    )
    assert cpu_hw.returncode != 0

    skip_json = tmp_path / "skip_lossless.json"
    cpu_skip = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "tools/orin_multimodal_profile.py"),
            "--device", "cpu", "--max-new-tokens", "2", "--skip-lossless-check",
            "--json", str(skip_json), "--require-pass",
        ],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        capture_output=True,
        text=True,
    )
    assert cpu_skip.returncode != 0
    assert "lossless_mtp_speculative_parity         : NOT_TESTED" in cpu_skip.stdout
    skip_rep = json.loads(skip_json.read_text(encoding="utf-8"))
    assert skip_rep["qwen_vl_hybrid_mtp"]["lossless_mtp_verified"] is None
    assert skip_rep["acceptance"]["gate_statuses"]["lossless_mtp_speculative_parity"] == "not_tested"
    assert skip_rep["acceptance"]["gates"]["lossless_mtp_speculative_parity"] is False
    assert skip_rep["acceptance"]["orin_hardware_passed"] is False

    # Counterexample I: Real media samples vs synthetic samples provenance
    img_npy = tmp_path / "sample_img.npy"
    vid_npy = tmp_path / "sample_vid.npy"
    np.save(img_npy, np.full((64, 64, 3), 127, dtype=np.uint8))
    np.save(vid_npy, np.full((2, 64, 64, 3), 64, dtype=np.uint8))
    rep_real_s = of.profile_multimodal_e2e_chain(
        device="cpu", max_new_tokens=2, image_sample_path=img_npy, video_sample_path=vid_npy
    )
    assert rep_real_s["workload_provenance"]["sample_source"] == "real"
    assert rep_real_s["workload_provenance"]["weight_source"] == "synthetic"
    assert len(rep_real_s["workload_provenance"]["sample_artifacts"]["image"]["sha256"]) == 64
    assert len(rep_real_s["workload_provenance"]["sample_artifacts"]["video"]["sha256"]) == 64

    # Counterexample J: orinflow.cli profile --require-orin-hardware fails on CPU
    cli_hw = subprocess.run(
        [sys.executable, "-m", "orinflow.cli", "profile", "--device", "cpu", "--max-new-tokens", "2", "--require-orin-hardware", "--json"],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        capture_output=True,
        text=True,
    )
    assert cli_hw.returncode != 0
    cli_rep = json.loads(cli_hw.stdout)
    assert cli_rep["acceptance"]["functional_smoke_passed"] is True
    assert cli_rep["acceptance"]["orin_hardware_passed"] is False
