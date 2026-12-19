from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
import threading
import time
import numpy as np

import nn
from nn.cuda_backend import (
    cuda_gdn_wy_reset_stats,
    cuda_gdn_wy_stats,
    cuda_is_available,
    cuda_is_integrated_uma,
    cuda_is_simulated,
    cuda_nsa_int4_reset_stats,
    cuda_nsa_int4_stats,
    cuda_nsa_reset_stats,
    cuda_nsa_stats,
    cuda_runtime_stats,
    cuda_vision_tc_reset_stats,
    cuda_vision_tc_stats,
    load_cuda_backend,
)
from nn.dinov3_sam2 import (
    DinoV3FeatureSession,
    Sam2VideoSession,
    export_dinov3_to_otplan,
    export_sam2_pipeline_to_otplan_bundle,
)
from nn.qwen_vl_hybrid_mtp import (
    QwenVLHybridMTPSession,
    build_synthetic_qwen3_8_vl_hybrid_checkpoint,
    export_qwen_vl_hybrid_mtp_bundle,
)
from nn.qwen_vl_tower import (
    QWEN_IMAGE_TOKEN_ID,
    QWEN_VIDEO_TOKEN_ID,
    QWEN_VISION_END_ID,
    QWEN_VISION_START_ID,
    QwenVLMediaProcessor,
)
from orinflow.benchmark import ORIN_HARDWARE_PROFILES
from orinflow.vision_benchmark import _build_dinov3_outlier_weights, _build_sam2_outlier_weights


UMA_PRESSURE_NAMES = {
    0: "nominal",
    1: "elevated",
    2: "high",
    3: "critical",
}


def _resolve_raw_backend_lib(device: str = "auto"):
    spec = str(device or "auto").strip().lower()
    if spec == "auto":
        use_cuda = cuda_is_available()
    elif spec.startswith("cuda"):
        use_cuda = True
    else:
        use_cuda = False
    if use_cuda:
        lib = load_cuda_backend()
        if lib is None:
            raise RuntimeError("CUDA backend requested for profiler/UMA probe, but tensor_ops_cuda.so is not loaded")
        effective_dev = "cuda"
    else:
        lib = nn.Ops._get_lib()
        effective_dev = "cpu"
    _bind_p24_abi(lib)
    return lib, effective_dev


def _bind_p24_abi(lib) -> None:
    if getattr(lib, "_p24_abi_bound", False):
        return
    if hasattr(lib, "otplan_uma_reset_peak"):
        lib.otplan_uma_reset_peak.argtypes = []
        lib.otplan_uma_reset_peak.restype = None
    if hasattr(lib, "otplan_uma_sample_watermark"):
        lib.otplan_uma_sample_watermark.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.otplan_uma_sample_watermark.restype = None
    if hasattr(lib, "otplan_profiler_set_enabled"):
        lib.otplan_profiler_set_enabled.argtypes = [ctypes.c_int]
        lib.otplan_profiler_set_enabled.restype = None
    if hasattr(lib, "otplan_profiler_is_enabled"):
        lib.otplan_profiler_is_enabled.argtypes = []
        lib.otplan_profiler_is_enabled.restype = ctypes.c_int
    if hasattr(lib, "otplan_profiler_reset"):
        lib.otplan_profiler_reset.argtypes = []
        lib.otplan_profiler_reset.restype = None
    if hasattr(lib, "otplan_profiler_get_op_stats"):
        lib.otplan_profiler_get_op_stats.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int,
        ]
        lib.otplan_profiler_get_op_stats.restype = ctypes.c_int
    if hasattr(lib, "otplan_opcode_name"):
        lib.otplan_opcode_name.argtypes = [ctypes.c_int]
        lib.otplan_opcode_name.restype = ctypes.c_char_p
    lib._p24_abi_bound = True


def classify_uma_pressure(watermark: dict, uma_budget_bytes: int = 0) -> tuple[int, str, float]:
    act_res = int(watermark.get("runtime_active_resident_bytes", 0))
    dev_cur = int(watermark.get("device_alloc_current_bytes", 0))
    used = act_res + dev_cur
    cap = int(uma_budget_bytes)
    if cap <= 0:
        tot = int(watermark.get("sys_mem_total_bytes", 0))
        avail = int(watermark.get("sys_mem_available_bytes", 0))
        if tot <= 0:
            return 0, "nominal", 0.0
        cap = tot
        sys_used = (tot - avail) if tot > avail else int(watermark.get("proc_rss_bytes", 0))
        if sys_used > used:
            used = sys_used
    ratio = float(used) / float(max(1, cap))
    if ratio >= 0.95:
        code = 3
    elif ratio >= 0.85:
        code = 2
    elif ratio >= 0.70:
        code = 1
    else:
        code = 0
    return code, UMA_PRESSURE_NAMES[code], round(ratio, 6)


def reset_uma_peak(device: str = "auto") -> None:
    lib, _ = _resolve_raw_backend_lib(device)
    if hasattr(lib, "otplan_uma_reset_peak"):
        lib.otplan_uma_reset_peak()


def sample_uma_watermark(device: str = "auto", uma_budget_bytes: int = 0) -> dict:
    lib, eff_dev = _resolve_raw_backend_lib(device)
    u16 = (ctypes.c_uint64 * 16)()
    i10 = (ctypes.c_int * 10)()
    if hasattr(lib, "otplan_uma_sample_watermark"):
        lib.otplan_uma_sample_watermark(u16, i10)
    l4t_maj = int(i10[2])
    l4t_rev10 = int(i10[3])
    l4t_str = f"R{l4t_maj}.{l4t_rev10 // 10}.{l4t_rev10 % 10}" if l4t_maj > 0 else "non-l4t"
    wm = {
        "backend_device": eff_dev,
        "sys_mem_total_bytes": int(u16[0]),
        "sys_mem_available_bytes": int(u16[1]),
        "sys_page_cache_bytes": int(u16[2]),
        "sys_cma_free_bytes": int(u16[3]),
        "proc_rss_bytes": int(u16[4]),
        "proc_hwm_bytes": int(u16[5]),
        "proc_rss_anon_bytes": int(u16[6]),
        "proc_rss_file_bytes": int(u16[7]),
        "runtime_active_resident_bytes": int(u16[8]),
        "runtime_peak_resident_bytes": int(u16[9]),
        "runtime_parked_mmap_bytes": int(u16[10]),
        "device_alloc_current_bytes": int(u16[11]),
        "device_alloc_peak_bytes": int(u16[12]),
        "uma_mapped_current_bytes": int(u16[13]),
        "uma_mapped_peak_bytes": int(u16[14]),
        "uma_zero_copy_hits": int(u16[15]),
        "is_tegra_orin": bool(i10[0]),
        "is_integrated_uma": bool(i10[1]),
        "l4t_major": l4t_maj,
        "l4t_rev_x10": l4t_rev10,
        "l4t_release": l4t_str,
        "active_sessions": int(i10[4]),
        "hibernated_sessions": int(i10[5]),
        "gpu_freq_mhz": int(i10[6]),
        "soc_temp_mc": int(i10[7]),
        "soc_temp_celsius": round(float(i10[7]) / 1000.0, 2),
        "vdd_in_power_mw": int(i10[8]),
        "vdd_in_power_watts": round(float(i10[8]) / 1000.0, 3),
        "h2d_fallback_transfers": int(i10[9]),
    }
    p_code, p_name, util = classify_uma_pressure(wm, uma_budget_bytes=uma_budget_bytes)
    wm["pressure_code"] = p_code
    wm["pressure"] = p_name
    wm["uma_budget_bytes"] = int(uma_budget_bytes)
    wm["budget_utilization"] = util
    return wm


def set_operator_profiler(enabled: bool, device: str = "auto") -> None:
    lib, _ = _resolve_raw_backend_lib(device)
    if hasattr(lib, "otplan_profiler_set_enabled"):
        lib.otplan_profiler_set_enabled(1 if enabled else 0)


def is_operator_profiler_enabled(device: str = "auto") -> bool:
    lib, _ = _resolve_raw_backend_lib(device)
    if hasattr(lib, "otplan_profiler_is_enabled"):
        return bool(lib.otplan_profiler_is_enabled())
    return False


def reset_operator_profiler(device: str = "auto") -> None:
    lib, _ = _resolve_raw_backend_lib(device)
    if hasattr(lib, "otplan_profiler_reset"):
        lib.otplan_profiler_reset()


def collect_operator_hotspots(device: str = "auto", top_k: int | None = None) -> list[dict]:
    lib, _ = _resolve_raw_backend_lib(device)
    if not hasattr(lib, "otplan_profiler_get_op_stats"):
        return []
    cap = 128
    calls = (ctypes.c_uint64 * cap)()
    tot_ns = (ctypes.c_uint64 * cap)()
    max_ns = (ctypes.c_uint64 * cap)()
    n = int(lib.otplan_profiler_get_op_stats(calls, tot_ns, max_ns, cap))
    grand_ns = sum(int(tot_ns[i]) for i in range(n) if int(calls[i]) > 0)
    entries = []
    for i in range(n):
        c = int(calls[i])
        if c <= 0:
            continue
        tns = int(tot_ns[i])
        mns = int(max_ns[i])
        raw_name = lib.otplan_opcode_name(i) if hasattr(lib, "otplan_opcode_name") else None
        op_name = raw_name.decode("utf-8", errors="replace") if raw_name else f"Op_{i}"
        entries.append(
            {
                "opcode": i,
                "name": op_name,
                "calls": c,
                "total_ns": tns,
                "total_ms": round(float(tns) / 1e6, 4),
                "avg_us": round(float(tns) / (1e3 * float(c)), 3),
                "max_us": round(float(mns) / 1e3, 3),
                "share_pct": round(100.0 * float(tns) / float(max(1, grand_ns)), 2),
            }
        )
    entries.sort(key=lambda e: (-e["total_ns"], e["opcode"]))
    if top_k is not None and top_k > 0:
        return entries[: int(top_k)]
    return entries


def probe_jetpack6_environment(device: str = "auto") -> dict:
    wm = sample_uma_watermark(device=device)
    mach = platform.machine().lower()
    tot_gb = float(wm["sys_mem_total_bytes"]) / float(1024 ** 3)
    inferred_profile = "orin_nano_8gb"
    if tot_gb >= 45.0:
        inferred_profile = "agx_orin_64gb"
    elif tot_gb >= 24.0:
        inferred_profile = "agx_orin_32gb"
    elif tot_gb >= 12.0:
        inferred_profile = "orin_nx_16gb"

    trt_inc = None
    sysroot = os.environ.get("ORINFLOW_SYSROOT", "")
    for cand in (
        f"{sysroot}/usr/include/aarch64-linux-gnu" if sysroot else "",
        "/usr/include/aarch64-linux-gnu",
        "/usr/include/x86_64-linux-gnu",
        "/usr/local/tensorrt/include",
    ):
        if cand and Path(cand, "NvInfer.h").is_file():
            trt_inc = cand
            break

    return {
        "framework": "OrinFlow",
        "version": "1.0.0",
        "abi_version": 13,
        "host_machine": mach,
        "is_aarch64": mach in {"aarch64", "arm64"},
        "is_tegra_orin": wm["is_tegra_orin"],
        "is_jetpack6_l4t_r36": wm["l4t_major"] == 36,
        "l4t_release": wm["l4t_release"],
        "inferred_orin_profile": inferred_profile,
        "orin_spec": ORIN_HARDWARE_PROFILES[inferred_profile],
        "cuda_backend_available": cuda_is_available(),
        "cuda_backend_simulated": cuda_is_simulated(),
        "cuda_integrated_uma": cuda_is_integrated_uma() or wm["is_integrated_uma"],
        "nvcc_path": shutil.which("nvcc"),
        "cross_gcc_path": shutil.which("aarch64-linux-gnu-gcc"),
        "tensorrt_include_dir": trt_inc,
        "uma_watermark": wm,
    }


class OrinUmaMonitor:
    def __init__(
        self,
        *,
        device: str = "auto",
        uma_budget_bytes: int = 0,
        sample_interval_ms: int = 5,
    ):
        self.device = device
        self.uma_budget_bytes = int(uma_budget_bytes)
        self.sample_interval_ms = max(1, int(sample_interval_ms))
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._phase = "init"
        self._t0_ns = time.perf_counter_ns()
        self._points: list[dict] = []
        self._peak: dict = {}
        self.pressure_alert_count = 0

    def reset(self) -> None:
        with self._lock:
            reset_uma_peak(device=self.device)
            self._points.clear()
            self._peak = {}
            self.pressure_alert_count = 0
            self._t0_ns = time.perf_counter_ns()

    def sample_now(self, phase_tag: str | None = None) -> dict:
        wm = sample_uma_watermark(device=self.device, uma_budget_bytes=self.uma_budget_bytes)
        ts_us = round(float(time.perf_counter_ns() - self._t0_ns) / 1000.0, 2)
        with self._lock:
            if phase_tag:
                self._phase = str(phase_tag)
            pt = {"timestamp_us": ts_us, "phase": self._phase, "watermark": wm}
            self._points.append(pt)
            if wm["pressure_code"] >= 2:
                self.pressure_alert_count += 1
            self._update_peak_locked(wm)
        return wm

    def mark_phase(self, phase_tag: str) -> dict:
        return self.sample_now(phase_tag=phase_tag)

    def _update_peak_locked(self, wm: dict) -> None:
        if not self._peak:
            self._peak = dict(wm)
            return
        for k in (
            "sys_mem_total_bytes",
            "proc_rss_bytes",
            "proc_hwm_bytes",
            "proc_rss_anon_bytes",
            "proc_rss_file_bytes",
            "runtime_active_resident_bytes",
            "runtime_peak_resident_bytes",
            "runtime_parked_mmap_bytes",
            "device_alloc_current_bytes",
            "device_alloc_peak_bytes",
            "uma_mapped_current_bytes",
            "uma_mapped_peak_bytes",
            "uma_zero_copy_hits",
            "gpu_freq_mhz",
            "soc_temp_mc",
            "soc_temp_celsius",
            "vdd_in_power_mw",
            "vdd_in_power_watts",
            "h2d_fallback_transfers",
            "pressure_code",
            "budget_utilization",
        ):
            if wm.get(k, 0) > self._peak.get(k, 0):
                self._peak[k] = wm[k]
        if wm.get("sys_mem_available_bytes", 0) > 0:
            cur_min = self._peak.get("sys_mem_available_bytes", 0)
            if cur_min <= 0 or wm["sys_mem_available_bytes"] < cur_min:
                self._peak["sys_mem_available_bytes"] = wm["sys_mem_available_bytes"]
        self._peak["pressure"] = UMA_PRESSURE_NAMES.get(int(self._peak.get("pressure_code", 0)), "nominal")
        self._peak["is_tegra_orin"] = bool(self._peak.get("is_tegra_orin") or wm.get("is_tegra_orin"))
        self._peak["is_integrated_uma"] = bool(self._peak.get("is_integrated_uma") or wm.get("is_integrated_uma"))
        if wm.get("l4t_major", 0) > 0:
            self._peak["l4t_major"] = wm["l4t_major"]
            self._peak["l4t_rev_x10"] = wm["l4t_rev_x10"]
            self._peak["l4t_release"] = wm["l4t_release"]

    def start_background(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self.sample_now()

        def _loop():
            iv_s = float(self.sample_interval_ms) / 1000.0
            while not self._stop_evt.wait(iv_s):
                try:
                    self.sample_now()
                except Exception:
                    break

        self._thread = threading.Thread(target=_loop, name="orinflow-uma-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def peak_snapshot(self) -> dict:
        with self._lock:
            return dict(self._peak)

    def timeline(self) -> list[dict]:
        with self._lock:
            return list(self._points)

    def __enter__(self) -> OrinUmaMonitor:
        self.reset()
        self.start_background()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.stop()
        self.sample_now("done")
        return False


def export_perfetto_trace_json(
    out_path: str | Path,
    *,
    stage_spans: list[dict],
    uma_timeline: list[dict],
    op_hotspots: list[dict] | None = None,
) -> Path:
    dst = Path(out_path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    events = [
        {"name": "process_name", "ph": "M", "pid": 1, "tid": 1, "args": {"name": "OrinFlow 1.0 Multimodal Pipeline"}},
        {"name": "thread_name", "ph": "M", "pid": 1, "tid": 1, "args": {"name": "Multimodal Stages"}},
        {"name": "thread_name", "ph": "M", "pid": 1, "tid": 2, "args": {"name": "UMA Memory & Power Counters"}},
    ]
    for sp in stage_spans:
        events.append(
            {
                "name": str(sp["name"]),
                "cat": str(sp.get("category", "pipeline")),
                "ph": "X",
                "pid": 1,
                "tid": 1,
                "ts": round(float(sp["start_us"]), 2),
                "dur": round(max(0.1, float(sp["duration_us"])), 2),
                "args": dict(sp.get("args") or {}),
            }
        )
    for pt in uma_timeline:
        wm = pt["watermark"]
        events.append(
            {
                "name": "UMA Memory (MB)",
                "cat": "uma",
                "ph": "C",
                "pid": 1,
                "tid": 2,
                "ts": round(float(pt["timestamp_us"]), 2),
                "args": {
                    "active_resident_mb": round(float(wm["runtime_active_resident_bytes"]) / (1024.0 * 1024.0), 4),
                    "parked_mmap_mb": round(float(wm["runtime_parked_mmap_bytes"]) / (1024.0 * 1024.0), 4),
                    "device_alloc_mb": round(float(wm["device_alloc_current_bytes"]) / (1024.0 * 1024.0), 4),
                    "proc_rss_mb": round(float(wm["proc_rss_bytes"]) / (1024.0 * 1024.0), 4),
                },
            }
        )
        if wm.get("vdd_in_power_mw", 0) > 0 or wm.get("soc_temp_mc", 0) > 0:
            events.append(
                {
                    "name": "Orin SoC Power/Thermal",
                    "cat": "hwmon",
                    "ph": "C",
                    "pid": 1,
                    "tid": 2,
                    "ts": round(float(pt["timestamp_us"]), 2),
                    "args": {
                        "power_w": wm.get("vdd_in_power_watts", 0.0),
                        "temp_c": wm.get("soc_temp_celsius", 0.0),
                        "gpu_mhz": wm.get("gpu_freq_mhz", 0),
                    },
                }
            )
    payload = {
        "displayTimeUnit": "ms",
        "traceEvents": events,
        "orinflow_operator_hotspots": list(op_hotspots or []),
    }
    dst.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dst


def evaluate_orin_acceptance_gates(report: dict) -> dict:
    uma_peak = report["uma_summary"]["peak"]
    budget_b = int(report["uma_summary"]["uma_budget_bytes"])
    total_fp = int(report["uma_summary"]["sum_all_workloads_footprint_bytes"])
    peak_act = int(uma_peak.get("runtime_peak_resident_bytes", 0))
    qvl_stats = report["qwen_vl_hybrid_mtp"]
    op_hotspots = report["operator_hotspots"]
    eff_dev = report["device"]

    gates = {
        "uma_budget_respected": (peak_act <= budget_b) if budget_b > 0 else True,
        "vision_hibernated_zero_decode_bytes": int(qvl_stats["vision_resident_bytes_decode"]) == 0,
        "lossless_mtp_speculative_parity": bool(qvl_stats["lossless_mtp_verified"]),
        "exclusive_hotswap_residency_bounded": (peak_act < int(total_fp * 0.85)) if total_fp > 0 else True,
        "operator_profiler_captured": len(op_hotspots) >= 4 and sum(int(e["calls"]) for e in op_hotspots) > 0,
        "tensor_core_telemetries_active": (
            (
                report["kernel_telemetry"]["vision_tc"].get("linear_tc_calls", 0) > 0
                and report["kernel_telemetry"]["gdn_wy"].get("total_calls", 0) > 0
                and report["kernel_telemetry"]["nsa_int4"].get("int4_paged_decode_calls", 0) > 0
            )
            if eff_dev == "cuda"
            else True
        ),
    }
    return {
        "all_passed": all(gates.values()),
        "gates": gates,
    }


def profile_multimodal_e2e_chain(
    *,
    qwen_vl_bundle_dir: str | Path | None = None,
    dinov3_plan_path: str | Path | None = None,
    sam2_bundle_dir: str | Path | None = None,
    device: str = "auto",
    orin_profile: str = "agx_orin_64gb",
    uma_budget_bytes: int = 0,
    vision_quant_mode: str = "int4_awq_hadamard",
    visual_keep_ratio: float = 0.5,
    max_new_tokens: int = 6,
    spec_k: int = 2,
    verify_lossless: bool = True,
    sample_interval_ms: int = 5,
    chrome_trace_path: str | Path | None = None,
) -> dict:
    if orin_profile not in ORIN_HARDWARE_PROFILES:
        raise ValueError(f"Unknown orin_profile {orin_profile!r}")
    _, eff_dev = _resolve_raw_backend_lib(device)

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        if qwen_vl_bundle_dir is None:
            ckpt_dir = tp / "synth_qwen_vl_ckpt"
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
            qvl_dir = tp / "qwen_vl_bundle"
            export_qwen_vl_hybrid_mtp_bundle(
                ckpt_dir,
                qvl_dir,
                bits=4,
                block_size=32,
                max_seq_len=96,
                max_temporal_frames=4,
                max_image_h=64,
                max_image_w=64,
                visual_keep_ratio=visual_keep_ratio,
                vision_quant_mode=vision_quant_mode,
                vision_quant_group_size=32,
            )
        else:
            qvl_dir = Path(qwen_vl_bundle_dir).expanduser().resolve()

        if dinov3_plan_path is None:
            dino_p = tp / "dinov3_w4a16.otplan"
            w_dino = _build_dinov3_outlier_weights(
                depth=2,
                hidden_size=64,
                num_heads=4,
                intermediate_size=192,
                patch_size=16,
                num_registers=4,
                outlier_scale=10.0,
                seed=20261229,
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
                vision_quant_mode=vision_quant_mode,
                vision_quant_group_size=32,
            )
        else:
            dino_p = Path(dinov3_plan_path).expanduser().resolve()

        if sam2_bundle_dir is None:
            sam2_dir = tp / "sam2_w4a16_bundle"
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
                outlier_scale=10.0,
                seed=20261230,
            )
            export_sam2_pipeline_to_otplan_bundle(
                sam2_dir,
                w_sam,
                image_size=64,
                patch_size=8,
                hidden_dim=64,
                num_heads=4,
                encoder_depth=2,
                mem_attn_depth=2,
                decoder_depth=2,
                vision_quant_mode=vision_quant_mode,
                vision_quant_group_size=32,
            )
        else:
            sam2_dir = Path(sam2_bundle_dir).expanduser().resolve()

        qvl_cfg = json.loads((qvl_dir / "bundle_config.json").read_text(encoding="utf-8"))
        img_h = min(64, int(qvl_cfg.get("max_image_h", 64)))
        img_w = min(64, int(qvl_cfg.get("max_image_w", 64)))

        qvl_disk_bytes = sum(
            (qvl_dir / fn).stat().st_size
            for fn in ("vision.otplan", "model.otplan", "mtp.otplan")
            if (qvl_dir / fn).exists()
        )
        dino_disk_bytes = dino_p.stat().st_size
        sam2_disk_bytes = sum(p.stat().st_size for p in sam2_dir.glob("*.otplan"))

        if eff_dev == "cuda":
            cuda_gdn_wy_reset_stats()
            cuda_nsa_reset_stats()
            cuda_nsa_int4_reset_stats()
            cuda_vision_tc_reset_stats()

        reset_operator_profiler(device=eff_dev)
        set_operator_profiler(True, device=eff_dev)

        stage_spans: list[dict] = []
        t_origin_ns = time.perf_counter_ns()

        def _now_us() -> float:
            return float(time.perf_counter_ns() - t_origin_ns) / 1000.0

        rng = np.random.default_rng(20261231)
        img_u8 = rng.integers(0, 255, size=(img_h, img_w, 3), dtype=np.uint8)
        vid_u8 = [rng.integers(0, 255, size=(img_h, img_w, 3), dtype=np.uint8) for _ in range(2)]
        img_f32 = rng.uniform(0.0, 1.0, size=(img_h, img_w, 3)).astype(np.float32)
        vid_f32 = rng.uniform(0.0, 1.0, size=(2, 3, img_h, img_w)).astype(np.float32)

        eff_budget = int(uma_budget_bytes)
        if eff_budget <= 0:
            eff_budget = int(max(qvl_disk_bytes, dino_disk_bytes, sam2_disk_bytes) * 3.2 + 2 * 1024 * 1024)

        try:
            with OrinUmaMonitor(device=eff_dev, uma_budget_bytes=eff_budget, sample_interval_ms=sample_interval_ms) as mon:
                s0 = _now_us()
                mon.mark_phase("stage1_media_preprocess")
                proc = QwenVLMediaProcessor(
                    patch_size=int(qvl_cfg.get("patch_size", 16)),
                    temporal_patch_size=int(qvl_cfg.get("temporal_patch_size", 2)),
                    spatial_merge_size=int(qvl_cfg.get("spatial_merge_size", 2)),
                )
                img_prep = proc.preprocess_image(img_u8, target_hw=(img_h, img_w))
                _ = proc.preprocess_video(vid_u8, target_hw=(img_h, img_w))
                e0 = _now_us()
                stage_spans.append({"name": "1_media_preprocess", "category": "preprocess", "start_us": s0, "duration_us": e0 - s0})

                qvl_sess = QwenVLHybridMTPSession(
                    qvl_dir,
                    device=eff_dev,
                    enable_uma=(eff_dev == "cuda"),
                    auto_hibernate_vision=True,
                    visual_keep_ratio=visual_keep_ratio,
                )
                try:
                    qvl_fp = (
                        qvl_sess.vision.footprint_bytes
                        + qvl_sess.backbone.footprint_bytes
                        + (qvl_sess.mtp.footprint_bytes if qvl_sess.mtp is not None else 0)
                    )
                    vis_peak_res = int(qvl_sess.vision.active_resident_bytes)
                    mon.mark_phase("stage2_qwen_vl_vision_3d_w4a16")
                    s1 = _now_us()
                    _ = qvl_sess.vision.run_dynamic(img_prep["frames"], img_prep["vit_pos_ids"])
                    e1 = _now_us()
                    stage_spans.append(
                        {
                            "name": "2_qwen_vl_vision_3d_w4a16",
                            "category": "vision_tc",
                            "start_us": s1,
                            "duration_us": e1 - s1,
                            "args": {"vision_quant_mode": qvl_cfg.get("vision_quant_mode", vision_quant_mode)},
                        }
                    )

                    prompt = [
                        10,
                        QWEN_VISION_START_ID,
                        int(qvl_cfg.get("image_token_id", QWEN_IMAGE_TOKEN_ID)),
                        QWEN_VISION_END_ID,
                        12,
                        QWEN_VISION_START_ID,
                        int(qvl_cfg.get("video_token_id", QWEN_VIDEO_TOKEN_ID)),
                        QWEN_VISION_END_ID,
                        15,
                        18,
                    ]
                    mon.mark_phase("stage3_dart_mrope_and_hybrid_prefill")
                    s_ttft = _now_us()
                    burst_lat_ms: list[float] = []
                    mtp_ids: list[int] = []
                    vis_decode_res = vis_peak_res
                    first_tok_us = s_ttft
                    prev_burst_us = s_ttft
                    s_dec_start = s_ttft

                    for idx, ev in enumerate(
                        qvl_sess.stream_generate(
                            prompt,
                            images=[img_f32],
                            videos=[vid_f32],
                            target_hw=(img_h, img_w),
                            max_new_tokens=max_new_tokens,
                            use_mtp=True,
                            spec_k=spec_k,
                        )
                    ):
                        now_u = _now_us()
                        mtp_ids.append(int(ev.token_id))
                        if idx == 0:
                            first_tok_us = now_u
                            vis_decode_res = int(qvl_sess.vision.active_resident_bytes)
                            stage_spans.append(
                                {
                                    "name": "3_dart_mrope_hibernate_and_hybrid_prefill",
                                    "category": "hybrid_prefill",
                                    "start_us": s_ttft,
                                    "duration_us": first_tok_us - s_ttft,
                                    "args": {"vision_resident_after_prefill": vis_decode_res},
                                }
                            )
                            mon.mark_phase("stage4_mtp_spec_decode")
                            s_dec_start = now_u
                            prev_burst_us = now_u
                        elif int(ev.burst_index) == 0:
                            burst_lat_ms.append((now_u - prev_burst_us) / 1000.0)
                            prev_burst_us = now_u

                    e_dec = _now_us()
                    stage_spans.append(
                        {
                            "name": "4_mtp_lossless_spec_decode",
                            "category": "mtp_decode",
                            "start_us": s_dec_start,
                            "duration_us": max(1.0, e_dec - s_dec_start),
                            "args": {"generated_tokens": len(mtp_ids), "spec_k": spec_k},
                        }
                    )
                    qvl_run_stats = dict(qvl_sess.last_stats)

                    lossless_ok = True
                    if verify_lossless:
                        s_ver = _now_us()
                        ar_ids, _ = qvl_sess.generate(
                            prompt,
                            images=[img_f32],
                            videos=[vid_f32],
                            target_hw=(img_h, img_w),
                            max_new_tokens=max_new_tokens,
                            use_mtp=False,
                        )
                        lossless_ok = (mtp_ids == ar_ids)
                        e_ver = _now_us()
                        stage_spans.append(
                            {
                                "name": "5_ar_lossless_parity_audit",
                                "category": "verification",
                                "start_us": s_ver,
                                "duration_us": e_ver - s_ver,
                                "args": {"lossless_match": lossless_ok},
                            }
                        )

                    mon.mark_phase("stage6_park_qwenvl_wake_dinov3")
                    s_sw1 = _now_us()
                    qvl_sess.hibernate_vision()
                    qvl_sess.backbone.hibernate()
                    if qvl_sess.mtp is not None:
                        qvl_sess.mtp.hibernate()

                    dino_sess = DinoV3FeatureSession(dino_p, patch_size=16, num_register_tokens=4, device=eff_dev)
                    try:
                        dino_fp = int(dino_sess.session.footprint_bytes)
                        dino_out = dino_sess.extract_features(img_u8, target_hw=(img_h, img_w))
                        dino_grid = tuple(dino_out["grid_hw"])
                        dino_sess.session.hibernate()
                    finally:
                        dino_sess.session.close()
                    e_sw1 = _now_us()
                    stage_spans.append(
                        {
                            "name": "6_hotswap_dinov3_dense_w4a16",
                            "category": "hotswap_vision",
                            "start_us": s_sw1,
                            "duration_us": e_sw1 - s_sw1,
                            "args": {"grid_hw": list(dino_grid)},
                        }
                    )

                    mon.mark_phase("stage7_park_dinov3_wake_sam2")
                    s_sw2 = _now_us()
                    sam_sess = Sam2VideoSession(sam2_dir, device=eff_dev)
                    try:
                        sam_fp = int(
                            sam_sess.vision_encoder.footprint_bytes
                            + sam_sess.memory_attention.footprint_bytes
                            + sam_sess.mask_decoder.footprint_bytes
                            + sam_sess.memory_encoder.footprint_bytes
                        )
                        sam_f0 = sam_sess.step_frame(vid_u8[0], frame_idx=0, points=[(float(img_w // 2), float(img_h // 2), 1)])
                        sam_f1 = sam_sess.step_frame(vid_u8[1], frame_idx=1)
                        sam_iou = float(sam_f1["best_iou"])
                        sam_sess.vision_encoder.hibernate()
                        sam_sess.memory_attention.hibernate()
                        sam_sess.mask_decoder.hibernate()
                        sam_sess.memory_encoder.hibernate()
                    finally:
                        sam_sess.vision_encoder.close()
                        sam_sess.memory_attention.close()
                        sam_sess.mask_decoder.close()
                        sam_sess.memory_encoder.close()
                    e_sw2 = _now_us()
                    stage_spans.append(
                        {
                            "name": "7_hotswap_sam2_streaming_w4a16",
                            "category": "hotswap_vision",
                            "start_us": s_sw2,
                            "duration_us": e_sw2 - s_sw2,
                            "args": {"frame0_iou": round(float(sam_f0["best_iou"]), 4), "frame1_iou": round(sam_iou, 4)},
                        }
                    )
                finally:
                    qvl_sess.close()
        finally:
            set_operator_profiler(False, device=eff_dev)

        hotspots = collect_operator_hotspots(device=eff_dev)
        uma_peak = mon.peak_snapshot()
        uma_tl = mon.timeline()
        if uma_budget_bytes <= 0:
            max_single_fp = max(int(qvl_fp), int(dino_fp), int(sam_fp))
            eff_budget = int(max_single_fp * 1.45 + 1024 * 1024)
            p_code, p_name, util = classify_uma_pressure(uma_peak, uma_budget_bytes=eff_budget)
            uma_peak["uma_budget_bytes"] = eff_budget
            uma_peak["pressure_code"] = p_code
            uma_peak["pressure"] = p_name
            uma_peak["budget_utilization"] = util

        ttft_ms = (first_tok_us - s_ttft) / 1000.0
        dec_ms = max(0.001, (e_dec - s_dec_start) / 1000.0)
        itl_arr = np.asarray(burst_lat_ms if burst_lat_ms else [dec_ms], dtype=np.float64)

        report = {
            "framework": "OrinFlow",
            "version": "1.0.0",
            "abi_version": 13,
            "device": eff_dev,
            "orin_profile": orin_profile,
            "orin_hardware_spec": ORIN_HARDWARE_PROFILES[orin_profile],
            "environment": probe_jetpack6_environment(device=eff_dev),
            "stages": [
                {
                    "name": sp["name"],
                    "category": sp["category"],
                    "latency_ms": round(float(sp["duration_us"]) / 1000.0, 4),
                    "args": sp.get("args", {}),
                }
                for sp in stage_spans
            ],
            "qwen_vl_hybrid_mtp": {
                "vision_quant_mode": qvl_cfg.get("vision_quant_mode", vision_quant_mode),
                "vision_standalone_ms": round((e1 - s1) / 1000.0, 4),
                "ttft_ms": round(ttft_ms, 4),
                "decode_total_ms": round(dec_ms, 4),
                "decode_tokens_per_sec": round(float(len(mtp_ids)) * 1000.0 / dec_ms, 2),
                "itl_p50_ms": round(float(np.percentile(itl_arr, 50)), 4),
                "itl_p95_ms": round(float(np.percentile(itl_arr, 95)), 4),
                "itl_p99_ms": round(float(np.percentile(itl_arr, 99)), 4),
                "generated_tokens": len(mtp_ids),
                "mtp_acceptance_rate": float(qvl_run_stats.get("acceptance_rate", 0.0)),
                "vision_resident_bytes_peak": vis_peak_res,
                "vision_resident_bytes_decode": vis_decode_res,
                "lossless_mtp_verified": lossless_ok,
            },
            "hotswap_workloads": {
                "dinov3_grid_hw": list(dino_grid),
                "dinov3_stage_ms": round((e_sw1 - s_sw1) / 1000.0, 4),
                "sam2_frames": 2,
                "sam2_last_iou": round(sam_iou, 4),
                "sam2_stage_ms": round((e_sw2 - s_sw2) / 1000.0, 4),
            },
            "uma_summary": {
                "uma_budget_bytes": eff_budget,
                "qwen_vl_footprint_bytes": int(qvl_fp),
                "dinov3_footprint_bytes": int(dino_fp),
                "sam2_footprint_bytes": int(sam_fp),
                "sum_all_workloads_footprint_bytes": int(qvl_fp + dino_fp + sam_fp),
                "timeline_samples": len(uma_tl),
                "pressure_alerts": int(mon.pressure_alert_count),
                "peak": uma_peak,
            },
            "operator_hotspots": hotspots,
            "kernel_telemetry": {
                "vision_tc": cuda_vision_tc_stats() if eff_dev == "cuda" else {"available": False},
                "gdn_wy": cuda_gdn_wy_stats() if eff_dev == "cuda" else {"available": False},
                "nsa_sparse": cuda_nsa_stats() if eff_dev == "cuda" else {"available": False},
                "nsa_int4": cuda_nsa_int4_stats() if eff_dev == "cuda" else {"available": False},
                "cuda_runtime": cuda_runtime_stats() if eff_dev == "cuda" else {"available": False},
            },
        }
        report["acceptance"] = evaluate_orin_acceptance_gates(report)
        if chrome_trace_path is not None:
            tr_p = export_perfetto_trace_json(
                chrome_trace_path,
                stage_spans=stage_spans,
                uma_timeline=uma_tl,
                op_hotspots=hotspots,
            )
            report["chrome_trace_path"] = str(tr_p)
        return report
