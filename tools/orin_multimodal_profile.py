from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import orinflow as of
from orinflow.orin_profiler import probe_jetpack6_environment, profile_multimodal_e2e_chain


def _format_table(rep: dict) -> str:
    lines = []
    env = rep["environment"]
    wm_pk = rep["uma_summary"]["peak"]
    qvl = rep["qwen_vl_hybrid_mtp"]
    acc = rep["acceptance"]
    lines.append(
        f"OrinFlow {rep['version']} (ABI v{rep['abi_version']}) | Full-Chain Multimodal Profiler & UMA Acceptance"
    )
    lines.append(
        f"Device: {rep['device']} | Profile: {rep['orin_profile']} | Host: {env['host_machine']} | L4T: {env['l4t_release']}"
    )
    lines.append(
        f"Qwen-VL ({qvl['vision_quant_mode']}) | Vision: {qvl['vision_standalone_ms']:.2f} ms | "
        f"TTFT: {qvl['ttft_ms']:.2f} ms | Decode: {qvl['decode_tokens_per_sec']:.2f} tok/s "
        f"(ITL p50={qvl['itl_p50_ms']:.2f} ms, p95={qvl['itl_p95_ms']:.2f} ms) | "
        f"MTP Acc: {qvl['mtp_acceptance_rate'] * 100.0:.1f}% | Lossless: {qvl['lossless_mtp_verified']}"
    )
    lines.append(
        f"UMA Watermark | Active Peak: {wm_pk.get('runtime_peak_resident_bytes', 0) / 1024.0:.1f} KB / "
        f"3-Model Sum: {rep['uma_summary']['sum_all_workloads_footprint_bytes'] / 1024.0:.1f} KB | "
        f"Vision Decode Resident: {qvl['vision_resident_bytes_decode']} B | Pressure: {wm_pk.get('pressure', 'nominal')}"
    )
    lines.append("Pipeline Stages:")
    for st in rep["stages"]:
        lines.append(f"  - {st['name']:<44s} {st['latency_ms']:>9.3f} ms  [{st['category']}]")
    lines.append("Top Operator Hotspots:")
    for op in rep["operator_hotspots"][:8]:
        lines.append(
            f"  - [{op['opcode']:>2d}] {op['name']:<22s} calls={op['calls']:<5d} "
            f"total={op['total_ms']:>8.3f} ms ({op['share_pct']:>5.1f}%) avg={op['avg_us']:>8.2f} us"
        )
    status_labels = {
        "pass": "PASS",
        "fail": "FAIL",
        "not_applicable": "N/A",
        "not_tested": "NOT_TESTED",
    }
    prov = rep.get("workload_provenance") or {}
    if prov:
        lines.append(
            f"Workload Provenance | Weights: {prov.get('weight_source', 'unknown')} | "
            f"Samples: {prov.get('sample_source', 'unknown')}"
        )
    smoke_ok = bool(acc.get("functional_smoke_passed", acc.get("all_passed", False)))
    hw_ok = bool(acc.get("orin_hardware_passed", False))
    lines.append(
        f"Acceptance Gates | Functional Smoke: {'PASS' if smoke_ok else 'FAIL'} | "
        f"Orin Hardware: {'PASS' if hw_ok else 'FAIL'}"
    )
    gate_statuses = acc.get("gate_statuses")
    if isinstance(gate_statuses, dict):
        for gname, gstat in gate_statuses.items():
            label = status_labels.get(str(gstat), "FAIL")
            lines.append(f"  - {gname:<40s}: {label}")
    else:
        for gname, gok in acc["gates"].items():
            lines.append(f"  - {gname:<40s}: {'PASS' if (gok is True) else 'FAIL'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="orin_multimodal_profile")
    parser.add_argument("--cuda-lib", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--orin-profile", default="agx_orin_64gb")
    parser.add_argument("--qwen-vl-bundle", default=None)
    parser.add_argument("--dinov3-plan", default=None)
    parser.add_argument("--sam2-bundle", default=None)
    parser.add_argument("--image-sample", default=None)
    parser.add_argument("--video-sample", default=None)
    parser.add_argument("--vision-quant-mode", default="int4_awq_hadamard")
    parser.add_argument("--visual-keep-ratio", type=float, default=0.5)
    parser.add_argument("--max-new-tokens", type=int, default=6)
    parser.add_argument("--spec-k", type=int, default=2)
    parser.add_argument("--uma-budget-mb", type=float, default=0.0)
    parser.add_argument("--sample-interval-ms", type=int, default=5)
    parser.add_argument("--skip-lossless-check", action="store_true")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--chrome-trace", default=None)
    parser.add_argument("--json", default=None)
    parser.add_argument("--require-pass", action="store_true")
    parser.add_argument("--require-orin-hardware", action="store_true")
    args = parser.parse_args(argv)

    if args.probe_only and (args.require_pass or args.require_orin_hardware):
        parser.error("--probe-only cannot be combined with --require-pass or --require-orin-hardware")

    if args.cuda_lib:
        of.load_cuda_backend(args.cuda_lib, force_reload=True)

    if args.probe_only:
        env_rep = probe_jetpack6_environment(device=args.device)
        txt = json.dumps(env_rep, indent=2)
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(txt + "\n", encoding="utf-8")
        print(txt)
        return 0

    budget_b = int(args.uma_budget_mb * 1024 * 1024) if args.uma_budget_mb > 0 else 0
    rep = profile_multimodal_e2e_chain(
        qwen_vl_bundle_dir=args.qwen_vl_bundle,
        dinov3_plan_path=args.dinov3_plan,
        sam2_bundle_dir=args.sam2_bundle,
        image_sample_path=args.image_sample,
        video_sample_path=args.video_sample,
        device=args.device,
        orin_profile=args.orin_profile,
        uma_budget_bytes=budget_b,
        vision_quant_mode=args.vision_quant_mode,
        visual_keep_ratio=args.visual_keep_ratio,
        max_new_tokens=args.max_new_tokens,
        spec_k=args.spec_k,
        verify_lossless=not args.skip_lossless_check,
        sample_interval_ms=args.sample_interval_ms,
        chrome_trace_path=args.chrome_trace,
    )
    if args.json:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(_format_table(rep))
    if args.require_orin_hardware and not rep["acceptance"]["orin_hardware_passed"]:
        return 1
    if args.require_pass and not rep["acceptance"]["all_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
