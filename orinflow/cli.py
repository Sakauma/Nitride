from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np

import orinflow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="orinflow")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("version")
    p_ver.add_argument("--json", action="store_true")

    p_ins = sub.add_parser("inspect")
    p_ins.add_argument("model")
    p_ins.add_argument("--json", action="store_true")

    p_ben = sub.add_parser("bench")
    p_ben.add_argument("model")
    p_ben.add_argument("--device", default="cpu")
    p_ben.add_argument("--tokens", type=int, default=24)
    p_ben.add_argument("--prefill-len", type=int, default=8)
    p_ben.add_argument("--decode-steps", type=int, default=4)
    p_ben.add_argument("--peak-bw", type=float, default=204.8)

    p_hf = sub.add_parser("convert-hf")
    p_hf.add_argument("--model-dir", required=True)
    p_hf.add_argument("--output", required=True)
    p_hf.add_argument("--bits", type=int, default=4)
    p_hf.add_argument("--quant-format", default="q4_k")
    p_hf.add_argument("--max-seq-len", type=int, default=128)
    p_hf.add_argument("--kv-dtype", default="float16")

    p_gg = sub.add_parser("convert-gguf")
    p_gg.add_argument("--gguf", required=True)
    p_gg.add_argument("--output", required=True)
    p_gg.add_argument("--max-seq-len", type=int, default=128)
    p_gg.add_argument("--kv-dtype", default="float16")

    p_uma = sub.add_parser("uma")
    p_uma.add_argument("--device", default="auto")
    p_uma.add_argument("--budget-mb", type=float, default=0.0)
    p_uma.add_argument("--json", action="store_true")

    p_prf = sub.add_parser("profile")
    p_prf.add_argument("--device", default="auto")
    p_prf.add_argument("--orin-profile", default="agx_orin_64gb")
    p_prf.add_argument("--qwen-vl-bundle", default=None)
    p_prf.add_argument("--dinov3-plan", default=None)
    p_prf.add_argument("--sam2-bundle", default=None)
    p_prf.add_argument("--image-sample", default=None)
    p_prf.add_argument("--video-sample", default=None)
    p_prf.add_argument("--vision-quant-mode", default="int4_awq_hadamard")
    p_prf.add_argument("--max-new-tokens", type=int, default=6)
    p_prf.add_argument("--uma-budget-mb", type=float, default=0.0)
    p_prf.add_argument("--skip-lossless-check", action="store_true")
    p_prf.add_argument("--require-orin-hardware", action="store_true")
    p_prf.add_argument("--chrome-trace", default=None)
    p_prf.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "version":
        payload = {"framework": orinflow.__framework__, "version": orinflow.__version__, "abi_version": orinflow.__abi_version__}
        print(json.dumps(payload) if args.json else f"{orinflow.__framework__} {orinflow.__version__} (ABI v{orinflow.__abi_version__})")
        return 0
    if args.cmd == "inspect":
        with orinflow.Session(args.model) as s:
            info = {
                "framework": orinflow.__framework__,
                "model": str(Path(args.model)),
                "inputs": s.input_names,
                "outputs": s.output_names,
                "num_steps": s.num_steps,
                "arena_bytes": s.arena_bytes,
                "kv_bytes_per_token": s.kv_bytes_per_token,
            }
        print(json.dumps(info, indent=2 if not args.json else None))
        return 0
    if args.cmd == "bench":
        seq = (np.arange(max(4, args.tokens), dtype=np.int64) % 32) + 1
        rep = orinflow.evaluate_otplan_perplexity_and_roofline(
            args.model, seq, device=args.device, prefill_len=args.prefill_len, decode_steps=args.decode_steps, peak_mem_bw_gbps=args.peak_bw
        )
        print(json.dumps(rep))
        return 0
    if args.cmd == "convert-hf":
        meta = orinflow.convert_hf(
            args.model_dir, args.output, bits=args.bits, quant_format=args.quant_format, stateful_kv=True, max_seq_len=args.max_seq_len, kv_dtype=args.kv_dtype
        )
        print(json.dumps({"output": args.output, "quant_format": meta["quant_format"], "file_bytes": meta["otplan_file_bytes"]}))
        return 0
    if args.cmd == "convert-gguf":
        meta = orinflow.convert_gguf(args.gguf, args.output, max_seq_len=args.max_seq_len, kv_dtype=args.kv_dtype)
        print(json.dumps({"output": args.output, "file_bytes": meta["otplan_file_bytes"]}))
        return 0
    if args.cmd == "uma":
        budget_b = int(args.budget_mb * 1024 * 1024) if args.budget_mb > 0 else 0
        wm = orinflow.sample_uma_watermark(device=args.device, uma_budget_bytes=budget_b)
        print(json.dumps(wm, indent=None if args.json else 2))
        return 0
    if args.cmd == "profile":
        budget_b = int(args.uma_budget_mb * 1024 * 1024) if args.uma_budget_mb > 0 else 0
        rep = orinflow.profile_multimodal_e2e_chain(
            qwen_vl_bundle_dir=args.qwen_vl_bundle,
            dinov3_plan_path=args.dinov3_plan,
            sam2_bundle_dir=args.sam2_bundle,
            image_sample_path=args.image_sample,
            video_sample_path=args.video_sample,
            device=args.device,
            orin_profile=args.orin_profile,
            uma_budget_bytes=budget_b,
            vision_quant_mode=args.vision_quant_mode,
            max_new_tokens=args.max_new_tokens,
            verify_lossless=not args.skip_lossless_check,
            chrome_trace_path=args.chrome_trace,
        )
        print(json.dumps(rep, indent=None if args.json else 2))
        if args.require_orin_hardware:
            return 0 if rep["acceptance"]["orin_hardware_passed"] else 1
        return 0 if rep["acceptance"]["all_passed"] else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
