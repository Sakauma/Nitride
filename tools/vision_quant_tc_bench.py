from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orinflow as of


def main() -> int:
    ap = argparse.ArgumentParser(prog="vision_quant_tc_bench")
    ap.add_argument("--encoders", default="qwen_vl_3d,dinov3,sam2")
    ap.add_argument(
        "--modes",
        default="fp32,fp16_tc,bf16_tc,int4_plain,int4_awq,int4_hadamard,int4_awq_hadamard",
    )
    ap.add_argument("--quant-group-size", type=int, default=32)
    ap.add_argument("--hadamard-block", type=int, default=0)
    ap.add_argument("--qwen-hw", default="256,256")
    ap.add_argument("--qwen-frames", type=int, default=2)
    ap.add_argument("--qwen-hidden", type=int, default=128)
    ap.add_argument("--qwen-depth", type=int, default=3)
    ap.add_argument("--dinov3-hw", default="256,256")
    ap.add_argument("--dinov3-hidden", type=int, default=128)
    ap.add_argument("--dinov3-depth", type=int, default=3)
    ap.add_argument("--sam2-size", type=int, default=128)
    ap.add_argument("--sam2-hidden", type=int, default=128)
    ap.add_argument("--sam2-depth", type=int, default=2)
    ap.add_argument("--outlier-scale", type=float, default=12.0)
    ap.add_argument("--orin-profile", default="agx_orin_64gb")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    encoders = tuple(x.strip() for x in args.encoders.split(",") if x.strip())
    modes = tuple(x.strip() for x in args.modes.split(",") if x.strip())
    q_hw = tuple(int(x.strip()) for x in args.qwen_hw.split(",") if x.strip())
    d_hw = tuple(int(x.strip()) for x in args.dinov3_hw.split(",") if x.strip())

    report = of.benchmark_vision_encoders_quant_tc(
        encoders=encoders,
        modes=modes,
        quant_group_size=args.quant_group_size,
        hadamard_block=args.hadamard_block,
        qwen_image_hw=(q_hw[0], q_hw[1]),
        qwen_video_frames=args.qwen_frames,
        qwen_hidden_size=args.qwen_hidden,
        qwen_depth=args.qwen_depth,
        dinov3_image_hw=(d_hw[0], d_hw[1]),
        dinov3_hidden_size=args.dinov3_hidden,
        dinov3_depth=args.dinov3_depth,
        sam2_image_size=args.sam2_size,
        sam2_hidden_dim=args.sam2_hidden,
        sam2_depth=args.sam2_depth,
        outlier_scale=args.outlier_scale,
        orin_profile=args.orin_profile,
        device=args.device,
        warmup=args.warmup,
        repeat=args.repeat,
    )

    print(f"Orin Profile: {report['orin_hardware_profile']['name']} | Device={report['device']} (sim={report['cuda_simulated']})")
    for row in report["vision_encoder_results"]:
        extra = ""
        if "dart_top_token_overlap" in row:
            extra = f"DART={row['dart_top_token_overlap']:.3f}"
        elif "dense_map_corr" in row:
            extra = f"MapCorr={row['dense_map_corr']:.4f}"
        elif "mask_iou_vs_fp32" in row:
            extra = f"MaskIoU={row['mask_iou_vs_fp32']:.4f}"
        print(
            f"{row['encoder']:10s} ({row['input_desc']:9s}) | {row['mode']:18s} | "
            f"{row['first_frame_latency_ms']:7.3f} ms ({row['host_speedup_vs_fp32']:5.2f}x) | "
            f"W-DRAM={row['weight_bytes_read'] / 1024.0:7.1f} KB ({row['weight_dram_reduction_vs_fp32']:5.2f}x) | "
            f"SQNR={row['sqnr_db']:6.2f} dB cos={row['cosine_sim']:.5f} {extra} | "
            f"OrinRoof={row['orin_roofline_speedup_vs_fp32']:5.2f}x"
        )

    if args.json:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
