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
    ap = argparse.ArgumentParser(prog="nsa_int4_paged_bench")
    ap.add_argument("--seq-lens", default="1024,2048,4096,8192,16384")
    ap.add_argument(
        "--modes",
        default="dense_fp16_paged,nsa_fp16_tc,nsa_int4_plain_fp16_tc,nsa_int4_hadamard_fp16_tc,nsa_int4_hadamard_bf16_tc",
    )
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--q-heads", type=int, default=16)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--top-k-blocks", type=int, default=4)
    ap.add_argument("--init-blocks", type=int, default=1)
    ap.add_argument("--window-tokens", type=int, default=128)
    ap.add_argument("--quant-group-size", type=int, default=128)
    ap.add_argument("--decode-q-len", type=int, default=1)
    ap.add_argument("--outlier-scale", type=float, default=14.0)
    ap.add_argument("--pool-budget-mb", type=int, default=64)
    ap.add_argument("--orin-profile", default="agx_orin_64gb")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    seq_lens = tuple(int(x.strip()) for x in args.seq_lens.split(",") if x.strip())
    modes = tuple(x.strip() for x in args.modes.split(",") if x.strip())

    report = of.benchmark_int4_paged_nsa_attention(
        seq_lens=seq_lens,
        modes=modes,
        batch_size=args.batch_size,
        q_num_heads=args.q_heads,
        kv_num_heads=args.kv_heads,
        head_dim=args.head_dim,
        block_size=args.block_size,
        top_k_blocks=args.top_k_blocks,
        init_blocks=args.init_blocks,
        local_window_tokens=args.window_tokens,
        quant_group_size=args.quant_group_size,
        decode_q_len=args.decode_q_len,
        outlier_scale=args.outlier_scale,
        pool_budget_bytes=int(args.pool_budget_mb) * 1024 * 1024,
        orin_profile=args.orin_profile,
        device=args.device,
        warmup=args.warmup,
        repeat=args.repeat,
    )

    cap = report["pool_capacity_comparison"]
    print(
        f"Orin Profile: {report['orin_hardware_profile']['name']} | "
        f"Per-Layer Budget={args.pool_budget_mb}MB -> "
        f"FP16 Dense={cap['max_tokens_fp16_dense']} toks | "
        f"FP16 NSA={cap['max_tokens_fp16_nsa']} toks | "
        f"Hadamard INT4 NSA={cap['max_tokens_int4_nsa']} toks "
        f"(Raw KV={cap['raw_kv_compression_vs_fp16']}x, KV+Scale={cap['kv_plus_scale_compression_vs_fp16']}x, "
        f"Total Pool={cap['total_pool_capacity_gain_vs_fp16_nsa']}x vs FP16 NSA / {cap['total_pool_capacity_gain_vs_fp32_dense']}x vs FP32)"
    )
    for row in report["paged_decode_results"]:
        print(
            f"T={row['seq_len']:5d} Sq={row['decode_q_len']} | {row['mode']:26s} | "
            f"{row['median_latency_ms']:7.3f} ms ({row['speedup_vs_dense']:5.2f}x) | "
            f"KV Read={row['kv_bytes_read'] / 1024.0:8.1f} KB ({row['kv_read_reduction_vs_dense']:6.2f}x) | "
            f"SQNR={row['needle_sqnr_db']:6.2f} dB cos={row['needle_cosine_sim']:.6f} | "
            f"Roofline={row['orin_roofline_speedup_vs_dense']:6.2f}x"
        )

    if args.json:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
