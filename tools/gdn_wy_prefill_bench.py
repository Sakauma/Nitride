from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import nn
from orinflow.benchmark import ORIN_HARDWARE_PROFILES, benchmark_gated_deltanet_prefill


def _parse_int_csv(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_str_csv(raw: str) -> list[str]:
    return [x.strip().lower() for x in raw.split(",") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gdn_wy_prefill_bench")
    ap.add_argument("--seq-lens", default="64,128,256,512,1024")
    ap.add_argument("--modes", default="scalar_seq,wy_fp16_tc,wy_bf16_tc,wy_fp32")
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-k-heads", type=int, default=4)
    ap.add_argument("--num-v-heads", type=int, default=12)
    ap.add_argument("--head-k-dim", type=int, default=128)
    ap.add_argument("--head-v-dim", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--orin-profile", default="agx_orin_64gb", choices=sorted(ORIN_HARDWARE_PROFILES))
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    tmp_ctx = None
    unloaded = False
    try:
        if args.device.startswith("cuda") and not nn.cuda_is_available():
            tmp_ctx = tempfile.TemporaryDirectory(prefix="gdn_wy_bench_cuda_")
            so_path = Path(tmp_ctx.name) / "tensor_ops_cuda_bench.so"
            env = dict(os.environ)
            for k in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS", "TENSOR_OPS_LIB"):
                env.pop(k, None)
            subprocess.run(
                ["bash", "--norc", str(REPO_ROOT / "tools/commands/build_cuda_runtime.sh"), "--simulate-host", "--force", "--output", str(so_path)],
                cwd=str(REPO_ROOT),
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            nn.load_cuda_backend(str(so_path), force_reload=True)
            unloaded = True

        report = benchmark_gated_deltanet_prefill(
            seq_lens=_parse_int_csv(args.seq_lens),
            modes=_parse_str_csv(args.modes),
            chunk_size=args.chunk_size,
            batch_size=args.batch_size,
            num_k_heads=args.num_k_heads,
            num_v_heads=args.num_v_heads,
            head_k_dim=args.head_k_dim,
            head_v_dim=args.head_v_dim,
            device=args.device,
            orin_profile=args.orin_profile,
            warmup=args.warmup,
            repeat=args.repeat,
        )
        if args.json:
            out_p = Path(args.json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0
    finally:
        if unloaded:
            nn.set_default_device("cpu")
            nn.unload_cuda_backend()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
