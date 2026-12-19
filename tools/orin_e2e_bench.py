import argparse
import json
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import nn
from nn.hf_converter import save_safetensors_file, stream_hf_safetensors_to_otplan
from nn.llm_tools import _compute_sqnr_db
from nn.otplan import OTPlanSession
from nn.trt_plugin_template import write_trt_llm_plugins_project


def _detect_sm_arch(explicit_arch: str | None = None) -> str:
    if explicit_arch:
        return explicit_arch
    if platform.machine().lower() in {"aarch64", "arm64"}:
        return "sm_87"
    return "sm_75"


def _create_synthetic_qwen3_ckpt(ckpt_dir: Path, *, max_seq_len: int = 256):
    rng = np.random.default_rng(20261215)
    vocab, hidden, inter, layers, qh, kvh, hd = 256, 64, 128, 2, 4, 2, 16
    cfg = {
        "model_type": "qwen3",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": qh,
        "num_key_value_heads": kvh,
        "head_dim": hd,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
        "max_position_embeddings": max_seq_len,
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab, hidden)) * 0.04).astype(np.float32),
        "model.norm.weight": np.ones((hidden,), dtype=np.float32),
    }
    for i in range(layers):
        p = f"model.layers.{i}."
        tensors[f"{p}input_layernorm.weight"] = np.ones((hidden,), dtype=np.float32)
        tensors[f"{p}self_attn.q_proj.weight"] = (rng.standard_normal((qh * hd, hidden)) * 0.04).astype(np.float32)
        tensors[f"{p}self_attn.k_proj.weight"] = (rng.standard_normal((kvh * hd, hidden)) * 0.04).astype(np.float32)
        tensors[f"{p}self_attn.v_proj.weight"] = (rng.standard_normal((kvh * hd, hidden)) * 0.04).astype(np.float32)
        tensors[f"{p}self_attn.q_norm.weight"] = np.ones((hd,), dtype=np.float32)
        tensors[f"{p}self_attn.k_norm.weight"] = np.ones((hd,), dtype=np.float32)
        tensors[f"{p}self_attn.o_proj.weight"] = (rng.standard_normal((hidden, qh * hd)) * 0.04).astype(np.float32)
        tensors[f"{p}post_attention_layernorm.weight"] = np.ones((hidden,), dtype=np.float32)
        tensors[f"{p}mlp.gate_proj.weight"] = (rng.standard_normal((inter, hidden)) * 0.04).astype(np.float32)
        tensors[f"{p}mlp.up_proj.weight"] = (rng.standard_normal((inter, hidden)) * 0.04).astype(np.float32)
        tensors[f"{p}mlp.down_proj.weight"] = (rng.standard_normal((hidden, inter)) * 0.04).astype(np.float32)
    save_safetensors_file(ckpt_dir / "model.safetensors", tensors)
    return cfg


def run_benchmark(
    *,
    model_dir: str | None,
    cuda_lib: str | None,
    arch: str | None,
    max_seq_len: int,
    decode_steps: int,
    output_json: str | None,
) -> dict:
    if cuda_lib and Path(cuda_lib).exists():
        nn.load_cuda_backend(cuda_lib)

    has_cuda = nn.cuda_is_available()
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        if model_dir:
            src_dir = Path(model_dir).expanduser().resolve()
        else:
            src_dir = tp / "synth_qwen3"
            src_dir.mkdir(parents=True, exist_ok=True)
            _create_synthetic_qwen3_ckpt(src_dir, max_seq_len=max_seq_len)

        fp32_plan = tp / "ref_fp32.otplan"
        q4_i8_plan = tp / "edge_q4_kv_i8.otplan"
        stream_hf_safetensors_to_otplan(
            src_dir, fp32_plan, bits=None, vocab_dtype="float32", kv_dtype="float32", max_seq_len=max_seq_len
        )
        export_meta = stream_hf_safetensors_to_otplan(
            src_dir, q4_i8_plan, bits=4, vocab_dtype="q8", kv_dtype="int8", max_seq_len=max_seq_len
        )

        plug_dir = tp / "trt_plugins"
        sm_arch = _detect_sm_arch(arch)
        plug_meta = write_trt_llm_plugins_project(plug_dir, arch=sm_arch)

        prompt = np.array([[1, 5, 9, 13, 17, 21, 25, 29]], dtype=np.int64)
        with OTPlanSession(fp32_plan, device="cpu") as ref_sess, OTPlanSession(q4_i8_plan, device="cpu") as cpu_q_sess:
            ref_out = ref_sess.run_dynamic(prompt).data
            cpu_out = cpu_q_sess.run_dynamic(prompt).data
            sqnr_cpu = float(_compute_sqnr_db(ref_out, cpu_out))
            kv_inplace_cpu = bool(cpu_q_sess.kv_inplace_active)

            t0 = time.perf_counter()
            tok = np.array([[33]], dtype=np.int64)
            for step in range(decode_steps):
                tok[0, 0] = 33 + (step % 16)
                _ = cpu_q_sess.run_dynamic(tok)
            cpu_decode_ms = (time.perf_counter() - t0) * 1000.0

        cuda_stats = None
        if has_cuda:
            nn.cuda_set_uma_zero_copy(True)
            with OTPlanSession(q4_i8_plan, device="cuda") as cu_sess:
                cu_out = cu_sess.run_dynamic(prompt).data
                sqnr_cuda = float(_compute_sqnr_db(ref_out, cu_out))
                max_diff_cpu_cuda = float(np.max(np.abs(cpu_out - cu_out)))
                t0 = time.perf_counter()
                tok = np.array([[33]], dtype=np.int64)
                for step in range(decode_steps):
                    tok[0, 0] = 33 + (step % 16)
                    _ = cu_sess.run_dynamic(tok)
                cu_decode_ms = (time.perf_counter() - t0) * 1000.0
                cuda_stats = {
                    "simulated": bool(nn.cuda_is_simulated()),
                    "kv_inplace_active": bool(cu_sess.kv_inplace_active),
                    "uma_session_pool_active": bool(cu_sess.uma_session_pool_active),
                    "prefill_sqnr_vs_fp32_db": round(sqnr_cuda, 2),
                    "max_abs_diff_vs_cpu_quant": max_diff_cpu_cuda,
                    "decode_steps": decode_steps,
                    "decode_total_ms": round(cu_decode_ms, 3),
                    "decode_tok_per_sec": round(decode_steps * 1000.0 / max(cu_decode_ms, 1e-6), 2),
                }

        report = {
            "detected_sm_arch": sm_arch,
            "nvcc_present": shutil.which("nvcc") is not None,
            "model_type": export_meta["model_type"],
            "qk_norm_layers": export_meta["qk_norm_layers"],
            "otplan_file_bytes": export_meta["otplan_file_bytes"],
            "arena_pooled_bytes": export_meta["otplan"]["arena_stats"]["arena_pooled_bytes"],
            "trt_plugins_generated": plug_meta["plugins"],
            "cpu_quant": {
                "kv_inplace_active": kv_inplace_cpu,
                "prefill_sqnr_vs_fp32_db": round(sqnr_cpu, 2),
                "decode_steps": decode_steps,
                "decode_total_ms": round(cpu_decode_ms, 3),
                "decode_tok_per_sec": round(decode_steps * 1000.0 / max(cpu_decode_ms, 1e-6), 2),
            },
            "cuda_quant": cuda_stats,
        }
        if output_json:
            out_p = Path(output_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="orin_e2e_bench")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--cuda-lib", default=None)
    ap.add_argument("--arch", default=None)
    ap.add_argument("--max-seq-len", type=int, default=256)
    ap.add_argument("--decode-steps", type=int, default=16)
    ap.add_argument("--output-json", default=None)
    args = ap.parse_args(argv)
    run_benchmark(
        model_dir=args.model_dir,
        cuda_lib=args.cuda_lib,
        arch=args.arch,
        max_seq_len=args.max_seq_len,
        decode_steps=args.decode_steps,
        output_json=args.output_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
