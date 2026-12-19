from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import nn
from nn import DTYPE_TO_NUMPY, Graph, Tensor
from nn.ONNXImport import ONNXImport
from nn.llm_tools import (
    build_rope_cos_sin_cache,
    profile_llm_graph,
    quantize_graph_weights_nbits,
)


def _parse_input_spec(spec: str) -> tuple[str, Tensor]:
    parts = spec.split(":")
    if len(parts) != 3:
        raise ValueError(f"Expected NAME:DTYPE:D0,D1,... got {spec!r}")
    name, dtype, dims_s = parts
    dims = [int(x) for x in dims_s.split(",") if x]
    np_dt = DTYPE_TO_NUMPY[dtype]
    arr = np.zeros(dims, dtype=np_dt)
    return name, Tensor(*dims, dtype=dtype, data=arr)


def _load_graph_from_onnx(model_path: str) -> Graph:
    import contextlib
    import onnx

    with contextlib.redirect_stdout(sys.stderr):
        proto = onnx.load(model_path, load_external_data=False)
        in_names = [i.name for i in proto.graph.input if i.name]
        out_names = [o.name for o in proto.graph.output if o.name]
        ops = ONNXImport(proto, strict=False, optimize=True)
        return Graph(ops, in_names, out_names, model_name=Path(model_path).stem, optimize_ir=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-toolkit")
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_prof = sub.add_parser("profile")
    p_prof.add_argument("--model", required=True)
    p_prof.add_argument("--seq-len", type=int, default=128)
    p_prof.add_argument("--hardware", default="agx_orin_64gb")

    p_q = sub.add_parser("quantize-otplan")
    p_q.add_argument("--model", required=True)
    p_q.add_argument("--output", required=True)
    p_q.add_argument("--bits", type=int, choices=(4, 8), default=4)
    p_q.add_argument("--block-size", type=int, default=32)
    p_q.add_argument("--asymmetric", action="store_true")
    p_q.add_argument("--act-quant", action="store_true")
    p_q.add_argument("--quant-format", choices=("standard", "q4_k"), default="standard")
    p_q.add_argument("--input-spec", action="append", default=[])

    p_awq = sub.add_parser("awq-quantize-otplan")
    p_awq.add_argument("--model", required=True)
    p_awq.add_argument("--output", required=True)
    p_awq.add_argument("--bits", type=int, choices=(4, 8), default=4)
    p_awq.add_argument("--block-size", type=int, default=32)
    p_awq.add_argument("--n-grid", type=int, default=12)
    p_awq.add_argument("--calib-samples", type=int, default=6)
    p_awq.add_argument("--asymmetric", action="store_true")
    p_awq.add_argument("--act-quant", action="store_true")
    p_awq.add_argument("--input-spec", action="append", default=[])

    p_rope = sub.add_parser("rope-cache")
    p_rope.add_argument("--max-seq-len", type=int, required=True)
    p_rope.add_argument("--rotary-dim", type=int, required=True)
    p_rope.add_argument("--base", type=float, default=10000.0)
    p_rope.add_argument("--scaling-type", default="none")
    p_rope.add_argument("--scaling-factor", type=float, default=1.0)
    p_rope.add_argument("--orig-max-pos", type=int, default=2048)
    p_rope.add_argument("--output", required=True)

    p_bpe = sub.add_parser("train-bpe")
    p_bpe.add_argument("--corpus", required=True)
    p_bpe.add_argument("--vocab-size", type=int, default=384)
    p_bpe.add_argument("--output", required=True)

    p_hftok = sub.add_parser("convert-hf-tokenizer")
    p_hftok.add_argument("--source", required=True)
    p_hftok.add_argument("--output", required=True)
    p_hftok.add_argument("--format", choices=("tokenizer_json", "tiktoken"), default="tokenizer_json")
    p_hftok.add_argument("--bos-token", default=None)
    p_hftok.add_argument("--eos-token", default=None)

    p_hfst = sub.add_parser("convert-hf-safetensors")
    p_hfst.add_argument("--source", required=True)
    p_hfst.add_argument("--output", required=True)
    p_hfst.add_argument("--config", default=None)
    p_hfst.add_argument("--bits", type=int, choices=(0, 4, 8), default=4)
    p_hfst.add_argument("--block-size", type=int, default=32)
    p_hfst.add_argument("--asymmetric", action="store_true")
    p_hfst.add_argument("--act-quant", action="store_true")
    p_hfst.add_argument("--batch-size", type=int, default=1)
    p_hfst.add_argument("--max-seq-len", type=int, default=64)
    p_hfst.add_argument("--stateful-kv", action="store_true")
    p_hfst.add_argument("--vocab-dtype", choices=("auto", "q8", "q4", "float16", "float32"), default="auto")
    p_hfst.add_argument("--kv-dtype", choices=("float16", "int8", "float32"), default="float16")
    p_hfst.add_argument("--logits-tail-k", type=int, default=0)
    p_hfst.add_argument("--quant-format", choices=("standard", "q4_k"), default="standard")

    p_bdl = sub.add_parser("export-hf-bundle")
    p_bdl.add_argument("--model-dir", required=True)
    p_bdl.add_argument("--output-dir", required=True)
    p_bdl.add_argument("--bits", type=int, choices=(0, 4, 8), default=4)
    p_bdl.add_argument("--block-size", type=int, default=32)
    p_bdl.add_argument("--asymmetric", action="store_true")
    p_bdl.add_argument("--act-quant", action="store_true")
    p_bdl.add_argument("--max-seq-len", type=int, default=256)
    p_bdl.add_argument("--bos-token", default=None)
    p_bdl.add_argument("--eos-token", default=None)
    p_bdl.add_argument("--vocab-dtype", choices=("auto", "q8", "q4", "float16", "float32"), default="q8")
    p_bdl.add_argument("--kv-dtype", choices=("float16", "int8", "float32"), default="float16")
    p_bdl.add_argument("--pretok-mode", choices=("auto", "qwen2", "llama3", "gpt2", "whitespace"), default="auto")
    p_bdl.add_argument("--logits-tail-k", type=int, default=8)
    p_bdl.add_argument("--quant-format", choices=("standard", "q4_k"), default="standard")

    p_trtp = sub.add_parser("generate-trt-llm-plugins")
    p_trtp.add_argument("--output-dir", required=True)
    p_trtp.add_argument("--namespace", default="")
    p_trtp.add_argument("--arch", default="sm_87")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.subcmd == "profile":
        g = _load_graph_from_onnx(args.model)
        rep = profile_llm_graph(g, seq_len=args.seq_len, hardware=args.hardware)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    if args.subcmd == "quantize-otplan":
        g = _load_graph_from_onnx(args.model)
        qg, qrep = quantize_graph_weights_nbits(
            g,
            bits=args.bits,
            block_size=args.block_size,
            symmetric=not args.asymmetric,
            act_quant=bool(args.act_quant),
            quant_format=args.quant_format,
        )
        spec_map = dict(_parse_input_spec(s) for s in args.input_spec)
        sample_tensors = [spec_map[na] for na in qg.input_name]
        meta = qg.export_otplan(args.output, *sample_tensors)
        print(json.dumps({"quantization": qrep, "otplan": meta}, indent=2, ensure_ascii=False))
        return 0

    if args.subcmd == "awq-quantize-otplan":
        from nn.vlm_quant_tools import calibrate_awq_scales_and_quantize

        g = _load_graph_from_onnx(args.model)
        spec_map = dict(_parse_input_spec(s) for s in args.input_spec)
        sample_tensors = [spec_map[na] for na in g.input_name]
        rng = np.random.default_rng(20260606)
        calib_batches = []
        for _ in range(max(1, int(args.calib_samples))):
            batch = []
            for st in sample_tensors:
                if st.dtype in {"float32", "float16", "float64"}:
                    arr = rng.standard_normal(st.size).astype(DTYPE_TO_NUMPY[st.dtype])
                else:
                    arr = np.zeros(st.size, dtype=DTYPE_TO_NUMPY[st.dtype])
                batch.append(Tensor(*st.size, dtype=st.dtype, data=arr))
            calib_batches.append(batch)
        awq_g, awq_rep = calibrate_awq_scales_and_quantize(
            g,
            calib_batches,
            bits=args.bits,
            block_size=args.block_size,
            symmetric=not args.asymmetric,
            n_grid=args.n_grid,
            act_quant=bool(args.act_quant),
        )
        meta = awq_g.export_otplan(args.output, *sample_tensors)
        print(json.dumps({"awq": awq_rep, "otplan": meta}, indent=2, ensure_ascii=False))
        return 0

    if args.subcmd == "rope-cache":
        cos_t, sin_t = build_rope_cos_sin_cache(
            args.max_seq_len,
            args.rotary_dim,
            base=args.base,
            scaling_type=args.scaling_type,
            scaling_factor=args.scaling_factor,
            original_max_position_embeddings=args.orig_max_pos,
        )
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_p, cos_cache=cos_t.data, sin_cache=sin_t.data)
        print(json.dumps({"output": str(out_p), "shape": list(cos_t.size)}, ensure_ascii=False))
        return 0

    if args.subcmd == "train-bpe":
        from nn.vlm_quant_tools import BPETokenizer

        lines = Path(args.corpus).read_text(encoding="utf-8").splitlines()
        tok = BPETokenizer.train_from_texts(lines, vocab_size=args.vocab_size)
        meta = tok.export_otbpe(args.output)
        tok.close()
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return 0

    if args.subcmd == "convert-hf-tokenizer":
        from nn.hf_converter import convert_hf_tokenizer_json_to_otbpe, convert_tiktoken_to_otbpe

        if args.format == "tiktoken":
            rep = convert_tiktoken_to_otbpe(
                args.source,
                args.output,
                bos_token=args.bos_token,
                eos_token=args.eos_token,
            )
        else:
            rep = convert_hf_tokenizer_json_to_otbpe(
                args.source,
                args.output,
                bos_token=args.bos_token,
                eos_token=args.eos_token,
            )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    if args.subcmd == "convert-hf-safetensors":
        from nn.hf_converter import convert_hf_safetensors_to_otplan

        q_bits = None if args.bits == 0 else int(args.bits)
        rep = convert_hf_safetensors_to_otplan(
            args.source,
            args.output,
            config=args.config,
            bits=q_bits,
            block_size=args.block_size,
            symmetric=not args.asymmetric,
            act_quant=bool(args.act_quant),
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            stateful_kv=bool(args.stateful_kv),
            vocab_dtype=args.vocab_dtype,
            kv_dtype=args.kv_dtype if args.stateful_kv else "float32",
            logits_tail_k=args.logits_tail_k,
            quant_format=args.quant_format,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    if args.subcmd == "export-hf-bundle":
        from nn.hf_converter import (
            convert_hf_safetensors_to_otplan,
            convert_hf_tokenizer_json_to_otbpe,
            convert_tiktoken_to_otbpe,
        )

        mdir = Path(args.model_dir).expanduser().resolve()
        odir = Path(args.output_dir).expanduser().resolve()
        odir.mkdir(parents=True, exist_ok=True)
        q_bits = None if args.bits == 0 else int(args.bits)

        plan_rep = convert_hf_safetensors_to_otplan(
            mdir,
            odir / "model.otplan",
            bits=q_bits,
            block_size=args.block_size,
            symmetric=not args.asymmetric,
            act_quant=bool(args.act_quant),
            batch_size=1,
            max_seq_len=args.max_seq_len,
            stateful_kv=True,
            vocab_dtype=args.vocab_dtype,
            kv_dtype=args.kv_dtype,
            logits_tail_k=args.logits_tail_k,
            quant_format=args.quant_format,
        )
        tj_cand = mdir / "tokenizer.json"
        if tj_cand.exists():
            tok_rep = convert_hf_tokenizer_json_to_otbpe(
                mdir,
                odir / "tokenizer.otbpe",
                bos_token=args.bos_token,
                eos_token=args.eos_token,
                pretok_mode=args.pretok_mode,
            )
        else:
            tik_files = sorted(mdir.glob("*.tiktoken"))
            if not tik_files:
                raise FileNotFoundError(f"Neither tokenizer.json nor *.tiktoken found in {mdir}")
            tok_rep = convert_tiktoken_to_otbpe(
                tik_files[0],
                odir / "tokenizer.otbpe",
                bos_token=args.bos_token,
                eos_token=args.eos_token,
            )
        bundle_meta = {
            "bundle_dir": str(odir),
            "model_otplan": str(odir / "model.otplan"),
            "tokenizer_otbpe": str(odir / "tokenizer.otbpe"),
            "model": plan_rep,
            "tokenizer": tok_rep,
        }
        (odir / "bundle_meta.json").write_text(json.dumps(bundle_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(bundle_meta, indent=2, ensure_ascii=False))
        return 0

    if args.subcmd == "generate-trt-llm-plugins":
        from nn.trt_plugin_template import write_trt_llm_plugins_project

        rep = write_trt_llm_plugins_project(args.output_dir, plugin_namespace=args.namespace, arch=args.arch)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
