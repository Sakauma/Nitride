import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
import pytest

import nn
from nn import (
    BPETokenizer,
    FlashAttention,
    Graph,
    LogMelFilterbank,
    MultimodalRoPE,
    OTPlanSession,
    QuantizedKVAttention,
    QuantizedKVCacheManager,
    Tensor,
    VisionPatchEmbed,
    VisionTokenMerge,
    build_mel_filterbank_and_window,
    build_mrope_3d_position_ids,
    build_rope_cos_sin_cache,
    load_cuda_backend,
    splice_multimodal_embeddings,
)
from nn.ONNXImport import ONNXImport
from nn.Operators import ADD, Constant, MatMul, RMSNormalization


REPO_ROOT = Path(__file__).resolve().parent.parent


def _clean_compiler_env() -> dict:
    env = dict(os.environ)
    env.pop("LD_PRELOAD", None)
    env.pop("ASAN_OPTIONS", None)
    env.pop("UBSAN_OPTIONS", None)
    env.pop("TENSOR_OPS_LIB", None)
    return env


@pytest.fixture(scope="module")
def built_cuda_sim_so(tmp_path_factory) -> Path:
    so_dir = tmp_path_factory.mktemp("p6_cuda_sim")
    so_path = so_dir / "tensor_ops_cuda_p6.so"
    script = REPO_ROOT / "tools" / "commands" / "build_cuda_runtime.sh"
    subprocess.run(
        ["bash", str(script), "--simulate-host", "--output", str(so_path)],
        check=True,
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        capture_output=True,
        text=True,
    )
    return so_path


def _activate_cuda_sim(so_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("TENSOR_OPS_CUDA_LIB", str(so_path))
    nn.unload_cuda_backend()
    load_cuda_backend(str(so_path), force_reload=True)
    return so_path


def _sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    r = np.asarray(ref, dtype=np.float64)
    a = np.asarray(approx, dtype=np.float64)
    sig = float(np.sum(r * r))
    err = float(np.sum((r - a) ** 2))
    if err <= 1e-24:
        return 99.0
    return float(10.0 * np.log10(max(sig, 1e-24) / err))


def test_vlm_patch_embed_mrope_token_merge_fusion_c_vm_cuda_otplan(tmp_path, monkeypatch, built_cuda_sim_so):
    _activate_cuda_sim(built_cuda_sim_so, monkeypatch)
    rng = np.random.default_rng(20260601)

    b_sz, c_in, h_img, w_img = 2, 3, 16, 16
    ph, pw, d_vis = 4, 4, 24
    n_patches = (h_img // ph) * (w_img // pw)

    img_np = rng.standard_normal((b_sz, c_in, h_img, w_img)).astype(np.float32) * 0.5
    w_conv = rng.standard_normal((d_vis, c_in, ph, pw)).astype(np.float32) * 0.2
    w_lin = np.ascontiguousarray(w_conv.reshape(d_vis, -1).T)
    bias_np = rng.standard_normal((d_vis,)).astype(np.float32) * 0.05
    pos_np = rng.standard_normal((1, n_patches, d_vis)).astype(np.float32) * 0.1

    patches_ref = (
        img_np.reshape(b_sz, c_in, h_img // ph, ph, w_img // pw, pw)
        .transpose(0, 2, 4, 1, 3, 5)
        .reshape(b_sz, n_patches, -1)
    )
    pe_ref = patches_ref @ w_lin + bias_np + pos_np
    mn = np.mean(pe_ref, axis=-1, keepdims=True)
    vr = np.mean((pe_ref - mn) ** 2, axis=-1, keepdims=True)
    pe_norm_ref = (pe_ref - mn) / np.sqrt(vr + 1e-6)

    for norm_flag, expected in ((0, pe_ref), (1, pe_norm_ref)):
        for w_arr in (w_conv, w_lin):
            for dev in ("cpu", "cuda"):
                op = VisionPatchEmbed(
                    ["img", "w", "b", "pos"],
                    ["y"],
                    patch_h=ph,
                    patch_w=pw,
                    normalize_norm=norm_flag,
                    dtype="float32",
                )
                g = Graph([op], ["img", "w", "b", "pos"], ["y"], device=dev)
                args = [
                    Tensor(*img_np.shape, data=img_np),
                    Tensor(*w_arr.shape, data=w_arr),
                    Tensor(*bias_np.shape, data=bias_np),
                    Tensor(*pos_np.shape, data=pos_np),
                ]
                out = g.forward(*args)
                assert g.arena_memory_stats()["c_vm_active"] is True
                np.testing.assert_allclose(out.data, expected, rtol=1e-4, atol=1e-4)

                plan_p = tmp_path / f"vpe_{norm_flag}_{len(w_arr.shape)}_{dev}.otplan"
                g.export_otplan(plan_p, *args)
                with OTPlanSession(plan_p, device=dev) as sess:
                    so_out = sess.run(img_np, w_arr, bias_np, pos_np).data
                np.testing.assert_allclose(so_out, expected, rtol=1e-4, atol=1e-4)

    shape_const = np.array([0, d_vis, -1], dtype=np.int64)
    vit_graph = helper.make_graph(
        [
            helper.make_node("Conv", ["img", "W", "B"], ["conv_out"], kernel_shape=[ph, pw], strides=[ph, pw]),
            helper.make_node("Reshape", ["conv_out", "shp"], ["flat_out"]),
            helper.make_node("Transpose", ["flat_out"], ["tr_out"], perm=[0, 2, 1]),
            helper.make_node("Add", ["tr_out", "POS"], ["vit_tokens"]),
        ],
        "vit_stem",
        [helper.make_tensor_value_info("img", TensorProto.FLOAT, [b_sz, c_in, h_img, w_img])],
        [helper.make_tensor_value_info("vit_tokens", TensorProto.FLOAT, [b_sz, n_patches, d_vis])],
        [
            numpy_helper.from_array(w_conv, name="W"),
            numpy_helper.from_array(bias_np, name="B"),
            numpy_helper.from_array(shape_const, name="shp"),
            numpy_helper.from_array(pos_np, name="POS"),
        ],
    )
    vit_model = helper.make_model(vit_graph, opset_imports=[helper.make_opsetid("", 18)])
    ref_vit = ReferenceEvaluator(vit_model).run(None, {"img": img_np})[0]
    imported_ops = ONNXImport(vit_model, strict=False, optimize=True)
    fused_g = Graph(imported_ops, ["img"], ["vit_tokens"], optimize_ir=True)
    op_classes = [op.__class__.__name__ for op in fused_g.ops.values() if op.__class__.__name__ != "Constant"]
    assert op_classes == ["VisionPatchEmbed"]
    vit_out = fused_g.forward(Tensor(*img_np.shape, data=img_np))
    assert fused_g.arena_memory_stats()["c_vm_active"] is True
    np.testing.assert_allclose(vit_out.data, ref_vit, rtol=1e-4, atol=1e-4)

    for mode_str in ("concat", "mean"):
        g6 = pe_ref.reshape(b_sz, 2, 2, 2, 2, d_vis).transpose(0, 1, 3, 2, 4, 5)
        expected_merge = (
            np.mean(g6, axis=(3, 4)).reshape(b_sz, 4, d_vis)
            if mode_str == "mean"
            else g6.reshape(b_sz, 4, d_vis * 4)
        )
        for dev in ("cpu", "cuda"):
            mop = VisionTokenMerge(
                ["tok"],
                ["merged"],
                grid_h=4,
                grid_w=4,
                merge_h=2,
                merge_w=2,
                mode=mode_str,
                dtype="float32",
            )
            mg = Graph([mop], ["tok"], ["merged"], device=dev)
            m_in = Tensor(*pe_ref.shape, data=pe_ref.astype(np.float32))
            m_out = mg.forward(m_in)
            assert mg.arena_memory_stats()["c_vm_active"] is True
            np.testing.assert_allclose(m_out.data, expected_merge, rtol=1e-5, atol=1e-5)

            mp_path = tmp_path / f"vmerge_{mode_str}_{dev}.otplan"
            mg.export_otplan(mp_path, m_in)
            with OTPlanSession(mp_path, device=dev) as sess:
                np.testing.assert_allclose(sess.run(pe_ref.astype(np.float32)).data, expected_merge, rtol=1e-5, atol=1e-5)

    img_tok_id = 32000
    tok_ids = [101, 102, img_tok_id, img_tok_id, img_tok_id, img_tok_id, 103]
    pos_3d = build_mrope_3d_position_ids(tok_ids, image_token_id=img_tok_id, image_grids=[(1, 2, 2)])
    assert pos_3d.size == (3, 1, 7)
    np.testing.assert_array_equal(pos_3d.data[0, 0], [0, 1, 2, 2, 2, 2, 4])
    np.testing.assert_array_equal(pos_3d.data[1, 0], [0, 1, 2, 2, 3, 3, 4])
    np.testing.assert_array_equal(pos_3d.data[2, 0], [0, 1, 2, 3, 2, 3, 4])

    d_llm = 64
    txt_emb = rng.standard_normal((1, 7, d_llm)).astype(np.float32)
    vis_emb = rng.standard_normal((1, 4, d_llm)).astype(np.float32)
    spliced = splice_multimodal_embeddings(txt_emb, [vis_emb], tok_ids, image_token_id=img_tok_id)
    assert spliced.size == (1, 7, d_llm)
    np.testing.assert_allclose(spliced.data[0, :2], txt_emb[0, :2])
    np.testing.assert_allclose(spliced.data[0, 2:6], vis_emb[0])
    np.testing.assert_allclose(spliced.data[0, 6], txt_emb[0, 6])

    n_heads, head_dim = 4, 16
    cos_t, sin_t = build_rope_cos_sin_cache(32, head_dim, base=10000.0)
    for inter in (0, 1):
        ref_op = MultimodalRoPE(
            ["x", "cos", "sin", "pos"],
            ["y"],
            num_heads=n_heads,
            mrope_section=(2, 3, 3),
            interleaved=inter,
            dtype="float32",
        )
        ref_op._has_c_backend = False
        ref_y = ref_op.forward(spliced, cos_t, sin_t, pos_3d)["tensor"].data

        for dev in ("cpu", "cuda"):
            rop = MultimodalRoPE(
                ["x", "cos", "sin", "pos"],
                ["y"],
                num_heads=n_heads,
                mrope_section=(2, 3, 3),
                interleaved=inter,
                dtype="float32",
            )
            rg = Graph([rop], ["x", "cos", "sin", "pos"], ["y"], device=dev)
            ry = rg.forward(spliced, cos_t, sin_t, pos_3d)
            assert rg.arena_memory_stats()["c_vm_active"] is True
            np.testing.assert_allclose(ry.data, ref_y, rtol=1e-5, atol=1e-5)

            rp_path = tmp_path / f"mrope_{inter}_{dev}.otplan"
            rg.export_otplan(rp_path, spliced, cos_t, sin_t, pos_3d)
            with OTPlanSession(rp_path, device=dev) as sess:
                so_ry = sess.run(spliced.data, cos_t.data, sin_t.data, pos_3d.data).data
            np.testing.assert_allclose(so_ry, ref_y, rtol=1e-5, atol=1e-5)


def test_quantized_kv_attention_int8_and_fp8_e4m3_cpu_cuda_otplan(tmp_path, monkeypatch, built_cuda_sim_so):
    _activate_cuda_sim(built_cuda_sim_so, monkeypatch)
    rng = np.random.default_rng(20260602)

    b_sz, q_heads, kv_heads, hd = 2, 8, 2, 32
    s_prefill, s_decode = 14, 4
    s_total = s_prefill + s_decode
    s_q = 3
    past_len = s_total - s_q

    k_full = rng.standard_normal((b_sz, kv_heads, s_total, hd)).astype(np.float32) * 0.6
    v_full = rng.standard_normal((b_sz, kv_heads, s_total, hd)).astype(np.float32) * 0.6
    q_dec = rng.standard_normal((b_sz, s_q, q_heads * hd)).astype(np.float32) * 0.5
    q_4d = np.ascontiguousarray(q_dec.reshape(b_sz, s_q, q_heads, hd).transpose(0, 2, 1, 3))
    bias_np = rng.uniform(-0.15, 0.15, size=(b_sz, q_heads, s_q, s_total)).astype(np.float32)

    fa_ref_op = FlashAttention(
        ["q", "k", "v", "b", "pk", "pv"],
        ["y"],
        q_num_heads=q_heads,
        kv_num_heads=kv_heads,
        is_causal=1,
        window_size=12,
        softcap=25.0,
        dtype="float32",
    )
    fp32_ref_4d = fa_ref_op.forward(
        Tensor(*q_4d.shape, data=q_4d),
        Tensor(*k_full[:, :, past_len:, :].shape, data=np.ascontiguousarray(k_full[:, :, past_len:, :])),
        Tensor(*v_full[:, :, past_len:, :].shape, data=np.ascontiguousarray(v_full[:, :, past_len:, :])),
        Tensor(*bias_np.shape, data=bias_np),
        Tensor(*k_full[:, :, :past_len, :].shape, data=np.ascontiguousarray(k_full[:, :, :past_len, :])),
        Tensor(*v_full[:, :, :past_len, :].shape, data=np.ascontiguousarray(v_full[:, :, :past_len, :])),
    )["tensor"].data
    fp32_ref = np.ascontiguousarray(fp32_ref_4d.transpose(0, 2, 1, 3).reshape(b_sz, s_q, q_heads * hd))

    for kv_dt, min_sqnr in (("int8", 34.0), ("float8_e4m3", 24.0)):
        mgr = QuantizedKVCacheManager(
            batch_size=b_sz,
            kv_num_heads=kv_heads,
            head_dim=hd,
            kv_dtype=kv_dt,
        )
        mgr.append_kv(k_full[:, :, :s_prefill, :], v_full[:, :, :s_prefill, :])
        for step in range(s_decode):
            idx = s_prefill + step
            kq_t, vq_t, ks_t, vs_t = mgr.append_kv(k_full[:, :, idx : idx + 1, :], v_full[:, :, idx : idx + 1, :])

        mem = mgr.memory_report()
        assert mem["seq_len"] == s_total
        assert mem["compression_vs_fp32"] > 3.5
        assert mem["compression_vs_fp16"] > 1.75

        py_fb = QuantizedKVAttention(
            ["q", "kq", "vq", "ks", "vs", "b"],
            ["y"],
            q_num_heads=q_heads,
            kv_num_heads=kv_heads,
            is_causal=1,
            window_size=12,
            softcap=25.0,
            dtype="float32",
        )
        py_fb._has_c_backend = False
        py_out = py_fb.forward(
            Tensor(*q_dec.shape, data=q_dec), kq_t, vq_t, ks_t, vs_t, Tensor(*bias_np.shape, data=bias_np)
        )["tensor"].data

        cpu_out = None
        for dev in ("cpu", "cuda"):
            qop = QuantizedKVAttention(
                ["q", "kq", "vq", "ks", "vs", "b"],
                ["y"],
                q_num_heads=q_heads,
                kv_num_heads=kv_heads,
                is_causal=1,
                window_size=12,
                softcap=25.0,
                dtype="float32",
            )
            qg = Graph([qop], ["q", "kq", "vq", "ks", "vs", "b"], ["y"], device=dev)
            args = [Tensor(*q_dec.shape, data=q_dec), kq_t, vq_t, ks_t, vs_t, Tensor(*bias_np.shape, data=bias_np)]
            out = qg.forward(*args)
            assert qg.arena_memory_stats()["c_vm_active"] is True
            np.testing.assert_allclose(out.data, py_out, rtol=1e-4, atol=1e-4)
            sqnr = _sqnr_db(fp32_ref, out.data)
            assert sqnr >= min_sqnr, f"{kv_dt} ({dev}) SQNR {sqnr:.2f} dB < {min_sqnr} dB"

            if cpu_out is None:
                cpu_out = out.data.copy()
            else:
                np.testing.assert_allclose(out.data, cpu_out, rtol=1e-5, atol=1e-5)

            qp_path = tmp_path / f"qkv_{kv_dt}_{dev}.otplan"
            qg.export_otplan(qp_path, *args)
            with OTPlanSession(qp_path, device=dev) as sess:
                so_y = sess.run(q_dec, kq_t.data, vq_t.data, ks_t.data, vs_t.data, bias_np).data
            np.testing.assert_allclose(so_y, cpu_out, rtol=1e-5, atol=1e-5)


def test_log_mel_filterbank_speech_frontend_cpu_cuda_otplan(tmp_path, monkeypatch, built_cuda_sim_so):
    _activate_cuda_sim(built_cuda_sim_so, monkeypatch)
    n_fft, hop, n_mels, sr = 128, 64, 40, 16000
    win_t, mel_t = build_mel_filterbank_and_window(n_fft=n_fft, n_mels=n_mels, sample_rate=sr)

    t_axis = np.arange(1024, dtype=np.float32) / float(sr)
    wav0 = 0.6 * np.sin(2.0 * np.pi * 440.0 * t_axis) + 0.25 * np.cos(2.0 * np.pi * 1760.0 * t_axis)
    wav1 = 0.5 * np.sin(2.0 * np.pi * (300.0 + 1200.0 * t_axis) * t_axis)
    wav_np = np.stack([wav0, wav1], axis=0).astype(np.float32)

    pad = n_fft // 2
    wav_pad = np.pad(wav_np.astype(np.float64), ((0, 0), (pad, pad)), mode="reflect")
    n_frames = (wav_pad.shape[1] - n_fft) // hop + 1
    frames = np.stack([wav_pad[:, i * hop : i * hop + n_fft] * win_t.data.astype(np.float64) for i in range(n_frames)], axis=1)
    spec = np.fft.rfft(frames, n=n_fft, axis=-1)
    power = (spec.real ** 2 + spec.imag ** 2).transpose(0, 2, 1)
    ref_mel = np.log10(np.maximum(mel_t.data.astype(np.float64)[None, :, :] @ power, 1e-10)).astype(np.float32)

    for dev in ("cpu", "cuda"):
        mop = LogMelFilterbank(
            ["wav", "win", "mel"],
            ["feat"],
            n_fft=n_fft,
            hop_length=hop,
            center_pad=1,
            log_floor=1e-10,
            dtype="float32",
        )
        mg = Graph([mop], ["wav", "win", "mel"], ["feat"], device=dev)
        wav_t = Tensor(*wav_np.shape, data=wav_np)
        out = mg.forward(wav_t, win_t, mel_t)
        assert mg.arena_memory_stats()["c_vm_active"] is True
        assert out.size == (2, n_mels, n_frames)
        np.testing.assert_allclose(out.data, ref_mel, rtol=1e-4, atol=1e-4)

        mp_path = tmp_path / f"logmel_{dev}.otplan"
        mg.export_otplan(mp_path, wav_t, win_t, mel_t)
        with OTPlanSession(mp_path, device=dev) as sess:
            so_mel = sess.run(wav_np, win_t.data, mel_t.data).data
        np.testing.assert_allclose(so_mel, ref_mel, rtol=1e-4, atol=1e-4)


def test_pure_c_bpe_tokenizer_multilingual_cli_and_cpp17_sdk(tmp_path, monkeypatch, built_cuda_sim_so):
    cuda_so = _activate_cuda_sim(built_cuda_sim_so, monkeypatch)
    corpus = [
        "端侧多模态大模型推理引擎 Orin TensorRT 加速与纯 C 运行时 " * 4,
        "東京エッジAI推論 Multimodal RoPE FlashAttention Quantized KV Cache " * 4,
        "def forward_vlm(image, text): return model(image, text)\n" * 5,
        "<|im_start|>user\n<image>请描述这张图片中的内容 🚀⚡<|im_end|>\n" * 4,
    ]
    tok_cpu = BPETokenizer.train_from_texts(corpus, vocab_size=340, device="cpu")
    assert tok_cpu.vocab_size == 340
    assert tok_cpu.bos_id == 256
    assert tok_cpu.eos_id == 257

    otbpe_path = tmp_path / "multimodal_vocab.otbpe"
    meta = tok_cpu.export_otbpe(otbpe_path)
    assert meta["vocab_size"] == 340 and otbpe_path.exists()

    tok_cuda = BPETokenizer(otbpe_path, device="cuda")
    probe = "<|im_start|>user\n<image>端侧多模态推理引擎 Orin TensorRT 加速 🚀⚡ 東京エッジAI<|im_end|>"
    ids_plain = tok_cpu.encode(probe)
    ids_cuda = tok_cuda.encode(probe)
    assert ids_plain == ids_cuda
    assert len(ids_plain) < len(probe.encode("utf-8"))
    assert 258 in ids_plain
    assert tok_cpu.decode(ids_plain, skip_special=False) == probe

    plain_msg = "端侧多模态推理引擎 Orin TensorRT 加速 🚀⚡ 東京エッジAI"
    ids_wrapped = tok_cpu.encode(plain_msg, add_bos=True, add_eos=True)
    assert ids_wrapped[0] == tok_cpu.bos_id and ids_wrapped[-1] == tok_cpu.eos_id
    assert tok_cpu.decode(ids_wrapped, skip_special=True) == plain_msg

    corpus_file = tmp_path / "corpus.txt"
    corpus_file.write_text("\n".join(corpus), encoding="utf-8")
    cli_otbpe = tmp_path / "cli_vocab.otbpe"
    env = _clean_compiler_env()
    cli_res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "cli.py"),
            "llm-toolkit",
            "train-bpe",
            "--corpus",
            str(corpus_file),
            "--vocab-size",
            "310",
            "--output",
            str(cli_otbpe),
        ],
        check=True,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert json.loads(cli_res.stdout)["vocab_size"] == 310 and cli_otbpe.exists()

    runner_bin = tmp_path / "otplan_runner_p6"
    subprocess.run(
        ["bash", str(REPO_ROOT / "tools" / "commands" / "build_standalone_runner.sh"), "--output", str(runner_bin)],
        check=True,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    cpu_so = REPO_ROOT / "tensor_ops.so"
    run_tok = subprocess.run(
        [
            str(runner_bin),
            "--tokenizer",
            str(otbpe_path),
            "--backend",
            str(cpu_so),
            "--encode-text",
            probe,
        ],
        check=True,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    tok_json = json.loads(run_tok.stdout)
    assert tok_json["ids"] == ids_plain
    assert tok_json["decoded_bytes"] == len(probe.encode("utf-8"))

    if shutil.which("g++"):
        cpp_src = tmp_path / "test_bpe_sdk.cpp"
        cpp_bin = tmp_path / "test_bpe_sdk"
        cpp_src.write_text(
            "\n".join([
                "#include <iostream>",
                "#include <string>",
                "#include <vector>",
                "#include \"otplan_tokenizer.hpp\"",
                "int main(int argc, char** argv) {",
                "    if (argc < 4) return 2;",
                "    ot::BPETokenizer tok(argv[1], argv[2]);",
                "    std::string text(argv[3]);",
                "    auto ids = tok.encode(text, true, true);",
                "    if (ids.size() < 3) return 3;",
                "    if (ids.front() != tok.bos_id() || ids.back() != tok.eos_id()) return 4;",
                "    std::vector<int32_t> inner(ids.begin() + 1, ids.end() - 1);",
                "    std::string dec = tok.decode(inner, false);",
                "    if (dec != text) return 5;",
                "    std::cout << ids.size() << std::endl;",
                "    return 0;",
                "}",
            ]) + "\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{REPO_ROOT / 'c_runtime'}",
                str(cpp_src),
                "-ldl",
                "-o",
                str(cpp_bin),
            ],
            check=True,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        for backend_so in (cpu_so, cuda_so):
            res_cpp = subprocess.run(
                [str(cpp_bin), str(otbpe_path), str(backend_so), probe],
                check=True,
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
            )
            assert int(res_cpp.stdout.strip()) == len(ids_plain) + 2

    tok_cpu.close()
    tok_cuda.close()


def test_awq_activation_aware_calibration_beats_rtn_and_absorbs_rmsnorm(tmp_path):
    rng = np.random.default_rng(20260605)
    d_in, d_out = 64, 48

    rms_scale = np.ones((d_in,), dtype=np.float32) * 0.25
    rms_scale[3] = 35.0
    rms_scale[19] = 42.0
    rms_scale[41] = 32.0

    wq = rng.standard_normal((d_in, d_out)).astype(np.float32) * 0.25
    wk = rng.standard_normal((d_in, d_out)).astype(np.float32) * 0.25
    wv = rng.standard_normal((d_in, d_out)).astype(np.float32) * 0.25

    ch_mult = np.ones((1, 1, d_out), dtype=np.float32) * 0.3
    ch_mult[:, :, 7] = 28.0
    ch_mult[:, :, 29] = 34.0
    wo = rng.standard_normal((d_out, d_out)).astype(np.float32) * 0.25

    from nn.Operators import MUL

    ops = [
        Constant([], ["rms_w"], value=rms_scale, dtype="float32", version="17"),
        Constant([], ["wq"], value=wq, dtype="float32", version="17"),
        Constant([], ["wk"], value=wk, dtype="float32", version="17"),
        Constant([], ["wv"], value=wv, dtype="float32", version="17"),
        Constant([], ["ch_m"], value=ch_mult, dtype="float32", version="17"),
        Constant([], ["wo"], value=wo, dtype="float32", version="17"),
        RMSNormalization(["x", "rms_w"], ["xn"], axis=-1, epsilon=1e-6, dtype="float32", version="23"),
        MatMul(["xn", "wq"], ["q"], dtype="float32", version="17"),
        MatMul(["xn", "wk"], ["k"], dtype="float32", version="17"),
        MatMul(["xn", "wv"], ["v"], dtype="float32", version="17"),
        ADD(["q", "k"], ["qk"], dtype="float32", version="17"),
        ADD(["qk", "v"], ["h_sum"], dtype="float32", version="17"),
        MUL(["h_sum", "ch_m"], ["h_mid"], dtype="float32", version="17"),
        MatMul(["h_mid", "wo"], ["y"], dtype="float32", version="17"),
    ]
    fp32_g = Graph(ops, ["x"], ["y"], optimize_ir=False)

    def make_batch(seed_offset: int) -> Tensor:
        r = np.random.default_rng(20260700 + seed_offset)
        arr = r.standard_normal((2, 12, d_in)).astype(np.float32)
        return Tensor(*arr.shape, data=arr)

    calib_batches = [make_batch(i) for i in range(8)]
    eval_batches = [make_batch(100 + i) for i in range(4)]

    rtn_g, _ = fp32_g.quantize_weights_nbits(bits=4, block_size=32, symmetric=True)
    awq_g, awq_rep = fp32_g.calibrate_awq_and_quantize(calib_batches, bits=4, block_size=32, symmetric=True, n_grid=16)

    assert awq_rep["num_calibrated_layers"] == 4
    assert awq_rep["num_norm_absorbed"] == 3
    for layer_info in awq_rep["layers"]:
        assert layer_info["mse_reduction_ratio"] > 3.0

    rtn_errs, awq_errs, sig_pow = [], [], []
    for eb in eval_batches:
        y_ref = fp32_g.forward(eb).data
        y_rtn = rtn_g.forward(eb).data
        y_awq = awq_g.forward(eb).data
        assert awq_g.arena_memory_stats()["c_vm_active"] is True
        sig_pow.append(np.sum(y_ref.astype(np.float64) ** 2))
        rtn_errs.append(np.sum((y_ref.astype(np.float64) - y_rtn.astype(np.float64)) ** 2))
        awq_errs.append(np.sum((y_ref.astype(np.float64) - y_awq.astype(np.float64)) ** 2))

    total_sig = float(np.sum(sig_pow))
    total_rtn_err = float(np.sum(rtn_errs))
    total_awq_err = float(np.sum(awq_errs))
    sqnr_rtn = 10.0 * np.log10(total_sig / max(total_rtn_err, 1e-24))
    sqnr_awq = 10.0 * np.log10(total_sig / max(total_awq_err, 1e-24))

    assert sqnr_awq - sqnr_rtn > 5.0, f"Expected AWQ gain > 5.0 dB, got AWQ={sqnr_awq:.2f} dB vs RTN={sqnr_rtn:.2f} dB"
    assert (total_rtn_err / max(total_awq_err, 1e-24)) > 3.2

    awq_plan = tmp_path / "awq_block_w4.otplan"
    sample_x = eval_batches[0]
    awq_g.export_otplan(awq_plan, sample_x)
    with OTPlanSession(awq_plan) as sess:
        y_ot = sess.run(sample_x.data).data
    np.testing.assert_allclose(y_ot, awq_g.forward(sample_x).data, rtol=1e-5, atol=1e-5)


def test_cuda_vlm_bpe_includes_omp_before_extern_c_boundary():
    source = (REPO_ROOT / "cuda_runtime" / "cuda_kernels_vlm_bpe.cu").read_text(encoding="utf-8")
    omp_include = source.index("#include <omp.h>")
    extern_c = source.index('extern "C" {')
    embedded_c = source.index('#include "../tensor_ops/tensor_ops_bpe.c"')
    assert omp_include < extern_c < embedded_c
