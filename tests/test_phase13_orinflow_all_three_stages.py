from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time
import urllib.request
import numpy as np
import pytest

import nn
import orinflow
from nn.hadamard_lora import (
    apply_offline_hadamard_rotation,
    export_lora_to_otlora,
    fwht_numpy,
    fwht_tensor,
)
from nn.hf_converter import SafeTensorsArchive, convert_hf_safetensors_to_otplan, save_safetensors_file
from nn.otplan import OTLoraAdapter, OTPlanSession
from nn.vlm_quant_tools import serialize_otbpe_vocabulary
from tests.test_phase11_q4k_json_cpasync import _compile_cuda_sim_backend


REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _scoped_cuda_backend(tmp_path_factory):
    cdir = tmp_path_factory.mktemp("p13_cuda_rt")
    cso = _compile_cuda_sim_backend(cdir)
    nn.load_cuda_backend(str(cso), force_reload=True)
    try:
        yield cso
    finally:
        nn.set_default_device("cpu")
        nn.unload_cuda_backend()


def _build_synthetic_llama_dir(
    hf_dir: Path,
    *,
    H: int = 64,
    I: int = 128,
    V: int = 128,
    L: int = 2,
    q_heads: int = 4,
    kv_heads: int = 2,
    outlier_scale: float = 1.0,
    seed: int = 2026,
) -> tuple[dict, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    hf_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "llama",
        "hidden_size": H,
        "intermediate_size": I,
        "num_attention_heads": q_heads,
        "num_key_value_heads": kv_heads,
        "num_hidden_layers": L,
        "vocab_size": V,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": False,
    }
    (hf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    emb = (rng.standard_normal((V, H)) * 0.08).astype(np.float32)
    lm_h = (rng.standard_normal((V, H)) * 0.08).astype(np.float32)
    norm_w = np.ones((H,), dtype=np.float32)
    if outlier_scale > 1.0:
        emb[:, 0] *= outlier_scale
        lm_h[:, 0] *= outlier_scale
        norm_w[0] = 2.0

    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": emb,
        "model.norm.weight": norm_w,
        "lm_head.weight": lm_h,
    }
    hd = H // q_heads
    kv_dim = kv_heads * hd
    for l_idx in range(L):
        pfx = f"model.layers.{l_idx}."
        g1 = np.ones((H,), dtype=np.float32)
        g2 = np.ones((H,), dtype=np.float32)
        wq = (rng.standard_normal((H, H)) * 0.06).astype(np.float32)
        wk = (rng.standard_normal((kv_dim, H)) * 0.06).astype(np.float32)
        wv = (rng.standard_normal((kv_dim, H)) * 0.06).astype(np.float32)
        wo = (rng.standard_normal((H, H)) * 0.06).astype(np.float32)
        wg = (rng.standard_normal((I, H)) * 0.06).astype(np.float32)
        wu = (rng.standard_normal((I, H)) * 0.06).astype(np.float32)
        wd = (rng.standard_normal((H, I)) * 0.06).astype(np.float32)
        if outlier_scale > 1.0:
            wq[:, 0] *= outlier_scale
            wk[:, 0] *= outlier_scale
            wv[:, 0] *= outlier_scale
            wo[0, :] *= outlier_scale
            wg[:, 0] *= outlier_scale
            wu[:, 0] *= outlier_scale
            wd[0, :] *= outlier_scale
            wu[3, :] *= 4.0
            wd[:, 3] *= 4.0
        tensors[pfx + "input_layernorm.weight"] = g1
        tensors[pfx + "post_attention_layernorm.weight"] = g2
        tensors[pfx + "self_attn.q_proj.weight"] = wq
        tensors[pfx + "self_attn.k_proj.weight"] = wk
        tensors[pfx + "self_attn.v_proj.weight"] = wv
        tensors[pfx + "self_attn.o_proj.weight"] = wo
        tensors[pfx + "mlp.gate_proj.weight"] = wg
        tensors[pfx + "mlp.up_proj.weight"] = wu
        tensors[pfx + "mlp.down_proj.weight"] = wd

    save_safetensors_file(hf_dir / "model.safetensors", tensors)
    return cfg, tensors


def _write_json_capable_otbpe(out_path: Path, vocab_size: int = 128) -> Path:
    ascii_toks = [bytes([c]) for c in range(32, 127)]
    extra = [
        b"\n",
        b'{"name":"query_sensor","arguments":',
        b'"sensor_id":',
        b'"unit":',
        b'"celsius"',
        b'"temp_01"',
        b"SELECT",
        b"ALPHA",
        b"OMEGA",
    ]
    tok_bytes = [b"<pad>", b"<bos>", b"<eos>"] + ascii_toks + extra
    while len(tok_bytes) < vocab_size:
        tok_bytes.append(f"tok{len(tok_bytes)}".encode("utf-8"))
    tok_bytes = tok_bytes[:vocab_size]
    blob = serialize_otbpe_vocabulary(
        tok_bytes,
        [],
        special_token_ids={0, 1, 2},
        bos_id=1,
        eos_id=2,
        pretok_mode="gpt2",
    )
    out_path.write_bytes(blob)
    return out_path


def _http_json(method: str, url: str, payload: dict | None = None, timeout: float = 20.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_sse_chunks(url: str, payload: dict, timeout: float = 20.0) -> list[dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    events: list[dict] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:].strip()
            if body == "[DONE]":
                break
            events.append(json.loads(body))
    return events


def test_stage1_orinflow_sdk_install_c99_cpp17_cli_and_roofline_bench(tmp_path: Path):
    assert orinflow.__framework__ == "OrinFlow"
    assert orinflow.__version__ == "1.0.0"
    assert orinflow.__abi_version__ == 13

    hf_dir = tmp_path / "hf_s1"
    cfg, _ = _build_synthetic_llama_dir(hf_dir, H=64, I=128, V=128, L=2, seed=1301)
    bpe_path = _write_json_capable_otbpe(tmp_path / "tok_s1.otbpe", 128)
    plan_path = tmp_path / "model_s1.otplan"
    orinflow.convert_hf(
        hf_dir,
        plan_path,
        bits=4,
        max_seq_len=128,
        stateful_kv=True,
        kv_dtype="float16",
    )

    rng = np.random.default_rng(77)
    lora_path = tmp_path / "adapt_s1.otlora"
    export_lora_to_otlora(
        {
            "layers.0.self_attn.q_proj": (
                rng.standard_normal((64, 4)).astype(np.float32) * 0.5,
                rng.standard_normal((4, 64)).astype(np.float32) * 0.5,
            ),
            "layers.1.mlp.down_proj": (
                rng.standard_normal((128, 4)).astype(np.float32) * 0.5,
                rng.standard_normal((4, 64)).astype(np.float32) * 0.5,
            ),
        },
        lora_path,
        base_otplan_path=plan_path,
        base_config=cfg,
        alpha=8.0,
    )

    sdk_prefix = tmp_path / "sdk_install"
    subprocess.run(
        ["bash", "--norc", str(REPO_ROOT / "tools/commands/install_orinflow_sdk.sh"), str(sdk_prefix)],
        cwd=str(REPO_ROOT),
        check=True,
    )
    lib_so = sdk_prefix / "lib/liborinflow.so"
    cli_bin = sdk_prefix / "bin/orinflow"
    pc_file = sdk_prefix / "lib/pkgconfig/orinflow.pc"
    assert lib_so.exists()
    assert (sdk_prefix / "include/orinflow/orinflow.h").exists()
    assert (sdk_prefix / "include/orinflow/orinflow.hpp").exists()
    assert pc_file.exists() and "Name: OrinFlow" in pc_file.read_text(encoding="utf-8")
    assert cli_bin.exists()

    c99_lines = [
        "#include <math.h>",
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
        "#include <orinflow/orinflow.h>",
        "int main(int argc, char** argv) {",
        "    if (argc < 4) return 2;",
        '    if (strcmp(of_framework_name(), "OrinFlow") != 0) return 3;',
        "    of_runtime_t rt;",
        "    if (of_runtime_open(&rt, argv[1]) != OF_OK) return 4;",
        "    if (of_runtime_abi_version(&rt) != 13) return 5;",
        "    of_session_t base_s, clone_s;",
        "    if (of_session_create(&rt, argv[2], &base_s) != OF_OK) return 6;",
        "    if (of_session_clone_workspace(&base_s, &clone_s) != OF_OK) return 7;",
        "    if (of_session_num_inputs(&clone_s) != 1 || of_session_num_outputs(&clone_s) != 1) return 8;",
        "    int64_t ids[4] = {1, 10, 20, 30};",
        "    const void* in_ptrs[1] = {ids};",
        "    int in_ndims[1] = {2};",
        "    int shape0[2] = {1, 4};",
        "    const int* in_shapes[1] = {shape0};",
        "    float out_base[4 * 128];",
        "    float out_lora[4 * 128];",
        "    float out_restored[4 * 128];",
        "    void* out_ptrs[1] = {out_base};",
        "    int out_ndims[1] = {0};",
        "    int out_shape0[8] = {0};",
        "    int* out_shapes[1] = {out_shape0};",
        "    size_t out_nbytes[1] = {0};",
        "    rt.api.reset_state(clone_s.handle);",
        "    if (of_session_run_dynamic(&clone_s, in_ptrs, in_ndims, in_shapes, out_ptrs, out_ndims, out_shapes, out_nbytes) != OF_OK) return 9;",
        "    of_lora_t lora;",
        "    if (of_lora_open(&rt, argv[3], &lora) != OF_OK) return 10;",
        "    if (of_session_attach_lora(&clone_s, &lora, 1.0f) != OF_OK) return 11;",
        "    out_ptrs[0] = out_lora;",
        "    rt.api.reset_state(clone_s.handle);",
        "    if (of_session_run_dynamic(&clone_s, in_ptrs, in_ndims, in_shapes, out_ptrs, out_ndims, out_shapes, out_nbytes) != OF_OK) return 12;",
        "    float max_delta = 0.0f;",
        "    for (int i = 0; i < 4 * 128; ++i) {",
        "        float d = fabsf(out_lora[i] - out_base[i]);",
        "        if (d > max_delta) max_delta = d;",
        "    }",
        "    if (max_delta < 1e-4f) return 13;",
        "    if (of_session_detach_lora(&clone_s) != OF_OK) return 14;",
        "    out_ptrs[0] = out_restored;",
        "    rt.api.reset_state(clone_s.handle);",
        "    if (of_session_run_dynamic(&clone_s, in_ptrs, in_ndims, in_shapes, out_ptrs, out_ndims, out_shapes, out_nbytes) != OF_OK) return 15;",
        "    for (int i = 0; i < 4 * 128; ++i) {",
        "        if (fabsf(out_restored[i] - out_base[i]) > 0.0f) return 16;",
        "    }",
        "    of_lora_close(&lora);",
        "    of_session_destroy(&clone_s);",
        "    of_session_destroy(&base_s);",
        "    of_runtime_close(&rt);",
        '    printf("C99_OK delta=%.6f\\n", max_delta);',
        "    return 0;",
        "}",
    ]
    c99_src = tmp_path / "consumer_c99.c"
    c99_bin = tmp_path / "consumer_c99"
    c99_src.write_text("\n".join(c99_lines) + "\n", encoding="utf-8")
    subprocess.run(
        [
            "gcc",
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{sdk_prefix / 'include'}",
            str(c99_src),
            "-ldl",
            "-lm",
            "-o",
            str(c99_bin),
        ],
        check=True,
    )
    c99_res = subprocess.run(
        [str(c99_bin), str(lib_so), str(plan_path), str(lora_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "C99_OK" in c99_res.stdout

    cpp_lines = [
        "#include <cstdio>",
        "#include <vector>",
        "#include <orinflow/orinflow.hpp>",
        "int main(int argc, char** argv) {",
        "    if (argc < 4) return 2;",
        '    if (orinflow::framework_name() != "OrinFlow" || orinflow::abi_version() != 13) return 3;',
        "    orinflow::Session sess(argv[2], argv[1]);",
        "    orinflow::BPETokenizer tok(argv[3], argv[1]);",
        "    orinflow::RadixPagedKVManager radix(16, 4, sess.kv_bytes_per_token());",
        "    std::vector<int64_t> p1 = {1, 2, 3, 4, 5, 6, 7, 8, 9};",
        "    auto m1 = radix.match_and_pin_prefix(p1, 0, true);",
        "    if (m1.matched_tokens != 0) return 4;",
        "    std::vector<uint8_t> dummy_page(radix.block_bytes(), 7);",
        "    int b0 = -1, b1 = -1;",
        "    int n1 = radix.commit_page_and_pin(0, 0, p1.data(), dummy_page.data(), &b0);",
        "    radix.commit_page_and_pin(n1, 0, p1.data() + 4, dummy_page.data(), &b1);",
        "    auto m2 = radix.match_and_pin_prefix(p1, 0, true);",
        "    if (m2.matched_tokens != 8 || m2.pinned_blocks.size() != 2) return 5;",
        "    auto m_other_lora = radix.match_and_pin_prefix(p1, 1, true);",
        "    if (m_other_lora.matched_tokens != 0) return 6;",
        "    int forked = radix.fork_block_cow(m2.pinned_blocks[0]);",
        "    if (forked == m2.pinned_blocks[0] || radix.cow_forks() != 1) return 7;",
        "    if (radix.block_data(forked)[0] != 7) return 8;",
        "    radix.unpin_blocks({b0, b1, forked, m2.pinned_blocks[1]});",
        '    std::string tools_json = "[{\\"type\\":\\"function\\",\\"function\\":{\\"name\\":\\"query_sensor\\",\\"parameters\\":{\\"type\\":\\"object\\",\\"properties\\":{\\"sensor_id\\":{\\"const\\":\\"temp_01\\"}},\\"required\\":[\\"sensor_id\\"],\\"additionalProperties\\":false}}}]";',
        "    auto jc = orinflow::JsonConstraint::from_openai_tools(tok, tools_json);",
        "    auto jf = jc.try_jump_forward_tokens(tok, 48);",
        "    if (jf.empty()) return 9;",
        '    std::printf("CPP17_OK jf_tokens=%zu\\n", jf.size());',
        "    return 0;",
        "}",
    ]
    cpp_src = tmp_path / "consumer_cpp17.cpp"
    cpp_bin = tmp_path / "consumer_cpp17"
    cpp_src.write_text("\n".join(cpp_lines) + "\n", encoding="utf-8")
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{sdk_prefix / 'include'}",
            str(cpp_src),
            "-ldl",
            "-lpthread",
            "-o",
            str(cpp_bin),
        ],
        check=True,
    )
    cpp_res = subprocess.run(
        [str(cpp_bin), str(lib_so), str(plan_path), str(bpe_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CPP17_OK" in cpp_res.stdout

    v_out = json.loads(
        subprocess.run(
            [str(cli_bin), "version", "--backend", str(lib_so), "--json"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert v_out["framework"] == "OrinFlow" and v_out["abi_version"] == 13 and v_out["backend_loaded"] is True

    ins_out = json.loads(
        subprocess.run(
            [str(cli_bin), "inspect", str(plan_path), "--backend", str(lib_so), "--json"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert ins_out["kv_inplace"] is True and ins_out["kv_bytes_per_token"] > 0

    b_out = json.loads(
        subprocess.run(
            [
                str(cli_bin),
                "bench",
                str(plan_path),
                "--backend",
                str(lib_so),
                "--prefill-len",
                "6",
                "--decode-len",
                "4",
                "--warmup",
                "1",
                "--repeat",
                "2",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert b_out["decode_tok_per_sec"] > 0.0 and b_out["ttft_ms"] >= 0.0

    chat_base = subprocess.run(
        [
            str(cli_bin),
            "chat",
            "--model",
            str(plan_path),
            "--tokenizer",
            str(bpe_path),
            "--backend",
            str(lib_so),
            "--prompt",
            "Hello OrinFlow",
            "--max-tokens",
            "6",
            "--temp",
            "0",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    chat_lora = subprocess.run(
        [
            str(cli_bin),
            "chat",
            "--model",
            str(plan_path),
            "--tokenizer",
            str(bpe_path),
            "--backend",
            str(lib_so),
            "--lora",
            str(lora_path),
            "--lora-scale",
            "4.0",
            "--prompt",
            "Hello OrinFlow",
            "--max-tokens",
            "6",
            "--temp",
            "0",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert len(chat_base) > 0 and len(chat_lora) > 0

    eval_rep = orinflow.evaluate_otplan_perplexity_and_roofline(
        plan_path,
        [1, 8, 12, 19, 25, 31, 42, 50, 61, 70],
        device="cpu",
        prefill_len=6,
        decode_steps=4,
        warmup=1,
        repeat=2,
    )
    assert eval_rep["evaluated_tokens"] == 9
    assert np.isfinite(eval_rep["perplexity"]) and eval_rep["perplexity"] > 1.0
    assert eval_rep["decode_tok_per_sec"] > 0.0 and eval_rep["achieved_bandwidth_gbps"] > 0.0


def test_stage2_cpp17_radix_paged_continuous_batching_jump_forward_and_tools(tmp_path: Path):
    hf_dir = tmp_path / "hf_s2"
    cfg, _ = _build_synthetic_llama_dir(hf_dir, H=64, I=128, V=128, L=2, seed=2027)
    bpe_path = _write_json_capable_otbpe(tmp_path / "tokenizer.otbpe", 128)
    plan_path = tmp_path / "model.otplan"
    convert_hf_safetensors_to_otplan(
        hf_dir,
        plan_path,
        bits=None,
        max_seq_len=256,
        stateful_kv=True,
        kv_dtype="float16",
    )

    rng = np.random.default_rng(909)
    lora_sql = tmp_path / "sql_expert.otlora"
    export_lora_to_otlora(
        {
            "layers.0.self_attn.q_proj": (
                rng.standard_normal((64, 8)).astype(np.float32) * 2.5,
                rng.standard_normal((8, 64)).astype(np.float32) * 2.5,
            ),
            "layers.1.self_attn.o_proj": (
                rng.standard_normal((64, 8)).astype(np.float32) * 2.5,
                rng.standard_normal((8, 64)).astype(np.float32) * 2.5,
            ),
            "layers.1.mlp.down_proj": (
                rng.standard_normal((128, 8)).astype(np.float32) * 2.5,
                rng.standard_normal((8, 64)).astype(np.float32) * 2.5,
            ),
        },
        lora_sql,
        base_otplan_path=plan_path,
        base_config=cfg,
        alpha=16.0,
    )

    cli_bin = REPO_ROOT / "orinflow_cli"
    if not cli_bin.exists():
        subprocess.run(["make", "orinflow-cli"], cwd=str(REPO_ROOT), check=True)

    port_file = tmp_path / "serve.port"
    proc = subprocess.Popen(
        [
            str(cli_bin),
            "serve",
            "--model",
            str(plan_path),
            "--tokenizer",
            str(bpe_path),
            "--backend",
            str(REPO_ROOT / "tensor_ops.so"),
            "--model-id",
            "orinflow-base",
            "--port",
            "0",
            "--port-file",
            str(port_file),
            "--max-batch",
            "4",
            "--page-size",
            "2",
            "--paged-blocks",
            "96",
            "--lora",
            f"sql_expert={lora_sql}",
            "--quiet",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.time() + 10.0
        while not port_file.exists() or not port_file.read_text().strip():
            assert proc.poll() is None, proc.stderr.read() if proc.stderr else "server exited"
            assert time.time() < deadline
            time.sleep(0.05)
        port = int(port_file.read_text().strip())
        base_url = f"http://127.0.0.1:{port}"

        models_resp = _http_json("GET", f"{base_url}/v1/models")
        model_ids = [m["id"] for m in models_resp["data"]]
        assert "orinflow-base" in model_ids and "sql_expert" in model_ids

        shared_sys = "You are OrinFlow industrial edge telemetry assistant operating on Jetson AGX Orin."

        def _fire_concurrent(idx: int) -> dict:
            if idx % 2 == 0:
                chunks = _http_sse_chunks(
                    f"{base_url}/v1/chat/completions",
                    {
                        "model": "orinflow-base",
                        "stream": True,
                        "max_tokens": 12,
                        "temperature": 0.0,
                        "messages": [
                            {"role": "system", "content": shared_sys},
                            {"role": "user", "content": f"Report node status {idx}"},
                        ],
                    },
                )
                txt = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
                return {"idx": idx, "stream": True, "chunks": len(chunks), "text": txt}
            res = _http_json(
                "POST",
                f"{base_url}/v1/chat/completions",
                {
                    "model": "orinflow-base",
                    "stream": False,
                    "max_tokens": 12,
                    "temperature": 0.0,
                    "messages": [
                        {"role": "system", "content": shared_sys},
                        {"role": "user", "content": f"Summarize rack {idx}"},
                    ],
                },
            )
            return {
                "idx": idx,
                "stream": False,
                "text": res["choices"][0]["message"]["content"],
                "completion_tokens": res["usage"]["completion_tokens"],
            }

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_fire_concurrent, i) for i in range(4)]
            conc_results = [f.result(timeout=25.0) for f in futs]

        assert len(conc_results) == 4
        for cr in conc_results:
            if cr["stream"]:
                assert cr["chunks"] >= 2
            else:
                assert cr["completion_tokens"] == 12

        cached_res = _http_json(
            "POST",
            f"{base_url}/v1/chat/completions",
            {
                "model": "orinflow-base",
                "max_tokens": 6,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": "Check cached prefix hit"},
                ],
            },
        )
        assert cached_res["usage"]["prompt_tokens_details"]["cached_tokens"] > 0

        tool_res = _http_json(
            "POST",
            f"{base_url}/v1/chat/completions",
            {
                "model": "orinflow-base",
                "max_tokens": 128,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "Read sensor temp_01 in celsius"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "query_sensor",
                            "description": "Query industrial sensor reading",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "sensor_id": {"const": "temp_01"},
                                    "unit": {"enum": ["celsius", "kelvin"]},
                                },
                                "required": ["sensor_id", "unit"],
                                "additionalProperties": False,
                            },
                        },
                    }
                ],
                "tool_choice": {"type": "function", "function": {"name": "query_sensor"}},
            },
        )
        choice0 = tool_res["choices"][0]
        assert choice0["finish_reason"] == "tool_calls"
        tcalls = choice0["message"]["tool_calls"]
        assert len(tcalls) == 1
        assert tcalls[0]["function"]["name"] == "query_sensor"
        parsed_args = json.loads(tcalls[0]["function"]["arguments"])
        assert parsed_args["sensor_id"] == "temp_01"
        assert parsed_args["unit"] in {"celsius", "kelvin"}
        assert tool_res["usage"]["completion_tokens_details"]["jump_forward_tokens"] > 0

        base_out_1 = _http_json(
            "POST",
            f"{base_url}/v1/chat/completions",
            {
                "model": "orinflow-base",
                "max_tokens": 10,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "Generate query token sequence"}],
            },
        )["choices"][0]["message"]["content"]

        lora_out = _http_json(
            "POST",
            f"{base_url}/v1/chat/completions",
            {
                "model": "sql_expert",
                "max_tokens": 10,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "Generate query token sequence"}],
            },
        )["choices"][0]["message"]["content"]

        base_out_2 = _http_json(
            "POST",
            f"{base_url}/v1/chat/completions",
            {
                "model": "orinflow-base",
                "max_tokens": 10,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "Generate query token sequence"}],
            },
        )["choices"][0]["message"]["content"]

        assert base_out_1 == base_out_2
        assert lora_out != base_out_1

        metrics = _http_json("GET", f"{base_url}/metrics")
        assert metrics["framework"] == "OrinFlow"
        assert metrics["continuous_batching"] is True
        assert metrics["radix_cached_blocks"] > 0
        assert metrics["jump_forward_tokens"] > 0
        assert metrics["loaded_loras"] == 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_stage3_offline_hadamard_rotation_awq_int4_hadamard_kv_and_otlora(tmp_path: Path):
    rng = np.random.default_rng(303)
    x_np = rng.standard_normal((5, 64)).astype(np.float32)
    hx_np = fwht_numpy(x_np, 64)
    hhx_np = fwht_numpy(hx_np, 64)
    assert np.max(np.abs(hhx_np - x_np)) < 1e-5
    hx_cpu = fwht_tensor(x_np, block_size=64, device="cpu").data
    hx_gpu = fwht_tensor(x_np, block_size=64, device="cuda").data
    assert np.max(np.abs(hx_cpu - hx_np)) < 1e-5
    assert np.max(np.abs(hx_cpu - hx_gpu)) < 1e-5

    hf_outlier = tmp_path / "hf_outlier"
    _build_synthetic_llama_dir(
        hf_outlier,
        H=256,
        I=256,
        V=96,
        L=2,
        q_heads=4,
        kv_heads=2,
        outlier_scale=45.0,
        seed=3301,
    )

    hf_rot_pure = tmp_path / "hf_rot_pure"
    rot_meta = apply_offline_hadamard_rotation(
        hf_outlier,
        hf_rot_pure,
        rotate_v_heads=True,
        awq_calibrate_ffn=False,
    )
    assert rot_meta["rotated_layers"] == 2 and rot_meta["hadamard_block"] == 256 and rot_meta["head_hadamard_block"] == 64

    plan_fp32_orig = tmp_path / "fp32_orig.otplan"
    plan_fp32_rot = tmp_path / "fp32_rot.otplan"
    convert_hf_safetensors_to_otplan(hf_outlier, plan_fp32_orig, bits=None, max_seq_len=32, stateful_kv=True, kv_dtype="float32")
    convert_hf_safetensors_to_otplan(hf_rot_pure, plan_fp32_rot, bits=None, max_seq_len=32, stateful_kv=True, kv_dtype="float32")

    seq_ids = np.array([[1, 7, 15, 23, 31, 44]], dtype=np.int64)
    dec_id = np.array([[19]], dtype=np.int64)
    with OTPlanSession(plan_fp32_orig, device="cpu") as s_orig, OTPlanSession(plan_fp32_rot, device="cpu") as s_rot:
        y_pre_orig = s_orig.run_dynamic(seq_ids).data
        y_pre_rot = s_rot.run_dynamic(seq_ids).data
        y_dec_orig = s_orig.run_dynamic(dec_id).data
        y_dec_rot = s_rot.run_dynamic(dec_id).data
    assert np.allclose(y_pre_orig, y_pre_rot, rtol=3e-5, atol=2e-3)
    assert np.allclose(y_dec_orig, y_dec_rot, rtol=3e-5, atol=2e-3)

    hf_rot_awq = tmp_path / "hf_rot_awq"
    apply_offline_hadamard_rotation(
        hf_outlier,
        hf_rot_awq,
        rotate_v_heads=True,
        awq_calibrate_ffn=True,
        calib_bits=4,
        calib_block_size=32,
    )
    plan_q3_orig = tmp_path / "q3_orig.otplan"
    plan_q3_rot = tmp_path / "q3_rot.otplan"
    convert_hf_safetensors_to_otplan(hf_outlier, plan_q3_orig, bits=4, quant_format="q3_k", max_seq_len=32, stateful_kv=True, kv_dtype="float32")
    convert_hf_safetensors_to_otplan(hf_rot_awq, plan_q3_rot, bits=4, quant_format="q3_k", max_seq_len=32, stateful_kv=True, kv_dtype="float32")

    with OTPlanSession(plan_q3_orig, device="cpu") as sq_orig, OTPlanSession(plan_q3_rot, device="cpu") as sq_rot:
        yq_orig = sq_orig.run_dynamic(seq_ids).data
        yq_rot = sq_rot.run_dynamic(seq_ids).data
    mse_q3_orig = float(np.mean((y_pre_orig - yq_orig) ** 2))
    mse_q3_rot = float(np.mean((y_pre_orig - yq_rot) ** 2))
    assert mse_q3_rot * 5.0 < mse_q3_orig

    hf_kv = tmp_path / "hf_kv"
    _build_synthetic_llama_dir(
        hf_kv,
        H=128,
        I=256,
        V=96,
        L=2,
        q_heads=4,
        kv_heads=2,
        outlier_scale=1.0,
        seed=4401,
    )
    st_arch_path = hf_kv / "model.safetensors"
    with SafeTensorsArchive(hf_kv) as arch:
        kv_tensors = {k: arch.get_float32(k, copy=True) for k in arch.keys()}
    for l_idx in range(2):
        kv_tensors[f"model.layers.{l_idx}.self_attn.k_proj.weight"][0, :] *= 35.0
        kv_tensors[f"model.layers.{l_idx}.self_attn.k_proj.weight"][32, :] *= 30.0
        kv_tensors[f"model.layers.{l_idx}.self_attn.v_proj.weight"][0, :] *= 35.0
        kv_tensors[f"model.layers.{l_idx}.self_attn.v_proj.weight"][32, :] *= 30.0
    save_safetensors_file(st_arch_path, kv_tensors)

    p_kv_f16 = tmp_path / "kv_f16.otplan"
    p_kv_i4 = tmp_path / "kv_i4.otplan"
    p_kv_i4h = tmp_path / "kv_i4h.otplan"
    convert_hf_safetensors_to_otplan(hf_kv, p_kv_f16, bits=None, max_seq_len=32, stateful_kv=True, kv_dtype="float16")
    convert_hf_safetensors_to_otplan(hf_kv, p_kv_i4, bits=None, max_seq_len=32, stateful_kv=True, kv_dtype="int4")
    convert_hf_safetensors_to_otplan(hf_kv, p_kv_i4h, bits=None, max_seq_len=32, stateful_kv=True, kv_dtype="int4_hadamard")

    kv_seq = np.array([[2, 5, 9, 14, 22, 33, 41, 58]], dtype=np.int64)
    kv_dec = np.array([[63]], dtype=np.int64)
    with (
        OTPlanSession(p_kv_f16, device="cpu") as sf16,
        OTPlanSession(p_kv_i4, device="cpu") as si4,
        OTPlanSession(p_kv_i4h, device="cpu") as si4h_cpu,
        OTPlanSession(p_kv_i4h, device="cuda") as si4h_gpu,
    ):
        assert si4h_cpu.kv_bytes_per_token < sf16.kv_bytes_per_token // 2
        sf16.run_dynamic(kv_seq)
        ref_f16 = sf16.run_dynamic(kv_dec).data

        si4.run_dynamic(kv_seq)
        out_i4 = si4.run_dynamic(kv_dec).data

        si4h_cpu.run_dynamic(kv_seq)
        out_i4h_cpu = si4h_cpu.run_dynamic(kv_dec).data

        si4h_gpu.run_dynamic(kv_seq)
        out_i4h_gpu = si4h_gpu.run_dynamic(kv_dec).data

        page_blob = si4h_cpu.export_kv_range(0, 4)
        cloned = si4h_cpu.clone_workspace()
        try:
            cloned.import_kv_range(0, 4, 4, page_blob)
            out_from_page = cloned.run_dynamic(kv_seq[:, 4:]).data
            assert out_from_page.shape == (1, 4, 96)
        finally:
            cloned.close()

    mse_i4 = float(np.mean((ref_f16 - out_i4) ** 2))
    mse_i4h = float(np.mean((ref_f16 - out_i4h_cpu) ** 2))
    assert mse_i4h * 2.0 < mse_i4
    assert np.max(np.abs(out_i4h_cpu - out_i4h_gpu)) < 1e-4

    hf_lora_dir = tmp_path / "hf_lora"
    cfg_l, base_tensors = _build_synthetic_llama_dir(hf_lora_dir, H=64, I=128, V=96, L=2, seed=5501)
    p_base_l = tmp_path / "lora_base.otplan"
    convert_hf_safetensors_to_otplan(hf_lora_dir, p_base_l, bits=4, max_seq_len=64, stateful_kv=True, kv_dtype="float16")

    a_q0 = (rng.standard_normal((64, 4)) * 0.4).astype(np.float32)
    b_q0 = (rng.standard_normal((4, 64)) * 0.4).astype(np.float32)
    a_v0 = (rng.standard_normal((64, 4)) * 0.4).astype(np.float32)
    b_v0 = (rng.standard_normal((4, 32)) * 0.4).astype(np.float32)
    a_u1 = (rng.standard_normal((64, 4)) * 0.4).astype(np.float32)
    b_u1 = (rng.standard_normal((4, 128)) * 0.4).astype(np.float32)
    a_d1 = (rng.standard_normal((128, 4)) * 0.4).astype(np.float32)
    b_d1 = (rng.standard_normal((4, 64)) * 0.4).astype(np.float32)

    lora_f = tmp_path / "fused.otlora"
    l_info = export_lora_to_otlora(
        {
            "model.layers.0.self_attn.q_proj.weight": (a_q0, b_q0),
            "model.layers.0.self_attn.v_proj.weight": (a_v0, b_v0),
            "model.layers.1.mlp.up_proj.weight": (a_u1, b_u1),
            "model.layers.1.mlp.down_proj.weight": (a_d1, b_d1),
        },
        lora_f,
        base_otplan_path=p_base_l,
        base_config=cfg_l,
        alpha=8.0,
        dtype="float16",
    )
    assert l_info["num_entries"] == 3

    hf_merged_dir = tmp_path / "hf_merged_ref"
    hf_merged_dir.mkdir(parents=True, exist_ok=True)
    (hf_merged_dir / "config.json").write_text(json.dumps(cfg_l), encoding="utf-8")
    merged_t = {k: v.copy() for k, v in base_tensors.items()}
    sc = 8.0 / 4.0
    merged_t["model.layers.0.self_attn.q_proj.weight"] += (sc * (a_q0 @ b_q0)).T.astype(np.float32)
    merged_t["model.layers.0.self_attn.v_proj.weight"] += (sc * (a_v0 @ b_v0)).T.astype(np.float32)
    merged_t["model.layers.1.mlp.up_proj.weight"] += (sc * (a_u1 @ b_u1)).T.astype(np.float32)
    merged_t["model.layers.1.mlp.down_proj.weight"] += (sc * (a_d1 @ b_d1)).T.astype(np.float32)
    save_safetensors_file(hf_merged_dir / "model.safetensors", merged_t)

    p_fp32_base = tmp_path / "fp32_base_l.otplan"
    p_fp32_merged = tmp_path / "fp32_merged_l.otplan"
    convert_hf_safetensors_to_otplan(hf_lora_dir, p_fp32_base, bits=None, max_seq_len=64, stateful_kv=True, kv_dtype="float32")
    convert_hf_safetensors_to_otplan(hf_merged_dir, p_fp32_merged, bits=None, max_seq_len=64, stateful_kv=True, kv_dtype="float32")
    lora_fp32 = tmp_path / "fused_fp32.otlora"
    export_lora_to_otlora(
        {
            "layers.0.self_attn.q_proj": (a_q0, b_q0),
            "layers.0.self_attn.v_proj": (a_v0, b_v0),
            "layers.1.mlp.up_proj": (a_u1, b_u1),
            "layers.1.mlp.down_proj": (a_d1, b_d1),
        },
        lora_fp32,
        base_otplan_path=p_fp32_base,
        base_config=cfg_l,
        alpha=8.0,
        dtype="float32",
    )

    test_ids = np.array([[1, 6, 12, 18, 29]], dtype=np.int64)
    with OTPlanSession(p_fp32_merged, device="cpu") as sm:
        y_merged_ref = sm.run_dynamic(test_ids).data

    for dev in ("cpu", "cuda"):
        with OTPlanSession(p_fp32_base, device=dev) as sb, OTLoraAdapter(lora_fp32, device=dev) as adp:
            y_b0 = sb.run_dynamic(test_ids).data
            sb.reset_state()
            sb.attach_lora(adp, scale=1.0)
            assert sb.active_lora_entries == 3
            y_l1 = sb.run_dynamic(test_ids).data
            assert np.max(np.abs(y_l1 - y_merged_ref)) < 1e-4

            sb.detach_lora()
            assert sb.active_lora_entries == 0
            sb.reset_state()
            y_b1 = sb.run_dynamic(test_ids).data
            assert np.max(np.abs(y_b1 - y_b0)) == 0.0

        with OTPlanSession(p_base_l, device=dev) as sq, OTLoraAdapter(lora_f, device=dev) as adp16:
            yq_0 = sq.run_dynamic(test_ids).data
            sq.reset_state()
            sq.attach_lora(adp16, scale=0.5)
            assert sq.active_lora_entries == 3
            yq_half = sq.run_dynamic(test_ids).data
            assert float(np.max(np.abs(yq_half - yq_0))) > 1e-3
            sq.detach_lora()
            sq.reset_state()
            yq_rest = sq.run_dynamic(test_ids).data
            assert np.max(np.abs(yq_rest - yq_0)) == 0.0
