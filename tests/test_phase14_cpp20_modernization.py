from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
import urllib.request
import numpy as np
import pytest

import orinflow
from nn.hadamard_lora import export_lora_to_otlora
from tests.test_phase13_orinflow_all_three_stages import (
    _build_synthetic_llama_dir,
    _http_json,
    _write_json_capable_otbpe,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


def _build_tiny_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    hf_dir = tmp_path / "hf_cpp20"
    cfg, _ = _build_synthetic_llama_dir(hf_dir, H=64, I=128, V=128, L=2, seed=2020)
    bpe_path = _write_json_capable_otbpe(tmp_path / "tok_cpp20.otbpe", 128)
    plan_path = tmp_path / "model_cpp20.otplan"
    orinflow.convert_hf(
        hf_dir,
        plan_path,
        bits=4,
        max_seq_len=128,
        stateful_kv=True,
        kv_dtype="float16",
    )
    rng = np.random.default_rng(2020)
    lora_path = tmp_path / "adapt_cpp20.otlora"
    export_lora_to_otlora(
        {
            "layers.0.self_attn.q_proj": (
                rng.standard_normal((64, 4)).astype(np.float32) * 0.5,
                rng.standard_normal((4, 64)).astype(np.float32) * 0.5,
            ),
        },
        lora_path,
        base_otplan_path=plan_path,
        base_config=cfg,
        alpha=8.0,
    )
    return plan_path, bpe_path, lora_path


def test_cpp20_sdk_guard_c99_abi_span_concepts_and_bit_allocators(tmp_path: Path):
    plan_path, bpe_path, lora_path = _build_tiny_fixture(tmp_path)
    sdk_prefix = tmp_path / "sdk_cpp20"
    subprocess.run(
        ["bash", "--norc", str(REPO_ROOT / "tools/commands/install_orinflow_sdk.sh"), str(sdk_prefix)],
        cwd=str(REPO_ROOT),
        check=True,
    )
    lib_so = sdk_prefix / "lib/liborinflow.so"

    c99_src = tmp_path / "strict_c99.c"
    c99_bin = tmp_path / "strict_c99"
    c99_src.write_text(
        "\n".join(
            [
                "#include <stdio.h>",
                "#include <string.h>",
                "#include <orinflow/orinflow.h>",
                "int main(int argc, char** argv) {",
                "    if (argc < 3) return 2;",
                "    of_runtime_t rt;",
                "    if (of_runtime_open(&rt, argv[1]) != OF_OK) return 3;",
                "    if (of_runtime_abi_version(&rt) != 13) return 4;",
                "    of_session_t sess;",
                "    if (of_session_create(&rt, argv[2], &sess) != OF_OK) return 5;",
                "    of_tensor_desc_t in_d;",
                "    if (of_session_input_desc(&sess, 0, &in_d) != OF_OK) return 6;",
                "    of_session_destroy(&sess);",
                "    of_runtime_close(&rt);",
                '    printf("STRICT_C99_ABI_OK ndim=%d\\n", in_d.ndim);',
                "    return 0;",
                "}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "gcc",
            "-std=c99",
            "-pedantic",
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
    c99_out = subprocess.run([str(c99_bin), str(lib_so), str(plan_path)], capture_output=True, text=True, check=True).stdout
    assert "STRICT_C99_ABI_OK" in c99_out

    old_cpp_probe = tmp_path / "reject_cpp17.cpp"
    old_cpp_probe.write_text("#include <orinflow/orinflow.hpp>\nint main() { return 0; }\n", encoding="utf-8")
    reject_res = subprocess.run(
        ["g++", "-std=c++17", f"-I{sdk_prefix / 'include'}", "-c", str(old_cpp_probe), "-o", str(tmp_path / "rej.o")],
        capture_output=True,
        text=True,
    )
    assert reject_res.returncode != 0
    assert "C++20" in reject_res.stderr

    cpp20_src = tmp_path / "consumer_cpp20.cpp"
    cpp20_bin = tmp_path / "consumer_cpp20"
    cpp20_src.write_text(
        "\n".join(
            [
                "#include <array>",
                "#include <cmath>",
                "#include <cstdio>",
                "#include <fstream>",
                "#include <span>",
                "#include <vector>",
                "#include <orinflow/orinflow.hpp>",
                "static std::vector<uint8_t> slurp(const char* p) {",
                "    std::ifstream f(p, std::ios::binary | std::ios::ate);",
                "    auto sz = static_cast<size_t>(f.tellg());",
                "    f.seekg(0);",
                "    std::vector<uint8_t> b(sz);",
                "    f.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(sz));",
                "    return b;",
                "}",
                "int main(int argc, char** argv) {",
                "    if (argc < 5) return 2;",
                "    static_assert(orinflow::cpp_standard() == 20);",
                "    static_assert(orinflow::is_power_of_two(64) && !orinflow::is_power_of_two(48));",
                "    static_assert(orinflow::next_power_of_two(48) == 64);",
                "    static_assert(orinflow::log2_exact(256) == 8);",
                "    static_assert(orinflow::TrivialTensorElement<float> && !orinflow::TrivialTensorElement<bool>);",
                "    float fval = 3.25f;",
                "    if (orinflow::bits_to_fp32(orinflow::fp32_to_bits(fval)) != fval) return 3;",
                "    auto plan_blob = slurp(argv[2]);",
                "    auto lora_blob = slurp(argv[4]);",
                "    orinflow::Session sess(std::span<const uint8_t>(plan_blob), argv[1], orinflow::SessionOptions{.enable_uma = false});",
                "    orinflow::LoraAdapter lora(std::span<const uint8_t>(lora_blob), argv[1]);",
                "    sess.attach_lora(lora, 1.0f);",
                "    std::array<int64_t, 4> prompt_arr = {1, 5, 9, 13};",
                "    auto outs = sess.run_dynamic_allocated({prompt_arr.data()}, {{1, 4}});",
                "    auto logits_span = outs[0].view_as<float>();",
                "    if (logits_span.size() != 4 * 128) return 4;",
                "    auto byte_view = orinflow::as_byte_span(logits_span);",
                "    if (byte_view.size() != logits_span.size() * sizeof(float)) return 5;",
                "    orinflow::RadixPagedKVManager radix(130, 4, sess.kv_bytes_per_token());",
                "    if (!radix.is_power_of_two_page() || radix.free_block_count() != 130) return 6;",
                "    std::vector<uint8_t> page_bytes(radix.block_bytes(), 0x5A);",
                "    std::vector<int> pinned;",
                "    int node = 0;",
                "    for (int i = 0; i < 70; ++i) {",
                "        std::array<int64_t, 4> page_toks = {i * 4 + 1, i * 4 + 2, i * 4 + 3, i * 4 + 4};",
                "        int pb = -1;",
                "        node = radix.commit_page_and_pin(node, 0, std::span<const int64_t>(page_toks), std::span<const uint8_t>(page_bytes), &pb);",
                "        if (pb != i) return 7;",
                "        pinned.push_back(pb);",
                "    }",
                "    if (radix.free_block_count() != 60) return 8;",
                "    auto bspan = radix.block_span(68);",
                "    if (bspan.size() != radix.block_bytes() || bspan[0] != 0x5A) return 9;",
                "    radix.unpin_blocks(std::span<const int>(pinned));",
                "    orinflow::BPETokenizer tok(argv[3], argv[1]);",
                "    std::unordered_set<int32_t> stops = {2};",
                "    auto jc = orinflow::JsonConstraint::from_json_mode(tok, 128, stops);",
                "    const auto& mask = jc.compute_bitmask();",
                "    int allowed = orinflow::JsonConstraint::count_allowed_tokens(mask);",
                "    int first_id = orinflow::JsonConstraint::first_allowed_token(mask);",
                "    if (allowed <= 0 || first_id < 0) return 10;",
                '    std::printf("CPP20_SDK_OK allowed=%d first=%d\\n", allowed, first_id);',
                "    return 0;",
                "}",
            ]
        )
        + "\n",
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
            f"-I{sdk_prefix / 'include'}",
            str(cpp20_src),
            "-ldl",
            "-lpthread",
            "-o",
            str(cpp20_bin),
        ],
        check=True,
    )
    cpp20_out = subprocess.run(
        [str(cpp20_bin), str(lib_so), str(plan_path), str(bpe_path), str(lora_path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "CPP20_SDK_OK" in cpp20_out


def test_cmake_cpp20_build_and_install(tmp_path: Path):
    if shutil.which("cmake") is None:
        pytest.skip("cmake not installed in environment")
    build_dir = tmp_path / "cmake_build"
    install_dir = tmp_path / "cmake_install"
    subprocess.run(
        ["cmake", "-S", str(REPO_ROOT), "-B", str(build_dir), f"-DCMAKE_INSTALL_PREFIX={install_dir}"],
        check=True,
    )
    subprocess.run(["cmake", "--build", str(build_dir), "-j4"], check=True)
    subprocess.run(["cmake", "--install", str(build_dir)], check=True)

    cli_bin = install_dir / "bin/orinflow"
    lib_so = next((install_dir / "lib").rglob("liborinflow.so"), None)
    if lib_so is None and (install_dir / "lib64").exists():
        lib_so = next((install_dir / "lib64").rglob("liborinflow.so"), None)
    assert cli_bin.exists() and lib_so is not None and lib_so.exists()

    ver_json = json.loads(
        subprocess.run(
            [str(cli_bin), "version", "--backend", str(lib_so), "--json"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert ver_json["cpp_standard"] == 20 and ver_json["backend_loaded"] is True


def test_cpp20_jthread_stop_token_cancellation_and_asan_ubsan_server(tmp_path: Path):
    plan_path, bpe_path, _ = _build_tiny_fixture(tmp_path)
    subprocess.run(["make", "tensor_ops_asan.so", "orinflow_cli_asan"], cwd=str(REPO_ROOT), check=True)
    asan_lib = REPO_ROOT / "tensor_ops_asan.so"
    asan_cli = REPO_ROOT / "orinflow_cli_asan"
    assert asan_lib.exists() and asan_cli.exists()

    cancel_cpp = tmp_path / "test_cancel_asan.cpp"
    cancel_bin = tmp_path / "test_cancel_asan"
    cancel_cpp.write_text(
        "\n".join(
            [
                "#include <cstdio>",
                "#include <orinflow/orinflow.hpp>",
                "int main(int argc, char** argv) {",
                "    if (argc < 4) return 2;",
                "    orinflow::ContinuousBatchServerEngine eng(argv[2], argv[3], argv[1], orinflow::ChatTemplateKind::Raw, 2, 2, 32, 4);",
                "    int initial_free = eng.radix_manager().free_block_count();",
                "    orinflow::ContinuousBatchServerEngine::RequestSpec spec{};",
                '    spec.messages.push_back({.role = "user", .content = "Cancel test request payload"});',
                "    spec.max_new_tokens = 48;",
                "    auto h = eng.submit(spec);",
                "    h->request_cancel();",
                "    {",
                "        std::unique_lock<std::mutex> lk(h->mtx);",
                "        h->cv.wait(lk, [&]() { return h->finished; });",
                "    }",
                "    if (eng.total_cancelled_requests() < 1) return 3;",
                '    if (h->stats.stop_reason != "cancelled") return 4;',
                "    if (eng.radix_manager().free_block_count() + eng.radix_manager().cached_radix_blocks() != initial_free) return 5;",
                "    eng.shutdown();",
                '    std::printf("JTHREAD_CANCEL_ASAN_OK\\n");',
                "    return 0;",
                "}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            f"-I{REPO_ROOT / 'include'}",
            f"-I{REPO_ROOT / 'c_runtime'}",
            str(cancel_cpp),
            "-ldl",
            "-lpthread",
            "-o",
            str(cancel_bin),
        ],
        check=True,
    )
    asan_env = os.environ.copy()
    asan_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
    asan_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    c_res = subprocess.run(
        [str(cancel_bin), str(asan_lib), str(plan_path), str(bpe_path)],
        env=asan_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "JTHREAD_CANCEL_ASAN_OK" in c_res.stdout

    port_file = tmp_path / "asan_serve.port"
    proc = subprocess.Popen(
        [
            str(asan_cli),
            "serve",
            "--model",
            str(plan_path),
            "--tokenizer",
            str(bpe_path),
            "--backend",
            str(asan_lib),
            "--port",
            "0",
            "--port-file",
            str(port_file),
            "--max-batch",
            "4",
            "--page-size",
            "2",
            "--paged-blocks",
            "64",
            "--max-requests",
            "3",
            "--quiet",
        ],
        env=asan_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.time() + 12.0
        while not port_file.exists() or not port_file.read_text().strip():
            assert proc.poll() is None, proc.stderr.read() if proc.stderr else "asan server exited early"
            assert time.time() < deadline
            time.sleep(0.05)
        port = int(port_file.read_text().strip())
        base_url = f"http://127.0.0.1:{port}"

        health = _http_json("GET", f"{base_url}/health")
        assert health["cpp_standard"] == 20 and health["status"] == "ok"

        body = json.dumps(
            {
                "model": "orinflow-edge-llm",
                "stream": True,
                "max_tokens": 40,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "Stream then disconnect early"}],
            }
        ).encode("utf-8")
        raw_req = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n\r\n"
        ).encode("utf-8") + body
        with socket.create_connection(("127.0.0.1", port), timeout=10.0) as sock:
            sock.sendall(raw_req)
            first_bytes = sock.recv(256)
            assert b"200 OK" in first_bytes

        time.sleep(0.15)
        metrics = _http_json("GET", f"{base_url}/metrics")
        assert metrics["cpp_standard"] == 20

        rc = proc.wait(timeout=10.0)
        stderr_out = proc.stderr.read() if proc.stderr else ""
        assert rc == 0, stderr_out
        assert "ERROR: AddressSanitizer" not in stderr_out
        assert "runtime error:" not in stderr_out
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5.0)
