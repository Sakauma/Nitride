import json

from tools.abi_manifest import build_manifest, compare_manifests, write_manifest


def test_abi_manifest_parses_public_enum_structs_and_functions(tmp_path):
    header = tmp_path / "tensor_ops.h"
    header.write_text(
        """
        typedef enum {
            DTYPE_FLOAT32,
            DTYPE_INT64,
        } DataType;

        typedef struct {
            void* data;
            int* shape;
            int ndim;
            DataType dtype;
        } Tensor;

        void add_forward(const Tensor* A, const Tensor* B, Tensor* O);
        int unique_forward(const Tensor* input, Tensor* values);
        """,
        encoding="utf-8",
    )

    manifest = build_manifest(header)

    assert manifest["data_type"] == ["DTYPE_FLOAT32", "DTYPE_INT64"]
    assert manifest["structs"]["Tensor"] == ["void* data", "int* shape", "int ndim", "DataType dtype"]
    assert manifest["functions"]["add_forward"]["return"] == "void"
    assert manifest["functions"]["unique_forward"]["args"] == ["const Tensor* input", "Tensor* values"]


def test_abi_manifest_compare_reports_signature_changes(tmp_path):
    baseline = {
        "data_type": ["DTYPE_FLOAT32"],
        "structs": {"Tensor": ["void* data"]},
        "functions": {"add_forward": {"return": "void", "args": ["const Tensor* A"]}},
    }
    changed = {
        "data_type": ["DTYPE_FLOAT32", "DTYPE_INT64"],
        "structs": {"Tensor": ["void* data"]},
        "functions": {"add_forward": {"return": "int", "args": ["const Tensor* A"]}},
    }
    output = tmp_path / "abi.json"

    write_manifest(output, baseline)
    assert json.loads(output.read_text(encoding="utf-8"))["functions"]["add_forward"]["return"] == "void"
    assert compare_manifests(baseline, changed) == ["ABI data_type changed", "ABI functions changed"]


import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
_BUG10_REAL_PLAN_DTYPES = [
    "float16",
    "bfloat16",
    "float32",
    "float8_e4m3",
    "float8_e5m2",
    "int8",
    "uint8",
    "int32",
    "int64",
]


def _extract_cli_block(cli_text: str, start_markers: tuple[str, ...], end_regex: str) -> str:
    start = -1
    for marker in start_markers:
        start = cli_text.find(marker)
        if start >= 0:
            break
    assert start >= 0, f"Could not locate any of {start_markers} in c_runtime/orinflow_cli.cpp"
    match = re.compile(end_regex, re.S | re.M).search(cli_text, start)
    assert match is not None, f"Could not locate block end {end_regex} in c_runtime/orinflow_cli.cpp"
    return cli_text[start : match.end()]


def _find_cxx_supporting(probe_code: str, std_flag: str = "-std=c++20") -> str | None:
    seen: set[str] = set()
    for cand in (os.environ.get("CXX"), "g++", "g++-14", "g++-13", "g++-12", "g++-11", "g++-10", "clang++"):
        if not cand:
            continue
        resolved = shutil.which(cand)
        if resolved is None or resolved in seen:
            continue
        seen.add(resolved)
        with tempfile.TemporaryDirectory() as td:
            probe = Path(td) / "probe.cpp"
            probe.write_text(probe_code, encoding="utf-8")
            res = subprocess.run(
                [resolved, std_flag, str(probe), "-o", str(Path(td) / "probe")],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0:
                return resolved
    return None


def test_bug10_cli_dtype_label_table_matches_c_enum_and_python_map(tmp_path):
    """BUG-10: verify all 25 DataType codes (0..24) match across tensor_ops.h, nn.DTYPE_MAP, and CLI dtype_label."""
    from nn import DTYPE_MAP

    manifest = build_manifest(ROOT / "tensor_ops" / "tensor_ops.h")
    c_enum_names = [name.removeprefix("DTYPE_").lower() for name in manifest["data_type"]]
    assert len(c_enum_names) == 25

    py_ordered = sorted(DTYPE_MAP.items(), key=lambda kv: kv[1])
    assert [code for _, code in py_ordered] == list(range(25))
    assert [name for name, _ in py_ordered] == c_enum_names

    cxx = shutil.which(os.environ.get("CXX", "g++")) or shutil.which("g++")
    assert cxx is not None, "C++ compiler required to verify CLI dtype_label()"

    cli_text = (ROOT / "c_runtime" / "orinflow_cli.cpp").read_text(encoding="utf-8")
    label_src = _extract_cli_block(
        cli_text,
        ("static constexpr const char* kDtypeLabels[]", "static const char* dtype_label(int dt)"),
        r"^static [^\n]*dtype_label\(int dt\) \{.*?^\}\n",
    )
    harness_cpp = tmp_path / "dtype_label_harness.cpp"
    harness_cpp.write_text(
        "#include <cstdio>\n#include <string>\n"
        + label_src
        + "\nint main() {\n"
        + "    for (int dt : {-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 99}) {\n"
        + '        std::printf("%d=%s\\n", dt, std::string(dtype_label(dt)).c_str());\n'
        + "    }\n    return 0;\n}\n",
        encoding="utf-8",
    )
    harness_bin = tmp_path / "dtype_label_harness"
    subprocess.run(
        [cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", str(harness_cpp), "-o", str(harness_bin)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = subprocess.run([str(harness_bin)], check=True, capture_output=True, text=True).stdout
    got = {int(k): v for k, v in (line.split("=", 1) for line in out.splitlines())}

    for code, expected_name in enumerate(c_enum_names):
        assert got[code] == expected_name, f"DataType({code}): CLI returned {got[code]!r}, expected {expected_name!r}"
    for unknown_code in (-2, -1, 25, 26, 99):
        assert got[unknown_code] == f"unknown({unknown_code})"


def test_bug10_cli_inspect_plain_text_real_plans(tmp_path):
    """BUG-10: export real .otplan files and verify plain-text inspect Input/Output dtype display."""
    from nn import DTYPE_MAP, DTYPE_TO_NUMPY, Graph, Tensor
    from nn.Operators import Cast
    from nn.otplan import OTPlanSession

    lib_so = ROOT / "tensor_ops.so"
    if not lib_so.exists():
        pytest.skip("tensor_ops.so has not been built")

    plans = {}
    for dt in _BUG10_REAL_PLAN_DTYPES:
        np_dt = DTYPE_TO_NUMPY[dt]
        p_in = tmp_path / f"in_{dt}.otplan"
        Graph([Cast(["x"], ["y"], dtype="float32")], ["x"], ["y"]).export_otplan(
            str(p_in), Tensor(4, dtype=dt, data=np.zeros(4, dtype=np_dt))
        )
        p_out = tmp_path / f"out_{dt}.otplan"
        Graph([Cast(["x"], ["y"], dtype=dt)], ["x"], ["y"]).export_otplan(
            str(p_out), Tensor(4, dtype="float32", data=np.zeros(4, dtype=np.float32))
        )
        assert OTPlanSession(str(p_in)).input_specs[0]["dtype"] == dt
        assert OTPlanSession(str(p_out)).output_specs[0]["dtype"] == dt
        plans[dt] = (p_in, p_out, int(np.dtype(np_dt).itemsize) * 4)
    assert len({DTYPE_MAP[d] for d in plans}) == len(_BUG10_REAL_PLAN_DTYPES)

    full_cxx20 = _find_cxx_supporting(
        "#include <bit>\n#include <semaphore>\n"
        "#if __cplusplus < 202002L\n#error need cpp20\n#endif\n"
        "int main() { return static_cast<int>(std::bit_cast<unsigned>(0.0f)); }\n"
    )
    cli_bin = tmp_path / "orinflow_inspect_bin"
    if full_cxx20 is not None:
        env = os.environ.copy()
        env["CXX"] = full_cxx20
        subprocess.run(
            ["bash", "--norc", str(ROOT / "tools" / "commands" / "build_orinflow_cli.sh"), "--output", str(cli_bin)],
            cwd=str(ROOT),
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
    else:
        # Host lacks full C++20 libstdc++ (std::bit_cast/<semaphore> needed by orinflow.hpp/otplan_serve_cli.cpp);
        # compile verbatim dtype_label + cmd_inspect from orinflow_cli.cpp directly against real ot::Session + tensor_ops.so.
        session_cxx = _find_cxx_supporting("#include <concepts>\n#include <span>\nint main() { return 0; }\n")
        assert session_cxx is not None, "C++20 compiler with <concepts> and <span> (e.g. g++-10+) required"
        cli_text = (ROOT / "c_runtime" / "orinflow_cli.cpp").read_text(encoding="utf-8")
        label_src = _extract_cli_block(
            cli_text,
            ("static constexpr const char* kDtypeLabels[]", "static const char* dtype_label(int dt)"),
            r"^static [^\n]*dtype_label\(int dt\) \{.*?^\}\n",
        )
        inspect_src = _extract_cli_block(
            cli_text,
            ("static int cmd_inspect(int argc, char** argv)",),
            r"^static int cmd_inspect\(int argc, char\*\* argv\) \{.*?^\}\n",
        )
        runner_cpp = tmp_path / "inspect_runner.cpp"
        runner_cpp.write_text(
            '#include "orinflow/orinflow.h"\n'
            '#include "otplan_cpp.hpp"\n'
            "#include <cstdio>\n#include <string>\n"
            "namespace orinflow { using Session = ot::Session; }\n"
            + label_src
            + "\n"
            + inspect_src
            + "\nint main(int argc, char** argv) {\n"
            + '    if (argc >= 2 && std::string(argv[1]) == "inspect") return cmd_inspect(argc - 2, argv + 2);\n'
            + "    return cmd_inspect(argc - 1, argv + 1);\n}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                session_cxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{ROOT / 'include'}",
                f"-I{ROOT / 'c_runtime'}",
                str(runner_cpp),
                "-ldl",
                "-lpthread",
                "-lm",
                "-o",
                str(cli_bin),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    for dt, (p_in, p_out, nbytes) in plans.items():
        plain_in = subprocess.run(
            [str(cli_bin), "inspect", str(p_in), "--backend", str(lib_so)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert f"  Input[0] x ({dt}, {nbytes} B)" in plain_in, plain_in
        assert "  Output[0] y (float32, 16 B)" in plain_in, plain_in
        assert "other" not in plain_in

        plain_out = subprocess.run(
            [str(cli_bin), "inspect", str(p_out), "--backend", str(lib_so)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert "  Input[0] x (float32, 16 B)" in plain_out, plain_out
        assert f"  Output[0] y ({dt}, {nbytes} B)" in plain_out, plain_out
        assert "other" not in plain_out

    # Verify --json output remains unchanged and valid JSON.
    json_out = subprocess.run(
        [str(cli_bin), "inspect", str(plans["float16"][0]), "--backend", str(lib_so), "--json"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    parsed = json.loads(json_out)
    assert parsed["framework"] == "OrinFlow"
    assert parsed["num_inputs"] == 1 and parsed["num_outputs"] == 1
