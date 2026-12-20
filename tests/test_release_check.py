import tomllib

from tools.release_check import (
    C_BACKEND_MAX_SHARD_LINES,
    REQUIRED_FILES,
    REQUIRED_MAKE_TARGETS,
    REQUIRED_SCRIPTS,
    _check_c_backend_shard_budgets,
    _check_cibuildwheel_config,
    _check_heavy_gate_artifact_retention,
    _check_pyproject,
    _check_release_evidence_checklist,
    _check_release_evidence_workflow,
    _check_release_trend_history,
    _check_release_trend_manifest,
)


def test_release_check_accepts_core_and_optional_dependency_split():
    with open("pyproject.toml", "rb") as handle:
        pyproject = tomllib.load(handle)

    assert _check_pyproject(pyproject) == []


def _pyproject_with_cibuildwheel():
    return {
        "tool": {
            "cibuildwheel": {
                "build": "cp310-manylinux_x86_64 cp311-manylinux_x86_64 cp312-manylinux_x86_64",
                "skip": "*musllinux*",
                "linux": {
                    "archs": ["x86_64"],
                    "manylinux-x86_64-image": "manylinux2014",
                },
                "before-build": (
                    "rm -rf build dist onnx_translator.egg-info result onnx_model cache wheelhouse "
                    "tensor_ops.so tensor_ops_asan.so nn/tensor_ops.so"
                ),
            }
        }
    }


def test_cibuildwheel_release_check_accepts_manylinux_runtime_matrix():
    assert _check_cibuildwheel_config(_pyproject_with_cibuildwheel(), "cibuildwheel>=2.20") == []


def test_cibuildwheel_release_check_requires_full_python_matrix_and_external_smoke():
    pyproject = _pyproject_with_cibuildwheel()
    pyproject["tool"]["cibuildwheel"]["build"] = "cp312-manylinux_x86_64"
    pyproject["tool"]["cibuildwheel"]["test-command"] = "python -c \"pass\""
    pyproject["tool"]["cibuildwheel"]["before-build"] = "rm -rf tensor_ops.so"

    failures = _check_cibuildwheel_config(pyproject, "")

    assert "cibuildwheel.build is missing: cp310-manylinux_x86_64, cp311-manylinux_x86_64" in failures
    assert "cibuildwheel.test-command must stay unset; use wheelhouse-smoke after build instead" in failures
    assert "cibuildwheel.before-build must clean build" in failures
    assert "cibuildwheel.before-build must clean onnx_translator.egg-info" in failures
    assert "cibuildwheel.before-build must clean tensor_ops_asan.so" in failures
    assert "requirements-dev.txt must include cibuildwheel" in failures


def test_release_check_requires_full_manylinux_make_targets():
    assert "manylinux-wheels-full:" in REQUIRED_MAKE_TARGETS
    assert "manylinux-wheelhouse-check-full:" in REQUIRED_MAKE_TARGETS


def test_release_check_requires_fixed_runner_performance_target():
    assert "benchmark-fixed-runner-check:" in REQUIRED_MAKE_TARGETS


def test_release_check_requires_full_cuda_target():
    assert "verify-cuda-full:" in REQUIRED_MAKE_TARGETS


def test_release_check_requires_onnx_semantic_matrix_gate():
    assert "onnx-translator-onnx-semantic-matrix" in REQUIRED_SCRIPTS
    assert "onnx-semantic-matrix:" in REQUIRED_MAKE_TARGETS
    assert "tools/onnx_semantic_matrix.py" in REQUIRED_FILES
    assert "docs/onnx_semantic_matrix.json" in REQUIRED_FILES
    assert "docs/onnx_semantic_matrix.md" in REQUIRED_FILES


def test_release_check_requires_release_dashboard_gate():
    assert "onnx-translator-release-dashboard" in REQUIRED_SCRIPTS
    assert "release-dashboard:" in REQUIRED_MAKE_TARGETS
    assert "tools/release_dashboard.py" in REQUIRED_FILES


def test_release_check_requires_release_evidence_checklist():
    assert "docs/release_evidence_checklist.md" in REQUIRED_FILES
    assert _check_release_evidence_checklist() == []


def test_release_check_requires_ci_release_evidence_dashboard_artifact():
    assert _check_release_evidence_workflow() == []


def test_release_check_requires_release_trend_manifest():
    assert "docs/release_trend_manifest.json" in REQUIRED_FILES
    assert _check_release_trend_manifest() == []


def test_release_check_requires_release_trend_history():
    assert "onnx-translator-release-trend-history" in REQUIRED_SCRIPTS
    assert "release-trend-history:" in REQUIRED_MAKE_TARGETS
    assert "release-trend-history-refresh:" in REQUIRED_MAKE_TARGETS
    assert "tools/release_trend_history.py" in REQUIRED_FILES
    assert "docs/release_trend_history.json" in REQUIRED_FILES
    assert _check_release_trend_history() == []


def test_release_check_requires_heavy_gate_artifact_retention():
    assert _check_heavy_gate_artifact_retention() == []


def test_release_check_requires_split_audit_data_module():
    assert "tools/audit_operator_data.py" in REQUIRED_FILES


def test_release_check_requires_split_dtype_header():
    assert "tensor_ops/tensor_ops_dtype.h" in REQUIRED_FILES


def test_release_check_requires_c_backend_shard_budget():
    assert C_BACKEND_MAX_SHARD_LINES == 325
    for path in [
        "tensor_ops/tensor_ops_activation_extra.c",
        "tensor_ops/tensor_ops_compare_logic.c",
        "tensor_ops/tensor_ops_conv_quant.c",
        "tensor_ops/tensor_ops_detection_sampling.c",
        "tensor_ops/tensor_ops_global_pool.c",
        "tensor_ops/tensor_ops_layout_sequence.c",
        "tensor_ops/tensor_ops_loss.c",
        "tensor_ops/tensor_ops_pool_roi.c",
        "tensor_ops/tensor_ops_recurrent.c",
        "tensor_ops/tensor_ops_shape_grid.c",
        "tensor_ops/tensor_ops_softmax_family.c",
    ]:
        assert path in REQUIRED_FILES
    assert _check_c_backend_shard_budgets() == []


def test_release_check_semantic_matrix_function_and_process_gates(tmp_path, monkeypatch):
    import hashlib
    import os
    import subprocess
    import sys
    from pathlib import Path
    from tools import onnx_semantic_matrix, release_check

    # 1. Function-level check on synced repository baseline passes with 0 failures and 0 writes
    orig_json = release_check.ONNX_SEMANTIC_MATRIX_JSON
    orig_md = release_check.ONNX_SEMANTIC_MATRIX_MARKDOWN
    orig_json_sha = hashlib.sha256(orig_json.read_bytes()).hexdigest()
    orig_md_sha = hashlib.sha256(orig_md.read_bytes()).hexdigest()

    payload, failures = release_check._check_onnx_semantic_matrix()
    assert failures == []
    assert payload["static_covered_count"] == payload["official_onnx_latest_count"] == 200
    assert payload["onnx_version"] == "1.21.0"
    assert payload["onnx_max_opset"] == 26
    assert hashlib.sha256(orig_json.read_bytes()).hexdigest() == orig_json_sha
    assert hashlib.sha256(orig_md.read_bytes()).hexdigest() == orig_md_sha

    # 2. Function-level check on drifted Markdown & missing JSON catches specific reasons with 0 writes
    tmp_json = tmp_path / "matrix.json"
    tmp_md = tmp_path / "matrix.md"
    tmp_json.write_bytes(orig_json.read_bytes())
    tmp_md.write_text(
        orig_md.read_text(encoding="utf-8").replace("`Add` | 14", "`Add` | 99", 1),
        encoding="utf-8",
    )
    old_ts = 1700000000
    os.utime(tmp_json, (old_ts, old_ts))
    os.utime(tmp_md, (old_ts, old_ts))

    monkeypatch.setattr(release_check, "ONNX_SEMANTIC_MATRIX_JSON", tmp_json)
    monkeypatch.setattr(release_check, "ONNX_SEMANTIC_MATRIX_MARKDOWN", tmp_md)
    _p, md_failures = release_check._check_onnx_semantic_matrix()
    assert any("Markdown report is stale or drifted" in msg for msg in md_failures)
    assert int(tmp_md.stat().st_mtime) == old_ts

    tmp_json.unlink()
    _p, missing_failures = release_check._check_onnx_semantic_matrix()
    assert any("JSON report is missing" in msg for msg in missing_failures)
    assert not tmp_json.exists()

    # 3. Process-level check on tools/onnx_semantic_matrix.py --check (pass vs drift)
    proc_ok = subprocess.run(
        [sys.executable, "tools/onnx_semantic_matrix.py", "--check"],
        capture_output=True,
        text=True,
    )
    assert proc_ok.returncode == 0
    assert "read-only" in proc_ok.stdout

    proc_fail = subprocess.run(
        [
            sys.executable,
            "tools/onnx_semantic_matrix.py",
            "--check",
            "--json",
            str(orig_json),
            "--markdown",
            str(tmp_md),
        ],
        capture_output=True,
        text=True,
    )
    assert proc_fail.returncode == 1
    assert "Markdown report is stale or drifted" in proc_fail.stderr
    assert int(tmp_md.stat().st_mtime) == old_ts

    # 4. Process-level isolated check on tools/release_check.py when tensor_ops.so is present
    if (Path(release_check.ROOT) / "tensor_ops.so").is_file():
        proc_rc = subprocess.run(
            [sys.executable, "tools/release_check.py"],
            capture_output=True,
            text=True,
        )
        assert proc_rc.returncode == 0, proc_rc.stderr
        assert "static covered / weak / deprecated aliases" in proc_rc.stdout
