import argparse
import hashlib
import json
from pathlib import Path

from tools.audit_ops import build_tiered_audit_report
from tools.verify_all import build_steps, cleanup_artifacts, verify_runtime_evidence_for_run


def _args(**overrides):
    values = {
        "skip_cuda": False,
        "skip_numerical": False,
        "skip_audit": False,
        "skip_model_suite": False,
        "keep_artifacts": False,
        "iterations": 20,
        "op": None,
        "force_cuda_compile": False,
        "run_id": "test-run-001",
        "evidence_report": "result/numerical_evidence.json",
        "tiered_summary": "result/runtime_evidence_summary.json",
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_skip_cuda_plan_omits_cuda_and_numerical_steps():
    steps = build_steps(_args(skip_cuda=True), Path("/repo"))
    names = [step.name for step in steps]

    assert "compile CUDA verifiers" not in names
    assert "run numerical correctness checks" not in names
    assert "summarize runtime numerical evidence" not in names
    assert "audit strict static operator coverage" in names
    assert "--require-cuda" not in steps[0].command


def test_full_plan_includes_numerical_filters_and_post_numerical_evidence_summary():
    steps = build_steps(_args(iterations=3, op=["add", "mul"], run_id="run-abc"), Path("/repo"))
    names = [step.name for step in steps]
    numerical_step = next(step for step in steps if step.name == "run numerical correctness checks")
    compile_step = next(step for step in steps if step.name == "compile CUDA verifiers")
    audit_step = next(step for step in steps if step.name == "audit strict static operator coverage")
    summary_step = next(step for step in steps if step.name == "summarize runtime numerical evidence")

    assert names.index("audit strict static operator coverage") < names.index("run numerical correctness checks")
    assert names.index("run numerical correctness checks") < names.index("summarize runtime numerical evidence")
    assert audit_step.command[-2:] == ["--strict", "--no-output"]
    assert compile_step.command[-4:] == ["--op", "add", "--op", "mul"]
    assert "--report-json" in numerical_step.command
    assert "--run-id" in numerical_step.command
    assert "run-abc" in numerical_step.command
    assert numerical_step.command[-7:] == [
        "--iterations",
        "3",
        "--skip-plots",
        "--op",
        "add",
        "--op",
        "mul",
    ]
    assert "--expected-run-id" in summary_step.command
    assert "run-abc" in summary_step.command
    assert "--strict-evidence" in summary_step.command
    assert summary_step.command[-4:] == ["--expected-op", "add", "--expected-op", "mul"]


def test_full_unfiltered_plan_requires_full_plan_in_evidence_summary():
    steps = build_steps(_args(iterations=1, op=None, run_id="run-full"), Path("/repo"))
    summary_step = next(step for step in steps if step.name == "summarize runtime numerical evidence")
    assert "--require-full-plan" in summary_step.command
    assert "--expected-op" not in summary_step.command


def test_cuda_compile_step_can_force_rebuild():
    steps = build_steps(_args(force_cuda_compile=True, op=["add"]), Path("/repo"))
    compile_step = next(step for step in steps if step.name == "compile CUDA verifiers")

    assert compile_step.command[-3:] == ["--force", "--op", "add"]


def test_skip_audit_plan_omits_strict_audit_step():
    steps = build_steps(_args(skip_audit=True), Path("/repo"))
    names = [step.name for step in steps]

    assert "audit strict static operator coverage" not in names


def test_default_plan_includes_representative_model_suite():
    steps = build_steps(_args(skip_cuda=True), Path("/repo"))
    model_step = next(step for step in steps if step.name == "run representative model suite")

    assert model_step.command[-1] == "tools/model_suite.py"


def test_model_suite_step_can_be_skipped_or_keep_artifacts():
    skipped = build_steps(_args(skip_cuda=True, skip_model_suite=True), Path("/repo"))
    kept = build_steps(_args(skip_cuda=True, keep_artifacts=True), Path("/repo"))

    assert "run representative model suite" not in [step.name for step in skipped]
    model_step = next(step for step in kept if step.name == "run representative model suite")
    assert model_step.command[-1] == "--keep-artifacts"


def test_reused_previous_run_json_with_identical_hashes_is_historical_only(tmp_path):
    tested_bin = tmp_path / "tensor_ops.so"
    tested_bin.write_bytes(b"fake-c-backend-binary")
    ref_bin = tmp_path / "verify_add"
    ref_bin.write_bytes(b"fake-verify-add-binary")

    tested_sha = hashlib.sha256(tested_bin.read_bytes()).hexdigest()
    ref_sha = hashlib.sha256(ref_bin.read_bytes()).hexdigest()

    report_path = tmp_path / "numerical_evidence.json"
    report = {
        "schema_version": 1,
        "run_id": "round-1",
        "timestamp_utc": "2026-12-20T00:00:00+00:00",
        "onnx_version": "1.21.0",
        "iterations": 1,
        "requested_ops": ["add"],
        "selected_ops": ["add"],
        "planned_case_count": 1,
        "completed_case_count": 1,
        "completion_status": "completed",
        "cases": [
            {
                "case_id": "add#0:[[4],[4]]:float32,float32->float32",
                "op_name": "add",
                "op_class": "ADD",
                "op_version": "14",
                "comparison_mode": "tolerance",
                "numeric_valid_samples": 4,
                "exact_valid_samples": 0,
                "iterations_requested": 1,
                "iterations_passed": 1,
                "status": "passed",
                "tested_artifact": {
                    "artifact_kind": "cpu_c_backend",
                    "path": str(tested_bin),
                    "sha256": tested_sha,
                    "actual_backend": "cpu",
                    "execution_path": "native_c",
                    "called_symbols": ["add_forward"],
                },
                "reference_artifact": {
                    "artifact_kind": "standalone_cuda_verifier",
                    "verifier_name": "verify_add",
                    "path": str(ref_bin),
                    "sha256": ref_sha,
                    "backend": "standalone_cuda_verifier",
                    "executed": True,
                },
            }
        ],
    }
    report_path.write_text(json.dumps(report), encoding="utf-8")

    # Round 1 matches expected run_id + plan + completed -> valid executed
    r1 = verify_runtime_evidence_for_run(report_path, expected_run_id="round-1", expected_ops=["add"])
    assert r1["current_run_valid"] is True
    assert r1["historical_only"] is False

    # Round 2 skipped/aborted and left Round 1 JSON on disk with identical binary hashes
    r2 = verify_runtime_evidence_for_run(report_path, expected_run_id="round-2", expected_ops=["add"])
    assert r2["current_run_valid"] is False
    assert r2["historical_only"] is True
    assert "run_id_mismatch" in r2["run_downgrade_reasons"]

    tiered_r2 = build_tiered_audit_report(
        evidence_path=report_path,
        expected_run_id="round-2",
        expected_ops=["add"],
    )
    assert tiered_r2["artifact_tracks"]["cpu_c_backend"]["tier_counts"]["executed"] == 0
    assert tiered_r2["artifact_tracks"]["standalone_cuda_verifier"]["tier_counts"]["executed"] == 0
    add_entry = next(op for op in tiered_r2["operators"] if op["class_name"] == "ADD")
    assert add_entry["runtime_status"] == "historical"

    # Plan mismatch (expected add+mul, report only ran add) must also fail current-run check
    plan_mismatch = verify_runtime_evidence_for_run(
        report_path, expected_run_id="round-1", expected_ops=["add", "mul"]
    )
    assert plan_mismatch["current_run_valid"] is False
    assert "selected_plan_mismatch" in plan_mismatch["run_downgrade_reasons"]

    # Interrupted/incomplete run must never count as executed
    report["completion_status"] = "incomplete"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    incomplete = verify_runtime_evidence_for_run(
        report_path, expected_run_id="round-1", expected_ops=["add"]
    )
    assert incomplete["current_run_valid"] is False
    assert any(r.startswith("incomplete_run:") for r in incomplete["run_downgrade_reasons"])


def test_cleanup_artifacts_removes_known_generated_paths(tmp_path):
    (tmp_path / "cache").mkdir()
    (tmp_path / "onnx_model").mkdir()
    (tmp_path / "result").mkdir()
    (tmp_path / ".pytest_cache").mkdir()
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__pycache__").mkdir()
    (tmp_path / "nn").mkdir()
    (tmp_path / "tensor_ops.so").write_bytes(b"compiled")
    (tmp_path / "tensor_ops_asan.so").write_bytes(b"asan")
    (tmp_path / "nn" / "tensor_ops.so").write_bytes(b"packaged")

    cleanup_artifacts(tmp_path)

    assert not (tmp_path / "cache").exists()
    assert not (tmp_path / "onnx_model").exists()
    assert not (tmp_path / "result").exists()
    assert not (tmp_path / ".pytest_cache").exists()
    assert not (tmp_path / "pkg" / "__pycache__").exists()
    assert not (tmp_path / "tensor_ops.so").exists()
    assert not (tmp_path / "tensor_ops_asan.so").exists()
    assert not (tmp_path / "nn" / "tensor_ops.so").exists()
