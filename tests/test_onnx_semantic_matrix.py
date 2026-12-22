from tools import onnx_semantic_matrix
from tools.audit_ops import OperatorInfo


def _info(class_name, *, numerical=True, cuda=True, c_runtime=True):
    c_functions = (f"{class_name.lower()}_forward",) if c_runtime else ()
    return OperatorInfo(
        class_name=class_name,
        line=1,
        bases=("Ops",),
        has_forward=True,
        has_forward_shape=True,
        c_functions=c_functions,
        c_runtime_functions=c_functions,
        c_runtime_kind="C-backed" if c_runtime else "Python orchestration",
        runtime_uses_numpy=False,
        import_supported=True,
        cuda_verified=cuda,
        numerical_planned=numerical,
        status="已接入数值与CUDA计划（静态）" if numerical and cuda else "已有 pytest 语义用例（静态）",
        notes=(),
    )


def test_deprecated_official_aliases_are_verified_by_canonical_operator_classes(monkeypatch):
    infos = [_info("ScatterElements"), _info("Resize")]
    metadata = {"operator_class_count": len(infos)}

    monkeypatch.setattr(onnx_semantic_matrix, "audit", lambda: (infos, metadata))
    monkeypatch.setattr(
        onnx_semantic_matrix,
        "parse_latest_official_schema_details",
        lambda: (
            {
                "SCATTER": {"op_type": "Scatter", "since_version": 11, "deprecated": True},
                "UPSAMPLE": {"op_type": "Upsample", "since_version": 10, "deprecated": True},
            },
            None,
        ),
    )
    monkeypatch.setattr(onnx_semantic_matrix, "parse_import_supported_raw_ops", lambda: {"Scatter", "Upsample"})
    monkeypatch.setattr(onnx_semantic_matrix, "parse_import_supported_ops", lambda: set())

    payload, failures = onnx_semantic_matrix.build_matrix()

    assert failures == []
    assert payload["static_covered_count"] == 2
    assert "verified_count" not in payload
    assert payload["missing_or_weak_count"] == 0
    assert payload["deprecated_alias_count"] == 2

    rows = {row["op_type"]: row for row in payload["rows"]}
    assert rows["Scatter"]["direct_operator_classes"] == []
    assert rows["Scatter"]["semantic_alias"] == {
        "kind": "deprecated_alias",
        "canonical_operator_classes": ["ScatterElements"],
    }
    assert rows["Scatter"]["static_coverage_status"] == "static_covered"
    assert rows["Upsample"]["semantic_alias"]["canonical_operator_classes"] == ["Resize"]


def test_row_status_distinguishes_runtime_only_from_strong_semantic_evidence():
    assert onnx_semantic_matrix.row_status(True, [_info("Resize")], {"c_runtime"}) == "runtime_only"
    assert (
        onnx_semantic_matrix.row_status(True, [_info("Resize")], {"c_runtime", "numerical_plan"})
        == "static_covered"
    )
    assert onnx_semantic_matrix.row_status(False, [_info("Resize")], {"numerical_plan"}) == "missing_import"


def test_build_matrix_reports_missing_rows_without_crashing(monkeypatch):
    monkeypatch.setattr(onnx_semantic_matrix, "audit", lambda: ([], {"operator_class_count": 0}))
    monkeypatch.setattr(
        onnx_semantic_matrix,
        "parse_latest_official_schema_details",
        lambda: (
            {
                "NEWOP": {"op_type": "NewOp", "since_version": 1, "deprecated": False},
            },
            None,
        ),
    )
    monkeypatch.setattr(onnx_semantic_matrix, "parse_import_supported_raw_ops", lambda: set())
    monkeypatch.setattr(onnx_semantic_matrix, "parse_import_supported_ops", lambda: set())

    payload, failures = onnx_semantic_matrix.build_matrix()

    assert payload["missing_or_weak_count"] == 1
    assert failures == ["NewOp: missing_import"]


from pathlib import Path


def _sha256_file(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_valid_case(
    op_name: str,
    op_class: str,
    tested_path: Path,
    ref_path: Path,
    *,
    case_id: str | None = None,
    comparison_mode: str = "tolerance",
    numeric_valid_samples: int = 16,
    exact_valid_samples: int = 0,
    status: str = "passed",
    artifact_kind: str = "cpu_c_backend",
    actual_backend: str = "cpu",
    execution_path: str = "native_c",
    called_symbols: list[str] | None = None,
    ref_executed: bool = True,
):
    return {
        "case_id": case_id or f"{op_name}#0:[[4],[4]]:float32->float32",
        "op_name": op_name,
        "op_class": op_class,
        "op_version": "17",
        "shapes": [[4]],
        "dtypes": ["float32"],
        "out_dtype": "float32",
        "attrs": {},
        "iterations_requested": 1,
        "iterations_passed": 1 if status == "passed" else 0,
        "comparison_mode": comparison_mode,
        "numeric_valid_samples": numeric_valid_samples,
        "exact_valid_samples": exact_valid_samples,
        "status": status,
        "tested_artifact": {
            "artifact_kind": artifact_kind,
            "path": str(tested_path) if tested_path is not None else None,
            "sha256": _sha256_file(tested_path) if tested_path is not None else None,
            "actual_backend": actual_backend,
            "execution_path": execution_path,
            "called_symbols": [f"{op_name}_forward"] if called_symbols is None else called_symbols,
        },
        "reference_artifact": {
            "artifact_kind": "standalone_cuda_verifier",
            "verifier_name": f"verify_{op_name}",
            "path": str(ref_path) if ref_path is not None else None,
            "sha256": _sha256_file(ref_path) if ref_path is not None else None,
            "backend": "standalone_cuda_verifier",
            "executed": ref_executed,
        },
    }


def _write_report(path: Path, cases: list[dict], *, run_id: str = "run-1", completion_status: str = "completed"):
    import json

    selected_ops = sorted({c["op_name"] for c in cases})
    payload = {
        "schema_version": 1,
        "run_id": run_id,
        "timestamp_utc": "2026-12-20T00:00:00+00:00",
        "onnx_version": "1.21.0",
        "iterations": 1,
        "requested_ops": selected_ops,
        "selected_ops": selected_ops,
        "planned_case_count": len(cases),
        "completed_case_count": len(cases),
        "completion_status": completion_status,
        "cases": cases,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_single_op_staleness_degrades_only_mutated_verifier(tmp_path):
    from tools.audit_ops import build_tiered_audit_report

    c_lib = tmp_path / "tensor_ops.so"
    c_lib.write_bytes(b"cpu-c-backend-v1")
    v_add = tmp_path / "verify_add"
    v_add.write_bytes(b"verify-add-v1")
    v_mul = tmp_path / "verify_mul"
    v_mul.write_bytes(b"verify-mul-v1")

    report_path = tmp_path / "report.json"
    _write_report(
        report_path,
        [
            _make_valid_case("add", "ADD", c_lib, v_add),
            _make_valid_case("mul", "MUL", c_lib, v_mul),
        ],
    )

    before = build_tiered_audit_report(evidence_path=report_path, expected_run_id="run-1")
    before_ops = {op["class_name"]: op for op in before["operators"]}
    assert before_ops["ADD"]["tracks"]["cpu_c_backend"] == "executed"
    assert before_ops["ADD"]["tracks"]["standalone_cuda_verifier"] == "executed"
    assert before_ops["ADD"]["tracks"]["deployment_cuda_runtime"] != "executed"
    assert before_ops["MUL"]["tracks"]["cpu_c_backend"] == "executed"
    assert before_ops["MUL"]["tracks"]["standalone_cuda_verifier"] == "executed"

    # Replace ONLY verify_mul on disk -> add stays executed, mul degrades!
    v_mul.write_bytes(b"verify-mul-v2-rebuilt")
    after = build_tiered_audit_report(evidence_path=report_path, expected_run_id="run-1")
    after_ops = {op["class_name"]: op for op in after["operators"]}
    assert after_ops["ADD"]["tracks"]["cpu_c_backend"] == "executed"
    assert after_ops["ADD"]["tracks"]["standalone_cuda_verifier"] == "executed"
    assert after_ops["ADD"]["runtime_status"] == "executed"
    assert after_ops["MUL"]["tracks"]["cpu_c_backend"] != "executed"
    assert after_ops["MUL"]["tracks"]["standalone_cuda_verifier"] != "executed"
    assert after_ops["MUL"]["runtime_status"] == "degraded"
    assert "stale_reference_artifact" in after_ops["MUL"]["degrade_reasons"]


def test_exact_op_matching_forbids_alias_propagation(tmp_path):
    c_lib = tmp_path / "tensor_ops.so"
    c_lib.write_bytes(b"cpu-c-backend")
    v_resize = tmp_path / "verify_resize"
    v_resize.write_bytes(b"verify-resize")
    v_scatter = tmp_path / "verify_scatter_elements"
    v_scatter.write_bytes(b"verify-scatter-elements")

    report_path = tmp_path / "alias_report.json"
    _write_report(
        report_path,
        [
            _make_valid_case("resize", "Resize", c_lib, v_resize),
            _make_valid_case("scatter_elements", "ScatterElements", c_lib, v_scatter),
        ],
    )

    tiered = onnx_semantic_matrix.build_tiered_matrix(evidence_path=report_path, expected_run_id="run-1")
    rows = {row["op_type"]: row for row in tiered["rows"]}

    assert rows["Resize"]["runtime_evidence"] == "executed"
    assert rows["Resize"]["tracks"]["cpu_c_backend"] == "executed"
    assert rows["Resize"]["tracks"]["deployment_cuda_runtime"] != "executed"
    assert rows["Upsample"]["semantic_alias"]["canonical_operator_classes"] == ["Resize"]
    assert rows["Upsample"]["runtime_evidence"] == "unverified"
    assert rows["Upsample"]["tracks"]["cpu_c_backend"] != "executed"

    assert rows["ScatterElements"]["runtime_evidence"] == "executed"
    assert rows["Scatter"]["semantic_alias"]["canonical_operator_classes"] == ["ScatterElements"]
    assert rows["Scatter"]["runtime_evidence"] == "unverified"
    assert rows["Scatter"]["tracks"]["cpu_c_backend"] != "executed"


def test_dropout_default_training_runs_numpy_not_c_backend(tmp_path):
    import os
    import numpy as np
    import pytest
    import nn
    from nn import Tensor
    from nn.operators.random_ops import Dropout
    from tools.numerical.runner_nps import run_nps_forward

    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip(f"C backend library not built: {nn.TENSOR_OPS_LIB_PATH}")

    # Default Dropout (tools/numerical/cli.py#L766: training=1, ratio=0.5) runs NumPy!
    x = Tensor(2, 3, dtype="float32", data=np.arange(6, dtype=np.float32).reshape(2, 3))
    ratio = Tensor(1, dtype="float32", data=np.asarray([0.5], dtype=np.float32))
    train = Tensor(1, dtype="bool", data=np.asarray([True], dtype=np.bool_))

    res_train = run_nps_forward(
        Dropout,
        "dropout",
        [x, ratio, train],
        {"ratio_value": 0.5, "training_mode_value": 1, "seed": 0},
        "float32",
    )
    assert res_train.execution_path == "python_numpy"
    assert res_train.actual_backend == "python_numpy"
    assert res_train.artifact_kind == "python_numpy"
    assert res_train.called_symbols == ()

    # Contrast: inference Dropout (training=0) actually calls C dropout_forward
    infer = Tensor(1, dtype="bool", data=np.asarray([False], dtype=np.bool_))
    res_infer = run_nps_forward(
        Dropout,
        "dropout",
        [x, ratio, infer],
        {"ratio_value": 0.5, "training_mode_value": 0, "seed": 0},
        "float32",
    )
    assert res_infer.execution_path == "native_c"
    assert res_infer.actual_backend == "cpu"
    assert res_infer.artifact_kind == "cpu_c_backend"
    assert "dropout_forward" in res_infer.called_symbols


def test_unknown_execution_path_and_empty_called_symbols_downgrade(tmp_path):
    import numpy as np
    from nn import Tensor
    from tools.audit_ops import build_tiered_audit_report
    from tools.numerical.runner_nps import run_nps_forward

    x = Tensor(2, 3, dtype="float32", data=np.arange(6, dtype=np.float32).reshape(2, 3))

    # Unknown / mock lib object calling *_forward MUST downgrade to unknown
    class _FakeLib:
        def foo_forward(self):
            return 0

    class _FakeOpWithMockLib:
        def __init__(self, **_kwargs):
            self.lib = _FakeLib()

        def forward(self, inp):
            self.lib.foo_forward()
            return {"tensor": inp}

    res_unknown = run_nps_forward(_FakeOpWithMockLib, "relu", [x], {}, "float32")
    assert res_unknown.execution_path == "unknown"
    assert res_unknown.actual_backend == "unknown"
    assert res_unknown.artifact_kind == "unknown"

    # Having .so/hash/verifier on disk with python_numpy or empty called_symbols NEVER upgrades to executed
    c_lib = tmp_path / "tensor_ops.so"
    c_lib.write_bytes(b"cpu-c-backend")
    v_drop = tmp_path / "verify_dropout"
    v_drop.write_bytes(b"verify-dropout")
    v_add = tmp_path / "verify_add"
    v_add.write_bytes(b"verify-add")
    v_relu = tmp_path / "verify_relu"
    v_relu.write_bytes(b"verify-relu")

    report_path = tmp_path / "dropout_numpy.json"
    _write_report(
        report_path,
        [
            _make_valid_case(
                "dropout",
                "Dropout",
                c_lib,
                v_drop,
                comparison_mode="mixed",
                numeric_valid_samples=6,
                exact_valid_samples=6,
                artifact_kind="python_numpy",
                actual_backend="python_numpy",
                execution_path="python_numpy",
                called_symbols=[],
            ),
            _make_valid_case(
                "add",
                "ADD",
                c_lib,
                v_add,
                called_symbols=[],  # Disk .so + matching hash alone MUST NOT count!
            ),
            _make_valid_case(
                "relu",
                "RELU",
                c_lib,
                v_relu,
                artifact_kind="unknown",
                actual_backend="unknown",
                execution_path="unknown",
                called_symbols=["relu_forward"],
            ),
        ],
    )
    tiered = build_tiered_audit_report(evidence_path=report_path, expected_run_id="run-1")
    ops = {op["class_name"]: op for op in tiered["operators"]}
    assert ops["Dropout"]["runtime_status"] == "degraded"
    assert ops["Dropout"]["tracks"]["cpu_c_backend"] != "executed"
    assert ops["Dropout"]["tracks"]["deployment_cuda_runtime"] != "executed"
    assert "non_native_execution_path:python_numpy" in ops["Dropout"]["degrade_reasons"]
    assert ops["ADD"]["runtime_status"] == "degraded"
    assert ops["ADD"]["tracks"]["cpu_c_backend"] != "executed"
    assert "missing_called_symbols" in ops["ADD"]["degrade_reasons"]
    assert ops["RELU"]["runtime_status"] == "degraded"
    assert ops["RELU"]["tracks"]["cpu_c_backend"] != "executed"
    assert "non_native_execution_path:unknown" in ops["RELU"]["degrade_reasons"]


def test_mixed_and_exact_sample_sufficiency_and_conflict_downgrades(tmp_path, monkeypatch):
    import numpy as np
    from tools.audit_ops import build_tiered_audit_report
    from tools.numerical import runner as numerical_runner
    from tools.numerical.cuda import CudaRunResult, ReferenceArtifact
    from tools.numerical.runner_nps import NpsForwardResult

    # Verify runner.verify_op counts 0 numeric_valid_samples for all-NaN TopK while exact_valid_samples > 0
    nan_vals = np.full((1, 2), np.nan, dtype=np.float32)
    idx_vals = np.asarray([[0, 1]], dtype=np.int64)
    c_lib = tmp_path / "tensor_ops.so"
    c_lib.write_bytes(b"cpu-c-backend")
    v_topk = tmp_path / "verify_topk"
    v_topk.write_bytes(b"verify-topk")

    monkeypatch.setattr(
        numerical_runner,
        "prepare_input_samples",
        lambda *_a, **_kw: [np.full((1, 3), np.nan, dtype=np.float32), np.asarray([2], dtype=np.int64)],
    )
    monkeypatch.setattr(
        numerical_runner,
        "run_nps_forward",
        lambda *_a, **_kw: NpsForwardResult(
            output=nan_vals,
            topk_indices=idx_vals,
            op_version="11",
            execution_path="native_c",
            actual_backend="cpu",
            artifact_kind="cpu_c_backend",
            artifact_path=str(c_lib),
            artifact_sha256=_sha256_file(c_lib),
            called_symbols=("topk_forward",),
        ),
    )
    monkeypatch.setattr(
        numerical_runner,
        "run_cuda_ground_truth",
        lambda *_a, **_kw: CudaRunResult(
            output=nan_vals.copy(),
            sidecars={"tmp_out_idx.bin": idx_vals.copy()},
            artifact=ReferenceArtifact(
                artifact_kind="standalone_cuda_verifier",
                verifier_name="verify_topk",
                path=str(v_topk),
                sha256=_sha256_file(v_topk),
                backend="standalone_cuda_verifier",
                executed=True,
            ),
        ),
    )

    case_rep = {"case_id": "topk#0:all_nan"}
    _abs, _rel, ok = numerical_runner.verify_op(
        object,
        "topk",
        [(1, 3), (1,)],
        ["float32", "int64"],
        "float32",
        init_args={"axis": 1, "largest": 1, "sorted": 1, "k_value": 2},
        iterations=1,
        case_report=case_rep,
    )
    assert ok is True
    assert case_rep["comparison_mode"] == "mixed"
    assert case_rep["numeric_valid_samples"] == 0
    assert case_rep["exact_valid_samples"] == 2

    # Mixed with 0 numeric valid samples MUST downgrade even though indices passed!
    v_bitcast = tmp_path / "verify_bitcast"
    v_bitcast.write_bytes(b"verify-bitcast")
    v_sub = tmp_path / "verify_sub"
    v_sub.write_bytes(b"verify-sub")
    v_div = tmp_path / "verify_div"
    v_div.write_bytes(b"verify-div")
    cuda_lib = tmp_path / "tensor_ops_cuda.so"
    cuda_lib.write_bytes(b"cuda-sim-runtime")

    report_path = tmp_path / "edge_cases.json"
    _write_report(
        report_path,
        [
            case_rep,  # TopK mixed: numeric=0, exact=2 -> MUST degrade!
            _make_valid_case(
                "bitcast",
                "BitCast",
                c_lib,
                v_bitcast,
                comparison_mode="exact",
                numeric_valid_samples=0,
                exact_valid_samples=16,
            ),
            # Partial failure: SUB has one passed + one failed -> MUST degrade!
            _make_valid_case("sub", "SUB", c_lib, v_sub, case_id="sub#0", status="passed"),
            _make_valid_case("sub", "SUB", c_lib, v_sub, case_id="sub#1", status="failed"),
            # Simulated deployment CUDA -> tier simulated (NOT executed or target_verified)
            _make_valid_case(
                "div",
                "DIV",
                cuda_lib,
                v_div,
                artifact_kind="deployment_cuda_runtime",
                actual_backend="cuda_simulated",
                execution_path="native_cuda_simulated",
            ),
        ],
    )
    tiered = build_tiered_audit_report(evidence_path=report_path, expected_run_id="run-1")
    ops = {op["class_name"]: op for op in tiered["operators"]}

    assert ops["TopK"]["runtime_status"] == "degraded"
    assert ops["TopK"]["tracks"]["cpu_c_backend"] != "executed"
    assert "mixed_zero_numeric_valid_samples" in ops["TopK"]["degrade_reasons"]

    assert ops["BitCast"]["runtime_status"] == "executed"
    assert ops["BitCast"]["tracks"]["cpu_c_backend"] == "executed"
    assert ops["BitCast"]["tracks"]["standalone_cuda_verifier"] == "executed"
    assert ops["BitCast"]["tracks"]["deployment_cuda_runtime"] != "executed"

    assert ops["SUB"]["runtime_status"] == "degraded"
    assert ops["SUB"]["tracks"]["cpu_c_backend"] != "executed"

    assert ops["DIV"]["runtime_status"] == "simulated"
    assert ops["DIV"]["tracks"]["deployment_cuda_runtime"] == "simulated"
    assert tiered["artifact_tracks"]["deployment_cuda_runtime"]["tier_counts"]["simulated"] == 1
    assert tiered["artifact_tracks"]["deployment_cuda_runtime"]["tier_counts"]["executed"] == 0
    assert tiered["tier_counts"]["target_verified"] == 0

    # Mutate exact_valid_samples=0 on BitCast -> MUST degrade
    report_zero_exact = tmp_path / "zero_exact.json"
    _write_report(
        report_zero_exact,
        [
            _make_valid_case(
                "bitcast",
                "BitCast",
                c_lib,
                v_bitcast,
                comparison_mode="exact",
                numeric_valid_samples=0,
                exact_valid_samples=0,
            )
        ],
    )
    tiered_zero = build_tiered_audit_report(evidence_path=report_zero_exact, expected_run_id="run-1")
    zero_bc = next(op for op in tiered_zero["operators"] if op["class_name"] == "BitCast")
    assert zero_bc["runtime_status"] == "degraded"
    assert "zero_exact_valid_samples" in zero_bc["degrade_reasons"]


def test_tiered_matrix_cli_does_not_touch_default_static_files(tmp_path):
    static_json = tmp_path / "static.json"
    static_md = tmp_path / "static.md"
    static_json.write_text('{"sentinel": true}\n', encoding="utf-8")
    static_md.write_text("# sentinel\n", encoding="utf-8")
    tiered_out = tmp_path / "tiered.json"

    rc = onnx_semantic_matrix.main(
        [
            "--json",
            str(static_json),
            "--markdown",
            str(static_md),
            "--tiered-json",
            str(tiered_out),
        ]
    )
    assert rc == 0
    assert tiered_out.exists()
    assert static_json.read_text(encoding="utf-8") == '{"sentinel": true}\n'
    assert static_md.read_text(encoding="utf-8") == "# sentinel\n"


def test_bug12_audit_ops_uses_honest_static_labels():
    from tools.audit_ops import audit

    infos, _meta = audit()
    statuses = {info.status for info in infos}
    assert "已通过数值验证" not in statuses
    assert "已通过 pytest 语义验证" not in statuses
    assert "已接入数值与CUDA计划（静态）" in statuses
    assert "已有 pytest 语义用例（静态）" in statuses


def test_bug12_check_is_strictly_readonly_on_pass_and_all_failure_modes(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys

    json_path = tmp_path / "matrix.json"
    md_path = tmp_path / "matrix.md"
    constraints_path = tmp_path / "constraints.txt"
    constraints_path.write_text("onnx==1.21.0\n", encoding="utf-8")

    # Mutually exclusive --check and --write must fail with rc=2 and 0 writes
    res_mutex = subprocess.run(
        [
            sys.executable,
            "tools/onnx_semantic_matrix.py",
            "--check",
            "--write",
            "--json",
            str(json_path),
            "--markdown",
            str(md_path),
            "--constraints",
            str(constraints_path),
        ],
        capture_output=True,
        text=True,
    )
    assert res_mutex.returncode == 2
    assert not json_path.exists()
    assert not md_path.exists()

    # Missing files on --check -> fail with 0 writes (does not even create files)
    assert (
        onnx_semantic_matrix.main(
            [
                "--check",
                "--json",
                str(json_path),
                "--markdown",
                str(md_path),
                "--constraints",
                str(constraints_path),
            ]
        )
        == 1
    )
    assert not json_path.exists()
    assert not md_path.exists()

    # Explicit --write creates synced baseline under locked onnx==1.21.0
    assert (
        onnx_semantic_matrix.main(
            [
                "--write",
                "--json",
                str(json_path),
                "--markdown",
                str(md_path),
                "--constraints",
                str(constraints_path),
            ]
        )
        == 0
    )
    assert json_path.is_file()
    assert md_path.is_file()

    # Record mtime + sha256; force older mtime to catch ANY rewrite on --check!
    old_ts = 1700000000
    os.utime(json_path, (old_ts, old_ts))
    os.utime(md_path, (old_ts, old_ts))
    json_sha = _sha256_file(json_path)
    md_sha = _sha256_file(md_path)

    # 1. Valid synced baseline -> --check exits 0 with 0 disk writes
    assert (
        onnx_semantic_matrix.main(
            [
                "--check",
                "--json",
                str(json_path),
                "--markdown",
                str(md_path),
                "--constraints",
                str(constraints_path),
            ]
        )
        == 0
    )
    assert int(json_path.stat().st_mtime) == old_ts
    assert int(md_path.stat().st_mtime) == old_ts
    assert _sha256_file(json_path) == json_sha
    assert _sha256_file(md_path) == md_sha

    # 2. Markdown-only 1-line drift -> --check fails with 0 disk writes
    orig_md = md_path.read_text(encoding="utf-8")
    drifted_md = orig_md.replace("`Abs` | 13", "`Abs` | 99", 1)
    assert drifted_md != orig_md
    md_path.write_text(drifted_md, encoding="utf-8")
    os.utime(md_path, (old_ts, old_ts))
    drifted_md_sha = _sha256_file(md_path)

    _p, md_failures = onnx_semantic_matrix.check_matrix_files(
        json_path, md_path, constraints_path=constraints_path
    )
    assert any("Markdown report is stale or drifted" in msg for msg in md_failures)
    assert (
        onnx_semantic_matrix.main(
            [
                "--check",
                "--json",
                str(json_path),
                "--markdown",
                str(md_path),
                "--constraints",
                str(constraints_path),
            ]
        )
        == 1
    )
    assert int(md_path.stat().st_mtime) == old_ts
    assert _sha256_file(md_path) == drifted_md_sha
    md_path.write_text(orig_md, encoding="utf-8")
    os.utime(md_path, (old_ts, old_ts))

    # 3. Tampered JSON (op count / since_version) -> --check fails with specific reason & 0 disk writes
    import json

    orig_json_text = json_path.read_text(encoding="utf-8")
    tampered = json.loads(orig_json_text)
    tampered["official_onnx_latest_count"] = 203
    tampered["rows"][0]["since_version"] = 28
    json_path.write_text(json.dumps(tampered, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.utime(json_path, (old_ts, old_ts))
    tampered_sha = _sha256_file(json_path)

    _p, json_failures = onnx_semantic_matrix.check_matrix_files(
        json_path, md_path, constraints_path=constraints_path
    )
    assert any("JSON report is stale" in msg and "203" in msg for msg in json_failures)
    assert (
        onnx_semantic_matrix.main(
            [
                "--check",
                "--json",
                str(json_path),
                "--markdown",
                str(md_path),
                "--constraints",
                str(constraints_path),
            ]
        )
        == 1
    )
    assert int(json_path.stat().st_mtime) == old_ts
    assert _sha256_file(json_path) == tampered_sha
    json_path.write_text(orig_json_text, encoding="utf-8")
    os.utime(json_path, (old_ts, old_ts))

    # 4. Wrong ONNX environment (non-1.21.0) -> BOTH --check and --write MUST fail with 0 disk writes!
    monkeypatch.setattr(onnx_semantic_matrix, "installed_onnx_version", lambda: ("1.22.0", None))
    _p, env_failures = onnx_semantic_matrix.check_matrix_files(
        json_path, md_path, constraints_path=constraints_path
    )
    assert any("onnx==1.22.0" in msg and "onnx==1.21.0" in msg for msg in env_failures)
    assert (
        onnx_semantic_matrix.main(
            [
                "--check",
                "--json",
                str(json_path),
                "--markdown",
                str(md_path),
                "--constraints",
                str(constraints_path),
            ]
        )
        == 1
    )
    assert (
        onnx_semantic_matrix.main(
            [
                "--write",
                "--json",
                str(json_path),
                "--markdown",
                str(md_path),
                "--constraints",
                str(constraints_path),
            ]
        )
        == 1
    )
    assert int(json_path.stat().st_mtime) == old_ts
    assert int(md_path.stat().st_mtime) == old_ts
    assert _sha256_file(json_path) == json_sha
    assert _sha256_file(md_path) == md_sha


def test_bug12_quality_gate_not_reduced_to_file_equality(tmp_path, monkeypatch):
    import json

    # Even if stored JSON+MD exactly match current output, weak rows MUST still fail --check!
    monkeypatch.setattr(onnx_semantic_matrix, "audit", lambda: ([], {"operator_class_count": 0}))
    monkeypatch.setattr(
        onnx_semantic_matrix,
        "parse_latest_official_schema_details",
        lambda: ({"NEWOP": {"op_type": "NewOp", "since_version": 1, "deprecated": False}}, None),
    )
    monkeypatch.setattr(onnx_semantic_matrix, "parse_import_supported_raw_ops", lambda: set())
    monkeypatch.setattr(onnx_semantic_matrix, "parse_import_supported_ops", lambda: set())
    monkeypatch.setattr(onnx_semantic_matrix, "installed_onnx_version", lambda: ("1.21.0", None))

    constraints_path = tmp_path / "constraints.txt"
    constraints_path.write_text("onnx==1.21.0\n", encoding="utf-8")
    payload, raw_failures = onnx_semantic_matrix.build_matrix(constraints_path=constraints_path)
    json_path = tmp_path / "weak.json"
    md_path = tmp_path / "weak.md"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(onnx_semantic_matrix.render_markdown(payload, raw_failures), encoding="utf-8")

    _p, failures = onnx_semantic_matrix.check_matrix_files(
        json_path, md_path, constraints_path=constraints_path
    )
    assert any("weak rows" in msg for msg in failures)
    assert any("deprecated aliases" in msg for msg in failures)


def test_runtime_evidence_rejects_empty_counts_type_path_conflicts_and_reference_promotion(tmp_path):
    import json
    import subprocess
    import sys
    from tools.audit_ops import build_tiered_audit_report

    repo_root = Path(__file__).resolve().parents[1]
    c_lib = tmp_path / "tensor_ops.so"
    c_lib.write_bytes(b"cpu-c-backend")
    cuda_lib = tmp_path / "tensor_ops_cuda.so"
    cuda_lib.write_bytes(b"cuda-runtime")
    v_add = tmp_path / "verify_add"
    v_add.write_bytes(b"verify-add")
    v_div = tmp_path / "verify_div"
    v_div.write_bytes(b"verify-div")

    empty = tmp_path / "empty.json"
    empty.write_text(
        json.dumps(
            dict(
                run_id="r",
                schema_version=1,
                requested_ops=["add"],
                selected_ops=["add"],
                completion_status="completed",
                cases=[],
            )
        ),
        encoding="utf-8",
    )
    pr = subprocess.run(
        [
            sys.executable,
            str(repo_root / "tools/audit_ops.py"),
            "--evidence",
            str(empty),
            "--strict-evidence",
            "--expected-run-id",
            "r",
            "--expected-op",
            "add",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert pr.returncode != 0
    assert "missing_planned_case_count" in pr.stderr
    assert "missing_completed_case_count" in pr.stderr

    # Simulated execution path + target_verified label is contradictory and must not certify.
    rep_bad = tmp_path / "bad_label.json"
    _write_report(
        rep_bad,
        [
            _make_valid_case(
                "div",
                "DIV",
                cuda_lib,
                v_div,
                artifact_kind="deployment_cuda_runtime",
                actual_backend="target_verified",
                execution_path="native_cuda_simulated",
            )
        ],
    )
    tiered_bad = build_tiered_audit_report(evidence_path=rep_bad, expected_run_id="run-1")
    div_bad = next(op for op in tiered_bad["operators"] if op["class_name"] == "DIV")
    assert div_bad["runtime_status"] == "degraded"
    assert any("tested_backend_mismatch" in r for r in div_bad["degrade_reasons"])
    assert tiered_bad["tier_counts"]["target_verified"] == 0

    # Simulated deployment + independently executed verifier must not promote overall tier to executed.
    rep_sim = tmp_path / "sim_plus_verifier.json"
    _write_report(
        rep_sim,
        [
            _make_valid_case(
                "div",
                "DIV",
                cuda_lib,
                v_div,
                artifact_kind="deployment_cuda_runtime",
                actual_backend="cuda_simulated",
                execution_path="native_cuda_simulated",
            )
        ],
    )
    tiered_sim = build_tiered_audit_report(evidence_path=rep_sim, expected_run_id="run-1")
    div_sim = next(op for op in tiered_sim["operators"] if op["class_name"] == "DIV")
    assert div_sim["runtime_status"] == "simulated"
    assert div_sim["tier"] == "simulated"
    assert div_sim["tracks"]["deployment_cuda_runtime"] == "simulated"
    assert div_sim["tracks"]["standalone_cuda_verifier"] == "executed"
    assert tiered_sim["tier_counts"]["executed"] == 0

    # Proper target_verified execution path remains a valid positive.
    rep_tv = tmp_path / "target_verified_ok.json"
    _write_report(
        rep_tv,
        [
            _make_valid_case(
                "add",
                "ADD",
                cuda_lib,
                v_add,
                artifact_kind="deployment_cuda_runtime",
                actual_backend="target_verified",
                execution_path="target_verified",
            )
        ],
    )
    tiered_tv = build_tiered_audit_report(evidence_path=rep_tv, expected_run_id="run-1")
    add_tv = next(op for op in tiered_tv["operators"] if op["class_name"] == "ADD")
    assert add_tv["runtime_status"] == "target_verified"
    assert add_tv["tier"] == "target_verified"
    assert add_tv["tracks"]["deployment_cuda_runtime"] == "target_verified"
    assert tiered_tv["tier_counts"]["target_verified"] == 1

    # Counts must agree with selected plan, cases and completion state.
    mismatch = tmp_path / "count_mismatch.json"
    payload = json.loads(rep_tv.read_text(encoding="utf-8"))
    payload["planned_case_count"] = 2
    payload["completed_case_count"] = 2
    mismatch.write_text(json.dumps(payload), encoding="utf-8")
    evaluated = build_tiered_audit_report(evidence_path=mismatch, expected_run_id="run-1")["run_metadata"]
    assert evaluated["current_run_valid"] is False
    assert "incomplete_case_count" in evaluated["run_downgrade_reasons"]


def test_bug12_static_and_tiered_modes_mutually_exclusive_and_never_overwrite_baseline(tmp_path):
    import hashlib
    import os
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    baseline = tmp_path / "baseline.json"
    sentinel = "sentinel-static-baseline"
    baseline.write_text(sentinel, encoding="utf-8")
    baseline_sha = hashlib.sha256(baseline.read_bytes()).hexdigest()
    other = tmp_path / "tiered.json"
    md = tmp_path / "matrix.md"

    cases = [
        ["--check", "--constraints", str(tmp_path / "missing_constraints.txt"), "--json", str(baseline), "--tiered-json", str(baseline)],
        ["--check", "--json", str(baseline), "--markdown", str(md), "--tiered-json", str(other)],
        ["--write", "--json", str(baseline), "--markdown", str(md), "--tiered-json", str(other)],
        ["--json", str(baseline), "--markdown", str(md), "--tiered-json", os.path.join(str(tmp_path), ".", "baseline.json")],
    ]
    for args in cases:
        res = subprocess.run(
            [sys.executable, str(repo_root / "tools/onnx_semantic_matrix.py"), *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 2, f"args={args} stdout={res.stdout} stderr={res.stderr}"
        assert hashlib.sha256(baseline.read_bytes()).hexdigest() == baseline_sha
        assert not other.exists()


def test_bug13_runtime_evidence_matches_selected_plan_by_case_id_and_spec(tmp_path):
    import json
    import subprocess
    import sys
    from tools.audit_ops import build_tiered_audit_report

    repo_root = Path(__file__).resolve().parents[1]
    c_lib = tmp_path / "tensor_ops.so"
    c_lib.write_bytes(b"cpu-c-backend")
    v_add = tmp_path / "verify_add"
    v_add.write_bytes(b"verify-add")
    case0 = _make_valid_case("add", "ADD", c_lib, v_add, case_id="add#0")
    case1 = _make_valid_case("add", "ADD", c_lib, v_add, case_id="add#1")
    case1["shapes"] = [[128]]
    plan_fields = ("case_id", "op_name", "op_class", "shapes", "dtypes", "out_dtype", "attrs")
    selected_plan = [{k: c[k] for k in plan_fields} for c in (case0, case1)]
    report = tmp_path / "plan_report.json"

    def evaluate(cases, plan=None, *, planned=2, completed=2):
        _write_report(report, cases)
        payload = json.loads(report.read_text(encoding="utf-8"))
        payload["planned_case_count"] = planned
        payload["completed_case_count"] = completed
        if plan is not None:
            payload["selected_plan"] = plan
        report.write_text(json.dumps(payload), encoding="utf-8")
        tiered = build_tiered_audit_report(evidence_path=report, expected_run_id="run-1")
        row = next(o for o in tiered["operators"] if o["class_name"] == "ADD")
        return tiered, row

    # Unordered but one-to-one complete results pass.
    tiered, row = evaluate([case1, case0], selected_plan)
    assert tiered["run_metadata"]["current_run_valid"] is True
    assert row["runtime_status"] == "executed" and row["tier"] == "executed"

    out_json = tmp_path / "tiered.json"
    pr = subprocess.run(
        [
            sys.executable,
            str(repo_root / "tools/audit_ops.py"),
            "--evidence",
            str(report),
            "--strict-evidence",
            "--expected-run-id",
            "run-1",
            "--expected-op",
            "add",
            "--tiered-json",
            str(out_json),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert pr.returncode == 0

    # Duplicate result standing in for another case is rejected.
    tiered, row = evaluate([case0, case0], selected_plan)
    reasons = set(tiered["run_metadata"]["run_downgrade_reasons"])
    assert tiered["run_metadata"]["current_run_valid"] is False
    assert row["runtime_status"] == "degraded" and row["tier"] != "executed"
    assert {"duplicate_case_id", "missing_planned_case_id"}.issubset(reasons)

    # Missing and replacement case IDs are rejected.
    tiered, _ = evaluate([case0], selected_plan)
    assert "missing_planned_case_id" in tiered["run_metadata"]["run_downgrade_reasons"]
    replaced = dict(case1)
    replaced["case_id"] = "add#2"
    tiered, _ = evaluate([case0, replaced], selected_plan)
    reasons = set(tiered["run_metadata"]["run_downgrade_reasons"])
    assert {"unplanned_case_id", "missing_planned_case_id"}.issubset(reasons)

    # Same case ID with a different specification is rejected.
    wrong_spec = dict(case1)
    wrong_spec["shapes"] = [[64]]
    tiered, row = evaluate([case0, wrong_spec], selected_plan)
    reasons = set(tiered["run_metadata"]["run_downgrade_reasons"])
    assert "selected_plan_case_spec_mismatch:shapes" in reasons
    assert row["runtime_status"] == "degraded"
    report.write_text(json.dumps({**json.loads(report.read_text()), "cases": [case0, wrong_spec]}), encoding="utf-8")
    pr = subprocess.run(
        [
            sys.executable,
            str(repo_root / "tools/audit_ops.py"),
            "--evidence",
            str(report),
            "--strict-evidence",
            "--expected-run-id",
            "run-1",
            "--expected-op",
            "add",
            "--tiered-json",
            str(out_json),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert pr.returncode != 0


def test_bug12_hardlinked_tiered_output_cannot_overwrite_static_baseline(tmp_path):
    import hashlib
    import os
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    for suffix, protected_flag in (("json", "--json"), ("markdown", "--markdown")):
        baseline = tmp_path / f"baseline_{suffix}"
        sentinel = f"sentinel-{suffix}"
        baseline.write_text(sentinel, encoding="utf-8")
        alias = tmp_path / f"tiered_alias_{suffix}.json"
        os.link(baseline, alias)
        before_sha = hashlib.sha256(baseline.read_bytes()).hexdigest()
        other_json = tmp_path / "other_static.json"
        other_md = tmp_path / "other_static.md"
        args = [
            sys.executable,
            str(repo_root / "tools/onnx_semantic_matrix.py"),
            "--json",
            str(other_json),
            "--markdown",
            str(other_md),
            protected_flag,
            str(baseline),
            "--tiered-json",
            str(alias),
        ]
        res = subprocess.run(args, cwd=repo_root, capture_output=True, text=True)
        assert res.returncode == 2, f"{suffix}: {res.stdout} {res.stderr}"
        assert baseline.read_text(encoding="utf-8") == sentinel
        assert hashlib.sha256(baseline.read_bytes()).hexdigest() == before_sha

    # Independent output path remains a valid positive.
    baseline = tmp_path / "independent_static.json"
    baseline.write_text("independent-sentinel", encoding="utf-8")
    md = tmp_path / "independent_static.md"
    md.write_text("independent-md", encoding="utf-8")
    separate = tmp_path / "separate" / "tiered.json"
    rc = onnx_semantic_matrix.main(
        ["--json", str(baseline), "--markdown", str(md), "--tiered-json", str(separate)]
    )
    assert rc == 0
    assert separate.is_file()
    assert baseline.read_text(encoding="utf-8") == "independent-sentinel"
    assert md.read_text(encoding="utf-8") == "independent-md"


def test_bug12_repo_baseline_matches_locked_onnx_1_21_0_and_preserves_provenance():
    import json

    payload, failures = onnx_semantic_matrix.check_matrix_files()
    assert failures == []
    assert payload["onnx_version"] == "1.21.0"
    assert payload["locked_onnx_version"] == "1.21.0"
    assert payload["onnx_max_opset"] == 26
    assert payload["official_onnx_latest_count"] == 200
    assert payload["static_covered_count"] == 200
    assert payload["missing_or_weak_count"] == 0
    assert payload["deprecated_alias_count"] == 2

    stored = json.loads(onnx_semantic_matrix.DEFAULT_JSON.read_text(encoding="utf-8"))
    prov = stored["historical_snapshot_provenance"]
    assert prov["official_onnx_latest_count"] == 203
    assert prov["onnx_max_opset"] == 28
    assert {item["op_type"] for item in prov["removed_under_locked_onnx_1_21_0"]} == {
        "CausalConvWithState",
        "LinearAttention",
        "SwiGLU",
    }
    md_text = onnx_semantic_matrix.DEFAULT_MARKDOWN.read_text(encoding="utf-8")
    assert "Historical Snapshot Provenance" in md_text
    assert "`203`" in md_text
    assert "`28`" in md_text
