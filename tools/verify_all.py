from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Step:
    name: str
    command: list[str]
    env: dict[str, str] | None = None


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _python() -> str:
    return sys.executable


def build_steps(args: argparse.Namespace, root: Path) -> list[Step]:
    health_command = [_python(), "tools/health_check.py"]
    if not args.skip_cuda:
        health_command.append("--require-cuda")

    steps = [
        Step("check environment", health_command),
    ]

    if not args.skip_cuda:
        compile_cuda_command = [_python(), "tools/cli.py", "compile-cuda"]
        if getattr(args, "force_cuda_compile", False):
            compile_cuda_command.append("--force")
        for op_name in args.op or []:
            compile_cuda_command.extend(["--op", op_name])
        steps.append(Step("compile CUDA verifiers", compile_cuda_command))

    make_env = {"PYTHON": _python()}
    core_steps = [
        Step("clean C backend", ["make", "clean"], env=make_env),
        Step("build and static-check C/Python", ["make", "check"], env=make_env),
        Step("run unit tests", [_python(), "-m", "pytest", "-q"]),
        Step("generate graph-ops ONNX model", [_python(), "tools/cli.py", "create-graph-model"]),
        Step(
            "verify graph-ops model",
            [
                _python(),
                "tools/cli.py",
                "verify-graph",
                "--model",
                "./onnx_model/model.onnx",
                "--task-name",
                "nps_graph_ops",
            ],
        ),
        Step("generate PyTorch export ONNX model", [_python(), "tools/cli.py", "create-model"]),
        Step(
            "verify PyTorch export model",
            [
                _python(),
                "tools/cli.py",
                "verify-graph",
                "--model",
                "./onnx_model/model.onnx",
                "--task-name",
                "nps_verification",
            ],
        ),
    ]
    if not getattr(args, "skip_model_suite", False):
        model_suite_command = [_python(), "tools/model_suite.py"]
        if getattr(args, "keep_artifacts", False):
            model_suite_command.append("--keep-artifacts")
        core_steps.insert(3, Step("run representative model suite", model_suite_command))
    if not getattr(args, "skip_audit", False):
        core_steps.insert(
            3,
            Step("audit strict static operator coverage", [_python(), "tools/audit_ops.py", "--strict", "--no-output"]),
        )
    steps.extend(core_steps)

    run_id = getattr(args, "run_id", None) or uuid.uuid4().hex
    report_json = getattr(args, "evidence_report", None) or "result/numerical_evidence.json"
    tiered_summary = getattr(args, "tiered_summary", None) or "result/runtime_evidence_summary.json"

    if not args.skip_cuda and not args.skip_numerical:
        numerical_command = [
            _python(),
            "tools/cli.py",
            "numerical",
            "--report-json",
            str(report_json),
            "--run-id",
            str(run_id),
            "--iterations",
            str(args.iterations),
            "--skip-plots",
        ]
        for op_name in args.op or []:
            numerical_command.extend(["--op", op_name])
        steps.append(Step("run numerical correctness checks", numerical_command))

        summary_command = [
            _python(),
            "tools/audit_ops.py",
            "--no-output",
            "--evidence",
            str(report_json),
            "--expected-run-id",
            str(run_id),
            "--tiered-json",
            str(tiered_summary),
            "--strict-evidence",
        ]
        if args.op:
            for op_name in args.op:
                summary_command.extend(["--expected-op", op_name])
        else:
            summary_command.append("--require-full-plan")
        steps.append(Step("summarize runtime numerical evidence", summary_command))

    return steps


def verify_runtime_evidence_for_run(
    report_path: str | Path,
    *,
    expected_run_id: str,
    expected_ops: list[str] | None = None,
    require_full_plan: bool = False,
) -> dict[str, object]:
    root_str = str(repo_root())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from tools.audit_ops import evaluate_runtime_evidence

    return evaluate_runtime_evidence(
        report_path,
        expected_run_id=expected_run_id,
        expected_ops=expected_ops,
        require_full_plan=require_full_plan,
    )


def _assert_under_root(root: Path, target: Path) -> None:
    root_resolved = root.resolve()
    target_resolved = target.resolve()
    if target_resolved != root_resolved and root_resolved not in target_resolved.parents:
        raise RuntimeError(f"Refusing to remove path outside repository: {target_resolved}")


def cleanup_artifacts(root: Path) -> None:
    targets = [
        root / ".pytest_cache",
        root / "cache",
        root / "onnx_model",
        root / "result",
        root / "tensor_ops.so",
        root / "tensor_ops_asan.so",
        root / "nn" / "tensor_ops.so",
        root / "build",
        root / "dist",
        root / "onnx_translator.egg-info",
    ]
    targets.extend(root.rglob("__pycache__"))

    for target in targets:
        if not target.exists():
            continue
        _assert_under_root(root, target)
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()


def run_steps(steps: list[Step], root: Path) -> None:
    for idx, step in enumerate(steps, start=1):
        print(f"\n[{idx}/{len(steps)}] {step.name}", flush=True)
        print("$ " + " ".join(step.command), flush=True)
        env = os.environ.copy()
        if step.env:
            env.update(step.env)
        subprocess.run(step.command, cwd=root, env=env, check=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the project engineering verification gate.")
    parser.add_argument(
        "--skip-cuda",
        action="store_true",
        help="Skip CUDA verifier compilation and CUDA-backed numerical correctness checks.",
    )
    parser.add_argument(
        "--skip-numerical",
        action="store_true",
        help="Compile CUDA verifiers but skip numerical correctness checks.",
    )
    def positive_iterations(value):
        parsed = int(value)
        if parsed <= 0:
            raise argparse.ArgumentTypeError("iterations must be a positive integer")
        return parsed

    parser.add_argument("--iterations", type=positive_iterations, default=20, help="Iterations per numerical test plan.")
    parser.add_argument("--op", action="append", help="Limit numerical checks to a named op. Can be repeated.")
    parser.add_argument(
        "--force-cuda-compile",
        action="store_true",
        help="Recompile selected CUDA verifiers even when cached executables are fresh.",
    )
    parser.add_argument("--skip-audit", action="store_true", help="Skip strict operator coverage audit.")
    parser.add_argument("--skip-model-suite", action="store_true", help="Skip representative ONNX model smoke checks.")
    parser.add_argument("--keep-artifacts", action="store_true", help="Keep generated build and verification artifacts.")
    parser.add_argument("--no-clean-before", action="store_true", help="Do not remove generated artifacts before running.")
    parser.add_argument("--run-id", help="Explicit run identifier bound to this verification run and its numerical evidence JSON.")
    parser.add_argument("--evidence-report", default="result/numerical_evidence.json", help="Path for per-case numerical evidence JSON.")
    parser.add_argument("--tiered-summary", default="result/runtime_evidence_summary.json", help="Path for post-numerical tiered runtime summary JSON.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = repo_root()

    if not getattr(args, "run_id", None):
        args.run_id = uuid.uuid4().hex

    if not args.no_clean_before:
        cleanup_artifacts(root)

    steps = build_steps(args, root)
    try:
        run_steps(steps, root)
    except subprocess.CalledProcessError as exc:
        print(f"\nERROR: step failed with exit code {exc.returncode}: {' '.join(exc.cmd)}")
        print("Generated artifacts were kept for debugging.")
        return exc.returncode

    if args.keep_artifacts:
        print("\nVerification passed; generated artifacts were kept.")
    else:
        cleanup_artifacts(root)
        print("\nVerification passed; generated artifacts were cleaned.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
