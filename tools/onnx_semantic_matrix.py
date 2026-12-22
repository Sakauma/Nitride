from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.audit_ops import (
    ARTIFACT_TRACKS,
    DEEP_SEMANTIC_PYTEST_COVERAGE,
    EVIDENCE_TIERS,
    PYTHON_ORCHESTRATION_RUNTIME,
    REFERENCE_PARITY_PYTEST_COVERAGE,
    OperatorInfo,
    aggregate_op_runtime_evidence,
    aliases_for,
    audit,
    evaluate_runtime_evidence,
    normalize_name,
    parse_import_supported_raw_ops,
    parse_import_supported_ops,
)


DEFAULT_JSON = ROOT / "docs" / "onnx_semantic_matrix.json"
DEFAULT_MARKDOWN = ROOT / "docs" / "onnx_semantic_matrix.md"
DEFAULT_CONSTRAINTS = ROOT / "constraints.txt"

HISTORICAL_SNAPSHOT_PROVENANCE = {
    "generated_at": "2026-12-11T06:27:05.156629+00:00",
    "official_onnx_latest_count": 203,
    "onnx_max_opset": 28,
    "removed_under_locked_onnx_1_21_0": [
        {"op_type": "CausalConvWithState", "historical_since_version": 27},
        {"op_type": "LinearAttention", "historical_since_version": 27},
        {"op_type": "SwiGLU", "historical_since_version": 28},
    ],
    "since_version_diff_count_under_locked_onnx_1_21_0": 20,
    "note": (
        "Pre-S1 static report was generated under a newer ONNX build (203 official default-domain ops, max opset 28). "
        "Under locked constraints.txt (onnx==1.21.0), the official default domain defines 200 ops up to opset 26; "
        "CausalConvWithState, LinearAttention, and SwiGLU remain repository operators while the S1 static baseline "
        "tracks locked onnx==1.21.0. Runtime execution evidence is strictly separate (--evidence / --tiered-json)."
    ),
}

OFFICIAL_SEMANTIC_ALIASES = {
    normalize_name("Scatter"): {
        "kind": "deprecated_alias",
        "canonical_operator_classes": ("ScatterElements",),
    },
    normalize_name("Upsample"): {
        "kind": "deprecated_alias",
        "canonical_operator_classes": ("Resize",),
    },
}

_GENERATED_AT_MD_RE = re.compile(r"^- Generated at: `[^`]+`\s*$")
_ONNX_PIN_RE = re.compile(r"^\s*onnx\s*==\s*([A-Za-z0-9._+-]+)\s*(?:#.*)?$")


def parse_locked_onnx_version(constraints_path: Path = DEFAULT_CONSTRAINTS) -> tuple[str | None, str | None]:
    path = Path(constraints_path)
    if not path.is_file():
        return None, f"constraints file is missing: {path}"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return None, f"failed to read constraints file {path}: {exc}"
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ONNX_PIN_RE.match(stripped)
        if match:
            return match.group(1), None
    return None, f"constraints file {path} does not pin onnx==<version>"


def installed_onnx_version() -> tuple[str | None, str | None]:
    try:
        import onnx

        return str(onnx.__version__), None
    except Exception as exc:
        return None, f"failed to import onnx: {exc}"


def check_locked_onnx_environment(constraints_path: Path = DEFAULT_CONSTRAINTS) -> tuple[str | None, str | None, list[str]]:
    failures: list[str] = []
    locked, locked_err = parse_locked_onnx_version(constraints_path)
    if locked_err:
        failures.append(locked_err)
    installed, installed_err = installed_onnx_version()
    if installed_err:
        failures.append(installed_err)
    if locked and installed and installed != locked:
        failures.append(
            f"Installed onnx=={installed} does not match locked constraints.txt pin onnx=={locked}"
        )
    return installed, locked, failures


def parse_latest_official_schema_details() -> tuple[dict[str, dict[str, object]], str | None]:
    try:
        from onnx import defs
    except Exception as exc:
        return {}, f"无法导入 onnx.defs: {exc}"

    latest = {}
    for schema in defs.get_all_schemas_with_history():
        if schema.domain != "":
            continue
        if schema.name not in latest or schema.since_version > latest[schema.name].since_version:
            latest[schema.name] = schema
    return {
        normalize_name(name): {
            "op_type": name,
            "since_version": schema.since_version,
            "deprecated": bool(schema.deprecated),
        }
        for name, schema in latest.items()
    }, None


def semantic_evidence(info: OperatorInfo) -> list[str]:
    evidence = []
    if info.class_name in REFERENCE_PARITY_PYTEST_COVERAGE:
        evidence.append("onnx_reference_pytest")
    if info.class_name in DEEP_SEMANTIC_PYTEST_COVERAGE:
        evidence.append("deep_semantic_pytest")
    if info.numerical_planned:
        evidence.append("numerical_plan")
    if info.cuda_verified:
        evidence.append("cuda_verifier")
    if info.c_runtime_functions:
        evidence.append("c_runtime")
    if info.class_name in PYTHON_ORCHESTRATION_RUNTIME:
        evidence.append("python_orchestration")
    return evidence


def row_status(import_supported: bool, matches: list[OperatorInfo], evidence: set[str]) -> str:
    if not import_supported:
        return "missing_import"
    if not matches:
        return "missing_operator_class"
    strong_evidence = {
        "onnx_reference_pytest",
        "deep_semantic_pytest",
        "numerical_plan",
        "cuda_verifier",
        "python_orchestration",
    }
    if evidence & strong_evidence:
        return "static_covered"
    if "c_runtime" in evidence:
        return "runtime_only"
    return "missing_semantic_evidence"


def _semantic_alias_for(normalized_name: str, infos_by_class: dict[str, OperatorInfo]) -> dict[str, object] | None:
    alias = OFFICIAL_SEMANTIC_ALIASES.get(normalized_name)
    if not alias:
        return None
    canonical_classes = [
        class_name for class_name in alias["canonical_operator_classes"] if class_name in infos_by_class
    ]
    if not canonical_classes:
        return None
    return {
        "kind": alias["kind"],
        "canonical_operator_classes": canonical_classes,
    }


def build_matrix(*, constraints_path: Path = DEFAULT_CONSTRAINTS) -> tuple[dict[str, object], list[str]]:
    infos, metadata = audit()
    official_latest, official_error = parse_latest_official_schema_details()
    import_supported = parse_import_supported_ops()
    import_supported_raw = {normalize_name(op) for op in parse_import_supported_raw_ops()}
    onnx_ver, _onnx_ver_err = installed_onnx_version()
    locked_ver, _locked_ver_err = parse_locked_onnx_version(constraints_path)

    infos_by_name: dict[str, list[OperatorInfo]] = defaultdict(list)
    infos_by_class = {}
    for info in infos:
        infos_by_name[normalize_name(info.class_name)].append(info)
        infos_by_class[info.class_name] = info

    rows = []
    failures = []
    for normalized_name, details in sorted(official_latest.items(), key=lambda item: item[1]["op_type"]):
        direct_matches = sorted(infos_by_name.get(normalized_name, []), key=lambda item: item.class_name)
        semantic_alias = _semantic_alias_for(normalized_name, infos_by_class)
        alias_matches = []
        if semantic_alias:
            alias_matches = [infos_by_class[class_name] for class_name in semantic_alias["canonical_operator_classes"]]
        matches_by_class = {info.class_name: info for info in direct_matches + alias_matches}
        matches = sorted(matches_by_class.values(), key=lambda item: item.class_name)
        evidence = sorted({item for info in matches for item in semantic_evidence(info)})
        raw_import_supported = normalized_name in import_supported_raw
        static_status = row_status(raw_import_supported, matches, set(evidence))
        row = {
            "op_type": details["op_type"],
            "normalized_name": normalized_name,
            "since_version": details["since_version"],
            "deprecated": details["deprecated"],
            "import_supported": raw_import_supported,
            "direct_import_class_supported": normalized_name in import_supported,
            "direct_operator_classes": [info.class_name for info in direct_matches],
            "operator_classes": [info.class_name for info in matches],
            "semantic_alias": semantic_alias,
            "runtime_kinds": sorted({info.c_runtime_kind for info in matches}),
            "statuses": sorted({info.status for info in matches}),
            "semantic_evidence": evidence,
            "static_coverage_status": static_status,
        }
        rows.append(row)
        if static_status != "static_covered":
            failures.append(f"{details['op_type']}: {static_status}")

    onnx_max_opset = max((int(row["since_version"]) for row in rows), default=0)
    payload = {
        "schema_version": 2,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "onnx_version": onnx_ver,
        "locked_onnx_version": locked_ver,
        "onnx_max_opset": onnx_max_opset,
        "historical_snapshot_provenance": HISTORICAL_SNAPSHOT_PROVENANCE,
        "official_onnx_latest_count": len(official_latest),
        "official_onnx_latest_error": official_error,
        "operator_class_count": metadata["operator_class_count"],
        "static_covered_count": sum(1 for row in rows if row["static_coverage_status"] == "static_covered"),
        "runtime_only_count": sum(1 for row in rows if row["static_coverage_status"] == "runtime_only"),
        "missing_or_weak_count": sum(1 for row in rows if row["static_coverage_status"] != "static_covered"),
        "deprecated_count": sum(1 for row in rows if row["deprecated"]),
        "deprecated_alias_count": sum(1 for row in rows if row["semantic_alias"]),
        "rows": rows,
    }
    if official_error:
        failures.append(official_error)
    return payload, failures


def render_markdown(payload: dict[str, object], failures: list[str]) -> str:
    prov = payload.get("historical_snapshot_provenance") or HISTORICAL_SNAPSHOT_PROVENANCE
    removed_ops = ", ".join(
        f"`{item['op_type']}` (opset {item['historical_since_version']})"
        for item in prov.get("removed_under_locked_onnx_1_21_0", [])
    )
    lines = [
        "# ONNX Official Semantic Matrix (Static Coverage Baseline)",
        "",
        f"- Generated at: `{payload['generated_at']}`",
        f"- ONNX version (installed / locked): `{payload.get('onnx_version')}` / `{payload.get('locked_onnx_version')}`",
        f"- ONNX max opset: `{payload.get('onnx_max_opset')}`",
        f"- Official latest default-domain operators: `{payload['official_onnx_latest_count']}`",
        f"- Static covered operators: `{payload['static_covered_count']}`",
        f"- Runtime-only or weak static evidence: `{payload['missing_or_weak_count']}`",
        f"- Deprecated official operators: `{payload['deprecated_count']}`",
        f"- Deprecated aliases covered by canonical classes: `{payload['deprecated_alias_count']}`",
        "",
        "## Historical Snapshot Provenance",
        "",
        (
            f"- Pre-S1 historical snapshot (`{prov['generated_at']}`) recorded "
            f"`{prov['official_onnx_latest_count']}` default-domain operators up to opset `{prov['onnx_max_opset']}`."
        ),
        (
            f"- Under locked `constraints.txt` (`onnx=={payload.get('locked_onnx_version')}`), "
            f"the default domain defines `{payload['official_onnx_latest_count']}` operators up to opset `{payload.get('onnx_max_opset')}` "
            f"({prov['since_version_diff_count_under_locked_onnx_1_21_0']} shared ops have lower `since_version` than opset 27/28)."
        ),
        f"- Historical-only default-domain ops absent in locked `onnx==1.21.0`: {removed_ops}.",
        "- Static coverage is strictly separated from runtime execution verification (use `--evidence` / `--tiered-json`).",
        "",
        "| Op | Since | Deprecated | Import | Classes | Alias | Static Evidence | Static Status |",
        "| --- | ---: | --- | --- | --- | --- | --- | --- |",
    ]
    for row in payload["rows"]:
        classes = ", ".join(f"`{item}`" for item in row["operator_classes"]) or "-"
        alias = "-"
        if row["semantic_alias"]:
            alias = (
                f"{row['semantic_alias']['kind']} -> "
                + ", ".join(f"`{item}`" for item in row["semantic_alias"]["canonical_operator_classes"])
            )
        evidence = ", ".join(f"`{item}`" for item in row["semantic_evidence"]) or "-"
        lines.append(
            f"| `{row['op_type']}` | {row['since_version']} | {row['deprecated']} | "
            f"{row['import_supported']} | {classes} | {alias} | {evidence} | `{row['static_coverage_status']}` |"
        )
    if failures:
        lines.extend(["", "## Strict Failures", ""])
        lines.extend(f"- {failure}" for failure in failures)
    return "\n".join(lines) + "\n"


def stable_matrix_json(payload: dict[str, object]) -> dict[str, object]:
    stable = dict(payload)
    stable.pop("generated_at", None)
    return stable


def stable_matrix_markdown(text: str) -> tuple[str, bool]:
    lines = text.splitlines()
    found_generated_at = False
    filtered = []
    for idx, line in enumerate(lines):
        if idx == 2 and _GENERATED_AT_MD_RE.match(line):
            found_generated_at = True
            continue
        filtered.append(line)
    return "\n".join(filtered) + "\n", found_generated_at


def _describe_json_drift(stored: dict[str, object], current: dict[str, object]) -> list[str]:
    details: list[str] = []
    if stored.get("onnx_version") != current.get("onnx_version"):
        details.append(
            f"stored onnx_version={stored.get('onnx_version')!r} != current {current.get('onnx_version')!r}"
        )
    if stored.get("official_onnx_latest_count") != current.get("official_onnx_latest_count"):
        details.append(
            f"stored op count={stored.get('official_onnx_latest_count')} != current {current.get('official_onnx_latest_count')}"
        )
    stored_rows = {
        r["op_type"]: r for r in (stored.get("rows") or []) if isinstance(r, dict) and "op_type" in r
    }
    current_rows = {
        r["op_type"]: r for r in (current.get("rows") or []) if isinstance(r, dict) and "op_type" in r
    }
    extra = sorted(set(stored_rows) - set(current_rows))
    missing = sorted(set(current_rows) - set(stored_rows))
    if extra:
        details.append("extra stored ops: " + ", ".join(extra[:5]))
    if missing:
        details.append("missing stored ops: " + ", ".join(missing[:5]))
    ver_diffs = [
        f"{op}({stored_rows[op].get('since_version')}!={current_rows[op].get('since_version')})"
        for op in sorted(set(stored_rows) & set(current_rows))
        if stored_rows[op].get("since_version") != current_rows[op].get("since_version")
    ]
    if ver_diffs:
        details.append(f"since_version drift ({len(ver_diffs)} ops): " + ", ".join(ver_diffs[:5]))
    return details


def check_matrix_files(
    json_path: Path = DEFAULT_JSON,
    markdown_path: Path = DEFAULT_MARKDOWN,
    *,
    constraints_path: Path = DEFAULT_CONSTRAINTS,
) -> tuple[dict[str, object], list[str]]:
    """Strictly read-only verification of static matrix JSON, Markdown, quality gates, and locked ONNX pin."""
    failures: list[str] = []
    _installed_ver, locked_ver, env_failures = check_locked_onnx_environment(constraints_path)
    failures.extend(env_failures)

    current_payload, matrix_failures = build_matrix(constraints_path=constraints_path)
    if matrix_failures:
        failures.append("ONNX semantic matrix has weak rows: " + ", ".join(matrix_failures))
    if current_payload["static_covered_count"] != current_payload["official_onnx_latest_count"]:
        failures.append("ONNX semantic matrix static_covered_count must equal official latest count")
    if current_payload["missing_or_weak_count"] != 0:
        failures.append("ONNX semantic matrix must not contain runtime-only or weak rows")
    if current_payload["deprecated_alias_count"] < 2:
        failures.append("ONNX semantic matrix must record deprecated aliases for Scatter and Upsample")
    else:
        rows_by_op = {row["op_type"]: row for row in current_payload["rows"]}
        for alias_op in ("Scatter", "Upsample"):
            if alias_op not in rows_by_op or not rows_by_op[alias_op].get("semantic_alias"):
                failures.append(f"ONNX semantic matrix must record deprecated alias for {alias_op}")

    json_file = Path(json_path)
    if not json_file.is_file():
        failures.append(f"ONNX semantic matrix JSON report is missing: {json_file}")
    else:
        try:
            stored_payload = json.loads(json_file.read_text(encoding="utf-8"))
        except Exception as exc:
            failures.append(f"ONNX semantic matrix JSON report is not readable: {exc}")
        else:
            if not isinstance(stored_payload, dict):
                failures.append("ONNX semantic matrix JSON report root must be a JSON object")
            else:
                if locked_ver and stored_payload.get("onnx_version") != locked_ver:
                    failures.append(
                        f"ONNX semantic matrix JSON report onnx_version={stored_payload.get('onnx_version')!r} "
                        f"does not match locked constraints.txt onnx=={locked_ver}"
                    )
                if stable_matrix_json(stored_payload) != stable_matrix_json(current_payload):
                    drift = _describe_json_drift(stored_payload, current_payload)
                    suffix = f" ({'; '.join(drift)})" if drift else ""
                    failures.append(
                        "ONNX semantic matrix JSON report is stale; "
                        f"rerun make onnx-semantic-matrix-refresh in locked onnx environment{suffix}"
                    )

    md_file = Path(markdown_path)
    if not md_file.is_file():
        failures.append(f"ONNX semantic matrix Markdown report is missing: {md_file}")
    else:
        try:
            stored_md = md_file.read_text(encoding="utf-8")
        except OSError as exc:
            failures.append(f"ONNX semantic matrix Markdown report is not readable: {exc}")
        else:
            expected_md = render_markdown(current_payload, matrix_failures)
            stored_stable_md, has_gen_line = stable_matrix_markdown(stored_md)
            expected_stable_md, _ = stable_matrix_markdown(expected_md)
            if not has_gen_line:
                failures.append("ONNX semantic matrix Markdown report is missing '- Generated at:' header line")
            if stored_stable_md != expected_stable_md:
                failures.append(
                    "ONNX semantic matrix Markdown report is stale or drifted; "
                    "rerun make onnx-semantic-matrix-refresh in locked onnx environment"
                )
            for required in (
                "Deprecated aliases covered by canonical classes",
                "Historical Snapshot Provenance",
                "Scatter",
                "Upsample",
            ):
                if required not in stored_md:
                    failures.append(f"ONNX semantic matrix Markdown report is missing {required!r}")

    return current_payload, failures


def build_tiered_matrix(
    *,
    evidence_path: str | Path | None = None,
    expected_run_id: str | None = None,
    expected_ops: list[str] | None = None,
    require_full_plan: bool = False,
    cuda_dir: str | Path | None = None,
) -> dict[str, object]:
    payload, failures = build_matrix()
    evaluated = evaluate_runtime_evidence(
        evidence_path,
        expected_run_id=expected_run_id,
        expected_ops=expected_ops,
        require_full_plan=require_full_plan,
    )

    cpu_lib_present = (ROOT / "tensor_ops.so").is_file() or (ROOT / "nn" / "tensor_ops.so").is_file()
    cuda_runtime_present = (ROOT / "tensor_ops_cuda.so").is_file() or (ROOT / "nn" / "tensor_ops_cuda.so").is_file()
    verifier_root = Path(cuda_dir) if cuda_dir is not None else (ROOT / "cache")
    compiled_verifiers: set[str] = set()
    if verifier_root.is_dir():
        for entry in verifier_root.glob("verify_*"):
            if entry.is_file() and os.access(entry, os.X_OK):
                compiled_verifiers.add(entry.name.removeprefix("verify_"))

    overall_counts = {tier: 0 for tier in EVIDENCE_TIERS}
    track_counts = {track: {tier: 0 for tier in EVIDENCE_TIERS} for track in ARTIFACT_TRACKS}
    track_executed_ops = {track: [] for track in ARTIFACT_TRACKS}
    track_simulated_ops = {track: [] for track in ARTIFACT_TRACKS}

    tiered_rows = []
    for row in payload["rows"]:
        op_type = str(row["op_type"])
        direct_classes = list(row["direct_operator_classes"])
        evidence_set = set(row["semantic_evidence"])
        has_direct_c = bool(direct_classes) and ("c_runtime" in evidence_set)
        has_direct_verifier = bool(direct_classes) and ("cuda_verifier" in evidence_set)
        has_direct_plan = bool(direct_classes) and (
            "numerical_plan" in evidence_set
            or "onnx_reference_pytest" in evidence_set
            or "deep_semantic_pytest" in evidence_set
            or "python_orchestration" in evidence_set
        )
        direct_aliases = set()
        for cls_name in direct_classes:
            direct_aliases.update(aliases_for(cls_name))

        cpu_static = "compiled" if (has_direct_c and cpu_lib_present) else ("test_planned" if has_direct_plan else "registered")
        verifier_static = (
            "compiled"
            if (has_direct_verifier and bool(direct_aliases & compiled_verifiers))
            else ("test_planned" if has_direct_verifier else "registered")
        )
        deploy_static = (
            "compiled"
            if (has_direct_c and cuda_runtime_present)
            else ("test_planned" if has_direct_plan else "registered")
        )
        static_tracks = {
            "cpu_c_backend": cpu_static,
            "standalone_cuda_verifier": verifier_static,
            "deployment_cuda_runtime": deploy_static,
        }

        # Direct exact op_type matching ONLY — never propagate runtime evidence across semantic_alias!
        agg = aggregate_op_runtime_evidence(op_type, evaluated, static_tracks)
        overall_counts[agg["tier"]] += 1
        for track in ARTIFACT_TRACKS:
            t_tier = agg["tracks"][track]
            track_counts[track][t_tier] += 1
            if t_tier == "executed":
                track_executed_ops[track].append(op_type)
            elif t_tier == "simulated":
                track_simulated_ops[track].append(op_type)

        tiered_rows.append(
            {
                "op_type": op_type,
                "since_version": row["since_version"],
                "deprecated": row["deprecated"],
                "semantic_alias": row["semantic_alias"],
                "direct_operator_classes": direct_classes,
                "static_coverage_status": row["static_coverage_status"],
                "static_tier": agg["static_tier"],
                "tier": agg["tier"],
                "runtime_evidence": agg["runtime_status"],
                "tracks": agg["tracks"],
                "degrade_reasons": agg["degrade_reasons"],
                "matched_case_count": agg["matched_case_count"],
            }
        )

    return {
        "schema_version": 1,
        "generated_at": payload["generated_at"],
        "onnx_version": payload["onnx_version"],
        "locked_onnx_version": payload["locked_onnx_version"],
        "onnx_max_opset": payload["onnx_max_opset"],
        "official_onnx_latest_count": payload["official_onnx_latest_count"],
        "static_covered_count": payload["static_covered_count"],
        "static_failures": failures,
        "runtime_executed_pass_count": sum(
            1 for r in tiered_rows if r["runtime_evidence"] in {"executed", "target_verified"}
        ),
        "tier_counts": overall_counts,
        "artifact_tracks": {
            track: {
                "tier_counts": track_counts[track],
                "simulated_ops": sorted(track_simulated_ops[track]),
                "executed_ops": sorted(track_executed_ops[track]),
            }
            for track in ARTIFACT_TRACKS
        },
        "run_metadata": {
            key: evaluated[key]
            for key in (
                "evidence_path",
                "present",
                "run_id",
                "expected_run_id",
                "completion_status",
                "current_run_valid",
                "historical_only",
                "run_downgrade_reasons",
                "selected_ops",
            )
            if key in evaluated
        },
        "rows": tiered_rows,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or check the ONNX official static semantic coverage matrix.")
    parser.add_argument("--json", default=str(DEFAULT_JSON), help="Path to the static matrix JSON baseline.")
    parser.add_argument("--markdown", default=str(DEFAULT_MARKDOWN), help="Path to the static matrix Markdown baseline.")
    parser.add_argument("--constraints", default=str(DEFAULT_CONSTRAINTS), help="Path to locked constraints.txt.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--check",
        action="store_true",
        help="Strictly read-only check of JSON, Markdown, quality gates, and locked ONNX pin (0 disk writes).",
    )
    mode_group.add_argument(
        "--write",
        action="store_true",
        help="Explicitly refresh static baseline JSON and Markdown files in the locked ONNX environment.",
    )
    parser.add_argument("--evidence", help="Optional path to a per-case numerical evidence JSON report.")
    parser.add_argument("--tiered-json", help="Optional path to write the explicit 6-tier runtime coverage matrix JSON.")
    parser.add_argument("--expected-run-id", help="Optional expected run_id for --evidence validation.")
    parser.add_argument("--expected-op", action="append", help="Optional expected op name for --evidence validation.")
    parser.add_argument("--cuda-dir", help="Optional directory containing compiled verify_* CUDA verifiers.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if (args.check or args.write) and (args.evidence or args.tiered_json):
        print(
            "ERROR: --check/--write static matrix modes are mutually exclusive with --evidence/--tiered-json tiered evidence modes",
            file=sys.stderr,
        )
        return 2
    if args.evidence or args.tiered_json:
        tiered_resolved = None
        if args.tiered_json:
            tiered_resolved = Path(args.tiered_json).expanduser().resolve()
            protected_paths = {
                Path(args.json).expanduser().resolve(),
                Path(args.markdown).expanduser().resolve(),
                DEFAULT_JSON.expanduser().resolve(),
                DEFAULT_MARKDOWN.expanduser().resolve(),
            }
            conflict = tiered_resolved in protected_paths
            if not conflict and tiered_resolved.exists():
                target_stat = tiered_resolved.stat()
                for protected_path in protected_paths:
                    try:
                        protected_stat = protected_path.stat()
                    except OSError:
                        continue
                    if (
                        protected_stat.st_dev == target_stat.st_dev
                        and protected_stat.st_ino == target_stat.st_ino
                    ):
                        conflict = True
                        break
            if conflict:
                print(
                    "ERROR: --tiered-json output path must not overwrite the static matrix baseline "
                    f"({tiered_resolved})",
                    file=sys.stderr,
                )
                return 2
        tiered_payload = build_tiered_matrix(
            evidence_path=args.evidence,
            expected_run_id=args.expected_run_id,
            expected_ops=args.expected_op,
            cuda_dir=args.cuda_dir,
        )
        if args.tiered_json:
            tiered_resolved.parent.mkdir(parents=True, exist_ok=True)
            tiered_resolved.write_text(json.dumps(tiered_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"Wrote tiered ONNX semantic matrix JSON: {tiered_resolved}")
        else:
            print(json.dumps(tiered_payload, indent=2, sort_keys=True))
        return 0

    json_path = Path(args.json)
    markdown_path = Path(args.markdown)
    constraints_path = Path(args.constraints)

    if args.write:
        _installed_ver, _locked_ver, env_failures = check_locked_onnx_environment(constraints_path)
        if env_failures:
            for failure in env_failures:
                print(f"ERROR: {failure}", file=sys.stderr)
            return 1

        payload, failures = build_matrix(constraints_path=constraints_path)
        if failures:
            for failure in failures:
                print(f"ERROR: {failure}", file=sys.stderr)
            return 1

        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote ONNX semantic matrix JSON: {json_path}")

        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(render_markdown(payload, failures), encoding="utf-8")
        print(f"Wrote ONNX semantic matrix report: {markdown_path}")
        return 0

    # Read-only check mode (explicit --check or default when --write is omitted): 0 disk writes!
    _payload, failures = check_matrix_files(json_path, markdown_path, constraints_path=constraints_path)
    if failures:
        for failure in failures:
            print(f"ERROR: {failure}", file=sys.stderr)
        return 1
    print(f"ONNX semantic matrix check passed (read-only): {json_path} and {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
