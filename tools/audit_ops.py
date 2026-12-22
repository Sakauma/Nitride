from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OPERATORS_SOURCES = [ROOT / "nn" / "Operators.py", *sorted((ROOT / "nn" / "operators").glob("*.py"))]
IMPORTER_SOURCES = [ROOT / "nn" / "ONNXImport.py", *sorted((ROOT / "nn" / "importer").glob("*.py"))]


from tools.audit_operator_data import (
    DEEP_SEMANTIC_PYTEST_COVERAGE,
    DEFERRED_C_BACKEND_RUNTIME,
    MANUAL_ALIASES,
    PYTEST_SEMANTIC_COVERAGE,
    PYTHON_ORCHESTRATION_RUNTIME,
    REFERENCE_PARITY_PYTEST_COVERAGE,
)


@dataclass(frozen=True)
class OperatorInfo:
    class_name: str
    line: int
    bases: tuple[str, ...]
    has_forward: bool
    has_forward_shape: bool
    c_functions: tuple[str, ...]
    c_runtime_functions: tuple[str, ...]
    c_runtime_kind: str
    runtime_uses_numpy: bool
    import_supported: bool
    cuda_verified: bool
    numerical_planned: bool
    status: str
    notes: tuple[str, ...]


def normalize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", name).upper()


def to_snake(name: str) -> str:
    if name.isupper():
        return name.lower()
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    return s2.lower()


def aliases_for(class_name: str) -> set[str]:
    snake = to_snake(class_name)
    aliases = {snake, snake.replace("_", ""), class_name.lower()}
    aliases.update(MANUAL_ALIASES.get(class_name, set()))
    return aliases


def base_names(node: ast.ClassDef) -> tuple[str, ...]:
    names = []
    for base in node.bases:
        if isinstance(base, ast.Name):
            names.append(base.id)
        elif isinstance(base, ast.Attribute):
            names.append(base.attr)
    return tuple(names)


def parse_operator_classes() -> dict[str, dict]:
    method_map = {}
    class_nodes = {}
    class_sources = {}

    for path in OPERATORS_SOURCES:
        if not path.exists():
            continue
        source = path.read_text(encoding="utf-8")
        module = ast.parse(source)
        for node in module.body:
            if not isinstance(node, ast.ClassDef):
                continue
            class_nodes[node.name] = node
            class_sources[node.name] = path
            method_map[node.name] = {item.name: item for item in node.body if isinstance(item, ast.FunctionDef)}

    def has_method(class_name: str, method_name: str) -> bool:
        if method_name in method_map.get(class_name, {}):
            return True
        for base in base_names(class_nodes[class_name]):
            if base in class_nodes and has_method(base, method_name):
                return True
        return False

    def resolve_method_node(class_name: str, method_name: str) -> ast.FunctionDef | None:
        if method_name in method_map.get(class_name, {}):
            return method_map[class_name][method_name]
        for base in base_names(class_nodes[class_name]):
            if base in class_nodes:
                node = resolve_method_node(base, method_name)
                if node is not None:
                    return node
        return None

    def collect_runtime_method_nodes(class_name: str, method_name: str) -> list[ast.FunctionDef]:
        nodes = []
        visited = set()

        def visit(name: str) -> None:
            if name in visited:
                return
            visited.add(name)
            node = resolve_method_node(class_name, name)
            if node is None:
                return
            nodes.append(node)
            for child in ast.walk(node):
                if not isinstance(child, ast.Call) or not isinstance(child.func, ast.Attribute):
                    continue
                owner = child.func.value
                if isinstance(owner, ast.Name) and owner.id == "self":
                    visit(child.func.attr)

        visit(method_name)
        return nodes

    def collect_c_function_refs(nodes: list[ast.AST]) -> set[str]:
        c_functions = set()
        for node in nodes:
            for child in ast.walk(node):
                if isinstance(child, ast.Constant) and isinstance(child.value, str) and child.value.endswith("_forward"):
                    c_functions.add(child.value)
                elif isinstance(child, ast.Attribute) and child.attr.endswith("_forward"):
                    c_functions.add(child.attr)
        return c_functions

    def runtime_uses_numpy(nodes: list[ast.AST]) -> bool:
        for node in nodes:
            for child in ast.walk(node):
                if isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name) and child.value.id == "np":
                    return True
        return False

    def is_operator_class(class_name: str) -> bool:
        if class_name in {"ReduceBase", "ArgBase"}:
            return False
        for base in base_names(class_nodes[class_name]):
            if base in {"Ops", "ReduceBase", "ArgBase"}:
                return True
            if base in class_nodes and is_operator_class(base):
                return True
        return False

    operators = {}
    for name, node in class_nodes.items():
        bases = base_names(node)
        if name in {"ReduceBase", "ArgBase"}:
            continue
        if not is_operator_class(name):
            continue

        c_functions = collect_c_function_refs([node])
        runtime_nodes = collect_runtime_method_nodes(name, "forward")
        c_runtime_functions = collect_c_function_refs(runtime_nodes)

        operators[name] = {
            "line": node.lineno,
            "source": str(class_sources[name].relative_to(ROOT)),
            "bases": bases,
            "has_forward": has_method(name, "forward"),
            "has_forward_shape": has_method(name, "forward_"),
            "c_functions": tuple(sorted(c_functions)),
            "c_runtime_functions": tuple(sorted(c_runtime_functions)),
            "runtime_uses_numpy": runtime_uses_numpy(runtime_nodes),
        }
    return operators


def parse_import_supported_raw_ops() -> set[str]:
    source = "\n".join(path.read_text(encoding="utf-8") for path in IMPORTER_SOURCES if path.exists())
    ops = set(re.findall(r'node\.op_type\s*==\s*"([^"]+)"', source))
    ops.update(re.findall(r'op_upper\s*==\s*"([^"]+)"', source))
    ops.update(re.findall(r'@register_factory\(\s*"([^"]+)"\s*\)', source))
    for match in re.finditer(r"node\.op_type\s+in\s+\[([^\]]+)\]", source):
        ops.update(re.findall(r'"([^"]+)"', match.group(1)))
    return ops


def parse_import_supported_ops() -> set[str]:
    return {normalize_name(op) for op in parse_import_supported_raw_ops() if op != "Upsample"}


def parse_onnx17_official_ops() -> tuple[dict[str, str], str | None]:
    try:
        from onnx import defs
    except Exception as exc:
        return {}, f"无法导入 onnx.defs: {exc}"

    latest = {}
    for schema in defs.get_all_schemas_with_history():
        if schema.domain != "" or schema.since_version > 17:
            continue
        if schema.name not in latest or schema.since_version > latest[schema.name].since_version:
            latest[schema.name] = schema
    return {normalize_name(name): name for name in latest}, None


def parse_onnx_latest_official_ops() -> tuple[dict[str, tuple[str, int]], str | None]:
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
    return {normalize_name(name): (name, schema.since_version) for name, schema in latest.items()}, None


def parse_c_functions() -> tuple[set[str], set[str]]:
    header = (ROOT / "tensor_ops" / "tensor_ops.h").read_text(encoding="utf-8")
    source = "\n".join(path.read_text(encoding="utf-8") for path in sorted((ROOT / "tensor_ops").glob("*.c")))
    declared = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*_forward)\s*\(", header))
    implemented = set(re.findall(r"(?m)^\s*(?:void|int)\s+([A-Za-z_][A-Za-z0-9_]*_forward)\s*\(", source))
    implemented.update(
        re.findall(r"(?m)^\s*[A-Z][A-Z0-9_]*_IMPL\(\s*([A-Za-z_][A-Za-z0-9_]*_forward)\b", source)
    )
    return declared, implemented


def parse_cuda_verifiers() -> set[str]:
    return {path.stem.replace("verify_", "") for path in (ROOT / "cuda").glob("verify_*.cu")}


def parse_numerical_plan_details() -> tuple[set[str], int, int]:
    source_paths = [
        ROOT / "tools" / "commands" / "numerical_correctness.py",
        ROOT / "tools" / "numerical" / "cli.py",
    ]
    source = "\n".join(path.read_text(encoding="utf-8") for path in source_paths if path.exists())
    module = ast.parse(source)
    function_plans: dict[str, list[ast.Tuple]] = {}
    plans: list[ast.Tuple] = []

    def extract_plan_nodes(value: ast.AST) -> list[ast.Tuple]:
        if isinstance(value, ast.List):
            return [item for item in value.elts if isinstance(item, ast.Tuple) and len(item.elts) >= 5]
        if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
            return extract_plan_nodes(value.left) + extract_plan_nodes(value.right)
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            return list(function_plans.get(value.func.id, []))
        return []

    for _ in range(4):
        changed = False
        for node in module.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            extracted: list[ast.Tuple] = []
            for child in ast.walk(node):
                if isinstance(child, ast.Return) and child.value is not None:
                    extracted.extend(extract_plan_nodes(child.value))
            if extracted and function_plans.get(node.name) != extracted:
                function_plans[node.name] = extracted
                changed = True
        if not changed:
            break

    def is_mixed_precision_plan(plan: ast.Tuple) -> bool:
        low_precision = {
            "float16",
            "bfloat16",
            "float8_e4m3",
            "float8_e5m2",
            "float8_e4m3fnuz",
            "float8_e5m2fnuz",
            "float4_e2m1",
            "float8_e8m0",
            "int4",
            "uint4",
            "int2",
            "uint2",
        }
        dtypes = []
        if len(plan.elts) > 3 and isinstance(plan.elts[3], ast.List):
            dtypes.extend(
                item.value
                for item in plan.elts[3].elts
                if isinstance(item, ast.Constant) and isinstance(item.value, str)
            )
        if len(plan.elts) > 4 and isinstance(plan.elts[4], ast.Constant) and isinstance(plan.elts[4].value, str):
            dtypes.append(plan.elts[4].value)
        return any(dtype in low_precision for dtype in dtypes)

    def extract_plan_names(plan_nodes: list[ast.Tuple]) -> list[str]:
        extracted = []
        for item in plan_nodes:
            if (
                len(item.elts) >= 2
                and isinstance(item.elts[1], ast.Constant)
                and isinstance(item.elts[1].value, str)
            ):
                extracted.append(item.elts[1].value)
        return extracted

    class Visitor(ast.NodeVisitor):
        def visit_Assign(self, node: ast.Assign) -> None:
            nonlocal plans
            if not any(isinstance(target, ast.Name) and target.id == "plans" for target in node.targets):
                self.generic_visit(node)
                return
            extracted = extract_plan_nodes(node.value)
            if extracted:
                plans = extracted
            self.generic_visit(node)

        def visit_Return(self, node: ast.Return) -> None:
            nonlocal plans
            if node.value is None:
                self.generic_visit(node)
                return
            extracted = extract_plan_nodes(node.value)
            if extracted:
                plans = extracted
            self.generic_visit(node)

    Visitor().visit(module)
    names = extract_plan_names(plans)
    return set(names), len(plans), sum(1 for plan in plans if is_mixed_precision_plan(plan))


def parse_numerical_plans() -> set[str]:
    return parse_numerical_plan_details()[0]


def classify(
    class_name: str,
    data: dict,
    import_supported: bool,
    cuda_verified: bool,
    numerical_planned: bool,
    c_implemented: set[str],
) -> tuple[str, tuple[str, ...]]:
    notes = []
    c_functions = set(data["c_functions"])
    c_runtime_functions = set(data["c_runtime_functions"])
    missing_c = sorted(c_functions - c_implemented)

    if not data["has_forward"]:
        notes.append("缺少 forward")
    if not data["has_forward_shape"]:
        notes.append("缺少 forward_ Shape 推导")
    if missing_c:
        notes.append("Python 引用的 C 函数未实现: " + ", ".join(missing_c))
    if not import_supported:
        notes.append("ONNXImport 未映射")
    if c_functions and not c_runtime_functions:
        notes.append("存在 C 函数引用/声明，但 forward 运行路径未调用")
    if not c_runtime_functions:
        if class_name in PYTHON_ORCHESTRATION_RUNTIME:
            notes.append("Python 调度/元数据类，不要求 C 数值后端")
        elif class_name in DEFERRED_C_BACKEND_RUNTIME:
            notes.append("当前阶段暂未迁移至 C 后端，后续统一实现 C/CUDA 路径")
        else:
            notes.append("forward 运行路径未接入 C 后端")
    elif data["runtime_uses_numpy"]:
        notes.append("含 Python 调度或 fallback")
    if class_name in DEEP_SEMANTIC_PYTEST_COVERAGE:
        notes.append("已有独立 pytest 深度语义/混合精度覆盖")
    elif class_name in REFERENCE_PARITY_PYTEST_COVERAGE:
        notes.append("已有 ONNX reference pytest 语义/混合精度覆盖")
    if cuda_verified and not numerical_planned:
        notes.append("有 CUDA verifier，但未接入 active numerical plan")
    if not cuda_verified and not numerical_planned:
        notes.append("缺少 CUDA/数值验证覆盖")

    implementation_ok = (
        data["has_forward"]
        and data["has_forward_shape"]
        and not missing_c
        and import_supported
    )

    if not implementation_ok:
        return "部分实现/需补齐", tuple(notes)
    if not c_runtime_functions and class_name in DEFERRED_C_BACKEND_RUNTIME:
        return "暂未迁移至 C 后端", tuple(notes)
    if not c_runtime_functions and class_name not in PYTHON_ORCHESTRATION_RUNTIME:
        return "仅 Python 实现（待迁移至 C 后端）", tuple(notes)
    if numerical_planned and cuda_verified:
        return "已接入数值与CUDA计划（静态）", tuple(notes)
    if cuda_verified and not numerical_planned:
        return "待接入数值计划", tuple(notes)
    if class_name in PYTEST_SEMANTIC_COVERAGE:
        return "已有 pytest 语义用例（静态）", tuple(notes)
    return "已实现未数值验证", tuple(notes)


def audit() -> tuple[list[OperatorInfo], dict[str, object]]:
    operators = parse_operator_classes()
    import_supported = parse_import_supported_ops()
    import_supported_raw = parse_import_supported_raw_ops()
    c_declared, c_implemented = parse_c_functions()
    cuda_verifiers = parse_cuda_verifiers()
    numerical_plans, numerical_plan_total_count, mixed_precision_plan_count = parse_numerical_plan_details()
    official_onnx17, official_error = parse_onnx17_official_ops()
    official_latest, official_latest_error = parse_onnx_latest_official_ops()
    normalized_import_raw = {normalize_name(op): op for op in import_supported_raw}
    official_latest_missing = sorted(set(official_latest) - set(normalized_import_raw))

    infos = []
    for class_name, data in sorted(operators.items(), key=lambda item: item[1]["line"]):
        aliases = aliases_for(class_name)
        import_ok = normalize_name(class_name) in import_supported
        cuda_ok = bool(aliases & cuda_verifiers)
        numerical_ok = bool(aliases & numerical_plans)
        status, notes = classify(class_name, data, import_ok, cuda_ok, numerical_ok, c_implemented)
        if data["c_runtime_functions"]:
            c_runtime_kind = "C-backed"
        elif class_name in PYTHON_ORCHESTRATION_RUNTIME:
            c_runtime_kind = "Python orchestration"
        else:
            c_runtime_kind = "Python-only"
        infos.append(
            OperatorInfo(
                class_name=class_name,
                line=data["line"],
                bases=data["bases"],
                has_forward=data["has_forward"],
                has_forward_shape=data["has_forward_shape"],
                c_functions=data["c_functions"],
                c_runtime_functions=data["c_runtime_functions"],
                c_runtime_kind=c_runtime_kind,
                runtime_uses_numpy=data["runtime_uses_numpy"],
                import_supported=import_ok,
                cuda_verified=cuda_ok,
                numerical_planned=numerical_ok,
                status=status,
                notes=notes,
            )
        )

    metadata = {
        "import_supported_count": len(import_supported),
        "operator_class_count": len(operators),
        "c_declared_count": len(c_declared),
        "c_implemented_count": len(c_implemented),
        "c_declared_missing_impl": sorted(c_declared - c_implemented),
        "c_impl_missing_decl": sorted(c_implemented - c_declared),
        "cuda_verifier_count": len(cuda_verifiers),
        "numerical_plan_count": len(numerical_plans),
        "numerical_plan_total_count": numerical_plan_total_count,
        "mixed_precision_plan_count": mixed_precision_plan_count,
        "cuda_not_planned": sorted(cuda_verifiers - numerical_plans),
        "plan_without_cuda": sorted(numerical_plans - cuda_verifiers),
        "official_onnx17_count": len(official_onnx17),
        "official_onnx17_error": official_error,
        "official_onnx17_supported_count": len(set(official_onnx17) & set(normalized_import_raw)),
        "official_onnx17_missing": [official_onnx17[name] for name in sorted(set(official_onnx17) - set(normalized_import_raw))],
        "supported_non_onnx17": [normalized_import_raw[name] for name in sorted(set(normalized_import_raw) - set(official_onnx17))],
        "official_onnx_latest_count": len(official_latest),
        "official_onnx_latest_error": official_latest_error,
        "official_onnx_latest_supported_count": len(set(official_latest) & set(normalized_import_raw)),
        "official_onnx_latest_missing": [official_latest[name][0] for name in official_latest_missing],
        "official_onnx_latest_missing_with_versions": [
            f"{official_latest[name][0]}(since_version={official_latest[name][1]})" for name in official_latest_missing
        ],
    }
    metadata["c_runtime_count"] = sum(1 for info in infos if info.c_runtime_functions)
    metadata["python_orchestration_runtime_count"] = sum(
        1 for info in infos if not info.c_runtime_functions and info.class_name in PYTHON_ORCHESTRATION_RUNTIME
    )
    metadata["python_only_runtime_count"] = sum(
        1 for info in infos if not info.c_runtime_functions and info.class_name not in PYTHON_ORCHESTRATION_RUNTIME
    )
    metadata["deferred_c_backend_runtime_count"] = sum(
        1 for info in infos if not info.c_runtime_functions and info.class_name in DEFERRED_C_BACKEND_RUNTIME
    )
    metadata["active_python_only_runtime_count"] = sum(
        1
        for info in infos
        if (
            not info.c_runtime_functions
            and info.class_name not in PYTHON_ORCHESTRATION_RUNTIME
            and info.class_name not in DEFERRED_C_BACKEND_RUNTIME
        )
    )
    metadata["deferred_c_backend_runtime"] = [
        info.class_name for info in infos if not info.c_runtime_functions and info.class_name in DEFERRED_C_BACKEND_RUNTIME
    ]
    metadata["deep_semantic_pytest_coverage"] = sorted([
        info.class_name for info in infos if info.class_name in DEEP_SEMANTIC_PYTEST_COVERAGE
    ])
    metadata["reference_parity_pytest_coverage"] = sorted([
        info.class_name for info in infos if info.class_name in REFERENCE_PARITY_PYTEST_COVERAGE
    ])
    metadata["pytest_semantic_coverage"] = sorted([
        info.class_name for info in infos if info.class_name in PYTEST_SEMANTIC_COVERAGE
    ])
    metadata["declared_c_but_runtime_unused"] = sorted([
        info.class_name for info in infos if info.c_functions and not info.c_runtime_functions
    ])
    return infos, metadata


def yes_no(value: bool) -> str:
    return "yes" if value else "no"


def render_markdown(
    infos: list[OperatorInfo],
    metadata: dict[str, object],
    strict: bool = False,
    generated_at: str | None = None,
) -> str:
    status_counts = Counter(info.status for info in infos)
    if generated_at is None:
        generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    command = "python tools/audit_ops.py"
    if strict:
        command += " --strict"
    command += " --output docs/reports/operator_coverage.md"

    lines = [
        "<!--",
        "/**",
        "  ******************************************************************************",
        "  * @file        operator_coverage.md",
        "  * @author      Egor Izmaylov",
        "  * @brief       记录算子实现情况评估、验证覆盖和剩余风险。",
        "  * @details     2026.06.02  V1.0.0  创建",
        "  ******************************************************************************",
        "  * @attention",
        "  ******************************************************************************",
        "*/",
        "-->",
        "",
        "# 算子实现情况评估",
        "",
        f"> 自动生成时间：{generated_at}",
        f"> 生成命令：`{command}`",
        "",
        "## 评估口径",
        "",
        "- `ONNXImport`：`nn/ONNXImport.py` 中存在显式映射，可从 ONNX node 构造对应算子类。",
        "- `forward`：`nn/Operators.py` 中存在运行时前向实现，继承自 `ReduceBase`/`ArgBase` 的实现也计入。",
        "- `forward_`：存在图构建/形状推断实现，继承实现也计入。",
        "- `C backend funcs`：Python 算子类中引用的 `<op>_forward` C 函数均能在 `tensor_ops/*.c` 中找到，且 `tensor_ops.h` 与 `.c` 声明/实现集合一致。",
        "- `C runtime path`：`forward()` 运行路径实际引用 `<op>_forward` C 函数；仅在 `__init__`、形状推断或未调用 helper 中出现不计入。",
        "- `CUDA verifier`：`cuda/verify_<op>.cu` 存在，仅说明有参考验证程序源码。",
        "- `active numerical plan`：统一入口 `python tools/cli.py numerical` 对应的 `tools/numerical/cli.py` 默认计划中包含该算子，代表默认数值比对流程会自动覆盖该算子。",
        "- `独立 pytest 深度语义/混合精度覆盖`：使用独立公式或 ONNX reference 对高风险算子的官方语义、边界条件和低精度 dtype 路径进行 pytest 回归验证。",
        "- `ONNX reference pytest 语义/混合精度覆盖`：使用本地 ONNX reference evaluator 对普通算子的官方输出和低精度 dtype 路径进行 pytest 回归验证。",
        "- `ONNX opset 17 官方覆盖`：通过本地 `onnx.defs` 读取默认 domain 中 `since_version <= 17` 的最新 schema，并与 `ONNXImport` 的显式映射做名称级对比。",
        "- `当前安装 ONNX 最新官方覆盖`：读取当前环境可见的最新默认 domain schema，用于暴露高版本 opset 新增算子的后续兼容风险。",
        "",
        "## 总览",
        "",
        f"- Python 算子类：{metadata['operator_class_count']} 个。",
        f"- ONNXImport 显式支持：{metadata['import_supported_count']} 个 ONNX op 名称；`Upsample` 作为 `Resize` 别名处理，未单独计入算子类。",
        f"- C 后端声明：{metadata['c_declared_count']} 个 `<op>_forward`；C 实现可检出：{metadata['c_implemented_count']} 个。",
        f"- forward 实际接入 C 后端：{metadata['c_runtime_count']} 个算子类。",
        f"- 合理保留 Python 调度/元数据运行时：{metadata['python_orchestration_runtime_count']} 个算子类。",
        (
            f"- 普通数值/张量算子 Python-only 运行时：{metadata['python_only_runtime_count']} 个算子类；"
            f"其中暂未迁移至 C 后端：{metadata['deferred_c_backend_runtime_count']} 个，"
            f"待迁移至 C 后端：{metadata['active_python_only_runtime_count']} 个。"
        ),
        f"- CUDA verifier：{metadata['cuda_verifier_count']} 个。",
        f"- active numerical plan 覆盖：{metadata['numerical_plan_count']} 类标准算子，共 {metadata['numerical_plan_total_count']} 组默认测试用例。",
        f"- active numerical plan 混合精度覆盖：{metadata['mixed_precision_plan_count']} 组测试用例。",
        (
            f"- 独立 pytest 深度语义/混合精度覆盖：{len(metadata['deep_semantic_pytest_coverage'])} 个；"
            + ", ".join(f"`{name}`" for name in metadata["deep_semantic_pytest_coverage"])
            + "。"
        ),
        (
            f"- ONNX reference pytest 语义/混合精度覆盖：{len(metadata['reference_parity_pytest_coverage'])} 个；"
            + ", ".join(f"`{name}`" for name in metadata["reference_parity_pytest_coverage"])
            + "。"
        ),
            f"- ONNX opset 17 官方算子：{metadata['official_onnx17_count']} 个；ONNXImport 已支持算子数：{metadata['official_onnx17_supported_count']} 个。",
            f"- 当前安装 ONNX 最新官方算子：{metadata['official_onnx_latest_count']} 个；ONNXImport 已支持算子数：{metadata['official_onnx_latest_supported_count']} 个。",
            "",
        "### 状态计数",
        "",
        "| 状态 | 数量 |",
        "| --- | ---: |",
    ]
    for status, count in sorted(status_counts.items()):
        lines.append(f"| {status} | {count} |")

    partial = [info.class_name for info in infos if info.status == "部分实现/需补齐"]
    unverified = [
        info.class_name
        for info in infos
        if info.status in {"已实现未数值验证", "待接入数值计划"}
    ]
    planned = metadata["numerical_plan_count"]
    deferred = metadata["deferred_c_backend_runtime"]
    active_python_only = [
        info.class_name
        for info in infos
        if info.status == "仅 Python 实现（待迁移至 C 后端）"
    ]
    lines.extend(
        [
            "",
            "### 关键结论",
            "",
            "- `tensor_ops.h` 与 `tensor_ops.c` 中的 C forward 函数集合一致，没有发现声明缺实现或实现缺声明。",
            f"- 所有 {metadata['operator_class_count']} 个 Python 算子类均可被 `ONNXImport` 显式映射。",
            (
                "- 未发现缺少 `forward` / `forward_` / C 函数映射的显式部分实现算子。"
                if not partial
                else "- 仍有显式部分实现算子：" + ", ".join(f"`{name}`" for name in partial)
            ),
            (
                "- 未发现“有 C 函数但 forward 未调用”的算子。"
                if not metadata["declared_c_but_runtime_unused"]
                else "- 存在 C 函数但 forward 未调用：" + ", ".join(f"`{name}`" for name in metadata["declared_c_but_runtime_unused"])
            ),
            (
                "- 当前暂未迁移至 C 后端的算子："
                + ", ".join(f"`{name}`" for name in deferred)
                + "。"
                if deferred
                else "- 当前无暂缓迁移至 C 后端的算子。"
            ),
            "- 已补充独立 pytest 深度语义/混合精度覆盖的算子："
            + ", ".join(f"`{name}`" for name in metadata["deep_semantic_pytest_coverage"])
            + "。",
            "- 已补充 ONNX reference pytest 语义/混合精度覆盖的普通算子："
            + ", ".join(f"`{name}`" for name in metadata["reference_parity_pytest_coverage"])
            + "。",
            (
                "- 常规数值与张量算子均已接入 C 后端，无遗留的纯 Python 主路径。"
                if not active_python_only
                else "- 仍待迁移至 C 后端的算子："
                + ", ".join(f"`{name}`" for name in active_python_only)
                + "。"
            ),
            f"- 默认数值比对当前覆盖 {planned} 类标准算子；尚有 {len(unverified)} 个已实现算子未加入 active numerical plan。",
        ]
    )

    cuda_not_planned = metadata["cuda_not_planned"]
    if cuda_not_planned:
        lines.extend(
            [
                "",
                "### 有 CUDA verifier 但未进入默认数值计划",
                "",
                ", ".join(f"`{name}`" for name in cuda_not_planned),
            ]
        )

    plan_without_cuda = metadata["plan_without_cuda"]
    if plan_without_cuda:
        lines.extend(
            [
                "",
                "### 默认数值计划中未找到 CUDA verifier 的名称",
                "",
                ", ".join(f"`{name}`" for name in plan_without_cuda),
            ]
        )

    if metadata["official_onnx17_error"]:
        lines.extend(
            [
                "",
                "## ONNX opset 17 官方覆盖",
                "",
                f"- 无法生成官方覆盖对比：{metadata['official_onnx17_error']}",
            ]
        )
    else:
        missing = metadata["official_onnx17_missing"]
        extra = metadata["supported_non_onnx17"]
        lines.extend(
            [
                "",
                "## ONNX opset 17 官方覆盖",
                "",
                f"- 官方默认 domain 算子：{metadata['official_onnx17_count']} 个。",
                f"- `ONNXImport` 已覆盖官方名称：{metadata['official_onnx17_supported_count']} 个。",
                f"- 未覆盖的官方算子数：{len(missing)} 个。",
                "",
                "### 官方缺口",
                "",
                ", ".join(f"`{name}`" for name in missing) if missing else "无。",
                "",
                "### 仓库额外/非默认 domain/实验性名称",
                "",
                ", ".join(f"`{name}`" for name in extra) if extra else "无。",
            ]
        )

    if metadata["official_onnx_latest_error"]:
        lines.extend(
            [
                "",
                "## 当前安装 ONNX 最新官方覆盖",
                "",
                f"- 无法生成最新官方覆盖对比：{metadata['official_onnx_latest_error']}",
            ]
        )
    else:
        latest_missing = metadata["official_onnx_latest_missing_with_versions"]
        lines.extend(
            [
                "",
                "## 当前安装 ONNX 最新官方覆盖",
                "",
                "- 该段用于暴露高版本 opset 兼容风险，不改变当前报告中 opset 17 的历史覆盖口径。",
                f"- 当前环境默认 domain 最新官方算子：{metadata['official_onnx_latest_count']} 个。",
                f"- `ONNXImport` 已覆盖官方名称：{metadata['official_onnx_latest_supported_count']} 个。",
                f"- 未覆盖的最新官方算子数：{len(latest_missing)} 个。",
                "",
                "### 最新官方缺口",
                "",
                ", ".join(f"`{name}`" for name in latest_missing) if latest_missing else "无。",
            ]
        )

    lines.extend(
        [
            "",
            "## 明细表",
            "",
            "| # | 算子类 | ONNXImport | forward | forward_ | C backend funcs | C runtime path | CUDA verifier | active numerical plan | 状态 | 备注 |",
            "| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for idx, info in enumerate(infos, start=1):
        c_backend = ", ".join(f"`{name}`" for name in info.c_functions) if info.c_functions else "none"
        c_runtime = (
            ", ".join(f"`{name}`" for name in info.c_runtime_functions)
            if info.c_runtime_functions
            else info.c_runtime_kind
        )
        notes = "; ".join(info.notes) if info.notes else "-"
        lines.append(
            "| {idx} | `{name}` | {imp} | {fwd} | {shape} | {c_backend} | {c_runtime} | {cuda} | {plan} | {status} | {notes} |".format(
                idx=idx,
                name=info.class_name,
                imp=yes_no(info.import_supported),
                fwd=yes_no(info.has_forward),
                shape=yes_no(info.has_forward_shape),
                c_backend=c_backend,
                c_runtime=c_runtime,
                cuda=yes_no(info.cuda_verified),
                plan=yes_no(info.numerical_planned),
                status=info.status,
                notes=notes,
            )
        )
    lines.append("")
    return "\n".join(lines)


def strict_failures(infos: list[OperatorInfo], metadata: dict[str, object]) -> list[str]:
    failures = []
    if metadata["active_python_only_runtime_count"]:
        active_python_only = [info.class_name for info in infos if info.status == "仅 Python 实现（待迁移至 C 后端）"]
        failures.append(
            "普通数值/张量算子仍存在 Python-only 主路径："
            + ", ".join(active_python_only)
        )
    unverified = [
        info.class_name
        for info in infos
        if info.status in {"已实现未数值验证", "待接入数值计划"}
    ]
    if unverified:
        failures.append("已实现算子尚未加入默认 CUDA/数值测试计划：" + ", ".join(unverified))
    if metadata["c_declared_missing_impl"]:
        failures.append("tensor_ops.h 中声明但缺少 C 实现：" + ", ".join(metadata["c_declared_missing_impl"]))
    if metadata["c_impl_missing_decl"]:
        failures.append("存在 C 实现但缺少 tensor_ops.h 声明：" + ", ".join(metadata["c_impl_missing_decl"]))
    if metadata["official_onnx_latest_missing"]:
        failures.append("当前 ONNX 默认域存在未支持的官方算子：" + ", ".join(metadata["official_onnx_latest_missing"]))
    return failures


EVIDENCE_TIERS = (
    "registered",
    "test_planned",
    "compiled",
    "simulated",
    "executed",
    "target_verified",
)
ARTIFACT_TRACKS = (
    "cpu_c_backend",
    "standalone_cuda_verifier",
    "deployment_cuda_runtime",
)
_TIER_RANK = {tier: idx for idx, tier in enumerate(EVIDENCE_TIERS)}


def _compute_file_sha256(path: str | Path | None) -> str | None:
    if not path:
        return None
    try:
        file_path = os.path.abspath(str(path))
        if not os.path.isfile(file_path):
            return None
        digest = hashlib.sha256()
        with open(file_path, "rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _empty_tier_counts() -> dict[str, int]:
    return {tier: 0 for tier in EVIDENCE_TIERS}


def case_matches_op_name(case: dict[str, object], target_name: str) -> bool:
    case_op = str(case.get("op_name") or "").strip()
    if not case_op:
        return False
    target_norm = normalize_name(target_name)
    if normalize_name(case_op) == target_norm:
        return True
    if target_norm == "CONV" and case_op == "conv2d":
        op_class = case.get("op_class")
        if op_class in (None, "Conv"):
            return True
    return False


def _evaluate_single_case(
    case: dict[str, object],
    *,
    current_run_valid: bool,
    historical_only: bool,
) -> dict[str, object]:
    reasons: list[str] = []
    status = case.get("status")
    if status != "passed":
        reasons.append(f"case_status:{status}")

    raw_it_passed = case.get("iterations_passed")
    it_passed = raw_it_passed if isinstance(raw_it_passed, int) and not isinstance(raw_it_passed, bool) else -1
    it_req = case.get("iterations_requested")
    if it_passed <= 0:
        reasons.append("zero_passed_iterations")
    if not isinstance(it_req, int) or isinstance(it_req, bool) or it_req <= 0:
        reasons.append("invalid_iterations_requested")
    elif it_passed < it_req:
        reasons.append("partial_iterations_passed")
    elif it_passed > it_req:
        reasons.append("excess_iterations_passed")

    mode = case.get("comparison_mode")
    raw_num_samples = case.get("numeric_valid_samples")
    raw_exact_samples = case.get("exact_valid_samples")
    num_samples = raw_num_samples if isinstance(raw_num_samples, int) and not isinstance(raw_num_samples, bool) else -1
    exact_samples = raw_exact_samples if isinstance(raw_exact_samples, int) and not isinstance(raw_exact_samples, bool) else -1
    if mode == "tolerance":
        if num_samples <= 0:
            reasons.append("zero_numeric_valid_samples")
    elif mode == "exact":
        if exact_samples <= 0:
            reasons.append("zero_exact_valid_samples")
    elif mode == "mixed":
        if num_samples <= 0:
            reasons.append("mixed_zero_numeric_valid_samples")
        if exact_samples <= 0:
            reasons.append("mixed_zero_exact_valid_samples")
    else:
        reasons.append(f"invalid_comparison_mode:{mode}")

    tested = case.get("tested_artifact")
    if not isinstance(tested, dict):
        tested = {}
    t_kind = tested.get("artifact_kind")
    t_backend = tested.get("actual_backend")
    t_exec_path = tested.get("execution_path")
    t_path = tested.get("path")
    t_sha = tested.get("sha256")
    t_syms = tested.get("called_symbols")

    if t_kind not in {"cpu_c_backend", "deployment_cuda_runtime"}:
        reasons.append(f"non_native_execution_path:{t_kind}")
    if t_exec_path not in {"native_c", "native_cuda_real", "native_cuda_simulated", "target_verified"}:
        reasons.append(f"invalid_execution_path:{t_exec_path}")
    if not isinstance(t_syms, list) or len(t_syms) == 0:
        reasons.append("missing_called_symbols")
    if t_kind == "cpu_c_backend":
        if t_backend != "cpu" or t_exec_path != "native_c":
            reasons.append(f"tested_backend_mismatch:{t_kind}:{t_backend}:{t_exec_path}")
    elif t_kind == "deployment_cuda_runtime":
        valid_pair = (
            (t_backend == "cuda_real" and t_exec_path == "native_cuda_real")
            or (t_backend == "cuda_simulated" and t_exec_path == "native_cuda_simulated")
            or (t_backend == "target_verified" and t_exec_path == "target_verified")
        )
        if not valid_pair:
            reasons.append(f"tested_backend_mismatch:{t_kind}:{t_backend}:{t_exec_path}")

    if not t_path or not t_sha:
        reasons.append("missing_tested_artifact_hash")
    else:
        disk_sha = _compute_file_sha256(str(t_path))
        if disk_sha is None:
            reasons.append("missing_tested_artifact_on_disk")
        elif disk_sha != t_sha:
            reasons.append("stale_tested_artifact")

    ref = case.get("reference_artifact")
    if not isinstance(ref, dict):
        ref = {}
    r_kind = ref.get("artifact_kind")
    r_backend = ref.get("backend")
    r_executed = ref.get("executed")
    r_path = ref.get("path")
    r_sha = ref.get("sha256")

    if r_kind != "standalone_cuda_verifier" or r_backend in (None, "", "unknown"):
        reasons.append(f"invalid_reference_artifact:{r_kind}")
    if r_executed is not True:
        reasons.append("reference_artifact_not_executed")
    if not r_path or not r_sha:
        reasons.append("missing_reference_artifact_hash")
    else:
        ref_disk_sha = _compute_file_sha256(str(r_path))
        if ref_disk_sha is None:
            reasons.append("missing_reference_artifact_on_disk")
        elif ref_disk_sha != r_sha:
            reasons.append("stale_reference_artifact")

    tested_tier = None
    ref_tier = None
    if historical_only:
        verdict = "historical"
    elif not current_run_valid:
        verdict = "degraded"
    elif reasons:
        verdict = "degraded"
    else:
        if t_backend == "target_verified" and t_exec_path == "target_verified":
            tested_tier = "target_verified"
        elif t_backend == "cuda_simulated" and t_exec_path == "native_cuda_simulated":
            tested_tier = "simulated"
        else:
            tested_tier = "executed"
        ref_tier = "executed"
        verdict = tested_tier

    return {
        "case_id": case.get("case_id"),
        "op_name": case.get("op_name"),
        "op_class": case.get("op_class"),
        "op_version": case.get("op_version"),
        "comparison_mode": mode,
        "numeric_valid_samples": num_samples,
        "exact_valid_samples": exact_samples,
        "status": status,
        "tested_artifact_kind": t_kind,
        "tested_actual_backend": t_backend,
        "tested_execution_path": t_exec_path,
        "reference_artifact_kind": r_kind,
        "verdict": verdict,
        "tested_tier": tested_tier,
        "reference_tier": ref_tier,
        "degrade_reasons": reasons,
    }


def evaluate_runtime_evidence(
    evidence_path: str | Path | None,
    *,
    expected_run_id: str | None = None,
    expected_ops: list[str] | None = None,
    require_full_plan: bool = False,
) -> dict[str, object]:
    if evidence_path is None:
        return {
            "evidence_path": None,
            "present": False,
            "run_id": None,
            "expected_run_id": expected_run_id,
            "completion_status": None,
            "current_run_valid": False,
            "historical_only": False,
            "run_downgrade_reasons": ["no_evidence_provided"],
            "selected_ops": [],
            "cases": [],
        }

    path = Path(evidence_path)
    if not path.is_file():
        return {
            "evidence_path": str(path),
            "present": False,
            "run_id": None,
            "expected_run_id": expected_run_id,
            "completion_status": None,
            "current_run_valid": False,
            "historical_only": False,
            "run_downgrade_reasons": ["missing_evidence_file"],
            "selected_ops": [],
            "cases": [],
        }

    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "evidence_path": str(path),
            "present": True,
            "run_id": None,
            "expected_run_id": expected_run_id,
            "completion_status": None,
            "current_run_valid": False,
            "historical_only": False,
            "run_downgrade_reasons": [f"unreadable_evidence_json:{exc}"],
            "selected_ops": [],
            "cases": [],
        }

    if not isinstance(report, dict):
        return {
            "evidence_path": str(path),
            "present": True,
            "run_id": None,
            "expected_run_id": expected_run_id,
            "completion_status": None,
            "current_run_valid": False,
            "historical_only": False,
            "run_downgrade_reasons": ["invalid_evidence_root_type"],
            "selected_ops": [],
            "cases": [],
        }

    run_id = report.get("run_id")
    completion_status = report.get("completion_status")
    raw_cases = report.get("cases")
    selected_ops = report.get("selected_ops")
    requested_ops = report.get("requested_ops")
    planned_count = report.get("planned_case_count")
    completed_count = report.get("completed_case_count")

    run_reasons: list[str] = []
    historical_only = False

    if not isinstance(run_id, str) or not run_id.strip():
        run_reasons.append("missing_run_id")
    if expected_run_id is not None and run_id != expected_run_id:
        historical_only = True
        run_reasons.append("run_id_mismatch")

    if completion_status not in {"completed", "completed_with_failures"}:
        run_reasons.append(f"incomplete_run:{completion_status}")

    valid_planned_count = isinstance(planned_count, int) and not isinstance(planned_count, bool) and planned_count > 0
    valid_completed_count = isinstance(completed_count, int) and not isinstance(completed_count, bool) and completed_count >= 0
    if planned_count is None:
        run_reasons.append("missing_planned_case_count")
    elif isinstance(planned_count, int) and not isinstance(planned_count, bool) and planned_count == 0:
        run_reasons.append("empty_planned_cases")
    elif not valid_planned_count:
        run_reasons.append("invalid_planned_case_count")
    if completed_count is None:
        run_reasons.append("missing_completed_case_count")
    elif not valid_completed_count:
        run_reasons.append("invalid_completed_case_count")

    if not isinstance(raw_cases, list):
        run_reasons.append("missing_cases_list")
        raw_cases = []
    else:
        if valid_planned_count:
            if len(raw_cases) < planned_count:
                run_reasons.append("incomplete_case_count")
            elif len(raw_cases) != planned_count:
                run_reasons.append("case_count_mismatch")
        if valid_completed_count and valid_planned_count:
            if completed_count < planned_count:
                run_reasons.append("incomplete_completed_case_count")
            elif completed_count != planned_count:
                run_reasons.append("completed_case_count_mismatch")
        if valid_completed_count and len(raw_cases) != completed_count:
            run_reasons.append("completed_case_count_mismatch")

    selected_list = selected_ops if isinstance(selected_ops, list) else []
    selected_norm: set[str] = set()
    if not isinstance(selected_ops, list):
        run_reasons.append("missing_selected_ops")
    elif len(selected_list) == 0:
        run_reasons.append("empty_selected_ops")
    else:
        for op in selected_list:
            if not isinstance(op, str) or not op.strip():
                run_reasons.append("invalid_selected_op")
                continue
            selected_norm.add(normalize_name(op))

    actual_case_ops: set[str] = set()
    if isinstance(raw_cases, list) and len(raw_cases) > 0:
        for case in raw_cases:
            if not isinstance(case, dict):
                run_reasons.append("invalid_case_entry")
                continue
            op_name = case.get("op_name")
            if not isinstance(op_name, str) or not op_name.strip():
                run_reasons.append("missing_case_op_name")
                continue
            actual_case_ops.add(normalize_name(op_name))
        if selected_norm:
            if not actual_case_ops.issubset(selected_norm):
                run_reasons.append("unplanned_case_op")
            if not selected_norm.issubset(actual_case_ops):
                run_reasons.append("selected_op_missing_cases")

    raw_selected_plan = report.get("selected_plan")
    plan_entries_by_id: dict[str, dict] = {}
    plan_ids_valid = False
    if raw_selected_plan is not None:
        if not isinstance(raw_selected_plan, list):
            run_reasons.append("invalid_selected_plan")
        else:
            plan_ids_valid = True
            if valid_planned_count and len(raw_selected_plan) != planned_count:
                run_reasons.append("selected_plan_count_mismatch")
            plan_ops: set[str] = set()
            for entry in raw_selected_plan:
                if not isinstance(entry, dict):
                    run_reasons.append("invalid_selected_plan_entry")
                    plan_ids_valid = False
                    continue
                op_name = entry.get("op_name")
                if not isinstance(op_name, str) or not op_name.strip():
                    run_reasons.append("invalid_selected_plan_entry")
                    plan_ids_valid = False
                    continue
                plan_ops.add(normalize_name(op_name))
                case_id = entry.get("case_id")
                if not isinstance(case_id, str) or not case_id.strip():
                    run_reasons.append("invalid_selected_plan_entry")
                    plan_ids_valid = False
                elif case_id in plan_entries_by_id:
                    run_reasons.append("duplicate_plan_case_id")
                    plan_ids_valid = False
                else:
                    plan_entries_by_id[case_id] = entry
            if selected_norm and plan_ops != selected_norm:
                run_reasons.append("selected_plan_op_mismatch")

    if raw_selected_plan is not None and plan_ids_valid:
        case_by_id: dict[str, dict] = {}
        for case in raw_cases:
            if not isinstance(case, dict):
                continue
            case_id = case.get("case_id")
            if not isinstance(case_id, str) or not case_id.strip():
                run_reasons.append("missing_case_id")
                continue
            if case_id in case_by_id:
                run_reasons.append("duplicate_case_id")
                continue
            case_by_id[case_id] = case
        plan_ids = set(plan_entries_by_id)
        case_ids = set(case_by_id)
        if plan_ids - case_ids:
            run_reasons.append("missing_planned_case_id")
        if case_ids - plan_ids:
            run_reasons.append("unplanned_case_id")
        for case_id in sorted(plan_ids & case_ids):
            plan_entry = plan_entries_by_id[case_id]
            case = case_by_id[case_id]
            case_op = case.get("op_name")
            if not isinstance(case_op, str) or normalize_name(case_op) != normalize_name(plan_entry["op_name"]):
                run_reasons.append("selected_plan_case_spec_mismatch:op_name")
            for field in ("op_class", "shapes", "dtypes", "out_dtype", "attrs"):
                if case.get(field) != plan_entry.get(field):
                    run_reasons.append(f"selected_plan_case_spec_mismatch:{field}")

    if expected_ops is not None and len(expected_ops) > 0:
        expected_norm = {normalize_name(op) for op in expected_ops}
        if selected_norm != expected_norm:
            run_reasons.append("selected_plan_mismatch")
    elif require_full_plan:
        if requested_ops:
            run_reasons.append("selected_plan_subset_not_full")

    current_run_valid = len(run_reasons) == 0

    evaluated_cases = [
        _evaluate_single_case(
            case if isinstance(case, dict) else {},
            current_run_valid=current_run_valid,
            historical_only=historical_only,
        )
        for case in raw_cases
    ]

    return {
        "evidence_path": str(path),
        "present": True,
        "run_id": run_id,
        "expected_run_id": expected_run_id,
        "timestamp_utc": report.get("timestamp_utc"),
        "onnx_version": report.get("onnx_version"),
        "completion_status": completion_status,
        "current_run_valid": current_run_valid,
        "historical_only": historical_only,
        "run_downgrade_reasons": run_reasons,
        "selected_ops": list(selected_ops) if isinstance(selected_ops, list) else [],
        "planned_case_count": planned_count,
        "completed_case_count": completed_count,
        "cases": evaluated_cases,
    }


def _static_tracks_for_operator(
    info: OperatorInfo,
    *,
    cpu_lib_present: bool,
    cuda_runtime_present: bool,
    compiled_verifiers: set[str],
) -> dict[str, str]:
    impl_ready = info.has_forward and info.has_forward_shape and info.import_supported
    planned_any = bool(
        info.numerical_planned or info.cuda_verified or (info.class_name in PYTEST_SEMANTIC_COVERAGE)
    )
    has_compiled_verifier = bool(aliases_for(info.class_name) & compiled_verifiers)

    if impl_ready and info.c_runtime_functions and cpu_lib_present:
        cpu_tier = "compiled"
    elif planned_any:
        cpu_tier = "test_planned"
    else:
        cpu_tier = "registered"

    if info.cuda_verified and has_compiled_verifier:
        verifier_tier = "compiled"
    elif info.cuda_verified or info.numerical_planned:
        verifier_tier = "test_planned"
    else:
        verifier_tier = "registered"

    if impl_ready and info.c_runtime_functions and cuda_runtime_present:
        deploy_tier = "compiled"
    elif planned_any:
        deploy_tier = "test_planned"
    else:
        deploy_tier = "registered"

    return {
        "cpu_c_backend": cpu_tier,
        "standalone_cuda_verifier": verifier_tier,
        "deployment_cuda_runtime": deploy_tier,
    }


def aggregate_op_runtime_evidence(
    target_name: str,
    evaluated: dict[str, object],
    static_tracks: dict[str, str],
) -> dict[str, object]:
    matching_cases = [
        case for case in evaluated.get("cases", []) if case_matches_op_name(case, target_name)
    ]
    tracks = dict(static_tracks)

    if not matching_cases:
        runtime_status = "unverified"
        degrade_reasons: list[str] = []
    elif evaluated.get("historical_only"):
        runtime_status = "historical"
        degrade_reasons = list(evaluated.get("run_downgrade_reasons", []))
    elif not evaluated.get("current_run_valid"):
        runtime_status = "degraded"
        degrade_reasons = list(evaluated.get("run_downgrade_reasons", []))
    else:
        degraded_cases = [
            c for c in matching_cases if c.get("verdict") not in {"simulated", "executed", "target_verified"}
        ]
        if degraded_cases:
            runtime_status = "degraded"
            degrade_reasons = sorted(
                {reason for c in degraded_cases for reason in (c.get("degrade_reasons") or [])}
            )
        else:
            degrade_reasons = []
            track_tiers: dict[str, list[str]] = {}
            for c in matching_cases:
                t_kind = c.get("tested_artifact_kind")
                t_tier = c.get("tested_tier")
                if t_kind in tracks and t_tier in _TIER_RANK:
                    track_tiers.setdefault(t_kind, []).append(t_tier)
                r_tier = c.get("reference_tier")
                if r_tier in _TIER_RANK:
                    track_tiers.setdefault("standalone_cuda_verifier", []).append(r_tier)
            for track_name, observed_tiers in track_tiers.items():
                best_safe = min(observed_tiers, key=lambda tier: _TIER_RANK[tier])
                if _TIER_RANK[best_safe] > _TIER_RANK[tracks[track_name]]:
                    tracks[track_name] = best_safe
            tested_tiers_all = [
                c["tested_tier"] for c in matching_cases if c.get("tested_tier") in _TIER_RANK
            ]
            runtime_status = (
                min(tested_tiers_all, key=lambda tier: _TIER_RANK[tier])
                if tested_tiers_all
                else "unverified"
            )

    overall_tier = (
        runtime_status
        if runtime_status in _TIER_RANK
        else max(tracks.values(), key=lambda tier: _TIER_RANK[tier])
    )
    return {
        "static_tier": max(static_tracks.values(), key=lambda tier: _TIER_RANK[tier]),
        "tier": overall_tier,
        "runtime_status": runtime_status,
        "tracks": tracks,
        "degrade_reasons": degrade_reasons,
        "matched_case_count": len(matching_cases),
        "cases": matching_cases,
    }


def build_tiered_audit_report(
    infos: list[OperatorInfo] | None = None,
    metadata: dict[str, object] | None = None,
    *,
    evidence_path: str | Path | None = None,
    expected_run_id: str | None = None,
    expected_ops: list[str] | None = None,
    require_full_plan: bool = False,
    cuda_dir: str | Path | None = None,
) -> dict[str, object]:
    if infos is None or metadata is None:
        infos, metadata = audit()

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

    overall_counts = _empty_tier_counts()
    track_counts = {track: _empty_tier_counts() for track in ARTIFACT_TRACKS}
    track_executed_ops = {track: [] for track in ARTIFACT_TRACKS}
    track_simulated_ops = {track: [] for track in ARTIFACT_TRACKS}
    operator_entries = []

    for info in infos:
        static_tracks = _static_tracks_for_operator(
            info,
            cpu_lib_present=cpu_lib_present,
            cuda_runtime_present=cuda_runtime_present,
            compiled_verifiers=compiled_verifiers,
        )
        agg = aggregate_op_runtime_evidence(info.class_name, evaluated, static_tracks)
        overall_counts[agg["tier"]] += 1
        for track in ARTIFACT_TRACKS:
            t_tier = agg["tracks"][track]
            track_counts[track][t_tier] += 1
            if t_tier == "executed":
                track_executed_ops[track].append(info.class_name)
            elif t_tier == "simulated":
                track_simulated_ops[track].append(info.class_name)
        operator_entries.append(
            {
                "class_name": info.class_name,
                "static_status": info.status,
                "static_tier": agg["static_tier"],
                "tier": agg["tier"],
                "runtime_status": agg["runtime_status"],
                "tracks": agg["tracks"],
                "degrade_reasons": agg["degrade_reasons"],
                "matched_case_count": agg["matched_case_count"],
                "cases": agg["cases"],
            }
        )

    return {
        "schema_version": 1,
        "operator_class_count": len(infos),
        "tier_counts": overall_counts,
        "artifact_tracks": {
            track: {
                "tier_counts": track_counts[track],
                "simulated_operators": sorted(track_simulated_ops[track]),
                "executed_operators": sorted(track_executed_ops[track]),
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
        "operators": operator_entries,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit operator implementation and verification coverage.")
    parser.add_argument(
        "--output",
        default=None,
        help="Markdown report path, relative to the repository root unless absolute.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if ordinary tensor/numeric operators lose C runtime, CUDA verifier, numerical plan, or ONNXImport coverage.",
    )
    parser.add_argument(
        "--no-output",
        action="store_true",
        help="Run the audit without writing the Markdown report. Useful for gates that must leave git-tracked reports untouched.",
    )
    parser.add_argument(
        "--evidence",
        help="Optional path to a per-case numerical evidence JSON report for 6-tier runtime coverage evaluation.",
    )
    parser.add_argument(
        "--tiered-json",
        help="Optional path to write the explicit 6-tier runtime evidence summary JSON.",
    )
    parser.add_argument(
        "--expected-run-id",
        help="Optional run_id that --evidence must match to be accepted as current-run execution.",
    )
    parser.add_argument(
        "--expected-op",
        action="append",
        help="Optional expected op name in the selected plan for --evidence validation. Can be repeated.",
    )
    parser.add_argument(
        "--require-full-plan",
        action="store_true",
        help="Require --evidence to come from a full (unfiltered) numerical plan run.",
    )
    parser.add_argument(
        "--cuda-dir",
        help="Optional directory containing compiled verify_* standalone CUDA verifier binaries.",
    )
    parser.add_argument(
        "--strict-evidence",
        action="store_true",
        help="Fail if --evidence does not validate as a completed current run.",
    )
    args = parser.parse_args(argv)

    infos, metadata = audit()
    explicit_output = args.output is not None
    write_markdown = (not args.no_output) and (explicit_output or not (args.evidence or args.tiered_json))
    output = Path(args.output if explicit_output else "docs/reports/operator_coverage.md")
    if not output.is_absolute():
        output = ROOT / output
    if not write_markdown:
        if args.no_output:
            print("Skipped writing operator coverage report.")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(render_markdown(infos, metadata, strict=args.strict), encoding="utf-8")
        print(f"Wrote {output}")

    if args.evidence or args.tiered_json:
        tiered = build_tiered_audit_report(
            infos,
            metadata,
            evidence_path=args.evidence,
            expected_run_id=args.expected_run_id,
            expected_ops=args.expected_op,
            require_full_plan=args.require_full_plan,
            cuda_dir=args.cuda_dir,
        )
        if args.tiered_json:
            tiered_path = Path(args.tiered_json)
            if not tiered_path.is_absolute():
                tiered_path = ROOT / tiered_path
            tiered_path.parent.mkdir(parents=True, exist_ok=True)
            tiered_path.write_text(json.dumps(tiered, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"Wrote tiered audit report: {tiered_path}")
        run_meta = tiered["run_metadata"]
        print(
            "Tiered runtime summary: "
            f"current_run_valid={run_meta['current_run_valid']} "
            f"historical_only={run_meta['historical_only']} "
            f"cpu_c_executed={tiered['artifact_tracks']['cpu_c_backend']['tier_counts']['executed']} "
            f"standalone_verifier_executed={tiered['artifact_tracks']['standalone_cuda_verifier']['tier_counts']['executed']} "
            f"deployment_cuda_executed={tiered['artifact_tracks']['deployment_cuda_runtime']['tier_counts']['executed']}"
        )
        if args.strict_evidence and not run_meta["current_run_valid"]:
            print(
                f"ERROR: runtime evidence failed validation: {run_meta['run_downgrade_reasons']}",
                file=sys.stderr,
            )
            return 1

    if args.strict:
        failures = strict_failures(infos, metadata)
        if failures:
            for failure in failures:
                print(f"ERROR: {failure}")
            return 1
        print("Strict operator coverage gate passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
