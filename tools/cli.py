from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def repo_root() -> Path:
    return REPO_ROOT


def compile_cuda_main(argv: list[str]) -> int:
    script = repo_root() / "tools" / "commands" / "compile_cuda.sh"
    return subprocess.call(["bash", str(script), *argv], cwd=repo_root())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ONNX Translator 工程命令行工具统一入口。")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("create-model", help="导出用于综合算子验证的 PyTorch ONNX 模型。")
    graph_model = subparsers.add_parser("create-graph-model", help="生成图结构与 Shape 类算子测试用 ONNX 模型。")
    graph_model.add_argument("--output", default="./onnx_model/model.onnx", help="输出 ONNX 模型路径。")

    graph_logic = subparsers.add_parser("graph-logic", help="验证 ONNX 模型导入与计算图 Shape 推导。")
    graph_logic.add_argument("--model", default="./onnx_model/model.onnx", help="输入 ONNX 模型路径。")
    graph_logic.add_argument("--task-name", default="graph_logic_test", help="输出结果子目录名称。")

    passthrough = {
        "verify-graph": "校验 ONNX 模型导入、拓扑连接、Shape 推导并渲染可视化结构图。",
        "model-smoke": "运行典型 ONNX 模型的导入、Shape 推导与数值对齐快速校验。",
        "numerical": "运行 C 后端与 CUDA 对照程序的逐算子数值比对。",
        "compile-cuda": "编译 cuda/verify_*.cu 对照程序至 cache/ 目录。",
        "llm-toolkit": "LLM/VLM 权重量化（RTN/AWQ）、BPE 分词训练、算力瓶颈分析与 RoPE 缓存工具集。",
    }
    for name, help_text in passthrough.items():
        subparsers.add_parser(name, help=help_text)

    args, passthrough_args = parser.parse_known_args(argv)
    if args.command in passthrough:
        args.args = passthrough_args
    elif passthrough_args:
        parser.error("unrecognized arguments: " + " ".join(passthrough_args))
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "create-model":
        from tools.commands.create_model import export_model

        export_model()
        return 0
    if args.command == "create-graph-model":
        from tools.commands.create_graph_ops_model import export_graph_ops_model

        export_graph_ops_model(args.output)
        return 0
    if args.command == "graph-logic":
        from tools.commands.graph_logic import main as graph_logic_main

        return graph_logic_main(args.model, args.task_name)
    if args.command == "verify-graph":
        from tools.commands.verify_graph import main as verify_graph_main

        return verify_graph_main(args.args)
    if args.command == "model-smoke":
        from tools.model_suite import main as model_suite_main

        return model_suite_main(args.args)
    if args.command == "numerical":
        from tools.numerical.cli import main as numerical_main

        return numerical_main(args.args)
    if args.command == "compile-cuda":
        return compile_cuda_main(args.args)
    if args.command == "llm-toolkit":
        from tools.llm_toolkit import main as llm_toolkit_main

        return llm_toolkit_main(args.args)
    raise RuntimeError(f"未知子命令: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
