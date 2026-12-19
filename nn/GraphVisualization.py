from pathlib import Path

try:
    from graphviz import Digraph
except ImportError:
    Digraph = None


def _escape_record_field(text):
    s = str(text)
    for ch in ("\\", "{", "}", "|", "<", ">"):
        s = s.replace(ch, "\\" + ch)
    return s


def _sanitize_node_id(name):
    s = str(name)
    for ch in (":", "[", "]", "/", " "):
        s = s.replace(ch, "_")
    return s or "unnamed_node"


def GraphGenerate(input_graph, model_name, fast_mode=True, output_dir=None, raise_on_error=False):
    if Digraph is None:
        print("❌ 渲染失败: 未安装 python-graphviz")
        if raise_on_error:
            raise RuntimeError("python-graphviz is not installed")
        return None

    mode_info = "极速渲染 (nslimit=2)" if fast_mode else "标准渲染"
    print(f"   [GraphViz] 正在构建图结构 (布局: Top-Down, 模式: {mode_info})...")

    dot = Digraph(comment=model_name)
    dot.attr(rankdir="TB")

    if fast_mode:
        dot.attr(nslimit="2.0")
        dot.attr(mclimit="2.0")
        dot.attr(overlap="false", splines="true", sep="+10")
    else:
        dot.attr(overlap="false", splines="true")

    dot.attr("node", shape="record", style="filled,rounded", fontname="Consolas", fontsize="12")

    valid_nodes = []
    skipped_nodes = set()
    node_id_map = {}
    used_ids = set()

    for node_name, op in input_graph.ops.items():
        op_type = op.__class__.__name__
        if op_type == "Constant":
            skipped_nodes.add(node_name)
            continue
        valid_nodes.append(node_name)
        base_id = _sanitize_node_id(node_name)
        unique_id = base_id
        suffix = 1
        while unique_id in used_ids:
            unique_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(unique_id)
        node_id_map[node_name] = unique_id

    print(f"   (已过滤 {len(skipped_nodes)} 个常量节点，保留 {len(valid_nodes)} 个计算节点)")

    tensor_producer_map = {}
    for op_name in valid_nodes:
        op = input_graph.ops[op_name]
        for out_tensor in op.outputs:
            if not out_tensor:
                continue
            tensor_producer_map[str(out_tensor)] = op_name

    for node_name in valid_nodes:
        op = input_graph.ops[node_name]
        node_id = node_id_map[node_name]

        is_generic = op.__class__.__name__ == "GenericNode"
        op_type = op.op_type if is_generic else op.__class__.__name__

        info_str = ""
        try:
            if hasattr(op, "parameters") and isinstance(op.parameters, dict):
                if "info" in op.parameters:
                    info_str = str(op.parameters["info"])
                elif "values" in op.parameters and isinstance(op.parameters["values"], dict) and "tensor" in op.parameters["values"]:
                    t_data = op.parameters["values"]["tensor"]
                    if isinstance(t_data, (list, tuple)):
                        sizes = [str(t.size) for t in t_data if t is not None and hasattr(t, "size")]
                        info_str = "\\n".join([f"Out{i}: {s}" for i, s in enumerate(sizes)])
                    elif hasattr(t_data, "size"):
                        info_str = f"Out: {t_data.size}"
        except Exception:
            pass

        safe_name = _escape_record_field(node_name)
        safe_op = _escape_record_field(op_type)
        safe_info = _escape_record_field(info_str) if info_str else ""

        if safe_info:
            label = f"{{ {safe_name} | {safe_op} | {safe_info} }}"
        else:
            label = f"{{ {safe_name} | {safe_op} }}"

        if is_generic:
            dot.node(node_id, label=label, fillcolor="orange", style="filled,dashed")
        else:
            fillcolor = "lightblue" if safe_info else "lightgrey"
            dot.node(node_id, label=label, fillcolor=fillcolor)

    drawn_edges = set()
    drawn_inputs = set()

    model_real_inputs = []
    if hasattr(input_graph, "input_name"):
        if isinstance(input_graph.input_name, list):
            model_real_inputs = [x for x in input_graph.input_name if x]
        elif isinstance(input_graph.input_name, str) and input_graph.input_name:
            model_real_inputs = [input_graph.input_name]

    for op_name in valid_nodes:
        op = input_graph.ops[op_name]
        dst_id = node_id_map[op_name]

        for in_tensor in op.inputs:
            if not in_tensor:
                continue
            tensor_name = str(in_tensor)

            if tensor_name in tensor_producer_map:
                producer_name = tensor_producer_map[tensor_name]
                if producer_name in node_id_map:
                    src_id = node_id_map[producer_name]
                    edge_key = (src_id, dst_id, tensor_name)
                    if edge_key not in drawn_edges:
                        dot.edge(src_id, dst_id)
                        drawn_edges.add(edge_key)
            else:
                is_key_input = tensor_name in model_real_inputs
                input_node_id = "Input_" + _sanitize_node_id(tensor_name).replace(".", "_")

                if input_node_id not in drawn_inputs:
                    if is_key_input:
                        dot.node(
                            input_node_id,
                            label=tensor_name,
                            shape="ellipse",
                            fillcolor="lightgreen",
                            style="filled",
                            fontsize="12",
                        )
                    else:
                        dot.node(
                            input_node_id,
                            label=tensor_name,
                            shape="plain",
                            fontcolor="gray50",
                            fontsize="8",
                        )
                    drawn_inputs.add(input_node_id)

                edge_key = (input_node_id, dst_id, tensor_name)
                if edge_key not in drawn_edges:
                    edge_color = "green" if is_key_input else "gray80"
                    edge_style = "solid" if is_key_input else "dashed"
                    edge_arrowsize = "1.0" if is_key_input else "0.5"
                    dot.edge(input_node_id, dst_id, color=edge_color, style=edge_style, arrowsize=edge_arrowsize)
                    drawn_edges.add(edge_key)

    save_dir = Path(output_dir) if output_dir is not None else Path("./result") / model_name
    save_dir.mkdir(parents=True, exist_ok=True)
    file_path = save_dir / (model_name + "_ops_graph")

    print("   [GraphViz] 正在渲染 SVG...")
    try:
        path = dot.render(str(file_path), format="svg", cleanup=True)
        print(f"✅ 可视化文件生成成功！请查看: {path}")
        return path
    except Exception as e:
        print(f"❌ 渲染失败: {e}")
        print("提示: 请确保系统已安装 Graphviz (apt install graphviz / brew install graphviz)")
        if raise_on_error:
            raise RuntimeError(f"Graphviz render failed for {file_path}: {e}") from e
        return None
