import onnx
import numpy as np
from pathlib import Path
from onnx import numpy_helper
import nn
import nn.Operators
from nn import onnx_dtype_mapping
from .context import GenericNode, ImportContext
from .model_loader import load_model
from .registry import canonical_domain, declare_factory_versions, lookup_factory
from . import node_factories_01
from . import node_factories_02
from . import node_factories_03
from . import node_factories_04
from onnx import shape_inference


_VERIFIED_VERSION_OVERLAYS = {
    18: {
        "BitwiseAnd", "BitwiseNot", "BitwiseOr", "BitwiseXor",
        "CenterCropPad", "Col2Im", "GroupNormalization", "LpPool", "Mish",
        "OptionalGetElement", "OptionalHasElement", "Pad",
        "ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp",
        "ReduceMax", "ReduceMean", "ReduceMin", "ReduceProd", "ReduceSumSquare",
        "Resize", "ScatterElements", "ScatterND", "Split",
    },
    19: {
        "AveragePool", "Cast", "CastLike", "Constant", "DeformConv",
        "DequantizeLinear", "Equal", "Identity", "If", "Loop", "Pad",
        "QuantizeLinear", "Reshape", "Resize", "Scan", "Shape", "Size",
    },
    20: {
        "AffineGrid", "ConstantOfShape", "DFT", "Gelu", "GridSample",
        "ImageDecoder", "IsInf", "IsNaN", "ReduceMax", "ReduceMin",
        "RegexFullMatch", "StringConcat", "StringSplit",
    },
    21: {
        "Cast", "CastLike", "Constant", "ConstantOfShape", "DequantizeLinear",
        "Flatten", "GroupNormalization", "Identity", "If", "Loop", "Pad",
        "QLinearMatMul", "QuantizeLinear", "Reshape", "Scan", "Shape", "Size",
        "Squeeze", "Transpose", "Unsqueeze",
    },
    22: {
        "Acos", "Acosh", "Asin", "Asinh", "Atan", "Atanh", "AveragePool",
        "Bernoulli", "Conv", "ConvTranspose", "Cos", "Cosh", "DeformConv",
        "Det", "Dropout", "Elu", "EyeLike", "GRU", "GlobalAveragePool",
        "GlobalLpPool", "GlobalMaxPool", "GridSample", "HardSigmoid",
        "HardSwish", "InstanceNormalization", "LSTM", "LpNormalization",
        "LpPool", "MaxPool", "MaxRoiPool", "MaxUnpool", "Mish", "Multinomial",
        "NegativeLogLikelihoodLoss", "RNN", "RandomNormal", "RandomNormalLike",
        "RandomUniform", "RandomUniformLike", "RoiAlign", "Round", "Selu",
        "Sin", "Sinh", "Softplus", "Softsign", "Tan", "ThresholdedRelu",
    },
    23: {
        "Attention", "Cast", "CastLike", "Constant", "ConstantOfShape",
        "DequantizeLinear", "Flatten", "Identity", "If", "Loop", "Pad",
        "QuantizeLinear", "RMSNormalization", "Reshape", "RotaryEmbedding",
        "Scan", "Shape", "Size", "Squeeze", "Transpose", "Unsqueeze",
    },
    24: {
        "Attention", "Cast", "CastLike", "Constant", "ConstantOfShape",
        "DequantizeLinear", "Flatten", "Identity", "If", "Loop", "MaxPool",
        "Pad", "QuantizeLinear", "Reshape", "Scan", "ScatterElements", "Shape",
        "Size", "SplitToSequence", "Squeeze", "Swish", "TensorScatter", "TopK",
        "Transpose", "Unsqueeze",
    },
    25: {
        "Attention", "Cast", "Constant", "ConstantOfShape", "DequantizeLinear",
        "Flatten", "Identity", "If", "Loop", "Pad", "QuantizeLinear",
        "Reshape", "Scan", "Shape", "Size", "Squeeze", "Transpose", "Unsqueeze",
    },
    26: {"BitCast", "CastLike", "CumProd", "Shape", "Size"},
    27: {"CausalConvWithState", "LinearAttention", "Range"},
    28: {
        "BitShift", "Cast", "Celu", "Compress", "DepthToSpace",
        "DequantizeLinear", "Einsum", "Mod", "OneHot", "Optional",
        "OptionalGetElement", "OptionalHasElement", "QuantizeLinear",
        "ReduceLogSum", "ReduceLogSumExp", "ReverseSequence",
        "SpaceToDepth", "SwiGLU", "Unique",
    },
}


def _declare_verified_versions():
    for version, op_types in _VERIFIED_VERSION_OVERLAYS.items():
        for op_type in op_types:
            try:
                declare_factory_versions(op_type, (version,))
            except KeyError:
                declare_factory_versions(op_type.upper(), (version,))

    declare_factory_versions("Softmax", (11,))

    default_key = ("", "Binarizer")
    from .registry import OP_FACTORY_REGISTRY, OP_FACTORY_VERSION_SUPPORT
    if default_key in OP_FACTORY_REGISTRY:
        factory = OP_FACTORY_REGISTRY.pop(default_key)
        OP_FACTORY_VERSION_SUPPORT.pop(default_key)
        OP_FACTORY_REGISTRY[("ai.onnx.ml", "Binarizer")] = factory
        OP_FACTORY_VERSION_SUPPORT[("ai.onnx.ml", "Binarizer")] = frozenset({1})


_declare_verified_versions()


def ONNXImport(file_path, strict=False, optimize=False):
    onnx_graph_list = []
    generic_nodes = []
    if isinstance(file_path, onnx.ModelProto):
        onnx_model = file_path
        resolved_model_path = ""
        base_dir = ""
    else:
        resolved_model_path = str(Path(file_path).expanduser().resolve())
        base_dir = str(Path(resolved_model_path).parent)
        print(f"   [ONNXImport] Loading model from {file_path}...")
        try:
            onnx_model = load_model(resolved_model_path, load_external_data=False)
        except Exception as e:
            raise RuntimeError(f"Failed to load ONNX model structure {resolved_model_path}: {e}") from e

    import_context = ImportContext(
        dtype_map={}, strict=strict, generic_nodes=generic_nodes, model_path=resolved_model_path
    )

    import_context.opset_versions = {
        canonical_domain(item.domain): int(item.version) for item in onnx_model.opset_import
    }

    print("   [ONNXImport] Optimizing: Running shape inference ONCE...")
    try:
        inferred_model = shape_inference.infer_shapes(onnx_model)
    except Exception as e:
        print(f" Warning: Shape inference failed ({e}). Falling back to raw model.")
        inferred_model = onnx_model

    print("   [ONNXImport] Optimizing: Building Tensor DType Map...")
    dtype_map = {}
    graph = inferred_model.graph

    for t in graph.initializer:
        if t.data_type:
            dtype_map[t.name] = t.data_type
    for seq in (graph.input, graph.output, graph.value_info):
        for t in seq:
            if t.type.HasField("tensor_type") and t.type.tensor_type.elem_type:
                dtype_map[t.name] = t.type.tensor_type.elem_type

    import_context.dtype_map = dtype_map

    print("   [ONNXImport] Parsing Initializers...")
    graph_input_names = {value.name for value in onnx_model.graph.input}
    for init in onnx_model.graph.initializer:
        try:
            raw_val = numpy_helper.to_array(init, base_dir=base_dir)
            dtype = onnx_dtype_mapping.get(init.data_type, "float32")
            val = nn.normalize_onnx_array_to_storage(raw_val, dtype)
            const_op = nn.Operators.Constant([], [init.name], value=val, dtype=dtype, version="17")
            const_op.is_initializer = True
            const_op.is_overridable_initializer = init.name in graph_input_names
            onnx_graph_list.append(const_op)
        except Exception as e:
            message = (
                f"Failed to convert initializer {init.name!r} from model "
                f"{resolved_model_path}: {type(e).__name__}: {e}"
            )
            if strict:
                raise RuntimeError(message) from e
            generic_op = GenericNode(
                op_type="Initializer",
                inputs=[],
                outputs=[init.name],
                name=f"initializer_{init.name}",
                error=message,
                domain="initializer",
                opset=None,
                diagnostic_kind="initializer",
            )
            onnx_graph_list.append(generic_op)
            generic_nodes.append(generic_op)
            print(f" Warning: {message}")

    total_nodes = len(onnx_model.graph.node)
    print(f"   [ONNXImport] Parsing {total_nodes} Nodes...")

    for i, node in enumerate(onnx_model.graph.node):
        if i > 0 and i % 1000 == 0:
            print(f"      -> Processed {i}/{total_nodes} nodes...")

        try:
            domain = canonical_domain(node.domain)
            opset = import_context.get_opset(domain)
            factory, rejection = lookup_factory(domain, node.op_type, opset)
            if factory is None:
                shown_domain = domain or "ai.onnx"
                raise NotImplementedError(
                    f"{shown_domain}:{node.op_type} opset={opset}: {rejection}"
                )

            onnx_graph_list.append(factory(node, import_context))
        except Exception as e:
            error_msg = f"{type(e).__name__}: {e}"
            if strict:
                raise RuntimeError(
                    f"Failed to import node #{i} ({node.op_type}, name={node.name or '<unnamed>'}, "
                    f"domain={node.domain or 'ai.onnx'}, "
                    f"opset={import_context.opset_versions.get(canonical_domain(node.domain), '<missing>')})"
                ) from e

            attrs = {}
            for attr in node.attribute:
                try:
                    if attr.type == onnx.AttributeProto.FLOAT: val = attr.f
                    elif attr.type == onnx.AttributeProto.INT: val = attr.i
                    elif attr.type == onnx.AttributeProto.STRING: val = attr.s.decode("utf-8", errors="ignore")
                    elif attr.type == onnx.AttributeProto.INTS: val = list(attr.ints)
                    elif attr.type == onnx.AttributeProto.FLOATS: val = list(attr.floats)
                    elif attr.type == onnx.AttributeProto.TENSOR: val = "<Tensor>"
                    elif attr.type == onnx.AttributeProto.GRAPH: val = "<Graph>"
                    else: val = f"<Type {attr.type}>"
                    attrs[attr.name] = val
                except Exception:
                    attrs[attr.name] = "?"

            generic_op = GenericNode(
                op_type=node.op_type,
                inputs=node.input,
                outputs=node.output,
                name=node.name,
                attributes=attrs,
                error=error_msg,
                domain=node.domain,
                opset=import_context.opset_versions.get(canonical_domain(node.domain)),
            )
            onnx_graph_list.append(generic_op)
            generic_nodes.append(generic_op)
            print(
                f" Warning: Node #{i} ({node.op_type}, name={node.name or '<unnamed>'}) "
                f"was downgraded to GenericNode: {error_msg}"
            )

    if generic_nodes:
        print(
            f"   [ONNXImport] Warning: {len(generic_nodes)} node(s) were imported as GenericNode. "
            "Use strict=True to fail on unsupported or invalid nodes."
        )
    if optimize:
        from nn.optimizer import optimize_ops_ir

        in_names = [inp.name for inp in onnx_model.graph.input if inp.name]
        out_names = [out.name for out in onnx_model.graph.output if out.name]
        onnx_graph_list = optimize_ops_ir(onnx_graph_list, in_names, out_names, prune_dead_ops=True)
    return onnx_graph_list
