import onnx
import numpy as np
from onnx import numpy_helper

import nn.Operators
from nn import onnx_dtype_mapping

from .registry import register_factory


@register_factory("TfIdfVectorizer")
def _factory_141_tfidfvectorizer(node, import_context):
    attrs = {
        "mode": None,
        "ngram_counts": None,
        "ngram_indexes": None,
        "max_skip_count": None,
        "min_gram_length": None,
        "max_gram_length": None,
        "pool_int64s": [],
        "pool_strings": [],
        "weights": [],
    }
    for attr in node.attribute:
        if attr.name == "mode": attrs["mode"] = attr.s.decode("utf-8")
        elif attr.name == "ngram_counts": attrs["ngram_counts"] = list(attr.ints)
        elif attr.name == "ngram_indexes": attrs["ngram_indexes"] = list(attr.ints)
        elif attr.name == "max_skip_count": attrs["max_skip_count"] = attr.i
        elif attr.name == "min_gram_length": attrs["min_gram_length"] = attr.i
        elif attr.name == "max_gram_length": attrs["max_gram_length"] = attr.i
        elif attr.name == "pool_int64s": attrs["pool_int64s"] = list(attr.ints)
        elif attr.name == "pool_strings": attrs["pool_strings"] = [item.decode("utf-8") for item in attr.strings]
        elif attr.name == "weights": attrs["weights"] = list(attr.floats)
    required = ["mode", "ngram_counts", "ngram_indexes", "max_skip_count", "min_gram_length", "max_gram_length"]
    missing = [name for name in required if attrs[name] is None]
    if missing:
        raise ValueError(f"TfIdfVectorizer missing required attribute(s): {missing}")
    return (nn.Operators.TfIdfVectorizer(
        node.input,
        node.output,
        mode=attrs["mode"],
        ngram_counts=attrs["ngram_counts"],
        ngram_indexes=attrs["ngram_indexes"],
        max_skip_count=attrs["max_skip_count"],
        min_gram_length=attrs["min_gram_length"],
        max_gram_length=attrs["max_gram_length"],
        pool_int64s=attrs["pool_int64s"],
        pool_strings=attrs["pool_strings"],
        weights=attrs["weights"],
        version="17",
    ))


@register_factory("Binarizer")
def _factory_142_binarizer(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    threshold = 0.0
    for attr in node.attribute:
        if attr.name == "threshold": threshold = attr.f
    elem_type = get_dtype(node.output[0])
    return nn.Operators.Binarizer(node.input, node.output, threshold=threshold, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("DynamicQuantizeLinear")
def _factory_143_dynamicquantizelinear(node, import_context):
    return nn.Operators.DynamicQuantizeLinear(node.input, node.output, version="17")


@register_factory("AffineGrid")
def _factory_144_affinegrid(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    align_corners = 0
    for attr in node.attribute:
        if attr.name == "align_corners": align_corners = attr.i
    elem_type = get_dtype(node.output[0])
    return nn.Operators.AffineGrid(node.input, node.output, align_corners=align_corners, dtype=onnx_dtype_mapping[elem_type], version="20")


@register_factory("TensorScatter")
def _factory_145_tensorscatter(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    axis, mode = -2, "linear"
    for attr in node.attribute:
        if attr.name == "axis":
            axis = attr.i
        elif attr.name == "mode":
            mode = attr.s.decode("utf-8")
    elem_type = get_dtype(node.output[0])
    return (
        nn.Operators.TensorScatter(
            node.input,
            node.output,
            axis=axis,
            mode=mode,
            dtype=onnx_dtype_mapping[elem_type],
            version="24",
        )
    )


@register_factory("RegexFullMatch")
def _factory_146_regexfullmatch(node, import_context):
    pattern = None
    for attr in node.attribute:
        if attr.name == "pattern":
            pattern = attr.s.decode("utf-8")
    return nn.Operators.RegexFullMatch(node.input, node.output, pattern=pattern, version="20")


@register_factory("StringConcat")
def _factory_147_stringconcat(node, import_context):
    return nn.Operators.StringConcat(node.input, node.output, version="20")


@register_factory("StringSplit")
def _factory_148_stringsplit(node, import_context):
    delimiter, maxsplit = None, None
    for attr in node.attribute:
        if attr.name == "delimiter":
            delimiter = attr.s.decode("utf-8")
        elif attr.name == "maxsplit":
            maxsplit = attr.i
    return (
        nn.Operators.StringSplit(
            node.input,
            node.output,
            delimiter=delimiter,
            maxsplit=maxsplit,
            version="20",
        )
    )


@register_factory("ImageDecoder")
def _factory_149_imagedecoder(node, import_context):
    pixel_format = "RGB"
    for attr in node.attribute:
        if attr.name == "pixel_format":
            pixel_format = attr.s.decode("utf-8")
    return nn.Operators.ImageDecoder(node.input, node.output, pixel_format=pixel_format, version="20")


@register_factory("RotaryEmbedding")
def _factory_150_rotaryembedding(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    num_heads, rotary_embedding_dim, interleaved = 0, 0, 0
    for attr in node.attribute:
        if attr.name == "num_heads":
            num_heads = attr.i
        elif attr.name == "rotary_embedding_dim":
            rotary_embedding_dim = attr.i
        elif attr.name == "interleaved":
            interleaved = attr.i
    elem_type = get_dtype(node.output[0])
    return (
        nn.Operators.RotaryEmbedding(
            node.input,
            node.output,
            num_heads=num_heads,
            rotary_embedding_dim=rotary_embedding_dim,
            interleaved=interleaved,
            dtype=onnx_dtype_mapping[elem_type],
            version="23",
        )
    )


@register_factory("Attention")
def _factory_151_attention(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    attrs = {
        "q_num_heads": None,
        "kv_num_heads": None,
        "scale": None,
        "is_causal": 0,
        "softmax_precision": None,
        "softcap": None,
        "qk_matmul_output_mode": 0,
        "left_window_size": None,
        "right_window_size": None,
    }
    for attr in node.attribute:
        if attr.name in {"q_num_heads", "kv_num_heads", "is_causal", "softmax_precision", "qk_matmul_output_mode", "left_window_size", "right_window_size"}:
            attrs[attr.name] = attr.i
        elif attr.name in {"scale", "softcap"}:
            attrs[attr.name] = attr.f
    elem_type = get_dtype(node.output[0])
    opset = import_context.get_opset("") or 25
    return (
        nn.Operators.Attention(
            node.input,
            node.output,
            q_num_heads=attrs["q_num_heads"],
            kv_num_heads=attrs["kv_num_heads"],
            scale=attrs["scale"],
            is_causal=attrs["is_causal"],
            softmax_precision=attrs["softmax_precision"],
            softcap=attrs["softcap"],
            qk_matmul_output_mode=attrs["qk_matmul_output_mode"],
            left_window_size=attrs["left_window_size"],
            right_window_size=attrs["right_window_size"],
            dtype=onnx_dtype_mapping[elem_type],
            version=str(opset),
        )
    )


@register_factory("SwiGLU")
def _factory_152_swiglu(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    alpha = 1.0
    for attr in node.attribute:
        if attr.name == "alpha":
            alpha = attr.f
    elem_type = get_dtype(node.output[0], get_dtype(node.input[0]))
    return nn.Operators.SwiGLU(
        node.input,
        node.output,
        alpha=alpha,
        dtype=onnx_dtype_mapping[elem_type],
        version="28",
    )


@register_factory("CausalConvWithState")
def _factory_153_causalconvwithstate(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    activation = "none"
    for attr in node.attribute:
        if attr.name == "activation":
            activation = attr.s.decode("utf-8") if isinstance(attr.s, bytes) else str(attr.s)
    out_name = node.output[0] if node.output and node.output[0] else node.input[0]
    elem_type = get_dtype(out_name, get_dtype(node.input[0]))
    return nn.Operators.CausalConvWithState(
        node.input,
        node.output,
        activation=activation,
        dtype=onnx_dtype_mapping[elem_type],
        version="27",
    )


@register_factory("LinearAttention")
def _factory_154_linearattention(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    q_num_heads = None
    kv_num_heads = None
    scale = 0.0
    chunk_size = 64
    update_rule = "gated_delta"
    for attr in node.attribute:
        if attr.name == "q_num_heads":
            q_num_heads = attr.i
        elif attr.name == "kv_num_heads":
            kv_num_heads = attr.i
        elif attr.name == "scale":
            scale = attr.f
        elif attr.name == "chunk_size":
            chunk_size = attr.i
        elif attr.name == "update_rule":
            update_rule = attr.s.decode("utf-8") if isinstance(attr.s, bytes) else str(attr.s)
    out_name = node.output[0] if node.output and node.output[0] else node.input[0]
    elem_type = get_dtype(out_name, get_dtype(node.input[0]))
    out_dtype = onnx_dtype_mapping[elem_type]
    state_dtype = out_dtype
    if len(node.input) > 3 and node.input[3] and node.input[3] in import_context.dtype_map:
        state_dtype = onnx_dtype_mapping[import_context.dtype_map[node.input[3]]]
    elif len(node.output) > 1 and node.output[1] and node.output[1] in import_context.dtype_map:
        state_dtype = onnx_dtype_mapping[import_context.dtype_map[node.output[1]]]
    return nn.Operators.LinearAttention(
        node.input,
        node.output,
        q_num_heads=q_num_heads,
        kv_num_heads=kv_num_heads,
        scale=scale,
        chunk_size=chunk_size,
        update_rule=update_rule,
        dtype=out_dtype,
        state_dtype=state_dtype,
        version="27",
    )
