import onnx
import numpy as np
from onnx import numpy_helper

import nn.Operators
from nn import onnx_dtype_mapping

from .registry import register_factory


@register_factory("Multinomial")
def _factory_093_multinomial(node, import_context):
    dtype_attr, sample_size, seed = onnx.TensorProto.INT32, 1, None
    for attr in node.attribute:
        if attr.name == "dtype": dtype_attr = attr.i
        elif attr.name == "sample_size": sample_size = attr.i
        elif attr.name == "seed": seed = attr.f
    return nn.Operators.Multinomial(node.input, node.output, dtype=dtype_attr, sample_size=sample_size, seed=seed, version="17")


@register_factory("NegativeLogLikelihoodLoss")
def _factory_094_negativeloglikelihoodloss(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    reduction, ignore_index = "mean", None
    for attr in node.attribute:
        if attr.name == "reduction": reduction = attr.s.decode("utf-8")
        elif attr.name == "ignore_index": ignore_index = attr.i
    elem_type = get_dtype(node.output[0])
    return nn.Operators.NegativeLogLikelihoodLoss(node.input, node.output, reduction=reduction, ignore_index=ignore_index, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("SoftmaxCrossEntropyLoss")
def _factory_095_softmaxcrossentropyloss(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    reduction, ignore_index = "mean", None
    for attr in node.attribute:
        if attr.name == "reduction": reduction = attr.s.decode("utf-8")
        elif attr.name == "ignore_index": ignore_index = attr.i
    elem_type = get_dtype(node.output[0])
    return nn.Operators.SoftmaxCrossEntropyLoss(node.input, node.output, reduction=reduction, ignore_index=ignore_index, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("MelWeightMatrix")
def _factory_096_melweightmatrix(node, import_context):
    output_datatype = onnx.TensorProto.FLOAT
    for attr in node.attribute:
        if attr.name == "output_datatype": output_datatype = attr.i
    return nn.Operators.MelWeightMatrix(node.input, node.output, output_datatype=output_datatype, version="17")


@register_factory("DFT")
def _factory_097_dft(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    axis, inverse, onesided = 1, 0, 0
    for attr in node.attribute:
        if attr.name == "axis": axis = attr.i
        elif attr.name == "inverse": inverse = attr.i
        elif attr.name == "onesided": onesided = attr.i
    elem_type = get_dtype(node.output[0])
    return nn.Operators.DFT(node.input, node.output, axis=axis, inverse=inverse, onesided=onesided, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("STFT")
def _factory_098_stft(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    onesided = 1
    for attr in node.attribute:
        if attr.name == "onesided": onesided = attr.i
    elem_type = get_dtype(node.output[0])
    return nn.Operators.STFT(node.input, node.output, onesided=onesided, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("Unique")
def _factory_099_unique(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    axis, sorted_ = None, 1
    for attr in node.attribute:
        if attr.name == "axis": axis = attr.i
        elif attr.name == "sorted": sorted_ = attr.i
    elem_type = get_dtype(node.output[0])
    return nn.Operators.Unique(node.input, node.output, axis=axis, sorted=sorted_, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("Einsum")
def _factory_100_einsum(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    equation = ""
    for attr in node.attribute:
        if attr.name == "equation": equation = attr.s.decode('utf-8')
    elem_type = get_dtype(node.output[0])
    return nn.Operators.Einsum(node.input, node.output, equation=equation, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("Upsample")
def _factory_101_upsample(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    mode = "nearest"
    for attr in node.attribute:
        if attr.name == "mode": mode = attr.s.decode('utf-8')
    elem_type = get_dtype(node.output[0])
    return nn.Operators.Resize(node.input, node.output, mode=mode, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("Elu")
def _factory_102_elu(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    alpha = 1.0
    for attr in node.attribute:
        if attr.name == "alpha": alpha = attr.f
    elem_type = get_dtype(node.output[0])
    return nn.Operators.Elu(node.input, node.output, alpha=alpha, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("Selu")
def _factory_103_selu(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    alpha, gamma = 1.67326319217681884765625, 1.05070102214813232421875
    for attr in node.attribute:
        if attr.name == "alpha": alpha = attr.f
        elif attr.name == "gamma": gamma = attr.f
    elem_type = get_dtype(node.output[0])
    return nn.Operators.Selu(node.input, node.output, alpha=alpha, gamma=gamma, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("LeakyRelu")
def _factory_104_leakyrelu(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    alpha = 0.01
    for attr in node.attribute:
        if attr.name == "alpha": alpha = attr.f
    elem_type = get_dtype(node.output[0])
    return nn.Operators.LeakyRelu(node.input, node.output, alpha=alpha, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("ThresholdedRelu")
def _factory_105_thresholdedrelu(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    alpha = 1.0
    for attr in node.attribute:
        if attr.name == "alpha": alpha = attr.f
    elem_type = get_dtype(node.output[0])
    return nn.Operators.ThresholdedRelu(node.input, node.output, alpha=alpha, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("HardSigmoid")
def _factory_106_hardsigmoid(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    alpha, beta = 0.2, 0.5
    for attr in node.attribute:
        if attr.name == "alpha": alpha = attr.f
        elif attr.name == "beta": beta = attr.f
    elem_type = get_dtype(node.output[0])
    return nn.Operators.HardSigmoid(node.input, node.output, alpha=alpha, beta=beta, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("Celu")
def _factory_107_celu(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    alpha = 1.0
    for attr in node.attribute:
        if attr.name == "alpha": alpha = attr.f
    elem_type = get_dtype(node.output[0])
    return nn.Operators.Celu(node.input, node.output, alpha=alpha, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("Shrink")
def _factory_108_shrink(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    bias, lambd = 0.0, 0.5
    for attr in node.attribute:
        if attr.name == "bias": bias = attr.f
        elif attr.name == "lambd": lambd = attr.f
    elem_type = get_dtype(node.output[0])
    return nn.Operators.Shrink(node.input, node.output, bias=bias, lambd=lambd, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("BitwiseAnd")
@register_factory("BitwiseOr")
@register_factory("BitwiseXor")
@register_factory("BitwiseNot")
def _factory_109_bitwiseand_bitwiseor_bitwisexor(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    elem_type = get_dtype(node.output[0])
    cls_map = {"BitwiseAnd": nn.Operators.BitwiseAnd, "BitwiseOr": nn.Operators.BitwiseOr, "BitwiseXor": nn.Operators.BitwiseXor, "BitwiseNot": nn.Operators.BitwiseNot}
    return cls_map[node.op_type](node.input, node.output, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("BitShift")
def _factory_110_bitshift(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    direction = "LEFT"
    for attr in node.attribute:
        if attr.name == "direction": direction = attr.s.decode('utf-8')
    elem_type = get_dtype(node.output[0])
    return nn.Operators.BitShift(node.input, node.output, direction=direction, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("AveragePool")
def _factory_111_averagepool(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    kernel_shape, pads, strides, dilations, count_include_pad, ceil_mode, auto_pad = [1,1], [0]*4, [1,1], [1,1], 0, 0, "NOTSET"
    for attr in node.attribute:
        if attr.name == "kernel_shape": kernel_shape = attr.ints
        elif attr.name == "pads": pads = attr.ints
        elif attr.name == "strides": strides = attr.ints
        elif attr.name == "dilations": dilations = attr.ints
        elif attr.name == "count_include_pad": count_include_pad = attr.i
        elif attr.name == "ceil_mode": ceil_mode = attr.i
        elif attr.name == "auto_pad": auto_pad = attr.s.decode("utf-8")
    elem_type = get_dtype(node.output[0])
    return nn.Operators.AveragePool(node.input, node.output, kernel_shape=kernel_shape, pads=pads, strides=strides, dilations=dilations, count_include_pad=count_include_pad, ceil_mode=ceil_mode, auto_pad=auto_pad, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("LpPool")
def _factory_112_lppool(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    kernel_shape, pads, strides, dilations, p, ceil_mode, auto_pad = [1,1], [0]*4, [1,1], [1,1], 2, 0, "NOTSET"
    for attr in node.attribute:
        if attr.name == "kernel_shape": kernel_shape = attr.ints
        elif attr.name == "pads": pads = attr.ints
        elif attr.name == "strides": strides = attr.ints
        elif attr.name == "dilations": dilations = attr.ints
        elif attr.name == "p": p = attr.i
        elif attr.name == "ceil_mode": ceil_mode = attr.i
        elif attr.name == "auto_pad": auto_pad = attr.s.decode("utf-8")
    elem_type = get_dtype(node.output[0])
    return nn.Operators.LpPool(node.input, node.output, kernel_shape=kernel_shape, pads=pads, strides=strides, dilations=dilations, p=p, ceil_mode=ceil_mode, auto_pad=auto_pad, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("GlobalAveragePool")
def _factory_113_globalaveragepool(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    elem_type = get_dtype(node.output[0])
    return nn.Operators.GlobalAveragePool(node.input, node.output, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("GlobalMaxPool")
def _factory_114_globalmaxpool(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    elem_type = get_dtype(node.output[0])
    return nn.Operators.GlobalMaxPool(node.input, node.output, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("GlobalLpPool")
def _factory_115_globallppool(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    p = 2
    for attr in node.attribute:
        if attr.name == "p": p = attr.i
    elem_type = get_dtype(node.output[0])
    return nn.Operators.GlobalLpPool(node.input, node.output, p=p, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("Mean")
def _factory_116_mean(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    elem_type = get_dtype(node.output[0])
    return nn.Operators.Mean(node.input, node.output, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("Size")
def _factory_117_size(node, import_context):
    return nn.Operators.Size(node.input, node.output, dtype="int64", version="17")


@register_factory("IsInf")
def _factory_118_isinf(node, import_context):
    detect_neg, detect_pos = 1, 1
    for attr in node.attribute:
        if attr.name == "detect_negative": detect_neg = attr.i
        elif attr.name == "detect_positive": detect_pos = attr.i
    return nn.Operators.IsInf(node.input, node.output, detect_negative=detect_neg, detect_positive=detect_pos, version="17")


@register_factory("OneHot")
def _factory_119_onehot(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    axis = -1
    for attr in node.attribute:
        if attr.name == "axis": axis = attr.i
    elem_type = get_dtype(node.input[2])
    return nn.Operators.OneHot(node.input, node.output, axis=axis, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("Tril")
def _factory_120_tril(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    elem_type = get_dtype(node.output[0])
    return nn.Operators.Tril(node.input, node.output, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("Triu")
def _factory_121_triu(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    elem_type = get_dtype(node.output[0])
    return nn.Operators.Triu(node.input, node.output, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("Trilu")
def _factory_122_trilu(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    upper = 1
    for attr in node.attribute:
        if attr.name == "upper": upper = attr.i
    elem_type = get_dtype(node.output[0])
    return nn.Operators.Trilu(node.input, node.output, upper=upper, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("BatchNormalization")
def _factory_123_batchnormalization(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    epsilon, momentum, training_mode = 1e-5, 0.9, 0
    for attr in node.attribute:
        if attr.name == "epsilon": epsilon = attr.f
        elif attr.name == "momentum": momentum = attr.f
        elif attr.name == "training_mode": training_mode = attr.i
    elem_type = get_dtype(node.output[0])
    return nn.Operators.BatchNormalization(node.input, node.output, epsilon=epsilon, momentum=momentum, training_mode=training_mode, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("InstanceNormalization")
def _factory_124_instancenormalization(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    epsilon = 1e-5
    for attr in node.attribute:
        if attr.name == "epsilon": epsilon = attr.f
    elem_type = get_dtype(node.output[0])
    return nn.Operators.InstanceNormalization(node.input, node.output, epsilon=epsilon, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("LayerNormalization")
def _factory_125_layernormalization(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    epsilon, axis, stash_type = 1e-5, -1, 1
    for attr in node.attribute:
        if attr.name == "epsilon": epsilon = attr.f
        elif attr.name == "axis": axis = attr.i
        elif attr.name == "stash_type": stash_type = attr.i
    elem_type = get_dtype(node.output[0])
    return nn.Operators.LayerNormalization(node.input, node.output, axis=axis, epsilon=epsilon, stash_type=stash_type, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("RMSNormalization")
def _factory_126_rmsnormalization(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    epsilon, axis, stash_type = 1e-5, -1, 1
    for attr in node.attribute:
        if attr.name == "epsilon": epsilon = attr.f
        elif attr.name == "axis": axis = attr.i
        elif attr.name == "stash_type": stash_type = attr.i
    elem_type = get_dtype(node.output[0])
    return nn.Operators.RMSNormalization(node.input, node.output, axis=axis, epsilon=epsilon, stash_type=stash_type, dtype=onnx_dtype_mapping[elem_type], version="23")


@register_factory("HannWindow")
@register_factory("HammingWindow")
@register_factory("BlackmanWindow")
def _factory_127_hannwindow_hammingwindow_blackmanwindow(node, import_context):
    periodic, output_datatype = 1, 1
    for attr in node.attribute:
        if attr.name == "periodic": periodic = attr.i
        elif attr.name == "output_datatype": output_datatype = attr.i
    cls_map = {"HannWindow": nn.Operators.HannWindow, "HammingWindow": nn.Operators.HammingWindow, "BlackmanWindow": nn.Operators.BlackmanWindow}
    return cls_map[node.op_type](node.input, node.output, periodic=periodic, output_datatype=output_datatype, version="17")


@register_factory("RandomNormal")
def _factory_127_randomnormal(node, import_context):
    mean, scale, seed, dtype, shape = 0.0, 1.0, 0.0, 1, []
    for attr in node.attribute:
        if attr.name == "mean": mean = attr.f
        elif attr.name == "scale": scale = attr.f
        elif attr.name == "seed": seed = attr.f
        elif attr.name == "dtype": dtype = attr.i
        elif attr.name == "shape": shape = attr.ints
    return nn.Operators.RandomNormal(node.input, node.output, mean=mean, scale=scale, seed=seed, dtype=dtype, shape=shape, version="17")


@register_factory("RandomNormalLike")
def _factory_128_randomnormallike(node, import_context):
    mean, scale, seed, dtype = 0.0, 1.0, 0.0, None
    for attr in node.attribute:
        if attr.name == "mean": mean = attr.f
        elif attr.name == "scale": scale = attr.f
        elif attr.name == "seed": seed = attr.f
        elif attr.name == "dtype": dtype = attr.i
    return nn.Operators.RandomNormalLike(node.input, node.output, mean=mean, scale=scale, seed=seed, dtype=dtype, version="17")


@register_factory("Bernoulli")
def _factory_129_bernoulli(node, import_context):
    seed, dtype = 0.0, None
    for attr in node.attribute:
        if attr.name == "seed": seed = attr.f
        elif attr.name == "dtype": dtype = attr.i
    return nn.Operators.Bernoulli(node.input, node.output, seed=seed, dtype=dtype, version="17")


@register_factory("Dropout")
def _factory_130_dropout(node, import_context):
    seed, ratio, training_mode = None, 0.5, 0
    for attr in node.attribute:
        if attr.name == "seed": seed = attr.i if attr.type == onnx.AttributeProto.INT else attr.f
        elif attr.name == "ratio": ratio = attr.f
        elif attr.name == "training_mode": training_mode = attr.i
    return nn.Operators.Dropout(node.input, node.output, seed=seed, ratio=ratio, training_mode=training_mode, version="17")


@register_factory("Hardmax")
def _factory_131_hardmax(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    axis = -1
    for attr in node.attribute:
        if attr.name == "axis": axis = attr.i
    elem_type = get_dtype(node.output[0])
    return nn.Operators.Hardmax(node.input, node.output, axis=axis, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("LogSoftmax")
def _factory_132_logsoftmax(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    axis = -1
    for attr in node.attribute:
        if attr.name == "axis": axis = attr.i
    elem_type = get_dtype(node.output[0])
    return nn.Operators.LogSoftmax(node.input, node.output, axis=axis, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("LpNormalization")
def _factory_133_lpnormalization(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    axis, p = -1, 2
    for attr in node.attribute:
        if attr.name == "axis": axis = attr.i
        elif attr.name == "p": p = attr.i
    elem_type = get_dtype(node.output[0])
    return nn.Operators.LpNormalization(node.input, node.output, axis=axis, p=p, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("DepthToSpace")
def _factory_134_depthtospace(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    blocksize, mode = 1, "DCR"
    for attr in node.attribute:
        if attr.name == "blocksize": blocksize = attr.i
        elif attr.name == "mode": mode = attr.s.decode('utf-8')
    elem_type = get_dtype(node.output[0])
    return nn.Operators.DepthToSpace(node.input, node.output, blocksize=blocksize, mode=mode, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("SpaceToDepth")
def _factory_135_spacetodepth(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    blocksize = None
    mode = "DCR"
    for attr in node.attribute:
        if attr.name == "blocksize":
            blocksize = attr.i
        elif attr.name == "mode":
            mode = attr.s.decode("utf-8") if isinstance(attr.s, bytes) else str(attr.s)
    if blocksize is None:
        raise ValueError("SpaceToDepth requires blocksize attribute")
    elem_type = get_dtype(node.output[0], get_dtype(node.input[0]))
    opset = import_context.get_opset(node.domain)
    version = "28" if (opset >= 28 or mode != "DCR") else "17"
    return (
        nn.Operators.SpaceToDepth(
            node.input,
            node.output,
            blocksize=blocksize,
            mode=mode,
            dtype=onnx_dtype_mapping[elem_type],
            version=version,
        )
    )


@register_factory("ReverseSequence")
def _factory_136_reversesequence(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    time_axis, batch_axis = 0, 1
    for attr in node.attribute:
        if attr.name == "time_axis": time_axis = attr.i
        elif attr.name == "batch_axis": batch_axis = attr.i
    elem_type = get_dtype(node.output[0])
    return nn.Operators.ReverseSequence(node.input, node.output, time_axis=time_axis, batch_axis=batch_axis, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("Compress")
def _factory_137_compress(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    axis = None
    for attr in node.attribute:
        if attr.name == "axis": axis = attr.i
    elem_type = get_dtype(node.output[0])
    return nn.Operators.Compress(node.input, node.output, axis=axis, dtype=onnx_dtype_mapping[elem_type], version="17")


@register_factory("ScatterElements")
@register_factory("Scatter")
def _factory_138_scatterelements_scatter(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    axis, reduction = 0, "none"
    for attr in node.attribute:
        if attr.name == "axis": axis = attr.i
        elif attr.name == "reduction": reduction = attr.s.decode('utf-8')
    elem_type = get_dtype(node.output[0])
    opset = import_context.get_opset(node.domain)
    return nn.Operators.ScatterElements(node.input, node.output, axis=axis, reduction=reduction, dtype=onnx_dtype_mapping[elem_type], version=str(opset))


@register_factory("GroupNormalization")
def _factory_139_groupnormalization(node, import_context):
    get_dtype = lambda name, default=onnx.TensorProto.FLOAT: import_context.get_dtype(name, default)
    num_groups, epsilon, stash_type = 1, 1e-5, 1
    for attr in node.attribute:
        if attr.name == "num_groups": num_groups = attr.i
        elif attr.name == "epsilon": epsilon = attr.f
        elif attr.name == "stash_type": stash_type = attr.i
    elem_type = get_dtype(node.output[0])
    opset = import_context.get_opset("") or 21
    return nn.Operators.GroupNormalization(node.input, node.output, num_groups=num_groups, epsilon=epsilon, stash_type=stash_type, dtype=onnx_dtype_mapping[elem_type], version=str(opset))


@register_factory("StringNormalizer")
def _factory_140_stringnormalizer(node, import_context):
    case_change_action, is_case_sensitive, locale, stopwords = "NONE", 0, "", []
    for attr in node.attribute:
        if attr.name == "case_change_action": case_change_action = attr.s.decode("utf-8")
        elif attr.name == "is_case_sensitive": is_case_sensitive = attr.i
        elif attr.name == "locale": locale = attr.s.decode("utf-8")
        elif attr.name == "stopwords": stopwords = [item.decode("utf-8") for item in attr.strings]
    return (nn.Operators.StringNormalizer(
        node.input,
        node.output,
        case_change_action=case_change_action,
        is_case_sensitive=is_case_sensitive,
        locale=locale,
        stopwords=stopwords,
        version="17",
    ))
