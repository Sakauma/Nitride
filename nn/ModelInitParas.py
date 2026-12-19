import numpy as np
from onnx import numpy_helper, shape_inference

import nn
from nn import Tensor, onnx_dtype_mapping
from nn.importer.model_loader import load_model


def _lookup_elem_type_in_graph(tensor_name, graph):
    for seq in (graph.input, graph.output, graph.value_info):
        for item in seq:
            if item.name == tensor_name and item.type.HasField("tensor_type"):
                elem = item.type.tensor_type.elem_type
                if elem:
                    return elem
    for init in graph.initializer:
        if init.name == tensor_name and init.data_type:
            return init.data_type
    return None


def get_tensor_dtype(tensor_name, model):
    elem = _lookup_elem_type_in_graph(tensor_name, model.graph)
    if elem:
        return elem
    try:
        inferred_model = shape_inference.infer_shapes(model)
        return _lookup_elem_type_in_graph(tensor_name, inferred_model.graph)
    except Exception:
        return None


def _make_sample_storage_array(dimensions, dtype):
    storage_np = nn.DTYPE_TO_NUMPY.get(dtype, np.float32)
    shape = tuple(dimensions)
    if dtype == "string":
        return np.full(shape, "sample", dtype=np.str_)
    if dtype == "bool":
        return np.random.randint(0, 2, size=shape).astype(np.bool_)
    if dtype == "bfloat16":
        vals = np.random.rand(*shape).astype(np.float32)
        return nn.normalize_onnx_array_to_storage(vals, "bfloat16")
    if dtype in {"float8_e4m3", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz", "float4_e2m1", "float8_e8m0"}:
        return np.zeros(shape, dtype=np.uint8)
    if dtype in {"float16", "float32", "float64"}:
        return np.random.rand(*shape).astype(storage_np)
    if dtype in {"complex64", "complex128"}:
        real = np.random.rand(*shape).astype(np.float32 if dtype == "complex64" else np.float64)
        imag = np.random.rand(*shape).astype(np.float32 if dtype == "complex64" else np.float64)
        return (real + 1j * imag).astype(storage_np)
    return np.random.randint(0, 2, size=shape).astype(storage_np)


def ONNXParasGen(file_path):
    inputs_list = []
    tensor_list = []

    model = load_model(file_path, load_external_data=True)
    try:
        inferred_graph = shape_inference.infer_shapes(model).graph
    except Exception:
        inferred_graph = model.graph

    graph = model.graph
    initializers = {init.name: init for init in graph.initializer}

    for item in graph.input:
        print("item: ", item.name)
        inputs_list.append(item.name)

        dimensions = [dim.dim_value for dim in item.type.tensor_type.shape.dim]
        dimensions = [d if (d is not None and d > 0) else 1 for d in dimensions]

        elem_type = _lookup_elem_type_in_graph(item.name, inferred_graph) or _lookup_elem_type_in_graph(item.name, graph)
        dtype = onnx_dtype_mapping.get(elem_type, "float32")

        if item.name in initializers:
            raw = numpy_helper.to_array(initializers[item.name])
            data = nn.normalize_onnx_array_to_storage(raw, dtype).copy()
            tensor_list.append(Tensor(*data.shape, dtype=dtype, data=data))
            continue

        data = _make_sample_storage_array(dimensions, dtype)
        tensor_list.append(Tensor(*dimensions, dtype=dtype, data=data))

    return inputs_list, tensor_list
