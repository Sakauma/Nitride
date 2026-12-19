import ctypes
from pathlib import Path
from typing import Callable
import numpy as np
import onnx
from onnx import numpy_helper

import nn
from nn import CTensor, DTYPE_TO_NUMPY, NUMPY_TO_DTYPE, Ops, Tensor, Tensor_, onnx_dtype_mapping


CUSTOM_OP_REGISTRY: dict[tuple[str, str], dict] = {}
_LOADED_CUSTOM_LIBS: dict[str, ctypes.CDLL] = {}


def _canonical_custom_domain(domain: str | None) -> str:
    return "" if domain in (None, "", "ai.onnx") else str(domain)


def _extract_node_attributes(node) -> dict:
    attrs = {}
    for attr in node.attribute:
        t = attr.type
        if t == onnx.AttributeProto.FLOAT:
            attrs[attr.name] = float(attr.f)
        elif t == onnx.AttributeProto.INT:
            attrs[attr.name] = int(attr.i)
        elif t == onnx.AttributeProto.STRING:
            attrs[attr.name] = attr.s.decode("utf-8", errors="replace")
        elif t == onnx.AttributeProto.INTS:
            attrs[attr.name] = [int(v) for v in attr.ints]
        elif t == onnx.AttributeProto.FLOATS:
            attrs[attr.name] = [float(v) for v in attr.floats]
        elif t == onnx.AttributeProto.STRINGS:
            attrs[attr.name] = [s.decode("utf-8", errors="replace") for s in attr.strings]
        elif t == onnx.AttributeProto.TENSOR:
            attrs[attr.name] = numpy_helper.to_array(attr.t)
    return attrs


def _load_custom_cdll(path_str: str) -> ctypes.CDLL:
    resolved = str(Path(path_str).expanduser().resolve())
    if resolved not in _LOADED_CUSTOM_LIBS:
        _LOADED_CUSTOM_LIBS[resolved] = ctypes.CDLL(resolved)
    return _LOADED_CUSTOM_LIBS[resolved]


class CustomOperator(Ops):
    is_custom_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        op_type: str,
        domain: str = "",
        attributes: dict | None = None,
        fn: Callable | None = None,
        pass_tensors: bool = False,
        shape_fn: Callable | None = None,
        output_dtypes: list[str] | tuple[str, ...] | None = None,
        c_library: str | None = None,
        c_symbol: str | None = None,
        cuda_library: str | None = None,
        cuda_symbol: str | None = None,
        attr_signature: list[tuple] | tuple[tuple, ...] | None = None,
        trt_plugin_library: str | None = None,
        trt_plugin_name: str | None = None,
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.op_type = op_type
        self.domain = _canonical_custom_domain(domain)
        self.attributes = dict(attributes or {})
        self.fn = fn
        self.pass_tensors = bool(pass_tensors)
        self.shape_fn = shape_fn
        self.output_dtypes = list(output_dtypes) if output_dtypes else None
        self.c_library = c_library
        self.c_symbol = c_symbol
        self.cuda_library = cuda_library
        self.cuda_symbol = cuda_symbol
        self.attr_signature = list(attr_signature) if attr_signature else []
        self.trt_plugin_library = trt_plugin_library
        self.trt_plugin_name = trt_plugin_name or op_type
        self.version = str(version)
        self.dtype = self.output_dtypes[0] if self.output_dtypes else "float32"

    def _infer_output_specs(self, input_tensors):
        in_shapes = [tuple(int(d) for d in t.size) if t is not None else None for t in input_tensors]
        first_valid = next((t for t in input_tensors if t is not None), None)
        default_dt = self.dtype or (first_valid.dtype if first_valid is not None else "float32")
        n_outs = max(1, len(self.outputs))

        if self.shape_fn is not None:
            raw_spec = self.shape_fn(*in_shapes, **self.attributes)
            if n_outs == 1 and isinstance(raw_spec, (tuple, list)) and (not raw_spec or isinstance(raw_spec[0], int)):
                shapes = [tuple(int(d) for d in raw_spec)]
            else:
                shapes = [tuple(int(d) for d in s) for s in raw_spec]
        else:
            base_shape = tuple(int(d) for d in first_valid.size) if first_valid is not None else ()
            shapes = [base_shape for _ in range(n_outs)]

        dtypes = []
        for i in range(n_outs):
            if self.output_dtypes and i < len(self.output_dtypes) and self.output_dtypes[i]:
                dtypes.append(self.output_dtypes[i])
            else:
                dtypes.append(default_dt)
        return shapes, dtypes

    def _marshal_c_attrs(self):
        c_args = []
        for spec in self.attr_signature:
            attr_name = spec[0]
            kind = spec[1]
            default_val = spec[2] if len(spec) >= 3 else 0
            val = self.attributes.get(attr_name, default_val)
            if kind in ("int", "c_int"):
                c_args.append(ctypes.c_int(int(val)))
            elif kind in ("int64", "c_int64"):
                c_args.append(ctypes.c_int64(int(val)))
            elif kind in ("float", "c_float"):
                c_args.append(ctypes.c_float(float(val)))
            elif kind in ("double", "c_double"):
                c_args.append(ctypes.c_double(float(val)))
            else:
                raise ValueError(f"Unsupported custom op C attribute kind {kind!r} for {attr_name!r}")
        return c_args

    def _execute_native_plugin(self, lib_path: str, sym_name: str, input_tensors):
        cdll = _load_custom_cdll(lib_path)
        func = getattr(cdll, sym_name)
        out_shapes, out_dtypes = self._infer_output_specs(input_tensors)
        c_call_args = []
        for t in input_tensors:
            if t is None:
                c_call_args.append(ctypes.POINTER(CTensor)())
            else:
                c_call_args.append(self._borrow_ctensor(t.data, t.dtype))
        out_tensors = []
        for shp, dt in zip(out_shapes, out_dtypes):
            out_arr, out_c = self._alloc_output_ctensor(shp, dt)
            c_call_args.append(out_c)
            out_tensors.append(Tensor(*shp, dtype=dt, data=out_arr))
        c_call_args.extend(self._marshal_c_attrs())
        func(*c_call_args)
        return out_tensors[0] if len(out_tensors) == 1 else tuple(out_tensors)

    def forward(self, *input_tensors):
        on_cuda = getattr(self.lib, "is_cuda_backend", False) or str(getattr(self, "device", "cpu")).startswith("cuda")
        if on_cuda and self.cuda_library and self.cuda_symbol:
            return self._execute_native_plugin(self.cuda_library, self.cuda_symbol, input_tensors)
        if self.c_library and self.c_symbol:
            return self._execute_native_plugin(self.c_library, self.c_symbol, input_tensors)
        if self.fn is None:
            raise RuntimeError(f"CustomOperator {self.domain}:{self.op_type} has neither callable fn nor C/CUDA library")

        if self.pass_tensors:
            raw_out = self.fn(*input_tensors, **self.attributes)
        else:
            arr_args = [None if t is None else t.data for t in input_tensors]
            raw_out = self.fn(*arr_args, **self.attributes)

        _, out_dtypes = self._infer_output_specs(input_tensors)
        if len(self.outputs) <= 1:
            if isinstance(raw_out, Tensor):
                return raw_out
            arr = np.ascontiguousarray(np.asarray(raw_out))
            dt = out_dtypes[0] if self.output_dtypes else NUMPY_TO_DTYPE.get(arr.dtype.type, "float32")
            arr = nn.normalize_onnx_array_to_storage(arr, dt)
            return Tensor(*arr.shape, dtype=dt, data=arr)

        if not isinstance(raw_out, (tuple, list)):
            raise TypeError(f"Multi-output custom operator {self.op_type!r} must return a tuple or list")
        results = []
        for idx, item in enumerate(raw_out):
            if isinstance(item, Tensor):
                results.append(item)
            else:
                arr = np.ascontiguousarray(np.asarray(item))
                dt = (
                    out_dtypes[idx]
                    if (self.output_dtypes and idx < len(self.output_dtypes))
                    else NUMPY_TO_DTYPE.get(arr.dtype.type, "float32")
                )
                arr = nn.normalize_onnx_array_to_storage(arr, dt)
                results.append(Tensor(*arr.shape, dtype=dt, data=arr))
        return tuple(results)

    def forward_(self, *input_metas):
        shapes, dtypes = self._infer_output_specs(input_metas)
        metas = [Tensor_(*shp, dtype=dt) for shp, dt in zip(shapes, dtypes)]
        return metas[0] if len(metas) == 1 else tuple(metas)


def register_custom_op(
    op_type: str,
    fn: Callable | None = None,
    *,
    domain: str = "orin.custom",
    versions: tuple[int, ...] | list[int] | None = None,
    pass_tensors: bool = False,
    shape_fn: Callable | None = None,
    output_dtypes: list[str] | tuple[str, ...] | None = None,
    c_library: str | None = None,
    c_symbol: str | None = None,
    cuda_library: str | None = None,
    cuda_symbol: str | None = None,
    attr_signature: list[tuple] | tuple[tuple, ...] | None = None,
    trt_plugin_library: str | None = None,
    trt_plugin_name: str | None = None,
):
    norm_domain = _canonical_custom_domain(domain)
    allowed_versions = frozenset(int(v) for v in versions) if versions is not None else None

    def _register(callable_fn: Callable | None):
        if callable_fn is None and not (c_library and c_symbol) and not (cuda_library and cuda_symbol):
            raise ValueError(
                f"register_custom_op({op_type!r}) requires a Python callable or c_library+c_symbol / cuda_library+cuda_symbol"
            )

        def _factory(node, ctx):
            attrs = _extract_node_attributes(node)
            out_dts = []
            for idx, out_name in enumerate(node.output):
                if output_dtypes and idx < len(output_dtypes) and output_dtypes[idx]:
                    out_dts.append(output_dtypes[idx])
                elif out_name and out_name in ctx.dtype_map:
                    out_dts.append(onnx_dtype_mapping.get(ctx.dtype_map[out_name], "float32"))
                elif node.input and node.input[0] in ctx.dtype_map:
                    out_dts.append(onnx_dtype_mapping.get(ctx.dtype_map[node.input[0]], "float32"))
                else:
                    out_dts.append("float32")
            op_inst = CustomOperator(
                list(node.input),
                list(node.output),
                op_type=node.op_type,
                domain=norm_domain,
                attributes=attrs,
                fn=callable_fn,
                pass_tensors=pass_tensors,
                shape_fn=shape_fn,
                output_dtypes=out_dts if (output_dtypes or any(o in ctx.dtype_map for o in node.output)) else None,
                c_library=c_library,
                c_symbol=c_symbol,
                cuda_library=cuda_library,
                cuda_symbol=cuda_symbol,
                attr_signature=attr_signature,
                trt_plugin_library=trt_plugin_library,
                trt_plugin_name=trt_plugin_name,
                version=str(ctx.opset_versions.get(norm_domain, 1)),
            )
            if node.name:
                op_inst.name = node.name
            return op_inst

        CUSTOM_OP_REGISTRY[(norm_domain, op_type)] = {
            "op_type": op_type,
            "domain": norm_domain,
            "versions": allowed_versions,
            "factory": _factory,
            "fn": callable_fn,
            "c_library": c_library,
            "c_symbol": c_symbol,
            "cuda_library": cuda_library,
            "cuda_symbol": cuda_symbol,
            "trt_plugin_library": trt_plugin_library,
            "trt_plugin_name": trt_plugin_name or op_type,
        }
        return callable_fn if callable_fn is not None else _factory

    if fn is not None or (c_library and c_symbol) or (cuda_library and cuda_symbol):
        return _register(fn)
    return _register


def unregister_custom_op(op_type: str, *, domain: str = "orin.custom") -> bool:
    key = (_canonical_custom_domain(domain), op_type)
    return CUSTOM_OP_REGISTRY.pop(key, None) is not None


def clear_custom_ops() -> None:
    CUSTOM_OP_REGISTRY.clear()


def list_custom_ops() -> list[dict]:
    return [
        {
            "domain": spec["domain"] or "ai.onnx",
            "op_type": spec["op_type"],
            "versions": sorted(spec["versions"]) if spec["versions"] is not None else "any",
            "has_python_fn": spec["fn"] is not None,
            "has_c_plugin": bool(spec["c_library"] and spec["c_symbol"]),
            "has_cuda_plugin": bool(spec["cuda_library"] and spec["cuda_symbol"]),
            "has_trt_plugin": bool(spec["trt_plugin_library"]),
        }
        for spec in CUSTOM_OP_REGISTRY.values()
    ]


def lookup_custom_op_factory(domain: str | None, op_type: str, opset: int):
    norm_domain = _canonical_custom_domain(domain)
    spec = CUSTOM_OP_REGISTRY.get((norm_domain, op_type))
    if spec is None:
        return None, None
    if spec["versions"] is not None and opset not in spec["versions"]:
        shown_dom = norm_domain or "ai.onnx"
        return None, f"custom operator {shown_dom}:{op_type} does not support opset {opset}; supported={sorted(spec['versions'])}"
    return spec["factory"], None
