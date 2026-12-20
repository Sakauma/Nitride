from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import os

import numpy as np

import nn
from nn import Tensor
from nn.cuda_backend import _args_use_supported_cuda_dtypes

from .cuda import compute_file_sha256
from .dtype import from_float32
from .runner_params import onnx_dtype_id_from_name


@dataclass(frozen=True)
class NpsForwardResult:
    output: object
    topk_indices: object | None = None
    op_version: str | int | None = None
    execution_path: str = "unknown"
    actual_backend: str = "unknown"
    artifact_kind: str = "unknown"
    artifact_path: str | None = None
    artifact_sha256: str | None = None
    called_symbols: tuple[str, ...] = ()

    def tested_artifact_dict(self) -> dict[str, object]:
        return {
            "artifact_kind": self.artifact_kind,
            "path": self.artifact_path,
            "sha256": self.artifact_sha256,
            "actual_backend": self.actual_backend,
            "execution_path": self.execution_path,
            "called_symbols": list(self.called_symbols),
        }


@dataclass(frozen=True)
class _NativeCallRecord:
    symbol: str
    artifact_kind: str
    artifact_path: str | None
    actual_backend: str


class _NativeExecutionTracker:
    def __init__(self) -> None:
        self.active = False
        self.calls: list[_NativeCallRecord] = []


def _is_compute_symbol(name: str) -> bool:
    return "_forward" in name


def _resolve_cdll_path(lib) -> str | None:
    if not isinstance(lib, ctypes.CDLL):
        return None
    raw = getattr(lib, "_name", None)
    if isinstance(raw, str) and raw and os.path.isfile(raw):
        return os.path.abspath(raw)
    return None


def _resolve_cuda_backend_mode(cuda_lib) -> str:
    if cuda_lib is None or not hasattr(cuda_lib, "cuda_backend_is_simulated"):
        return "unknown"
    try:
        return "cuda_simulated" if bool(cuda_lib.cuda_backend_is_simulated()) else "cuda_real"
    except Exception:
        return "unknown"


class _FnTraceProxy:
    def __init__(self, name: str, fn, real_lib, tracker: _NativeExecutionTracker) -> None:
        self._name = name
        self._fn = fn
        self._real_lib = real_lib
        self._tracker = tracker

    @property
    def argtypes(self):
        return getattr(self._fn, "argtypes", None)

    @argtypes.setter
    def argtypes(self, value) -> None:
        self._fn.argtypes = value

    @property
    def restype(self):
        return getattr(self._fn, "restype", None)

    @restype.setter
    def restype(self, value) -> None:
        self._fn.restype = value

    def _classify_call(self, args) -> _NativeCallRecord:
        real_lib = self._real_lib
        fn = self._fn
        if getattr(real_lib, "is_cuda_backend", False):
            if hasattr(fn, "_cuda_fn"):
                cpu_fn = getattr(fn, "_cpu_fn", None)
                ctensor_cls = getattr(fn, "_ctensor_cls", None)
                if (
                    self._name.endswith("_forward")
                    and cpu_fn is not None
                    and ctensor_cls is not None
                    and not _args_use_supported_cuda_dtypes(args, ctensor_cls)
                ):
                    cpu_path = _resolve_cdll_path(getattr(real_lib, "_cpu_lib", None))
                    if cpu_path:
                        return _NativeCallRecord(self._name, "cpu_c_backend", cpu_path, "cpu")
                    return _NativeCallRecord(self._name, "unknown", None, "unknown")
                cuda_lib = getattr(real_lib, "_cuda_lib", None)
                cuda_path = _resolve_cdll_path(cuda_lib)
                actual_backend = _resolve_cuda_backend_mode(cuda_lib)
                if cuda_path and actual_backend in {"cuda_real", "cuda_simulated"}:
                    return _NativeCallRecord(
                        self._name,
                        "deployment_cuda_runtime",
                        cuda_path,
                        actual_backend,
                    )
                return _NativeCallRecord(self._name, "unknown", None, "unknown")
            cpu_path = _resolve_cdll_path(getattr(real_lib, "_cpu_lib", None))
            if cpu_path:
                return _NativeCallRecord(self._name, "cpu_c_backend", cpu_path, "cpu")
            return _NativeCallRecord(self._name, "unknown", None, "unknown")

        cpu_path = _resolve_cdll_path(real_lib)
        if cpu_path:
            return _NativeCallRecord(self._name, "cpu_c_backend", cpu_path, "cpu")
        return _NativeCallRecord(self._name, "unknown", None, "unknown")

    def __call__(self, *args, **kwargs):
        record = self._classify_call(args)
        result = self._fn(*args, **kwargs)
        if self._tracker.active:
            self._tracker.calls.append(record)
        return result


class _LibTraceProxy:
    def __init__(self, real_lib, tracker: _NativeExecutionTracker) -> None:
        self._real_lib = real_lib
        self._tracker = tracker
        self._wrapped_fns: dict[str, _FnTraceProxy] = {}
        if getattr(real_lib, "is_cuda_backend", False):
            self.is_cuda_backend = True

    def __getattr__(self, name: str):
        if name in self._wrapped_fns:
            return self._wrapped_fns[name]
        attr = getattr(self._real_lib, name)
        if callable(attr) and _is_compute_symbol(name):
            proxy = _FnTraceProxy(name, attr, self._real_lib, self._tracker)
            self._wrapped_fns[name] = proxy
            return proxy
        return attr


@contextmanager
def _trace_native_calls():
    tracker = _NativeExecutionTracker()
    orig_init = nn.Ops.__init__

    def _traced_init(self, inputs, outputs):
        orig_init(self, inputs, outputs)
        if self.lib is not None and not isinstance(self.lib, _LibTraceProxy):
            self.lib = _LibTraceProxy(self.lib, tracker)

    nn.Ops.__init__ = _traced_init
    try:
        yield tracker
    finally:
        nn.Ops.__init__ = orig_init


def _invoke_traced_forward(op, tracker: _NativeExecutionTracker, call_fn):
    op_lib = getattr(op, "lib", None)
    if op_lib is not None and not isinstance(op_lib, _LibTraceProxy):
        op.lib = _LibTraceProxy(op_lib, tracker)
    tracker.active = True
    try:
        return call_fn()
    finally:
        tracker.active = False


def _summarize_execution(tracker: _NativeExecutionTracker) -> dict[str, object]:
    if not tracker.calls:
        return {
            "execution_path": "python_numpy",
            "actual_backend": "python_numpy",
            "artifact_kind": "python_numpy",
            "artifact_path": None,
            "artifact_sha256": None,
            "called_symbols": (),
        }

    called_symbols = tuple(sorted({call.symbol for call in tracker.calls}))
    kinds = {call.artifact_kind for call in tracker.calls}
    backends = {call.actual_backend for call in tracker.calls}
    paths = {call.artifact_path for call in tracker.calls}

    if "unknown" in kinds or "unknown" in backends or None in paths:
        return {
            "execution_path": "unknown",
            "actual_backend": "unknown",
            "artifact_kind": "unknown",
            "artifact_path": None,
            "artifact_sha256": None,
            "called_symbols": called_symbols,
        }

    if len(kinds) == 1 and len(backends) == 1 and len(paths) == 1:
        artifact_kind = next(iter(kinds))
        actual_backend = next(iter(backends))
        artifact_path = next(iter(paths))
        artifact_sha256 = compute_file_sha256(artifact_path)
        if not artifact_sha256:
            return {
                "execution_path": "unknown",
                "actual_backend": "unknown",
                "artifact_kind": "unknown",
                "artifact_path": None,
                "artifact_sha256": None,
                "called_symbols": called_symbols,
            }
        if artifact_kind == "cpu_c_backend" and actual_backend == "cpu":
            execution_path = "native_c"
        elif artifact_kind == "deployment_cuda_runtime" and actual_backend == "cuda_real":
            execution_path = "native_cuda_real"
        elif artifact_kind == "deployment_cuda_runtime" and actual_backend == "cuda_simulated":
            execution_path = "native_cuda_simulated"
        else:
            execution_path = "unknown"
        return {
            "execution_path": execution_path,
            "actual_backend": actual_backend,
            "artifact_kind": artifact_kind,
            "artifact_path": artifact_path,
            "artifact_sha256": artifact_sha256,
            "called_symbols": called_symbols,
        }

    return {
        "execution_path": "mixed",
        "actual_backend": "mixed",
        "artifact_kind": "mixed",
        "artifact_path": None,
        "artifact_sha256": None,
        "called_symbols": called_symbols,
    }


def _normalize_reduce_output(op_name: str, nps_out):

    if op_name.startswith("reduce_"):
        return np.asarray(nps_out).reshape(1,)
    return nps_out


def _operator_init_args(op_name: str, init_args: dict, out_dtype: str) -> tuple[dict, dict[str, int]]:
    op_init_args = dict(init_args)
    op_init_args.pop("sizes_value", None)
    op_init_args.pop("size_value", None)
    op_init_args.pop("k_value", None)
    op_init_args.pop("dft_length_value", None)
    op_init_args.pop("frame_step_value", None)
    op_init_args.pop("frame_length_value", None)
    op_init_args.pop("dft_variant", None)
    op_init_args.pop("stft_variant", None)
    op_init_args.pop("target_shape", None)
    op_init_args.pop("repeats_value", None)
    op_init_args.pop("pads_value", None)
    op_init_args.pop("constant_value", None)
    op_init_args.pop("starts_value", None)
    op_init_args.pop("ends_value", None)
    op_init_args.pop("axes_value", None)
    op_init_args.pop("steps_value", None)
    op_init_args.pop("condition_value", None)
    op_init_args.pop("write_indices_value", None)
    op_init_args.pop("position_ids_value", None)
    op_init_args.pop("image_shape_value", None)
    op_init_args.pop("block_shape_value", None)
    op_init_args.pop("window_size_value", None)
    op_init_args.pop("start_value", None)
    op_init_args.pop("limit_value", None)
    op_init_args.pop("delta_value", None)
    op_init_args.pop("depth_value", None)
    op_init_args.pop("values_value", None)
    op_init_args.pop("sequence_lens_value", None)
    op_init_args.pop("num_mel_bins_value", None)
    op_init_args.pop("sample_rate_value", None)
    op_init_args.pop("lower_edge_hertz_value", None)
    op_init_args.pop("upper_edge_hertz_value", None)
    op_init_args.pop("input_values", None)
    op_init_args.pop("scale_values", None)
    op_init_args.pop("zero_point_values", None)
    op_init_args.pop("dql_zero_reference_profile", None)
    controls = {
        "omit_zero_point": int(op_init_args.pop("omit_zero_point", 0)),
        "emit_log_prob": int(op_init_args.pop("emit_log_prob", 0)),
        "emit_stats": int(op_init_args.pop("emit_stats", 0)),
        "num_outputs": int(op_init_args.pop("num_outputs", len(init_args.get("split_value", [])) or 1)),
    }
    op_init_args.pop("ratio_value", None)
    op_init_args.pop("training_mode_value", None)
    op_init_args.pop("prob_values", None)
    op_init_args.pop("grid_variant", None)
    op_init_args.pop("roi_variant", None)
    op_init_args.pop("attention_mask_variant", None)
    op_init_args.pop("target_values", None)
    op_init_args.pop("weight_values", None)
    op_init_args.pop("score_values", None)
    op_init_args.pop("boxes_values", None)
    op_init_args.pop("scores_values", None)
    op_init_args.pop("max_output_value", None)
    op_init_args.pop("iou_threshold_value", None)
    op_init_args.pop("score_threshold_value", None)
    op_init_args.pop("split_value", None)
    op_init_args.pop("shape_value", None)
    fill_value = op_init_args.pop("fill_value", None)
    if op_name == "constant_of_shape" and fill_value is not None:
        op_init_args["value"] = from_float32(np.array([fill_value], dtype=np.float32), out_dtype)
    return op_init_args, controls


def run_nps_forward(op_cls, op_name: str, inputs_tensor: list, init_args: dict, out_dtype: str) -> NpsForwardResult:
    op_init_args, controls = _operator_init_args(op_name, init_args, out_dtype)
    valid_tensors = [tensor for tensor in inputs_tensor if tensor is not None]
    topk_indices = None

    with _trace_native_calls() as tracker:
        if op_name in {"random_uniform", "random_normal"}:
            op = op_cls(inputs=[], outputs=[], **op_init_args)
            nps_out = _invoke_traced_forward(op, tracker, lambda: op.forward()["tensor"].data)

        elif op_name in {"random_uniform_like", "random_normal_like"}:
            op = op_cls(inputs=[], outputs=[], **op_init_args)
            nps_out = _invoke_traced_forward(op, tracker, lambda: op.forward(valid_tensors[0])["tensor"].data)

        elif op_name == "dropout":
            op = op_cls(inputs=[], outputs=["y", "mask"], **op_init_args)
            nps_out = [
                tensor.data
                for tensor in _invoke_traced_forward(op, tracker, lambda: op.forward(*valid_tensors)["tensor"])
            ]

        elif op_name in {"conv2d", "conv_transpose", "gemm"}:
            op = op_cls(inputs=[], outputs=[], dtype=out_dtype, **op_init_args)
            nps_out = _invoke_traced_forward(
                op,
                tracker,
                lambda: op.forward(inputs_tensor[0], inputs_tensor[1], inputs_tensor[2])["tensor"].data,
            )

        elif op_name == "conv_integer":
            op = op_cls(inputs=[], outputs=[], **op_init_args)
            nps_out = _invoke_traced_forward(
                op,
                tracker,
                lambda: op.forward(inputs_tensor[0], inputs_tensor[1], inputs_tensor[2], inputs_tensor[3])["tensor"].data,
            )

        elif op_name in {"rnn", "gru", "lstm"}:
            outputs = ["y", "y_h", "y_c"] if op_name == "lstm" else ["y", "y_h"]
            op = op_cls(inputs=[], outputs=outputs, dtype=out_dtype, **op_init_args)
            nps_out = [
                tensor.data
                for tensor in _invoke_traced_forward(op, tracker, lambda: op.forward(*valid_tensors)["tensor"])
            ]

        elif op_name == "batch_normalization":
            outputs = ["y", "running_mean", "running_var"] if int(op_init_args.get("training_mode", 0)) else ["y"]
            op = op_cls(inputs=[], outputs=outputs, dtype=out_dtype, **op_init_args)
            out = _invoke_traced_forward(op, tracker, lambda: op.forward(*valid_tensors)["tensor"])
            nps_out = [tensor.data for tensor in out] if len(outputs) > 1 else out.data

        elif op_name == "layer_normalization":
            outputs = ["y", "mean", "inv_std"] if controls["emit_stats"] else ["y"]
            op = op_cls(inputs=[], outputs=outputs, dtype=out_dtype, **op_init_args)
            out = _invoke_traced_forward(op, tracker, lambda: op.forward(*valid_tensors)["tensor"])
            nps_out = [tensor.data for tensor in out] if controls["emit_stats"] else out.data

        elif op_name in {"hann_window", "hamming_window", "blackman_window"}:
            op = op_cls(inputs=[], outputs=[], output_datatype=onnx_dtype_id_from_name(out_dtype), **op_init_args)
            nps_out = _invoke_traced_forward(op, tracker, lambda: op.forward(valid_tensors[0])["tensor"].data)

        elif op_name == "mel_weight_matrix":
            op = op_cls(inputs=[], outputs=[], output_datatype=onnx_dtype_id_from_name(out_dtype), **op_init_args)
            nps_out = _invoke_traced_forward(op, tracker, lambda: op.forward(*valid_tensors)["tensor"].data)

        elif op_name in {"tril", "triu", "trilu"}:
            op = op_cls(inputs=[], outputs=[], dtype=out_dtype, **op_init_args)
            nps_out = _invoke_traced_forward(op, tracker, lambda: op.forward(*valid_tensors)["tensor"].data)

        elif op_name == "dynamic_quantize_linear":
            op = op_cls(inputs=[], outputs=["y", "y_scale", "y_zero_point"], **op_init_args)
            nps_out = [
                tensor.data
                for tensor in _invoke_traced_forward(op, tracker, lambda: op.forward(valid_tensors[0])["tensor"])
            ]

        elif op_name in {"quantize_linear", "dequantize_linear"} and controls["omit_zero_point"]:
            op = op_cls(inputs=[], outputs=[], dtype=out_dtype, **op_init_args)
            nps_out = _invoke_traced_forward(
                op,
                tracker,
                lambda: op.forward(inputs_tensor[0], inputs_tensor[1])["tensor"].data,
            )

        elif op_name == "split":
            outputs = [f"y{idx}" for idx in range(controls["num_outputs"])]
            op = op_cls(inputs=[], outputs=outputs, dtype=out_dtype, **op_init_args)
            nps_out = [
                tensor.data
                for tensor in _invoke_traced_forward(op, tracker, lambda: op.forward(*valid_tensors)["tensor"])
            ]

        elif op_name == "unique":
            op = op_cls(inputs=[], outputs=["y", "indices", "inverse", "counts"], dtype=out_dtype, **op_init_args)
            nps_out = [
                tensor.data
                for tensor in _invoke_traced_forward(op, tracker, lambda: op.forward(valid_tensors[0])["tensor"])
            ]

        elif op_name == "softmax_cross_entropy_loss":
            outputs = ["loss", "log_prob"] if controls["emit_log_prob"] else ["loss"]
            op = op_cls(inputs=[], outputs=outputs, dtype=out_dtype, **op_init_args)
            out = _invoke_traced_forward(op, tracker, lambda: op.forward(*valid_tensors)["tensor"])
            nps_out = [tensor.data for tensor in out] if controls["emit_log_prob"] else out.data

        elif op_name == "negative_log_likelihood_loss":
            op = op_cls(inputs=[], outputs=["loss"], dtype=out_dtype, **op_init_args)
            nps_out = _invoke_traced_forward(op, tracker, lambda: op.forward(*valid_tensors)["tensor"].data)

        elif op_name == "stft":
            op = op_cls(inputs=[], outputs=[], dtype=out_dtype, **op_init_args)
            nps_out = _invoke_traced_forward(
                op,
                tracker,
                lambda: op.forward(inputs_tensor[0], inputs_tensor[1], inputs_tensor[2], inputs_tensor[3])["tensor"].data,
            )

        elif op_name == "causal_conv_with_state":
            padded_inputs = list(inputs_tensor) + [None] * max(0, 4 - len(inputs_tensor))
            op = op_cls(inputs=[], outputs=["output", "present_state"], dtype=out_dtype, **op_init_args)
            nps_out = [
                tensor.data
                for tensor in _invoke_traced_forward(op, tracker, lambda: op.forward(*padded_inputs[:4])["tensor"])
            ]

        elif op_name == "linear_attention":
            padded_inputs = list(inputs_tensor) + [None] * max(0, 6 - len(inputs_tensor))
            op = op_cls(inputs=[], outputs=["output", "present_state"], dtype=out_dtype, **op_init_args)
            nps_out = [
                tensor.data
                for tensor in _invoke_traced_forward(op, tracker, lambda: op.forward(*padded_inputs[:6])["tensor"])
            ]

        else:
            if op_name == "cast_like":
                op = op_cls(inputs=[], outputs=[])
                nps_out = _invoke_traced_forward(
                    op,
                    tracker,
                    lambda: op.forward(valid_tensors[0], valid_tensors[1])["tensor"].data,
                )
            else:
                op = op_cls(inputs=[], outputs=[], dtype=out_dtype, **op_init_args)

                if op_name in {"cumsum", "cumprod"}:
                    axis_np = np.array([0], dtype=np.int64)
                    axis_tensor = Tensor(*axis_np.shape, dtype="int64", data=axis_np)
                    nps_out = _invoke_traced_forward(
                        op,
                        tracker,
                        lambda: op.forward(valid_tensors[0], axis_tensor)["tensor"].data,
                    )

                elif op_name == "resize":
                    nps_out = _invoke_traced_forward(
                        op,
                        tracker,
                        lambda: op.forward(
                            valid_tensors[0], valid_tensors[1], valid_tensors[2], valid_tensors[3]
                        )["tensor"].data,
                    )

                elif op_name == "topk":
                    topk_ret = _invoke_traced_forward(
                        op,
                        tracker,
                        lambda: op.forward(valid_tensors[0], valid_tensors[1])["tensor"],
                    )
                    nps_out = topk_ret[0].data
                    topk_indices = topk_ret[1].data

                else:
                    nps_out = _invoke_traced_forward(op, tracker, lambda: op.forward(*valid_tensors)["tensor"].data)

        exec_info = _summarize_execution(tracker)
        op_version = getattr(op, "version", init_args.get("version"))

    return NpsForwardResult(
        output=nps_out,
        topk_indices=topk_indices,
        op_version=op_version,
        execution_path=exec_info["execution_path"],
        actual_backend=exec_info["actual_backend"],
        artifact_kind=exec_info["artifact_kind"],
        artifact_path=exec_info["artifact_path"],
        artifact_sha256=exec_info["artifact_sha256"],
        called_symbols=exec_info["called_symbols"],
    )
