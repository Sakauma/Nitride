import ctypes
import hashlib
from pathlib import Path
import struct
from typing import Callable, Iterable
import numpy as np

import nn
from nn import DTYPE_TO_NUMPY, Tensor


try:
    import tensorrt as _trt
except ImportError:
    _trt = None


def _load_cudart_for_calib():
    for name in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0", "/usr/local/cuda/lib64/libcudart.so"):
        try:
            lib = ctypes.CDLL(name)
            lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
            lib.cudaMalloc.restype = ctypes.c_int
            lib.cudaFree.argtypes = [ctypes.c_void_p]
            lib.cudaFree.restype = ctypes.c_int
            lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            lib.cudaMemcpy.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    return None


def float_scale_to_trt_hex(scale: float) -> str:
    val = float(max(scale, 1e-12))
    packed = struct.pack(">f", val)
    return packed.hex()


def trt_hex_to_float_scale(hex_token: str) -> float:
    token = hex_token.strip()
    raw = bytes.fromhex(token.zfill(8)[-8:])
    return float(struct.unpack(">f", raw)[0])


def serialize_trt_calibration_table(
    tensor_scales: dict[str, float],
    header: str = "TRT-8700-EntropyCalibration2",
) -> bytes:
    lines = [header]
    for name in sorted(tensor_scales.keys()):
        lines.append(f"{name}: {float_scale_to_trt_hex(tensor_scales[name])}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def parse_trt_calibration_table(raw_bytes: bytes) -> dict[str, float]:
    text = raw_bytes.decode("utf-8", errors="replace")
    scales: dict[str, float] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("TRT-") or ":" not in s:
            continue
        name, hex_part = s.split(":", 1)
        name = name.strip()
        hex_tok = hex_part.strip()
        if name and len(hex_tok) >= 1:
            try:
                scales[name] = trt_hex_to_float_scale(hex_tok)
            except ValueError:
                continue
    return scales


def compute_kl_divergence_threshold(
    abs_samples: np.ndarray,
    num_bins: int = 2048,
    num_quantized_bins: int = 127,
) -> float:
    flat = np.asarray(abs_samples, dtype=np.float64).ravel()
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return 1.0
    amax = float(np.max(flat))
    if amax <= 1e-12:
        return 1e-6
    if num_bins <= num_quantized_bins + 1:
        return amax

    hist, bin_edges = np.histogram(flat, bins=num_bins, range=(0.0, amax))
    hist = hist.astype(np.float64)
    total = float(np.sum(hist))
    if total <= 0.0:
        return amax

    bin_width = float(bin_edges[1] - bin_edges[0])
    best_div = float("inf")
    best_threshold = amax

    for i in range(num_quantized_bins + 1, num_bins + 1):
        p = hist[:i].copy()
        outliers_count = float(np.sum(hist[i:]))
        p[i - 1] += outliers_count
        p_sum = float(np.sum(p))
        if p_sum <= 0.0:
            continue
        p /= p_sum

        is_nonzero = (p != 0.0).astype(np.float64)
        num_merged_bins = i // num_quantized_bins
        q = np.zeros(i, dtype=np.float64)

        quantized_bins = np.zeros(num_quantized_bins, dtype=np.float64)
        for j in range(num_quantized_bins):
            start = j * num_merged_bins
            stop = i if j == num_quantized_bins - 1 else (j + 1) * num_merged_bins
            quantized_bins[j] = float(np.sum(p[start:stop]))

        for j in range(num_quantized_bins):
            start = j * num_merged_bins
            stop = i if j == num_quantized_bins - 1 else (j + 1) * num_merged_bins
            nz = float(np.sum(is_nonzero[start:stop]))
            if nz > 0.0:
                q[start:stop] = (quantized_bins[j] / nz) * is_nonzero[start:stop]

        q_sum = float(np.sum(q))
        if q_sum <= 0.0:
            continue
        q /= q_sum

        mask = p > 0.0
        q_safe = np.where(q[mask] > 0.0, q[mask], 1e-12)
        kl = float(np.sum(p[mask] * np.log(p[mask] / q_safe)))
        if kl < best_div:
            best_div = kl
            best_threshold = (float(i) + 0.5) * bin_width

    return float(min(max(best_threshold, 1e-8), amax))


def compute_int8_scale_from_samples(
    samples: np.ndarray,
    algorithm: str = "entropy",
    percentile: float = 99.99,
    num_bins: int = 2048,
) -> tuple[float, float]:
    arr = np.abs(np.asarray(samples, dtype=np.float64).ravel())
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 1.0 / 127.0, 1.0
    amax = float(np.max(arr))
    if amax <= 1e-12:
        return 1e-8, 127.0 * 1e-8

    alg = algorithm.lower().strip()
    if alg == "minmax":
        threshold = amax
    elif alg == "percentile":
        pct = min(max(float(percentile), 50.0), 100.0)
        threshold = float(np.percentile(arr, pct))
    elif alg in {"entropy", "entropy2", "kl"}:
        threshold = compute_kl_divergence_threshold(arr, num_bins=num_bins, num_quantized_bins=127)
    else:
        raise ValueError(f"Unsupported INT8 calibration algorithm {algorithm!r}")

    threshold = max(threshold, 1e-8)
    return float(threshold / 127.0), float(threshold)


def evaluate_int8_sqnr_db(samples: np.ndarray, scale: float) -> float:
    arr = np.asarray(samples, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 100.0
    s = max(float(scale), 1e-12)
    q = np.clip(np.round(arr / s), -127.0, 127.0)
    deq = q * s
    sig_pow = float(np.mean(arr * arr))
    err_pow = float(np.mean((arr - deq) ** 2))
    if sig_pow <= 1e-18 or err_pow <= 1e-18:
        return 100.0
    return float(10.0 * np.log10(sig_pow / err_pow))


def _coerce_array_to_spec(arr, target_shape: tuple[int, ...], dtype: str) -> np.ndarray:
    if isinstance(arr, Tensor):
        raw = nn.storage_to_onnx_array(arr.data, arr.dtype)
    else:
        raw = np.asarray(arr)
    np_dt = DTYPE_TO_NUMPY.get(dtype, np.float32)
    casted = np.ascontiguousarray(raw, dtype=np_dt)
    if tuple(int(d) for d in casted.shape) == tuple(int(d) for d in target_shape):
        return casted
    if len(target_shape) >= 1 and len(casted.shape) == len(target_shape) - 1:
        if tuple(int(d) for d in casted.shape) == tuple(int(d) for d in target_shape[1:]):
            expanded = np.broadcast_to(casted[np.newaxis, ...], target_shape)
            return np.ascontiguousarray(expanded, dtype=np_dt)
    target_elems = int(np.prod(target_shape)) if target_shape else 1
    if casted.size == target_elems:
        return np.ascontiguousarray(casted.reshape(target_shape), dtype=np_dt)
    raise ValueError(
        f"Calibration input shape {tuple(casted.shape)} does not match model input shape {tuple(target_shape)}"
    )


def _load_batches_from_directory(
    data_dir: str | Path,
    input_specs: dict[str, tuple[tuple[int, ...], str]],
    preprocess_fn: Callable | None = None,
) -> list[dict[str, np.ndarray]]:
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Calibration directory not found: {root}")
    in_names = list(input_specs.keys())
    files = sorted(list(root.glob("*.npz")) + list(root.glob("*.npy")))
    if not files:
        raise ValueError(f"No .npz or .npy calibration samples found in {root}")

    first_shp = input_specs[in_names[0]][0]
    batch_dim = int(first_shp[0]) if len(first_shp) >= 1 and first_shp[0] > 0 else 1

    raw_items: list[dict[str, np.ndarray]] = []
    for fpath in files:
        if fpath.suffix == ".npz":
            with np.load(fpath, allow_pickle=False) as archive:
                item = {}
                for idx, name in enumerate(in_names):
                    if name in archive:
                        item[name] = archive[name]
                    elif f"arr_{idx}" in archive:
                        item[name] = archive[f"arr_{idx}"]
                    else:
                        keys = list(archive.keys())
                        item[name] = archive[keys[min(idx, len(keys) - 1)]]
        else:
            if len(in_names) != 1:
                raise ValueError(f".npy file {fpath.name} requires single-input model; got inputs {in_names}")
            item = {in_names[0]: np.load(fpath, allow_pickle=False)}
        if preprocess_fn is not None:
            item = preprocess_fn(item)
        raw_items.append(item)

    batches: list[dict[str, np.ndarray]] = []
    pending: list[dict[str, np.ndarray]] = []
    for item in raw_items:
        sample0 = np.asarray(item[in_names[0]])
        if tuple(int(d) for d in sample0.shape) == tuple(int(d) for d in first_shp):
            batches.append({
                na: _coerce_array_to_spec(item[na], input_specs[na][0], input_specs[na][1])
                for na in in_names
            })
        elif len(first_shp) >= 1 and tuple(int(d) for d in sample0.shape) == tuple(int(d) for d in first_shp[1:]):
            pending.append(item)
            if len(pending) == batch_dim:
                stacked = {}
                for na in in_names:
                    shp, dt = input_specs[na]
                    arr = np.stack([np.asarray(p[na]) for p in pending], axis=0)
                    stacked[na] = _coerce_array_to_spec(arr, shp, dt)
                batches.append(stacked)
                pending = []
        else:
            batches.append({
                na: _coerce_array_to_spec(item[na], input_specs[na][0], input_specs[na][1])
                for na in in_names
            })
    return batches


def generate_synthetic_calibration_batches(
    input_specs: dict[str, tuple[tuple[int, ...], str]],
    num_batches: int = 8,
    seed: int = 2026,
    value_ranges: dict[str, tuple[float, float]] | None = None,
) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    ranges = dict(value_ranges or {})
    batches = []
    scales = np.linspace(0.35, 1.35, max(1, int(num_batches)))
    for b_idx in range(max(1, int(num_batches))):
        batch = {}
        sigma = float(scales[b_idx])
        for name, (shape, dtype) in input_specs.items():
            np_dt = DTYPE_TO_NUMPY.get(dtype, np.float32)
            shp = tuple(max(1, int(d)) for d in shape)
            if name in ranges:
                lo, hi = ranges[name]
                if dtype in {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"}:
                    arr = rng.integers(int(lo), int(hi) + 1, size=shp, dtype=np_dt)
                else:
                    arr = rng.uniform(float(lo), float(hi), size=shp).astype(np_dt)
            elif dtype == "bool":
                arr = (rng.random(size=shp) > 0.5).astype(np.bool_)
            elif dtype in {"int8", "int16", "int32", "int64"}:
                arr = rng.integers(0, 16, size=shp, dtype=np_dt)
            elif dtype in {"uint8", "uint16", "uint32", "uint64"}:
                arr = rng.integers(0, 32, size=shp, dtype=np_dt)
            else:
                arr = (rng.standard_normal(size=shp) * sigma).astype(np_dt)
            batch[name] = np.ascontiguousarray(arr)
        batches.append(batch)
    return batches


def normalize_calibration_batches(
    batches: Iterable | Callable | None,
    input_specs: dict[str, tuple[tuple[int, ...], str]],
    *,
    data_dir: str | Path | None = None,
    preprocess_fn: Callable | None = None,
    num_synthetic_batches: int = 8,
    seed: int = 2026,
    value_ranges: dict[str, tuple[float, float]] | None = None,
) -> list[dict[str, np.ndarray]]:
    in_names = list(input_specs.keys())
    if batches is None and data_dir is not None:
        return _load_batches_from_directory(data_dir, input_specs, preprocess_fn=preprocess_fn)
    if batches is None:
        return generate_synthetic_calibration_batches(
            input_specs,
            num_batches=num_synthetic_batches,
            seed=seed,
            value_ranges=value_ranges,
        )

    raw_iter = batches() if callable(batches) else batches
    normalized: list[dict[str, np.ndarray]] = []
    for item in raw_iter:
        if preprocess_fn is not None:
            item = preprocess_fn(item)
        if isinstance(item, dict):
            batch_dict = {
                na: _coerce_array_to_spec(item[na], input_specs[na][0], input_specs[na][1])
                for na in in_names
            }
        elif isinstance(item, (list, tuple)):
            if len(item) != len(in_names):
                raise ValueError(f"Expected {len(in_names)} inputs per calibration batch, got {len(item)}")
            batch_dict = {
                na: _coerce_array_to_spec(val, input_specs[na][0], input_specs[na][1])
                for na, val in zip(in_names, item)
            }
        else:
            if len(in_names) != 1:
                raise ValueError(f"Single-array batch passed for multi-input model {in_names}")
            na = in_names[0]
            batch_dict = {na: _coerce_array_to_spec(item, input_specs[na][0], input_specs[na][1])}
        normalized.append(batch_dict)

    if not normalized:
        raise ValueError("INT8 calibration dataset produced zero batches")
    return normalized


class _CalibratorMixin:
    def _init_calibrator(
        self,
        input_specs: dict[str, tuple[tuple[int, ...], str]],
        batches: Iterable | Callable | None = None,
        *,
        cache_file: str | Path | None = None,
        algorithm: str = "entropy",
        percentile: float = 99.99,
        num_bins: int = 2048,
        data_dir: str | Path | None = None,
        preprocess_fn: Callable | None = None,
        num_synthetic_batches: int = 8,
        seed: int = 2026,
        value_ranges: dict[str, tuple[float, float]] | None = None,
    ):
        if not input_specs:
            raise ValueError("OrinInt8Calibrator requires non-empty input_specs")
        self.input_specs = {
            str(k): (tuple(int(d) for d in shp), str(dt))
            for k, (shp, dt) in input_specs.items()
        }
        self.input_names = list(self.input_specs.keys())
        self.algorithm = algorithm.lower().strip()
        self.percentile = float(percentile)
        self.num_bins = int(num_bins)
        self.cache_file = Path(cache_file) if cache_file is not None else None
        self.batches = normalize_calibration_batches(
            batches,
            self.input_specs,
            data_dir=data_dir,
            preprocess_fn=preprocess_fn,
            num_synthetic_batches=num_synthetic_batches,
            seed=seed,
            value_ranges=value_ranges,
        )
        first_shape = self.input_specs[self.input_names[0]][0]
        self._batch_size = int(first_shape[0]) if len(first_shape) >= 1 and first_shape[0] > 0 else 1
        self._cursor = 0
        self._dev_ptrs: dict[str, ctypes.c_void_p] = {}
        self._dev_nbytes: dict[str, int] = {}
        self._cudart = None
        self.tensor_scales: dict[str, float] = {}
        self.tensor_amaxes: dict[str, float] = {}
        self.tensor_sqnr_db: dict[str, float] = {}
        if self.cache_file is not None and self.cache_file.exists():
            self.tensor_scales = parse_trt_calibration_table(self.cache_file.read_bytes())
            self.tensor_amaxes = {k: float(v * 127.0) for k, v in self.tensor_scales.items()}

    def get_batch_size(self) -> int:
        return self._batch_size

    def reset(self) -> None:
        self._cursor = 0

    def release_device_memory(self) -> None:
        if self._cudart is not None:
            for dptr in self._dev_ptrs.values():
                if dptr.value:
                    self._cudart.cudaFree(dptr)
        self._dev_ptrs.clear()
        self._dev_nbytes.clear()

    def __del__(self):
        try:
            self.release_device_memory()
        except Exception:
            pass

    def next_host_batch(self) -> dict[str, np.ndarray] | None:
        if self._cursor >= len(self.batches):
            return None
        batch = self.batches[self._cursor]
        self._cursor += 1
        return batch

    def get_batch(self, names: list[str] | tuple[str, ...]) -> list[int] | None:
        batch = self.next_host_batch()
        if batch is None:
            self.release_device_memory()
            return None
        if self._cudart is None:
            self._cudart = _load_cudart_for_calib()
        if self._cudart is None:
            raise RuntimeError("CUDA runtime (libcudart.so) is required for device get_batch()")

        ptrs: list[int] = []
        for name in names:
            if name not in batch:
                raise KeyError(f"TensorRT requested calibration input {name!r} not in {list(batch.keys())}")
            arr = np.ascontiguousarray(batch[name])
            req_bytes = max(16, int(arr.nbytes))
            if name not in self._dev_ptrs or self._dev_nbytes.get(name, 0) < req_bytes:
                if name in self._dev_ptrs and self._dev_ptrs[name].value:
                    self._cudart.cudaFree(self._dev_ptrs[name])
                dptr = ctypes.c_void_p()
                rc = self._cudart.cudaMalloc(ctypes.byref(dptr), ctypes.c_size_t(req_bytes))
                if rc != 0:
                    raise MemoryError(f"cudaMalloc failed during INT8 calibration for {name!r} (rc={rc})")
                self._dev_ptrs[name] = dptr
                self._dev_nbytes[name] = req_bytes
            dptr = self._dev_ptrs[name]
            if arr.nbytes > 0:
                rc = self._cudart.cudaMemcpy(
                    dptr,
                    ctypes.c_void_p(int(arr.ctypes.data)),
                    ctypes.c_size_t(int(arr.nbytes)),
                    1,
                )
                if rc != 0:
                    raise RuntimeError(f"cudaMemcpy H2D failed during INT8 calibration for {name!r} (rc={rc})")
            ptrs.append(int(dptr.value or 0))
        return ptrs

    def read_calibration_cache(self) -> bytes | None:
        if self.cache_file is not None and self.cache_file.exists():
            data = self.cache_file.read_bytes()
            if data:
                return data
        if self.tensor_scales:
            hdr = "TRT-8700-MinMaxCalibration" if self.algorithm == "minmax" else "TRT-8700-EntropyCalibration2"
            return serialize_trt_calibration_table(self.tensor_scales, header=hdr)
        return None

    def write_calibration_cache(self, cache: bytes | memoryview) -> None:
        raw = bytes(cache)
        parsed = parse_trt_calibration_table(raw)
        if parsed:
            self.tensor_scales.update(parsed)
            for k, v in parsed.items():
                self.tensor_amaxes[k] = float(v * 127.0)
        if self.cache_file is not None:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            self.cache_file.write_bytes(raw)

    def cache_digest(self) -> str:
        cache_bytes = self.read_calibration_cache()
        if cache_bytes:
            return hashlib.sha256(cache_bytes).hexdigest()[:16]
        h = hashlib.sha256()
        h.update(f"{self.algorithm}:{self.percentile}:{self.num_bins}:{len(self.batches)}".encode("utf-8"))
        for k, (shp, dt) in sorted(self.input_specs.items()):
            h.update(f"|{k}:{shp}:{dt}".encode("utf-8"))
        if self.batches:
            b0 = self.batches[0]
            for k in sorted(b0.keys()):
                h.update(np.ascontiguousarray(b0[k]).tobytes()[:256])
        return h.hexdigest()[:16]

    def calibrate_host_graph(
        self,
        graph: "nn.Graph",
        *,
        max_samples_per_tensor: int = 262144,
        save_cache: bool = True,
    ) -> dict[str, float]:
        exec_ops = list(getattr(graph, "_optimized_exec_ops", None) or graph.ops.values())
        collected: dict[str, list[np.ndarray]] = {}
        collected_elems: dict[str, int] = {}

        def record_tensor(edge_name: str, t_val):
            if not edge_name or not isinstance(t_val, Tensor):
                return
            if t_val.dtype not in {"float32", "float16", "bfloat16", "float64"}:
                return
            arr = np.asarray(nn.storage_to_onnx_array(t_val.data, t_val.dtype), dtype=np.float32).ravel()
            if arr.size == 0:
                return
            cur = collected_elems.get(edge_name, 0)
            if cur >= max_samples_per_tensor:
                return
            take = min(arr.size, max_samples_per_tensor - cur)
            if take < arr.size:
                stride = max(1, arr.size // take)
                sample = arr[::stride][:take].copy()
            else:
                sample = arr.copy()
            collected.setdefault(edge_name, []).append(sample)
            collected_elems[edge_name] = cur + sample.size

        for batch in self.batches:
            env: dict[str, Tensor] = {}
            for na in graph.input_name:
                if na in batch:
                    arr = batch[na]
                    dt = self.input_specs[na][1] if na in self.input_specs else "float32"
                    t_in = Tensor(*arr.shape, dtype=dt, data=arr)
                    env[na] = t_in
                    record_tensor(na, t_in)

            for op in exec_ops:
                if op.__class__.__name__ == "Constant" and not op.inputs and hasattr(op, "static_tensor"):
                    st = op.static_tensor()
                    if op.outputs and op.outputs[0]:
                        env[op.outputs[0]] = st
                    continue
                op_ins = [None if not i else env[i] for i in op.inputs]
                raw = op.forward(*op_ins)
                res = raw["tensor"] if isinstance(raw, dict) and "tensor" in raw else raw
                outs = list(res) if isinstance(res, (list, tuple)) else [res]
                for o_na, o_val in zip(op.outputs, outs):
                    if o_na and isinstance(o_val, Tensor):
                        env[o_na] = o_val
                        record_tensor(o_na, o_val)

        scales: dict[str, float] = {}
        amaxes: dict[str, float] = {}
        sqnrs: dict[str, float] = {}
        for edge_name, chunks in collected.items():
            merged = np.concatenate(chunks, axis=0)
            sc, am = compute_int8_scale_from_samples(
                merged,
                algorithm=self.algorithm,
                percentile=self.percentile,
                num_bins=self.num_bins,
            )
            scales[edge_name] = sc
            amaxes[edge_name] = am
            sqnrs[edge_name] = evaluate_int8_sqnr_db(merged, sc)

        self.tensor_scales.update(scales)
        self.tensor_amaxes.update(amaxes)
        self.tensor_sqnr_db.update(sqnrs)

        if save_cache and self.cache_file is not None and self.tensor_scales:
            hdr = "TRT-8700-MinMaxCalibration" if self.algorithm == "minmax" else "TRT-8700-EntropyCalibration2"
            self.write_calibration_cache(serialize_trt_calibration_table(self.tensor_scales, header=hdr))
        return dict(scales)

    def recommend_fp16_fallback_tensors(self, min_sqnr_db: float = 28.0) -> list[str]:
        return sorted(
            name for name, db in self.tensor_sqnr_db.items() if float(db) < float(min_sqnr_db)
        )

    def calibration_report(self, min_sqnr_db: float = 28.0) -> dict:
        return {
            "algorithm": self.algorithm,
            "batch_size": self._batch_size,
            "num_batches": len(self.batches),
            "input_specs": {k: {"shape": list(v[0]), "dtype": v[1]} for k, v in self.input_specs.items()},
            "cache_file": str(self.cache_file) if self.cache_file is not None else None,
            "num_calibrated_tensors": len(self.tensor_scales),
            "scales": dict(self.tensor_scales),
            "dynamic_ranges": {k: [-v, v] for k, v in self.tensor_amaxes.items()},
            "sqnr_db": {k: round(v, 2) for k, v in self.tensor_sqnr_db.items()},
            "recommended_fp16_tensors": self.recommend_fp16_fallback_tensors(min_sqnr_db=min_sqnr_db),
        }

    def subset_for_subgraph(
        self,
        sub_inputs: list[str],
        sub_input_specs: dict[str, tuple[tuple[int, ...], str]],
        sub_batches: list[dict[str, np.ndarray]],
        cache_file: str | Path | None = None,
    ):
        sub_cal = create_int8_calibrator(
            {na: sub_input_specs[na] for na in sub_inputs},
            batches=sub_batches,
            cache_file=cache_file,
            algorithm=self.algorithm,
            percentile=self.percentile,
            num_bins=self.num_bins,
        )
        for k, v in self.tensor_scales.items():
            sub_cal.tensor_scales[k] = v
            sub_cal.tensor_amaxes[k] = float(v * 127.0)
        for k, v in self.tensor_sqnr_db.items():
            sub_cal.tensor_sqnr_db[k] = v
        return sub_cal


if _trt is not None:
    class OrinInt8EntropyCalibrator2(_CalibratorMixin, _trt.IInt8EntropyCalibrator2):
        def __init__(self, input_specs: dict[str, tuple[tuple[int, ...], str]], batches=None, **kwargs):
            _trt.IInt8EntropyCalibrator2.__init__(self)
            kwargs.setdefault("algorithm", "entropy")
            self._init_calibrator(input_specs, batches=batches, **kwargs)

    class OrinInt8MinMaxCalibrator(_CalibratorMixin, _trt.IInt8MinMaxCalibrator):
        def __init__(self, input_specs: dict[str, tuple[tuple[int, ...], str]], batches=None, **kwargs):
            _trt.IInt8MinMaxCalibrator.__init__(self)
            kwargs["algorithm"] = "minmax"
            self._init_calibrator(input_specs, batches=batches, **kwargs)
else:
    class OrinInt8EntropyCalibrator2(_CalibratorMixin):
        def __init__(self, input_specs: dict[str, tuple[tuple[int, ...], str]], batches=None, **kwargs):
            kwargs.setdefault("algorithm", "entropy")
            self._init_calibrator(input_specs, batches=batches, **kwargs)

    class OrinInt8MinMaxCalibrator(_CalibratorMixin):
        def __init__(self, input_specs: dict[str, tuple[tuple[int, ...], str]], batches=None, **kwargs):
            kwargs["algorithm"] = "minmax"
            self._init_calibrator(input_specs, batches=batches, **kwargs)


OrinInt8Calibrator = OrinInt8EntropyCalibrator2


def create_int8_calibrator(
    input_specs: dict[str, tuple[tuple[int, ...], str]],
    batches: Iterable | Callable | None = None,
    *,
    algorithm: str = "entropy",
    cache_file: str | Path | None = None,
    percentile: float = 99.99,
    num_bins: int = 2048,
    data_dir: str | Path | None = None,
    preprocess_fn: Callable | None = None,
    num_synthetic_batches: int = 8,
    seed: int = 2026,
    value_ranges: dict[str, tuple[float, float]] | None = None,
):
    alg = algorithm.lower().strip()
    cls = OrinInt8MinMaxCalibrator if alg == "minmax" else OrinInt8EntropyCalibrator2
    return cls(
        input_specs,
        batches=batches,
        cache_file=cache_file,
        algorithm=alg,
        percentile=percentile,
        num_bins=num_bins,
        data_dir=data_dir,
        preprocess_fn=preprocess_fn,
        num_synthetic_batches=num_synthetic_batches,
        seed=seed,
        value_ranges=value_ranges,
    )


def build_int8_calibrator_for_graph(
    graph: "nn.Graph",
    sample_inputs: list | tuple | dict | None = None,
    *,
    input_shapes: dict[str, tuple[int, ...]] | None = None,
    input_dtypes: dict[str, str] | None = None,
    batches: Iterable | Callable | None = None,
    data_dir: str | Path | None = None,
    preprocess_fn: Callable | None = None,
    cache_file: str | Path | None = None,
    algorithm: str = "entropy",
    percentile: float = 99.99,
    num_bins: int = 2048,
    num_synthetic_batches: int = 8,
    seed: int = 2026,
    value_ranges: dict[str, tuple[float, float]] | None = None,
    run_host_calibration: bool = True,
):
    specs: dict[str, tuple[tuple[int, ...], str]] = {}
    dtypes_map = dict(input_dtypes or {})

    if isinstance(sample_inputs, dict):
        for na in graph.input_name:
            val = sample_inputs[na]
            if isinstance(val, Tensor):
                specs[na] = (tuple(int(d) for d in val.size), dtypes_map.get(na, val.dtype))
            else:
                arr = np.asarray(val)
                dt = dtypes_map.get(na, nn.NUMPY_TO_DTYPE.get(arr.dtype.type, "float32"))
                specs[na] = (tuple(int(d) for d in arr.shape), dt)
    elif isinstance(sample_inputs, (list, tuple)) and sample_inputs:
        for na, val in zip(graph.input_name, sample_inputs):
            if isinstance(val, Tensor):
                specs[na] = (tuple(int(d) for d in val.size), dtypes_map.get(na, val.dtype))
            else:
                arr = np.asarray(val)
                dt = dtypes_map.get(na, nn.NUMPY_TO_DTYPE.get(arr.dtype.type, "float32"))
                specs[na] = (tuple(int(d) for d in arr.shape), dt)
    elif input_shapes:
        for na in graph.input_name:
            if na not in input_shapes:
                raise ValueError(f"Missing input shape for graph input {na!r}")
            specs[na] = (tuple(int(d) for d in input_shapes[na]), dtypes_map.get(na, "float32"))
    else:
        raise ValueError("build_int8_calibrator_for_graph requires sample_inputs or input_shapes")

    calibrator = create_int8_calibrator(
        specs,
        batches=batches,
        algorithm=algorithm,
        cache_file=cache_file,
        percentile=percentile,
        num_bins=num_bins,
        data_dir=data_dir,
        preprocess_fn=preprocess_fn,
        num_synthetic_batches=num_synthetic_batches,
        seed=seed,
        value_ranges=value_ranges,
    )
    if run_host_calibration:
        calibrator.calibrate_host_graph(graph, save_cache=(cache_file is not None))
    return calibrator
