import ctypes
import os
from pathlib import Path
import weakref
import numpy as np


_CUDA_SUPPORTED_DTYPE_CODES = frozenset({
    0,
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
})

_CUDA_RAW_LIB = None
_CUDA_RAW_LIB_PATH = None
_COMPOSITE_CACHE = {}
_DEFAULT_DEVICE = "cpu"


def _default_cuda_lib_candidates():
    env_path = os.environ.get("TENSOR_OPS_CUDA_LIB")
    if env_path:
        return [Path(env_path)]
    pkg_lib = Path(__file__).resolve().with_name("tensor_ops_cuda.so")
    repo_lib = Path(__file__).resolve().parent.parent / "tensor_ops_cuda.so"
    return [pkg_lib, repo_lib]


def _configure_cuda_control_abi(lib):
    lib.cuda_backend_is_available.argtypes = []
    lib.cuda_backend_is_available.restype = ctypes.c_int
    lib.cuda_backend_is_simulated.argtypes = []
    lib.cuda_backend_is_simulated.restype = ctypes.c_int
    lib.cuda_backend_device_count.argtypes = []
    lib.cuda_backend_device_count.restype = ctypes.c_int
    lib.cuda_backend_set_device.argtypes = [ctypes.c_int]
    lib.cuda_backend_set_device.restype = ctypes.c_int
    lib.cuda_backend_get_device.argtypes = []
    lib.cuda_backend_get_device.restype = ctypes.c_int
    lib.cuda_backend_synchronize.argtypes = []
    lib.cuda_backend_synchronize.restype = None
    lib.cuda_backend_reset_pool.argtypes = []
    lib.cuda_backend_reset_pool.restype = None
    lib.cuda_pin_static_tensor.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.cuda_pin_static_tensor.restype = ctypes.c_int
    lib.cuda_unpin_static_tensor.argtypes = [ctypes.c_void_p]
    lib.cuda_unpin_static_tensor.restype = None
    lib.cuda_clear_static_cache.argtypes = []
    lib.cuda_clear_static_cache.restype = None
    lib.cuda_backend_cached_weight_count.argtypes = []
    lib.cuda_backend_cached_weight_count.restype = ctypes.c_size_t
    lib.cuda_backend_cached_weight_bytes.argtypes = []
    lib.cuda_backend_cached_weight_bytes.restype = ctypes.c_size_t
    lib.cuda_backend_h2d_transfers.argtypes = []
    lib.cuda_backend_h2d_transfers.restype = ctypes.c_size_t
    lib.cuda_backend_d2h_transfers.argtypes = []
    lib.cuda_backend_d2h_transfers.restype = ctypes.c_size_t
    lib.cuda_backend_reset_stats.argtypes = []
    lib.cuda_backend_reset_stats.restype = None
    if hasattr(lib, "cuda_backend_is_integrated_uma"):
        lib.cuda_backend_is_integrated_uma.argtypes = []
        lib.cuda_backend_is_integrated_uma.restype = ctypes.c_int
    if hasattr(lib, "cuda_backend_set_uma_zero_copy"):
        lib.cuda_backend_set_uma_zero_copy.argtypes = [ctypes.c_int]
        lib.cuda_backend_set_uma_zero_copy.restype = None
    if hasattr(lib, "cuda_backend_get_uma_zero_copy"):
        lib.cuda_backend_get_uma_zero_copy.argtypes = []
        lib.cuda_backend_get_uma_zero_copy.restype = ctypes.c_int
    if hasattr(lib, "cuda_backend_uma_zero_copy_hits"):
        lib.cuda_backend_uma_zero_copy_hits.argtypes = []
        lib.cuda_backend_uma_zero_copy_hits.restype = ctypes.c_size_t
    if hasattr(lib, "cuda_uma_alloc"):
        lib.cuda_uma_alloc.argtypes = [ctypes.c_size_t]
        lib.cuda_uma_alloc.restype = ctypes.c_void_p
    if hasattr(lib, "cuda_uma_free"):
        lib.cuda_uma_free.argtypes = [ctypes.c_void_p]
        lib.cuda_uma_free.restype = None
    if hasattr(lib, "cuda_uma_register_host"):
        lib.cuda_uma_register_host.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.cuda_uma_register_host.restype = ctypes.c_int
    if hasattr(lib, "cuda_uma_unregister_host"):
        lib.cuda_uma_unregister_host.argtypes = [ctypes.c_void_p]
        lib.cuda_uma_unregister_host.restype = None
    if hasattr(lib, "cuda_gdn_wy_reset_stats"):
        lib.cuda_gdn_wy_reset_stats.argtypes = []
        lib.cuda_gdn_wy_reset_stats.restype = None
    if hasattr(lib, "cuda_gdn_wy_get_stats"):
        lib.cuda_gdn_wy_get_stats.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int)]
        lib.cuda_gdn_wy_get_stats.restype = None
    if hasattr(lib, "cuda_gdn_wy_set_default_policy"):
        lib.cuda_gdn_wy_set_default_policy.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.cuda_gdn_wy_set_default_policy.restype = None
    if hasattr(lib, "cuda_nsa_reset_stats"):
        lib.cuda_nsa_reset_stats.argtypes = []
        lib.cuda_nsa_reset_stats.restype = None
    if hasattr(lib, "cuda_nsa_get_stats"):
        lib.cuda_nsa_get_stats.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int)]
        lib.cuda_nsa_get_stats.restype = None
    if hasattr(lib, "cuda_nsa_set_default_policy"):
        lib.cuda_nsa_set_default_policy.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.cuda_nsa_set_default_policy.restype = None
    if hasattr(lib, "cuda_nsa_int4_reset_stats"):
        lib.cuda_nsa_int4_reset_stats.argtypes = []
        lib.cuda_nsa_int4_reset_stats.restype = None
    if hasattr(lib, "cuda_nsa_int4_get_stats"):
        lib.cuda_nsa_int4_get_stats.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int)]
        lib.cuda_nsa_int4_get_stats.restype = None
    if hasattr(lib, "cuda_vision_tc_reset_stats"):
        lib.cuda_vision_tc_reset_stats.argtypes = []
        lib.cuda_vision_tc_reset_stats.restype = None
    if hasattr(lib, "cuda_vision_tc_set_default_policy"):
        lib.cuda_vision_tc_set_default_policy.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.cuda_vision_tc_set_default_policy.restype = None
    if hasattr(lib, "cuda_vision_tc_get_stats"):
        lib.cuda_vision_tc_get_stats.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int)]
        lib.cuda_vision_tc_get_stats.restype = None
    return lib


def load_cuda_backend(lib_path=None, force_reload=False):
    global _CUDA_RAW_LIB, _CUDA_RAW_LIB_PATH
    if _CUDA_RAW_LIB is not None and not force_reload:
        if lib_path is None or str(Path(lib_path).resolve()) == _CUDA_RAW_LIB_PATH:
            return _CUDA_RAW_LIB

    candidates = [Path(lib_path)] if lib_path is not None else _default_cuda_lib_candidates()
    resolved = None
    for cand in candidates:
        if cand.exists():
            resolved = cand.resolve()
            break
    if resolved is None:
        if force_reload:
            _CUDA_RAW_LIB = None
            _CUDA_RAW_LIB_PATH = None
            _COMPOSITE_CACHE.clear()
        return None

    dl_mode = getattr(os, "RTLD_NOW", ctypes.DEFAULT_MODE) | getattr(os, "RTLD_NODELETE", 0)
    lib = ctypes.CDLL(str(resolved), mode=dl_mode)
    _configure_cuda_control_abi(lib)
    _CUDA_RAW_LIB = lib
    _CUDA_RAW_LIB_PATH = str(resolved)
    _COMPOSITE_CACHE.clear()
    return _CUDA_RAW_LIB


def unload_cuda_backend():
    global _CUDA_RAW_LIB, _CUDA_RAW_LIB_PATH
    if _CUDA_RAW_LIB is not None:
        try:
            _CUDA_RAW_LIB.cuda_backend_reset_pool()
        except Exception:
            pass
    _CUDA_RAW_LIB = None
    _CUDA_RAW_LIB_PATH = None
    _COMPOSITE_CACHE.clear()


def cuda_is_available():
    lib = load_cuda_backend()
    if lib is None:
        return False
    return bool(lib.cuda_backend_is_available())


def cuda_device_count():
    lib = load_cuda_backend()
    if lib is None:
        return 0
    return int(lib.cuda_backend_device_count())


def cuda_is_simulated():
    lib = load_cuda_backend()
    if lib is None:
        return False
    return bool(lib.cuda_backend_is_simulated())


def cuda_is_integrated_uma() -> bool:
    lib = load_cuda_backend()
    if lib is None or not hasattr(lib, "cuda_backend_is_integrated_uma"):
        return False
    return bool(lib.cuda_backend_is_integrated_uma())


def cuda_set_uma_zero_copy(enable: bool) -> None:
    lib = load_cuda_backend()
    if lib is not None and hasattr(lib, "cuda_backend_set_uma_zero_copy"):
        lib.cuda_backend_set_uma_zero_copy(1 if enable else 0)


def cuda_get_uma_zero_copy() -> bool:
    lib = load_cuda_backend()
    if lib is None or not hasattr(lib, "cuda_backend_get_uma_zero_copy"):
        return False
    return bool(lib.cuda_backend_get_uma_zero_copy())


class _UmaBufferOwner:
    def __init__(self, lib, ptr_addr: int, nbytes: int):
        self._lib = lib
        self.ptr_addr = int(ptr_addr)
        self.nbytes = int(nbytes)
        self._finalizer = weakref.finalize(self, _UmaBufferOwner._release, lib, int(ptr_addr))

    @staticmethod
    def _release(lib, addr: int):
        try:
            if lib is not None and addr and hasattr(lib, "cuda_uma_free"):
                lib.cuda_uma_free(ctypes.c_void_p(addr))
        except Exception:
            pass


def cuda_alloc_uma_array(shape, dtype=np.float32) -> np.ndarray:
    lib = load_cuda_backend()
    if lib is None or not hasattr(lib, "cuda_uma_alloc"):
        raise RuntimeError("CUDA UMA allocator is unavailable; build tensor_ops_cuda.so first")
    if isinstance(dtype, str):
        from nn import DTYPE_TO_NUMPY
        np_dt = np.dtype(DTYPE_TO_NUMPY.get(dtype, dtype))
    else:
        np_dt = np.dtype(dtype)
    shp = (int(shape),) if isinstance(shape, int) else tuple(int(d) for d in shape)
    elem_cnt = 1
    for d in shp:
        elem_cnt *= d
    nbytes = max(16, elem_cnt * int(np_dt.itemsize))
    raw_ptr = lib.cuda_uma_alloc(ctypes.c_size_t(nbytes))
    if not raw_ptr:
        raise MemoryError(f"cuda_uma_alloc({nbytes}) failed")
    owner = _UmaBufferOwner(lib, int(raw_ptr), nbytes)
    c_buf = (ctypes.c_uint8 * (elem_cnt * int(np_dt.itemsize))).from_address(int(raw_ptr))
    c_buf._uma_owner = owner
    return np.ndarray(shp, dtype=np_dt, buffer=c_buf)


def cuda_register_uma_array(arr: np.ndarray) -> bool:
    lib = load_cuda_backend()
    if lib is None or not hasattr(lib, "cuda_uma_register_host") or not isinstance(arr, np.ndarray):
        return False
    if not arr.flags["C_CONTIGUOUS"] or arr.nbytes == 0:
        return False
    return bool(lib.cuda_uma_register_host(ctypes.c_void_p(int(arr.ctypes.data)), ctypes.c_size_t(int(arr.nbytes))))


def cuda_unregister_uma_array(arr: np.ndarray) -> None:
    lib = load_cuda_backend()
    if lib is None or not hasattr(lib, "cuda_uma_unregister_host") or not isinstance(arr, np.ndarray):
        return
    if arr.nbytes > 0:
        lib.cuda_uma_unregister_host(ctypes.c_void_p(int(arr.ctypes.data)))


def cuda_synchronize():
    lib = load_cuda_backend()
    if lib is not None:
        lib.cuda_backend_synchronize()


def cuda_reset_stats():
    lib = load_cuda_backend()
    if lib is not None:
        lib.cuda_backend_reset_stats()


def cuda_reset_pool():
    lib = load_cuda_backend()
    if lib is not None:
        lib.cuda_backend_reset_pool()



_GDN_MODE_MAP = {
    "auto": 0,
    "scalar_seq": 1,
    "wy_fp16_tc": 2,
    "wy_bf16_tc": 3,
    "wy_fp32": 4,
}
_GDN_MODE_NAMES = {v: k for k, v in _GDN_MODE_MAP.items()}


def cuda_gdn_wy_reset_stats() -> None:
    lib = load_cuda_backend()
    if lib is not None and hasattr(lib, "cuda_gdn_wy_reset_stats"):
        lib.cuda_gdn_wy_reset_stats()


def cuda_gdn_wy_set_policy(tc_mode: str | int = "auto", chunk_size: int = 64, min_wy_seq_len: int = 16) -> None:
    if isinstance(tc_mode, (int, np.integer)):
        code = int(tc_mode)
    else:
        code = _GDN_MODE_MAP.get(str(tc_mode).strip().lower(), -1)
    if code not in _GDN_MODE_NAMES:
        raise ValueError(f"Unsupported GatedDeltaNet tc_mode {tc_mode!r}")
    lib = load_cuda_backend()
    if lib is not None and hasattr(lib, "cuda_gdn_wy_set_default_policy"):
        lib.cuda_gdn_wy_set_default_policy(int(code), int(chunk_size), int(min_wy_seq_len))


def cuda_gdn_wy_stats() -> dict:
    lib = load_cuda_backend()
    if lib is None or not hasattr(lib, "cuda_gdn_wy_get_stats"):
        return {
            "available": False,
            "total_calls": 0,
            "wy_fp16_tc_calls": 0,
            "wy_bf16_tc_calls": 0,
            "wy_fp32_calls": 0,
            "scalar_seq_calls": 0,
            "total_chunks": 0,
            "total_tokens": 0,
            "mma_16x16x16_tiles": 0,
            "block_ut16_inversions": 0,
            "state_io_bytes_saved": 0,
            "last_chunk_size": 0,
            "last_effective_tc_mode": 0,
            "last_effective_tc_mode_name": "auto",
        }
    cnt = (ctypes.c_uint64 * 10)()
    prm = (ctypes.c_int * 2)()
    lib.cuda_gdn_wy_get_stats(cnt, prm)
    m_code = int(prm[1])
    return {
        "available": True,
        "total_calls": int(cnt[0]),
        "wy_fp16_tc_calls": int(cnt[1]),
        "wy_bf16_tc_calls": int(cnt[2]),
        "wy_fp32_calls": int(cnt[3]),
        "scalar_seq_calls": int(cnt[4]),
        "total_chunks": int(cnt[5]),
        "total_tokens": int(cnt[6]),
        "mma_16x16x16_tiles": int(cnt[7]),
        "block_ut16_inversions": int(cnt[8]),
        "state_io_bytes_saved": int(cnt[9]),
        "last_chunk_size": int(prm[0]),
        "last_effective_tc_mode": m_code,
        "last_effective_tc_mode_name": _GDN_MODE_NAMES.get(m_code, "auto"),
    }




_NSA_MODE_MAP = {
    "auto": 0,
    "fp16_tc": 1,
    "nsa_fp16_tc": 1,
    "fp16": 1,
    "bf16_tc": 2,
    "nsa_bf16_tc": 2,
    "bf16": 2,
    "fp32": 3,
    "nsa_fp32": 3,
}
_NSA_MODE_NAMES = {0: "auto", 1: "fp16_tc", 2: "bf16_tc", 3: "fp32"}


def cuda_nsa_reset_stats() -> None:
    lib = load_cuda_backend()
    if lib is not None and hasattr(lib, "cuda_nsa_reset_stats"):
        lib.cuda_nsa_reset_stats()


def cuda_nsa_set_policy(
    tc_mode: str | int = "auto",
    block_size: int = 64,
    top_k_blocks: int = 4,
    window_tokens: int = -1,
) -> None:
    if isinstance(tc_mode, (int, np.integer)):
        code = int(tc_mode)
    else:
        code = _NSA_MODE_MAP.get(str(tc_mode).strip().lower(), -1)
    if code not in _NSA_MODE_NAMES:
        raise ValueError(f"Unsupported NSA tc_mode {tc_mode!r}")
    lib = load_cuda_backend()
    if lib is not None and hasattr(lib, "cuda_nsa_set_default_policy"):
        lib.cuda_nsa_set_default_policy(int(code), int(block_size), int(top_k_blocks), int(window_tokens))


def cuda_nsa_stats() -> dict:
    lib = load_cuda_backend()
    if lib is None or not hasattr(lib, "cuda_nsa_get_stats"):
        return {
            "available": False,
            "prefill_calls": 0,
            "paged_decode_calls": 0,
            "fp16_tc_calls": 0,
            "bf16_tc_calls": 0,
            "fp32_calls": 0,
            "total_candidate_blocks": 0,
            "selected_active_blocks": 0,
            "skipped_kv_blocks": 0,
            "mma_16x16x16_tiles": 0,
            "kv_bytes_actual_read": 0,
            "kv_bytes_dense_baseline": 0,
            "kv_bytes_saved": 0,
            "kv_read_reduction_ratio": 1.0,
            "last_block_size": 0,
            "last_top_k_blocks": 0,
            "last_window_tokens": 0,
            "last_effective_tc_mode": 0,
            "last_effective_tc_mode_name": "auto",
        }
    cnt = (ctypes.c_uint64 * 12)()
    prm = (ctypes.c_int * 4)()
    lib.cuda_nsa_get_stats(cnt, prm)
    m_code = int(prm[3])
    act_b = int(cnt[9])
    dns_b = int(cnt[10])
    return {
        "available": True,
        "prefill_calls": int(cnt[0]),
        "paged_decode_calls": int(cnt[1]),
        "fp16_tc_calls": int(cnt[2]),
        "bf16_tc_calls": int(cnt[3]),
        "fp32_calls": int(cnt[4]),
        "total_candidate_blocks": int(cnt[5]),
        "selected_active_blocks": int(cnt[6]),
        "skipped_kv_blocks": int(cnt[7]),
        "mma_16x16x16_tiles": int(cnt[8]),
        "kv_bytes_actual_read": act_b,
        "kv_bytes_dense_baseline": dns_b,
        "kv_bytes_saved": int(cnt[11]),
        "kv_read_reduction_ratio": round(float(dns_b) / float(max(1, act_b)), 4) if dns_b > 0 else 1.0,
        "last_block_size": int(prm[0]),
        "last_top_k_blocks": int(prm[1]),
        "last_window_tokens": int(prm[2]),
        "last_effective_tc_mode": m_code,
        "last_effective_tc_mode_name": _NSA_MODE_NAMES.get(m_code, "auto"),
    }


_VISION_ACT_NAMES = {
    0: "none",
    1: "gelu_tanh",
    2: "gelu_erf",
    3: "silu",
}


def cuda_vision_tc_reset_stats() -> None:
    lib = load_cuda_backend()
    if lib is not None and hasattr(lib, "cuda_vision_tc_reset_stats"):
        lib.cuda_vision_tc_reset_stats()


def cuda_vision_tc_set_policy(tc_mode: str | int = "auto", *, enable_patch_tc: bool = True) -> bool:
    mode_map = {"auto": 0, "fp16_tc": 1, "bf16_tc": 2, "fp32": 3}
    code = int(tc_mode) if isinstance(tc_mode, int) else mode_map.get(str(tc_mode).strip().lower(), -1)
    if code < 0 or code > 3:
        raise ValueError(f"Unsupported vision tc_mode {tc_mode!r}")
    lib = load_cuda_backend()
    if lib is None or not hasattr(lib, "cuda_vision_tc_set_default_policy"):
        return False
    lib.cuda_vision_tc_set_default_policy(int(code), 1 if enable_patch_tc else 0)
    return True


def cuda_vision_tc_stats() -> dict:
    lib = load_cuda_backend()
    if lib is None or not hasattr(lib, "cuda_vision_tc_get_stats"):
        return {
            "available": False,
            "linear_tc_calls": 0,
            "patch_tc_calls": 0,
            "fp16_tc_calls": 0,
            "bf16_tc_calls": 0,
            "fp32_calls": 0,
            "int4_linear_calls": 0,
            "awq_scaled_calls": 0,
            "hadamard_rotated_rows": 0,
            "fused_activation_calls": 0,
            "mma_16x16x16_tiles": 0,
            "weight_bytes_actual_read": 0,
            "weight_bytes_fp32_baseline": 0,
            "weight_dram_reduction_vs_fp32": 1.0,
            "last_group_size": 0,
            "last_hadamard_block": 0,
            "last_act_mode": 0,
            "last_act_mode_name": "none",
            "last_effective_tc_mode": 0,
            "last_effective_tc_mode_name": "auto",
        }
    cnt = (ctypes.c_uint64 * 12)()
    prm = (ctypes.c_int * 4)()
    lib.cuda_vision_tc_get_stats(cnt, prm)
    act_wb = int(cnt[10])
    fp32_wb = int(cnt[11])
    act_code = int(prm[2])
    m_code = int(prm[3])
    return {
        "available": True,
        "linear_tc_calls": int(cnt[0]),
        "patch_tc_calls": int(cnt[1]),
        "fp16_tc_calls": int(cnt[2]),
        "bf16_tc_calls": int(cnt[3]),
        "fp32_calls": int(cnt[4]),
        "int4_linear_calls": int(cnt[5]),
        "awq_scaled_calls": int(cnt[6]),
        "hadamard_rotated_rows": int(cnt[7]),
        "fused_activation_calls": int(cnt[8]),
        "mma_16x16x16_tiles": int(cnt[9]),
        "weight_bytes_actual_read": act_wb,
        "weight_bytes_fp32_baseline": fp32_wb,
        "weight_dram_reduction_vs_fp32": round(float(fp32_wb) / float(max(1, act_wb)), 4) if fp32_wb > 0 else 1.0,
        "last_group_size": int(prm[0]),
        "last_hadamard_block": int(prm[1]),
        "last_act_mode": act_code,
        "last_act_mode_name": _VISION_ACT_NAMES.get(act_code, "none"),
        "last_effective_tc_mode": m_code,
        "last_effective_tc_mode_name": _NSA_MODE_NAMES.get(m_code, "auto"),
    }


def cuda_nsa_int4_reset_stats() -> None:
    lib = load_cuda_backend()
    if lib is not None and hasattr(lib, "cuda_nsa_int4_reset_stats"):
        lib.cuda_nsa_int4_reset_stats()


def cuda_nsa_int4_stats() -> dict:
    lib = load_cuda_backend()
    if lib is None or not hasattr(lib, "cuda_nsa_int4_get_stats"):
        return {
            "available": False,
            "int4_paged_decode_calls": 0,
            "hadamard_rotations": 0,
            "int4_kv_bytes_actual_read": 0,
            "fp16_nsa_kv_bytes_equiv": 0,
            "dense_fp16_kv_bytes_baseline": 0,
            "pool_resident_int4_bytes": 0,
            "pool_resident_fp16_bytes": 0,
            "int4_unpacked_vectors": 0,
            "dram_reduction_vs_dense_fp16": 1.0,
            "dram_reduction_vs_fp16_nsa": 1.0,
            "pool_capacity_gain_vs_fp16": 1.0,
            "last_use_hadamard": 0,
            "last_key_group_size": 0,
            "last_hadamard_block_dim": 0,
            "last_effective_tc_mode": 0,
            "last_effective_tc_mode_name": "auto",
        }
    cnt = (ctypes.c_uint64 * 8)()
    prm = (ctypes.c_int * 4)()
    lib.cuda_nsa_int4_get_stats(cnt, prm)
    act_i4 = int(cnt[2])
    eq_f16 = int(cnt[3])
    dns_f16 = int(cnt[4])
    res_i4 = int(cnt[5])
    res_f16 = int(cnt[6])
    m_code = int(prm[3])
    return {
        "available": True,
        "int4_paged_decode_calls": int(cnt[0]),
        "hadamard_rotations": int(cnt[1]),
        "int4_kv_bytes_actual_read": act_i4,
        "fp16_nsa_kv_bytes_equiv": eq_f16,
        "dense_fp16_kv_bytes_baseline": dns_f16,
        "pool_resident_int4_bytes": res_i4,
        "pool_resident_fp16_bytes": res_f16,
        "int4_unpacked_vectors": int(cnt[7]),
        "dram_reduction_vs_dense_fp16": round(float(dns_f16) / float(max(1, act_i4)), 4) if dns_f16 > 0 else 1.0,
        "dram_reduction_vs_fp16_nsa": round(float(eq_f16) / float(max(1, act_i4)), 4) if eq_f16 > 0 else 1.0,
        "pool_capacity_gain_vs_fp16": round(float(res_f16) / float(max(1, res_i4)), 4) if res_f16 > 0 else 1.0,
        "last_use_hadamard": int(prm[0]),
        "last_key_group_size": int(prm[1]),
        "last_hadamard_block_dim": int(prm[2]),
        "last_effective_tc_mode": m_code,
        "last_effective_tc_mode_name": _NSA_MODE_NAMES.get(m_code, "auto"),
    }


def cuda_runtime_stats():
    lib = load_cuda_backend()
    if lib is None:
        return {
            "available": False,
            "simulated": False,
            "integrated_uma": False,
            "uma_zero_copy": False,
            "uma_zero_copy_hits": 0,
            "device_count": 0,
            "current_device": -1,
            "cached_weight_count": 0,
            "cached_weight_bytes": 0,
            "h2d_transfers": 0,
            "d2h_transfers": 0,
            "library_path": None,
        }
    return {
        "available": bool(lib.cuda_backend_is_available()),
        "simulated": bool(lib.cuda_backend_is_simulated()),
        "integrated_uma": bool(lib.cuda_backend_is_integrated_uma()) if hasattr(lib, "cuda_backend_is_integrated_uma") else False,
        "uma_zero_copy": bool(lib.cuda_backend_get_uma_zero_copy()) if hasattr(lib, "cuda_backend_get_uma_zero_copy") else False,
        "uma_zero_copy_hits": int(lib.cuda_backend_uma_zero_copy_hits()) if hasattr(lib, "cuda_backend_uma_zero_copy_hits") else 0,
        "device_count": int(lib.cuda_backend_device_count()),
        "current_device": int(lib.cuda_backend_get_device()),
        "cached_weight_count": int(lib.cuda_backend_cached_weight_count()),
        "cached_weight_bytes": int(lib.cuda_backend_cached_weight_bytes()),
        "h2d_transfers": int(lib.cuda_backend_h2d_transfers()),
        "d2h_transfers": int(lib.cuda_backend_d2h_transfers()),
        "library_path": _CUDA_RAW_LIB_PATH,
    }


def pin_tensor_to_cuda(arr):
    lib = load_cuda_backend()
    if lib is None or not isinstance(arr, np.ndarray):
        return False
    if not arr.flags["C_CONTIGUOUS"] or arr.size == 0:
        return False
    return bool(lib.cuda_pin_static_tensor(ctypes.c_void_p(int(arr.ctypes.data)), ctypes.c_size_t(int(arr.nbytes))))


def unpin_tensor_from_cuda(arr):
    lib = load_cuda_backend()
    if lib is None or not isinstance(arr, np.ndarray):
        return
    if arr.size > 0:
        lib.cuda_unpin_static_tensor(ctypes.c_void_p(int(arr.ctypes.data)))


def normalize_device_spec(device):
    if device is None:
        return _DEFAULT_DEVICE, 0
    spec = str(device).strip().lower()
    if spec == "auto":
        return ("cuda", 0) if cuda_is_available() else ("cpu", 0)
    if spec == "cpu":
        return "cpu", 0
    if spec == "cuda":
        return "cuda", 0
    if spec.startswith("cuda:"):
        tail = spec.split(":", 1)[1]
        if not tail.isdigit():
            raise ValueError(f"Invalid CUDA device specification: {device!r}")
        return "cuda", int(tail)
    raise ValueError(f"Unsupported device specification {device!r}; expected 'cpu', 'cuda', 'cuda:<id>', or 'auto'")


def set_default_device(device):
    global _DEFAULT_DEVICE
    kind, dev_id = normalize_device_spec(device)
    if kind == "cuda":
        lib = load_cuda_backend()
        if lib is None or not lib.cuda_backend_is_available():
            raise RuntimeError("CUDA runtime backend (tensor_ops_cuda.so) is unavailable on this system")
        if not lib.cuda_backend_set_device(dev_id):
            raise RuntimeError(f"Failed to select CUDA device cuda:{dev_id}")
        _DEFAULT_DEVICE = f"cuda:{dev_id}" if dev_id > 0 else "cuda"
    else:
        _DEFAULT_DEVICE = "cpu"
    return _DEFAULT_DEVICE


def get_default_device():
    return _DEFAULT_DEVICE


def _args_use_supported_cuda_dtypes(args, ctensor_cls):
    for arg in args:
        if arg is None or getattr(arg, "_type_", None) is not ctensor_cls:
            continue
        if not bool(arg):
            continue
        if int(arg.contents.dtype) not in _CUDA_SUPPORTED_DTYPE_CODES:
            return False
    return True


class _CudaFuncProxy:
    def __init__(self, name, cuda_fn, cpu_fn, ctensor_cls):
        self._name = name
        self._cuda_fn = cuda_fn
        self._cpu_fn = cpu_fn
        self._ctensor_cls = ctensor_cls
        if getattr(cpu_fn, "argtypes", None) is not None:
            cuda_fn.argtypes = cpu_fn.argtypes
        if getattr(cpu_fn, "restype", None) is not None:
            cuda_fn.restype = cpu_fn.restype

    @property
    def argtypes(self):
        return self._cuda_fn.argtypes

    @argtypes.setter
    def argtypes(self, val):
        self._cuda_fn.argtypes = val
        if self._cpu_fn is not None:
            self._cpu_fn.argtypes = val

    @property
    def restype(self):
        return self._cuda_fn.restype

    @restype.setter
    def restype(self, val):
        self._cuda_fn.restype = val
        if self._cpu_fn is not None:
            self._cpu_fn.restype = val

    def __call__(self, *args):
        if self._name.endswith("_forward") and self._cpu_fn is not None:
            if not _args_use_supported_cuda_dtypes(args, self._ctensor_cls):
                return self._cpu_fn(*args)
        return self._cuda_fn(*args)


class _CudaCompositeLib:
    is_cuda_backend = True

    def __init__(self, cuda_lib, cpu_lib, ctensor_cls, device_id=0):
        self._cuda_lib = cuda_lib
        self._primary_lib = cuda_lib
        self._cpu_lib = cpu_lib
        self._ctensor_cls = ctensor_cls
        self.device_id = int(device_id)
        self._proxies = {}

    def __getattr__(self, name):
        if name in self._proxies:
            return self._proxies[name]
        has_cuda = hasattr(self._cuda_lib, name)
        has_cpu = hasattr(self._cpu_lib, name)
        if has_cuda and name.startswith("cuda_"):
            fn = getattr(self._cuda_lib, name)
            self._proxies[name] = fn
            return fn
        if has_cuda:
            cuda_fn = getattr(self._cuda_lib, name)
            cpu_fn = getattr(self._cpu_lib, name) if has_cpu else None
            proxy = _CudaFuncProxy(name, cuda_fn, cpu_fn, self._ctensor_cls)
            self._proxies[name] = proxy
            return proxy
        if has_cpu:
            fn = getattr(self._cpu_lib, name)
            self._proxies[name] = fn
            return fn
        raise AttributeError(f"Symbol {name!r} not found in CUDA or CPU backend library")


def get_backend_lib_for_device(device, cpu_lib, ctensor_cls):
    kind, dev_id = normalize_device_spec(device)
    if kind == "cpu":
        return cpu_lib, "cpu"
    cuda_lib = load_cuda_backend()
    if cuda_lib is None or not cuda_lib.cuda_backend_is_available():
        raise RuntimeError(
            "CUDA runtime backend (tensor_ops_cuda.so) is unavailable. "
            "Build it with `make cuda-runtime` (or `tools/commands/build_cuda_runtime.sh`)."
        )
    if not cuda_lib.cuda_backend_set_device(dev_id):
        raise RuntimeError(f"CUDA device cuda:{dev_id} is out of range (available={cuda_lib.cuda_backend_device_count()})")
    cache_key = (id(cuda_lib), id(cpu_lib), dev_id)
    if cache_key not in _COMPOSITE_CACHE:
        _COMPOSITE_CACHE[cache_key] = _CudaCompositeLib(cuda_lib, cpu_lib, ctensor_cls, device_id=dev_id)
    canonical = f"cuda:{dev_id}" if dev_id > 0 else "cuda"
    return _COMPOSITE_CACHE[cache_key], canonical
