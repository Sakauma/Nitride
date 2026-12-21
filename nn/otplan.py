from collections import OrderedDict
import ctypes
from pathlib import Path
import struct
import numpy as np

import nn
from nn import DTYPE_MAP, DTYPE_TO_NUMPY, Ops, Tensor, normalize_onnx_array_to_storage
from nn.c_graph_executor import CGraphArenaPlan, CGraphExecStep, try_compile_c_arena_plan
from nn.cuda_backend import get_backend_lib_for_device


OTPLAN_MAGIC = b"OTPLAN02"
OTPLAN_VERSION = 2

OTPLAN_STORAGE_EXTERNAL_IO = 0
OTPLAN_STORAGE_CONSTANT_BLOB = 1
OTPLAN_STORAGE_ARENA_POOL = 2
OTPLAN_STORAGE_DUMMY_EMPTY = 3
OTPLAN_STORAGE_PERSISTENT_STATE = 4
OTPLAN_STORAGE_PERSISTENT_KV_SEQ = 5
OTPLAN_STORAGE_AUTO_POS_IDS = 6
OTPLAN_STORAGE_KV_INPLACE_VIEW = 7
OTPLAN_STORAGE_PERSISTENT_PAGED_KV = 8

_CODE_TO_DTYPE = {v: k for k, v in DTYPE_MAP.items()}

_HEADER_STRUCT = struct.Struct("<8s8I3Q")
_IO_DESC_STRUCT = struct.Struct("<64s3i8iiQ")
_SLOT_DESC_STRUCT = struct.Struct("<2i8i2Q2iQ")


def _align64(offset: int) -> int:
    return (offset + 63) & ~63


def _pack_fixed_name(name: str) -> bytes:
    raw = name.encode("utf-8", errors="replace")[:63]
    return raw + b"\x00" * (64 - len(raw))


def _read_otplan_header_flags(plan_source: str | Path | bytes) -> int:
    try:
        if isinstance(plan_source, (bytes, bytearray, memoryview)):
            hdr = bytes(plan_source[:16])
        else:
            with Path(plan_source).expanduser().resolve().open("rb") as f:
                hdr = f.read(16)
        if len(hdr) >= 16 and hdr[:8] == OTPLAN_MAGIC:
            _, flags = struct.unpack_from("<2I", hdr, 8)
            return int(flags)
    except Exception:
        pass
    return 0


def _ptr_ranges_overlap(a0: int, na: int, b0: int, nb: int) -> bool:
    if na <= 0 or nb <= 0 or a0 == 0 or b0 == 0:
        return False
    return a0 < (b0 + nb) and b0 < (a0 + na)


def serialize_arena_plan_to_otplan(
    plan: CGraphArenaPlan,
    input_names: list[str],
    output_names: list[str],
    *,
    prefer_cuda: bool = False,
    state_pairs: dict | None = None,
    expose_state_outputs: bool = False,
) -> bytes:
    if len(input_names) != len(plan.input_slots) or len(output_names) != len(plan.output_slots):
        raise ValueError("Input/output names count mismatch with compiled CGraphArenaPlan")

    for s in range(plan.num_slots):
        shp = plan.slot_shapes[s]
        if shp is not None and len(shp) > 8:
            raise ValueError(f"Slot {s} rank {len(shp)} exceeds .otplan maximum rank 8")

    state_cfg = dict(state_pairs or {})
    name_to_in_slot = dict(zip(input_names, plan.input_slots))
    name_to_out_slot = dict(zip(output_names, plan.output_slots))

    state_slot_map: dict[int, tuple[int, int]] = {}
    hidden_state_outputs: set[str] = set()
    for past_name, raw_spec in state_cfg.items():
        if past_name not in name_to_in_slot:
            raise ValueError(f"Unknown state input name {past_name!r} in state_pairs")
        spec = {"next_output": raw_spec} if isinstance(raw_spec, str) else dict(raw_spec)
        kind_s = str(spec.get("kind", "state")).lower()
        if kind_s == "auto_pos_ids":
            kind_code = OTPLAN_STORAGE_AUTO_POS_IDS
        elif kind_s == "kv_seq":
            kind_code = OTPLAN_STORAGE_PERSISTENT_KV_SEQ
        elif kind_s == "paged_kv":
            kind_code = OTPLAN_STORAGE_PERSISTENT_PAGED_KV
        else:
            kind_code = OTPLAN_STORAGE_PERSISTENT_STATE
        next_out = spec.get("next_output")
        if next_out:
            if next_out not in name_to_out_slot:
                raise ValueError(f"Unknown state next_output {next_out!r} in state_pairs")
            pres_slot = int(name_to_out_slot[next_out])
            if not expose_state_outputs:
                hidden_state_outputs.add(next_out)
        else:
            pres_slot = 0xFFFFFFFF
        max_seq = int(spec.get("max_seq_len", 0))
        packed_meta = ((max_seq & 0xFFFFFFFF) << 32) | (pres_slot & 0xFFFFFFFF)
        state_slot_map[int(name_to_in_slot[past_name])] = (kind_code, packed_meta)

    ext_inputs = [(na, int(s)) for na, s in zip(input_names, plan.input_slots) if na not in state_cfg]
    ext_outputs = [(na, int(s)) for na, s in zip(output_names, plan.output_slots) if na not in hidden_state_outputs]

    arena_caps = [int(buf.nbytes) for buf in plan.arena_buffers]
    extra_slot_arena: dict[int, int] = {}
    for out_na in hidden_state_outputs:
        oslot = int(name_to_out_slot[out_na])
        if oslot not in plan.const_arrays and oslot not in plan.slot_to_arena_id and oslot not in extra_slot_arena:
            shp = plan.slot_shapes[oslot]
            dt = plan.slot_dtypes[oslot]
            ec = 1
            for d in shp:
                ec *= int(d)
            nb = max(64, ec * int(np.dtype(DTYPE_TO_NUMPY[dt]).itemsize))
            extra_slot_arena[oslot] = len(arena_caps)
            arena_caps.append(nb)

    num_arena = len(arena_caps)
    total_arena_bytes = int(sum(arena_caps))
    unpooled_bytes = int(plan.stats.get("unpooled_intermediate_bytes", 0))

    const_chunks: list[bytes] = []
    const_offsets: dict[int, int] = {}
    cur_const_off = 0
    for s in sorted(plan.const_arrays.keys()):
        arr = np.ascontiguousarray(plan.const_arrays[s])
        raw = arr.tobytes()
        pad_len = _align64(cur_const_off) - cur_const_off
        if pad_len > 0:
            const_chunks.append(b"\x00" * pad_len)
            cur_const_off += pad_len
        const_offsets[s] = cur_const_off
        const_chunks.append(raw)
        cur_const_off += len(raw)
    const_blob = b"".join(const_chunks)

    in_slot_set = {s for _, s in ext_inputs}
    out_slot_set = {s for _, s in ext_outputs}

    def pack_io_desc(name: str, slot_idx: int) -> bytes:
        shp = plan.slot_shapes[slot_idx]
        dt = plan.slot_dtypes[slot_idx]
        ndim = len(shp)
        padded_shp = list(shp) + [0] * (8 - ndim)
        elem_cnt = 1
        for d in shp:
            elem_cnt *= int(d)
        nbytes = elem_cnt * int(np.dtype(DTYPE_TO_NUMPY[dt]).itemsize)
        return _IO_DESC_STRUCT.pack(
            _pack_fixed_name(name),
            int(slot_idx),
            int(DTYPE_MAP[dt]),
            int(ndim),
            *padded_shp,
            0,
            int(nbytes),
        )

    io_parts = [pack_io_desc(na, s) for na, s in ext_inputs]
    io_parts.extend(pack_io_desc(na, s) for na, s in ext_outputs)
    arena_part = struct.pack(f"<{num_arena}Q", *arena_caps) if num_arena > 0 else b""

    slot_parts = []
    for s in range(plan.num_slots):
        shp = plan.slot_shapes[s]
        dt = plan.slot_dtypes[s]
        if shp is None or dt is None:
            slot_parts.append(
                _SLOT_DESC_STRUCT.pack(0, 0, *([0] * 8), 0, 0, OTPLAN_STORAGE_DUMMY_EMPTY, -1, 0)
            )
            continue
        ndim = len(shp)
        padded_shp = list(shp) + [0] * (8 - ndim)
        elem_cnt = 1
        for d in shp:
            elem_cnt *= int(d)
        nbytes = elem_cnt * int(np.dtype(DTYPE_TO_NUMPY[dt]).itemsize)

        if s in state_slot_map:
            kind, coff = state_slot_map[s]
            aid = -1
        elif s in plan.const_arrays:
            kind = OTPLAN_STORAGE_CONSTANT_BLOB
            aid = -1
            coff = const_offsets[s]
        elif s in in_slot_set or s in out_slot_set:
            kind = OTPLAN_STORAGE_EXTERNAL_IO
            aid = -1
            coff = 0
        elif s in plan.slot_to_arena_id:
            kind = OTPLAN_STORAGE_ARENA_POOL
            aid = int(plan.slot_to_arena_id[s])
            coff = 0
        elif s in extra_slot_arena:
            kind = OTPLAN_STORAGE_ARENA_POOL
            aid = int(extra_slot_arena[s])
            coff = 0
        else:
            kind = OTPLAN_STORAGE_DUMMY_EMPTY
            aid = -1
            coff = 0

        slot_parts.append(
            _SLOT_DESC_STRUCT.pack(
                int(DTYPE_MAP[dt]),
                int(ndim),
                *padded_shp,
                int(elem_cnt),
                int(nbytes),
                int(kind),
                int(aid),
                int(coff),
            )
        )

    if plan.num_steps > 0:
        steps_bytes = ctypes.string_at(
            ctypes.addressof(plan.steps_arr),
            plan.num_steps * ctypes.sizeof(CGraphExecStep),
        )
    else:
        steps_bytes = b""

    flags = (1 if prefer_cuda else 0) | (2 if state_slot_map else 0)
    hdr = _HEADER_STRUCT.pack(
        OTPLAN_MAGIC,
        OTPLAN_VERSION,
        flags,
        int(plan.num_slots),
        int(plan.num_steps),
        len(ext_inputs),
        len(ext_outputs),
        num_arena,
        0,
        len(const_blob),
        total_arena_bytes,
        unpooled_bytes,
    )

    prefix = b"".join([hdr, *io_parts, arena_part, *slot_parts, steps_bytes])
    pad_before_const = _align64(len(prefix)) - len(prefix)
    return prefix + (b"\x00" * pad_before_const) + const_blob


def export_graph_to_otplan(
    graph: "nn.Graph",
    output_path: str | Path,
    *sample_inputs: Tensor,
    prefer_cuda: bool | None = None,
    state_pairs: dict | None = None,
    expose_state_outputs: bool = False,
) -> dict:
    if len(sample_inputs) != len(graph.input_name):
        raise ValueError(
            f"export_otplan requires {len(graph.input_name)} sample Tensor inputs matching {graph.input_name}, got {len(sample_inputs)}"
        )
    if getattr(graph, "_compiled_output_names", None) != tuple(graph.output_name):
        graph._compile_execution_plan()

    is_cuda = (
        bool(prefer_cuda)
        if prefer_cuda is not None
        else str(getattr(graph, "device", "cpu")).startswith("cuda")
    )
    plan = try_compile_c_arena_plan(
        graph._optimized_exec_ops,
        graph._edge_to_slot,
        graph._input_slots,
        graph._output_slots,
        graph._const_slot_template,
        nn._UNBOUND_SLOT,
        sample_inputs,
        is_cuda=is_cuda,
    )
    if plan is None:
        raise RuntimeError(
            "Graph contains dynamic/Python-only operators not eligible for standalone zero-Python .otplan serialization"
        )

    raw_bytes = serialize_arena_plan_to_otplan(
        plan,
        list(graph.input_name),
        list(graph.output_name),
        prefer_cuda=is_cuda,
        state_pairs=state_pairs,
        expose_state_outputs=expose_state_outputs,
    )
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_bytes(raw_bytes)
    return {
        "path": str(out_file),
        "file_bytes": len(raw_bytes),
        "num_steps": plan.num_steps,
        "num_slots": plan.num_slots,
        "num_state_bindings": len(state_pairs or {}),
        "arena_stats": dict(plan.stats),
    }


def _configure_otplan_c_abi(lib):
    if getattr(lib, "_otplan_abi_ready", False):
        return lib
    lib.otplan_load_file.argtypes = [ctypes.c_char_p]
    lib.otplan_load_file.restype = ctypes.c_void_p
    lib.otplan_load_buffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.otplan_load_buffer.restype = ctypes.c_void_p
    lib.otplan_destroy.argtypes = [ctypes.c_void_p]
    lib.otplan_destroy.restype = None
    lib.otplan_num_inputs.argtypes = [ctypes.c_void_p]
    lib.otplan_num_inputs.restype = ctypes.c_int
    lib.otplan_num_outputs.argtypes = [ctypes.c_void_p]
    lib.otplan_num_outputs.restype = ctypes.c_int
    lib.otplan_num_steps.argtypes = [ctypes.c_void_p]
    lib.otplan_num_steps.restype = ctypes.c_int
    lib.otplan_arena_bytes.argtypes = [ctypes.c_void_p]
    lib.otplan_arena_bytes.restype = ctypes.c_size_t
    lib.otplan_unpooled_bytes.argtypes = [ctypes.c_void_p]
    lib.otplan_unpooled_bytes.restype = ctypes.c_size_t
    lib.otplan_input_name.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.otplan_input_name.restype = ctypes.c_char_p
    lib.otplan_output_name.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.otplan_output_name.restype = ctypes.c_char_p
    lib.otplan_input_meta.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.otplan_input_meta.restype = ctypes.c_int
    lib.otplan_output_meta.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.otplan_output_meta.restype = ctypes.c_int
    lib.otplan_execute.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.otplan_execute.restype = ctypes.c_int
    if hasattr(lib, "otplan_is_mmapped"):
        lib.otplan_is_mmapped.argtypes = [ctypes.c_void_p]
        lib.otplan_is_mmapped.restype = ctypes.c_int
    if hasattr(lib, "otplan_reset_state"):
        lib.otplan_reset_state.argtypes = [ctypes.c_void_p]
        lib.otplan_reset_state.restype = ctypes.c_int
    if hasattr(lib, "otplan_state_seq_len"):
        lib.otplan_state_seq_len.argtypes = [ctypes.c_void_p]
        lib.otplan_state_seq_len.restype = ctypes.c_int
    if hasattr(lib, "otplan_uma_session_pool_active"):
        lib.otplan_uma_session_pool_active.argtypes = [ctypes.c_void_p]
        lib.otplan_uma_session_pool_active.restype = ctypes.c_int
    if hasattr(lib, "otplan_uma_ro_fallback_used"):
        lib.otplan_uma_ro_fallback_used.argtypes = [ctypes.c_void_p]
        lib.otplan_uma_ro_fallback_used.restype = ctypes.c_int
    if hasattr(lib, "otplan_kv_inplace_active"):
        lib.otplan_kv_inplace_active.argtypes = [ctypes.c_void_p]
        lib.otplan_kv_inplace_active.restype = ctypes.c_int
    if hasattr(lib, "otplan_set_trt_shim_path"):
        lib.otplan_set_trt_shim_path.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.otplan_set_trt_shim_path.restype = None
    if hasattr(lib, "otplan_dynamic_query_is_readonly"):
        lib.otplan_dynamic_query_is_readonly.argtypes = []
        lib.otplan_dynamic_query_is_readonly.restype = ctypes.c_int
    if hasattr(lib, "otplan_execute_dynamic"):
        lib.otplan_execute_dynamic.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.otplan_execute_dynamic.restype = ctypes.c_int
    if hasattr(lib, "otplan_set_state_seq_len"):
        lib.otplan_set_state_seq_len.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.otplan_set_state_seq_len.restype = ctypes.c_int
    if hasattr(lib, "otplan_evict_kv_window"):
        lib.otplan_evict_kv_window.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.otplan_evict_kv_window.restype = ctypes.c_int
    if hasattr(lib, "otplan_cuda_graph_captured"):
        lib.otplan_cuda_graph_captured.argtypes = [ctypes.c_void_p]
        lib.otplan_cuda_graph_captured.restype = ctypes.c_int
    if hasattr(lib, "otplan_cuda_graph_launches"):
        lib.otplan_cuda_graph_launches.argtypes = [ctypes.c_void_p]
        lib.otplan_cuda_graph_launches.restype = ctypes.c_int
    if hasattr(lib, "otplan_cuda_graph_captures"):
        lib.otplan_cuda_graph_captures.argtypes = [ctypes.c_void_p]
        lib.otplan_cuda_graph_captures.restype = ctypes.c_int
    if hasattr(lib, "otplan_step_decode_sample"):
        lib.otplan_step_decode_sample.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.otplan_step_decode_sample.restype = ctypes.c_int
    if hasattr(lib, "otplan_step_decode_sample_masked"):
        lib.otplan_step_decode_sample_masked.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.otplan_step_decode_sample_masked.restype = ctypes.c_int
    if hasattr(lib, "otplan_kv_bytes_per_token"):
        lib.otplan_kv_bytes_per_token.argtypes = [ctypes.c_void_p]
        lib.otplan_kv_bytes_per_token.restype = ctypes.c_size_t
    if hasattr(lib, "otplan_export_kv_prefix"):
        lib.otplan_export_kv_prefix.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
        lib.otplan_export_kv_prefix.restype = ctypes.c_int
    if hasattr(lib, "otplan_import_kv_prefix"):
        lib.otplan_import_kv_prefix.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
        lib.otplan_import_kv_prefix.restype = ctypes.c_int
    if hasattr(lib, "otplan_clone_workspace"):
        lib.otplan_clone_workspace.argtypes = [ctypes.c_void_p]
        lib.otplan_clone_workspace.restype = ctypes.c_void_p
    if hasattr(lib, "otplan_workspace_clone_holds_weights"):
        lib.otplan_workspace_clone_holds_weights.argtypes = []
        lib.otplan_workspace_clone_holds_weights.restype = ctypes.c_int
    if hasattr(lib, "otplan_export_kv_range"):
        lib.otplan_export_kv_range.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
        lib.otplan_export_kv_range.restype = ctypes.c_int
    if hasattr(lib, "otplan_import_kv_range"):
        lib.otplan_import_kv_range.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
        lib.otplan_import_kv_range.restype = ctypes.c_int
    if hasattr(lib, "otlora_load_file"):
        lib.otlora_load_file.argtypes = [ctypes.c_char_p]
        lib.otlora_load_file.restype = ctypes.c_void_p
    if hasattr(lib, "otlora_load_buffer"):
        lib.otlora_load_buffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.otlora_load_buffer.restype = ctypes.c_void_p
    if hasattr(lib, "otlora_destroy"):
        lib.otlora_destroy.argtypes = [ctypes.c_void_p]
        lib.otlora_destroy.restype = None
    if hasattr(lib, "otlora_num_entries"):
        lib.otlora_num_entries.argtypes = [ctypes.c_void_p]
        lib.otlora_num_entries.restype = ctypes.c_int
    if hasattr(lib, "otplan_attach_lora"):
        lib.otplan_attach_lora.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float]
        lib.otplan_attach_lora.restype = ctypes.c_int
    if hasattr(lib, "otplan_detach_lora"):
        lib.otplan_detach_lora.argtypes = [ctypes.c_void_p]
        lib.otplan_detach_lora.restype = ctypes.c_int
    if hasattr(lib, "otplan_active_lora_entries"):
        lib.otplan_active_lora_entries.argtypes = [ctypes.c_void_p]
        lib.otplan_active_lora_entries.restype = ctypes.c_int
    if hasattr(lib, "otplan_hibernate"):
        lib.otplan_hibernate.argtypes = [ctypes.c_void_p]
        lib.otplan_hibernate.restype = ctypes.c_int
    if hasattr(lib, "otplan_wake"):
        lib.otplan_wake.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.otplan_wake.restype = ctypes.c_int
    if hasattr(lib, "otplan_is_hibernated"):
        lib.otplan_is_hibernated.argtypes = [ctypes.c_void_p]
        lib.otplan_is_hibernated.restype = ctypes.c_int
    if hasattr(lib, "otplan_footprint_bytes"):
        lib.otplan_footprint_bytes.argtypes = [ctypes.c_void_p]
        lib.otplan_footprint_bytes.restype = ctypes.c_size_t
    if hasattr(lib, "otplan_active_resident_bytes"):
        lib.otplan_active_resident_bytes.argtypes = [ctypes.c_void_p]
        lib.otplan_active_resident_bytes.restype = ctypes.c_size_t
    if hasattr(lib, "otplan_recurrent_state_bytes"):
        lib.otplan_recurrent_state_bytes.argtypes = [ctypes.c_void_p]
        lib.otplan_recurrent_state_bytes.restype = ctypes.c_size_t
    if hasattr(lib, "otplan_export_recurrent_state"):
        lib.otplan_export_recurrent_state.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.otplan_export_recurrent_state.restype = ctypes.c_int
    if hasattr(lib, "otplan_import_recurrent_state"):
        lib.otplan_import_recurrent_state.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.otplan_import_recurrent_state.restype = ctypes.c_int
    lib._otplan_abi_ready = True
    return lib


class OTLoraAdapter:
    def __init__(self, lora_source: str | Path | bytes, *, device: str = "cpu"):
        cpu_lib = Ops._get_lib()
        target_lib, canonical = get_backend_lib_for_device(device, cpu_lib, nn.CTensor)
        raw_lib = getattr(target_lib, "_primary_lib", target_lib)
        self._lib = _configure_otplan_c_abi(raw_lib)
        self.device = canonical
        self._handle = None
        if isinstance(lora_source, (bytes, bytearray, memoryview)):
            raw = bytes(lora_source)
            buf = (ctypes.c_char * len(raw)).from_buffer_copy(raw)
            self._handle = self._lib.otlora_load_buffer(ctypes.cast(buf, ctypes.c_void_p), ctypes.c_size_t(len(raw)))
        else:
            pb = str(Path(lora_source).expanduser().resolve()).encode("utf-8")
            self._handle = self._lib.otlora_load_file(pb)
        if not self._handle:
            raise RuntimeError(f"Failed to load .otlora adapter (device={self.device})")

    @property
    def num_entries(self) -> int:
        if not self._handle or not hasattr(self._lib, "otlora_num_entries"):
            return 0
        return int(self._lib.otlora_num_entries(self._handle))

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.otlora_destroy(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class OTPlanSession:
    def __init__(self, plan_source: str | Path | bytes, *, device: str = "cpu"):
        cpu_lib = Ops._get_lib()
        target_lib, canonical = get_backend_lib_for_device(device, cpu_lib, nn.CTensor)
        raw_lib = getattr(target_lib, "_primary_lib", target_lib)
        self._lib = _configure_otplan_c_abi(raw_lib)
        self.device = canonical
        self._handle = None
        self._plan_flags = _read_otplan_header_flags(plan_source)

        if isinstance(plan_source, (bytes, bytearray, memoryview)):
            raw = bytes(plan_source)
            buf = (ctypes.c_char * len(raw)).from_buffer_copy(raw)
            self._handle = self._lib.otplan_load_buffer(ctypes.cast(buf, ctypes.c_void_p), ctypes.c_size_t(len(raw)))
        else:
            p_bytes = str(Path(plan_source).expanduser().resolve()).encode("utf-8")
            self._handle = self._lib.otplan_load_file(p_bytes)

        if not self._handle:
            raise RuntimeError(f"Failed to load .otplan into native C runtime (device={self.device})")

        self.num_inputs = int(self._lib.otplan_num_inputs(self._handle))
        self.num_outputs = int(self._lib.otplan_num_outputs(self._handle))
        self.num_steps = int(self._lib.otplan_num_steps(self._handle))
        self.arena_bytes = int(self._lib.otplan_arena_bytes(self._handle))
        self.unpooled_bytes = int(self._lib.otplan_unpooled_bytes(self._handle))

        self.input_specs = [self._query_meta(i, is_input=True) for i in range(self.num_inputs)]
        self.output_specs = [self._query_meta(o, is_input=False) for o in range(self.num_outputs)]
        self._in_ptrs = (ctypes.c_void_p * max(1, self.num_inputs))()
        self._out_ptrs = (ctypes.c_void_p * max(1, self.num_outputs))()
        self._dummy = (ctypes.c_uint64 * 1)(0)

    @property
    def input_names(self) -> list[str]:
        return [sp["name"] for sp in self.input_specs]

    @property
    def output_names(self) -> list[str]:
        return [sp["name"] for sp in self.output_specs]

    @property
    def active_lora_entries(self) -> int:
        if not self._handle or not hasattr(self._lib, "otplan_active_lora_entries"):
            return 0
        return int(self._lib.otplan_active_lora_entries(self._handle))

    def attach_lora(self, lora: OTLoraAdapter | str | Path, scale: float = 1.0) -> OTLoraAdapter:
        if not self._handle or not hasattr(self._lib, "otplan_attach_lora"):
            raise RuntimeError("Backend does not support otplan_attach_lora")
        adapter = lora if isinstance(lora, OTLoraAdapter) else OTLoraAdapter(lora, device=self.device)
        if not self._lib.otplan_attach_lora(self._handle, adapter._handle, float(scale)):
            raise RuntimeError("otplan_attach_lora failed")
        self._attached_lora = adapter
        return adapter

    def detach_lora(self) -> None:
        if self._handle and hasattr(self._lib, "otplan_detach_lora"):
            self._lib.otplan_detach_lora(self._handle)
        self._attached_lora = None

    def clone_workspace(self) -> "OTPlanSession":
        if not self._handle or not hasattr(self._lib, "otplan_clone_workspace"):
            raise RuntimeError("Backend does not support otplan_clone_workspace")
        holds_weights = getattr(self._lib, "otplan_workspace_clone_holds_weights", None)
        if holds_weights is None or not bool(holds_weights()):
            raise RuntimeError(
                "Backend does not confirm independent shared-weight lifetime for clone_workspace"
            )
        ch = self._lib.otplan_clone_workspace(self._handle)
        if not ch:
            raise RuntimeError("otplan_clone_workspace failed")
        inst = object.__new__(OTPlanSession)
        inst._lib = self._lib
        inst.device = self.device
        inst._handle = ch
        inst._plan_flags = getattr(self, "_plan_flags", 0)
        inst._attached_lora = getattr(self, "_attached_lora", None)
        inst.num_inputs = self.num_inputs
        inst.num_outputs = self.num_outputs
        inst.num_steps = self.num_steps
        inst.arena_bytes = self.arena_bytes
        inst.unpooled_bytes = self.unpooled_bytes
        inst.input_specs = list(self.input_specs)
        inst.output_specs = list(self.output_specs)
        inst._in_ptrs = (ctypes.c_void_p * max(1, self.num_inputs))()
        inst._out_ptrs = (ctypes.c_void_p * max(1, self.num_outputs))()
        inst._dummy = (ctypes.c_uint64 * 1)(0)
        return inst

    def export_kv_range(self, start_token: int, num_tokens: int) -> bytes:
        if not self._handle or not hasattr(self._lib, "otplan_export_kv_range"):
            raise RuntimeError("Backend does not support otplan_export_kv_range")
        bpt = self.kv_bytes_per_token
        total_b = int(num_tokens) * bpt
        if total_b == 0:
            return b""
        buf = (ctypes.c_uint8 * total_b)()
        if not self._lib.otplan_export_kv_range(self._handle, int(start_token), int(num_tokens), ctypes.cast(buf, ctypes.c_void_p), ctypes.c_size_t(total_b)):
            raise RuntimeError("otplan_export_kv_range failed")
        return bytes(buf)

    def import_kv_range(self, dst_start_token: int, num_tokens: int, new_total_seq: int, blob: bytes | bytearray | memoryview) -> None:
        if not self._handle or not hasattr(self._lib, "otplan_import_kv_range"):
            raise RuntimeError("Backend does not support otplan_import_kv_range")
        raw = bytes(blob)
        buf = (ctypes.c_char * max(1, len(raw))).from_buffer_copy(raw if raw else b"\x00")
        if not self._lib.otplan_import_kv_range(self._handle, int(dst_start_token), int(num_tokens), int(new_total_seq), ctypes.cast(buf, ctypes.c_void_p), ctypes.c_size_t(len(raw))):
            raise RuntimeError("otplan_import_kv_range failed")

    @property
    def is_mmapped(self) -> bool:
        if not self._handle or not hasattr(self._lib, "otplan_is_mmapped"):
            return False
        return bool(self._lib.otplan_is_mmapped(self._handle))

    @property
    def is_hibernated(self) -> bool:
        if not self._handle or not hasattr(self._lib, "otplan_is_hibernated"):
            return False
        return bool(self._lib.otplan_is_hibernated(self._handle))

    @property
    def footprint_bytes(self) -> int:
        if not self._handle or not hasattr(self._lib, "otplan_footprint_bytes"):
            return int(self.arena_bytes)
        return int(self._lib.otplan_footprint_bytes(self._handle))

    @property
    def active_resident_bytes(self) -> int:
        if not self._handle or not hasattr(self._lib, "otplan_active_resident_bytes"):
            return 0 if self.is_hibernated else int(self.arena_bytes)
        return int(self._lib.otplan_active_resident_bytes(self._handle))

    def hibernate(self) -> None:
        if not self._handle or not hasattr(self._lib, "otplan_hibernate"):
            raise RuntimeError("Backend does not support otplan_hibernate")
        if not self._lib.otplan_hibernate(self._handle):
            raise RuntimeError("otplan_hibernate failed")

    def wake(self, prefetch: bool = True) -> None:
        if not self._handle or not hasattr(self._lib, "otplan_wake"):
            raise RuntimeError("Backend does not support otplan_wake")
        if not self._lib.otplan_wake(self._handle, 1 if prefetch else 0):
            raise RuntimeError("otplan_wake failed")

    @property
    def uma_session_pool_active(self) -> bool:
        if not self._handle or not hasattr(self._lib, "otplan_uma_session_pool_active"):
            return False
        return bool(self._lib.otplan_uma_session_pool_active(self._handle))

    @property
    def uma_ro_fallback_used(self) -> bool:
        if not self._handle or not hasattr(self._lib, "otplan_uma_ro_fallback_used"):
            return False
        return bool(self._lib.otplan_uma_ro_fallback_used(self._handle))

    @property
    def kv_inplace_active(self) -> bool:
        if not self._handle or not hasattr(self._lib, "otplan_kv_inplace_active"):
            return False
        return bool(self._lib.otplan_kv_inplace_active(self._handle))

    @property
    def state_seq_len(self) -> int:
        if not self._handle or not hasattr(self._lib, "otplan_state_seq_len"):
            return 0
        return int(self._lib.otplan_state_seq_len(self._handle))

    @property
    def cuda_graph_captured(self) -> bool:
        if not self._handle or not hasattr(self._lib, "otplan_cuda_graph_captured"):
            return False
        return bool(self._lib.otplan_cuda_graph_captured(self._handle))

    @property
    def cuda_graph_launches(self) -> int:
        if not self._handle or not hasattr(self._lib, "otplan_cuda_graph_launches"):
            return 0
        return int(self._lib.otplan_cuda_graph_launches(self._handle))

    @property
    def cuda_graph_captures(self) -> int:
        if not self._handle or not hasattr(self._lib, "otplan_cuda_graph_captures"):
            return 0
        return int(self._lib.otplan_cuda_graph_captures(self._handle))

    @property
    def kv_bytes_per_token(self) -> int:
        if not self._handle or not hasattr(self._lib, "otplan_kv_bytes_per_token"):
            return 0
        return int(self._lib.otplan_kv_bytes_per_token(self._handle))

    @property
    def recurrent_state_bytes(self) -> int:
        if not self._handle or not hasattr(self._lib, "otplan_recurrent_state_bytes"):
            return 0
        return int(self._lib.otplan_recurrent_state_bytes(self._handle))

    def export_recurrent_state(self) -> bytes:
        if not self._handle or not hasattr(self._lib, "otplan_export_recurrent_state"):
            raise RuntimeError("Backend does not support otplan_export_recurrent_state")
        nb = self.recurrent_state_bytes
        if nb == 0:
            return b""
        buf = (ctypes.c_uint8 * nb)()
        if not self._lib.otplan_export_recurrent_state(self._handle, ctypes.cast(buf, ctypes.c_void_p), ctypes.c_size_t(nb)):
            raise RuntimeError("otplan_export_recurrent_state failed")
        return bytes(buf)

    def import_recurrent_state(self, blob: bytes | bytearray | memoryview) -> None:
        if not self._handle or not hasattr(self._lib, "otplan_import_recurrent_state"):
            raise RuntimeError("Backend does not support otplan_import_recurrent_state")
        raw = bytes(blob)
        nb = self.recurrent_state_bytes
        if len(raw) != nb:
            raise ValueError(f"Recurrent state byte length {len(raw)} != {nb}")
        if nb == 0:
            return
        buf = (ctypes.c_char * len(raw)).from_buffer_copy(raw)
        if not self._lib.otplan_import_recurrent_state(self._handle, ctypes.cast(buf, ctypes.c_void_p), ctypes.c_size_t(len(raw))):
            raise RuntimeError("otplan_import_recurrent_state failed")

    def export_kv_prefix(self, num_tokens: int | None = None) -> bytes:
        if not self._handle or not hasattr(self._lib, "otplan_export_kv_prefix"):
            raise RuntimeError("Backend does not support otplan_export_kv_prefix")
        n_tok = self.state_seq_len if num_tokens is None else int(num_tokens)
        if n_tok < 0 or n_tok > self.state_seq_len:
            raise ValueError(f"Invalid num_tokens={n_tok} for state_seq_len={self.state_seq_len}")
        bpt = self.kv_bytes_per_token
        total_b = n_tok * bpt
        if total_b == 0:
            return b""
        buf = (ctypes.c_uint8 * total_b)()
        ok = self._lib.otplan_export_kv_prefix(self._handle, n_tok, ctypes.cast(buf, ctypes.c_void_p), ctypes.c_size_t(total_b))
        if not ok:
            raise RuntimeError(f"otplan_export_kv_prefix({n_tok}) failed")
        return bytes(buf)

    def import_kv_prefix(self, num_tokens: int, blob: bytes | bytearray | memoryview) -> None:
        if not self._handle or not hasattr(self._lib, "otplan_import_kv_prefix"):
            raise RuntimeError("Backend does not support otplan_import_kv_prefix")
        n_tok = int(num_tokens)
        raw = bytes(blob)
        bpt = self.kv_bytes_per_token
        if n_tok < 0 or len(raw) != n_tok * bpt:
            raise ValueError(f"KV prefix byte length {len(raw)} != {n_tok} * {bpt}")
        if n_tok == 0:
            self.reset_state()
            return
        buf = (ctypes.c_char * len(raw)).from_buffer_copy(raw)
        ok = self._lib.otplan_import_kv_prefix(self._handle, n_tok, ctypes.cast(buf, ctypes.c_void_p), ctypes.c_size_t(len(raw)))
        if not ok:
            raise RuntimeError(f"otplan_import_kv_prefix({n_tok}) failed")

    def save_kv_snapshot(self, path: str | Path, token_ids, *, num_tokens: int | None = None) -> dict:
        toks = [int(t) for t in np.asarray(token_ids, dtype=np.int64).reshape(-1).tolist()]
        n_tok = len(toks) if num_tokens is None else int(num_tokens)
        if n_tok < 0 or n_tok > len(toks):
            raise ValueError("num_tokens exceeds token_ids length")
        toks = toks[:n_tok]
        bpt = self.kv_bytes_per_token
        blob = self.export_kv_prefix(n_tok) if (bpt > 0 and n_tok > 0) else b""
        rec_b = self.recurrent_state_bytes
        tok_bytes = np.asarray(toks, dtype="<i4").tobytes()
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if rec_b > 0:
            if n_tok != self.state_seq_len:
                raise ValueError("Hybrid recurrent snapshot requires num_tokens == session.state_seq_len")
            rec_blob = self.export_recurrent_state()
            hdr = struct.pack("<8sIIQQQ", b"OTKV02\x00\x00", 2, n_tok, bpt, len(blob), len(rec_blob))
            with out_p.open("wb") as f:
                f.write(hdr)
                f.write(tok_bytes)
                f.write(blob)
                f.write(rec_blob)
            return {
                "path": str(out_p),
                "num_tokens": n_tok,
                "kv_bytes": len(blob),
                "recurrent_bytes": len(rec_blob),
                "file_bytes": 40 + len(tok_bytes) + len(blob) + len(rec_blob),
            }
        hdr = struct.pack("<8sIIQQ", b"OTKV01\x00\x00", 1, n_tok, bpt, len(blob))
        with out_p.open("wb") as f:
            f.write(hdr)
            f.write(tok_bytes)
            f.write(blob)
        return {"path": str(out_p), "num_tokens": n_tok, "kv_bytes": len(blob), "file_bytes": 32 + len(tok_bytes) + len(blob)}

    def load_kv_snapshot(self, path: str | Path) -> list[int]:
        raw = Path(path).read_bytes()
        if len(raw) < 32:
            raise ValueError("Truncated .otkv snapshot header")
        magic = raw[:8]
        if magic == b"OTKV02\x00\x00":
            if len(raw) < 40:
                raise ValueError("Truncated .otkv v2 snapshot header")
            _, ver, n_tok, bpt, kv_len, rec_len = struct.unpack_from("<8sIIQQQ", raw, 0)
            if ver != 2:
                raise ValueError("Invalid .otkv v2 snapshot version")
            if int(bpt) != self.kv_bytes_per_token or int(rec_len) != self.recurrent_state_bytes:
                raise ValueError("Snapshot KV or recurrent byte size mismatch")
            tok_end = 40 + int(n_tok) * 4
            if len(raw) < tok_end + int(kv_len) + int(rec_len):
                raise ValueError("Truncated .otkv v2 snapshot payload")
            toks = np.frombuffer(raw, dtype="<i4", count=int(n_tok), offset=40).astype(int).tolist()
            kv_blob = raw[tok_end : tok_end + int(kv_len)]
            rec_blob = raw[tok_end + int(kv_len) : tok_end + int(kv_len) + int(rec_len)]
            if self.kv_bytes_per_token > 0 and int(n_tok) > 0:
                self.import_kv_prefix(int(n_tok), kv_blob)
            else:
                self.reset_state()
                self.set_state_seq_len(int(n_tok))
            if int(rec_len) > 0:
                self.import_recurrent_state(rec_blob)
            return toks
        magic, ver, n_tok, bpt, kv_len = struct.unpack_from("<8sIIQQ", raw, 0)
        if magic != b"OTKV01\x00\x00" or ver != 1:
            raise ValueError("Invalid .otkv snapshot magic or version")
        if int(bpt) != self.kv_bytes_per_token:
            raise ValueError(f"Snapshot kv_bytes_per_token={bpt} != session {self.kv_bytes_per_token}")
        tok_end = 32 + int(n_tok) * 4
        if len(raw) < tok_end + int(kv_len):
            raise ValueError("Truncated .otkv snapshot payload")
        toks = np.frombuffer(raw, dtype="<i4", count=int(n_tok), offset=32).astype(int).tolist()
        kv_blob = raw[tok_end : tok_end + int(kv_len)]
        self.import_kv_prefix(int(n_tok), kv_blob)
        return toks

    def set_state_seq_len(self, new_seq_len: int) -> None:
        if not self._handle or not hasattr(self._lib, "otplan_set_state_seq_len"):
            raise RuntimeError("Backend does not support otplan_set_state_seq_len")
        if not self._lib.otplan_set_state_seq_len(self._handle, int(new_seq_len)):
            raise RuntimeError(f"otplan_set_state_seq_len({new_seq_len}) failed")

    def evict_kv_window(self, sink_tokens: int, keep_recent: int) -> None:
        if not self._handle or not hasattr(self._lib, "otplan_evict_kv_window"):
            raise RuntimeError("Backend does not support otplan_evict_kv_window")
        if not self._lib.otplan_evict_kv_window(self._handle, int(sink_tokens), int(keep_recent)):
            raise RuntimeError(f"otplan_evict_kv_window(sink={sink_tokens}, keep={keep_recent}) failed")

    def run_prefill_chunked(self, input_ids, *, chunk_size: int = 256):
        raw = input_ids.data if isinstance(input_ids, Tensor) else np.asarray(input_ids, dtype=np.int64)
        if raw.ndim != 2:
            raise ValueError(f"run_prefill_chunked expects 2D [B, S] input_ids, got shape {raw.shape}")
        total_s = int(raw.shape[1])
        csz = max(1, int(chunk_size))
        last_out = None
        for start in range(0, total_s, csz):
            end = min(total_s, start + csz)
            last_out = self.run_dynamic(np.ascontiguousarray(raw[:, start:end]))
        return last_out

    def step_decode_sample(
        self,
        input_tokens,
        *,
        history_ids=None,
        top_k: int = 1,
        temperature: float = 0.0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        rng_uniform=None,
        allowed_token_bitmask=None,
    ) -> np.ndarray:
        if not self._handle or not hasattr(self._lib, "otplan_step_decode_sample"):
            raise RuntimeError("Backend does not support otplan_step_decode_sample")
        tok_arr = np.ascontiguousarray(np.asarray(input_tokens, dtype=np.int64).reshape(-1))
        b_sz = int(tok_arr.shape[0])
        hist_arr = None
        hist_ptr = ctypes.c_void_p(0)
        hist_len = 0
        if history_ids is not None:
            hist_arr = np.ascontiguousarray(np.asarray(history_ids, dtype=np.int64).reshape(-1))
            if hist_arr.size > 0:
                hist_ptr = ctypes.c_void_p(hist_arr.ctypes.data)
                hist_len = int(hist_arr.size)
        rng_arr = None
        rng_ptr = ctypes.c_void_p(0)
        if rng_uniform is not None:
            rng_arr = np.ascontiguousarray(np.asarray(rng_uniform, dtype=np.float32).reshape(-1))
            rng_ptr = ctypes.c_void_p(rng_arr.ctypes.data)
        out_arr = np.zeros((b_sz,), dtype=np.int64)
        if allowed_token_bitmask is not None:
            if not hasattr(self._lib, "otplan_step_decode_sample_masked"):
                raise RuntimeError("Backend does not support otplan_step_decode_sample_masked")
            bm_arr = np.ascontiguousarray(np.asarray(allowed_token_bitmask, dtype=np.uint32).reshape(-1))
            ok = self._lib.otplan_step_decode_sample_masked(
                self._handle,
                ctypes.c_void_p(tok_arr.ctypes.data),
                b_sz,
                hist_ptr,
                hist_len,
                ctypes.c_void_p(bm_arr.ctypes.data),
                int(bm_arr.size),
                int(top_k),
                float(temperature),
                float(top_p),
                float(min_p),
                float(repetition_penalty),
                float(presence_penalty),
                float(frequency_penalty),
                rng_ptr,
                ctypes.c_void_p(out_arr.ctypes.data),
            )
        else:
            ok = self._lib.otplan_step_decode_sample(
                self._handle,
                ctypes.c_void_p(tok_arr.ctypes.data),
                b_sz,
                hist_ptr,
                hist_len,
                int(top_k),
                float(temperature),
                float(top_p),
                float(min_p),
                float(repetition_penalty),
                float(presence_penalty),
                float(frequency_penalty),
                rng_ptr,
                ctypes.c_void_p(out_arr.ctypes.data),
            )
        if not ok:
            raise RuntimeError("Native otplan_step_decode_sample failed")
        return out_arr

    def reset_state(self) -> None:
        if self._handle and hasattr(self._lib, "otplan_reset_state"):
            if not self._lib.otplan_reset_state(self._handle):
                raise RuntimeError("Native otplan_reset_state failed")

    def _query_meta(self, idx: int, *, is_input: bool) -> dict:
        dt = ctypes.c_int(0)
        nd = ctypes.c_int(0)
        shp = (ctypes.c_int * 8)()
        nb = ctypes.c_size_t(0)
        if is_input:
            nm = self._lib.otplan_input_name(self._handle, idx)
            self._lib.otplan_input_meta(self._handle, idx, ctypes.byref(dt), ctypes.byref(nd), shp, ctypes.byref(nb))
        else:
            nm = self._lib.otplan_output_name(self._handle, idx)
            self._lib.otplan_output_meta(self._handle, idx, ctypes.byref(dt), ctypes.byref(nd), shp, ctypes.byref(nb))
        dtype_str = _CODE_TO_DTYPE[int(dt.value)]
        shape = tuple(int(shp[d]) for d in range(int(nd.value)))
        return {
            "name": nm.decode("utf-8", errors="replace") if nm else "",
            "dtype": dtype_str,
            "shape": shape,
            "nbytes": int(nb.value),
        }

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.otplan_destroy(self._handle)
            self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    @property
    def _has_state_bindings(self) -> bool:
        return bool(
            ((getattr(self, "_plan_flags", 0) & 0x2) != 0)
            or (self.kv_bytes_per_token > 0)
            or (self.recurrent_state_bytes > 0)
        )

    def _supports_readonly_dynamic_query(self) -> bool:
        fn = getattr(self._lib, "otplan_dynamic_query_is_readonly", None)
        if fn is None:
            return False
        try:
            return bool(fn())
        except Exception:
            return False

    def _unpack_and_validate_out_buffers_structure(self, out_buffers) -> list[tuple[object, np.ndarray]]:
        if self.num_outputs == 0:
            if not isinstance(out_buffers, (list, tuple)) or len(out_buffers) != 0:
                raise ValueError(f"OTPlanSession expects 0 output buffers, got {out_buffers!r}")
            return []
        if self.num_outputs == 1:
            if isinstance(out_buffers, (list, tuple)):
                if len(out_buffers) != 1:
                    raise ValueError(f"OTPlanSession expects 1 output buffer, got {len(out_buffers)}")
                supplied_list = list(out_buffers)
            else:
                supplied_list = [out_buffers]
        else:
            if not isinstance(out_buffers, (list, tuple)) or len(out_buffers) != self.num_outputs:
                got = len(out_buffers) if isinstance(out_buffers, (list, tuple)) else type(out_buffers).__name__
                raise ValueError(
                    f"OTPlanSession expects a sequence of {self.num_outputs} output buffers, got {got}"
                )
            supplied_list = list(out_buffers)

        parsed: list[tuple[object, np.ndarray]] = []
        for idx, (supplied, spec) in enumerate(zip(supplied_list, self.output_specs)):
            if isinstance(supplied, Tensor):
                if supplied.dtype != spec["dtype"]:
                    raise ValueError(
                        f"Output buffer {idx} ({spec['name']!r}) logical Tensor dtype {supplied.dtype!r} "
                        f"!= expected {spec['dtype']!r}"
                    )
                arr = supplied.data
            else:
                arr = supplied
            if not isinstance(arr, np.ndarray):
                raise ValueError(
                    f"Output buffer {idx} ({spec['name']!r}) must be a numpy.ndarray or Tensor, got {type(arr).__name__}"
                )
            expected_np_dt = np.dtype(DTYPE_TO_NUMPY[spec["dtype"]])
            if arr.dtype != expected_np_dt:
                raise ValueError(
                    f"Output buffer {idx} ({spec['name']!r}) storage dtype {arr.dtype} "
                    f"!= expected {expected_np_dt} for logical dtype {spec['dtype']!r}"
                )
            if not arr.flags["C_CONTIGUOUS"]:
                raise ValueError(f"Output buffer {idx} ({spec['name']!r}) must be C-contiguous")
            if not arr.flags["WRITEABLE"]:
                raise ValueError(f"Output buffer {idx} ({spec['name']!r}) must be writeable")
            parsed.append((supplied, arr))
        return parsed

    def _validate_out_buffers_specs_and_overlap(
        self,
        parsed_outs: list[tuple[object, np.ndarray]],
        expected_shapes: list[tuple[int, ...]],
        expected_nbytes: list[int],
        raw_inputs: list[np.ndarray],
        norm_arrays: list[np.ndarray],
    ) -> None:
        for idx, ((supplied, arr), exp_shape, exp_nb, spec) in enumerate(
            zip(parsed_outs, expected_shapes, expected_nbytes, self.output_specs)
        ):
            got_shape = tuple(int(d) for d in arr.shape)
            if got_shape != exp_shape:
                raise ValueError(
                    f"Output buffer {idx} ({spec['name']!r}) shape {got_shape} != expected {exp_shape}"
                )
            if isinstance(supplied, Tensor):
                t_shape = tuple(int(d) for d in supplied.size)
                if t_shape != exp_shape:
                    raise ValueError(
                        f"Output buffer {idx} ({spec['name']!r}) Tensor.size {t_shape} != expected {exp_shape}"
                    )
            if int(arr.nbytes) < int(exp_nb):
                raise ValueError(
                    f"Output buffer {idx} ({spec['name']!r}) nbytes {arr.nbytes} < expected {exp_nb}"
                )

        out_ranges: list[tuple[int, int, np.ndarray]] = []
        for idx, ((_, arr), exp_nb, spec) in enumerate(zip(parsed_outs, expected_nbytes, self.output_specs)):
            nb = int(exp_nb)
            if nb <= 0 or arr.nbytes <= 0:
                out_ranges.append((0, 0, arr))
                continue
            out_addr = int(arr.ctypes.data)
            for in_idx, raw in enumerate(raw_inputs):
                if isinstance(raw, np.ndarray) and raw.nbytes > 0 and np.shares_memory(arr, raw):
                    raise ValueError(f"Output buffer {idx} ({spec['name']!r}) aliases raw input {in_idx}")
            for in_idx, norm in enumerate(norm_arrays):
                if isinstance(norm, np.ndarray) and norm.nbytes > 0:
                    if _ptr_ranges_overlap(out_addr, nb, int(norm.ctypes.data), int(norm.nbytes)):
                        raise ValueError(f"Output buffer {idx} ({spec['name']!r}) overlaps normalized input {in_idx}")
            for prev_idx, (prev_addr, prev_nb, prev_arr) in enumerate(out_ranges):
                if prev_nb > 0:
                    if _ptr_ranges_overlap(out_addr, nb, prev_addr, prev_nb) or np.shares_memory(arr, prev_arr):
                        raise ValueError(
                            f"Output buffer {idx} ({spec['name']!r}) overlaps output buffer {prev_idx}"
                        )
            out_ranges.append((out_addr, nb, arr))

    def _run_dynamic_impl(
        self,
        norm_arrays: list[np.ndarray],
        raw_inputs: list[np.ndarray],
        *,
        out_buffers=None,
    ):
        if not self._handle:
            raise RuntimeError("OTPlanSession is closed")
        if not hasattr(self._lib, "otplan_execute_dynamic"):
            raise RuntimeError("Backend does not support otplan_execute_dynamic")

        parsed_outs = None
        if out_buffers is not None:
            if not self._supports_readonly_dynamic_query():
                raise RuntimeError(
                    "Backend does not confirm read-only dynamic shape query capability for preallocated out_buffers"
                )
            parsed_outs = self._unpack_and_validate_out_buffers_structure(out_buffers)

        dummy_addr = ctypes.addressof(self._dummy)
        keepalive = list(norm_arrays)
        n_in = max(1, self.num_inputs)
        n_out = max(1, self.num_outputs)
        in_ndims = (ctypes.c_int * n_in)()
        in_shp_arrs = [(ctypes.c_int * 8)() for _ in range(n_in)]
        in_shp_ptrs = (ctypes.POINTER(ctypes.c_int) * n_in)()

        for idx, (arr, spec) in enumerate(zip(norm_arrays, self.input_specs)):
            if arr.ndim > 8:
                raise ValueError(f"Input {spec['name']!r} rank {arr.ndim} > 8")
            self._in_ptrs[idx] = int(arr.ctypes.data) if arr.nbytes > 0 else dummy_addr
            in_ndims[idx] = int(arr.ndim)
            for d, sv in enumerate(arr.shape):
                in_shp_arrs[idx][d] = int(sv)
            in_shp_ptrs[idx] = ctypes.cast(in_shp_arrs[idx], ctypes.POINTER(ctypes.c_int))

        out_ndims = (ctypes.c_int * n_out)()
        out_shp_arrs = [(ctypes.c_int * 8)() for _ in range(n_out)]
        out_shp_ptrs = (ctypes.POINTER(ctypes.c_int) * n_out)()
        out_nbytes = (ctypes.c_size_t * n_out)()
        for idx in range(self.num_outputs):
            out_shp_ptrs[idx] = ctypes.cast(out_shp_arrs[idx], ctypes.POINTER(ctypes.c_int))

        null_out_bufs = ctypes.POINTER(ctypes.c_void_p)()
        ok_q = self._lib.otplan_execute_dynamic(
            self._handle,
            self._in_ptrs,
            in_ndims,
            in_shp_ptrs,
            null_out_bufs,
            out_ndims,
            out_shp_ptrs,
            out_nbytes,
        )
        if not ok_q:
            raise RuntimeError("Native otplan_execute_dynamic shape propagation failed (check high-water capacity)")

        expected_shapes = [
            tuple(int(out_shp_arrs[idx][d]) for d in range(int(out_ndims[idx])))
            for idx in range(self.num_outputs)
        ]
        expected_nbytes = [int(out_nbytes[idx]) for idx in range(self.num_outputs)]

        out_tensors = []
        if parsed_outs is not None:
            self._validate_out_buffers_specs_and_overlap(
                parsed_outs, expected_shapes, expected_nbytes, raw_inputs, norm_arrays
            )
            for idx, ((_, out_arr), dyn_shape, exp_nb, spec) in enumerate(
                zip(parsed_outs, expected_shapes, expected_nbytes, self.output_specs)
            ):
                keepalive.append(out_arr)
                self._out_ptrs[idx] = int(out_arr.ctypes.data) if exp_nb > 0 else dummy_addr
                out_tensors.append(Tensor(*dyn_shape, dtype=spec["dtype"], data=out_arr))
        else:
            for idx, (dyn_shape, spec) in enumerate(zip(expected_shapes, self.output_specs)):
                np_dt = DTYPE_TO_NUMPY[spec["dtype"]]
                out_arr = np.empty(dyn_shape, dtype=np_dt)
                keepalive.append(out_arr)
                self._out_ptrs[idx] = int(out_arr.ctypes.data) if out_arr.nbytes > 0 else dummy_addr
                out_tensors.append(Tensor(*dyn_shape, dtype=spec["dtype"], data=out_arr))

        ok_e = self._lib.otplan_execute_dynamic(
            self._handle,
            self._in_ptrs,
            in_ndims,
            in_shp_ptrs,
            self._out_ptrs,
            out_ndims,
            out_shp_ptrs,
            out_nbytes,
        )
        if not ok_e:
            raise RuntimeError("Native otplan_execute_dynamic execution failed")
        if not out_tensors:
            return ()
        return out_tensors[0] if len(out_tensors) == 1 else tuple(out_tensors)

    def run_dynamic(self, *inputs, out_buffers=None):
        if not self._handle:
            raise RuntimeError("OTPlanSession is closed")
        if len(inputs) != self.num_inputs:
            raise ValueError(f"OTPlanSession expects {self.num_inputs} inputs, got {len(inputs)}")
        raw_inputs = []
        norm_arrays = []
        for val, spec in zip(inputs, self.input_specs):
            raw = np.asarray(val.data) if isinstance(val, Tensor) else np.asarray(val)
            raw_inputs.append(raw)
            arr = normalize_onnx_array_to_storage(raw, spec["dtype"])
            norm_arrays.append(arr)
        return self._run_dynamic_impl(norm_arrays, raw_inputs, out_buffers=out_buffers)

    def run(self, *inputs, out_buffers=None):
        if not self._handle:
            raise RuntimeError("OTPlanSession is closed")
        if len(inputs) != self.num_inputs:
            raise ValueError(f"OTPlanSession expects {self.num_inputs} inputs, got {len(inputs)}")

        raw_inputs = []
        norm_arrays = []
        needs_dynamic = False
        for val, spec in zip(inputs, self.input_specs):
            raw = np.asarray(val.data) if isinstance(val, Tensor) else np.asarray(val)
            raw_inputs.append(raw)
            if isinstance(raw, np.ndarray) and raw.flags["C_CONTIGUOUS"] and raw.dtype == np.dtype(DTYPE_TO_NUMPY[spec["dtype"]]):
                arr = raw
            else:
                arr = normalize_onnx_array_to_storage(raw, spec["dtype"])
            if tuple(int(d) for d in arr.shape) != spec["shape"]:
                needs_dynamic = True
            norm_arrays.append(arr)

        if needs_dynamic or self._has_state_bindings:
            return self._run_dynamic_impl(norm_arrays, raw_inputs, out_buffers=out_buffers)

        dummy_addr = ctypes.addressof(self._dummy)
        for idx, arr in enumerate(norm_arrays):
            self._in_ptrs[idx] = int(arr.ctypes.data) if arr.nbytes > 0 else dummy_addr

        out_tensors = []
        keepalive_outs = []
        if out_buffers is not None:
            parsed_outs = self._unpack_and_validate_out_buffers_structure(out_buffers)
            expected_shapes = [spec["shape"] for spec in self.output_specs]
            expected_nbytes = [int(spec["nbytes"]) for spec in self.output_specs]
            self._validate_out_buffers_specs_and_overlap(
                parsed_outs, expected_shapes, expected_nbytes, raw_inputs, norm_arrays
            )
            for idx, ((_, out_arr), spec) in enumerate(zip(parsed_outs, self.output_specs)):
                keepalive_outs.append(out_arr)
                self._out_ptrs[idx] = int(out_arr.ctypes.data) if out_arr.nbytes > 0 else dummy_addr
                out_tensors.append(Tensor(*spec["shape"], dtype=spec["dtype"], data=out_arr))
        else:
            for idx, spec in enumerate(self.output_specs):
                np_dt = DTYPE_TO_NUMPY[spec["dtype"]]
                out_arr = np.empty(spec["shape"], dtype=np_dt)
                keepalive_outs.append(out_arr)
                self._out_ptrs[idx] = int(out_arr.ctypes.data) if out_arr.nbytes > 0 else dummy_addr
                out_tensors.append(Tensor(*spec["shape"], dtype=spec["dtype"], data=out_arr))

        ok = self._lib.otplan_execute(self._handle, self._in_ptrs, self._out_ptrs)
        if not ok:
            raise RuntimeError("Native C otplan_execute returned failure")
        if not out_tensors:
            return ()
        return out_tensors[0] if len(out_tensors) == 1 else tuple(out_tensors)


def set_otplan_trt_shim_path(shim_path: str | Path | None, plugin_path: str | Path | None = None, *, device: str = "cpu") -> None:
    target_lib = get_backend_lib_for_device(device, Ops._get_lib(), nn.CTensor)[0]
    raw_lib = getattr(target_lib, "_primary_lib", target_lib)
    lib = _configure_otplan_c_abi(raw_lib)
    if hasattr(lib, "otplan_set_trt_shim_path"):
        sb = str(shim_path).encode("utf-8") if shim_path is not None else None
        pb = str(plugin_path).encode("utf-8") if plugin_path is not None else None
        lib.otplan_set_trt_shim_path(sb, pb)


OTKV_MAGIC = b"OTKV01\x00\x00"


def _hash_token_block(parent_hash: int, block_tokens: tuple[int, ...]) -> int:
    h = (parent_hash ^ 0xCBF29CE484222325) & 0xFFFFFFFFFFFFFFFF
    for tok in block_tokens:
        v = int(tok) & 0xFFFFFFFFFFFFFFFF
        for shift in (0, 8, 16, 24):
            h ^= (v >> shift) & 0xFF
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


class PrefixKVCache:
    def __init__(self, *, block_tokens: int = 4, max_entries: int = 64):
        if int(block_tokens) <= 0 or int(max_entries) <= 0:
            raise ValueError("block_tokens and max_entries must be positive")
        self.block_tokens = int(block_tokens)
        self.max_entries = int(max_entries)
        self._entries: OrderedDict[int, tuple[tuple[int, ...], bytes]] = OrderedDict()
        self._recurrent_entries: dict[int, bytes] = {}
        self.hits = 0
        self.misses = 0
        self.saved_prefill_tokens = 0

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self._recurrent_entries.clear()

    def _evict_overflow(self) -> None:
        while len(self._entries) > self.max_entries:
            old_bh, _ = self._entries.popitem(last=False)
            self._recurrent_entries.pop(old_bh, None)

    def _block_chain(self, toks: tuple[int, ...], max_prefix_tokens: int) -> list[tuple[int, int]]:
        n_full = min(len(toks), max_prefix_tokens) // self.block_tokens
        chain = []
        h = 0
        for bi in range(n_full):
            s = bi * self.block_tokens
            e = s + self.block_tokens
            h = _hash_token_block(h, toks[s:e])
            chain.append((e, h))
        return chain

    def lookup_longest_hybrid_prefix(
        self,
        token_ids,
        *,
        leave_tail_tokens: int = 1,
        require_recurrent: bool = False,
    ) -> tuple[int, bytes | None, bytes | None]:
        toks = tuple(int(t) for t in np.asarray(token_ids, dtype=np.int64).reshape(-1).tolist())
        cap = max(0, len(toks) - max(0, int(leave_tail_tokens)))
        chain = self._block_chain(toks, cap)
        best_len = 0
        best_blob = None
        best_rec = None
        for end_pos, bh in chain:
            entry = self._entries.get(bh)
            if entry is None or entry[0] != toks[:end_pos]:
                break
            rec_blob = self._recurrent_entries.get(bh)
            if require_recurrent and rec_blob is None:
                break
            self._entries.move_to_end(bh)
            best_len = end_pos
            best_blob = entry[1]
            best_rec = rec_blob
        return best_len, best_blob, best_rec

    def lookup_longest_prefix(self, token_ids, *, leave_tail_tokens: int = 1) -> tuple[int, bytes | None]:
        best_len, best_blob, _ = self.lookup_longest_hybrid_prefix(token_ids, leave_tail_tokens=leave_tail_tokens)
        return best_len, best_blob

    def _store_boundary_entry(
        self,
        bh: int,
        prefix_toks: tuple[int, ...],
        kv_blob: bytes,
        rec_blob: bytes | None = None,
    ) -> bool:
        existing = self._entries.get(bh)
        if existing is not None and existing[0] == prefix_toks and (rec_blob is None or bh in self._recurrent_entries):
            self._entries.move_to_end(bh)
            return False
        self._entries[bh] = (prefix_toks, kv_blob)
        if rec_blob is not None:
            self._recurrent_entries[bh] = rec_blob
        self._entries.move_to_end(bh)
        self._evict_overflow()
        return True

    def store_session_prefixes(self, session: OTPlanSession, token_ids) -> int:
        toks = tuple(int(t) for t in np.asarray(token_ids, dtype=np.int64).reshape(-1).tolist())
        avail = min(len(toks), session.state_seq_len)
        chain = self._block_chain(toks, avail)
        has_kv = session.kv_bytes_per_token > 0
        has_rec = session.recurrent_state_bytes > 0
        cur_seq = session.state_seq_len
        inserted = 0
        for end_pos, bh in chain:
            if has_rec and end_pos != cur_seq:
                existing = self._entries.get(bh)
                if existing is not None and existing[0] == toks[:end_pos] and bh in self._recurrent_entries:
                    self._entries.move_to_end(bh)
                continue
            kv_blob = session.export_kv_prefix(end_pos) if has_kv else b""
            rec_blob = session.export_recurrent_state() if has_rec else None
            if self._store_boundary_entry(bh, toks[:end_pos], kv_blob, rec_blob):
                inserted += 1
        return inserted

    def prefill_with_cache(
        self,
        session: OTPlanSession,
        prompt_ids,
        *,
        chunk_size: int = 256,
        populate_cache: bool = True,
    ) -> tuple[Tensor, dict]:
        arr = prompt_ids.data if isinstance(prompt_ids, Tensor) else np.asarray(prompt_ids, dtype=np.int64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[0] != 1 or arr.shape[1] < 1:
            raise ValueError(f"PrefixKVCache expects [1, S] prompt_ids with S >= 1, got {arr.shape}")
        total_s = int(arr.shape[1])
        has_kv = session.kv_bytes_per_token > 0
        has_rec = session.recurrent_state_bytes > 0
        hit_len, kv_blob, rec_blob = self.lookup_longest_hybrid_prefix(
            arr[0],
            leave_tail_tokens=1,
            require_recurrent=has_rec,
        )
        if hit_len > 0 and (kv_blob is not None or not has_kv) and (rec_blob is not None or not has_rec):
            if has_kv and kv_blob is not None:
                session.import_kv_prefix(hit_len, kv_blob)
            else:
                session.reset_state()
                session.set_state_seq_len(hit_len)
            if has_rec and rec_blob is not None:
                session.import_recurrent_state(rec_blob)
            self.hits += 1
            self.saved_prefill_tokens += hit_len
        else:
            hit_len = 0
            session.reset_state()
            self.misses += 1

        if has_rec and populate_cache:
            toks = tuple(int(t) for t in arr[0].tolist())
            chain = self._block_chain(toks, total_s)
            cur = hit_len
            inserted = 0
            out = None
            for end_pos, bh in chain:
                if end_pos <= cur:
                    continue
                seg = np.ascontiguousarray(arr[:, cur:end_pos], dtype=np.int64)
                out = session.run_prefill_chunked(seg, chunk_size=chunk_size)
                cur = end_pos
                kv_b = session.export_kv_prefix(end_pos) if has_kv else b""
                rec_b = session.export_recurrent_state()
                if self._store_boundary_entry(bh, toks[:end_pos], kv_b, rec_b):
                    inserted += 1
            if cur < total_s:
                tail = np.ascontiguousarray(arr[:, cur:total_s], dtype=np.int64)
                out = session.run_prefill_chunked(tail, chunk_size=chunk_size)
            return out, {
                "prompt_tokens": total_s,
                "cached_tokens": hit_len,
                "computed_tokens": total_s - hit_len,
                "inserted_blocks": inserted,
                "recurrent_checkpointed": True,
            }

        suffix = np.ascontiguousarray(arr[:, hit_len:], dtype=np.int64)
        out = session.run_prefill_chunked(suffix, chunk_size=chunk_size)
        inserted = self.store_session_prefixes(session, arr[0]) if populate_cache else 0
        return out, {
            "prompt_tokens": total_s,
            "cached_tokens": hit_len,
            "computed_tokens": int(suffix.shape[1]),
            "inserted_blocks": inserted,
            "recurrent_checkpointed": False,
        }
