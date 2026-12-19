from collections import Counter
import ctypes
import math
from pathlib import Path
import struct
import numpy as np

import nn
from nn import CTensor, DTYPE_TO_NUMPY, Graph, Ops, Tensor
from nn.cuda_backend import get_backend_lib_for_device
from nn.llm_ops import MatMulNBits
from nn.llm_tools import _compute_sqnr_db, dequantize_weights_nbits, pack_weights_nbits


OTBPE_MAGIC = b"OTBPE01\x00"
OTBPE_VERSION = 1
OTBPE_TOKEN_FLAG_SPECIAL = 1
OTBPE_PRETOK_MODES = {
    "whitespace": 0,
    "qwen2": 1,
    "llama3": 2,
    "gpt2": 3,
}
OTBPE_CODE_TO_PRETOK = {v: k for k, v in OTBPE_PRETOK_MODES.items()}

_OTBPE_HDR = struct.Struct("<8s4I4i2Q")
_OTBPE_TOK = struct.Struct("<I2H2i")
_OTBPE_MRG = struct.Struct("<4i")


def _configure_otbpe_c_abi(lib):
    if getattr(lib, "_otbpe_abi_ready", False):
        return lib
    lib.otbpe_load_file.argtypes = [ctypes.c_char_p]
    lib.otbpe_load_file.restype = ctypes.c_void_p
    lib.otbpe_load_buffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.otbpe_load_buffer.restype = ctypes.c_void_p
    lib.otbpe_destroy.argtypes = [ctypes.c_void_p]
    lib.otbpe_destroy.restype = None
    lib.otbpe_vocab_size.argtypes = [ctypes.c_void_p]
    lib.otbpe_vocab_size.restype = ctypes.c_int
    lib.otbpe_bos_id.argtypes = [ctypes.c_void_p]
    lib.otbpe_bos_id.restype = ctypes.c_int
    lib.otbpe_eos_id.argtypes = [ctypes.c_void_p]
    lib.otbpe_eos_id.restype = ctypes.c_int
    if hasattr(lib, "otbpe_pretok_mode"):
        lib.otbpe_pretok_mode.argtypes = [ctypes.c_void_p]
        lib.otbpe_pretok_mode.restype = ctypes.c_int
    if hasattr(lib, "otbpe_token_bytes"):
        lib.otbpe_token_bytes.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int)]
        lib.otbpe_token_bytes.restype = ctypes.c_int
    lib.otbpe_encode.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
    ]
    lib.otbpe_encode.restype = ctypes.c_int
    lib.otbpe_decode.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.otbpe_decode.restype = ctypes.c_size_t
    lib._otbpe_abi_ready = True
    return lib


def _split_pretokenize_pieces(raw: bytes) -> list[bytes]:
    pieces = []
    i, n = 0, len(raw)
    while i < n:
        start = i
        if raw[i] in (10, 13):
            while i < n and raw[i] in (10, 13):
                i += 1
        else:
            if raw[i] in (32, 9):
                i += 1
            if i < n and raw[i] not in (32, 9, 10, 13):
                while i < n and raw[i] not in (32, 9, 10, 13):
                    i += 1
            else:
                while i < n and raw[i] in (32, 9):
                    i += 1
        pieces.append(raw[start:i])
    return pieces


def serialize_otbpe_vocabulary(
    token_bytes_list: list[bytes],
    merges: list[tuple[int, int, int]],
    *,
    special_token_ids: set[int] | tuple[int, ...] = (),
    bos_id: int = -1,
    eos_id: int = -1,
    unk_id: int = -1,
    pad_id: int = -1,
    pretok_mode: str | int = "whitespace",
) -> bytes:
    sp_set = set(int(i) for i in (special_token_ids or ()))
    tok_chunks = []
    pool_chunks = []
    cur_off = 0
    for idx, tb in enumerate(token_bytes_list):
        b = tb if isinstance(tb, (bytes, bytearray)) else str(tb).encode("utf-8")
        b = bytes(b)
        is_sp = idx in sp_set
        flags = OTBPE_TOKEN_FLAG_SPECIAL if is_sp else 0
        b_val = b[0] if (len(b) == 1 and not is_sp) else -1
        tok_chunks.append(_OTBPE_TOK.pack(cur_off, len(b), flags, b_val, 0))
        pool_chunks.append(b)
        cur_off += len(b)

    mrg_chunks = []
    for rank, (lid, rid, mid) in enumerate(merges):
        mrg_chunks.append(_OTBPE_MRG.pack(int(lid), int(rid), int(mid), int(rank)))

    pool_blob = b"".join(pool_chunks)
    if isinstance(pretok_mode, str):
        pm_code = OTBPE_PRETOK_MODES.get(pretok_mode.lower(), 0)
    else:
        pm_code = int(pretok_mode) & 7
    hdr_flags = 1 | ((pm_code & 7) << 1)
    hdr = _OTBPE_HDR.pack(
        OTBPE_MAGIC,
        OTBPE_VERSION,
        hdr_flags,
        len(token_bytes_list),
        len(merges),
        int(bos_id),
        int(eos_id),
        int(unk_id),
        int(pad_id),
        len(pool_blob),
        0,
    )
    return b"".join([hdr, *tok_chunks, *mrg_chunks, pool_blob])


class BPETokenizer:
    def __init__(self, otbpe_source: str | Path | bytes, *, device: str = "cpu"):
        cpu_lib = Ops._get_lib()
        target_lib, canonical = get_backend_lib_for_device(device, cpu_lib, CTensor)
        raw_lib = getattr(target_lib, "_primary_lib", target_lib)
        self._lib = _configure_otbpe_c_abi(raw_lib)
        self.device = canonical
        self._handle = None
        if isinstance(otbpe_source, (bytes, bytearray, memoryview)):
            self._raw_bytes = bytes(otbpe_source)
            buf = (ctypes.c_char * len(self._raw_bytes)).from_buffer_copy(self._raw_bytes)
            self._handle = self._lib.otbpe_load_buffer(ctypes.cast(buf, ctypes.c_void_p), ctypes.c_size_t(len(self._raw_bytes)))
        else:
            p = Path(otbpe_source).expanduser().resolve()
            self._raw_bytes = p.read_bytes()
            self._handle = self._lib.otbpe_load_file(str(p).encode("utf-8"))
        if not self._handle:
            raise RuntimeError("Failed to load .otbpe into native C BPE runtime")

    @classmethod
    def train_from_texts(
        cls,
        texts: list[str],
        *,
        vocab_size: int = 384,
        special_tokens: tuple[str, ...] = ("<|bos|>", "<|eos|>", "<image>", "<|im_start|>", "<|im_end|>"),
        bos_token: str = "<|bos|>",
        eos_token: str = "<|eos|>",
        device: str = "cpu",
    ) -> "BPETokenizer":
        token_bytes = [bytes([b]) for b in range(256)]
        special_ids = set()
        sp_map = {}
        for sp in special_tokens:
            sid = len(token_bytes)
            token_bytes.append(sp.encode("utf-8"))
            special_ids.add(sid)
            sp_map[sp] = sid

        word_counts: Counter = Counter()
        for txt in texts:
            for piece in _split_pretokenize_pieces(txt.encode("utf-8")):
                if len(piece) >= 2:
                    word_counts[tuple(piece)] += 1

        seqs = [[list(w), cnt] for w, cnt in word_counts.items()]
        merges: list[tuple[int, int, int]] = []
        target_merges = max(0, int(vocab_size) - len(token_bytes))

        for _ in range(target_merges):
            pair_freq: Counter = Counter()
            for seq, cnt in seqs:
                if len(seq) < 2:
                    continue
                for i in range(len(seq) - 1):
                    pair_freq[(seq[i], seq[i + 1])] += cnt
            if not pair_freq:
                break
            best_pair, best_cnt = max(pair_freq.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            if best_cnt < 1:
                break
            l_id, r_id = best_pair
            new_id = len(token_bytes)
            token_bytes.append(token_bytes[l_id] + token_bytes[r_id])
            merges.append((l_id, r_id, new_id))

            for entry in seqs:
                seq = entry[0]
                if len(seq) < 2:
                    continue
                out_s = []
                i = 0
                while i < len(seq):
                    if i + 1 < len(seq) and seq[i] == l_id and seq[i + 1] == r_id:
                        out_s.append(new_id)
                        i += 2
                    else:
                        out_s.append(seq[i])
                        i += 1
                entry[0] = out_s

        raw_blob = serialize_otbpe_vocabulary(
            token_bytes,
            merges,
            special_token_ids=special_ids,
            bos_id=sp_map.get(bos_token, -1),
            eos_id=sp_map.get(eos_token, -1),
        )
        return cls(raw_blob, device=device)

    @property
    def vocab_size(self) -> int:
        return int(self._lib.otbpe_vocab_size(self._handle))

    @property
    def bos_id(self) -> int:
        return int(self._lib.otbpe_bos_id(self._handle))

    @property
    def eos_id(self) -> int:
        return int(self._lib.otbpe_eos_id(self._handle))

    @property
    def pretok_mode(self) -> str:
        if not hasattr(self._lib, "otbpe_pretok_mode"):
            return "whitespace"
        code = int(self._lib.otbpe_pretok_mode(self._handle))
        return OTBPE_CODE_TO_PRETOK.get(code, "whitespace")

    def export_otbpe(self, output_path: str | Path) -> dict:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(self._raw_bytes)
        return {"path": str(out_p), "file_bytes": len(self._raw_bytes), "vocab_size": self.vocab_size}

    def encode(self, text: str | bytes, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        raw = text if isinstance(text, bytes) else str(text).encode("utf-8")
        needed = int(
            self._lib.otbpe_encode(
                self._handle,
                raw,
                ctypes.c_size_t(len(raw)),
                int(add_bos),
                int(add_eos),
                ctypes.POINTER(ctypes.c_int32)(),
                0,
            )
        )
        if needed <= 0:
            return []
        arr = (ctypes.c_int32 * needed)()
        self._lib.otbpe_encode(
            self._handle,
            raw,
            ctypes.c_size_t(len(raw)),
            int(add_bos),
            int(add_eos),
            arr,
            needed,
        )
        return [int(arr[i]) for i in range(needed)]

    def token_raw_bytes(self, token_id: int) -> tuple[bytes, bool]:
        tid = int(token_id)
        if hasattr(self._lib, "otbpe_token_bytes"):
            ptr = ctypes.c_void_p(0)
            is_sp = ctypes.c_int(0)
            ln = int(self._lib.otbpe_token_bytes(self._handle, ctypes.c_int32(tid), ctypes.byref(ptr), ctypes.byref(is_sp)))
            if ln < 0:
                return b"", True
            raw = ctypes.string_at(ptr.value, ln) if (ln > 0 and ptr.value) else b""
            return raw, bool(is_sp.value)
        arr = (ctypes.c_int32 * 1)(tid)
        n_all = int(self._lib.otbpe_decode(self._handle, arr, 1, 0, None, 0))
        n_nsp = int(self._lib.otbpe_decode(self._handle, arr, 1, 1, None, 0))
        if n_nsp == 0:
            return b"", (n_all > 0)
        buf = ctypes.create_string_buffer(n_nsp + 1)
        self._lib.otbpe_decode(self._handle, arr, 1, 1, buf, n_nsp + 1)
        return buf.raw[:n_nsp], False

    def decode(self, ids: list[int] | np.ndarray, *, skip_special: bool = False, errors: str = "replace") -> str:
        id_list = [int(x) for x in np.asarray(ids).reshape(-1)]
        if not id_list:
            return ""
        arr = (ctypes.c_int32 * len(id_list))(*id_list)
        needed = int(self._lib.otbpe_decode(self._handle, arr, len(id_list), int(skip_special), None, 0))
        if needed == 0:
            return ""
        buf = ctypes.create_string_buffer(needed + 1)
        self._lib.otbpe_decode(self._handle, arr, len(id_list), int(skip_special), buf, needed + 1)
        return buf.raw[:needed].decode("utf-8", errors=errors)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.otbpe_destroy(self._handle)
            self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _encode_fp8_e4m3_storage(arr_f32: np.ndarray) -> np.ndarray:
    a = np.asarray(arr_f32, dtype=np.float32)
    if "float8_e4m3" in nn._LOGICAL_TO_ML_DTYPE:
        return np.ascontiguousarray(a.astype(nn._LOGICAL_TO_ML_DTYPE["float8_e4m3"])).view(np.uint8)
    src_t = Tensor(*a.shape, dtype="float32", data=np.ascontiguousarray(a))
    cast_op = nn.Operators.Cast(["x"], ["y"], to=17, saturate=1, dtype="float8_e4m3")
    return np.ascontiguousarray(cast_op.forward(src_t)["tensor"].data, dtype=np.uint8)


class QuantizedKVCacheManager:
    def __init__(
        self,
        *,
        batch_size: int = 1,
        kv_num_heads: int,
        head_dim: int,
        v_head_dim: int | None = None,
        kv_dtype: str = "int8",
        scale_dtype: str = "float32",
    ):
        if kv_dtype not in {"int8", "float8_e4m3"}:
            raise ValueError(f"Unsupported kv_dtype {kv_dtype!r}; expected 'int8' or 'float8_e4m3'")
        self.batch_size = int(batch_size)
        self.kv_num_heads = int(kv_num_heads)
        self.head_dim = int(head_dim)
        self.v_head_dim = int(head_dim if v_head_dim is None else v_head_dim)
        self.kv_dtype = kv_dtype
        self.scale_dtype = scale_dtype
        q_np = DTYPE_TO_NUMPY[kv_dtype]
        s_np = DTYPE_TO_NUMPY[scale_dtype]
        self._kq = np.zeros((self.batch_size, self.kv_num_heads, 0, self.head_dim), dtype=q_np)
        self._vq = np.zeros((self.batch_size, self.kv_num_heads, 0, self.v_head_dim), dtype=q_np)
        self._ks = np.zeros((self.batch_size, self.kv_num_heads, 0), dtype=s_np)
        self._vs = np.zeros((self.batch_size, self.kv_num_heads, 0), dtype=s_np)

    @property
    def seq_len(self) -> int:
        return int(self._kq.shape[2])

    def clear(self) -> None:
        self._kq = self._kq[:, :, :0, :]
        self._vq = self._vq[:, :, :0, :]
        self._ks = self._ks[:, :, :0]
        self._vs = self._vs[:, :, :0]

    def _quantize_chunk(self, x4_f32: np.ndarray):
        amax = np.max(np.abs(x4_f32), axis=-1)
        qmax = 127.0 if self.kv_dtype == "int8" else 448.0
        sc = np.where(amax > 1e-12, amax / qmax, 1.0).astype(np.float32)
        scaled = x4_f32 / sc[:, :, :, None]
        if self.kv_dtype == "int8":
            q_st = np.clip(np.round(scaled), -127, 127).astype(np.int8)
        else:
            q_st = _encode_fp8_e4m3_storage(np.clip(scaled, -448.0, 448.0))
        sc_st = sc.astype(DTYPE_TO_NUMPY[self.scale_dtype])
        return np.ascontiguousarray(q_st), np.ascontiguousarray(sc_st)

    def append_kv(self, k_new: Tensor | np.ndarray, v_new: Tensor | np.ndarray):
        ka = (k_new.data if isinstance(k_new, Tensor) else np.asarray(k_new))
        va = (v_new.data if isinstance(v_new, Tensor) else np.asarray(v_new))
        if isinstance(k_new, Tensor):
            ka = nn.storage_to_onnx_array(ka, k_new.dtype)
        if isinstance(v_new, Tensor):
            va = nn.storage_to_onnx_array(va, v_new.dtype)
        ka = np.asarray(ka, dtype=np.float32)
        va = np.asarray(va, dtype=np.float32)
        if ka.ndim == 3:
            b, s, _ = ka.shape
            ka = ka.reshape(b, s, self.kv_num_heads, self.head_dim).transpose(0, 2, 1, 3)
            va = va.reshape(b, s, self.kv_num_heads, self.v_head_dim).transpose(0, 2, 1, 3)
        kq_new, ks_new = self._quantize_chunk(ka)
        vq_new, vs_new = self._quantize_chunk(va)
        self._kq = np.ascontiguousarray(np.concatenate([self._kq, kq_new], axis=2))
        self._vq = np.ascontiguousarray(np.concatenate([self._vq, vq_new], axis=2))
        self._ks = np.ascontiguousarray(np.concatenate([self._ks, ks_new], axis=2))
        self._vs = np.ascontiguousarray(np.concatenate([self._vs, vs_new], axis=2))
        return self.as_attention_inputs()

    def as_attention_inputs(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return (
            Tensor(*self._kq.shape, dtype=self.kv_dtype, data=self._kq),
            Tensor(*self._vq.shape, dtype=self.kv_dtype, data=self._vq),
            Tensor(*self._ks.shape, dtype=self.scale_dtype, data=self._ks),
            Tensor(*self._vs.shape, dtype=self.scale_dtype, data=self._vs),
        )

    def memory_report(self) -> dict:
        fp32_bytes = int((self._kq.size + self._vq.size) * 4)
        fp16_bytes = int((self._kq.size + self._vq.size) * 2)
        actual_bytes = int(self._kq.nbytes + self._vq.nbytes + self._ks.nbytes + self._vs.nbytes)
        return {
            "kv_dtype": self.kv_dtype,
            "seq_len": self.seq_len,
            "fp32_kv_bytes": fp32_bytes,
            "fp16_kv_bytes": fp16_bytes,
            "quantized_kv_bytes": actual_bytes,
            "compression_vs_fp32": round(fp32_bytes / max(1, actual_bytes), 3) if actual_bytes > 0 else 1.0,
            "compression_vs_fp16": round(fp16_bytes / max(1, actual_bytes), 3) if actual_bytes > 0 else 1.0,
        }


def calibrate_awq_scales_and_quantize(
    graph: Graph,
    calibration_batches: list[tuple | list | dict | Tensor],
    *,
    bits: int = 4,
    block_size: int = 32,
    symmetric: bool = True,
    n_grid: int = 12,
    min_elements: int = 64,
    exclude_names: set[str] | tuple[str, ...] = (),
    act_quant: bool = False,
) -> tuple[Graph, dict]:
    from nn.Operators import Constant, MUL

    raw_ops = list(graph.ops.values())
    in_names = list(graph.input_name)
    in_set = set(in_names)
    out_set = set(graph.output_name)
    excl_set = set(exclude_names or ())

    const_by_edge = {}
    consumers_by_edge: dict[str, list[int]] = {}
    producer_by_edge: dict[str, int] = {}
    used_edges = set(in_set) | set(out_set)

    for idx, op in enumerate(raw_ops):
        for i in op.inputs:
            if i:
                used_edges.add(i)
                consumers_by_edge.setdefault(i, []).append(idx)
        for o in op.outputs:
            if o:
                used_edges.add(o)
                producer_by_edge[o] = idx
        if (
            op.__class__.__name__ == "Constant"
            and not op.inputs
            and len(op.outputs) == 1
            and op.outputs[0]
            and op.outputs[0] not in in_set
            and not getattr(op, "is_overridable_initializer", False)
            and hasattr(op, "static_tensor")
        ):
            const_by_edge[op.outputs[0]] = op

    target_mm_by_input: dict[str, list[int]] = {}
    for idx, op in enumerate(raw_ops):
        if op.__class__.__name__ != "MatMul" or len(op.inputs) != 2:
            continue
        if any(ex in (op.name or "") for ex in excl_set):
            continue
        x_e, w_e = op.inputs
        if x_e in const_by_edge or w_e not in const_by_edge:
            continue
        st = const_by_edge[w_e].static_tensor()
        if len(st.size) == 2 and int(st.size[0]) * int(st.size[1]) >= min_elements and st.dtype in {"float32", "float16"}:
            target_mm_by_input.setdefault(x_e, []).append(idx)

    act_samples: dict[str, list[np.ndarray]] = {x_e: [] for x_e in target_mm_by_input}
    for batch in calibration_batches:
        if isinstance(batch, Tensor):
            env = {in_names[0]: batch}
        elif isinstance(batch, dict):
            env = {k: (v if isinstance(v, Tensor) else Tensor(*np.asarray(v).shape, data=np.asarray(v))) for k, v in batch.items()}
        else:
            env = {
                na: (v if isinstance(v, Tensor) else Tensor(*np.asarray(v).shape, data=np.asarray(v)))
                for na, v in zip(in_names, batch)
            }
        for op in raw_ops:
            if op.__class__.__name__ == "Constant" and hasattr(op, "static_tensor"):
                env[op.outputs[0]] = op.static_tensor()
                continue
            for i in op.inputs:
                if i in act_samples and i in env:
                    arr = np.asarray(nn.storage_to_onnx_array(env[i].data, env[i].dtype), dtype=np.float32)
                    act_samples[i].append(arr.reshape(-1, arr.shape[-1]))
            args = [None if not i else env[i] for i in op.inputs]
            raw_res = op.forward(*args)
            val = raw_res["tensor"] if isinstance(raw_res, dict) and "tensor" in raw_res else raw_res
            outs = list(val) if isinstance(val, (list, tuple)) else [val]
            for o_na, o_t in zip(op.outputs, outs):
                if o_na:
                    env[o_na] = o_t

    uid = 0

    def fresh(base: str) -> str:
        nonlocal uid
        while True:
            cand = f"__awq_{base}_{uid}"
            uid += 1
            if cand not in used_edges:
                used_edges.add(cand)
                return cand

    norm_scale_updates: dict[str, np.ndarray] = {}
    input_rescale_edges: dict[str, tuple[str, np.ndarray, str]] = {}
    mm_replacements: dict[int, tuple] = {}
    dead_consts = set()
    layer_reports = []

    for x_e, mm_indices in target_mm_by_input.items():
        samples = act_samples.get(x_e, [])
        if not samples:
            continue
        x_cat = np.concatenate(samples, axis=0)
        if x_cat.shape[0] > 512:
            x_cat = x_cat[:512]
        k_dim = x_cat.shape[1]
        s_x = np.mean(np.abs(x_cat), axis=0)
        s_x = np.maximum(s_x, 1e-6)

        weights = []
        ref_outs = []
        for m_idx in mm_indices:
            w_st = const_by_edge[raw_ops[m_idx].inputs[1]].static_tensor()
            w_f = np.asarray(nn.storage_to_onnx_array(w_st.data, w_st.dtype), dtype=np.float32)
            weights.append(w_f)
            ref_outs.append(x_cat @ w_f)

        eff_bs = block_size + (1 if (bits == 4 and block_size % 2 != 0) else 0)
        best_alpha = 0.0
        best_scales = np.ones((k_dim,), dtype=np.float32)
        best_mse = float("inf")
        rtn_mse = 0.0

        for g_i in range(max(1, n_grid) + 1):
            alpha = float(g_i) / float(max(1, n_grid))
            if alpha == 0.0:
                sc = np.ones((k_dim,), dtype=np.float32)
            else:
                sc = np.power(s_x, alpha).astype(np.float32)
                norm_f = float(np.sqrt(np.max(sc) * np.min(sc)))
                if norm_f > 1e-12:
                    sc = np.clip(sc / norm_f, 1e-3, 1e3)
            x_scaled = x_cat / sc[None, :]
            mse_sum = 0.0
            for w_f, y_ref in zip(weights, ref_outs):
                w_scaled = w_f * sc[:, None]
                bq, qsc, qzp = pack_weights_nbits(w_scaled, block_size=eff_bs, bits=bits, symmetric=symmetric)
                w_deq = dequantize_weights_nbits(bq, qsc, qzp, K=k_dim, N=w_f.shape[1], block_size=eff_bs, bits=bits)
                diff = y_ref - (x_scaled @ w_deq)
                mse_sum += float(np.mean(diff * diff))
            if g_i == 0:
                rtn_mse = mse_sum
            if mse_sum < best_mse:
                best_mse = mse_sum
                best_alpha = alpha
                best_scales = sc

        absorbed_into_norm = False
        p_idx = producer_by_edge.get(x_e, -1)
        all_cons = consumers_by_edge.get(x_e, [])
        if (
            p_idx >= 0
            and x_e not in out_set
            and set(all_cons) == set(mm_indices)
            and raw_ops[p_idx].__class__.__name__ in {"RMSNormalization", "FusedAddRMSNorm"}
        ):
            norm_op = raw_ops[p_idx]
            sc_idx = 1 if norm_op.__class__.__name__ == "RMSNormalization" else 2
            if len(norm_op.inputs) > sc_idx and norm_op.inputs[sc_idx] in const_by_edge:
                sc_edge = norm_op.inputs[sc_idx]
                if len(consumers_by_edge.get(sc_edge, [])) == 1:
                    orig_sc_st = const_by_edge[sc_edge].static_tensor()
                    orig_sc = np.asarray(nn.storage_to_onnx_array(orig_sc_st.data, orig_sc_st.dtype), dtype=np.float32)
                    if orig_sc.size == k_dim:
                        norm_scale_updates[sc_edge] = (orig_sc / best_scales.reshape(orig_sc.shape)).astype(
                            DTYPE_TO_NUMPY[orig_sc_st.dtype]
                        )
                        absorbed_into_norm = True

        eff_x_edge = x_e
        if not absorbed_into_norm and best_alpha > 0.0:
            inv_edge = fresh(f"{x_e}_invsc")
            scaled_x_edge = fresh(f"{x_e}_scaled")
            dt_x = getattr(raw_ops[mm_indices[0]], "dtype", "float32") or "float32"
            inv_arr = (1.0 / best_scales).astype(DTYPE_TO_NUMPY[dt_x])
            input_rescale_edges[x_e] = (inv_edge, inv_arr, scaled_x_edge, dt_x)
            eff_x_edge = scaled_x_edge

        for m_idx, w_f, y_ref in zip(mm_indices, weights, ref_outs):
            mm_op = raw_ops[m_idx]
            w_edge = mm_op.inputs[1]
            use_sc = best_scales if (absorbed_into_norm or best_alpha > 0.0) else np.ones((k_dim,), dtype=np.float32)
            w_scaled = w_f * use_sc[:, None]
            bq, qsc, qzp = pack_weights_nbits(w_scaled, block_size=eff_bs, bits=bits, symmetric=symmetric)
            w_deq = dequantize_weights_nbits(bq, qsc, qzp, K=k_dim, N=w_f.shape[1], block_size=eff_bs, bits=bits)
            y_awq = (x_cat / use_sc[None, :]) @ w_deq
            out_sqnr = _compute_sqnr_db(y_ref, y_awq)

            bq_e = fresh(f"{w_edge}_q")
            sc_e = fresh(f"{w_edge}_s")
            extra_consts = [
                Constant([], [bq_e], value=bq, dtype="uint8", version="17"),
                Constant([], [sc_e], value=qsc, dtype="float32", version="17"),
            ]
            q_ins = [eff_x_edge, bq_e, sc_e]
            if qzp is not None:
                zp_e = fresh(f"{w_edge}_z")
                extra_consts.append(Constant([], [zp_e], value=qzp, dtype="uint8", version="17"))
                q_ins.append(zp_e)
            q_op = MatMulNBits(
                q_ins,
                list(mm_op.outputs),
                K=k_dim,
                N=w_f.shape[1],
                block_size=eff_bs,
                bits=bits,
                act_quant=1 if act_quant else 0,
                dtype=getattr(mm_op, "dtype", "float32") or "float32",
            )
            q_op.name = mm_op.name
            mm_replacements[m_idx] = (*extra_consts, q_op)
            if len(consumers_by_edge.get(w_edge, [])) == 1 and w_edge not in out_set:
                dead_consts.add(w_edge)

            layer_reports.append({
                "name": mm_op.name or w_edge,
                "best_alpha": round(best_alpha, 4),
                "absorbed_into_norm": absorbed_into_norm,
                "rtn_output_mse": rtn_mse,
                "awq_output_mse": best_mse,
                "mse_reduction_ratio": round(rtn_mse / max(1e-20, best_mse), 4) if best_mse > 0 else 1.0,
                "output_sqnr_db": round(out_sqnr, 3),
            })

    emitted_rescales = set()
    new_ops = []
    for idx, op in enumerate(raw_ops):
        if op.__class__.__name__ == "Constant" and len(op.outputs) == 1:
            oe = op.outputs[0]
            if oe in dead_consts:
                continue
            if oe in norm_scale_updates:
                st = op.static_tensor()
                c_up = Constant([], [oe], value=norm_scale_updates[oe], dtype=st.dtype, version="17")
                c_up.name = op.name
                new_ops.append(c_up)
                continue

        if idx in mm_replacements:
            orig_x = op.inputs[0]
            if orig_x in input_rescale_edges and orig_x not in emitted_rescales:
                inv_e, inv_a, sx_e, dt_x = input_rescale_edges[orig_x]
                new_ops.append(Constant([], [inv_e], value=inv_a, dtype=dt_x, version="17"))
                new_ops.append(MUL([orig_x, inv_e], [sx_e], dtype=dt_x, version="17"))
                emitted_rescales.add(orig_x)
            new_ops.extend(mm_replacements[idx])
            continue

        new_ops.append(op)
        for o_e in op.outputs:
            if o_e in input_rescale_edges and o_e not in emitted_rescales:
                inv_e, inv_a, sx_e, dt_x = input_rescale_edges[o_e]
                new_ops.append(Constant([], [inv_e], value=inv_a, dtype=dt_x, version="17"))
                new_ops.append(MUL([o_e, inv_e], [sx_e], dtype=dt_x, version="17"))
                emitted_rescales.add(o_e)

    awq_graph = Graph(
        new_ops,
        in_names,
        list(graph.output_name),
        model_name=f"{graph.model_name or 'llm'}_awq_w{bits}",
        optimize_ir=getattr(graph, "optimize_ir", True),
        device=getattr(graph, "device", "cpu"),
    )
    report = {
        "num_calibrated_layers": len(layer_reports),
        "num_norm_absorbed": sum(1 for r in layer_reports if r["absorbed_into_norm"]),
        "bits": bits,
        "block_size": block_size,
        "mean_output_sqnr_db": round(float(np.mean([r["output_sqnr_db"] for r in layer_reports])), 3) if layer_reports else 0.0,
        "layers": layer_reports,
    }
    return awq_graph, report


def build_mrope_3d_position_ids(
    token_ids: list[int] | np.ndarray,
    *,
    image_token_id: int,
    image_grids: list[tuple[int, int, int]],
) -> Tensor:
    ids = np.asarray(token_ids, dtype=np.int64)
    if ids.ndim == 1:
        ids = ids[None, :]
    b_sz, s_len = ids.shape
    pos_3d = np.zeros((3, b_sz, s_len), dtype=np.int64)
    grid_cursor = 0

    for b in range(b_sz):
        cur_pos = 0
        i = 0
        while i < s_len:
            if int(ids[b, i]) == int(image_token_id) and grid_cursor < len(image_grids):
                gt, gh, gw = (int(v) for v in image_grids[grid_cursor])
                grid_cursor += 1
                span = gt * gh * gw
                end = min(s_len, i + span)
                for k in range(end - i):
                    t_i = k // (gh * gw)
                    rem = k % (gh * gw)
                    h_i = rem // gw
                    w_i = rem % gw
                    pos_3d[0, b, i + k] = cur_pos + t_i
                    pos_3d[1, b, i + k] = cur_pos + h_i
                    pos_3d[2, b, i + k] = cur_pos + w_i
                cur_pos += max(gt, gh, gw)
                i = end
            else:
                pos_3d[0, b, i] = cur_pos
                pos_3d[1, b, i] = cur_pos
                pos_3d[2, b, i] = cur_pos
                cur_pos += 1
                i += 1
    return Tensor(*pos_3d.shape, dtype="int64", data=pos_3d)


def splice_multimodal_embeddings(
    text_embeds: Tensor | np.ndarray,
    vision_embeds_list: list[Tensor | np.ndarray],
    token_ids: list[int] | np.ndarray,
    *,
    image_token_id: int,
) -> Tensor:
    te = text_embeds.data if isinstance(text_embeds, Tensor) else np.asarray(text_embeds)
    dt = text_embeds.dtype if isinstance(text_embeds, Tensor) else "float32"
    ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
    te_2d = te[0] if te.ndim == 3 else te
    d = te_2d.shape[-1]

    chunks = []
    v_idx = 0
    i = 0
    n = len(ids)
    while i < n:
        if int(ids[i]) == int(image_token_id) and v_idx < len(vision_embeds_list):
            while i < n and int(ids[i]) == int(image_token_id):
                i += 1
            ve = vision_embeds_list[v_idx]
            va = ve.data if isinstance(ve, Tensor) else np.asarray(ve)
            va_2d = va.reshape(-1, d)
            chunks.append(va_2d)
            v_idx += 1
        else:
            start = i
            while i < n and int(ids[i]) != int(image_token_id):
                i += 1
            chunks.append(te_2d[start:i])
    merged = np.ascontiguousarray(np.concatenate(chunks, axis=0)[None, :, :])
    return Tensor(*merged.shape, dtype=dt, data=merged)


def build_mel_filterbank_and_window(
    *,
    n_fft: int = 400,
    n_mels: int = 80,
    sample_rate: int = 16000,
    win_length: int | None = None,
    f_min: float = 0.0,
    f_max: float | None = None,
    dtype: str = "float32",
) -> tuple[Tensor, Tensor]:
    wlen = n_fft if win_length is None else int(win_length)
    fmax = (sample_rate / 2.0) if f_max is None else float(f_max)

    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    mel_pts = mel_to_hz(np.linspace(hz_to_mel(f_min), hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_pts)
    ramps = np.subtract.outer(mel_pts, fft_freqs)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / max(fdiff[i], 1e-12)
        upper = ramps[i + 2] / max(fdiff[i + 1], 1e-12)
        fb[i] = np.maximum(0.0, np.minimum(lower, upper))
        enorm = 2.0 / max(mel_pts[i + 2] - mel_pts[i], 1e-12)
        fb[i] *= enorm

    angles = 2.0 * math.pi * np.arange(wlen, dtype=np.float64) / float(wlen)
    hann = 0.5 - 0.5 * np.cos(angles)
    np_dt = DTYPE_TO_NUMPY.get(dtype, np.float32)
    win_st = nn.normalize_onnx_array_to_storage(hann.astype(np_dt), dtype)
    fb_st = nn.normalize_onnx_array_to_storage(fb.astype(np_dt), dtype)
    return Tensor(wlen, dtype=dtype, data=win_st), Tensor(n_mels, n_freqs, dtype=dtype, data=fb_st)
