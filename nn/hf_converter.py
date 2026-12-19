import base64
import ctypes
import gc
import json
import mmap
from pathlib import Path
import re
import struct
import numpy as np

import nn
from nn import DTYPE_MAP, DTYPE_TO_NUMPY, Graph, Tensor
from nn.arch_ops import NSA_GATE_NONE, NSA_GATE_SIGMOID, NSA_GATE_SWISH, resolve_gdn_tc_mode_code, resolve_nsa_tc_mode_code
from nn.c_graph_executor import (
    CGraphExecStep,
    GOP_CONCAT,
    GOP_GATED_DELTANET,
    GOP_NSA_BLOCK_SPARSE_ATTN,
    GOP_PAGED_KV_INT4_APPEND,
    GOP_PAGED_NSA_KV_INT4,
    GOP_SWISH,
    GOP_ADD,
    GOP_QKV_ROPE_SPLIT,
    GOP_SPLIT_COLS,
    GOP_FLASH_ATTENTION,
    GOP_FLASH_ATTN_KV_INT4,
    GOP_MULTIMODAL_ROPE,
    GOP_FLASH_ATTN_KV_QUANT,
    GOP_GATHER,
    GOP_GATHER_BLOCK_QUANT,
    GOP_GEGLU,
    GOP_MATMUL,
    GOP_MATMUL_NBITS,
    GOP_MATMUL_TRANSB,
    GOP_MOE_FFN,
    GOP_MUL,
    GOP_RMS_NORM,
    GOP_SLICE_TAIL_TOKENS,
    GOP_ROTARY_EMBEDDING,
    GOP_SIGMOID,
    GOP_SWIGLU,
    GOP_TANH,
    _make_step,
)
from nn.llm_tools import build_rope_cos_sin_cache, pack_weights_iq4_nl, pack_weights_nbits, pack_weights_q3_k, pack_weights_q4_k, parse_hf_rope_scaling
from nn.otplan import (
    OTPLAN_MAGIC,
    OTPLAN_STORAGE_ARENA_POOL,
    OTPLAN_STORAGE_AUTO_POS_IDS,
    OTPLAN_STORAGE_CONSTANT_BLOB,
    OTPLAN_STORAGE_DUMMY_EMPTY,
    OTPLAN_STORAGE_EXTERNAL_IO,
    OTPLAN_STORAGE_KV_INPLACE_VIEW,
    OTPLAN_STORAGE_PERSISTENT_KV_SEQ,
    OTPLAN_STORAGE_PERSISTENT_PAGED_KV,
    OTPLAN_STORAGE_PERSISTENT_STATE,
    OTPLAN_VERSION,
    _HEADER_STRUCT,
    _IO_DESC_STRUCT,
    _SLOT_DESC_STRUCT,
    _align64,
    _pack_fixed_name,
)
from nn.vlm_quant_tools import serialize_otbpe_vocabulary


_SAFETENSORS_TO_LOGICAL = {
    "F32": ("float32", np.float32, 4),
    "F16": ("float16", np.float16, 2),
    "BF16": ("bfloat16", np.uint16, 2),
    "F64": ("float64", np.float64, 8),
    "I8": ("int8", np.int8, 1),
    "U8": ("uint8", np.uint8, 1),
    "I16": ("int16", np.int16, 2),
    "U16": ("uint16", np.uint16, 2),
    "I32": ("int32", np.int32, 4),
    "U32": ("uint32", np.uint32, 4),
    "I64": ("int64", np.int64, 8),
    "U64": ("uint64", np.uint64, 8),
    "BOOL": ("bool", np.bool_, 1),
    "F8_E4M3": ("float8_e4m3", np.uint8, 1),
    "F8_E5M2": ("float8_e5m2", np.uint8, 1),
}

_LOGICAL_TO_SAFETENSORS = {
    "float32": "F32",
    "float16": "F16",
    "bfloat16": "BF16",
    "float64": "F64",
    "int8": "I8",
    "uint8": "U8",
    "int16": "I16",
    "uint16": "U16",
    "int32": "I32",
    "uint32": "U32",
    "int64": "I64",
    "uint64": "U64",
    "bool": "BOOL",
    "float8_e4m3": "F8_E4M3",
    "float8_e5m2": "F8_E5M2",
}

_HEX_BYTE_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def save_safetensors_file(
    output_path: str | Path,
    tensors: dict[str, np.ndarray | Tensor],
    *,
    metadata: dict[str, str] | None = None,
) -> dict:
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    header_obj = {}
    if metadata:
        header_obj["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    raw_chunks = []
    cur_off = 0
    for name, val in tensors.items():
        if isinstance(val, Tensor):
            logical_dt = val.dtype
            arr = np.ascontiguousarray(nn.normalize_onnx_array_to_storage(val.data, logical_dt))
            shape = [int(d) for d in val.size]
            st_code = _LOGICAL_TO_SAFETENSORS.get(logical_dt)
        elif isinstance(val, tuple) and len(val) == 2:
            arr = np.ascontiguousarray(val[0])
            dt_tag = str(val[1])
            st_code = dt_tag if dt_tag in _SAFETENSORS_TO_LOGICAL else _LOGICAL_TO_SAFETENSORS.get(dt_tag)
            shape = [int(d) for d in arr.shape]
            logical_dt = dt_tag
        else:
            arr = np.ascontiguousarray(val)
            logical_dt = nn.NUMPY_TO_DTYPE.get(arr.dtype.type, "float32")
            shape = [int(d) for d in arr.shape]
            st_code = _LOGICAL_TO_SAFETENSORS.get(logical_dt)
        if st_code is None:
            raise ValueError(f"Unsupported dtype {logical_dt!r} for safetensors export")
        raw = arr.tobytes()
        end_off = cur_off + len(raw)
        header_obj[str(name)] = {
            "dtype": st_code,
            "shape": shape,
            "data_offsets": [cur_off, end_off],
        }
        raw_chunks.append(raw)
        cur_off = end_off

    hdr_bytes = json.dumps(header_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad_len = (8 - (len(hdr_bytes) % 8)) % 8
    if pad_len > 0:
        hdr_bytes = hdr_bytes + (b" " * pad_len)

    with out_p.open("wb") as fp:
        fp.write(struct.pack("<Q", len(hdr_bytes)))
        fp.write(hdr_bytes)
        for chunk in raw_chunks:
            fp.write(chunk)

    return {
        "path": str(out_p),
        "num_tensors": len(tensors),
        "file_bytes": int(8 + len(hdr_bytes) + cur_off),
    }


class _SingleSafeTensorsMMap:
    def __init__(self, path: Path):
        self.path = path
        self._fp = path.open("rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        if len(self._mm) < 8:
            self.close()
            raise ValueError(f"Invalid safetensors file {path}: shorter than 8 bytes")
        hdr_len = struct.unpack_from("<Q", self._mm, 0)[0]
        if 8 + hdr_len > len(self._mm):
            self.close()
            raise ValueError(f"Invalid safetensors header length in {path}")
        hdr_raw = bytes(self._mm[8 : 8 + hdr_len]).decode("utf-8")
        parsed = json.loads(hdr_raw)
        self.metadata = parsed.pop("__metadata__", {})
        self.entries = parsed
        self.data_base = 8 + hdr_len

    def get_meta(self, name: str) -> tuple[tuple[int, ...], str]:
        info = self.entries[name]
        st_dt = info["dtype"]
        if st_dt not in _SAFETENSORS_TO_LOGICAL:
            raise ValueError(f"Unsupported safetensors dtype {st_dt!r} for {name!r}")
        logical_dt, _, _ = _SAFETENSORS_TO_LOGICAL[st_dt]
        return tuple(int(d) for d in info["shape"]), logical_dt

    def get_view(self, name: str) -> tuple[np.ndarray, str]:
        info = self.entries[name]
        st_dt = info["dtype"]
        if st_dt not in _SAFETENSORS_TO_LOGICAL:
            raise ValueError(f"Unsupported safetensors dtype {st_dt!r} for {name!r}")
        logical_dt, np_dt, _ = _SAFETENSORS_TO_LOGICAL[st_dt]
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        shape = tuple(int(d) for d in info["shape"])
        mv = memoryview(self._mm)[self.data_base + start : self.data_base + end]
        arr = np.frombuffer(mv, dtype=np_dt).reshape(shape)
        return arr, logical_dt

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm.close()
            except BufferError:
                gc.collect()
                self._mm.close()
            self._mm = None
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None


class SafeTensorsArchive:
    def __init__(self, source: str | Path):
        p = Path(source).expanduser().resolve()
        self._shards: dict[str, _SingleSafeTensorsMMap] = {}
        self._weight_map: dict[str, str] = {}
        if p.is_dir():
            idx_p = p / "model.safetensors.index.json"
            single_p = p / "model.safetensors"
            if idx_p.exists():
                idx_obj = json.loads(idx_p.read_text(encoding="utf-8"))
                for t_name, shard_rel in idx_obj.get("weight_map", {}).items():
                    sp = (p / shard_rel).resolve()
                    sp_key = str(sp)
                    if sp_key not in self._shards:
                        self._shards[sp_key] = _SingleSafeTensorsMMap(sp)
                    self._weight_map[t_name] = sp_key
            elif single_p.exists():
                sp_key = str(single_p)
                shard = _SingleSafeTensorsMMap(single_p)
                self._shards[sp_key] = shard
                for t_name in shard.entries:
                    self._weight_map[t_name] = sp_key
            else:
                st_files = sorted(p.glob("*.safetensors"))
                if not st_files:
                    raise FileNotFoundError(f"No .safetensors files found in {p}")
                for sf in st_files:
                    sp_key = str(sf.resolve())
                    shard = _SingleSafeTensorsMMap(sf.resolve())
                    self._shards[sp_key] = shard
                    for t_name in shard.entries:
                        self._weight_map[t_name] = sp_key
        else:
            if p.name.endswith(".index.json"):
                idx_obj = json.loads(p.read_text(encoding="utf-8"))
                for t_name, shard_rel in idx_obj.get("weight_map", {}).items():
                    sp = (p.parent / shard_rel).resolve()
                    sp_key = str(sp)
                    if sp_key not in self._shards:
                        self._shards[sp_key] = _SingleSafeTensorsMMap(sp)
                    self._weight_map[t_name] = sp_key
            else:
                sp_key = str(p)
                shard = _SingleSafeTensorsMMap(p)
                self._shards[sp_key] = shard
                for t_name in shard.entries:
                    self._weight_map[t_name] = sp_key

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def keys(self) -> list[str]:
        return list(self._weight_map.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._weight_map

    def get_tensor_meta(self, name: str) -> tuple[tuple[int, ...], str]:
        sp_key = self._weight_map[name]
        return self._shards[sp_key].get_meta(name)

    def get_view(self, name: str) -> tuple[np.ndarray, str]:
        sp_key = self._weight_map[name]
        return self._shards[sp_key].get_view(name)

    def get_float32(self, name: str, *, copy: bool = True) -> np.ndarray:
        view, logical_dt = self.get_view(name)
        if logical_dt == "float32":
            return np.array(view, dtype=np.float32, copy=copy)
        return np.asarray(nn.storage_to_onnx_array(np.array(view, copy=True), logical_dt), dtype=np.float32)

    def get_tensor(self, name: str, *, target_dtype: str | None = None) -> Tensor:
        view, logical_dt = self.get_view(name)
        if target_dtype is None or target_dtype == logical_dt:
            arr = np.array(view, copy=True)
            return Tensor(*arr.shape, dtype=logical_dt, data=arr)
        f32 = self.get_float32(name)
        np_dt = DTYPE_TO_NUMPY[target_dtype]
        st = nn.normalize_onnx_array_to_storage(f32.astype(np_dt), target_dtype)
        return Tensor(*f32.shape, dtype=target_dtype, data=st)

    def close(self) -> None:
        for shard in self._shards.values():
            shard.close()
        self._shards.clear()


def _gpt2_byte_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b in zip(bs, cs)} if False else {b: chr(c) for b, c in zip(bs, cs)}


_GPT2_BYTE_TO_UNI = _gpt2_byte_to_unicode()
_GPT2_UNI_TO_BYTE = {u: b for b, u in _GPT2_BYTE_TO_UNI.items()}


def encode_bytes_to_gpt2_unicode(raw: bytes) -> str:
    return "".join(_GPT2_BYTE_TO_UNI[b] for b in raw)


def _decode_hf_token_to_bytes(tok_str: str, *, is_byte_level: bool, sp_space_prefix: bool) -> bytes:
    m = _HEX_BYTE_RE.match(tok_str)
    if m:
        return bytes([int(m.group(1), 16)])
    if is_byte_level and all(ch in _GPT2_UNI_TO_BYTE for ch in tok_str):
        return bytes(_GPT2_UNI_TO_BYTE[ch] for ch in tok_str)
    if sp_space_prefix and "\u2581" in tok_str:
        return tok_str.replace("\u2581", " ").encode("utf-8")
    return tok_str.encode("utf-8")


def _detect_hf_pretok_mode(tok_obj: dict, str_to_id: dict[str, int], is_byte_level: bool) -> str:
    pre_raw = json.dumps(tok_obj.get("pre_tokenizer", {}), ensure_ascii=False)
    if "\\p{N}{1,3}" in pre_raw or "{1,3}" in pre_raw:
        return "llama3"
    if '"individual_digits": true' in pre_raw.lower() or "\\p{N}|" in pre_raw:
        return "qwen2"
    if "<|begin_of_text|>" in str_to_id or "<|eot_id|>" in str_to_id:
        return "llama3"
    if "<|im_start|>" in str_to_id and is_byte_level:
        return "qwen2"
    if is_byte_level:
        return "gpt2"
    return "whitespace"


def convert_hf_tokenizer_json_to_otbpe(
    tokenizer_source: str | Path | dict,
    output_path: str | Path,
    *,
    bos_token: str | None = None,
    eos_token: str | None = None,
    pretok_mode: str = "auto",
) -> dict:
    cfg_extra = {}
    if isinstance(tokenizer_source, dict):
        tok_obj = tokenizer_source
    else:
        src_p = Path(tokenizer_source).expanduser().resolve()
        if src_p.is_dir():
            tj_path = src_p / "tokenizer.json"
            tc_path = src_p / "tokenizer_config.json"
            if tc_path.exists():
                cfg_extra = json.loads(tc_path.read_text(encoding="utf-8"))
        else:
            tj_path = src_p
            tc_cand = src_p.parent / "tokenizer_config.json"
            if tc_cand.exists():
                cfg_extra = json.loads(tc_cand.read_text(encoding="utf-8"))
        tok_obj = json.loads(tj_path.read_text(encoding="utf-8"))

    model_obj = tok_obj.get("model", {})
    vocab_dict: dict[str, int] = dict(model_obj.get("vocab", {}))
    raw_merges = list(model_obj.get("merges", []))
    added_tokens = list(tok_obj.get("added_tokens", []))

    pre_str = json.dumps(tok_obj.get("pre_tokenizer", {})) + json.dumps(tok_obj.get("decoder", {}))
    is_byte_level = ("ByteLevel" in pre_str) or any("\u0120" in k for k in list(vocab_dict.keys())[:256])
    sp_space = ("\u2581" in pre_str) or any("\u2581" in k for k in list(vocab_dict.keys())[:256])

    special_ids: set[int] = set()
    str_to_id: dict[str, int] = dict(vocab_dict)
    for at in added_tokens:
        tid = int(at["id"])
        content = str(at["content"])
        str_to_id[content] = tid
        if at.get("special", False):
            special_ids.add(tid)

    eff_pretok = _detect_hf_pretok_mode(tok_obj, str_to_id, is_byte_level) if pretok_mode == "auto" else pretok_mode.lower()

    max_id = max(str_to_id.values()) if str_to_id else -1
    token_bytes_list: list[bytes] = [b""] * (max_id + 1)
    assigned = [False] * (max_id + 1)

    for tok_s, tid in str_to_id.items():
        if tid in special_ids:
            token_bytes_list[tid] = tok_s.encode("utf-8")
        else:
            token_bytes_list[tid] = _decode_hf_token_to_bytes(
                tok_s, is_byte_level=is_byte_level, sp_space_prefix=sp_space
            )
        assigned[tid] = True

    existing_single_bytes = {}
    for tid, tb in enumerate(token_bytes_list):
        if assigned[tid] and tid not in special_ids and len(tb) == 1 and tb[0] not in existing_single_bytes:
            existing_single_bytes[tb[0]] = tid

    for b_val in range(256):
        if b_val not in existing_single_bytes:
            new_id = len(token_bytes_list)
            token_bytes_list.append(bytes([b_val]))
            existing_single_bytes[b_val] = new_id

    merges: list[tuple[int, int, int]] = []
    for item in raw_merges:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            ls, rs = str(item[0]), str(item[1])
        else:
            s_item = str(item)
            sep = s_item.find(" ")
            if sep <= 0:
                continue
            ls, rs = s_item[:sep], s_item[sep + 1 :]
        ms = ls + rs
        if ls in str_to_id and rs in str_to_id and ms in str_to_id:
            merges.append((int(str_to_id[ls]), int(str_to_id[rs]), int(str_to_id[ms])))

    def resolve_tok_name(val) -> str | None:
        if isinstance(val, str):
            return val
        if isinstance(val, dict) and "content" in val:
            return str(val["content"])
        return None

    bos_s = bos_token or resolve_tok_name(cfg_extra.get("bos_token"))
    eos_s = eos_token or resolve_tok_name(cfg_extra.get("eos_token"))
    bos_id = str_to_id.get(bos_s, -1) if bos_s else -1
    eos_id = str_to_id.get(eos_s, -1) if eos_s else -1
    if bos_id < 0:
        for cand in ("<|bos|>", "<|begin_of_text|>", "<s>"):
            if cand in str_to_id:
                bos_id = str_to_id[cand]
                break
    if eos_id < 0:
        for cand in ("<|eos|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>"):
            if cand in str_to_id:
                eos_id = str_to_id[cand]
                break

    blob = serialize_otbpe_vocabulary(
        token_bytes_list,
        merges,
        special_token_ids=special_ids,
        bos_id=bos_id,
        eos_id=eos_id,
        pretok_mode=eff_pretok,
    )
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(blob)
    return {
        "path": str(out_p),
        "vocab_size": len(token_bytes_list),
        "num_merges": len(merges),
        "num_special_tokens": len(special_ids),
        "bos_id": int(bos_id),
        "eos_id": int(eos_id),
        "pretok_mode": eff_pretok,
        "file_bytes": len(blob),
    }


def convert_tiktoken_to_otbpe(
    tiktoken_source: str | Path,
    output_path: str | Path,
    *,
    special_tokens: dict[str, int] | None = None,
    bos_token: str | None = None,
    eos_token: str | None = None,
    pretok_mode: str = "llama3",
) -> dict:
    src_p = Path(tiktoken_source).expanduser().resolve()
    ranked_entries: list[tuple[int, bytes]] = []
    for raw_line in src_p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            continue
        tb = base64.b64decode(parts[0])
        rank = int(parts[1])
        ranked_entries.append((rank, tb))
    ranked_entries.sort(key=lambda x: x[0])

    sp_dict = dict(special_tokens or {})
    max_rank = max((r for r, _ in ranked_entries), default=-1)
    if sp_dict:
        max_rank = max(max_rank, max(int(v) for v in sp_dict.values()))

    token_bytes_list: list[bytes] = [b""] * (max_rank + 1)
    bytes_to_id: dict[bytes, int] = {}
    for rank, tb in ranked_entries:
        token_bytes_list[rank] = tb
        bytes_to_id[tb] = rank

    special_ids: set[int] = set()
    for sp_str, sp_id in sp_dict.items():
        sid = int(sp_id)
        token_bytes_list[sid] = sp_str.encode("utf-8")
        special_ids.add(sid)

    for b_val in range(256):
        sb = bytes([b_val])
        if sb not in bytes_to_id:
            nid = len(token_bytes_list)
            token_bytes_list.append(sb)
            bytes_to_id[sb] = nid

    def bpe_split_for_merge_recovery(token_b: bytes, max_allowed_rank: int) -> list[int]:
        parts = [bytes_to_id[bytes([b])] for b in token_b]
        while len(parts) >= 2:
            best_pos = -1
            best_rank = max_allowed_rank
            best_id = -1
            for idx in range(len(parts) - 1):
                cand = token_bytes_list[parts[idx]] + token_bytes_list[parts[idx + 1]]
                cid = bytes_to_id.get(cand, -1)
                if 0 <= cid < best_rank:
                    best_rank = cid
                    best_pos = idx
                    best_id = cid
            if best_pos < 0:
                break
            parts[best_pos] = best_id
            del parts[best_pos + 1]
        return parts

    merges: list[tuple[int, int, int]] = []
    for rank, tb in ranked_entries:
        if len(tb) < 2:
            continue
        split_ids = bpe_split_for_merge_recovery(tb, rank)
        if len(split_ids) == 2:
            merges.append((int(split_ids[0]), int(split_ids[1]), int(rank)))

    bos_id = sp_dict.get(bos_token, -1) if bos_token else -1
    eos_id = sp_dict.get(eos_token, -1) if eos_token else -1

    blob = serialize_otbpe_vocabulary(
        token_bytes_list,
        merges,
        special_token_ids=special_ids,
        bos_id=bos_id,
        eos_id=eos_id,
        pretok_mode=pretok_mode,
    )
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(blob)
    return {
        "path": str(out_p),
        "vocab_size": len(token_bytes_list),
        "num_merges": len(merges),
        "num_special_tokens": len(special_ids),
        "pretok_mode": pretok_mode,
        "file_bytes": len(blob),
    }


_AWQ_GEMM_SHIFTS = (0, 16, 4, 20, 8, 24, 12, 28)
_LINEAR_NIBBLE_SHIFTS = (0, 4, 8, 12, 16, 20, 24, 28)


def _pack_raw_q4_nk_to_nbits(
    q_nk: np.ndarray,
    scales_ng: np.ndarray,
    zp_ng: np.ndarray | None,
    *,
    group_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    n_dim, k_dim = q_nk.shape
    n_groups = k_dim // group_size
    q_blks = q_nk.reshape(n_dim, n_groups, group_size // 2, 2).astype(np.uint8)
    b_quant = np.ascontiguousarray((q_blks[:, :, :, 0] & 0x0F) | ((q_blks[:, :, :, 1] & 0x0F) << 4), dtype=np.uint8)
    scales_out = np.ascontiguousarray(scales_ng, dtype=np.float32)
    if zp_ng is None:
        return b_quant, scales_out, None
    zp_u8 = np.asarray(zp_ng, dtype=np.uint8)
    zp_cols = (n_groups + 1) // 2
    if n_groups % 2 != 0:
        zp_pad = np.pad(zp_u8, ((0, 0), (0, 1)), mode="constant", constant_values=8)
    else:
        zp_pad = zp_u8
    zp_pairs = zp_pad.reshape(n_dim, zp_cols, 2)
    zp_packed = np.ascontiguousarray((zp_pairs[:, :, 0] & 0x0F) | ((zp_pairs[:, :, 1] & 0x0F) << 4), dtype=np.uint8)
    return b_quant, scales_out, zp_packed


def pack_awq_linear_tensors(
    weight_kn: np.ndarray,
    *,
    group_size: int = 128,
    version: str = "gemm",
) -> dict[str, np.ndarray]:
    w = np.asarray(weight_kn, dtype=np.float32)
    k_dim, n_dim = w.shape
    if k_dim % group_size != 0 or n_dim % 8 != 0:
        raise ValueError(f"AWQ requires K%group_size==0 and N%8==0, got K={k_dim}, N={n_dim}, group={group_size}")
    n_groups = k_dim // group_size
    w_grp = w.reshape(n_groups, group_size, n_dim)
    w_min = np.min(w_grp, axis=1)
    w_max = np.max(w_grp, axis=1)
    span = w_max - w_min
    scales = np.where(span > 1e-12, span / 15.0, 1.0).astype(np.float16)
    sc_f32 = scales.astype(np.float32)
    zp = np.clip(np.round(-w_min / sc_f32), 0, 15).astype(np.uint32)
    q = np.clip(np.round(w_grp / sc_f32[:, None, :] + zp[:, None, :].astype(np.float32)), 0, 15).astype(np.uint32)
    q_kn = q.reshape(k_dim, n_dim)

    shifts = _AWQ_GEMM_SHIFTS if str(version).lower() == "gemm" else _LINEAR_NIBBLE_SHIFTS
    qw_u32 = np.zeros((k_dim, n_dim // 8), dtype=np.uint32)
    qz_u32 = np.zeros((n_groups, n_dim // 8), dtype=np.uint32)
    q8 = q_kn.reshape(k_dim, n_dim // 8, 8)
    z8 = zp.reshape(n_groups, n_dim // 8, 8)
    for c_i, sh in enumerate(shifts):
        qw_u32 |= (q8[:, :, c_i] & 0xF) << np.uint32(sh)
        qz_u32 |= (z8[:, :, c_i] & 0xF) << np.uint32(sh)
    return {
        "qweight": np.ascontiguousarray(qw_u32.view(np.int32)),
        "qzeros": np.ascontiguousarray(qz_u32.view(np.int32)),
        "scales": np.ascontiguousarray(scales),
    }


def unpack_awq_linear_to_nbits(
    qweight: np.ndarray,
    qzeros: np.ndarray | None,
    scales: np.ndarray,
    *,
    version: str = "gemm",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    qw_u32 = np.asarray(qweight).view(np.uint32)
    sc_f32 = np.asarray(scales, dtype=np.float32)
    k_dim = int(qw_u32.shape[0])
    n_dim = int(qw_u32.shape[1]) * 8
    n_groups = int(sc_f32.shape[0])
    group_size = k_dim // n_groups
    shifts = _AWQ_GEMM_SHIFTS if str(version).lower() == "gemm" else _LINEAR_NIBBLE_SHIFTS

    q_kn = np.empty((k_dim, n_dim // 8, 8), dtype=np.uint8)
    for c_i, sh in enumerate(shifts):
        q_kn[:, :, c_i] = ((qw_u32 >> np.uint32(sh)) & 0xF).astype(np.uint8)
    q_nk = np.ascontiguousarray(q_kn.reshape(k_dim, n_dim).T)

    if qzeros is not None:
        qz_u32 = np.asarray(qzeros).view(np.uint32)
        z_gn = np.empty((n_groups, n_dim // 8, 8), dtype=np.uint8)
        for c_i, sh in enumerate(shifts):
            z_gn[:, :, c_i] = ((qz_u32 >> np.uint32(sh)) & 0xF).astype(np.uint8)
        zp_ng = np.ascontiguousarray(z_gn.reshape(n_groups, n_dim).T)
    else:
        zp_ng = np.full((n_dim, n_groups), 8, dtype=np.uint8)

    sc_ng = np.ascontiguousarray(sc_f32.T)
    bq, sc_out, zp_out = _pack_raw_q4_nk_to_nbits(q_nk, sc_ng, zp_ng, group_size=group_size)
    return bq, sc_out, zp_out, k_dim, n_dim, group_size


def pack_gptq_linear_tensors(
    weight_kn: np.ndarray,
    *,
    group_size: int = 128,
    desc_act: bool = False,
    perm: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    w = np.asarray(weight_kn, dtype=np.float32)
    k_dim, n_dim = w.shape
    if k_dim % 8 != 0 or k_dim % group_size != 0 or n_dim % 8 != 0:
        raise ValueError(f"GPTQ requires K%8==0, K%group_size==0, N%8==0, got K={k_dim}, N={n_dim}, group={group_size}")
    n_groups = k_dim // group_size
    if desc_act:
        if perm is None:
            act_norm = np.linalg.norm(w, axis=1)
            order = np.argsort(-act_norm).astype(np.int32)
        else:
            order = np.asarray(perm, dtype=np.int32)
        inv_order = np.argsort(order)
        g_idx = (inv_order // group_size).astype(np.int32)
        w_ord = w[order, :]
    else:
        g_idx = (np.arange(k_dim, dtype=np.int32) // group_size).astype(np.int32)
        w_ord = w

    w_grp = w_ord.reshape(n_groups, group_size, n_dim)
    w_min = np.min(w_grp, axis=1)
    w_max = np.max(w_grp, axis=1)
    span = w_max - w_min
    scales = np.where(span > 1e-12, span / 15.0, 1.0).astype(np.float16)
    sc_f32 = scales.astype(np.float32)
    zp = np.clip(np.round(-w_min / sc_f32), 1, 15).astype(np.uint32)

    sc_per_k = sc_f32[g_idx, :]
    zp_per_k = zp[g_idx, :]
    q_kn = np.clip(np.round(w / sc_per_k + zp_per_k.astype(np.float32)), 0, 15).astype(np.uint32)

    qw_u32 = np.zeros((k_dim // 8, n_dim), dtype=np.uint32)
    q8 = q_kn.reshape(k_dim // 8, 8, n_dim)
    for r_i in range(8):
        qw_u32 |= (q8[:, r_i, :] & 0xF) << np.uint32(r_i * 4)

    qz_u32 = np.zeros((n_groups, n_dim // 8), dtype=np.uint32)
    z8 = ((zp - 1) & 0xF).reshape(n_groups, n_dim // 8, 8)
    for c_i in range(8):
        qz_u32 |= z8[:, :, c_i] << np.uint32(c_i * 4)

    return {
        "qweight": np.ascontiguousarray(qw_u32.view(np.int32)),
        "qzeros": np.ascontiguousarray(qz_u32.view(np.int32)),
        "scales": np.ascontiguousarray(scales),
        "g_idx": np.ascontiguousarray(g_idx, dtype=np.int32),
    }


def unpack_gptq_linear_to_nbits(
    qweight: np.ndarray,
    qzeros: np.ndarray | None,
    scales: np.ndarray,
    g_idx: np.ndarray | None = None,
    *,
    zero_plus_one: bool = True,
    target_format: str = "standard",
    fallback_block_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int, int, int, str]:
    qw_u32 = np.asarray(qweight).view(np.uint32)
    sc_f32 = np.asarray(scales, dtype=np.float32)
    k_dim = int(qw_u32.shape[0]) * 8
    n_dim = int(qw_u32.shape[1])
    n_groups = int(sc_f32.shape[0])
    group_size = k_dim // n_groups

    q_rows = np.empty((k_dim // 8, 8, n_dim), dtype=np.uint8)
    for r_i in range(8):
        q_rows[:, r_i, :] = ((qw_u32 >> np.uint32(r_i * 4)) & 0xF).astype(np.uint8)
    q_kn = q_rows.reshape(k_dim, n_dim)

    if qzeros is not None:
        qz_u32 = np.asarray(qzeros).view(np.uint32)
        z_gn = np.empty((n_groups, n_dim // 8, 8), dtype=np.uint8)
        inc = 1 if zero_plus_one else 0
        for c_i in range(8):
            nib = ((qz_u32 >> np.uint32(c_i * 4)) & 0xF).astype(np.uint8)
            z_gn[:, :, c_i] = ((nib + inc) & 0xF).astype(np.uint8)
        zp_gn = z_gn.reshape(n_groups, n_dim)
    else:
        zp_gn = np.full((n_groups, n_dim), 8, dtype=np.uint8)

    is_contiguous = True
    if g_idx is not None:
        g_arr = np.asarray(g_idx, dtype=np.int32).reshape(-1)
        expected_g = np.arange(k_dim, dtype=np.int32) // group_size
        is_contiguous = bool(g_arr.shape[0] == k_dim and np.array_equal(g_arr, expected_g))

    if is_contiguous and str(target_format).lower() != "q4_k":
        q_nk = np.ascontiguousarray(q_kn.T)
        sc_ng = np.ascontiguousarray(sc_f32.T)
        zp_ng = np.ascontiguousarray(zp_gn.T)
        bq, sc_out, zp_out = _pack_raw_q4_nk_to_nbits(q_nk, sc_ng, zp_ng, group_size=group_size)
        return bq, sc_out, zp_out, k_dim, n_dim, group_size, "float32"

    g_use = (np.arange(k_dim, dtype=np.int32) // group_size) if g_idx is None else np.asarray(g_idx, dtype=np.int32).reshape(-1)
    w_kn = (q_kn.astype(np.float32) - zp_gn[g_use, :].astype(np.float32)) * sc_f32[g_use, :]
    if str(target_format).lower() == "q4_k":
        bq, meta = pack_weights_q4_k(w_kn)
        return bq, meta, None, k_dim, n_dim, 256, "uint8"
    eff_bs = min(int(fallback_block_size), group_size)
    if eff_bs % 2 != 0:
        eff_bs += 1
    bq, sc_out, zp_out = pack_weights_nbits(w_kn, block_size=eff_bs, bits=4, symmetric=False)
    return bq, sc_out, zp_out, k_dim, n_dim, eff_bs, "float32"


def _dtype_itemsize(dt: str) -> int:
    return int(np.dtype(DTYPE_TO_NUMPY[dt]).itemsize)


def _shape_nbytes(shape: tuple[int, ...], dt: str) -> int:
    cnt = 1
    for d in shape:
        cnt *= int(d)
    return cnt * _dtype_itemsize(dt)


class _OTPlanStreamBuilder:
    def __init__(self):
        self.slot_shapes: list[tuple[int, ...]] = []
        self.slot_dtypes: list[str] = []
        self.steps: list[CGraphExecStep] = []
        self.ext_inputs: list[tuple[str, int]] = []
        self.ext_outputs: list[tuple[str, int]] = []
        self.state_slots: dict[int, tuple[int, int]] = {}
        self.const_producers: dict[int, tuple] = {}
        self.const_group_writers: list[tuple[list[int], object]] = []

    def add_slot(self, shape: tuple[int, ...], dtype: str) -> int:
        idx = len(self.slot_shapes)
        self.slot_shapes.append(tuple(int(d) for d in shape))
        self.slot_dtypes.append(str(dtype))
        return idx

    def add_ext_input(self, name: str, shape: tuple[int, ...], dtype: str) -> int:
        s = self.add_slot(shape, dtype)
        self.ext_inputs.append((name, s))
        return s

    def add_ext_output(self, name: str, slot_idx: int) -> None:
        self.ext_outputs.append((name, int(slot_idx)))

    def add_state_pair(self, past_shape: tuple[int, ...], dtype: str, kind_code: int, present_slot: int = -1, max_seq_len: int = 0) -> int:
        ps = self.add_slot(past_shape, dtype)
        pres_u32 = 0xFFFFFFFF if present_slot < 0 else (int(present_slot) & 0xFFFFFFFF)
        packed_meta = ((int(max_seq_len) & 0xFFFFFFFF) << 32) | pres_u32
        self.state_slots[ps] = (int(kind_code), int(packed_meta))
        return ps

    def bind_state_present(self, past_slot: int, present_slot: int, max_seq_len: int) -> None:
        kind_code, _ = self.state_slots[past_slot]
        packed_meta = ((int(max_seq_len) & 0xFFFFFFFF) << 32) | (int(present_slot) & 0xFFFFFFFF)
        self.state_slots[past_slot] = (kind_code, packed_meta)

    def add_const_group(self, slot_specs: list[tuple[tuple[int, ...], str]], loader_fn) -> list[int]:
        s_ids = []
        for shp, dt in slot_specs:
            s = self.add_slot(shp, dt)
            self.const_producers[s] = (shp, dt)
            s_ids.append(s)
        self.const_group_writers.append((s_ids, loader_fn))
        return s_ids

    def add_step(self, opcode: int, ins: list[int], outs: list[int], iparams=(), fparams=(), dparams=()) -> None:
        self.steps.append(_make_step(opcode, ins, outs, iparams=iparams, fparams=fparams, dparams=dparams))

    def write_streaming_otplan(self, output_path: str | Path, *, prefer_cuda: bool = False) -> dict:
        num_slots = len(self.slot_shapes)
        num_steps = len(self.steps)
        in_set = {s for _, s in self.ext_inputs}
        out_set = {s for _, s in self.ext_outputs}
        const_set = set(self.const_producers.keys())
        state_set = set(self.state_slots.keys())

        birth = [-1] * num_slots
        death = [-1] * num_slots
        for st_i, st in enumerate(self.steps):
            for k in range(st.num_outputs):
                o = st.outputs[k]
                if o >= 0 and birth[o] < 0:
                    birth[o] = st_i
                    if death[o] < st_i:
                        death[o] = st_i
            for k in range(st.num_inputs):
                inp = st.inputs[k]
                if inp >= 0 and death[inp] < st_i:
                    death[inp] = st_i

        kv_inplace_views: set[int] = set()
        for ps, (kind_c, packed) in self.state_slots.items():
            pres_s = int(packed & 0xFFFFFFFF)
            max_s = int((packed >> 32) & 0xFFFFFFFF)
            if pres_s != 0xFFFFFFFF and 0 <= pres_s < num_slots:
                if kind_c in (OTPLAN_STORAGE_PERSISTENT_KV_SEQ, OTPLAN_STORAGE_PERSISTENT_PAGED_KV) and max_s > 0 and pres_s not in out_set:
                    kv_inplace_views.add(pres_s)
                else:
                    death[pres_s] = max(death[pres_s], num_steps)

        unpooled_bytes = 0
        slot_nbytes = [0] * num_slots
        inter_slots = []
        for s in range(num_slots):
            nb = _shape_nbytes(self.slot_shapes[s], self.slot_dtypes[s])
            slot_nbytes[s] = nb
            if s in in_set or s in out_set or s in const_set or s in state_set or s in kv_inplace_views:
                continue
            if birth[s] >= 0:
                unpooled_bytes += nb
                inter_slots.append(s)

        inter_slots.sort(key=lambda s: (birth[s], -slot_nbytes[s]))
        pool_caps: list[int] = []
        pool_busy: list[int] = []
        slot_to_arena: dict[int, int] = {}
        for s in inter_slots:
            b_st = birth[s]
            d_st = max(b_st, death[s])
            req = max(64, slot_nbytes[s])
            best_id = -1
            best_delta = None
            largest_id = -1
            largest_cap = -1
            for aid, (cap, busy) in enumerate(zip(pool_caps, pool_busy)):
                if busy < b_st:
                    if cap >= req:
                        dl = cap - req
                        if best_delta is None or dl < best_delta:
                            best_delta = dl
                            best_id = aid
                    if cap > largest_cap:
                        largest_cap = cap
                        largest_id = aid
            if best_id >= 0:
                aid = best_id
                pool_busy[aid] = d_st
            elif largest_id >= 0:
                aid = largest_id
                pool_caps[aid] = req
                pool_busy[aid] = d_st
            else:
                aid = len(pool_caps)
                pool_caps.append(req)
                pool_busy.append(d_st)
            slot_to_arena[s] = aid

        const_offsets: dict[int, int] = {}
        cur_const_off = 0
        for s_ids, _ in self.const_group_writers:
            for s in s_ids:
                cur_const_off = _align64(cur_const_off)
                const_offsets[s] = cur_const_off
                cur_const_off += slot_nbytes[s]
        total_const_bytes = cur_const_off

        def pack_io(na: str, s_idx: int) -> bytes:
            shp = self.slot_shapes[s_idx]
            dt = self.slot_dtypes[s_idx]
            nd = len(shp)
            pad_shp = list(shp) + [0] * (8 - nd)
            ec = 1
            for d in shp:
                ec *= int(d)
            return _IO_DESC_STRUCT.pack(
                _pack_fixed_name(na),
                int(s_idx),
                int(DTYPE_MAP[dt]),
                int(nd),
                *pad_shp,
                0,
                int(slot_nbytes[s_idx]),
            )

        io_parts = [pack_io(na, s) for na, s in self.ext_inputs]
        io_parts.extend(pack_io(na, s) for na, s in self.ext_outputs)
        num_arena = len(pool_caps)
        total_arena_bytes = int(sum(pool_caps))
        arena_part = struct.pack(f"<{num_arena}Q", *pool_caps) if num_arena > 0 else b""

        slot_parts = []
        for s in range(num_slots):
            shp = self.slot_shapes[s]
            dt = self.slot_dtypes[s]
            nd = len(shp)
            pad_shp = list(shp) + [0] * (8 - nd)
            ec = 1
            for d in shp:
                ec *= int(d)
            nb = slot_nbytes[s]
            if s in self.state_slots:
                kind, coff = self.state_slots[s]
                aid = -1
            elif s in const_set:
                kind = OTPLAN_STORAGE_CONSTANT_BLOB
                aid = -1
                coff = const_offsets[s]
            elif s in in_set or s in out_set:
                kind = OTPLAN_STORAGE_EXTERNAL_IO
                aid = -1
                coff = 0
            elif s in kv_inplace_views:
                kind = OTPLAN_STORAGE_KV_INPLACE_VIEW
                aid = -1
                coff = 0
            elif s in slot_to_arena:
                kind = OTPLAN_STORAGE_ARENA_POOL
                aid = slot_to_arena[s]
                coff = 0
            else:
                kind = OTPLAN_STORAGE_DUMMY_EMPTY
                aid = -1
                coff = 0
            slot_parts.append(
                _SLOT_DESC_STRUCT.pack(
                    int(DTYPE_MAP[dt]),
                    int(nd),
                    *pad_shp,
                    int(ec),
                    int(nb),
                    int(kind),
                    int(aid),
                    int(coff),
                )
            )

        if num_steps > 0:
            steps_arr = (CGraphExecStep * num_steps)(*self.steps)
            steps_bytes = ctypes.string_at(ctypes.addressof(steps_arr), num_steps * ctypes.sizeof(CGraphExecStep))
        else:
            steps_bytes = b""

        flags = (1 if prefer_cuda else 0) | (2 if self.state_slots else 0)
        hdr = _HEADER_STRUCT.pack(
            OTPLAN_MAGIC,
            OTPLAN_VERSION,
            flags,
            num_slots,
            num_steps,
            len(self.ext_inputs),
            len(self.ext_outputs),
            num_arena,
            0,
            total_const_bytes,
            total_arena_bytes,
            unpooled_bytes,
        )
        prefix = b"".join([hdr, *io_parts, arena_part, *slot_parts, steps_bytes])
        pad_prefix = _align64(len(prefix)) - len(prefix)

        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        written_const = 0
        with out_p.open("wb") as fp:
            fp.write(prefix)
            if pad_prefix > 0:
                fp.write(b"\x00" * pad_prefix)
            for s_ids, loader_fn in self.const_group_writers:
                arrays = loader_fn()
                for s, arr in zip(s_ids, arrays):
                    pad_c = _align64(written_const) - written_const
                    if pad_c > 0:
                        fp.write(b"\x00" * pad_c)
                        written_const += pad_c
                    assert written_const == const_offsets[s]
                    c_arr = np.ascontiguousarray(arr)
                    assert c_arr.nbytes == slot_nbytes[s]
                    fp.write(memoryview(c_arr).cast("B"))
                    written_const += c_arr.nbytes
                del arrays
            assert written_const == total_const_bytes

        file_bytes = len(prefix) + pad_prefix + total_const_bytes
        return {
            "path": str(out_p),
            "file_bytes": int(file_bytes),
            "num_steps": num_steps,
            "num_slots": num_slots,
            "num_state_bindings": len(self.state_slots),
            "arena_stats": {
                "num_arena_buffers": num_arena,
                "arena_pooled_bytes": total_arena_bytes,
                "unpooled_intermediate_bytes": unpooled_bytes,
                "const_blob_bytes": total_const_bytes,
            },
        }


def stream_hf_safetensors_to_otplan(
    model_dir_or_safetensors: str | Path,
    output_otplan_path: str | Path,
    *,
    config: dict | str | Path | None = None,
    bits: int | None = 4,
    block_size: int = 32,
    symmetric: bool = True,
    act_quant: bool = False,
    batch_size: int = 1,
    max_seq_len: int = 64,
    input_mode: str = "input_ids",
    stateful_kv: bool = True,
    quantize_lm_head: bool = False,
    vocab_dtype: str = "q8",
    tie_word_embeddings: bool | None = None,
    kv_dtype: str = "float16",
    logits_tail_k: int = 0,
    quant_format: str = "standard",
    fuse_qkv_gateup: bool = True,
    return_hidden_states: bool = False,
    gdn_chunk_size: int = 64,
    gdn_tc_mode: str | int = 'auto',
    attn_mode: str = 'full',
    nsa_block_size: int = 64,
    nsa_top_k_blocks: int = 4,
    nsa_init_blocks: int = 1,
    nsa_window_tokens: int = 128,
    nsa_tc_mode: str | int = 'auto',
    nsa_cmp_weight: float = 0.0,
) -> dict:
    return convert_hf_safetensors_to_otplan(
        model_dir_or_safetensors,
        output_otplan_path,
        config=config,
        bits=bits,
        block_size=block_size,
        symmetric=symmetric,
        act_quant=act_quant,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        input_mode=input_mode,
        stateful_kv=stateful_kv,
        quantize_lm_head=quantize_lm_head,
        vocab_dtype=vocab_dtype,
        tie_word_embeddings=tie_word_embeddings,
        kv_dtype=kv_dtype,
        logits_tail_k=logits_tail_k,
        quant_format=quant_format,
        fuse_qkv_gateup=fuse_qkv_gateup,
        return_hidden_states=return_hidden_states,
        gdn_chunk_size=gdn_chunk_size,
        gdn_tc_mode=gdn_tc_mode,
        attn_mode=attn_mode,
        nsa_block_size=nsa_block_size,
        nsa_top_k_blocks=nsa_top_k_blocks,
        nsa_init_blocks=nsa_init_blocks,
        nsa_window_tokens=nsa_window_tokens,
        nsa_tc_mode=nsa_tc_mode,
        nsa_cmp_weight=nsa_cmp_weight,
    )


def convert_hf_safetensors_to_otplan(
    model_dir_or_safetensors: str | Path,
    output_otplan_path: str | Path,
    *,
    config: dict | str | Path | None = None,
    bits: int | None = 4,
    block_size: int = 32,
    symmetric: bool = True,
    act_quant: bool = False,
    batch_size: int = 1,
    max_seq_len: int = 64,
    input_mode: str = "input_ids",
    stateful_kv: bool = False,
    quantize_lm_head: bool = False,
    vocab_dtype: str = "auto",
    tie_word_embeddings: bool | None = None,
    kv_dtype: str = "float32",
    logits_tail_k: int = 0,
    quant_format: str = "standard",
    fuse_qkv_gateup: bool = True,
    return_hidden_states: bool = False,
    gdn_chunk_size: int = 64,
    gdn_tc_mode: str | int = 'auto',
    attn_mode: str = 'full',
    nsa_block_size: int = 64,
    nsa_top_k_blocks: int = 4,
    nsa_init_blocks: int = 1,
    nsa_window_tokens: int = 128,
    nsa_tc_mode: str | int = 'auto',
    nsa_cmp_weight: float = 0.0,
) -> dict:
    src_p = Path(model_dir_or_safetensors).expanduser().resolve()
    if config is None:
        cfg_p = (src_p / "config.json") if src_p.is_dir() else (src_p.parent / "config.json")
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    elif isinstance(config, dict):
        cfg = dict(config)
    else:
        cfg = json.loads(Path(config).read_text(encoding="utf-8"))

    if isinstance(cfg.get("text_config"), dict) and "hidden_size" not in cfg:
        top_quant = cfg.get("quantization_config")
        cfg = dict(cfg["text_config"])
        if top_quant and "quantization_config" not in cfg:
            cfg["quantization_config"] = top_quant
    model_type = str(cfg.get("model_type", "llama")).lower()
    is_gemma_family = model_type in {"gemma", "gemma2", "gemma3"}
    hidden_size = int(cfg["hidden_size"])
    inter_size = int(cfg.get("intermediate_size", hidden_size * 4))
    n_layers = int(cfg["num_hidden_layers"])
    q_heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg.get("num_key_value_heads", q_heads))
    head_dim = int(cfg.get("head_dim", hidden_size // q_heads))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", 10000.0))
    vocab_size = int(cfg.get("vocab_size", 32000))
    hidden_act = str(cfg.get("hidden_activation", cfg.get("hidden_act", "gelu_pytorch_tanh" if is_gemma_family else "silu"))).lower()
    query_pre_attn_scalar = cfg.get("query_pre_attn_scalar", None)
    attn_softcap = float(cfg.get("attn_logit_softcapping") or 0.0)
    final_softcap = float(cfg.get("final_logit_softcapping") or 0.0)
    scale_embeddings = bool(cfg.get("scale_embeddings", is_gemma_family))
    gemma_rmsnorm_offset = bool(cfg.get("rmsnorm_unit_offset", is_gemma_family))

    kv_dt = str(kv_dtype).lower()
    if kv_dt not in {"float32", "float16", "int8", "int4", "int4_hadamard"}:
        raise ValueError(f"Unsupported kv_dtype {kv_dtype!r}")

    rope_meta_raw = dict(cfg.get("rope_parameters") or cfg.get("rope_scaling") or {})
    partial_rotary_factor = float(cfg.get("partial_rotary_factor", rope_meta_raw.get("partial_rotary_factor", 1.0)))
    rotary_dim = int(cfg.get("rotary_dim", max(2, (int(round(head_dim * partial_rotary_factor)) // 2) * 2)))
    if rotary_dim > head_dim:
        rotary_dim = head_dim
    raw_mrope_sec = rope_meta_raw.get("mrope_section", cfg.get("mrope_section", None))
    mrope_interleaved = int(bool(rope_meta_raw.get("mrope_interleaved", cfg.get("mrope_interleaved", False))))
    rhalf_mrope = rotary_dim // 2
    if isinstance(raw_mrope_sec, (list, tuple)) and len(raw_mrope_sec) == 3 and sum(int(x) for x in raw_mrope_sec) == rhalf_mrope:
        mrope_sec = tuple(int(x) for x in raw_mrope_sec)
    else:
        st_m = rhalf_mrope // 3
        sh_m = (rhalf_mrope - st_m) // 2
        mrope_sec = (st_m, sh_m, rhalf_mrope - st_m - sh_m)
    use_mrope_ext = (input_mode == "inputs_embeds_mrope")

    rope_params = parse_hf_rope_scaling(cfg)
    cos_t, sin_t = build_rope_cos_sin_cache(
        max_seq_len * 2,
        rotary_dim,
        base=rope_theta,
        scaling_type=rope_params["scaling_type"],
        scaling_factor=rope_params["scaling_factor"],
        original_max_position_embeddings=rope_params.get("original_max_position_embeddings", 2048),
        beta_fast=rope_params.get("beta_fast", 32.0),
        beta_slow=rope_params.get("beta_slow", 1.0),
        low_freq_factor=rope_params.get("low_freq_factor", 1.0),
        high_freq_factor=rope_params.get("high_freq_factor", 4.0),
        attention_factor=rope_params.get("attention_factor"),
        mscale=rope_params.get("mscale"),
        mscale_all_dim=rope_params.get("mscale_all_dim"),
    )

    builder = _OTPlanStreamBuilder()
    peak_scratch_bytes = 0
    total_fp32_param_bytes = 0
    qf_mode = str(quant_format).lower()
    if qf_mode not in {"standard", "q4_k", "q3_k", "iq4_nl"}:
        raise ValueError(f"Unsupported quant_format {quant_format!r}")
    quant_cfg = dict(cfg.get("quantization_config") or {})
    cfg_quant_method = str(quant_cfg.get("quant_method", "")).lower()
    quantized_linear_count = 0
    prequant_linear_count = 0
    detected_prequant_method = cfg_quant_method or "none"
    moe_layer_count = 0
    qk_norm_layer_count = 0
    gated_deltanet_layer_count = 0
    gated_attn_layer_count = 0
    lin_conv_kernel = int(cfg.get("linear_conv_kernel_dim", 4))
    lin_num_k_heads = int(cfg.get("linear_num_key_heads", kv_heads))
    lin_num_v_heads = int(cfg.get("linear_num_value_heads", q_heads))
    lin_k_dim = int(cfg.get("linear_key_head_dim", head_dim))
    lin_v_dim = int(cfg.get("linear_value_head_dim", head_dim))
    cfg_attn_output_gate = bool(cfg.get("attn_output_gate", False))
    output_gate_type = str(cfg.get("output_gate_type", "sigmoid")).lower()
    full_attn_interval = int(cfg.get("full_attention_interval", 0))
    gdn_eff_chunk = max(16, min(128, ((int(gdn_chunk_size) + 15) // 16) * 16)) if int(gdn_chunk_size) > 0 else 64
    gdn_eff_tc_mode = resolve_gdn_tc_mode_code(gdn_tc_mode)
    raw_attn_m = str(attn_mode).strip().lower()
    if raw_attn_m in {'full', 'dense', 'flash'}:
        eff_attn_mode = 'full'
    elif raw_attn_m in {'nsa', 'nsa_block_sparse', 'block_sparse'}:
        eff_attn_mode = 'nsa_int4_hadamard' if (stateful_kv and kv_dt == 'int4_hadamard') else ('nsa_int4' if (stateful_kv and kv_dt == 'int4') else 'nsa_block_sparse')
    elif raw_attn_m in {'nsa_int4', 'int4_paged_nsa_plain'}:
        eff_attn_mode = 'nsa_int4_hadamard' if kv_dt == 'int4_hadamard' else 'nsa_int4'
    elif raw_attn_m in {'nsa_int4_hadamard', 'int4_paged_nsa'}:
        eff_attn_mode = 'nsa_int4_hadamard'
    else:
        raise ValueError(f'Unsupported attn_mode {attn_mode!r}')
    nsa_eff_bs = max(16, min(128, ((int(nsa_block_size) + 15) // 16) * 16)) if int(nsa_block_size) > 0 else 64
    nsa_eff_top_k = max(1, int(nsa_top_k_blocks))
    nsa_eff_init = max(0, int(nsa_init_blocks))
    nsa_eff_win = int(nsa_window_tokens)
    nsa_eff_tc_mode = resolve_nsa_tc_mode_code(nsa_tc_mode)
    nsa_attn_layer_count = 0
    nsa_int4_attn_layer_count = 0

    def record_scratch(nb: int) -> None:
        nonlocal peak_scratch_bytes
        if nb > peak_scratch_bytes:
            peak_scratch_bytes = int(nb)

    with SafeTensorsArchive(src_p) as arch:
        if "model.language_model.layers.0.input_layernorm.weight" in arch:
            p_fx = "model.language_model."
        elif "language_model.layers.0.input_layernorm.weight" in arch:
            p_fx = "language_model."
        elif "model.layers.0.input_layernorm.weight" in arch:
            p_fx = "model."
        else:
            p_fx = ""
        emb_key = f"{p_fx}embed_tokens.weight"
        sep_lm_head_key = next(
            (k for k in ("lm_head.weight", "language_model.lm_head.weight", "model.language_model.lm_head.weight") if k in arch),
            None,
        )
        has_separate_lm_head = sep_lm_head_key is not None
        is_tied = bool(cfg.get("tie_word_embeddings", is_gemma_family) or not has_separate_lm_head) if tie_word_embeddings is None else bool(tie_word_embeddings)

        vd = vocab_dtype.lower()
        if vd == "auto":
            if is_tied:
                vd = "q8" if bits in (4, 8) else "float16"
            else:
                vd = "float32"
        if vd not in {"q8", "q4", "float16", "float32"}:
            raise ValueError(f"Unsupported vocab_dtype {vocab_dtype!r}")

        cos_s, sin_s = builder.add_const_group(
            [(tuple(cos_t.size), "float32"), (tuple(sin_t.size), "float32")],
            lambda: [cos_t.data, sin_t.data],
        )

        def plan_rmsnorm_weight(w_key: str, expected_dim: int | None = None) -> int:
            nonlocal total_fp32_param_bytes
            w_shp, _ = arch.get_tensor_meta(w_key)
            dim = int(w_shp[0])
            if expected_dim is not None and dim != expected_dim:
                raise ValueError(f"RMSNorm weight {w_key} shape {w_shp} != ({expected_dim},)")
            total_fp32_param_bytes += dim * 4

            def _load_rn(wk=w_key, add_one=gemma_rmsnorm_offset):
                arr = arch.get_float32(wk)
                if add_one:
                    arr = np.ascontiguousarray(arr + np.float32(1.0))
                return [arr]

            return builder.add_const_group([((dim,), "float32")], _load_rn)[0]

        def resolve_linear_meta(weight_key: str) -> tuple[int, int, str, str]:
            if weight_key in arch:
                w_shp, _ = arch.get_tensor_meta(weight_key)
                return int(w_shp[0]), int(w_shp[1]), "dense", ""
            base = weight_key[:-7] if weight_key.endswith(".weight") else weight_key
            qw_k = f"{base}.qweight"
            sc_k = f"{base}.scales"
            if qw_k in arch and sc_k in arch:
                qw_shp, _ = arch.get_tensor_meta(qw_k)
                sc_shp, _ = arch.get_tensor_meta(sc_k)
                if cfg_quant_method == "awq" or (cfg_quant_method != "gptq" and int(qw_shp[1]) * 8 == int(sc_shp[1]) and int(qw_shp[0]) != int(sc_shp[0]) * 8 // 8):
                    if int(qw_shp[1]) * 8 == int(sc_shp[1]):
                        return int(sc_shp[1]), int(qw_shp[0]), "awq", base
                if int(qw_shp[1]) == int(sc_shp[1]):
                    return int(sc_shp[1]), int(qw_shp[0]) * 8, "gptq", base
                if int(qw_shp[1]) * 8 == int(sc_shp[1]):
                    return int(sc_shp[1]), int(qw_shp[0]), "awq", base
            raise KeyError(f"Linear weight {weight_key!r} (or .qweight/.scales) not found in safetensors archive")

        fused_qkv_count = 0
        fused_gateup_count = 0

        def _pack_custom_qformat(w_kn: np.ndarray, fmt_m: str):
            if fmt_m == "q4_k":
                return pack_weights_q4_k(w_kn) + (256,)
            if fmt_m == "q3_k":
                return pack_weights_q3_k(w_kn) + (256,)
            return pack_weights_iq4_nl(w_kn) + (32,)

        def _custom_qformat_specs(k_d: int, n_d: int, fmt_m: str):
            if fmt_m == "q4_k":
                ns = (k_d + 255) // 256
                return [((n_d, ns, 128), "uint8"), ((n_d, ns, 16), "uint8")], 256
            if fmt_m == "q3_k":
                ns = (k_d + 255) // 256
                return [((n_d, ns, 96), "uint8"), ((n_d, ns, 14), "uint8")], 256
            nb = (k_d + 31) // 32
            return [((n_d, nb, 16), "uint8"), ((n_d, nb, 2), "uint8")], 32

        def plan_quantized_weight_slots(
            k_dim: int,
            n_dim: int,
            qbits: int,
            w_key: str,
            *,
            transpose_src: bool = True,
            qfmt: str = "standard",
        ):
            if qfmt in {"q4_k", "q3_k", "iq4_nl"} and qbits == 4:
                specs, out_bs = _custom_qformat_specs(k_dim, n_dim, qfmt)

                def _load_custom(wk=w_key, tr=transpose_src, fm=qfmt):
                    raw_w = arch.get_float32(wk, copy=False)
                    w_kn = np.ascontiguousarray(raw_w.T if tr else raw_w)
                    record_scratch(int(w_kn.nbytes))
                    del raw_w
                    bq, meta, _ = _pack_custom_qformat(w_kn, fm)
                    del w_kn
                    return [bq, meta]

                s_ids = builder.add_const_group(specs, _load_custom)
                return s_ids[0], s_ids[1], -1, out_bs

            eff_bs = block_size + (1 if (qbits == 4 and block_size % 2 != 0) else 0)
            n_blks = (k_dim + eff_bs - 1) // eff_bs
            blob_sz = (eff_bs // 2) if qbits == 4 else eff_bs
            specs = [((n_dim, n_blks, blob_sz), "uint8"), ((n_dim, n_blks), "float32")]
            if not symmetric:
                zp_cols = ((n_blks + 1) // 2) if qbits == 4 else n_blks
                specs.append(((n_dim, zp_cols), "uint8"))

            def _load_q(wk=w_key, eb=eff_bs, qb=qbits, tr=transpose_src):
                raw_w = arch.get_float32(wk, copy=False)
                w_kn = np.ascontiguousarray(raw_w.T if tr else raw_w)
                record_scratch(int(w_kn.nbytes))
                del raw_w
                bq, qsc, qzp = pack_weights_nbits(w_kn, block_size=eb, bits=qb, symmetric=symmetric)
                del w_kn
                return [bq, qsc] if qzp is None else [bq, qsc, qzp]

            s_ids = builder.add_const_group(specs, _load_q)
            return s_ids[0], s_ids[1], (s_ids[2] if len(s_ids) >= 3 else -1), eff_bs

        def plan_prequant_weight_slots(method: str, base_pfx: str, k_dim: int, n_dim: int):
            nonlocal prequant_linear_count, detected_prequant_method
            prequant_linear_count += 1
            detected_prequant_method = method
            qw_k = f"{base_pfx}.qweight"
            qz_k = f"{base_pfx}.qzeros"
            sc_k = f"{base_pfx}.scales"
            gi_k = f"{base_pfx}.g_idx"
            sc_shp, _ = arch.get_tensor_meta(sc_k)
            grp_sz = k_dim // int(sc_shp[0])

            if method == "awq":
                ver = str(quant_cfg.get("version", "gemm")).lower()
                if qf_mode == "q4_k":
                    n_sup = (k_dim + 255) // 256
                    specs = [((n_dim, n_sup, 128), "uint8"), ((n_dim, n_sup, 16), "uint8")]

                    def _load_awq_q4k(qwk=qw_k, qzk=qz_k, sck=sc_k, v=ver):
                        qw_v, _ = arch.get_view(qwk)
                        qz_v = arch.get_view(qzk)[0] if qzk in arch else None
                        sc_v = arch.get_float32(sck)
                        bq0, sc0, zp0, kd, nd, gs = unpack_awq_linear_to_nbits(qw_v, qz_v, sc_v, version=v)
                        from nn.llm_tools import dequantize_weights_nbits
                        w_kn = dequantize_weights_nbits(bq0, sc0, zp0, K=kd, N=nd, block_size=gs, bits=4)
                        record_scratch(int(w_kn.nbytes))
                        bq, meta = pack_weights_q4_k(w_kn)
                        return [bq, meta]

                    s_ids = builder.add_const_group(specs, _load_awq_q4k)
                    return s_ids[0], s_ids[1], -1, 256

                n_grp = int(sc_shp[0])
                zp_cols = (n_grp + 1) // 2
                specs = [((n_dim, n_grp, grp_sz // 2), "uint8"), ((n_dim, n_grp), "float32"), ((n_dim, zp_cols), "uint8")]

                def _load_awq(qwk=qw_k, qzk=qz_k, sck=sc_k, v=ver):
                    qw_v, _ = arch.get_view(qwk)
                    qz_v = arch.get_view(qzk)[0] if qzk in arch else None
                    sc_v = arch.get_float32(sck)
                    record_scratch(int(qw_v.nbytes + sc_v.nbytes))
                    bq, sc_out, zp_out, _, _, _ = unpack_awq_linear_to_nbits(qw_v, qz_v, sc_v, version=v)
                    return [bq, sc_out, zp_out]

                s_ids = builder.add_const_group(specs, _load_awq)
                return s_ids[0], s_ids[1], s_ids[2], grp_sz

            zp_plus_one = bool(quant_cfg.get("zero_plus_one", True))
            has_noncontig_gidx = False
            if gi_k in arch:
                gi_v, _ = arch.get_view(gi_k)
                gi_arr = np.asarray(gi_v, dtype=np.int32).reshape(-1)
                exp_g = np.arange(k_dim, dtype=np.int32) // grp_sz
                has_noncontig_gidx = not bool(gi_arr.shape[0] == k_dim and np.array_equal(gi_arr, exp_g))

            if qf_mode == "q4_k" or has_noncontig_gidx:
                use_q4k_out = (qf_mode == "q4_k")
                if use_q4k_out:
                    n_sup = (k_dim + 255) // 256
                    specs = [((n_dim, n_sup, 128), "uint8"), ((n_dim, n_sup, 16), "uint8")]
                    out_bs = 256
                else:
                    out_bs = min(int(block_size), grp_sz)
                    if out_bs % 2 != 0:
                        out_bs += 1
                    n_blks = (k_dim + out_bs - 1) // out_bs
                    specs = [
                        ((n_dim, n_blks, out_bs // 2), "uint8"),
                        ((n_dim, n_blks), "float32"),
                        ((n_dim, (n_blks + 1) // 2), "uint8"),
                    ]

                def _load_gptq_perm(qwk=qw_k, qzk=qz_k, sck=sc_k, gik=gi_k, zpo=zp_plus_one, tf=("q4_k" if use_q4k_out else "standard"), fbs=out_bs):
                    qw_v, _ = arch.get_view(qwk)
                    qz_v = arch.get_view(qzk)[0] if qzk in arch else None
                    sc_v = arch.get_float32(sck)
                    gi_v = arch.get_view(gik)[0] if gik in arch else None
                    record_scratch(int(k_dim * n_dim * 4))
                    bq, sc_out, zp_out, _, _, _, _ = unpack_gptq_linear_to_nbits(
                        qw_v, qz_v, sc_v, gi_v, zero_plus_one=zpo, target_format=tf, fallback_block_size=fbs
                    )
                    return [bq, sc_out] if zp_out is None else [bq, sc_out, zp_out]

                s_ids = builder.add_const_group(specs, _load_gptq_perm)
                return s_ids[0], s_ids[1], (s_ids[2] if len(s_ids) >= 3 else -1), out_bs

            n_grp = int(sc_shp[0])
            zp_cols = (n_grp + 1) // 2
            specs = [((n_dim, n_grp, grp_sz // 2), "uint8"), ((n_dim, n_grp), "float32"), ((n_dim, zp_cols), "uint8")]

            def _load_gptq(qwk=qw_k, qzk=qz_k, sck=sc_k, zpo=zp_plus_one):
                qw_v, _ = arch.get_view(qwk)
                qz_v = arch.get_view(qzk)[0] if qzk in arch else None
                sc_v = arch.get_float32(sck)
                record_scratch(int(qw_v.nbytes + sc_v.nbytes))
                bq, sc_out, zp_out, _, _, _, _ = unpack_gptq_linear_to_nbits(
                    qw_v, qz_v, sc_v, None, zero_plus_one=zpo, target_format="standard"
                )
                return [bq, sc_out, zp_out]

            s_ids = builder.add_const_group(specs, _load_gptq)
            return s_ids[0], s_ids[1], s_ids[2], grp_sz

        def plan_linear(weight_key: str, bias_key: str | None, x_slot: int, *, allow_quant: bool = True, count_quant: bool = True) -> int:
            nonlocal total_fp32_param_bytes, quantized_linear_count
            n_dim, k_dim, w_mode, base_pfx = resolve_linear_meta(weight_key)
            total_fp32_param_bytes += n_dim * k_dim * 4

            b_slot = -1
            if bias_key and bias_key in arch:
                b_shp, _ = arch.get_tensor_meta(bias_key)
                total_fp32_param_bytes += int(b_shp[0]) * 4
                b_slot = builder.add_const_group(
                    [((int(b_shp[0]),), "float32")],
                    lambda bk=bias_key: [arch.get_float32(bk)],
                )[0]

            out_shp = builder.slot_shapes[x_slot][:-1] + (n_dim,)
            y_slot = builder.add_slot(out_shp, "float32")

            if w_mode in {"awq", "gptq"}:
                bq_s, sc_s, zp_s, eff_bs = plan_prequant_weight_slots(w_mode, base_pfx, k_dim, n_dim)
                builder.add_step(
                    GOP_MATMUL_NBITS,
                    [x_slot, bq_s, sc_s, zp_s, b_slot],
                    [y_slot],
                    iparams=[k_dim, n_dim, eff_bs, 4, 1 if act_quant else 0],
                )
                if count_quant:
                    quantized_linear_count += 1
            elif allow_quant and bits in (4, 8):
                eff_qf = qf_mode if int(bits) == 4 else "standard"
                bq_s, sc_s, zp_s, eff_bs = plan_quantized_weight_slots(
                    k_dim, n_dim, int(bits), weight_key, transpose_src=True, qfmt=eff_qf
                )
                builder.add_step(
                    GOP_MATMUL_NBITS,
                    [x_slot, bq_s, sc_s, zp_s, b_slot],
                    [y_slot],
                    iparams=[k_dim, n_dim, eff_bs, int(bits), 1 if act_quant else 0],
                )
                if count_quant:
                    quantized_linear_count += 1
            else:
                w_slot = builder.add_const_group(
                    [((k_dim, n_dim), "float32")],
                    lambda wk=weight_key: [
                        (lambda arr: (record_scratch(arr.nbytes), arr)[1])(np.ascontiguousarray(arch.get_float32(wk, copy=False).T))
                    ],
                )[0]
                if b_slot >= 0:
                    mm_slot = builder.add_slot(out_shp, "float32")
                    builder.add_step(GOP_MATMUL, [x_slot, w_slot], [mm_slot])
                    builder.add_step(GOP_ADD, [mm_slot, b_slot], [y_slot])
                else:
                    builder.add_step(GOP_MATMUL, [x_slot, w_slot], [y_slot])
            return y_slot


        def plan_fused_linear(weight_keys: list[str], bias_keys: list[str | None], x_slot: int) -> int:
            nonlocal total_fp32_param_bytes, quantized_linear_count, prequant_linear_count, detected_prequant_method
            metas = [resolve_linear_meta(wk) for wk in weight_keys]
            k_dim = metas[0][1]
            n_dims = [m[0] for m in metas]
            n_total = sum(n_dims)
            modes = {m[2] for m in metas}
            for nd in n_dims:
                total_fp32_param_bytes += nd * k_dim * 4

            any_bias = any(bk and (bk in arch) for bk in bias_keys)
            b_slot = -1
            if any_bias:
                total_fp32_param_bytes += n_total * 4

                def _load_cat_bias(bks=list(bias_keys), nds=list(n_dims)):
                    parts = []
                    for bk, nd in zip(bks, nds):
                        if bk and bk in arch:
                            parts.append(arch.get_float32(bk).reshape(-1))
                        else:
                            parts.append(np.zeros((nd,), dtype=np.float32))
                    return [np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)]

                b_slot = builder.add_const_group([((n_total,), "float32")], _load_cat_bias)[0]

            out_shp = builder.slot_shapes[x_slot][:-1] + (n_total,)
            y_slot = builder.add_slot(out_shp, "float32")

            if len(modes) == 1 and next(iter(modes)) == "dense" and bits in (4, 8):
                qbits = int(bits)
                eff_qf = qf_mode if qbits == 4 else "standard"
                if eff_qf in {"q4_k", "q3_k", "iq4_nl"}:
                    specs, eff_bs = _custom_qformat_specs(k_dim, n_total, eff_qf)

                    def _load_cat_custom(wks=list(weight_keys), fm=eff_qf):
                        bqs, mts = [], []
                        for wk in wks:
                            raw_w = arch.get_float32(wk, copy=False)
                            w_kn = np.ascontiguousarray(raw_w.T)
                            record_scratch(int(w_kn.nbytes))
                            del raw_w
                            bq_i, mt_i, _ = _pack_custom_qformat(w_kn, fm)
                            del w_kn
                            bqs.append(bq_i)
                            mts.append(mt_i)
                        return [np.ascontiguousarray(np.concatenate(bqs, axis=0)), np.ascontiguousarray(np.concatenate(mts, axis=0))]

                    s_ids = builder.add_const_group(specs, _load_cat_custom)
                    builder.add_step(
                        GOP_MATMUL_NBITS,
                        [x_slot, s_ids[0], s_ids[1], -1, b_slot],
                        [y_slot],
                        iparams=[k_dim, n_total, eff_bs, 4, 1 if act_quant else 0],
                    )
                    quantized_linear_count += len(weight_keys)
                    return y_slot

                eff_bs = block_size + (1 if (qbits == 4 and block_size % 2 != 0) else 0)
                n_blks = (k_dim + eff_bs - 1) // eff_bs
                blob_sz = (eff_bs // 2) if qbits == 4 else eff_bs
                specs = [((n_total, n_blks, blob_sz), "uint8"), ((n_total, n_blks), "float32")]
                if not symmetric:
                    zp_cols = ((n_blks + 1) // 2) if qbits == 4 else n_blks
                    specs.append(((n_total, zp_cols), "uint8"))

                def _load_cat_std(wks=list(weight_keys), eb=eff_bs, qb=qbits):
                    bqs, scs, zps = [], [], []
                    for wk in wks:
                        raw_w = arch.get_float32(wk, copy=False)
                        w_kn = np.ascontiguousarray(raw_w.T)
                        record_scratch(int(w_kn.nbytes))
                        del raw_w
                        bq_i, sc_i, zp_i = pack_weights_nbits(w_kn, block_size=eb, bits=qb, symmetric=symmetric)
                        del w_kn
                        bqs.append(bq_i)
                        scs.append(sc_i)
                        if zp_i is not None:
                            zps.append(zp_i)
                    res = [np.ascontiguousarray(np.concatenate(bqs, axis=0)), np.ascontiguousarray(np.concatenate(scs, axis=0))]
                    if zps:
                        res.append(np.ascontiguousarray(np.concatenate(zps, axis=0)))
                    return res

                s_ids = builder.add_const_group(specs, _load_cat_std)
                zp_s = s_ids[2] if len(s_ids) >= 3 else -1
                builder.add_step(
                    GOP_MATMUL_NBITS,
                    [x_slot, s_ids[0], s_ids[1], zp_s, b_slot],
                    [y_slot],
                    iparams=[k_dim, n_total, eff_bs, qbits, 1 if act_quant else 0],
                )
                quantized_linear_count += len(weight_keys)
                return y_slot

            if len(modes) == 1 and next(iter(modes)) in {"awq", "gptq"} and qf_mode in {"q4_k", "q3_k", "iq4_nl"}:
                m_kind = next(iter(modes))
                detected_prequant_method = m_kind
                prequant_linear_count += len(weight_keys)
                pfxs = [m[3] for m in metas]
                specs, eff_bs = _custom_qformat_specs(k_dim, n_total, qf_mode)

                def _load_cat_pq_custom(ps=pfxs, mk=m_kind, fm=qf_mode):
                    from nn.llm_tools import dequantize_weights_nbits
                    bqs, mts = [], []
                    for bp in ps:
                        qw_v, _ = arch.get_view(f"{bp}.qweight")
                        qz_v = arch.get_view(f"{bp}.qzeros")[0] if f"{bp}.qzeros" in arch else None
                        sc_v = arch.get_float32(f"{bp}.scales")
                        if mk == "awq":
                            ver = str(quant_cfg.get("version", "gemm")).lower()
                            bq0, sc0, zp0, kd, nd, gs = unpack_awq_linear_to_nbits(qw_v, qz_v, sc_v, version=ver)
                            w_kn = dequantize_weights_nbits(bq0, sc0, zp0, K=kd, N=nd, block_size=gs, bits=4)
                        else:
                            gi_v = arch.get_view(f"{bp}.g_idx")[0] if f"{bp}.g_idx" in arch else None
                            zpo = bool(quant_cfg.get("zero_plus_one", True))
                            bq0, sc0, zp0, kd, nd, gs, _ = unpack_gptq_linear_to_nbits(qw_v, qz_v, sc_v, gi_v, zero_plus_one=zpo, target_format="q4_k")
                            w_kn = dequantize_weights_nbits(bq0, sc0, zp0, K=kd, N=nd, block_size=gs, bits=4)
                        record_scratch(int(w_kn.nbytes))
                        bq_i, mt_i, _ = _pack_custom_qformat(w_kn, fm)
                        bqs.append(bq_i)
                        mts.append(mt_i)
                    return [np.ascontiguousarray(np.concatenate(bqs, axis=0)), np.ascontiguousarray(np.concatenate(mts, axis=0))]

                s_ids = builder.add_const_group(specs, _load_cat_pq_custom)
                builder.add_step(
                    GOP_MATMUL_NBITS,
                    [x_slot, s_ids[0], s_ids[1], -1, b_slot],
                    [y_slot],
                    iparams=[k_dim, n_total, eff_bs, 4, 1 if act_quant else 0],
                )
                quantized_linear_count += len(weight_keys)
                return y_slot

            w_slot = builder.add_const_group(
                [((k_dim, n_total), "float32")],
                lambda wks=list(weight_keys): [
                    np.ascontiguousarray(np.concatenate([arch.get_float32(wk, copy=False).T for wk in wks], axis=1), dtype=np.float32)
                ],
            )[0]
            if b_slot >= 0:
                mm_slot = builder.add_slot(out_shp, "float32")
                builder.add_step(GOP_MATMUL, [x_slot, w_slot], [mm_slot])
                builder.add_step(GOP_ADD, [mm_slot, b_slot], [y_slot])
            else:
                builder.add_step(GOP_MATMUL, [x_slot, w_slot], [y_slot])
            return y_slot

        def plan_dense_ffn(prefix_mlp: str, in_slot: int) -> int:
            nonlocal fused_gateup_count
            g_k = f"{prefix_mlp}gate_proj.weight"
            u_k = f"{prefix_mlp}up_proj.weight"
            d_k = f"{prefix_mlp}down_proj.weight"
            loc_inter, _, g_mode, _ = resolve_linear_meta(g_k)
            can_fuse_gu = bool(fuse_qkv_gateup) and (
                g_mode == "dense" or qf_mode in {"q4_k", "q3_k", "iq4_nl"}
            )
            ffn_act = builder.add_slot((batch_size, max_seq_len, loc_inter), "float32")
            if can_fuse_gu:
                gu_s = plan_fused_linear([g_k, u_k], [f"{prefix_mlp}gate_proj.bias", f"{prefix_mlp}up_proj.bias"], in_slot)
                if "gelu" in hidden_act:
                    approx_m = 1 if "tanh" in hidden_act else 0
                    builder.add_step(GOP_GEGLU, [gu_s, -1], [ffn_act], iparams=[approx_m])
                else:
                    builder.add_step(GOP_SWIGLU, [gu_s, -1], [ffn_act], fparams=[1.0])
                fused_gateup_count += 1
            else:
                gate_s = plan_linear(g_k, f"{prefix_mlp}gate_proj.bias", in_slot)
                up_s = plan_linear(u_k, f"{prefix_mlp}up_proj.bias", in_slot)
                if "gelu" in hidden_act:
                    approx_m = 1 if "tanh" in hidden_act else 0
                    builder.add_step(GOP_GEGLU, [gate_s, up_s], [ffn_act], iparams=[approx_m])
                else:
                    builder.add_step(GOP_SWIGLU, [gate_s, up_s], [ffn_act], fparams=[1.0])
            return plan_linear(d_k, f"{prefix_mlp}down_proj.bias", ffn_act)

        def plan_moe_ffn(lp_prefix: str, in_slot: int) -> int:
            nonlocal total_fp32_param_bytes, moe_layer_count
            if f"{lp_prefix}mlp.gate.weight" in arch:
                router_k = f"{lp_prefix}mlp.gate.weight"
                exp_pfx = f"{lp_prefix}mlp.experts."
                g_name, u_name, d_name = "gate_proj.weight", "up_proj.weight", "down_proj.weight"
            else:
                router_k = f"{lp_prefix}block_sparse_moe.gate.weight"
                exp_pfx = f"{lp_prefix}block_sparse_moe.experts."
                g_name, u_name, d_name = "w1.weight", "w3.weight", "w2.weight"

            r_shp, _ = arch.get_tensor_meta(router_k)
            n_exp = int(cfg.get("num_experts", cfg.get("num_local_experts", cfg.get("n_routed_experts", r_shp[0]))))
            top_k = int(cfg.get("num_experts_per_tok", 2))
            renorm = 1 if bool(cfg.get("norm_topk_prob", True)) else 0
            scoring_str = str(cfg.get("scoring_func", "softmax")).lower()
            scoring_mode = 1 if scoring_str == "sigmoid" else 0
            routed_scale = float(cfg.get("routed_scaling_factor", 1.0))

            router_logits = plan_linear(router_k, None, in_slot, allow_quant=False, count_quant=False)
            eg_shp, _ = arch.get_tensor_meta(f"{exp_pfx}0.{g_name}")
            moe_inter = int(eg_shp[0])
            total_fp32_param_bytes += n_exp * (hidden_size * 2 * moe_inter + moe_inter * hidden_size) * 4

            def _load_experts(ep=exp_pfx, ne=n_exp, mi=moe_inter, gn=g_name, un=u_name, dn=d_name):
                gu_arr = np.empty((ne, hidden_size, 2 * mi), dtype=np.float32)
                dn_arr = np.empty((ne, mi, hidden_size), dtype=np.float32)
                for e_i in range(ne):
                    gw = arch.get_float32(f"{ep}{e_i}.{gn}", copy=False).T
                    uw = arch.get_float32(f"{ep}{e_i}.{un}", copy=False).T
                    dw = arch.get_float32(f"{ep}{e_i}.{dn}", copy=False).T
                    gu_arr[e_i, :, :mi] = gw
                    gu_arr[e_i, :, mi:] = uw
                    dn_arr[e_i] = dw
                record_scratch(int(gu_arr.nbytes + dn_arr.nbytes))
                return [gu_arr, dn_arr]

            egu_s, edn_s = builder.add_const_group(
                [((n_exp, hidden_size, 2 * moe_inter), "float32"), ((n_exp, moe_inter, hidden_size), "float32")],
                _load_experts,
            )
            moe_out = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
            builder.add_step(
                GOP_MOE_FFN,
                [in_slot, router_logits, egu_s, edn_s, -1, -1],
                [moe_out],
                iparams=[top_k, renorm, scoring_mode],
                fparams=[routed_scale],
            )
            moe_layer_count += 1

            sh_pfx = None
            if f"{lp_prefix}mlp.shared_expert.gate_proj.weight" in arch:
                sh_pfx = f"{lp_prefix}mlp.shared_expert."
            elif f"{lp_prefix}mlp.shared_experts.gate_proj.weight" in arch:
                sh_pfx = f"{lp_prefix}mlp.shared_experts."

            if sh_pfx is not None:
                sh_out = plan_dense_ffn(sh_pfx, in_slot)
                sh_gate_k = f"{lp_prefix}mlp.shared_expert_gate.weight"
                if sh_gate_k in arch:
                    sg_lin = plan_linear(sh_gate_k, None, in_slot, allow_quant=False, count_quant=False)
                    sg_sig = builder.add_slot((batch_size, max_seq_len, 1), "float32")
                    builder.add_step(GOP_SIGMOID, [sg_lin], [sg_sig])
                    sh_gated = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
                    builder.add_step(GOP_MUL, [sh_out, sg_sig], [sh_gated])
                    sh_out = sh_gated
                comb_out = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
                builder.add_step(GOP_ADD, [moe_out, sh_out], [comb_out])
                return comb_out
            return moe_out

        shared_vocab_slots = None
        if input_mode == "input_ids":
            in_ids_s = builder.add_ext_input("input_ids", (batch_size, max_seq_len), "int64")
            e_shp, _ = arch.get_tensor_meta(emb_key)
            v_cnt, h_cnt = int(e_shp[0]), int(e_shp[1])
            total_fp32_param_bytes += v_cnt * h_cnt * 4
            cur_h = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")

            if vd in {"q8", "q4"}:
                v_bits = 8 if vd == "q8" else 4
                bq_s, sc_s, zp_s, v_bs = plan_quantized_weight_slots(h_cnt, v_cnt, v_bits, emb_key, transpose_src=True)
                builder.add_step(GOP_GATHER_BLOCK_QUANT, [bq_s, sc_s, zp_s, in_ids_s], [cur_h], iparams=[h_cnt, v_bs, v_bits])
                shared_vocab_slots = ("quant", bq_s, sc_s, zp_s, v_bs, v_bits, v_cnt, h_cnt)
            elif vd == "float16":
                emb_f16_s = builder.add_const_group(
                    [((v_cnt, h_cnt), "float16")],
                    lambda ek=emb_key: [
                        (lambda f32: (record_scratch(f32.nbytes), np.ascontiguousarray(f32.astype(np.float16)))[1])(arch.get_float32(ek))
                    ],
                )[0]
                builder.add_step(GOP_GATHER_BLOCK_QUANT, [emb_f16_s, -1, -1, in_ids_s], [cur_h], iparams=[h_cnt, 32, 16])
                shared_vocab_slots = ("float16", emb_f16_s, v_cnt, h_cnt)
            else:
                emb_f32_s = builder.add_const_group(
                    [((v_cnt, h_cnt), "float32")],
                    lambda ek=emb_key: [(lambda f32: (record_scratch(f32.nbytes), f32)[1])(arch.get_float32(ek))],
                )[0]
                builder.add_step(GOP_GATHER, [emb_f32_s, in_ids_s], [cur_h], iparams=[0])
                shared_vocab_slots = ("float32", emb_f32_s, v_cnt, h_cnt)

            if scale_embeddings:
                emb_scale_val = np.array([np.sqrt(float(hidden_size))], dtype=np.float32)
                esc_s = builder.add_const_group([((1,), "float32")], lambda v=emb_scale_val: [v])[0]
                scaled_h = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
                builder.add_step(GOP_MUL, [cur_h, esc_s], [scaled_h])
                cur_h = scaled_h
        elif input_mode in {"inputs_embeds", "inputs_embeds_mrope"}:
            cur_h = builder.add_ext_input("inputs_embeds", (batch_size, max_seq_len, hidden_size), "float32")
        else:
            raise ValueError(f"Unsupported input_mode {input_mode!r}")

        pos_slot = -1
        auto_seq_slot = -1
        bt_paged_const_s = -1
        if use_mrope_ext:
            pos_slot = builder.add_ext_input("position_ids", (3, batch_size, max_seq_len), "int64")
            if stateful_kv and eff_attn_mode in {"nsa_int4", "nsa_int4_hadamard"}:
                auto_seq_slot = builder.add_state_pair((batch_size, max_seq_len), "int64", OTPLAN_STORAGE_AUTO_POS_IDS)
        elif stateful_kv:
            pos_slot = builder.add_state_pair((batch_size, max_seq_len), "int64", OTPLAN_STORAGE_AUTO_POS_IDS)
            auto_seq_slot = pos_slot

        eff_fa_scale = float(1.0 / np.sqrt(float(query_pre_attn_scalar if query_pre_attn_scalar is not None else head_dim)))

        def plan_deinterleaved_gated_q_proj(weight_key: str, bias_key: str | None, x_slot: int) -> tuple[int, int]:
            nonlocal total_fp32_param_bytes, quantized_linear_count
            n_dim, k_dim, w_mode, _ = resolve_linear_meta(weight_key)
            q_full = q_heads * head_dim
            if n_dim != 2 * q_full:
                raise ValueError(f"Gated q_proj {weight_key} width {n_dim} != {2 * q_full}")
            total_fp32_param_bytes += n_dim * k_dim * 4

            def _deinterleave_rows(arr_2d: np.ndarray) -> np.ndarray:
                v4 = arr_2d.reshape(q_heads, 2, head_dim, k_dim)
                return np.ascontiguousarray(
                    np.concatenate([v4[:, 0].reshape(q_full, k_dim), v4[:, 1].reshape(q_full, k_dim)], axis=0),
                    dtype=np.float32,
                )

            b_slot = -1
            if bias_key and bias_key in arch:
                total_fp32_param_bytes += n_dim * 4

                def _load_qg_bias(bk=bias_key):
                    raw_b = arch.get_float32(bk).reshape(q_heads, 2, head_dim)
                    return [np.ascontiguousarray(np.concatenate([raw_b[:, 0].reshape(q_full), raw_b[:, 1].reshape(q_full)], axis=0), dtype=np.float32)]

                b_slot = builder.add_const_group([((n_dim,), "float32")], _load_qg_bias)[0]

            qg_out = builder.add_slot(builder.slot_shapes[x_slot][:-1] + (n_dim,), "float32")
            if w_mode == "dense" and bits in (4, 8):
                qbits = int(bits)
                eff_qf = qf_mode if qbits == 4 else "standard"
                if eff_qf in {"q4_k", "q3_k", "iq4_nl"}:
                    specs, eff_bs = _custom_qformat_specs(k_dim, n_dim, eff_qf)

                    def _load_qg_custom(wk=weight_key, fm=eff_qf):
                        w_de = _deinterleave_rows(arch.get_float32(wk, copy=False))
                        w_kn = np.ascontiguousarray(w_de.T)
                        record_scratch(int(w_kn.nbytes))
                        bq, meta, _ = _pack_custom_qformat(w_kn, fm)
                        return [bq, meta]

                    s_ids = builder.add_const_group(specs, _load_qg_custom)
                    builder.add_step(
                        GOP_MATMUL_NBITS,
                        [x_slot, s_ids[0], s_ids[1], -1, b_slot],
                        [qg_out],
                        iparams=[k_dim, n_dim, eff_bs, 4, 1 if act_quant else 0],
                    )
                else:
                    eff_bs = block_size + (1 if (qbits == 4 and block_size % 2 != 0) else 0)
                    n_blks = (k_dim + eff_bs - 1) // eff_bs
                    blob_sz = (eff_bs // 2) if qbits == 4 else eff_bs
                    specs = [((n_dim, n_blks, blob_sz), "uint8"), ((n_dim, n_blks), "float32")]
                    if not symmetric:
                        specs.append(((n_dim, ((n_blks + 1) // 2) if qbits == 4 else n_blks), "uint8"))

                    def _load_qg_std(wk=weight_key, eb=eff_bs, qb=qbits):
                        w_de = _deinterleave_rows(arch.get_float32(wk, copy=False))
                        w_kn = np.ascontiguousarray(w_de.T)
                        record_scratch(int(w_kn.nbytes))
                        bq, qsc, qzp = pack_weights_nbits(w_kn, block_size=eb, bits=qb, symmetric=symmetric)
                        return [bq, qsc] if qzp is None else [bq, qsc, qzp]

                    s_ids = builder.add_const_group(specs, _load_qg_std)
                    builder.add_step(
                        GOP_MATMUL_NBITS,
                        [x_slot, s_ids[0], s_ids[1], s_ids[2] if len(s_ids) >= 3 else -1, b_slot],
                        [qg_out],
                        iparams=[k_dim, n_dim, eff_bs, qbits, 1 if act_quant else 0],
                    )
                quantized_linear_count += 1
            else:
                w_slot = builder.add_const_group(
                    [((k_dim, n_dim), "float32")],
                    lambda wk=weight_key: [np.ascontiguousarray(_deinterleave_rows(arch.get_float32(wk, copy=False)).T)],
                )[0]
                if b_slot >= 0:
                    mm_s = builder.add_slot(builder.slot_shapes[qg_out], "float32")
                    builder.add_step(GOP_MATMUL, [x_slot, w_slot], [mm_s])
                    builder.add_step(GOP_ADD, [mm_s, b_slot], [qg_out])
                else:
                    builder.add_step(GOP_MATMUL, [x_slot, w_slot], [qg_out])

            q_only = builder.add_slot((batch_size, max_seq_len, q_full), "float32")
            g_only = builder.add_slot((batch_size, max_seq_len, q_full), "float32")
            builder.add_step(GOP_SPLIT_COLS, [qg_out], [q_only, g_only], iparams=[q_full, q_full])
            return q_only, g_only

        rot_iparam = rotary_dim if rotary_dim < head_dim else 0
        sw_list = cfg.get("layer_types", None)

        for l_idx in range(n_layers):
            lp = f"{p_fx}layers.{l_idx}."
            ln1_w = plan_rmsnorm_weight(f"{lp}input_layernorm.weight", hidden_size)
            ln1_out = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
            builder.add_step(GOP_RMS_NORM, [cur_h, ln1_w], [ln1_out], iparams=[2, 1], fparams=[rms_eps])

            l_type_str = ""
            if isinstance(sw_list, list) and l_idx < len(sw_list):
                l_type_str = str(sw_list[l_idx]).lower()
            elif full_attn_interval > 1:
                l_type_str = "full_attention" if ((l_idx + 1) % full_attn_interval == 0) else "linear_attention"

            la_pfx = f"{lp}linear_attn."
            is_gdn_layer = (
                "linear" in l_type_str
                or f"{la_pfx}conv1d.weight" in arch
                or f"{la_pfx}in_proj_qkv.weight" in arch
                or f"{la_pfx}in_proj_qkvz.weight" in arch
            )

            if is_gdn_layer:
                gated_deltanet_layer_count += 1
                c_qkv = 2 * lin_num_k_heads * lin_k_dim + lin_num_v_heads * lin_v_dim
                v_tot = lin_num_v_heads * lin_v_dim
                if f"{la_pfx}in_proj_qkvz.weight" in arch:
                    qkvz_s = plan_linear(f"{la_pfx}in_proj_qkvz.weight", f"{la_pfx}in_proj_qkvz.bias", ln1_out)
                    gdn_qkv = builder.add_slot((batch_size, max_seq_len, c_qkv), "float32")
                    gdn_z = builder.add_slot((batch_size, max_seq_len, v_tot), "float32")
                    builder.add_step(GOP_SPLIT_COLS, [qkvz_s], [gdn_qkv, gdn_z], iparams=[c_qkv, v_tot])
                elif fuse_qkv_gateup:
                    qkvz_s = plan_fused_linear(
                        [f"{la_pfx}in_proj_qkv.weight", f"{la_pfx}in_proj_z.weight"],
                        [f"{la_pfx}in_proj_qkv.bias", f"{la_pfx}in_proj_z.bias"],
                        ln1_out,
                    )
                    gdn_qkv = builder.add_slot((batch_size, max_seq_len, c_qkv), "float32")
                    gdn_z = builder.add_slot((batch_size, max_seq_len, v_tot), "float32")
                    builder.add_step(GOP_SPLIT_COLS, [qkvz_s], [gdn_qkv, gdn_z], iparams=[c_qkv, v_tot])
                else:
                    gdn_qkv = plan_linear(f"{la_pfx}in_proj_qkv.weight", f"{la_pfx}in_proj_qkv.bias", ln1_out)
                    gdn_z = plan_linear(f"{la_pfx}in_proj_z.weight", f"{la_pfx}in_proj_z.bias", ln1_out)

                if f"{la_pfx}in_proj_ba.weight" in arch:
                    ba_s = plan_linear(f"{la_pfx}in_proj_ba.weight", f"{la_pfx}in_proj_ba.bias", ln1_out, allow_quant=False, count_quant=False)
                    gdn_b = builder.add_slot((batch_size, max_seq_len, lin_num_v_heads), "float32")
                    gdn_a = builder.add_slot((batch_size, max_seq_len, lin_num_v_heads), "float32")
                    builder.add_step(GOP_SPLIT_COLS, [ba_s], [gdn_b, gdn_a], iparams=[lin_num_v_heads, lin_num_v_heads])
                else:
                    gdn_b = plan_linear(f"{la_pfx}in_proj_b.weight", f"{la_pfx}in_proj_b.bias", ln1_out, allow_quant=False, count_quant=False)
                    gdn_a = plan_linear(f"{la_pfx}in_proj_a.weight", f"{la_pfx}in_proj_a.bias", ln1_out, allow_quant=False, count_quant=False)

                cw_key = f"{la_pfx}conv1d.weight"
                cw_shp, _ = arch.get_tensor_meta(cw_key)
                kw = int(cw_shp[-1])
                total_fp32_param_bytes += c_qkv * kw * 4
                cw_s = builder.add_const_group(
                    [((c_qkv, 1, kw), "float32")],
                    lambda ck=cw_key, cq=c_qkv, k=kw: [np.ascontiguousarray(arch.get_float32(ck).reshape(cq, 1, k), dtype=np.float32)],
                )[0]
                cb_key = f"{la_pfx}conv1d.bias"
                cb_s = -1
                if cb_key in arch:
                    total_fp32_param_bytes += c_qkv * 4
                    cb_s = builder.add_const_group([((c_qkv,), "float32")], lambda bk=cb_key: [arch.get_float32(bk).reshape(-1)])[0]

                alog_key = f"{la_pfx}A_log"
                total_fp32_param_bytes += lin_num_v_heads * 4
                alog_s = builder.add_const_group([((lin_num_v_heads,), "float32")], lambda ak=alog_key: [arch.get_float32(ak).reshape(-1)])[0]
                dtb_key = f"{la_pfx}dt_bias"
                dtb_s = -1
                if dtb_key in arch:
                    total_fp32_param_bytes += lin_num_v_heads * 4
                    dtb_s = builder.add_const_group([((lin_num_v_heads,), "float32")], lambda dk=dtb_key: [arch.get_float32(dk).reshape(-1)])[0]

                gnw_key = f"{la_pfx}norm.weight"
                total_fp32_param_bytes += lin_v_dim * 4
                gnw_s = builder.add_const_group([((lin_v_dim,), "float32")], lambda nk=gnw_key: [arch.get_float32(nk).reshape(-1)])[0]

                gdn_out = builder.add_slot((batch_size, max_seq_len, v_tot), "float32")
                if stateful_kv:
                    st_l = max(1, kw - 1)
                    pconv_s = builder.add_state_pair((batch_size, c_qkv, st_l), "float32", OTPLAN_STORAGE_PERSISTENT_STATE)
                    pssm_s = builder.add_state_pair((batch_size, lin_num_v_heads, lin_k_dim, lin_v_dim), "float32", OTPLAN_STORAGE_PERSISTENT_STATE)
                    nconv_s = builder.add_slot((batch_size, c_qkv, st_l), "float32")
                    nssm_s = builder.add_slot((batch_size, lin_num_v_heads, lin_k_dim, lin_v_dim), "float32")
                    builder.bind_state_present(pconv_s, nconv_s, 0)
                    builder.bind_state_present(pssm_s, nssm_s, 0)
                    builder.add_step(
                        GOP_GATED_DELTANET,
                        [gdn_qkv, gdn_z, gdn_b, gdn_a, cw_s, cb_s, alog_s, dtb_s, gnw_s, pconv_s, pssm_s],
                        [gdn_out, nconv_s, nssm_s],
                        iparams=[lin_num_k_heads, lin_num_v_heads, lin_k_dim, lin_v_dim, kw, gdn_eff_chunk, gdn_eff_tc_mode],
                        fparams=[rms_eps],
                    )
                else:
                    builder.add_step(
                        GOP_GATED_DELTANET,
                        [gdn_qkv, gdn_z, gdn_b, gdn_a, cw_s, cb_s, alog_s, dtb_s, gnw_s, -1, -1],
                        [gdn_out, -1, -1],
                        iparams=[lin_num_k_heads, lin_num_v_heads, lin_k_dim, lin_v_dim, kw, gdn_eff_chunk, gdn_eff_tc_mode],
                        fparams=[rms_eps],
                    )
                o_proj = plan_linear(f"{la_pfx}out_proj.weight", f"{la_pfx}out_proj.bias", gdn_out)
            else:
                qn_key = f"{lp}self_attn.q_norm.weight"
                kn_key = f"{lp}self_attn.k_norm.weight"
                has_qknorm = (qn_key in arch and kn_key in arch)
                q_n_out, _, q_mode, _ = resolve_linear_meta(f"{lp}self_attn.q_proj.weight")
                has_attn_gate = cfg_attn_output_gate or (q_n_out == 2 * q_heads * head_dim)
                attn_gate_slot = -1

                can_fuse_qkv = (not has_attn_gate) and bool(fuse_qkv_gateup) and (not use_mrope_ext) and (rotary_dim == head_dim) and (
                    q_mode == "dense" or qf_mode in {"q4_k", "q3_k", "iq4_nl"}
                )
                if can_fuse_qkv:
                    qkv_s = plan_fused_linear(
                        [f"{lp}self_attn.q_proj.weight", f"{lp}self_attn.k_proj.weight", f"{lp}self_attn.v_proj.weight"],
                        [f"{lp}self_attn.q_proj.bias", f"{lp}self_attn.k_proj.bias", f"{lp}self_attn.v_proj.bias"],
                        ln1_out,
                    )
                    fused_qkv_count += 1
                    if has_qknorm:
                        q_raw = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                        k_raw = builder.add_slot((batch_size, max_seq_len, kv_heads * head_dim), "float32")
                        v_s = builder.add_slot((batch_size, max_seq_len, kv_heads * head_dim), "float32")
                        builder.add_step(
                            GOP_SPLIT_COLS,
                            [qkv_s],
                            [q_raw, k_raw, v_s],
                            iparams=[q_heads * head_dim, kv_heads * head_dim, kv_heads * head_dim],
                        )
                        qn_w = plan_rmsnorm_weight(qn_key, head_dim)
                        kn_w = plan_rmsnorm_weight(kn_key, head_dim)
                        q_normed = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                        k_normed = builder.add_slot((batch_size, max_seq_len, kv_heads * head_dim), "float32")
                        builder.add_step(GOP_RMS_NORM, [q_raw, qn_w], [q_normed], iparams=[2, -1], fparams=[rms_eps])
                        builder.add_step(GOP_RMS_NORM, [k_raw, kn_w], [k_normed], iparams=[2, -1], fparams=[rms_eps])
                        qk_norm_layer_count += 1
                        q_s = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                        k_s = builder.add_slot((batch_size, max_seq_len, kv_heads * head_dim), "float32")
                        builder.add_step(GOP_ROTARY_EMBEDDING, [q_normed, cos_s, sin_s, pos_slot], [q_s], iparams=[q_heads, rot_iparam, 0])
                        builder.add_step(GOP_ROTARY_EMBEDDING, [k_normed, cos_s, sin_s, pos_slot], [k_s], iparams=[kv_heads, rot_iparam, 0])
                    else:
                        q_s = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                        k_s = builder.add_slot((batch_size, max_seq_len, kv_heads * head_dim), "float32")
                        v_s = builder.add_slot((batch_size, max_seq_len, kv_heads * head_dim), "float32")
                        builder.add_step(
                            GOP_QKV_ROPE_SPLIT,
                            [qkv_s, cos_s, sin_s, pos_slot],
                            [q_s, k_s, v_s],
                            iparams=[q_heads, kv_heads, rot_iparam, 0],
                        )
                else:
                    if has_attn_gate:
                        gated_attn_layer_count += 1
                        q_raw, attn_gate_slot = plan_deinterleaved_gated_q_proj(
                            f"{lp}self_attn.q_proj.weight", f"{lp}self_attn.q_proj.bias", ln1_out
                        )
                    else:
                        q_raw = plan_linear(f"{lp}self_attn.q_proj.weight", f"{lp}self_attn.q_proj.bias", ln1_out)
                    k_raw = plan_linear(f"{lp}self_attn.k_proj.weight", f"{lp}self_attn.k_proj.bias", ln1_out)
                    v_s = plan_linear(f"{lp}self_attn.v_proj.weight", f"{lp}self_attn.v_proj.bias", ln1_out)
                    if has_qknorm:
                        qn_w = plan_rmsnorm_weight(qn_key, head_dim)
                        kn_w = plan_rmsnorm_weight(kn_key, head_dim)
                        q_normed = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                        k_normed = builder.add_slot((batch_size, max_seq_len, kv_heads * head_dim), "float32")
                        builder.add_step(GOP_RMS_NORM, [q_raw, qn_w], [q_normed], iparams=[2, -1], fparams=[rms_eps])
                        builder.add_step(GOP_RMS_NORM, [k_raw, kn_w], [k_normed], iparams=[2, -1], fparams=[rms_eps])
                        q_raw = q_normed
                        k_raw = k_normed
                        qk_norm_layer_count += 1
                    q_s = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                    k_s = builder.add_slot((batch_size, max_seq_len, kv_heads * head_dim), "float32")
                    if use_mrope_ext:
                        il_code = (mrope_interleaved << 1)
                        builder.add_step(
                            GOP_MULTIMODAL_ROPE,
                            [q_raw, cos_s, sin_s, pos_slot],
                            [q_s],
                            iparams=[q_heads, mrope_sec[0], mrope_sec[1], mrope_sec[2], il_code],
                        )
                        builder.add_step(
                            GOP_MULTIMODAL_ROPE,
                            [k_raw, cos_s, sin_s, pos_slot],
                            [k_s],
                            iparams=[kv_heads, mrope_sec[0], mrope_sec[1], mrope_sec[2], il_code],
                        )
                    else:
                        builder.add_step(GOP_ROTARY_EMBEDDING, [q_raw, cos_s, sin_s, pos_slot], [q_s], iparams=[q_heads, rot_iparam, 0])
                        builder.add_step(GOP_ROTARY_EMBEDDING, [k_raw, cos_s, sin_s, pos_slot], [k_s], iparams=[kv_heads, rot_iparam, 0])

                use_sliding = False
                if l_type_str:
                    use_sliding = "sliding" in l_type_str
                elif is_gemma_family and cfg.get("sliding_window") and (l_idx % 2 == 0):
                    use_sliding = True
                win_sz = int(cfg["sliding_window"]) if (use_sliding and cfg.get("sliding_window")) else -1

                attn_out = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                if stateful_kv and eff_attn_mode in {"nsa_int4", "nsa_int4_hadamard"}:
                    nsa_attn_layer_count += 1
                    nsa_int4_attn_layer_count += 1
                    use_had_i4 = 1 if eff_attn_mode == "nsa_int4_hadamard" else 0
                    max_blks_p = max(1, (max_seq_len + nsa_eff_bs - 1) // nsa_eff_bs)
                    num_blks_p = batch_size * max_blks_p
                    p_hd = (head_dim + 1) // 2
                    n_grp_p = max(1, (head_dim + 31) // 32)
                    if bt_paged_const_s < 0:
                        bt_arr = np.arange(num_blks_p, dtype=np.int32).reshape(batch_size, max_blks_p)
                        bt_paged_const_s = builder.add_const_group([((batch_size, max_blks_p), "int32")], lambda a=bt_arr: [a])[0]
                    bg_w_key = f"{lp}self_attn.nsa_branch_gate.weight"
                    bg_slot = plan_linear(bg_w_key, f"{lp}self_attn.nsa_branch_gate.bias", ln1_out, allow_quant=False, count_quant=False) if bg_w_key in arch else -1
                    nsa_gate_code = (
                        (NSA_GATE_SWISH if output_gate_type in {"swish", "silu"} else NSA_GATE_SIGMOID)
                        if attn_gate_slot >= 0
                        else NSA_GATE_NONE
                    )
                    eff_win_layer = win_sz if win_sz > 0 else nsa_eff_win
                    pkp_s = builder.add_state_pair((num_blks_p, kv_heads, nsa_eff_bs, p_hd), "uint8", OTPLAN_STORAGE_PERSISTENT_PAGED_KV)
                    pvp_s = builder.add_state_pair((num_blks_p, kv_heads, nsa_eff_bs, p_hd), "uint8", OTPLAN_STORAGE_PERSISTENT_PAGED_KV)
                    pks_s = builder.add_state_pair((num_blks_p, kv_heads, nsa_eff_bs, n_grp_p), "float16", OTPLAN_STORAGE_PERSISTENT_PAGED_KV)
                    pvs_s = builder.add_state_pair((num_blks_p, kv_heads, nsa_eff_bs, n_grp_p), "float16", OTPLAN_STORAGE_PERSISTENT_PAGED_KV)
                    pksm_s = builder.add_state_pair((num_blks_p, kv_heads, head_dim), "float16", OTPLAN_STORAGE_PERSISTENT_PAGED_KV)
                    pvsm_s = builder.add_state_pair((num_blks_p, kv_heads, head_dim), "float16", OTPLAN_STORAGE_PERSISTENT_PAGED_KV)
                    nkp_s = builder.add_slot((num_blks_p, kv_heads, nsa_eff_bs, p_hd), "uint8")
                    nvp_s = builder.add_slot((num_blks_p, kv_heads, nsa_eff_bs, p_hd), "uint8")
                    nks_s = builder.add_slot((num_blks_p, kv_heads, nsa_eff_bs, n_grp_p), "float16")
                    nvs_s = builder.add_slot((num_blks_p, kv_heads, nsa_eff_bs, n_grp_p), "float16")
                    nksm_s = builder.add_slot((num_blks_p, kv_heads, head_dim), "float16")
                    nvsm_s = builder.add_slot((num_blks_p, kv_heads, head_dim), "float16")
                    for ps_i, ns_i in ((pkp_s, nkp_s), (pvp_s, nvp_s), (pks_s, nks_s), (pvs_s, nvs_s), (pksm_s, nksm_s), (pvsm_s, nvsm_s)):
                        builder.bind_state_present(ps_i, ns_i, max_seq_len)
                    cl_s = builder.add_slot((batch_size,), "int32")
                    builder.add_step(
                        GOP_PAGED_KV_INT4_APPEND,
                        [k_s, v_s, auto_seq_slot, bt_paged_const_s, pkp_s, pvp_s, pks_s, pvs_s, pksm_s, pvsm_s],
                        [cl_s, nkp_s, nvp_s, nks_s, nvs_s, nksm_s, nvsm_s],
                        iparams=[kv_heads, use_had_i4],
                    )
                    builder.add_step(
                        GOP_PAGED_NSA_KV_INT4,
                        [q_s, nkp_s, nvp_s, nks_s, nvs_s, bt_paged_const_s, cl_s, nksm_s, nvsm_s, attn_gate_slot, bg_slot],
                        [attn_out],
                        iparams=[q_heads, kv_heads, 2, eff_win_layer, nsa_eff_top_k, nsa_eff_init, nsa_gate_code, nsa_eff_tc_mode, use_had_i4, head_dim],
                        fparams=[eff_fa_scale, attn_softcap, float(nsa_cmp_weight)],
                    )
                    attn_gate_slot = -1
                elif stateful_kv and kv_dt == "int8" and eff_attn_mode == "full":
                    pk_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, head_dim), "int8", OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    pv_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, head_dim), "int8", OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    pks_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, 1), "float32", OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    pvs_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, 1), "float32", OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    nk_s = builder.add_slot((batch_size, kv_heads, max_seq_len, head_dim), "int8")
                    nv_s = builder.add_slot((batch_size, kv_heads, max_seq_len, head_dim), "int8")
                    nks_s = builder.add_slot((batch_size, kv_heads, max_seq_len, 1), "float32")
                    nvs_s = builder.add_slot((batch_size, kv_heads, max_seq_len, 1), "float32")
                    builder.bind_state_present(pk_s, nk_s, max_seq_len)
                    builder.bind_state_present(pv_s, nv_s, max_seq_len)
                    builder.bind_state_present(pks_s, nks_s, max_seq_len)
                    builder.bind_state_present(pvs_s, nvs_s, max_seq_len)
                    builder.add_step(
                        GOP_FLASH_ATTN_KV_QUANT,
                        [q_s, k_s, v_s, -1, pk_s, pv_s, pks_s, pvs_s],
                        [attn_out, nk_s, nv_s, nks_s, nvs_s],
                        iparams=[q_heads, kv_heads, 1, win_sz, max_seq_len],
                        fparams=[eff_fa_scale, attn_softcap],
                    )
                elif stateful_kv and kv_dt in {"int4", "int4_hadamard"} and eff_attn_mode == "full":
                    p_hd = (head_dim + 1) // 2
                    pk_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, p_hd), "uint8", OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    pv_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, p_hd), "uint8", OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    pks_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, 1), "float32", OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    pvs_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, 1), "float32", OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    nk_s = builder.add_slot((batch_size, kv_heads, max_seq_len, p_hd), "uint8")
                    nv_s = builder.add_slot((batch_size, kv_heads, max_seq_len, p_hd), "uint8")
                    nks_s = builder.add_slot((batch_size, kv_heads, max_seq_len, 1), "float32")
                    nvs_s = builder.add_slot((batch_size, kv_heads, max_seq_len, 1), "float32")
                    builder.bind_state_present(pk_s, nk_s, max_seq_len)
                    builder.bind_state_present(pv_s, nv_s, max_seq_len)
                    builder.bind_state_present(pks_s, nks_s, max_seq_len)
                    builder.bind_state_present(pvs_s, nvs_s, max_seq_len)
                    builder.add_step(
                        GOP_FLASH_ATTN_KV_INT4,
                        [q_s, k_s, v_s, -1, pk_s, pv_s, pks_s, pvs_s],
                        [attn_out, nk_s, nv_s, nks_s, nvs_s],
                        iparams=[q_heads, kv_heads, 1, win_sz, max_seq_len, 1 if kv_dt == "int4_hadamard" else 0],
                        fparams=[eff_fa_scale, attn_softcap],
                    )
                elif eff_attn_mode == "nsa_block_sparse":
                    nsa_attn_layer_count += 1
                    bg_w_key = f"{lp}self_attn.nsa_branch_gate.weight"
                    bg_slot = plan_linear(bg_w_key, f"{lp}self_attn.nsa_branch_gate.bias", ln1_out, allow_quant=False, count_quant=False) if bg_w_key in arch else -1
                    nsa_gate_code = (
                        (NSA_GATE_SWISH if output_gate_type in {"swish", "silu"} else NSA_GATE_SIGMOID)
                        if attn_gate_slot >= 0
                        else NSA_GATE_NONE
                    )
                    eff_win_layer = win_sz if win_sz > 0 else nsa_eff_win
                    if stateful_kv:
                        pk_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, head_dim), kv_dt, OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                        pv_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, head_dim), kv_dt, OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                        nk_s = builder.add_slot((batch_size, kv_heads, max_seq_len, head_dim), kv_dt)
                        nv_s = builder.add_slot((batch_size, kv_heads, max_seq_len, head_dim), kv_dt)
                        builder.bind_state_present(pk_s, nk_s, max_seq_len)
                        builder.bind_state_present(pv_s, nv_s, max_seq_len)
                        builder.add_step(
                            GOP_NSA_BLOCK_SPARSE_ATTN,
                            [q_s, k_s, v_s, attn_gate_slot, pk_s, pv_s, bg_slot],
                            [attn_out, nk_s, nv_s],
                            iparams=[q_heads, kv_heads, 2, eff_win_layer, max_seq_len, nsa_eff_bs, nsa_eff_top_k, nsa_eff_init, nsa_gate_code, nsa_eff_tc_mode],
                            fparams=[eff_fa_scale, attn_softcap, float(nsa_cmp_weight)],
                        )
                    else:
                        builder.add_step(
                            GOP_NSA_BLOCK_SPARSE_ATTN,
                            [q_s, k_s, v_s, attn_gate_slot, -1, -1, bg_slot],
                            [attn_out, -1, -1],
                            iparams=[q_heads, kv_heads, 1, eff_win_layer, 0, nsa_eff_bs, nsa_eff_top_k, nsa_eff_init, nsa_gate_code, nsa_eff_tc_mode],
                            fparams=[eff_fa_scale, attn_softcap, float(nsa_cmp_weight)],
                        )
                    attn_gate_slot = -1
                elif stateful_kv:
                    pk_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, head_dim), kv_dt, OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    pv_s = builder.add_state_pair((batch_size, kv_heads, max_seq_len, head_dim), kv_dt, OTPLAN_STORAGE_PERSISTENT_KV_SEQ)
                    nk_s = builder.add_slot((batch_size, kv_heads, max_seq_len, head_dim), kv_dt)
                    nv_s = builder.add_slot((batch_size, kv_heads, max_seq_len, head_dim), kv_dt)
                    builder.bind_state_present(pk_s, nk_s, max_seq_len)
                    builder.bind_state_present(pv_s, nv_s, max_seq_len)
                    builder.add_step(
                        GOP_FLASH_ATTENTION,
                        [q_s, k_s, v_s, -1, pk_s, pv_s],
                        [attn_out, nk_s, nv_s],
                        iparams=[q_heads, kv_heads, 1, win_sz, max_seq_len],
                        fparams=[eff_fa_scale, attn_softcap],
                    )
                else:
                    builder.add_step(
                        GOP_FLASH_ATTENTION,
                        [q_s, k_s, v_s, -1, -1, -1],
                        [attn_out, -1, -1],
                        iparams=[q_heads, kv_heads, 1, win_sz],
                        fparams=[eff_fa_scale, attn_softcap],
                    )

                if attn_gate_slot >= 0:
                    gate_act_s = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                    if output_gate_type in {"swish", "silu"}:
                        builder.add_step(GOP_SWISH, [attn_gate_slot], [gate_act_s], fparams=[1.0])
                    else:
                        builder.add_step(GOP_SIGMOID, [attn_gate_slot], [gate_act_s])
                    gated_y = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                    builder.add_step(GOP_MUL, [attn_out, gate_act_s], [gated_y])
                    attn_out = gated_y

                o_proj = plan_linear(f"{lp}self_attn.o_proj.weight", f"{lp}self_attn.o_proj.bias", attn_out)

            has_4_norms = f"{lp}pre_feedforward_layernorm.weight" in arch
            if has_4_norms:
                pan_w = plan_rmsnorm_weight(f"{lp}post_attention_layernorm.weight", hidden_size)
                o_normed = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
                builder.add_step(GOP_RMS_NORM, [o_proj, pan_w], [o_normed], iparams=[2, 1], fparams=[rms_eps])
                h_res1 = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
                builder.add_step(GOP_ADD, [cur_h, o_normed], [h_res1])

                pff_w = plan_rmsnorm_weight(f"{lp}pre_feedforward_layernorm.weight", hidden_size)
                ffn_in = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
                builder.add_step(GOP_RMS_NORM, [h_res1, pff_w], [ffn_in], iparams=[2, 1], fparams=[rms_eps])
            else:
                h_res1 = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
                builder.add_step(GOP_ADD, [cur_h, o_proj], [h_res1])
                ln2_w = plan_rmsnorm_weight(f"{lp}post_attention_layernorm.weight", hidden_size)
                ffn_in = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
                builder.add_step(GOP_RMS_NORM, [h_res1, ln2_w], [ffn_in], iparams=[2, 1], fparams=[rms_eps])

            is_moe_layer = (
                (f"{lp}mlp.gate.weight" in arch and f"{lp}mlp.experts.0.gate_proj.weight" in arch)
                or (f"{lp}block_sparse_moe.gate.weight" in arch and f"{lp}block_sparse_moe.experts.0.w1.weight" in arch)
            )
            if is_moe_layer:
                ffn_out = plan_moe_ffn(lp, ffn_in)
            else:
                ffn_out = plan_dense_ffn(f"{lp}mlp.", ffn_in)

            if has_4_norms and f"{lp}post_feedforward_layernorm.weight" in arch:
                post_ff_w = plan_rmsnorm_weight(f"{lp}post_feedforward_layernorm.weight", hidden_size)
                ffn_normed = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
                builder.add_step(GOP_RMS_NORM, [ffn_out, post_ff_w], [ffn_normed], iparams=[2, 1], fparams=[rms_eps])
                ffn_out = ffn_normed

            h_next = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
            builder.add_step(GOP_ADD, [h_res1, ffn_out], [h_next])
            cur_h = h_next

        eff_tail_k = int(logits_tail_k) if int(logits_tail_k) > 0 else 0
        if 0 < eff_tail_k < max_seq_len:
            eff_logits_seq = eff_tail_k
            norm_in_h = builder.add_slot((batch_size, eff_logits_seq, hidden_size), "float32")
            builder.add_step(GOP_SLICE_TAIL_TOKENS, [cur_h], [norm_in_h], iparams=[eff_logits_seq, 1])
        else:
            eff_logits_seq = max_seq_len
            norm_in_h = cur_h

        fn_w = plan_rmsnorm_weight(f"{p_fx}norm.weight", hidden_size)
        h_final = builder.add_slot((batch_size, eff_logits_seq, hidden_size), "float32")
        builder.add_step(GOP_RMS_NORM, [norm_in_h, fn_w], [h_final], iparams=[2, 1], fparams=[rms_eps])

        if is_tied and shared_vocab_slots is not None:
            v_kind = shared_vocab_slots[0]
            if v_kind == "quant":
                _, bq_s, sc_s, zp_s, v_bs, v_bits, v_cnt, h_cnt = shared_vocab_slots
                logits_s = builder.add_slot((batch_size, eff_logits_seq, v_cnt), "float32")
                builder.add_step(
                    GOP_MATMUL_NBITS,
                    [h_final, bq_s, sc_s, zp_s, -1],
                    [logits_s],
                    iparams=[h_cnt, v_cnt, v_bs, v_bits, 1 if act_quant else 0],
                )
            else:
                _, emb_s, v_cnt, _ = shared_vocab_slots
                logits_s = builder.add_slot((batch_size, eff_logits_seq, v_cnt), "float32")
                builder.add_step(GOP_MATMUL_TRANSB, [h_final, emb_s, -1], [logits_s])
        else:
            lm_head_key = sep_lm_head_key if has_separate_lm_head else emb_key
            if vd in {"q8", "q4"} and not quantize_lm_head:
                w_shp, _ = arch.get_tensor_meta(lm_head_key)
                v_cnt, h_cnt = int(w_shp[0]), int(w_shp[1])
                total_fp32_param_bytes += v_cnt * h_cnt * 4
                v_bits = 8 if vd == "q8" else 4
                bq_s, sc_s, zp_s, v_bs = plan_quantized_weight_slots(h_cnt, v_cnt, v_bits, lm_head_key, transpose_src=True)
                logits_s = builder.add_slot((batch_size, eff_logits_seq, v_cnt), "float32")
                builder.add_step(
                    GOP_MATMUL_NBITS,
                    [h_final, bq_s, sc_s, zp_s, -1],
                    [logits_s],
                    iparams=[h_cnt, v_cnt, v_bs, v_bits, 1 if act_quant else 0],
                )
            elif vd == "float16" and not quantize_lm_head:
                w_shp, _ = arch.get_tensor_meta(lm_head_key)
                v_cnt, h_cnt = int(w_shp[0]), int(w_shp[1])
                total_fp32_param_bytes += v_cnt * h_cnt * 4
                lm_f16_s = builder.add_const_group(
                    [((v_cnt, h_cnt), "float16")],
                    lambda lk=lm_head_key: [
                        (lambda f32: (record_scratch(f32.nbytes), np.ascontiguousarray(f32.astype(np.float16)))[1])(arch.get_float32(lk))
                    ],
                )[0]
                logits_s = builder.add_slot((batch_size, eff_logits_seq, v_cnt), "float32")
                builder.add_step(GOP_MATMUL_TRANSB, [h_final, lm_f16_s, -1], [logits_s])
            else:
                logits_s = plan_linear(lm_head_key, None, h_final, allow_quant=quantize_lm_head, count_quant=quantize_lm_head)

        if final_softcap > 0.0:
            v_out_dim = builder.slot_shapes[logits_s][-1]
            inv_sc = np.array([1.0 / final_softcap], dtype=np.float32)
            fwd_sc = np.array([final_softcap], dtype=np.float32)
            inv_s, fwd_s = builder.add_const_group(
                [((1,), "float32"), ((1,), "float32")],
                lambda a=inv_sc, b=fwd_sc: [a, b],
            )
            div_l = builder.add_slot((batch_size, eff_logits_seq, v_out_dim), "float32")
            th_l = builder.add_slot((batch_size, eff_logits_seq, v_out_dim), "float32")
            cap_l = builder.add_slot((batch_size, eff_logits_seq, v_out_dim), "float32")
            builder.add_step(GOP_MUL, [logits_s, inv_s], [div_l])
            builder.add_step(GOP_TANH, [div_l], [th_l])
            builder.add_step(GOP_MUL, [th_l, fwd_s], [cap_l])
            logits_s = cap_l

        builder.add_ext_output("logits", logits_s)
        if return_hidden_states:
            builder.add_ext_output("pre_norm_hidden", norm_in_h)
        plan_meta = builder.write_streaming_otplan(output_otplan_path)

    return {
        "model_type": model_type,
        "num_layers": n_layers,
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "vocab_size": vocab_size,
        "quant_bits": 4 if prequant_linear_count > 0 and bits is None else bits,
        "quant_format": qf_mode,
        "prequant_method": detected_prequant_method,
        "prequant_linear_layers": prequant_linear_count,
        "vocab_dtype": vd,
        "tied_word_embeddings": is_tied,
        "kv_dtype": kv_dt if stateful_kv else "none",
        "kv_inplace": bool(stateful_kv),
        "logits_tail_k": eff_tail_k,
        "rope_scaling_type": rope_params["scaling_type"],
        "quantized_linear_layers": quantized_linear_count,
        "fuse_qkv_gateup": bool(fuse_qkv_gateup),
        "fused_qkv_layers": fused_qkv_count,
        "fused_gateup_layers": fused_gateup_count,
        "qk_norm_layers": qk_norm_layer_count,
        "gated_deltanet_layers": gated_deltanet_layer_count,
        "gdn_chunk_size": gdn_eff_chunk,
        "gdn_tc_mode": gdn_eff_tc_mode,
        "gated_attention_layers": gated_attn_layer_count,
        "attn_mode": eff_attn_mode,
        "nsa_attention_layers": nsa_attn_layer_count,
        "nsa_int4_attention_layers": nsa_int4_attn_layer_count,
        "mrope_section": list(mrope_sec) if use_mrope_ext else None,
        "nsa_block_size": nsa_eff_bs,
        "nsa_top_k_blocks": nsa_eff_top_k,
        "nsa_init_blocks": nsa_eff_init,
        "nsa_window_tokens": nsa_eff_win,
        "nsa_tc_mode": nsa_eff_tc_mode,
        "return_hidden_states": bool(return_hidden_states),
        "moe_layers": moe_layer_count,
        "stateful_kv": bool(stateful_kv),
        "streamed_to_disk": True,
        "peak_layer_scratch_bytes": peak_scratch_bytes,
        "total_fp32_param_bytes": total_fp32_param_bytes,
        "otplan_file_bytes": plan_meta["file_bytes"],
        "compression_vs_fp32_params": round(total_fp32_param_bytes / max(1, plan_meta["file_bytes"]), 3),
        "otplan": plan_meta,
    }
