from __future__ import annotations

import gc
import mmap
from pathlib import Path
import struct
import numpy as np

from nn.c_graph_executor import (
    GOP_ADD,
    GOP_FLASH_ATTENTION,
    GOP_FLASH_ATTN_KV_INT4, GOP_FLASH_ATTN_KV_QUANT,
    GOP_GATHER,
    GOP_GATHER_BLOCK_QUANT,
    GOP_GEGLU,
    GOP_MATMUL,
    GOP_MATMUL_NBITS,
    GOP_MATMUL_TRANSB,
    GOP_MUL,
    GOP_QKV_ROPE_SPLIT,
    GOP_RMS_NORM,
    GOP_ROTARY_EMBEDDING,
    GOP_SLICE_TAIL_TOKENS,
    GOP_SPLIT_COLS,
    GOP_SWIGLU,
    GOP_TANH,
)
from nn.hf_converter import (
    _OTPlanStreamBuilder,
    _decode_hf_token_to_bytes,
)
from nn.llm_tools import (
    KVALUES_IQ4NL,
    dequantize_weights_iq4_nl,
    dequantize_weights_q3_k,
    dequantize_weights_q4_k,
    pack_weights_iq4_nl,
    pack_weights_nbits,
    pack_weights_q3_k,
    pack_weights_q4_k,
)
from nn.otplan import OTPLAN_STORAGE_AUTO_POS_IDS, OTPLAN_STORAGE_PERSISTENT_KV_SEQ
from nn.vlm_quant_tools import serialize_otbpe_vocabulary

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_IQ4_NL = 20

_GGML_BLOCK_INFO = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q4_1: (32, 20),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q3_K: (256, 110),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_IQ4_NL: (32, 18),
}

_GGUF_SCALAR_FMT = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


def pack_gguf_q4_k_blocks(weight_nk: np.ndarray) -> np.ndarray:
    w_nk = np.ascontiguousarray(np.asarray(weight_nk, dtype=np.float32))
    n_dim, k_dim = w_nk.shape
    if k_dim % 256 != 0:
        raise ValueError("GGUF Q4_K requires K divisible by 256")
    bq_ot, meta_ot = pack_weights_q4_k(np.ascontiguousarray(w_nk.T))
    n_sup = k_dim // 256
    q_lo = bq_ot & 0x0F
    q_hi = (bq_ot >> 4) & 0x0F
    q_unp = np.stack([q_lo, q_hi], axis=-1).reshape(n_dim, n_sup, 4, 2, 32)
    gguf_qs = ((q_unp[:, :, :, 0, :] & 0x0F) | ((q_unp[:, :, :, 1, :] & 0x0F) << 4)).reshape(n_dim, n_sup, 128)
    out = np.empty((n_dim, n_sup, 144), dtype=np.uint8)
    out[:, :, 0:16] = meta_ot
    out[:, :, 16:144] = gguf_qs
    return np.ascontiguousarray(out)


def transcode_gguf_q4_k_to_otplan(raw_blocks: np.ndarray, n_dim: int, k_dim: int) -> tuple[np.ndarray, np.ndarray]:
    n_sup = k_dim // 256
    blks = np.ascontiguousarray(raw_blocks).view(np.uint8).reshape(n_dim, n_sup, 144)
    meta = np.ascontiguousarray(blks[:, :, 0:16])
    qs = blks[:, :, 16:144].reshape(n_dim, n_sup, 4, 32)
    sub_even = qs & 0x0F
    sub_odd = (qs >> 4) & 0x0F
    subs = np.stack([sub_even, sub_odd], axis=3).reshape(n_dim, n_sup, 128, 2)
    bq_ot = np.ascontiguousarray((subs[:, :, :, 0] & 0x0F) | ((subs[:, :, :, 1] & 0x0F) << 4), dtype=np.uint8)
    return bq_ot, meta


def pack_gguf_q3_k_blocks(weight_nk: np.ndarray) -> np.ndarray:
    w_nk = np.ascontiguousarray(np.asarray(weight_nk, dtype=np.float32))
    n_dim, k_dim = w_nk.shape
    if k_dim % 256 != 0:
        raise ValueError("GGUF Q3_K requires K divisible by 256")
    bq_ot, meta_ot = pack_weights_q3_k(np.ascontiguousarray(w_nk.T))
    n_sup = k_dim // 256
    out = np.empty((n_dim, n_sup, 110), dtype=np.uint8)
    out[:, :, 0:32] = bq_ot[:, :, 64:96]
    out[:, :, 32:96] = bq_ot[:, :, 0:64]
    out[:, :, 96:110] = meta_ot
    return np.ascontiguousarray(out)


def transcode_gguf_q3_k_to_otplan(raw_blocks: np.ndarray, n_dim: int, k_dim: int) -> tuple[np.ndarray, np.ndarray]:
    n_sup = k_dim // 256
    blks = np.ascontiguousarray(raw_blocks).view(np.uint8).reshape(n_dim, n_sup, 110)
    bq_ot = np.empty((n_dim, n_sup, 96), dtype=np.uint8)
    bq_ot[:, :, 0:64] = blks[:, :, 32:96]
    bq_ot[:, :, 64:96] = blks[:, :, 0:32]
    meta_ot = np.ascontiguousarray(blks[:, :, 96:110])
    return bq_ot, meta_ot


def pack_gguf_iq4_nl_blocks(weight_nk: np.ndarray) -> np.ndarray:
    w_nk = np.ascontiguousarray(np.asarray(weight_nk, dtype=np.float32))
    n_dim, k_dim = w_nk.shape
    if k_dim % 32 != 0:
        raise ValueError("GGUF IQ4_NL requires K divisible by 32")
    bq_ot, meta_ot = pack_weights_iq4_nl(np.ascontiguousarray(w_nk.T))
    n_blk = k_dim // 32
    out = np.empty((n_dim, n_blk, 18), dtype=np.uint8)
    out[:, :, 0:2] = meta_ot
    out[:, :, 2:18] = bq_ot
    return np.ascontiguousarray(out)


def transcode_gguf_iq4_nl_to_otplan(raw_blocks: np.ndarray, n_dim: int, k_dim: int) -> tuple[np.ndarray, np.ndarray]:
    n_blk = k_dim // 32
    blks = np.ascontiguousarray(raw_blocks).view(np.uint8).reshape(n_dim, n_blk, 18)
    meta_ot = np.ascontiguousarray(blks[:, :, 0:2])
    bq_ot = np.ascontiguousarray(blks[:, :, 2:18])
    return bq_ot, meta_ot


def pack_gguf_q8_0_blocks(weight_nk: np.ndarray) -> np.ndarray:
    w_nk = np.ascontiguousarray(np.asarray(weight_nk, dtype=np.float32))
    n_dim, k_dim = w_nk.shape
    if k_dim % 32 != 0:
        raise ValueError("GGUF Q8_0 requires K divisible by 32")
    n_blk = k_dim // 32
    blks = w_nk.reshape(n_dim, n_blk, 32)
    amax = np.max(np.abs(blks), axis=-1)
    d_f16 = (amax / 127.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    safe_d = np.where(d_f32[:, :, None] > 1e-16, d_f32[:, :, None], 1.0)
    qs_i8 = np.where(d_f32[:, :, None] > 1e-16, np.clip(np.round(blks / safe_d), -127, 127), 0).astype(np.int8)
    out = np.empty((n_dim, n_blk, 34), dtype=np.uint8)
    out[:, :, 0:2] = d_f16.view(np.uint8).reshape(n_dim, n_blk, 2)
    out[:, :, 2:34] = qs_i8.view(np.uint8)
    return np.ascontiguousarray(out)


def transcode_gguf_q8_0_to_otplan(raw_blocks: np.ndarray, n_dim: int, k_dim: int) -> tuple[np.ndarray, np.ndarray]:
    n_blk = k_dim // 32
    blks = np.ascontiguousarray(raw_blocks).view(np.uint8).reshape(n_dim, n_blk, 34)
    sc = np.ascontiguousarray(blks[:, :, 0:2]).view(np.float16).reshape(n_dim, n_blk).astype(np.float32)
    qs_i8 = blks[:, :, 2:34].view(np.int8).astype(np.int16)
    bq_u8 = np.ascontiguousarray((qs_i8 + 128).astype(np.uint8))
    return bq_u8, np.ascontiguousarray(sc)


def dequantize_gguf_tensor_f32(raw_bytes: memoryview | np.ndarray, ggml_type: int, shape_nk: tuple[int, ...]) -> np.ndarray:
    u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
    if ggml_type == GGML_TYPE_F32:
        return np.frombuffer(u8, dtype=np.float32).reshape(shape_nk).copy()
    if ggml_type == GGML_TYPE_F16:
        return np.frombuffer(u8, dtype=np.float16).reshape(shape_nk).astype(np.float32)
    n_dim, k_dim = int(shape_nk[0]), int(shape_nk[1])
    if ggml_type == GGML_TYPE_Q4_K:
        bq, meta = transcode_gguf_q4_k_to_otplan(u8, n_dim, k_dim)
        return np.ascontiguousarray(dequantize_weights_q4_k(bq, meta, K=k_dim, N=n_dim).T)
    if ggml_type == GGML_TYPE_Q3_K:
        bq, meta = transcode_gguf_q3_k_to_otplan(u8, n_dim, k_dim)
        return np.ascontiguousarray(dequantize_weights_q3_k(bq, meta, K=k_dim, N=n_dim).T)
    if ggml_type == GGML_TYPE_IQ4_NL:
        bq, meta = transcode_gguf_iq4_nl_to_otplan(u8, n_dim, k_dim)
        return np.ascontiguousarray(dequantize_weights_iq4_nl(bq, meta, K=k_dim, N=n_dim).T)
    if ggml_type == GGML_TYPE_Q8_0:
        bq, sc = transcode_gguf_q8_0_to_otplan(u8, n_dim, k_dim)
        return np.ascontiguousarray(((bq.astype(np.float32) - 128.0) * sc[:, :, None]).reshape(n_dim, k_dim))
    if ggml_type == GGML_TYPE_Q4_0:
        n_blk = k_dim // 32
        blks = u8.reshape(n_dim, n_blk, 18)
        d = np.ascontiguousarray(blks[:, :, 0:2]).view(np.float16).reshape(n_dim, n_blk).astype(np.float32)
        qs = blks[:, :, 2:18]
        lo = (qs & 0x0F).astype(np.float32) - 8.0
        hi = ((qs >> 4) & 0x0F).astype(np.float32) - 8.0
        return np.ascontiguousarray((np.concatenate([lo, hi], axis=-1) * d[:, :, None]).reshape(n_dim, k_dim))
    if ggml_type == GGML_TYPE_Q4_1:
        n_blk = k_dim // 32
        blks = u8.reshape(n_dim, n_blk, 20)
        d = np.ascontiguousarray(blks[:, :, 0:2]).view(np.float16).reshape(n_dim, n_blk).astype(np.float32)
        m = np.ascontiguousarray(blks[:, :, 2:4]).view(np.float16).reshape(n_dim, n_blk).astype(np.float32)
        qs = blks[:, :, 4:20]
        lo = (qs & 0x0F).astype(np.float32)
        hi = ((qs >> 4) & 0x0F).astype(np.float32)
        return np.ascontiguousarray((np.concatenate([lo, hi], axis=-1) * d[:, :, None] + m[:, :, None]).reshape(n_dim, k_dim))
    raise ValueError(f"Unsupported GGML tensor type: {ggml_type}")


def save_gguf_file(
    output_path: str | Path,
    metadata: dict[str, tuple[int, object]],
    tensors: list[tuple[str, tuple[int, ...], int, bytes | np.ndarray]],
    *,
    alignment: int = 32,
) -> Path:
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    def _pack_str(s: str) -> bytes:
        raw = s.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    def _pack_val(vtype: int, val: object) -> bytes:
        if vtype == 8:
            return _pack_str(str(val))
        if vtype == 9:
            elem_type, items = val
            chunks = [struct.pack("<IQ", int(elem_type), len(items))]
            for it in items:
                chunks.append(_pack_val(int(elem_type), it))
            return b"".join(chunks)
        fmt, _ = _GGUF_SCALAR_FMT[vtype]
        return struct.pack(fmt, val)

    hdr = bytearray()
    hdr.extend(b"GGUF")
    hdr.extend(struct.pack("<IQQ", 3, len(tensors), len(metadata)))
    for k, (vt, vv) in metadata.items():
        hdr.extend(_pack_str(k))
        hdr.extend(struct.pack("<I", int(vt)))
        hdr.extend(_pack_val(int(vt), vv))

    blobs: list[bytes] = []
    cur_off = 0
    for name, shape_np, gtype, data in tensors:
        raw_b = data.tobytes() if isinstance(data, np.ndarray) else bytes(data)
        pad = (alignment - (cur_off % alignment)) % alignment
        if pad:
            blobs.append(b"\x00" * pad)
            cur_off += pad
        gguf_dims = list(reversed(shape_np))
        hdr.extend(_pack_str(name))
        hdr.extend(struct.pack("<I", len(gguf_dims)))
        for d in gguf_dims:
            hdr.extend(struct.pack("<Q", int(d)))
        hdr.extend(struct.pack("<IQ", int(gtype), int(cur_off)))
        blobs.append(raw_b)
        cur_off += len(raw_b)

    data_pad = (alignment - (len(hdr) % alignment)) % alignment
    if data_pad:
        hdr.extend(b"\x00" * data_pad)

    with out_p.open("wb") as f:
        f.write(hdr)
        for b in blobs:
            f.write(b)
    return out_p


class GGUFArchive:
    def __init__(self, gguf_path: str | Path):
        self.path = Path(gguf_path).expanduser().resolve()
        self._fh = self.path.open("rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.metadata: dict[str, object] = {}
        self.tensors: dict[str, dict] = {}
        self.alignment = 32
        self.data_offset = 0
        self._parse()

    def _read_str(self, pos: int) -> tuple[str, int]:
        (slen,) = struct.unpack_from("<Q", self._mm, pos)
        pos += 8
        s = bytes(self._mm[pos : pos + slen]).decode("utf-8", errors="replace")
        return s, pos + slen

    def _read_val(self, vtype: int, pos: int) -> tuple[object, int]:
        if vtype == 8:
            return self._read_str(pos)
        if vtype == 9:
            elem_t, cnt = struct.unpack_from("<IQ", self._mm, pos)
            pos += 12
            if elem_t in _GGUF_SCALAR_FMT and elem_t != 7:
                fmt, sz = _GGUF_SCALAR_FMT[elem_t]
                total_b = cnt * sz
                dt_char = fmt[1]
                arr = np.frombuffer(self._mm, dtype=np.dtype("<" + dt_char), count=cnt, offset=pos).tolist()
                return arr, pos + total_b
            out = []
            for _ in range(cnt):
                v, pos = self._read_val(elem_t, pos)
                out.append(v)
            return out, pos
        fmt, sz = _GGUF_SCALAR_FMT[vtype]
        (val,) = struct.unpack_from(fmt, self._mm, pos)
        return val, pos + sz

    def _parse(self) -> None:
        if bytes(self._mm[:4]) != b"GGUF":
            raise ValueError(f"Invalid GGUF magic in {self.path}")
        ver, n_tensors, n_kv = struct.unpack_from("<IQQ", self._mm, 4)
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {ver}")
        pos = 24
        for _ in range(n_kv):
            k, pos = self._read_str(pos)
            (vt,) = struct.unpack_from("<I", self._mm, pos)
            pos += 4
            val, pos = self._read_val(vt, pos)
            self.metadata[k] = val
        self.alignment = int(self.metadata.get("general.alignment", 32))
        t_list = []
        for _ in range(n_tensors):
            name, pos = self._read_str(pos)
            (nd,) = struct.unpack_from("<I", self._mm, pos)
            pos += 4
            g_dims = []
            for _ in range(nd):
                (d,) = struct.unpack_from("<Q", self._mm, pos)
                pos += 8
                g_dims.append(int(d))
            gtype, rel_off = struct.unpack_from("<IQ", self._mm, pos)
            pos += 12
            np_shape = tuple(reversed(g_dims))
            n_elems = 1
            for d in np_shape:
                n_elems *= d
            bs_el, bs_bytes = _GGML_BLOCK_INFO[int(gtype)]
            nbytes = (n_elems // bs_el) * bs_bytes
            t_list.append((name, np_shape, int(gtype), int(rel_off), int(nbytes)))

        pad = (self.alignment - (pos % self.alignment)) % self.alignment
        self.data_offset = pos + pad
        for name, np_shape, gtype, rel_off, nbytes in t_list:
            self.tensors[name] = {
                "shape": np_shape,
                "ggml_type": gtype,
                "offset": self.data_offset + rel_off,
                "nbytes": nbytes,
            }

    def __contains__(self, key: str) -> bool:
        return key in self.tensors

    def get_raw_view(self, name: str) -> tuple[memoryview, tuple[int, ...], int]:
        info = self.tensors[name]
        mv = memoryview(self._mm)[info["offset"] : info["offset"] + info["nbytes"]]
        return mv, info["shape"], info["ggml_type"]

    def get_float32(self, name: str) -> np.ndarray:
        mv, shp, gt = self.get_raw_view(name)
        return dequantize_gguf_tensor_f32(mv, gt, shp)

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            gc.collect()
            try:
                self._mm.close()
            except BufferError:
                pass
            self._mm = None
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "GGUFArchive":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def convert_gguf_tokenizer_to_otbpe(arch: GGUFArchive, output_otbpe_path: str | Path) -> dict:
    tokens = list(arch.metadata.get("tokenizer.ggml.tokens", []))
    if not tokens:
        raise ValueError("GGUF archive does not contain tokenizer.ggml.tokens")
    merges_raw = list(arch.metadata.get("tokenizer.ggml.merges", []))
    tok_types = list(arch.metadata.get("tokenizer.ggml.token_type", []))
    tok_model = str(arch.metadata.get("tokenizer.ggml.model", "gpt2")).lower()
    pre_name = str(arch.metadata.get("tokenizer.ggml.pre", "")).lower()

    is_byte_level = (tok_model == "gpt2")
    sp_space = (tok_model == "llama")

    token_bytes: list[bytes] = []
    str_to_id: dict[str, int] = {}
    special_ids: set[int] = set()
    for idx, t_str in enumerate(tokens):
        s_val = str(t_str)
        str_to_id[s_val] = idx
        tt = int(tok_types[idx]) if idx < len(tok_types) else 1
        if tt in (3, 4):
            special_ids.add(idx)
            token_bytes.append(s_val.encode("utf-8"))
        elif not is_byte_level and len(s_val) == 6 and s_val.startswith("<0x") and s_val.endswith(">"):
            token_bytes.append(bytes([int(s_val[3:5], 16)]))
        else:
            token_bytes.append(_decode_hf_token_to_bytes(s_val, is_byte_level=is_byte_level, sp_space_prefix=sp_space))

    merges: list[tuple[int, int, int]] = []
    for m_item in merges_raw:
        parts = str(m_item).split(" ")
        if len(parts) != 2:
            continue
        p0, p1 = parts[0], parts[1]
        joined = p0 + p1
        if p0 in str_to_id and p1 in str_to_id and joined in str_to_id:
            merges.append((str_to_id[p0], str_to_id[p1], str_to_id[joined]))

    bos_id = int(arch.metadata.get("tokenizer.ggml.bos_token_id", -1)) if "tokenizer.ggml.bos_token_id" in arch.metadata else -1
    eos_id = int(arch.metadata.get("tokenizer.ggml.eos_token_id", -1)) if "tokenizer.ggml.eos_token_id" in arch.metadata else -1
    if "qwen" in pre_name:
        pmode = "qwen2"
    elif "llama" in pre_name:
        pmode = "llama3"
    elif is_byte_level:
        pmode = "gpt2"
    else:
        pmode = "whitespace"

    blob = serialize_otbpe_vocabulary(
        token_bytes,
        merges,
        special_token_ids=special_ids,
        bos_id=bos_id,
        eos_id=eos_id,
        pretok_mode=pmode,
    )
    out_p = Path(output_otbpe_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(blob)
    return {
        "path": str(out_p),
        "vocab_size": len(token_bytes),
        "num_merges": len(merges),
        "bos_id": bos_id,
        "eos_id": eos_id,
        "pretok_mode": pmode,
        "file_bytes": len(blob),
    }


def convert_gguf_to_otplan(
    gguf_path: str | Path,
    output_otplan_path: str | Path,
    *,
    output_otbpe_path: str | Path | None = None,
    batch_size: int = 1,
    max_seq_len: int = 128,
    stateful_kv: bool = True,
    kv_dtype: str = "float16",
    logits_tail_k: int = 8,
    act_quant: bool = False,
    fuse_qkv_gateup: bool = True,
) -> dict:
    kv_dt = str(kv_dtype).lower()
    with GGUFArchive(gguf_path) as arch:
        md = arch.metadata
        arch_name = str(md.get("general.architecture", "llama")).lower()
        p = arch_name
        hidden_size = int(md[f"{p}.embedding_length"])
        inter_size = int(md[f"{p}.feed_forward_length"])
        n_layers = int(md[f"{p}.block_count"])
        q_heads = int(md[f"{p}.attention.head_count"])
        kv_heads = int(md.get(f"{p}.attention.head_count_kv", q_heads))
        head_dim = int(md.get(f"{p}.attention.key_length", hidden_size // q_heads))
        rms_eps = float(md.get(f"{p}.attention.layer_norm_rms_epsilon", 1e-5))
        rope_theta = float(md.get(f"{p}.rope.freq_base", 10000.0))
        attn_softcap = float(md.get(f"{p}.attn_logit_softcapping", 0.0) or 0.0)
        final_softcap = float(md.get(f"{p}.final_logit_softcapping", 0.0) or 0.0)
        is_gemma = "gemma" in arch_name

        tok_meta = None
        if output_otbpe_path is not None and "tokenizer.ggml.tokens" in md:
            tok_meta = convert_gguf_tokenizer_to_otbpe(arch, output_otbpe_path)

        builder = _OTPlanStreamBuilder()
        zero_loss_tensors = 0
        fused_qkv_layers = 0
        fused_gateup_layers = 0

        inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))
        positions = np.arange(max_seq_len, dtype=np.float64)
        angles = np.outer(positions, inv_freq)
        cos_np = np.ascontiguousarray(np.cos(angles).astype(np.float32))
        sin_np = np.ascontiguousarray(np.sin(angles).astype(np.float32))
        cos_s, sin_s = builder.add_const_group(
            [((max_seq_len, head_dim // 2), "float32"), ((max_seq_len, head_dim // 2), "float32")],
            lambda c=cos_np, s=sin_np: [c, s],
        )

        def _transcode_single(t_name: str):
            nonlocal zero_loss_tensors
            mv, shp, gt = arch.get_raw_view(t_name)
            n_d, k_d = int(shp[0]), int(shp[1])
            if gt == GGML_TYPE_Q4_K:
                zero_loss_tensors += 1
                bq, mt = transcode_gguf_q4_k_to_otplan(np.frombuffer(mv, dtype=np.uint8), n_d, k_d)
                return bq, mt, None, 256, 4, "uint8"
            if gt == GGML_TYPE_Q3_K:
                zero_loss_tensors += 1
                bq, mt = transcode_gguf_q3_k_to_otplan(np.frombuffer(mv, dtype=np.uint8), n_d, k_d)
                return bq, mt, None, 256, 4, "uint8"
            if gt == GGML_TYPE_IQ4_NL:
                zero_loss_tensors += 1
                bq, mt = transcode_gguf_iq4_nl_to_otplan(np.frombuffer(mv, dtype=np.uint8), n_d, k_d)
                return bq, mt, None, 32, 4, "uint8"
            if gt == GGML_TYPE_Q8_0:
                zero_loss_tensors += 1
                bq, sc = transcode_gguf_q8_0_to_otplan(np.frombuffer(mv, dtype=np.uint8), n_d, k_d)
                return bq, sc, None, 32, 8, "float32"
            w_f32 = dequantize_gguf_tensor_f32(mv, gt, shp)
            bq, mt = pack_weights_q4_k(np.ascontiguousarray(w_f32.T))
            return bq, mt, None, 256, 4, "uint8"

        def _specs_for_ggml(shp: tuple[int, ...], gt: int):
            n_d, k_d = int(shp[0]), int(shp[1])
            if gt == GGML_TYPE_Q4_K:
                return [((n_d, k_d // 256, 128), "uint8"), ((n_d, k_d // 256, 16), "uint8")], 256, 4
            if gt == GGML_TYPE_Q3_K:
                return [((n_d, k_d // 256, 96), "uint8"), ((n_d, k_d // 256, 14), "uint8")], 256, 4
            if gt == GGML_TYPE_IQ4_NL:
                return [((n_d, k_d // 32, 16), "uint8"), ((n_d, k_d // 32, 2), "uint8")], 32, 4
            if gt == GGML_TYPE_Q8_0:
                return [((n_d, k_d // 32, 32), "uint8"), ((n_d, k_d // 32), "float32")], 32, 8
            ns = (k_d + 255) // 256
            return [((n_d, ns, 128), "uint8"), ((n_d, ns, 16), "uint8")], 256, 4

        def plan_gguf_linear(w_names: list[str], b_names: list[str | None], x_slot: int) -> int:
            infos = [arch.tensors[wn] for wn in w_names]
            k_d = int(infos[0]["shape"][1])
            n_ds = [int(inf["shape"][0]) for inf in infos]
            n_tot = sum(n_ds)
            gtypes = {inf["ggml_type"] for inf in infos}

            b_slot = -1
            if any(bn and bn in arch for bn in b_names):
                def _ld_b(bns=list(b_names), nds=list(n_ds)):
                    ps = [arch.get_float32(bn).reshape(-1) if (bn and bn in arch) else np.zeros((nd,), dtype=np.float32) for bn, nd in zip(bns, nds)]
                    return [np.ascontiguousarray(np.concatenate(ps, axis=0), dtype=np.float32)]
                b_slot = builder.add_const_group([((n_tot,), "float32")], _ld_b)[0]

            out_shp = builder.slot_shapes[x_slot][:-1] + (n_tot,)
            y_slot = builder.add_slot(out_shp, "float32")

            if len(gtypes) == 1:
                gt = next(iter(gtypes))
                specs, bs, qbits = _specs_for_ggml((n_tot, k_d), gt)
                def _ld_w(wns=list(w_names)):
                    bqs, scs = [], []
                    for wn in wns:
                        bq_i, sc_i, _, _, _, _ = _transcode_single(wn)
                        bqs.append(bq_i)
                        scs.append(sc_i)
                    return [np.ascontiguousarray(np.concatenate(bqs, axis=0)), np.ascontiguousarray(np.concatenate(scs, axis=0))]
                s_ids = builder.add_const_group(specs, _ld_w)
            else:
                ns = (k_d + 255) // 256
                specs = [((n_tot, ns, 128), "uint8"), ((n_tot, ns, 16), "uint8")]
                bs, qbits = 256, 4
                def _ld_mixed(wns=list(w_names)):
                    bqs, mts = [], []
                    for wn in wns:
                        w_f = arch.get_float32(wn)
                        bq_i, mt_i = pack_weights_q4_k(np.ascontiguousarray(w_f.T))
                        bqs.append(bq_i)
                        mts.append(mt_i)
                    return [np.ascontiguousarray(np.concatenate(bqs, axis=0)), np.ascontiguousarray(np.concatenate(mts, axis=0))]
                s_ids = builder.add_const_group(specs, _ld_mixed)

            builder.add_step(
                GOP_MATMUL_NBITS,
                [x_slot, s_ids[0], s_ids[1], -1, b_slot],
                [y_slot],
                iparams=[k_d, n_tot, bs, qbits, 1 if act_quant else 0],
            )
            return y_slot

        def plan_rms_w(w_name: str, dim: int) -> int:
            return builder.add_const_group(
                [((dim,), "float32")],
                lambda wn=w_name: [np.ascontiguousarray(arch.get_float32(wn).reshape(dim) + (1.0 if is_gemma else 0.0), dtype=np.float32)],
            )[0]

        in_ids_s = builder.add_ext_input("input_ids", (batch_size, max_seq_len), "int64")
        emb_info = arch.tensors["token_embd.weight"]
        v_cnt, h_cnt = int(emb_info["shape"][0]), int(emb_info["shape"][1])
        cur_h = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
        emb_f16_s = builder.add_const_group(
            [((v_cnt, h_cnt), "float16")],
            lambda: [np.ascontiguousarray(arch.get_float32("token_embd.weight").astype(np.float16))],
        )[0]
        builder.add_step(GOP_GATHER_BLOCK_QUANT, [emb_f16_s, -1, -1, in_ids_s], [cur_h], iparams=[h_cnt, 32, 16])

        if is_gemma:
            esc = builder.add_const_group([((1,), "float32")], lambda: [np.array([np.sqrt(float(hidden_size))], dtype=np.float32)])[0]
            sh = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
            builder.add_step(GOP_MUL, [cur_h, esc], [sh])
            cur_h = sh

        pos_slot = builder.add_state_pair((batch_size, max_seq_len), "int64", OTPLAN_STORAGE_AUTO_POS_IDS) if stateful_kv else -1
        eff_scale = float(1.0 / np.sqrt(float(head_dim)))

        for l_idx in range(n_layers):
            bp = f"blk.{l_idx}."
            ln1_w = plan_rms_w(f"{bp}attn_norm.weight", hidden_size)
            ln1_out = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
            builder.add_step(GOP_RMS_NORM, [cur_h, ln1_w], [ln1_out], iparams=[2, 1], fparams=[rms_eps])

            has_qkn = (f"{bp}attn_q_norm.weight" in arch and f"{bp}attn_k_norm.weight" in arch)
            if fuse_qkv_gateup:
                qkv_s = plan_gguf_linear(
                    [f"{bp}attn_q.weight", f"{bp}attn_k.weight", f"{bp}attn_v.weight"],
                    [f"{bp}attn_q.bias", f"{bp}attn_k.bias", f"{bp}attn_v.bias"],
                    ln1_out,
                )
                fused_qkv_layers += 1
                if has_qkn:
                    qr = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                    kr = builder.add_slot((batch_size, max_seq_len, kv_heads * head_dim), "float32")
                    v_s = builder.add_slot((batch_size, max_seq_len, kv_heads * head_dim), "float32")
                    builder.add_step(GOP_SPLIT_COLS, [qkv_s], [qr, kr, v_s], iparams=[q_heads * head_dim, kv_heads * head_dim, kv_heads * head_dim])
                    qnw = plan_rms_w(f"{bp}attn_q_norm.weight", head_dim)
                    knw = plan_rms_w(f"{bp}attn_k_norm.weight", head_dim)
                    qn = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                    kn = builder.add_slot((batch_size, max_seq_len, kv_heads * head_dim), "float32")
                    builder.add_step(GOP_RMS_NORM, [qr, qnw], [qn], iparams=[2, -1], fparams=[rms_eps])
                    builder.add_step(GOP_RMS_NORM, [kr, knw], [kn], iparams=[2, -1], fparams=[rms_eps])
                    q_s = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                    k_s = builder.add_slot((batch_size, max_seq_len, kv_heads * head_dim), "float32")
                    builder.add_step(GOP_ROTARY_EMBEDDING, [qn, cos_s, sin_s, pos_slot], [q_s], iparams=[q_heads, 0, 0])
                    builder.add_step(GOP_ROTARY_EMBEDDING, [kn, cos_s, sin_s, pos_slot], [k_s], iparams=[kv_heads, 0, 0])
                else:
                    q_s = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                    k_s = builder.add_slot((batch_size, max_seq_len, kv_heads * head_dim), "float32")
                    v_s = builder.add_slot((batch_size, max_seq_len, kv_heads * head_dim), "float32")
                    builder.add_step(GOP_QKV_ROPE_SPLIT, [qkv_s, cos_s, sin_s, pos_slot], [q_s, k_s, v_s], iparams=[q_heads, kv_heads, 0, 0])
            else:
                qr = plan_gguf_linear([f"{bp}attn_q.weight"], [f"{bp}attn_q.bias"], ln1_out)
                kr = plan_gguf_linear([f"{bp}attn_k.weight"], [f"{bp}attn_k.bias"], ln1_out)
                v_s = plan_gguf_linear([f"{bp}attn_v.weight"], [f"{bp}attn_v.bias"], ln1_out)
                if has_qkn:
                    qnw = plan_rms_w(f"{bp}attn_q_norm.weight", head_dim)
                    knw = plan_rms_w(f"{bp}attn_k_norm.weight", head_dim)
                    qn = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                    kn = builder.add_slot((batch_size, max_seq_len, kv_heads * head_dim), "float32")
                    builder.add_step(GOP_RMS_NORM, [qr, qnw], [qn], iparams=[2, -1], fparams=[rms_eps])
                    builder.add_step(GOP_RMS_NORM, [kr, knw], [kn], iparams=[2, -1], fparams=[rms_eps])
                    qr, kr = qn, kn
                q_s = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
                k_s = builder.add_slot((batch_size, max_seq_len, kv_heads * head_dim), "float32")
                builder.add_step(GOP_ROTARY_EMBEDDING, [qr, cos_s, sin_s, pos_slot], [q_s], iparams=[q_heads, 0, 0])
                builder.add_step(GOP_ROTARY_EMBEDDING, [kr, cos_s, sin_s, pos_slot], [k_s], iparams=[kv_heads, 0, 0])

            attn_out = builder.add_slot((batch_size, max_seq_len, q_heads * head_dim), "float32")
            if stateful_kv and kv_dt == "int8":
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
                    iparams=[q_heads, kv_heads, 1, -1, max_seq_len],
                    fparams=[eff_scale, attn_softcap],
                )
            elif stateful_kv and kv_dt in {"int4", "int4_hadamard"}:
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
                    iparams=[q_heads, kv_heads, 1, -1, max_seq_len, 1 if kv_dt == "int4_hadamard" else 0],
                    fparams=[eff_scale, attn_softcap],
                )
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
                    iparams=[q_heads, kv_heads, 1, -1, max_seq_len],
                    fparams=[eff_scale, attn_softcap],
                )
            else:
                builder.add_step(GOP_FLASH_ATTENTION, [q_s, k_s, v_s], [attn_out], iparams=[q_heads, kv_heads, 1, -1, 0], fparams=[eff_scale, attn_softcap])

            o_proj = plan_gguf_linear([f"{bp}attn_output.weight"], [f"{bp}attn_output.bias"], attn_out)
            h_mid = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
            builder.add_step(GOP_ADD, [cur_h, o_proj], [h_mid])

            ln2_w = plan_rms_w(f"{bp}ffn_norm.weight", hidden_size)
            ln2_out = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
            builder.add_step(GOP_RMS_NORM, [h_mid, ln2_w], [ln2_out], iparams=[2, 1], fparams=[rms_eps])

            ffn_act = builder.add_slot((batch_size, max_seq_len, inter_size), "float32")
            if fuse_qkv_gateup:
                gu_s = plan_gguf_linear([f"{bp}ffn_gate.weight", f"{bp}ffn_up.weight"], [f"{bp}ffn_gate.bias", f"{bp}ffn_up.bias"], ln2_out)
                fused_gateup_layers += 1
                if is_gemma:
                    builder.add_step(GOP_GEGLU, [gu_s, -1], [ffn_act], iparams=[1])
                else:
                    builder.add_step(GOP_SWIGLU, [gu_s, -1], [ffn_act], fparams=[1.0])
            else:
                gs = plan_gguf_linear([f"{bp}ffn_gate.weight"], [f"{bp}ffn_gate.bias"], ln2_out)
                us = plan_gguf_linear([f"{bp}ffn_up.weight"], [f"{bp}ffn_up.bias"], ln2_out)
                if is_gemma:
                    builder.add_step(GOP_GEGLU, [gs, us], [ffn_act], iparams=[1])
                else:
                    builder.add_step(GOP_SWIGLU, [gs, us], [ffn_act], fparams=[1.0])

            dn_out = plan_gguf_linear([f"{bp}ffn_down.weight"], [f"{bp}ffn_down.bias"], ffn_act)
            h_next = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
            builder.add_step(GOP_ADD, [h_mid, dn_out], [h_next])
            cur_h = h_next

        fn_w = plan_rms_w("output_norm.weight", hidden_size)
        norm_h = builder.add_slot((batch_size, max_seq_len, hidden_size), "float32")
        builder.add_step(GOP_RMS_NORM, [cur_h, fn_w], [norm_h], iparams=[2, 1], fparams=[rms_eps])

        eff_tail = int(logits_tail_k) if int(logits_tail_k) > 0 else 0
        lm_in = norm_h
        lm_seq = max_seq_len
        if eff_tail > 0 and max_seq_len > 1:
            lm_seq = min(max_seq_len, eff_tail)
            lm_in = builder.add_slot((batch_size, lm_seq, hidden_size), "float32")
            builder.add_step(GOP_SLICE_TAIL_TOKENS, [norm_h], [lm_in], iparams=[eff_tail, 1])

        if "output.weight" in arch:
            logits_s = plan_gguf_linear(["output.weight"], [None], lm_in)
        else:
            logits_s = builder.add_slot((batch_size, lm_seq, v_cnt), "float32")
            builder.add_step(GOP_MATMUL_TRANSB, [lm_in, emb_f16_s, -1], [logits_s])

        if final_softcap > 0.0:
            cap_c = builder.add_const_group([((1,), "float32")], lambda v=final_softcap: [np.array([v], dtype=np.float32)])[0]
            inv_c = builder.add_const_group([((1,), "float32")], lambda v=(1.0 / final_softcap): [np.array([v], dtype=np.float32)])[0]
            s1 = builder.add_slot((batch_size, lm_seq, v_cnt), "float32")
            s2 = builder.add_slot((batch_size, lm_seq, v_cnt), "float32")
            s3 = builder.add_slot((batch_size, lm_seq, v_cnt), "float32")
            builder.add_step(GOP_MUL, [logits_s, inv_c], [s1])
            builder.add_step(GOP_TANH, [s1], [s2])
            builder.add_step(GOP_MUL, [s2, cap_c], [s3])
            logits_s = s3

        builder.add_ext_output("logits", logits_s)
        plan_meta = builder.write_streaming_otplan(output_otplan_path)
        return {
            "architecture": arch_name,
            "num_layers": n_layers,
            "hidden_size": hidden_size,
            "vocab_size": v_cnt,
            "zero_loss_transcoded_tensors": zero_loss_tensors,
            "fused_qkv_layers": fused_qkv_layers,
            "fused_gateup_layers": fused_gateup_layers,
            "tokenizer": tok_meta,
            "otplan": plan_meta,
        }
