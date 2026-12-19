from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

import ctypes
import nn
from nn import CTensor, DTYPE_MAP, Tensor
from nn.operators.common import Ops
from nn.Operators import RMSNormalization, RotaryEmbedding, SwiGLU
from nn.arch_ops import FlashAttention, NSABlockSparseAttention
from nn.llm_ops import LogitsSampler, MatMulNBits, PagedAttention, PagedNSAAttention, PagedNSAKVInt4Attention
from nn.llm_tools import build_rope_cos_sin_cache, pack_weights_q4_k
from nn.otplan import _hash_token_block


class PagedKVCachePool:
    def __init__(
        self,
        num_blocks: int,
        kv_num_heads: int,
        block_size: int,
        head_dim: int,
        *,
        dtype: str = "float32",
    ):
        if num_blocks <= 0 or kv_num_heads <= 0 or block_size <= 0 or head_dim <= 0:
            raise ValueError("PagedKVCachePool dimensions must be positive")
        np_dt = np.float16 if dtype == "float16" else np.float32
        self.num_blocks = int(num_blocks)
        self.kv_num_heads = int(kv_num_heads)
        self.block_size = int(block_size)
        self.head_dim = int(head_dim)
        self.dtype = "float16" if dtype == "float16" else "float32"
        self.key_pool = np.zeros((self.num_blocks, self.kv_num_heads, self.block_size, self.head_dim), dtype=np_dt)
        self.value_pool = np.zeros((self.num_blocks, self.kv_num_heads, self.block_size, self.head_dim), dtype=np_dt)
        self.key_summary_pool = np.zeros((self.num_blocks, self.kv_num_heads, self.head_dim), dtype=np_dt)
        self.value_summary_pool = np.zeros((self.num_blocks, self.kv_num_heads, self.head_dim), dtype=np_dt)
        self._key_running_sum = np.zeros((self.num_blocks, self.kv_num_heads, self.head_dim), dtype=np.float32)
        self._value_running_sum = np.zeros((self.num_blocks, self.kv_num_heads, self.head_dim), dtype=np.float32)
        self._free_blocks: list[int] = list(range(self.num_blocks - 1, -1, -1))
        self.ref_counts = np.zeros((self.num_blocks,), dtype=np.int32)
        self._prefix_hash_to_block: dict[int, tuple[tuple[int, ...], int]] = {}
        self._block_to_hash: dict[int, int] = {}
        self._seq_tables: dict[int, list[int]] = {}
        self._seq_tokens: dict[int, list[int]] = {}
        self._next_seq_id = 1
        self.shared_block_hits = 0
        self.cow_forks = 0

    @property
    def free_block_count(self) -> int:
        return len(self._free_blocks)

    def _acquire_block(self) -> int:
        if not self._free_blocks:
            for bh, (_, bid) in list(self._prefix_hash_to_block.items()):
                if self.ref_counts[bid] == 0:
                    del self._prefix_hash_to_block[bh]
                    self._block_to_hash.pop(bid, None)
        if not self._free_blocks:
            raise RuntimeError("PagedKVCachePool exhausted all physical KV blocks")
        bid = self._free_blocks.pop()
        old_h = self._block_to_hash.pop(bid, None)
        if old_h is not None:
            self._prefix_hash_to_block.pop(old_h, None)
        self.ref_counts[bid] = 1
        self._key_running_sum[bid].fill(0.0)
        self._value_running_sum[bid].fill(0.0)
        self.key_summary_pool[bid].fill(0)
        self.value_summary_pool[bid].fill(0)
        return bid

    def _release_block(self, bid: int) -> None:
        if self.ref_counts[bid] > 0:
            self.ref_counts[bid] -= 1
            if self.ref_counts[bid] == 0:
                self._free_blocks.append(bid)

    def allocate_sequence(self) -> int:
        sid = self._next_seq_id
        self._next_seq_id += 1
        self._seq_tables[sid] = []
        self._seq_tokens[sid] = []
        return sid

    def fork_sequence(self, parent_seq_id: int) -> int:
        sid = self.allocate_sequence()
        p_tbl = self._seq_tables[parent_seq_id]
        p_toks = self._seq_tokens[parent_seq_id]
        for bid in p_tbl:
            self.ref_counts[bid] += 1
        self._seq_tables[sid] = list(p_tbl)
        self._seq_tokens[sid] = list(p_toks)
        return sid

    def match_shared_prefix(self, seq_id: int, prompt_ids: list[int]) -> int:
        tbl = self._seq_tables[seq_id]
        toks_acc = self._seq_tokens[seq_id]
        if tbl or toks_acc:
            return 0
        max_full_blocks = max(0, (len(prompt_ids) - 1) // self.block_size)
        h = 0
        matched_tokens = 0
        for bi in range(max_full_blocks):
            s = bi * self.block_size
            e = s + self.block_size
            blk_toks = tuple(int(t) for t in prompt_ids[s:e])
            h = _hash_token_block(h, blk_toks)
            hit = self._prefix_hash_to_block.get(h)
            if hit is None or hit[0] != tuple(int(t) for t in prompt_ids[:e]):
                break
            bid = hit[1]
            if self.ref_counts[bid] == 0:
                if bid in self._free_blocks:
                    self._free_blocks.remove(bid)
                else:
                    break
            self.ref_counts[bid] += 1
            tbl.append(bid)
            toks_acc.extend(blk_toks)
            matched_tokens = e
            self.shared_block_hits += 1
        return matched_tokens

    def _register_full_blocks(self, seq_id: int) -> None:
        tbl = self._seq_tables[seq_id]
        toks = self._seq_tokens[seq_id]
        n_full = len(toks) // self.block_size
        h = 0
        for bi in range(n_full):
            s = bi * self.block_size
            e = s + self.block_size
            h = _hash_token_block(h, tuple(toks[s:e]))
            bid = tbl[bi]
            if h not in self._prefix_hash_to_block:
                self._prefix_hash_to_block[h] = (tuple(toks[:e]), bid)
                self._block_to_hash[bid] = h

    def append_tokens_kv(self, seq_id: int, token_ids: list[int], k_seq: np.ndarray, v_seq: np.ndarray) -> None:
        tbl = self._seq_tables[seq_id]
        toks = self._seq_tokens[seq_id]
        n_new = len(token_ids)
        if k_seq.shape != (self.kv_num_heads, n_new, self.head_dim):
            raise ValueError(f"Expected k_seq {(self.kv_num_heads, n_new, self.head_dim)}, got {k_seq.shape}")
        for ti in range(n_new):
            cur_len = len(toks)
            lb = cur_len // self.block_size
            bo = cur_len % self.block_size
            if lb >= len(tbl):
                tbl.append(self._acquire_block())
            elif self.ref_counts[tbl[lb]] > 1:
                old_b = tbl[lb]
                new_b = self._acquire_block()
                self.key_pool[new_b, :, :bo, :] = self.key_pool[old_b, :, :bo, :]
                self.value_pool[new_b, :, :bo, :] = self.value_pool[old_b, :, :bo, :]
                if bo > 0:
                    self._key_running_sum[new_b] = np.sum(self.key_pool[old_b, :, :bo, :].astype(np.float32), axis=1)
                    self._value_running_sum[new_b] = np.sum(self.value_pool[old_b, :, :bo, :].astype(np.float32), axis=1)
                self._release_block(old_b)
                tbl[lb] = new_b
                self.cow_forks += 1
            pblk = tbl[lb]
            old_h = self._block_to_hash.pop(pblk, None)
            if old_h is not None:
                self._prefix_hash_to_block.pop(old_h, None)
            k_tok = k_seq[:, ti, :]
            v_tok = v_seq[:, ti, :]
            self.key_pool[pblk, :, bo, :] = k_tok
            self.value_pool[pblk, :, bo, :] = v_tok
            if bo == 0:
                self._key_running_sum[pblk] = k_tok.astype(np.float32)
                self._value_running_sum[pblk] = v_tok.astype(np.float32)
            else:
                self._key_running_sum[pblk] += k_tok.astype(np.float32)
                self._value_running_sum[pblk] += v_tok.astype(np.float32)
            inv_cnt = np.float32(1.0 / float(bo + 1))
            self.key_summary_pool[pblk] = (self._key_running_sum[pblk] * inv_cnt).astype(self.key_summary_pool.dtype)
            self.value_summary_pool[pblk] = (self._value_running_sum[pblk] * inv_cnt).astype(self.value_summary_pool.dtype)
            toks.append(int(token_ids[ti]))
        self._register_full_blocks(seq_id)

    def free_sequence(self, seq_id: int) -> None:
        tbl = self._seq_tables.pop(seq_id, None)
        self._seq_tokens.pop(seq_id, None)
        if tbl is not None:
            for bid in tbl:
                self._release_block(bid)

    def context_len(self, seq_id: int) -> int:
        return len(self._seq_tokens[seq_id])

    def build_batch_tables(self, seq_ids: list[int]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        b = len(seq_ids)
        max_blks = max(1, max(len(self._seq_tables[sid]) for sid in seq_ids))
        bt = np.zeros((b, max_blks), dtype=np.int32)
        cl = np.zeros((b,), dtype=np.int32)
        for idx, sid in enumerate(seq_ids):
            t_list = self._seq_tables[sid]
            if t_list:
                bt[idx, : len(t_list)] = np.asarray(t_list, dtype=np.int32)
            cl[idx] = len(self._seq_tokens[sid])
        kc_t = Tensor(*self.key_pool.shape, dtype=self.dtype, data=self.key_pool)
        vc_t = Tensor(*self.value_pool.shape, dtype=self.dtype, data=self.value_pool)
        bt_t = Tensor(*bt.shape, dtype="int32", data=bt)
        cl_t = Tensor(*cl.shape, dtype="int32", data=cl)
        return kc_t, vc_t, bt_t, cl_t

    def build_batch_tables_with_summaries(self, seq_ids: list[int]) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        kc_t, vc_t, bt_t, cl_t = self.build_batch_tables(seq_ids)
        ks_t = Tensor(*self.key_summary_pool.shape, dtype=self.dtype, data=self.key_summary_pool)
        vs_t = Tensor(*self.value_summary_pool.shape, dtype=self.dtype, data=self.value_summary_pool)
        return kc_t, vc_t, bt_t, cl_t, ks_t, vs_t




class HadamardINT4PagedKVCachePool:
    def __init__(
        self,
        num_blocks: int,
        kv_num_heads: int,
        block_size: int,
        head_dim: int,
        *,
        quant_group_size: int = 128,
        use_hadamard: bool = True,
        scale_dtype: str = "float16",
        summary_dtype: str = "float16",
        maintain_value_summary: bool = False,
    ):
        if num_blocks <= 0 or kv_num_heads <= 0 or block_size <= 0 or head_dim <= 0:
            raise ValueError("HadamardINT4PagedKVCachePool dimensions must be positive")
        self.num_blocks = int(num_blocks)
        self.kv_num_heads = int(kv_num_heads)
        self.block_size = int(block_size)
        self.head_dim = int(head_dim)
        self.packed_dim = (self.head_dim + 1) // 2
        eff_grp = self.head_dim if int(quant_group_size) <= 0 else min(self.head_dim, int(quant_group_size))
        self.num_groups = max(1, (self.head_dim + eff_grp - 1) // eff_grp)
        self.quant_group_size = (self.head_dim + self.num_groups - 1) // self.num_groups
        self.use_hadamard = bool(use_hadamard)
        self.scale_dtype = "float16" if scale_dtype == "float16" else "float32"
        self.summary_dtype = "float16" if summary_dtype == "float16" else "float32"
        self.maintain_value_summary = bool(maintain_value_summary)
        sc_np = np.float16 if self.scale_dtype == "float16" else np.float32
        sum_np = np.float16 if self.summary_dtype == "float16" else np.float32

        self.key_pool_i4 = np.zeros((self.num_blocks, self.kv_num_heads, self.block_size, self.packed_dim), dtype=np.uint8)
        self.value_pool_i4 = np.zeros((self.num_blocks, self.kv_num_heads, self.block_size, self.packed_dim), dtype=np.uint8)
        self.key_scales = np.zeros((self.num_blocks, self.kv_num_heads, self.block_size, self.num_groups), dtype=sc_np)
        self.value_scales = np.zeros((self.num_blocks, self.kv_num_heads, self.block_size, self.num_groups), dtype=sc_np)
        self.key_summary_pool = np.zeros((self.num_blocks, self.kv_num_heads, self.head_dim), dtype=sum_np)
        self.value_summary_pool = np.zeros((self.num_blocks, self.kv_num_heads, self.head_dim), dtype=sum_np)
        self._key_running_sum = np.zeros((self.num_blocks, self.kv_num_heads, self.head_dim), dtype=np.float32)
        self._value_running_sum = np.zeros((self.num_blocks, self.kv_num_heads, self.head_dim), dtype=np.float32)

        self._free_blocks: list[int] = list(range(self.num_blocks - 1, -1, -1))
        self.ref_counts = np.zeros((self.num_blocks,), dtype=np.int32)
        self._prefix_hash_to_block: dict[int, tuple[tuple[int, ...], int]] = {}
        self._block_to_hash: dict[int, int] = {}
        self._seq_tables: dict[int, list[int]] = {}
        self._seq_tokens: dict[int, list[int]] = {}
        self._next_seq_id = 1
        self.shared_block_hits = 0
        self.cow_forks = 0

        self._lib = Ops._get_lib()
        if self._lib is None or not hasattr(self._lib, "paged_kv_int4_pack_tokens_forward"):
            raise RuntimeError("HadamardINT4PagedKVCachePool requires compiled tensor_ops.so")
        self._lib.paged_kv_int4_pack_tokens_forward.argtypes = [
            ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
            ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
            ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
            ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
            ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
            ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
            ctypes.c_int,
        ]
        self._lib.paged_kv_int4_pack_tokens_forward.restype = None
        self._lib.paged_kv_int4_dequant_tokens_forward.argtypes = [
            ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
            ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
            ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
            ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
            ctypes.c_int, ctypes.c_int,
        ]
        self._lib.paged_kv_int4_dequant_tokens_forward.restype = None

    @staticmethod
    def _as_ctensor(arr: np.ndarray, logical_dt: str):
        shp_arr = (ctypes.c_int * arr.ndim)(*[int(d) for d in arr.shape])
        ct = CTensor(int(arr.ctypes.data), shp_arr, int(arr.ndim), int(arr.size), int(DTYPE_MAP[logical_dt]))
        return ct, shp_arr

    @property
    def free_block_count(self) -> int:
        return len(self._free_blocks)

    def page_bytes_breakdown(self) -> dict:
        sc_eb = 2 if self.scale_dtype == "float16" else 4
        sum_eb = 2 if self.summary_dtype == "float16" else 4
        kv_i4_b = 2 * self.kv_num_heads * self.block_size * self.packed_dim
        scales_b = 2 * self.kv_num_heads * self.block_size * self.num_groups * sc_eb
        ksum_b = self.kv_num_heads * self.head_dim * sum_eb
        vsum_b = (self.kv_num_heads * self.head_dim * sum_eb) if self.maintain_value_summary else 0
        tot_i4_page = kv_i4_b + scales_b + ksum_b + vsum_b
        fp16_raw_page = 2 * self.kv_num_heads * self.block_size * self.head_dim * 2
        fp16_nsa_page = fp16_raw_page + self.kv_num_heads * self.head_dim * 2 * (2 if self.maintain_value_summary else 1)
        fp32_raw_page = 2 * self.kv_num_heads * self.block_size * self.head_dim * 4
        return {
            "int4_kv_payload_bytes_per_page": kv_i4_b,
            "scale_bytes_per_page": scales_b,
            "summary_bytes_per_page": ksum_b + vsum_b,
            "total_int4_resident_bytes_per_page": tot_i4_page,
            "fp16_dense_bytes_per_page": fp16_raw_page,
            "fp16_nsa_bytes_per_page": fp16_nsa_page,
            "fp32_dense_bytes_per_page": fp32_raw_page,
            "raw_kv_compression_vs_fp16": round(float(fp16_raw_page) / float(kv_i4_b), 4),
            "kv_plus_scale_compression_vs_fp16": round(float(fp16_raw_page) / float(kv_i4_b + scales_b), 4),
            "total_pool_capacity_gain_vs_fp16_nsa": round(float(fp16_nsa_page) / float(tot_i4_page), 4),
            "total_pool_capacity_gain_vs_fp16_dense": round(float(fp16_raw_page) / float(tot_i4_page), 4),
            "total_pool_capacity_gain_vs_fp32_dense": round(float(fp32_raw_page) / float(tot_i4_page), 4),
        }

    def capacity_report(self, budget_bytes: int = 64 * 1024 * 1024) -> dict:
        bd = self.page_bytes_breakdown()
        b_int4 = bd["total_int4_resident_bytes_per_page"]
        b_i4_kv_sc = bd["int4_kv_payload_bytes_per_page"] + bd["scale_bytes_per_page"]
        b_fp16_nsa = bd["fp16_nsa_bytes_per_page"]
        b_fp16_dns = bd["fp16_dense_bytes_per_page"]
        b_fp32_dns = bd["fp32_dense_bytes_per_page"]
        p_int4 = int(budget_bytes // b_int4)
        p_i4_raw = int(budget_bytes // bd["int4_kv_payload_bytes_per_page"])
        p_fp16_nsa = int(budget_bytes // b_fp16_nsa)
        p_fp16_dns = int(budget_bytes // b_fp16_dns)
        p_fp32_dns = int(budget_bytes // b_fp32_dns)
        return {
            **bd,
            "budget_bytes": int(budget_bytes),
            "max_pages_int4_nsa": p_int4,
            "max_tokens_int4_nsa": p_int4 * self.block_size,
            "max_tokens_int4_raw_payload": p_i4_raw * self.block_size,
            "max_pages_fp16_nsa": p_fp16_nsa,
            "max_tokens_fp16_nsa": p_fp16_nsa * self.block_size,
            "max_pages_fp16_dense": p_fp16_dns,
            "max_tokens_fp16_dense": p_fp16_dns * self.block_size,
            "max_pages_fp32_dense": p_fp32_dns,
            "max_tokens_fp32_dense": p_fp32_dns * self.block_size,
            "kv_plus_scale_bytes_per_page": b_i4_kv_sc,
        }

    def _acquire_block(self) -> int:
        if not self._free_blocks:
            for bh, (_, bid) in list(self._prefix_hash_to_block.items()):
                if self.ref_counts[bid] == 0:
                    del self._prefix_hash_to_block[bh]
                    self._block_to_hash.pop(bid, None)
        if not self._free_blocks:
            raise RuntimeError("HadamardINT4PagedKVCachePool exhausted all physical KV blocks")
        bid = self._free_blocks.pop()
        old_h = self._block_to_hash.pop(bid, None)
        if old_h is not None:
            self._prefix_hash_to_block.pop(old_h, None)
        self.ref_counts[bid] = 1
        self._key_running_sum[bid].fill(0.0)
        self._value_running_sum[bid].fill(0.0)
        self.key_summary_pool[bid].fill(0)
        self.value_summary_pool[bid].fill(0)
        return bid

    def _release_block(self, bid: int) -> None:
        if self.ref_counts[bid] > 0:
            self.ref_counts[bid] -= 1
            if self.ref_counts[bid] == 0:
                self._free_blocks.append(bid)

    def allocate_sequence(self) -> int:
        sid = self._next_seq_id
        self._next_seq_id += 1
        self._seq_tables[sid] = []
        self._seq_tokens[sid] = []
        return sid

    def fork_sequence(self, parent_seq_id: int) -> int:
        sid = self.allocate_sequence()
        p_tbl = self._seq_tables[parent_seq_id]
        p_toks = self._seq_tokens[parent_seq_id]
        for bid in p_tbl:
            self.ref_counts[bid] += 1
        self._seq_tables[sid] = list(p_tbl)
        self._seq_tokens[sid] = list(p_toks)
        return sid

    def match_shared_prefix(self, seq_id: int, prompt_ids: list[int]) -> int:
        tbl = self._seq_tables[seq_id]
        toks_acc = self._seq_tokens[seq_id]
        if tbl or toks_acc:
            return 0
        max_full_blocks = max(0, (len(prompt_ids) - 1) // self.block_size)
        h = 0
        matched_tokens = 0
        for bi in range(max_full_blocks):
            s = bi * self.block_size
            e = s + self.block_size
            blk_toks = tuple(int(t) for t in prompt_ids[s:e])
            h = _hash_token_block(h, blk_toks)
            hit = self._prefix_hash_to_block.get(h)
            if hit is None or hit[0] != tuple(int(t) for t in prompt_ids[:e]):
                break
            bid = hit[1]
            if self.ref_counts[bid] == 0:
                if bid in self._free_blocks:
                    self._free_blocks.remove(bid)
                else:
                    break
            self.ref_counts[bid] += 1
            tbl.append(bid)
            toks_acc.extend(blk_toks)
            matched_tokens = e
            self.shared_block_hits += 1
        return matched_tokens

    def _register_full_blocks(self, seq_id: int) -> None:
        tbl = self._seq_tables[seq_id]
        toks = self._seq_tokens[seq_id]
        n_full = len(toks) // self.block_size
        h = 0
        for bi in range(n_full):
            s = bi * self.block_size
            e = s + self.block_size
            h = _hash_token_block(h, tuple(toks[s:e]))
            bid = tbl[bi]
            if h not in self._prefix_hash_to_block:
                self._prefix_hash_to_block[h] = (tuple(toks[:e]), bid)
                self._block_to_hash[bid] = h

    def _dequant_block_slots(self, bids: np.ndarray, bos: np.ndarray, *, inverse_hadamard: bool) -> tuple[np.ndarray, np.ndarray]:
        n_t = int(bids.shape[0])
        ko = np.empty((self.kv_num_heads, n_t, self.head_dim), dtype=np.float32)
        vo = np.empty((self.kv_num_heads, n_t, self.head_dim), dtype=np.float32)
        if n_t == 0:
            return ko, vo
        ckp, s1 = self._as_ctensor(self.key_pool_i4, "uint8")
        cvp, s2 = self._as_ctensor(self.value_pool_i4, "uint8")
        cks, s3 = self._as_ctensor(self.key_scales, self.scale_dtype)
        cvs, s4 = self._as_ctensor(self.value_scales, self.scale_dtype)
        cbid, s5 = self._as_ctensor(bids, "int32")
        cbo, s6 = self._as_ctensor(bos, "int32")
        cko, s7 = self._as_ctensor(ko, "float32")
        cvo, s8 = self._as_ctensor(vo, "float32")
        _ = (s1, s2, s3, s4, s5, s6, s7, s8)
        self._lib.paged_kv_int4_dequant_tokens_forward(
            ctypes.byref(ckp), ctypes.byref(cvp), ctypes.byref(cks), ctypes.byref(cvs),
            ctypes.byref(cbid), ctypes.byref(cbo), ctypes.byref(cko), ctypes.byref(cvo),
            ctypes.c_int(1 if self.use_hadamard else 0), ctypes.c_int(1 if inverse_hadamard else 0),
        )
        return ko, vo

    def append_tokens_kv(self, seq_id: int, token_ids: list[int], k_seq: np.ndarray, v_seq: np.ndarray) -> None:
        tbl = self._seq_tables[seq_id]
        toks = self._seq_tokens[seq_id]
        n_new = len(token_ids)
        if n_new == 0:
            return
        if k_seq.shape != (self.kv_num_heads, n_new, self.head_dim) or v_seq.shape != (self.kv_num_heads, n_new, self.head_dim):
            raise ValueError(f"Expected k_seq/v_seq {(self.kv_num_heads, n_new, self.head_dim)}, got {k_seq.shape} / {v_seq.shape}")
        bids = np.empty((n_new,), dtype=np.int32)
        bos = np.empty((n_new,), dtype=np.int32)
        for ti in range(n_new):
            cur_len = len(toks)
            lb = cur_len // self.block_size
            bo = cur_len % self.block_size
            if lb >= len(tbl):
                tbl.append(self._acquire_block())
            elif self.ref_counts[tbl[lb]] > 1:
                old_b = tbl[lb]
                new_b = self._acquire_block()
                if bo > 0:
                    self.key_pool_i4[new_b, :, :bo, :] = self.key_pool_i4[old_b, :, :bo, :]
                    self.value_pool_i4[new_b, :, :bo, :] = self.value_pool_i4[old_b, :, :bo, :]
                    self.key_scales[new_b, :, :bo, :] = self.key_scales[old_b, :, :bo, :]
                    self.value_scales[new_b, :, :bo, :] = self.value_scales[old_b, :, :bo, :]
                    f_bids = np.full((bo,), old_b, dtype=np.int32)
                    f_bos = np.arange(bo, dtype=np.int32)
                    dq_k, dq_v = self._dequant_block_slots(f_bids, f_bos, inverse_hadamard=False)
                    self._key_running_sum[new_b] = np.sum(dq_k, axis=1)
                    self._value_running_sum[new_b] = np.sum(dq_v, axis=1)
                self._release_block(old_b)
                tbl[lb] = new_b
                self.cow_forks += 1
            pblk = tbl[lb]
            old_h = self._block_to_hash.pop(pblk, None)
            if old_h is not None:
                self._prefix_hash_to_block.pop(old_h, None)
            bids[ti] = pblk
            bos[ti] = bo
            toks.append(int(token_ids[ti]))

        k_c = np.ascontiguousarray(k_seq, dtype=np.float32)
        v_c = np.ascontiguousarray(v_seq, dtype=np.float32)
        ck, s1 = self._as_ctensor(k_c, "float32")
        cv, s2 = self._as_ctensor(v_c, "float32")
        ckp, s3 = self._as_ctensor(self.key_pool_i4, "uint8")
        cvp, s4 = self._as_ctensor(self.value_pool_i4, "uint8")
        cks, s5 = self._as_ctensor(self.key_scales, self.scale_dtype)
        cvs, s6 = self._as_ctensor(self.value_scales, self.scale_dtype)
        ckr, s7 = self._as_ctensor(self._key_running_sum, "float32")
        cvr, s8 = self._as_ctensor(self._value_running_sum, "float32")
        cksum, s9 = self._as_ctensor(self.key_summary_pool, self.summary_dtype)
        cvsum, s10 = self._as_ctensor(self.value_summary_pool, self.summary_dtype)
        cbid, s11 = self._as_ctensor(bids, "int32")
        cbo, s12 = self._as_ctensor(bos, "int32")
        _ = (s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12)
        self._lib.paged_kv_int4_pack_tokens_forward(
            ctypes.byref(ck), ctypes.byref(cv),
            ctypes.byref(ckp), ctypes.byref(cvp),
            ctypes.byref(cks), ctypes.byref(cvs),
            ctypes.byref(ckr), ctypes.byref(cvr),
            ctypes.byref(cksum), ctypes.byref(cvsum),
            ctypes.byref(cbid), ctypes.byref(cbo),
            ctypes.c_int(1 if self.use_hadamard else 0),
        )
        self._register_full_blocks(seq_id)

    def dequantize_sequence_kv(self, seq_id: int, max_tokens: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        total = len(self._seq_tokens[seq_id])
        cnt = total if max_tokens is None else min(total, int(max_tokens))
        tbl = self._seq_tables[seq_id]
        idx = np.arange(cnt, dtype=np.int32)
        bids = np.asarray([tbl[int(i) // self.block_size] for i in idx], dtype=np.int32)
        bos = (idx % self.block_size).astype(np.int32)
        ko, vo = self._dequant_block_slots(bids, bos, inverse_hadamard=True)
        return ko[None, :, :, :], vo[None, :, :, :]

    def free_sequence(self, seq_id: int) -> None:
        tbl = self._seq_tables.pop(seq_id, None)
        self._seq_tokens.pop(seq_id, None)
        if tbl is not None:
            for bid in tbl:
                self._release_block(bid)

    def context_len(self, seq_id: int) -> int:
        return len(self._seq_tokens[seq_id])

    def build_batch_tables_int4(
        self, seq_ids: list[int]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        b = len(seq_ids)
        max_blks = max(1, max(len(self._seq_tables[sid]) for sid in seq_ids))
        bt = np.zeros((b, max_blks), dtype=np.int32)
        cl = np.zeros((b,), dtype=np.int32)
        for idx, sid in enumerate(seq_ids):
            t_list = self._seq_tables[sid]
            if t_list:
                bt[idx, : len(t_list)] = np.asarray(t_list, dtype=np.int32)
            cl[idx] = len(self._seq_tokens[sid])
        kc_t = Tensor(*self.key_pool_i4.shape, dtype="uint8", data=self.key_pool_i4)
        vc_t = Tensor(*self.value_pool_i4.shape, dtype="uint8", data=self.value_pool_i4)
        ks_t = Tensor(*self.key_scales.shape, dtype=self.scale_dtype, data=self.key_scales)
        vs_t = Tensor(*self.value_scales.shape, dtype=self.scale_dtype, data=self.value_scales)
        bt_t = Tensor(*bt.shape, dtype="int32", data=bt)
        cl_t = Tensor(*cl.shape, dtype="int32", data=cl)
        ksum_t = Tensor(*self.key_summary_pool.shape, dtype=self.summary_dtype, data=self.key_summary_pool)
        vsum_t = Tensor(*self.value_summary_pool.shape, dtype=self.summary_dtype, data=self.value_summary_pool)
        return kc_t, vc_t, ks_t, vs_t, bt_t, cl_t, ksum_t, vsum_t


@dataclass
class ContinuousBatchRequest:
    request_id: str
    prompt_ids: list[int]
    max_new_tokens: int
    stop_token_ids: set[int] = field(default_factory=set)
    temperature: float = 0.0
    top_k: int = 1
    top_p: float = 1.0
    grammar_constraint: object | None = None
    generated_ids: list[int] = field(default_factory=list)
    cached_prefix_tokens: int = 0
    prefilled: bool = False
    finished: bool = False
    finish_reason: str = ""
    pending_token: int = 0
    seq_ids_per_layer: list[int] = field(default_factory=list)


class ContinuousBatchEngine:
    def __init__(
        self,
        model_weights: dict[str, np.ndarray],
        config: dict,
        *,
        num_kv_blocks: int = 128,
        block_size: int = 8,
        max_batch_size: int = 16,
        kv_dtype: str = "float32",
        quantize_weights: bool = True,
        attn_mode: str = "full",
        nsa_top_k_blocks: int = 4,
        nsa_init_blocks: int = 1,
        nsa_window_tokens: int = 128,
        nsa_tc_mode: str = "auto",
        kv_quant_group_size: int = 128,
        kv_use_hadamard: bool = True,
    ):
        self.hidden_size = int(config["hidden_size"])
        self.inter_size = int(config["intermediate_size"])
        self.num_layers = int(config["num_hidden_layers"])
        self.q_heads = int(config["num_attention_heads"])
        self.kv_heads = int(config.get("num_key_value_heads", self.q_heads))
        self.head_dim = self.hidden_size // self.q_heads
        self.vocab_size = int(config["vocab_size"])
        self.rms_eps = float(config.get("rms_norm_eps", 1e-5))
        self.max_pos = int(config.get("max_position_embeddings", 512))
        self.max_batch_size = int(max_batch_size)
        self.block_size = int(block_size)

        self.embed_w = np.ascontiguousarray(model_weights["model.embed_tokens.weight"], dtype=np.float32)
        self.final_norm_w = Tensor(self.hidden_size, dtype="float32", data=np.ascontiguousarray(model_weights["model.norm.weight"], dtype=np.float32))
        lm_w = np.ascontiguousarray(model_weights.get("lm_head.weight", self.embed_w), dtype=np.float32)
        self.lm_head_kn = np.ascontiguousarray(lm_w.T, dtype=np.float32)

        cos_t, sin_t = build_rope_cos_sin_cache(self.max_pos, self.head_dim, base=float(config.get("rope_theta", 10000.0)))
        self.cos_t = cos_t
        self.sin_t = sin_t

        self.rms_op = RMSNormalization(["x", "s"], ["y"], axis=-1, epsilon=self.rms_eps)
        self.rope_q = RotaryEmbedding(["x", "c", "s", "p"], ["y"], num_heads=self.q_heads)
        self.rope_k = RotaryEmbedding(["x", "c", "s", "p"], ["y"], num_heads=self.kv_heads)
        raw_am = str(attn_mode).strip().lower()
        if raw_am in {"nsa_int4", "int4_nsa", "hadamard_int4_nsa", "paged_nsa_int4"}:
            self.attn_mode = "nsa_int4"
        elif raw_am in {"nsa", "nsa_block_sparse", "block_sparse"}:
            self.attn_mode = "nsa_block_sparse"
        else:
            self.attn_mode = "full"

        if self.attn_mode == "nsa_int4":
            self.fa_prefill = NSABlockSparseAttention(
                ["q", "k", "v"], ["y"], q_num_heads=self.q_heads, kv_num_heads=self.kv_heads, is_causal=1,
                block_size=max(16, self.block_size), top_k_blocks=nsa_top_k_blocks, init_blocks=nsa_init_blocks,
                local_window_tokens=nsa_window_tokens, tc_mode=nsa_tc_mode,
            )
            self.paged_attn = PagedNSAKVInt4Attention(
                ["q", "kc", "vc", "ks_sc", "vs_sc", "bt", "cl", "ks", "vs"], ["y"],
                q_num_heads=self.q_heads, kv_num_heads=self.kv_heads, is_causal=1,
                top_k_blocks=nsa_top_k_blocks, init_blocks=nsa_init_blocks,
                local_window_tokens=nsa_window_tokens, tc_mode=nsa_tc_mode,
                use_hadamard=1 if kv_use_hadamard else 0, value_head_dim=self.head_dim,
            )
        elif self.attn_mode == "nsa_block_sparse":
            self.fa_prefill = NSABlockSparseAttention(
                ["q", "k", "v"], ["y"], q_num_heads=self.q_heads, kv_num_heads=self.kv_heads, is_causal=1,
                block_size=max(16, self.block_size), top_k_blocks=nsa_top_k_blocks, init_blocks=nsa_init_blocks,
                local_window_tokens=nsa_window_tokens, tc_mode=nsa_tc_mode,
            )
            self.paged_attn = PagedNSAAttention(
                ["q", "kc", "vc", "bt", "cl", "ks", "vs"], ["y"], q_num_heads=self.q_heads, kv_num_heads=self.kv_heads,
                is_causal=1, top_k_blocks=nsa_top_k_blocks, init_blocks=nsa_init_blocks,
                local_window_tokens=nsa_window_tokens, tc_mode=nsa_tc_mode,
            )
        else:
            self.fa_prefill = FlashAttention(["q", "k", "v"], ["y"], q_num_heads=self.q_heads, kv_num_heads=self.kv_heads, is_causal=1)
            self.paged_attn = PagedAttention(["q", "kc", "vc", "bt", "cl"], ["y"], q_num_heads=self.q_heads, kv_num_heads=self.kv_heads, is_causal=1)
        self.swiglu_op = SwiGLU(["gu"], ["y"])
        self.sampler_op = LogitsSampler(["l"], ["o"], top_k=1, temperature=0.0)

        if self.attn_mode == "nsa_int4":
            self.kv_pools = [
                HadamardINT4PagedKVCachePool(
                    num_kv_blocks, self.kv_heads, block_size, self.head_dim,
                    quant_group_size=kv_quant_group_size, use_hadamard=kv_use_hadamard,
                )
                for _ in range(self.num_layers)
            ]
        else:
            self.kv_pools = [
                PagedKVCachePool(num_kv_blocks, self.kv_heads, block_size, self.head_dim, dtype=kv_dtype)
                for _ in range(self.num_layers)
            ]

        self.layers = []
        self._quantized = bool(quantize_weights and self.hidden_size % 256 == 0 and self.inter_size % 256 == 0)
        for l_idx in range(self.num_layers):
            pfx = f"model.layers.{l_idx}."
            q_w = model_weights[pfx + "self_attn.q_proj.weight"]
            k_w = model_weights[pfx + "self_attn.k_proj.weight"]
            v_w = model_weights[pfx + "self_attn.v_proj.weight"]
            o_w = model_weights[pfx + "self_attn.o_proj.weight"]
            g_w = model_weights[pfx + "mlp.gate_proj.weight"]
            u_w = model_weights[pfx + "mlp.up_proj.weight"]
            d_w = model_weights[pfx + "mlp.down_proj.weight"]
            qkv_kn = np.ascontiguousarray(np.concatenate([q_w, k_w, v_w], axis=0).T, dtype=np.float32)
            o_kn = np.ascontiguousarray(o_w.T, dtype=np.float32)
            gu_kn = np.ascontiguousarray(np.concatenate([g_w, u_w], axis=0).T, dtype=np.float32)
            d_kn = np.ascontiguousarray(d_w.T, dtype=np.float32)

            layer_entry = {
                "ln1": Tensor(self.hidden_size, dtype="float32", data=np.ascontiguousarray(model_weights[pfx + "input_layernorm.weight"], dtype=np.float32)),
                "ln2": Tensor(self.hidden_size, dtype="float32", data=np.ascontiguousarray(model_weights[pfx + "post_attention_layernorm.weight"], dtype=np.float32)),
            }
            if self._quantized:
                for tag, w_kn in (("qkv", qkv_kn), ("o", o_kn), ("gu", gu_kn), ("d", d_kn)):
                    bq, sc = pack_weights_q4_k(w_kn)
                    layer_entry[tag] = (
                        MatMulNBits(["a", "b", "s"], ["y"], K=w_kn.shape[0], N=w_kn.shape[1], block_size=256, bits=4),
                        Tensor(*bq.shape, dtype="uint8", data=bq),
                        Tensor(*sc.shape, dtype="uint8", data=sc),
                    )
            else:
                for tag, w_kn in (("qkv", qkv_kn), ("o", o_kn), ("gu", gu_kn), ("d", d_kn)):
                    layer_entry[tag] = w_kn
            self.layers.append(layer_entry)

        self._waiting: list[ContinuousBatchRequest] = []
        self._active: list[ContinuousBatchRequest] = []
        self._completed: dict[str, ContinuousBatchRequest] = {}
        self.decode_batch_steps = 0
        self.max_observed_batch_size = 0

    def _linear(self, x_arr: np.ndarray, spec) -> np.ndarray:
        if self._quantized:
            op, bq_t, sc_t = spec
            xt = Tensor(*x_arr.shape, dtype="float32", data=np.ascontiguousarray(x_arr, dtype=np.float32))
            return op.forward(xt, bq_t, sc_t)["tensor"].data
        return np.ascontiguousarray(x_arr @ spec, dtype=np.float32)

    def _rmsnorm(self, x_arr: np.ndarray, w_t: Tensor) -> np.ndarray:
        xt = Tensor(*x_arr.shape, dtype="float32", data=np.ascontiguousarray(x_arr, dtype=np.float32))
        return self.rms_op.forward(xt, w_t)["tensor"].data

    def add_request(
        self,
        request_id: str,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 16,
        stop_token_ids: set[int] | None = None,
        temperature: float = 0.0,
        top_k: int = 1,
        top_p: float = 1.0,
        grammar_constraint=None,
    ) -> ContinuousBatchRequest:
        if not prompt_ids:
            raise ValueError("prompt_ids cannot be empty")
        req = ContinuousBatchRequest(
            request_id=str(request_id),
            prompt_ids=[int(t) for t in prompt_ids],
            max_new_tokens=max(1, int(max_new_tokens)),
            stop_token_ids=set(stop_token_ids or ()),
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=float(top_p),
            grammar_constraint=grammar_constraint,
        )
        if req.grammar_constraint is not None and hasattr(req.grammar_constraint, "reset"):
            req.grammar_constraint.reset()
        self._waiting.append(req)
        return req

    def _sample_next_token(self, req: ContinuousBatchRequest, logits_1d: np.ndarray) -> int:
        row = np.array(logits_1d, dtype=np.float32, copy=True)
        if req.grammar_constraint is not None:
            bm = req.grammar_constraint.compute_bitmask()
            words = np.asarray(bm, dtype=np.uint32)
            v_idx = np.arange(self.vocab_size, dtype=np.uint32)
            allowed = ((words[v_idx >> 5] >> (v_idx & 31)) & 1) != 0
            if np.any(allowed):
                row[~allowed] = -1e30
        if req.temperature <= 0.0 or req.top_k == 1:
            return int(np.argmax(row))
        lt = Tensor(1, self.vocab_size, dtype="float32", data=row.reshape(1, self.vocab_size))
        op = LogitsSampler(["l"], ["o"], top_k=req.top_k, temperature=req.temperature, top_p=req.top_p)
        return int(op.forward(lt)["tensor"].data.reshape(-1)[0])

    def _commit_sampled_token(self, req: ContinuousBatchRequest, tok: int) -> None:
        if tok in req.stop_token_ids:
            req.finished = True
            req.finish_reason = "stop"
            return
        if req.grammar_constraint is not None:
            req.grammar_constraint.commit_token(tok)
        req.generated_ids.append(tok)
        req.pending_token = tok
        if req.grammar_constraint is not None and getattr(req.grammar_constraint, "is_complete", lambda: False)():
            req.finished = True
            req.finish_reason = "grammar_complete"
            return
        if len(req.generated_ids) >= req.max_new_tokens:
            req.finished = True
            req.finish_reason = "length"

    def _prefill_request(self, req: ContinuousBatchRequest) -> None:
        req.seq_ids_per_layer = [pool.allocate_sequence() for pool in self.kv_pools]
        hits = [
            pool.match_shared_prefix(sid, req.prompt_ids)
            for pool, sid in zip(self.kv_pools, req.seq_ids_per_layer)
        ]
        hit_len = min(hits) if hits else 0
        req.cached_prefix_tokens = hit_len

        sfx_ids = req.prompt_ids[hit_len:]
        sfx_len = len(sfx_ids)
        cur_h = self.embed_w[np.asarray(sfx_ids, dtype=np.int64)][None, :, :]
        pos_arr = np.arange(hit_len, hit_len + sfx_len, dtype=np.int64).reshape(1, sfx_len)
        pos_t = Tensor(1, sfx_len, dtype="int64", data=pos_arr)
        q_dim = self.q_heads * self.head_dim
        kv_dim = self.kv_heads * self.head_dim

        for l_idx, layer in enumerate(self.layers):
            pool = self.kv_pools[l_idx]
            sid = req.seq_ids_per_layer[l_idx]
            ln1 = self._rmsnorm(cur_h, layer["ln1"])
            qkv = self._linear(ln1, layer["qkv"])
            q_raw = np.ascontiguousarray(qkv[:, :, :q_dim])
            k_raw = np.ascontiguousarray(qkv[:, :, q_dim : q_dim + kv_dim])
            v_raw = np.ascontiguousarray(qkv[:, :, q_dim + kv_dim :])
            q_rot = self.rope_q.forward(Tensor(1, sfx_len, q_dim, dtype="float32", data=q_raw), self.cos_t, self.sin_t, pos_t)["tensor"].data
            k_rot = self.rope_k.forward(Tensor(1, sfx_len, kv_dim, dtype="float32", data=k_raw), self.cos_t, self.sin_t, pos_t)["tensor"].data
            k_4d = np.ascontiguousarray(k_rot.reshape(sfx_len, self.kv_heads, self.head_dim).transpose(1, 0, 2))
            v_4d = np.ascontiguousarray(v_raw.reshape(sfx_len, self.kv_heads, self.head_dim).transpose(1, 0, 2))
            pool.append_tokens_kv(sid, sfx_ids, k_4d, v_4d)

            if sfx_len == 1 or hit_len > 0:
                if sfx_len == 1:
                    if self.attn_mode == "nsa_int4":
                        kc_t, vc_t, ksc_t, vsc_t, bt_t, cl_t, ks_t, vs_t = pool.build_batch_tables_int4([sid])
                        attn_y = self.paged_attn.forward(Tensor(1, 1, q_dim, dtype="float32", data=q_rot), kc_t, vc_t, ksc_t, vsc_t, bt_t, cl_t, ks_t, vs_t)["tensor"].data
                    elif self.attn_mode == "nsa_block_sparse":
                        kc_t, vc_t, bt_t, cl_t, ks_t, vs_t = pool.build_batch_tables_with_summaries([sid])
                        attn_y = self.paged_attn.forward(Tensor(1, 1, q_dim, dtype="float32", data=q_rot), kc_t, vc_t, bt_t, cl_t, ks_t, vs_t)["tensor"].data
                    else:
                        kc_t, vc_t, bt_t, cl_t = pool.build_batch_tables([sid])
                        attn_y = self.paged_attn.forward(Tensor(1, 1, q_dim, dtype="float32", data=q_rot), kc_t, vc_t, bt_t, cl_t)["tensor"].data
                else:
                    outs = []
                    if self.attn_mode == "nsa_int4":
                        pk_arr, pv_arr = pool.dequantize_sequence_kv(sid, max_tokens=hit_len)
                        past_k = Tensor(1, self.kv_heads, hit_len, self.head_dim, dtype="float32", data=np.ascontiguousarray(pk_arr))
                        past_v = Tensor(1, self.kv_heads, hit_len, self.head_dim, dtype="float32", data=np.ascontiguousarray(pv_arr))
                    else:
                        total_ctx = pool.context_len(sid)
                        tbl = pool._seq_tables[sid]
                        full_k = np.empty((1, self.kv_heads, total_ctx, self.head_dim), dtype=np.float32)
                        full_v = np.empty((1, self.kv_heads, total_ctx, self.head_dim), dtype=np.float32)
                        for pos_i in range(total_ctx):
                            b_id = tbl[pos_i // self.block_size]
                            b_off = pos_i % self.block_size
                            full_k[0, :, pos_i, :] = pool.key_pool[b_id, :, b_off, :].astype(np.float32)
                            full_v[0, :, pos_i, :] = pool.value_pool[b_id, :, b_off, :].astype(np.float32)
                        past_k = Tensor(1, self.kv_heads, hit_len, self.head_dim, dtype="float32", data=np.ascontiguousarray(full_k[:, :, :hit_len, :]))
                        past_v = Tensor(1, self.kv_heads, hit_len, self.head_dim, dtype="float32", data=np.ascontiguousarray(full_v[:, :, :hit_len, :]))
                    cur_k = Tensor(1, sfx_len, kv_dim, dtype="float32", data=k_rot)
                    cur_v = Tensor(1, sfx_len, kv_dim, dtype="float32", data=v_raw)
                    attn_y = self.fa_prefill.forward(Tensor(1, sfx_len, q_dim, dtype="float32", data=q_rot), cur_k, cur_v, None, past_k, past_v)["tensor"].data
                    del outs
            else:
                attn_y = self.fa_prefill.forward(
                    Tensor(1, sfx_len, q_dim, dtype="float32", data=q_rot),
                    Tensor(1, sfx_len, kv_dim, dtype="float32", data=k_rot),
                    Tensor(1, sfx_len, kv_dim, dtype="float32", data=v_raw),
                )["tensor"].data

            h_mid = cur_h + self._linear(attn_y, layer["o"])
            ln2 = self._rmsnorm(h_mid, layer["ln2"])
            gu = self._linear(ln2, layer["gu"])
            act = self.swiglu_op.forward(Tensor(*gu.shape, dtype="float32", data=gu))["tensor"].data
            cur_h = h_mid + self._linear(act, layer["d"])

        tail_h = self._rmsnorm(cur_h[:, -1:, :], self.final_norm_w)
        logits = (tail_h.reshape(self.hidden_size) @ self.lm_head_kn)
        req.prefilled = True
        tok = self._sample_next_token(req, logits)
        self._commit_sampled_token(req, tok)

    def _retire_finished(self) -> list[ContinuousBatchRequest]:
        done = []
        still_active = []
        for req in self._active:
            if req.finished:
                for pool, sid in zip(self.kv_pools, req.seq_ids_per_layer):
                    pool.free_sequence(sid)
                req.seq_ids_per_layer.clear()
                self._completed[req.request_id] = req
                done.append(req)
            else:
                still_active.append(req)
        self._active = still_active
        return done

    def step(self) -> list[ContinuousBatchRequest]:
        newly_done: list[ContinuousBatchRequest] = []
        while self._waiting and len(self._active) < self.max_batch_size:
            req = self._waiting.pop(0)
            self._prefill_request(req)
            if req.finished:
                for pool, sid in zip(self.kv_pools, req.seq_ids_per_layer):
                    pool.free_sequence(sid)
                req.seq_ids_per_layer.clear()
                self._completed[req.request_id] = req
                newly_done.append(req)
            else:
                self._active.append(req)

        if not self._active:
            return newly_done

        bsz = len(self._active)
        if bsz > self.max_observed_batch_size:
            self.max_observed_batch_size = bsz
        self.decode_batch_steps += 1

        tok_ids = np.asarray([r.pending_token for r in self._active], dtype=np.int64)
        cur_h = self.embed_w[tok_ids][:, None, :]
        pos_vals = np.asarray([self.kv_pools[0].context_len(r.seq_ids_per_layer[0]) for r in self._active], dtype=np.int64).reshape(bsz, 1)
        pos_t = Tensor(bsz, 1, dtype="int64", data=pos_vals)
        q_dim = self.q_heads * self.head_dim
        kv_dim = self.kv_heads * self.head_dim

        for l_idx, layer in enumerate(self.layers):
            pool = self.kv_pools[l_idx]
            sids = [r.seq_ids_per_layer[l_idx] for r in self._active]
            ln1 = self._rmsnorm(cur_h, layer["ln1"])
            qkv = self._linear(ln1, layer["qkv"])
            q_raw = np.ascontiguousarray(qkv[:, :, :q_dim])
            k_raw = np.ascontiguousarray(qkv[:, :, q_dim : q_dim + kv_dim])
            v_raw = np.ascontiguousarray(qkv[:, :, q_dim + kv_dim :])
            q_rot = self.rope_q.forward(Tensor(bsz, 1, q_dim, dtype="float32", data=q_raw), self.cos_t, self.sin_t, pos_t)["tensor"].data
            k_rot = self.rope_k.forward(Tensor(bsz, 1, kv_dim, dtype="float32", data=k_raw), self.cos_t, self.sin_t, pos_t)["tensor"].data

            for bi, req in enumerate(self._active):
                k_one = np.ascontiguousarray(k_rot[bi].reshape(self.kv_heads, 1, self.head_dim))
                v_one = np.ascontiguousarray(v_raw[bi].reshape(self.kv_heads, 1, self.head_dim))
                pool.append_tokens_kv(sids[bi], [req.pending_token], k_one, v_one)

            if self.attn_mode == "nsa_int4":
                kc_t, vc_t, ksc_t, vsc_t, bt_t, cl_t, ks_t, vs_t = pool.build_batch_tables_int4(sids)
                attn_y = self.paged_attn.forward(Tensor(bsz, 1, q_dim, dtype="float32", data=q_rot), kc_t, vc_t, ksc_t, vsc_t, bt_t, cl_t, ks_t, vs_t)["tensor"].data
            elif self.attn_mode == "nsa_block_sparse":
                kc_t, vc_t, bt_t, cl_t, ks_t, vs_t = pool.build_batch_tables_with_summaries(sids)
                attn_y = self.paged_attn.forward(Tensor(bsz, 1, q_dim, dtype="float32", data=q_rot), kc_t, vc_t, bt_t, cl_t, ks_t, vs_t)["tensor"].data
            else:
                kc_t, vc_t, bt_t, cl_t = pool.build_batch_tables(sids)
                attn_y = self.paged_attn.forward(Tensor(bsz, 1, q_dim, dtype="float32", data=q_rot), kc_t, vc_t, bt_t, cl_t)["tensor"].data
            h_mid = cur_h + self._linear(attn_y, layer["o"])
            ln2 = self._rmsnorm(h_mid, layer["ln2"])
            gu = self._linear(ln2, layer["gu"])
            act = self.swiglu_op.forward(Tensor(*gu.shape, dtype="float32", data=gu))["tensor"].data
            cur_h = h_mid + self._linear(act, layer["d"])

        norm_h = self._rmsnorm(cur_h, self.final_norm_w)
        logits_batch = norm_h.reshape(bsz, self.hidden_size) @ self.lm_head_kn
        for bi, req in enumerate(self._active):
            tok = self._sample_next_token(req, logits_batch[bi])
            self._commit_sampled_token(req, tok)

        newly_done.extend(self._retire_finished())
        return newly_done

    def has_pending_work(self) -> bool:
        return bool(self._waiting or self._active)

    def run_until_complete(self) -> dict[str, ContinuousBatchRequest]:
        while self.has_pending_work():
            self.step()
        return dict(self._completed)
