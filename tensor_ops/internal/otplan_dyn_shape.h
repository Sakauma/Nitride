#ifndef TENSOR_OPS_INTERNAL_OTPLAN_DYN_SHAPE_H
#define TENSOR_OPS_INTERNAL_OTPLAN_DYN_SHAPE_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "../tensor_ops.h"
#include "otplan_format.h"

static inline size_t otplan_dt_itemsize(DataType dt) {
    switch (dt) {
        case DTYPE_FLOAT64:
        case DTYPE_INT64:
        case DTYPE_UINT64:
        case DTYPE_COMPLEX64:
            return 8;
        case DTYPE_COMPLEX128:
            return 16;
        case DTYPE_FLOAT32:
        case DTYPE_INT32:
        case DTYPE_UINT32:
            return 4;
        case DTYPE_FLOAT16:
        case DTYPE_BFLOAT16:
        case DTYPE_INT16:
        case DTYPE_UINT16:
            return 2;
        default:
            return 1;
    }
}

static inline int otplan_set_slot_shape(
    Tensor* slots, const uint8_t* kinds, const size_t* caps,
    int s, int ndim, const int* dims
) {
    if (s < 0 || ndim < 0 || ndim > 8) return 0;
    if (kinds[s] == OTPLAN_STORAGE_CONSTANT_BLOB) return 1;
    size_t cnt = 1;
    for (int d = 0; d < ndim; ++d) {
        if (dims[d] < 0) return 0;
        cnt *= (size_t)dims[d];
    }
    size_t need = cnt * otplan_dt_itemsize(slots[s].dtype);
    if (kinds[s] != OTPLAN_STORAGE_EXTERNAL_IO && caps && need > caps[s]) {
        return 0;
    }
    if (slots[s].shape) {
        for (int d = 0; d < ndim; ++d) slots[s].shape[d] = dims[d];
    }
    slots[s].ndim = ndim;
    slots[s].size = cnt;
    return 1;
}

static inline int otplan_bcast2(const Tensor* a, const Tensor* b, int* out_dims, int* out_ndim) {
    int na = a->ndim, nb = b->ndim;
    int nr = (na > nb) ? na : nb;
    if (nr > 8) return 0;
    for (int i = 0; i < nr; ++i) {
        int da = (i >= nr - na) ? a->shape[i - (nr - na)] : 1;
        int db = (i >= nr - nb) ? b->shape[i - (nr - nb)] : 1;
        if (da == db) out_dims[i] = da;
        else if (da == 1) out_dims[i] = db;
        else if (db == 1) out_dims[i] = da;
        else return 0;
    }
    *out_ndim = nr;
    return 1;
}

static inline int otplan_propagate_dynamic_shapes(
    Tensor* slots, const uint8_t* kinds, const size_t* caps,
    int num_slots, const GraphExecStep* steps, int num_steps
) {
    for (int i = 0; i < num_steps; ++i) {
        const GraphExecStep* st = &steps[i];
        int op = st->opcode;
        int i0 = st->inputs[0];
        int o0 = st->outputs[0];
        if (o0 < 0 || o0 >= num_slots) continue;

        if ((op >= GOP_NOOP && op <= GOP_IDENTITY) || op == GOP_SOFTMAX || op == GOP_LOG_SOFTMAX ||
            op == GOP_LAYER_NORM || op == GOP_RMS_NORM || op == GOP_BATCH_NORM ||
            op == GOP_ROTARY_EMBEDDING || op == GOP_MULTIMODAL_ROPE || op == GOP_DINOV3_AXIAL_ROPE || op == GOP_MOE_FFN) {
            if (i0 < 0 || !otplan_set_slot_shape(slots, kinds, caps, o0, slots[i0].ndim, slots[i0].shape)) return 0;
            continue;
        }
        if (op == GOP_LAYER_NORM_STASH) {
            if (i0 < 0 || !otplan_set_slot_shape(slots, kinds, caps, o0, slots[i0].ndim, slots[i0].shape)) return 0;
            int ax = st->iparams[0];
            if (ax < 0) ax += slots[i0].ndim;
            int mdims[8];
            for (int d = 0; d < slots[i0].ndim; ++d) mdims[d] = (d >= ax) ? 1 : slots[i0].shape[d];
            if (st->outputs[1] >= 0 && !otplan_set_slot_shape(slots, kinds, caps, st->outputs[1], slots[i0].ndim, mdims)) return 0;
            if (st->outputs[2] >= 0 && !otplan_set_slot_shape(slots, kinds, caps, st->outputs[2], slots[i0].ndim, mdims)) return 0;
            continue;
        }
        if ((op == GOP_SWIGLU || op == GOP_GEGLU) && (st->num_inputs < 2 || st->inputs[1] < 0)) {
            if (i0 < 0 || slots[i0].ndim < 1 || (slots[i0].shape[slots[i0].ndim - 1] & 1) != 0) return 0;
            int nd = slots[i0].ndim, od[8];
            for (int d = 0; d < nd - 1; ++d) od[d] = slots[i0].shape[d];
            od[nd - 1] = slots[i0].shape[nd - 1] / 2;
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, nd, od)) return 0;
            continue;
        }
        if ((op >= GOP_ADD && op <= GOP_MIN) || op == GOP_SWIGLU || op == GOP_GEGLU ||
            op == GOP_ADD_LAYER_NORM || op == GOP_ADD_RMS_NORM) {
            int i1 = st->inputs[1];
            int bdims[8], bnd = 0;
            if (i0 < 0 || i1 < 0 || !otplan_bcast2(&slots[i0], &slots[i1], bdims, &bnd)) return 0;
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, bnd, bdims)) return 0;
            if ((op == GOP_ADD_LAYER_NORM || op == GOP_ADD_RMS_NORM) && st->outputs[1] >= 0) {
                if (!otplan_set_slot_shape(slots, kinds, caps, st->outputs[1], bnd, bdims)) return 0;
            }
            continue;
        }
        if (op == GOP_WHERE) {
            int b1[8], n1 = 0, b2[8], n2 = 0;
            if (!otplan_bcast2(&slots[st->inputs[0]], &slots[st->inputs[1]], b1, &n1)) return 0;
            Tensor tmp = slots[st->inputs[1]];
            tmp.ndim = n1;
            tmp.shape = b1;
            if (!otplan_bcast2(&tmp, &slots[st->inputs[2]], b2, &n2)) return 0;
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, n2, b2)) return 0;
            continue;
        }
        if (op == GOP_MATMUL) {
            int i1 = st->inputs[1];
            const Tensor* ta = &slots[i0];
            const Tensor* tb = &slots[i1];
            if (ta->ndim < 2 || tb->ndim < 2) return 0;
            if (ta->shape[ta->ndim - 1] != tb->shape[tb->ndim - 2]) return 0;
            int na = ta->ndim - 2, nb = tb->ndim - 2;
            int nr = (na > nb) ? na : nb;
            if (nr + 2 > 8) return 0;
            int od[8];
            for (int d = 0; d < nr; ++d) {
                int da = (d >= nr - na) ? ta->shape[d - (nr - na)] : 1;
                int db = (d >= nr - nb) ? tb->shape[d - (nr - nb)] : 1;
                if (da == db) od[d] = da;
                else if (da == 1) od[d] = db;
                else if (db == 1) od[d] = da;
                else return 0;
            }
            od[nr] = ta->shape[ta->ndim - 2];
            od[nr + 1] = tb->shape[tb->ndim - 1];
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, nr + 2, od)) return 0;
            continue;
        }
        if (op == GOP_MATMUL_NBITS) {
            int od[8];
            int nd = slots[i0].ndim;
            if (nd < 1 || slots[i0].shape[nd - 1] != st->iparams[0]) return 0;
            for (int d = 0; d < nd - 1; ++d) od[d] = slots[i0].shape[d];
            od[nd - 1] = st->iparams[1];
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, nd, od)) return 0;
            continue;
        }
        if (op == GOP_SPLIT_COLS) {
            int nd = slots[i0].ndim;
            int od[8];
            for (int d = 0; d < nd; ++d) od[d] = slots[i0].shape[d];
            for (int k = 0; k < st->num_outputs; ++k) {
                int os = st->outputs[k];
                if (os >= 0) {
                    od[nd - 1] = st->iparams[k];
                    if (!otplan_set_slot_shape(slots, kinds, caps, os, nd, od)) return 0;
                }
            }
            continue;
        }
        if (op == GOP_GEMM || op == GOP_GEMM_RELU) {
            int ta = st->iparams[0], tb = st->iparams[1];
            int od[2] = {ta ? slots[i0].shape[1] : slots[i0].shape[0], tb ? slots[st->inputs[1]].shape[0] : slots[st->inputs[1]].shape[1]};
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, 2, od)) return 0;
            continue;
        }
        if (op == GOP_CONV2D || op == GOP_CONV2D_RELU) {
            const Tensor* tx = &slots[i0];
            const Tensor* tw = &slots[st->inputs[1]];
            if (tx->ndim != 4 || tw->ndim != 4) return 0;
            int oh = (tx->shape[2] + st->iparams[0] + st->iparams[2] - st->iparams[6] * (tw->shape[2] - 1) - 1) / st->iparams[4] + 1;
            int ow = (tx->shape[3] + st->iparams[1] + st->iparams[3] - st->iparams[7] * (tw->shape[3] - 1) - 1) / st->iparams[5] + 1;
            int od[4] = {tx->shape[0], tw->shape[0], oh, ow};
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, 4, od)) return 0;
            continue;
        }
        if (op == GOP_GLOBAL_AVG_POOL) {
            int nd = slots[i0].ndim, od[8];
            for (int d = 0; d < nd; ++d) od[d] = (d < 2) ? slots[i0].shape[d] : 1;
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, nd, od)) return 0;
            continue;
        }
        if (op == GOP_MAX_POOL) {
            const Tensor* tx = &slots[i0];
            if (tx->ndim != 4) return 0;
            int oh = (tx->shape[2] + st->iparams[0] + st->iparams[2] - st->iparams[6] * (st->iparams[8] - 1) - 1) / st->iparams[4] + 1;
            int ow = (tx->shape[3] + st->iparams[1] + st->iparams[3] - st->iparams[7] * (st->iparams[9] - 1) - 1) / st->iparams[5] + 1;
            int od[4] = {tx->shape[0], tx->shape[1], oh, ow};
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, 4, od)) return 0;
            continue;
        }
        if (op == GOP_REDUCE_MEAN || op == GOP_REDUCE_SUM) {
            int nd = slots[i0].ndim, n_ax = st->iparams[0], keep = st->iparams[1];
            int mask[8] = {0};
            for (int k = 0; k < n_ax && k < 14; ++k) {
                int ax = st->iparams[2 + k];
                if (ax < 0) ax += nd;
                if (ax >= 0 && ax < 8) mask[ax] = 1;
            }
            int od[8], ond = 0;
            for (int d = 0; d < nd; ++d) {
                if (mask[d]) { if (keep) od[ond++] = 1; }
                else od[ond++] = slots[i0].shape[d];
            }
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, ond, od)) return 0;
            continue;
        }
        if (op == GOP_GATHER) {
            const Tensor* td = &slots[i0];
            const Tensor* ti = &slots[st->inputs[1]];
            int ax = st->iparams[0];
            if (ax < 0) ax += td->ndim;
            int nd = td->ndim + ti->ndim - 1;
            if (nd > 8) return 0;
            int od[8], p = 0;
            for (int d = 0; d < ax; ++d) od[p++] = td->shape[d];
            for (int d = 0; d < ti->ndim; ++d) od[p++] = ti->shape[d];
            for (int d = ax + 1; d < td->ndim; ++d) od[p++] = td->shape[d];
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, nd, od)) return 0;
            continue;
        }
        if (op == GOP_TRANSPOSE) {
            int nd = slots[i0].ndim, od[8];
            for (int d = 0; d < nd; ++d) od[d] = slots[i0].shape[st->iparams[d]];
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, nd, od)) return 0;
            continue;
        }
        if (op == GOP_CONCAT) {
            int ax = st->iparams[0], nd = slots[i0].ndim, od[8];
            if (ax < 0) ax += nd;
            for (int d = 0; d < nd; ++d) od[d] = slots[i0].shape[d];
            int sum_ax = 0;
            for (int k = 0; k < st->num_inputs; ++k) {
                int s_in = st->inputs[k];
                if (s_in >= 0) sum_ax += slots[s_in].shape[ax];
            }
            od[ax] = sum_ax;
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, nd, od)) return 0;
            continue;
        }
        if (op == GOP_QKV_ROPE_SPLIT) {
            int qh = st->iparams[0], kvh = st->iparams[1];
            int out4d = (slots[o0].ndim == 4) ? 1 : 0;
            int B = slots[i0].shape[0], S = slots[i0].shape[1];
            int hd = slots[i0].shape[2] / (qh + 2 * kvh);
            if (out4d) {
                int qd[4] = {B, qh, S, hd}, kd[4] = {B, kvh, S, hd};
                if (!otplan_set_slot_shape(slots, kinds, caps, st->outputs[0], 4, qd)) return 0;
                if (!otplan_set_slot_shape(slots, kinds, caps, st->outputs[1], 4, kd)) return 0;
                if (!otplan_set_slot_shape(slots, kinds, caps, st->outputs[2], 4, kd)) return 0;
            } else {
                int qd[3] = {B, S, qh * hd}, kd[3] = {B, S, kvh * hd};
                if (!otplan_set_slot_shape(slots, kinds, caps, st->outputs[0], 3, qd)) return 0;
                if (!otplan_set_slot_shape(slots, kinds, caps, st->outputs[1], 3, kd)) return 0;
                if (!otplan_set_slot_shape(slots, kinds, caps, st->outputs[2], 3, kd)) return 0;
            }
            continue;
        }
        if (op == GOP_FLASH_ATTENTION || op == GOP_ATTENTION_EXT || op == GOP_NSA_BLOCK_SPARSE_ATTN) {
            int qh = st->iparams[0], kvh = st->iparams[1];
            const Tensor* tq = &slots[i0];
            const Tensor* tk = &slots[st->inputs[1]];
            const Tensor* tv = &slots[st->inputs[2]];
            int spk = st->inputs[4];
            int past_seq = (spk >= 0 && slots[spk].ndim == 4) ? slots[spk].shape[2] : 0;
            int rank = tq->ndim;
            int B = tq->shape[0];
            int sq = (rank == 4) ? tq->shape[2] : tq->shape[1];
            int sk = (rank == 4) ? tk->shape[2] : tk->shape[1];
            int hd = (rank == 4) ? tk->shape[3] : (tk->shape[2] / kvh);
            int vd = (rank == 4) ? tv->shape[3] : (tv->shape[2] / kvh);
            if (rank == 4) {
                int yd[4] = {B, qh, sq, vd};
                if (!otplan_set_slot_shape(slots, kinds, caps, o0, 4, yd)) return 0;
            } else {
                int yd[3] = {B, sq, qh * vd};
                if (!otplan_set_slot_shape(slots, kinds, caps, o0, 3, yd)) return 0;
            }
            int tot_s = past_seq + sk;
            if (st->outputs[1] >= 0) {
                int pkd[4] = {B, kvh, tot_s, hd};
                if (!otplan_set_slot_shape(slots, kinds, caps, st->outputs[1], 4, pkd)) return 0;
            }
            if (st->outputs[2] >= 0) {
                int pvd[4] = {B, kvh, tot_s, vd};
                if (!otplan_set_slot_shape(slots, kinds, caps, st->outputs[2], 4, pvd)) return 0;
            }
            if (op == GOP_ATTENTION_EXT && st->outputs[3] >= 0) {
                int qkd[4] = {B, qh, sq, tot_s};
                if (!otplan_set_slot_shape(slots, kinds, caps, st->outputs[3], 4, qkd)) return 0;
            }
            continue;
        }
        if (op == GOP_PAGED_KV_INT4_APPEND) {
            const Tensor* tk = &slots[i0];
            if (tk->ndim < 3) return 0;
            int cl_d[1] = {tk->shape[0]};
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, 1, cl_d)) return 0;
            for (int m = 0; m < 6; ++m) {
                int s_in = st->inputs[4 + m];
                int s_out = st->outputs[1 + m];
                if (s_in >= 0 && s_out >= 0) {
                    if (!otplan_set_slot_shape(slots, kinds, caps, s_out, slots[s_in].ndim, slots[s_in].shape)) return 0;
                }
            }
            continue;
        }
        if (op == GOP_QUANT_KV_ATTENTION || op == GOP_PAGED_ATTENTION || op == GOP_PAGED_NSA_ATTN || op == GOP_PAGED_NSA_KV_INT4) {
            int qh = st->iparams[0];
            const Tensor* tq = &slots[i0];
            const Tensor* tv = &slots[st->inputs[2]];
            int vd = (op == GOP_PAGED_NSA_KV_INT4) ? ((st->iparams[9] > 0) ? st->iparams[9] : (tv->shape[3] * 2)) : tv->shape[3];
            if (tq->ndim == 4) {
                int yd[4] = {tq->shape[0], qh, tq->shape[2], vd};
                if (!otplan_set_slot_shape(slots, kinds, caps, o0, 4, yd)) return 0;
            } else {
                int yd[3] = {tq->shape[0], tq->shape[1], qh * vd};
                if (!otplan_set_slot_shape(slots, kinds, caps, o0, 3, yd)) return 0;
            }
            continue;
        }
        if (op == GOP_CAUSAL_CONV_STATE) {
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, slots[i0].ndim, slots[i0].shape)) return 0;
            if (st->outputs[1] >= 0) {
                int kw = slots[st->inputs[1]].shape[2];
                int sd[3] = {slots[i0].shape[0], slots[i0].shape[1], kw > 1 ? kw - 1 : 0};
                if (!otplan_set_slot_shape(slots, kinds, caps, st->outputs[1], 3, sd)) return 0;
            }
            continue;
        }
        if (op == GOP_MAMBA_SSM) {
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, slots[i0].ndim, slots[i0].shape)) return 0;
            if (st->outputs[1] >= 0) {
                int cl = st->iparams[1];
                int d_dim = cl ? slots[i0].shape[2] : slots[i0].shape[1];
                int n_st = slots[st->inputs[2]].shape[1];
                int sd[3] = {slots[i0].shape[0], d_dim, n_st};
                if (!otplan_set_slot_shape(slots, kinds, caps, st->outputs[1], 3, sd)) return 0;
            }
            continue;
        }
        if (op == GOP_GATED_DELTANET) {
            const Tensor* tqkv = &slots[i0];
            if (tqkv->ndim != 3) return 0;
            int B = tqkv->shape[0], T = tqkv->shape[1], C_qkv = tqkv->shape[2];
            int hv = st->iparams[1], dk = st->iparams[2], dv = st->iparams[3], kw = st->iparams[4];
            if (hv <= 0 || dk <= 0 || dv <= 0) return 0;
            int yd[3] = {B, T, hv * dv};
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, 3, yd)) return 0;
            if (st->outputs[1] >= 0) {
                int cd[3] = {B, C_qkv, kw > 1 ? kw - 1 : 0};
                if (!otplan_set_slot_shape(slots, kinds, caps, st->outputs[1], 3, cd)) return 0;
            }
            if (st->outputs[2] >= 0) {
                int sd[4] = {B, hv, dk, dv};
                if (!otplan_set_slot_shape(slots, kinds, caps, st->outputs[2], 4, sd)) return 0;
            }
            continue;
        }
        if (op == GOP_LINEAR_ATTENTION) {
            int qh = st->iparams[0], kvh = st->iparams[1];
            const Tensor* tq = &slots[i0];
            const Tensor* tv = &slots[st->inputs[2]];
            int rank = tq->ndim, B = tq->shape[0];
            int hd = (rank == 4) ? tq->shape[3] : (tq->shape[2] / qh);
            int vd = (rank == 4) ? tv->shape[3] : (tv->shape[2] / kvh);
            if (rank == 4) {
                int yd[4] = {B, qh, tq->shape[2], vd};
                if (!otplan_set_slot_shape(slots, kinds, caps, o0, 4, yd)) return 0;
            } else {
                int yd[3] = {B, tq->shape[1], qh * vd};
                if (!otplan_set_slot_shape(slots, kinds, caps, o0, 3, yd)) return 0;
            }
            if (st->outputs[1] >= 0) {
                int sd[4] = {B, kvh, hd, vd};
                if (!otplan_set_slot_shape(slots, kinds, caps, st->outputs[1], 4, sd)) return 0;
            }
            continue;
        }
        if (op == GOP_LLM_SAMPLE) {
            int B = slots[i0].shape[0];
            if (slots[o0].ndim == 2) {
                int od[2] = {B, 1};
                if (!otplan_set_slot_shape(slots, kinds, caps, o0, 2, od)) return 0;
            } else {
                int od[1] = {B};
                if (!otplan_set_slot_shape(slots, kinds, caps, o0, 1, od)) return 0;
            }
            continue;
        }
        if (op == GOP_VISION_PATCH_EMBED) {
            const Tensor* tx = &slots[i0];
            const Tensor* tw = &slots[st->inputs[1]];
            int ph = tw->shape[tw->ndim - 2], pw = tw->shape[tw->ndim - 1];
            int gh = (tx->shape[2] - ph) / ph + 1, gw = (tx->shape[3] - pw) / pw + 1;
            int has_cls = (st->inputs[3] >= 0) ? 1 : 0;
            int od[3] = {tx->shape[0], gh * gw + has_cls, tw->shape[0]};
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, 3, od)) return 0;
            continue;
        }
        if (op == GOP_VISION_TOKEN_MERGE) {
            int gh = st->iparams[0], gw = st->iparams[1], mh = st->iparams[2], mw = st->iparams[3], mode = st->iparams[4];
            int B = slots[i0].shape[0], D = slots[i0].shape[slots[i0].ndim - 1];
            int r2 = mh * mw;
            if (r2 <= 0) return 0;
            int n_out = 0;
            if (gh <= 0 || gw <= 0) {
                int nin = (slots[i0].ndim == 3) ? slots[i0].shape[1] : (slots[i0].shape[1] * slots[i0].shape[2]);
                if (nin <= 0 || (nin % r2) != 0) return 0;
                n_out = nin / r2;
            } else {
                n_out = (gh / mh) * (gw / mw);
            }
            int out_d = (mode == 1) ? D : (D * r2);
            int od[3] = {B, n_out, out_d};
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, 3, od)) return 0;
            continue;
        }
        if (op == GOP_QWEN_PATCH_EMBED_3D) {
            const Tensor* tf = &slots[i0];
            const Tensor* tw = &slots[st->inputs[1]];
            int pt = st->iparams[0] > 0 ? st->iparams[0] : 2;
            int ph = st->iparams[1] > 0 ? st->iparams[1] : 16;
            int pw = st->iparams[2] > 0 ? st->iparams[2] : 16;
            int ms = st->iparams[3] > 0 ? st->iparams[3] : 2;
            int B = (tf->ndim == 5) ? tf->shape[0] : 1;
            int T = (tf->ndim == 5) ? tf->shape[1] : tf->shape[0];
            int H = (tf->ndim == 5) ? tf->shape[3] : tf->shape[2];
            int W = (tf->ndim == 5) ? tf->shape[4] : tf->shape[3];
            if ((H % ph) != 0 || (W % pw) != 0 || (T != 1 && (T % pt) != 0)) return 0;
            int gt = (T == 1) ? 1 : (T / pt), gh = H / ph, gw = W / pw;
            if ((gh % ms) != 0 || (gw % ms) != 0) return 0;
            int D = (tw->ndim == 2) ? tw->shape[1] : tw->shape[0];
            int od[3] = {B, gt * gh * gw, D};
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, 3, od)) return 0;
            continue;
        }
        if (op == GOP_DART_VISUAL_PRUNE) {
            const Tensor* tv = &slots[i0];
            int B = tv->shape[0], N = tv->shape[1], D = tv->shape[2];
            int k_req = st->iparams[0];
            float ratio = st->fparams[0];
            int K = k_req > 0 ? k_req : (int)floor((double)N * (double)(ratio > 0.0f ? ratio : 1.0f) + 0.5);
            if (K < 1) K = 1;
            if (K > N) K = N;
            int od[3] = {B, K, D};
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, 3, od)) return 0;
            if (st->outputs[1] >= 0) {
                int idd[2] = {B, K};
                if (!otplan_set_slot_shape(slots, kinds, caps, st->outputs[1], 2, idd)) return 0;
            }
            continue;
        }
        if (op == GOP_DINOV3_PATCH_EMBED) {
            const Tensor* ti = &slots[i0];
            const Tensor* tw = &slots[st->inputs[1]];
            int ph = st->iparams[0] > 0 ? st->iparams[0] : 16;
            int pw = st->iparams[1] > 0 ? st->iparams[1] : 16;
            int nreg = (st->iparams[2] > 0 && st->inputs[4] >= 0) ? st->iparams[2] : 0;
            int hcls = (st->inputs[3] >= 0) ? 1 : 0;
            if (ti->ndim != 4 || (ti->shape[2] % ph) != 0 || (ti->shape[3] % pw) != 0) return 0;
            int gh = ti->shape[2] / ph, gw = ti->shape[3] / pw;
            int D = (tw->ndim == 2) ? tw->shape[1] : tw->shape[0];
            int od[3] = {ti->shape[0], hcls + nreg + gh * gw, D};
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, 3, od)) return 0;
            continue;
        }
        if (op == GOP_SAM2_DECODE_MASKS) {
            const Tensor* timg = &slots[i0];
            const Tensor* thyp = &slots[st->inputs[1]];
            if (timg->ndim != 3 || thyp->ndim != 3) return 0;
            int B = timg->shape[0], S = timg->shape[1], M = thyp->shape[1];
            int gh = st->iparams[0], gw = st->iparams[1], r = st->iparams[2] > 0 ? st->iparams[2] : 4;
            if (gh <= 0 || gw <= 0 || gh * gw != S) {
                int sq = (int)(sqrt((double)S) + 0.5);
                gh = sq > 0 ? sq : 1; gw = S / gh;
            }
            if (gh * gw != S) return 0;
            int od[4] = {B, M, gh * r, gw * r};
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, 4, od)) return 0;
            continue;
        }
        if (op == GOP_LOG_MEL_FILTERBANK) {
            int n_fft = st->iparams[0], hop = st->iparams[1], cpad = st->iparams[2];
            int B = (slots[i0].ndim == 2) ? slots[i0].shape[0] : 1;
            int ns = slots[i0].shape[slots[i0].ndim - 1];
            int plen = ns + (cpad ? 2 * (n_fft / 2) : 0);
            if (plen < n_fft) return 0;
            int nfr = (plen - n_fft) / hop + 1;
            int od[3] = {B, slots[st->inputs[2]].shape[0], nfr};
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, 3, od)) return 0;
            continue;
        }
        if (op == GOP_GATHER_BLOCK_QUANT) {
            int k_dim = st->iparams[0];
            const Tensor* tidx = &slots[st->inputs[3]];
            if (tidx->ndim < 0 || tidx->ndim > 7) return 0;
            int od[8];
            for (int d = 0; d < tidx->ndim; ++d) od[d] = tidx->shape[d];
            od[tidx->ndim] = k_dim;
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, tidx->ndim + 1, od)) return 0;
            continue;
        }
        if (op == GOP_MATMUL_TRANSB) {
            const Tensor* ta = &slots[i0];
            const Tensor* tb = &slots[st->inputs[1]];
            if (ta->ndim < 2 || tb->ndim != 2 || ta->shape[ta->ndim - 1] != tb->shape[1]) return 0;
            int od[8];
            for (int d = 0; d < ta->ndim - 1; ++d) od[d] = ta->shape[d];
            od[ta->ndim - 1] = tb->shape[0];
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, ta->ndim, od)) return 0;
            continue;
        }
        if (op == GOP_VISION_LINEAR_TC) {
            const Tensor* ta = &slots[i0];
            int in_f = st->iparams[0], out_f = st->iparams[1];
            if (ta->ndim < 2 || in_f <= 0 || out_f <= 0 || ta->shape[ta->ndim - 1] != in_f) return 0;
            int od[8];
            for (int d = 0; d < ta->ndim - 1; ++d) od[d] = ta->shape[d];
            od[ta->ndim - 1] = out_f;
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, ta->ndim, od)) return 0;
            continue;
        }
        if (op == GOP_FLASH_ATTN_KV_QUANT || op == GOP_FLASH_ATTN_KV_INT4) {
            int qh = st->iparams[0], kvh = st->iparams[1];
            const Tensor* tq = &slots[i0];
            const Tensor* tk = &slots[st->inputs[1]];
            const Tensor* tv = &slots[st->inputs[2]];
            int rank = tq->ndim, B = tq->shape[0];
            int sq = (rank == 4) ? tq->shape[2] : tq->shape[1];
            int sk = (rank == 4) ? tk->shape[2] : tk->shape[1];
            int hd = (rank == 4) ? tq->shape[3] : (tq->shape[2] / qh);
            int vd = (rank == 4) ? tv->shape[3] : (tv->shape[2] / kvh);
            int past_s = (st->inputs[4] >= 0 && slots[st->inputs[4]].ndim == 4) ? slots[st->inputs[4]].shape[2] : 0;
            int tot_s = past_s + sk;
            if (rank == 4) {
                int yd[4] = {B, qh, sq, vd};
                if (!otplan_set_slot_shape(slots, kinds, caps, o0, 4, yd)) return 0;
            } else {
                int yd[3] = {B, sq, qh * vd};
                if (!otplan_set_slot_shape(slots, kinds, caps, o0, 3, yd)) return 0;
            }
            int pk_d = (op == GOP_FLASH_ATTN_KV_INT4) ? ((hd + 1) / 2) : hd;
            int pv_d = (op == GOP_FLASH_ATTN_KV_INT4) ? ((vd + 1) / 2) : vd;
            int pkd[4] = {B, kvh, tot_s, pk_d};
            int pvd[4] = {B, kvh, tot_s, pv_d};
            int psd[4] = {B, kvh, tot_s, 1};
            if (st->outputs[1] >= 0 && !otplan_set_slot_shape(slots, kinds, caps, st->outputs[1], 4, pkd)) return 0;
            if (st->outputs[2] >= 0 && !otplan_set_slot_shape(slots, kinds, caps, st->outputs[2], 4, pvd)) return 0;
            if (st->outputs[3] >= 0 && !otplan_set_slot_shape(slots, kinds, caps, st->outputs[3], 4, psd)) return 0;
            if (st->outputs[4] >= 0 && !otplan_set_slot_shape(slots, kinds, caps, st->outputs[4], 4, psd)) return 0;
            continue;
        }
        if (op == GOP_SLICE_TAIL_TOKENS) {
            int nd = slots[i0].ndim;
            if (nd < 2) return 0;
            int S = slots[i0].shape[1];
            int keep_k = st->iparams[0];
            int prefill_last = st->iparams[1];
            int out_s = S;
            if (keep_k > 0) {
                if (prefill_last && S > keep_k) out_s = 1;
                else out_s = (S < keep_k) ? S : keep_k;
            }
            int od[8];
            for (int d = 0; d < nd; ++d) od[d] = slots[i0].shape[d];
            od[1] = out_s;
            if (!otplan_set_slot_shape(slots, kinds, caps, o0, nd, od)) return 0;
            continue;
        }
        if (op == GOP_TRT_ENGINE) {
            int ref_in = st->inputs[1];
            if (ref_in >= 0) {
                const Tensor* tin = &slots[ref_in];
                for (int o = 0; o < st->num_outputs; ++o) {
                    int os = st->outputs[o];
                    if (os < 0) continue;
                    int ond = slots[os].ndim;
                    if (ond >= 2 && tin->ndim >= 2) {
                        int od[8];
                        for (int d = 0; d < ond; ++d) od[d] = slots[os].shape[d];
                        od[0] = tin->shape[0];
                        if (st->iparams[0] == 1 && ond >= 2 && tin->ndim >= 2) od[1] = tin->shape[1];
                        if (!otplan_set_slot_shape(slots, kinds, caps, os, ond, od)) return 0;
                    }
                }
            }
            continue;
        }
    }
    return 1;
}

#endif
