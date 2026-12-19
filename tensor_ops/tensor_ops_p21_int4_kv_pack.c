#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "tensor_ops_internal.h"
#include "internal/fast_math.h"
static inline int p21k_pow2_div(int d) {
    int p = 1;
    while ((p << 1) <= d && (d % (p << 1)) == 0) p <<= 1;
    return p;
}
static inline void p21k_fwht_f32(float* x, int dim, int blk) {
    if (blk <= 1 || (blk & (blk - 1)) != 0 || (dim % blk) != 0) return;
    float inv = 1.0f / sqrtf((float)blk);
    for (int off = 0; off < dim; off += blk) {
        float* v = x + off;
        for (int len = 1; len < blk; len <<= 1) {
            int step = len << 1;
            for (int i = 0; i < blk; i += step) {
                for (int j = 0; j < len; ++j) {
                    float a = v[i + j], b = v[i + j + len];
                    v[i + j] = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < blk; ++i) v[i] *= inv;
    }
}
static inline int8_t p21k_unpk_i4(const uint8_t* p, int d) {
    uint8_t b = p[d >> 1];
    uint8_t nib = (d & 1) ? ((b >> 4) & 0x0FU) : (b & 0x0FU);
    return (nib & 0x08U) ? (int8_t)(nib | 0xF0U) : (int8_t)nib;
}
static inline float p21k_rd(const Tensor* t, size_t idx) {
    if (t->dtype == DTYPE_FLOAT32) return ((const float*)t->data)[idx];
    if (t->dtype == DTYPE_FLOAT16) return float16_to_float(((const uint16_t*)t->data)[idx]);
    return (float)get_value_as_double(t, idx);
}
static inline void p21k_wr(Tensor* t, size_t idx, float v) {
    if (t->dtype == DTYPE_FLOAT32) ((float*)t->data)[idx] = v;
    else if (t->dtype == DTYPE_FLOAT16) ((uint16_t*)t->data)[idx] = float_to_float16(v);
    else set_tensor_value_from_float(t, idx, (double)v);
}
static inline void p21k_unpk_row(const uint8_t* qrow, const Tensor* sc_t, size_t sc_base, int D, int g_dim, int n_grp, float* dst) {
    for (int g = 0; g < n_grp; ++g) {
        int d0 = g * g_dim, d1 = (d0 + g_dim < D) ? (d0 + g_dim) : D;
        float sc = p21k_rd(sc_t, sc_base + (size_t)g);
        for (int d = d0; d < d1; ++d) dst[d] = (float)p21k_unpk_i4(qrow, d) * sc;
    }
}
static inline void p21k_pack_one(const float* src, uint8_t* qdst, Tensor* sc_t, size_t sc_base, int D, int pk_d, int g_dim, int n_grp) {
    memset(qdst, 0, (size_t)pk_d);
    for (int g = 0; g < n_grp; ++g) {
        int d0 = g * g_dim, d1 = (d0 + g_dim < D) ? (d0 + g_dim) : D;
        float am = 0.0f;
        for (int d = d0; d < d1; ++d) if (fabsf(src[d]) > am) am = fabsf(src[d]);
        float sc = (am > 1e-12f) ? (am / 7.0f) : 1.0f;
        p21k_wr(sc_t, sc_base + (size_t)g, sc);
        float eff_s = p21k_rd(sc_t, sc_base + (size_t)g);
        float inv = (eff_s > 1e-12f) ? (1.0f / eff_s) : 0.0f;
        for (int d = d0; d < d1; ++d) {
            int q = (int)lrintf(src[d] * inv);
            q = (q < -7) ? -7 : ((q > 7) ? 7 : q);
            uint8_t nib = (uint8_t)(q & 0x0F);
            if (d & 1) qdst[d >> 1] |= (uint8_t)(nib << 4); else qdst[d >> 1] |= nib;
        }
    }
}
void paged_kv_int4_pack_tokens_forward(
    const Tensor* k_seq, const Tensor* v_seq,
    Tensor* key_pool_i4, Tensor* value_pool_i4,
    Tensor* key_scales, Tensor* value_scales,
    Tensor* key_running_sum, Tensor* value_running_sum,
    Tensor* key_summary, Tensor* value_summary,
    const Tensor* block_ids, const Tensor* block_offsets,
    int use_hadamard
) {
    if (!k_seq || !v_seq || !key_pool_i4 || !value_pool_i4 || !key_scales || !value_scales || !block_ids || !block_offsets) return;
    if (!k_seq->data || !v_seq->data || !key_pool_i4->data || !value_pool_i4->data || !key_scales->data || !value_scales->data) return;
    if (k_seq->ndim != 3 || v_seq->ndim != 3 || key_pool_i4->ndim != 4 || value_pool_i4->ndim != 4) return;
    int KV_H = k_seq->shape[0], N_tok = k_seq->shape[1], D_h = k_seq->shape[2], D_v = v_seq->shape[2];
    int num_blocks = key_pool_i4->shape[0], Bk = key_pool_i4->shape[2], pk_d = key_pool_i4->shape[3], pv_d = value_pool_i4->shape[3];
    if (KV_H <= 0 || N_tok <= 0 || D_h <= 0 || D_v <= 0 || pk_d != (D_h + 1) / 2 || pv_d != (D_v + 1) / 2) return;
    int n_kg = (key_scales->ndim >= 4 && key_scales->shape[3] > 0) ? key_scales->shape[3] : 1;
    int n_vg = (value_scales->ndim >= 4 && value_scales->shape[3] > 0) ? value_scales->shape[3] : 1;
    int g_kd = (D_h + n_kg - 1) / n_kg, g_vd = (D_v + n_vg - 1) / n_vg;
    int had_k = use_hadamard ? p21k_pow2_div(D_h) : 1, had_v = use_hadamard ? p21k_pow2_div(D_v) : 1;
    uint8_t* kp_raw = (uint8_t*)key_pool_i4->data, *vp_raw = (uint8_t*)value_pool_i4->data;
    size_t pack_jobs = (size_t)KV_H * (size_t)N_tok;
    #pragma omp parallel for if(pack_jobs >= 32)
    for (size_t jb = 0; jb < pack_jobs; ++jb) {
        int kh = (int)(jb / (size_t)N_tok), ti = (int)(jb % (size_t)N_tok);
        int pblk = (int)get_value_as_int64(block_ids, (size_t)ti), bo = (int)get_value_as_int64(block_offsets, (size_t)ti);
        if (pblk < 0 || pblk >= num_blocks || bo < 0 || bo >= Bk) continue;
        float kbuf[256], vbuf[256];
        float* kr = (D_h <= 256) ? kbuf : (float*)malloc((size_t)D_h * sizeof(float));
        float* vr = (D_v <= 256) ? vbuf : (float*)malloc((size_t)D_v * sizeof(float));
        if (kr && vr) {
            size_t ks_in = ((size_t)kh * (size_t)N_tok + (size_t)ti) * (size_t)D_h;
            size_t vs_in = ((size_t)kh * (size_t)N_tok + (size_t)ti) * (size_t)D_v;
            for (int d = 0; d < D_h; ++d) kr[d] = p21k_rd(k_seq, ks_in + (size_t)d);
            for (int d = 0; d < D_v; ++d) vr[d] = p21k_rd(v_seq, vs_in + (size_t)d);
            if (had_k > 1) p21k_fwht_f32(kr, D_h, had_k);
            if (had_v > 1) p21k_fwht_f32(vr, D_v, had_v);
            size_t slot_idx = ((size_t)pblk * (size_t)KV_H + (size_t)kh) * (size_t)Bk + (size_t)bo;
            p21k_pack_one(kr, kp_raw + slot_idx * (size_t)pk_d, key_scales, slot_idx * (size_t)n_kg, D_h, pk_d, g_kd, n_kg);
            p21k_pack_one(vr, vp_raw + slot_idx * (size_t)pv_d, value_scales, slot_idx * (size_t)n_vg, D_v, pv_d, g_vd, n_vg);
        }
        if (kr != kbuf) free(kr);
        if (vr != vbuf) free(vr);
    }
    if (key_running_sum && key_running_sum->data && value_running_sum && value_running_sum->data &&
        key_summary && key_summary->data && value_summary && value_summary->data) {
        float* k_rs = (float*)key_running_sum->data, *v_rs = (float*)value_running_sum->data;
        #pragma omp parallel for if(KV_H >= 2 && N_tok >= 16)
        for (int kh = 0; kh < KV_H; ++kh) {
            float dq_k[256], dq_v[256];
            for (int ti = 0; ti < N_tok; ++ti) {
                int pblk = (int)get_value_as_int64(block_ids, (size_t)ti), bo = (int)get_value_as_int64(block_offsets, (size_t)ti);
                if (pblk < 0 || pblk >= num_blocks || bo < 0 || bo >= Bk) continue;
                size_t ph_idx = (size_t)pblk * (size_t)KV_H + (size_t)kh, slot_idx = ph_idx * (size_t)Bk + (size_t)bo;
                p21k_unpk_row(kp_raw + slot_idx * (size_t)pk_d, key_scales, slot_idx * (size_t)n_kg, D_h, g_kd, n_kg, dq_k);
                p21k_unpk_row(vp_raw + slot_idx * (size_t)pv_d, value_scales, slot_idx * (size_t)n_vg, D_v, g_vd, n_vg, dq_v);
                float* kacc = k_rs + ph_idx * (size_t)D_h, *vacc = v_rs + ph_idx * (size_t)D_v;
                float inv_cnt = 1.0f / (float)(bo + 1);
                for (int d = 0; d < D_h; ++d) { kacc[d] = (bo == 0) ? dq_k[d] : (kacc[d] + dq_k[d]); p21k_wr(key_summary, ph_idx * (size_t)D_h + (size_t)d, kacc[d] * inv_cnt); }
                for (int d = 0; d < D_v; ++d) { vacc[d] = (bo == 0) ? dq_v[d] : (vacc[d] + dq_v[d]); p21k_wr(value_summary, ph_idx * (size_t)D_v + (size_t)d, vacc[d] * inv_cnt); }
            }
        }
    }
}
void paged_kv_int4_dequant_tokens_forward(
    const Tensor* key_pool_i4, const Tensor* value_pool_i4,
    const Tensor* key_scales, const Tensor* value_scales,
    const Tensor* block_ids, const Tensor* block_offsets,
    Tensor* k_out, Tensor* v_out,
    int use_hadamard, int inverse_hadamard
) {
    if (!key_pool_i4 || !value_pool_i4 || !key_scales || !value_scales || !block_ids || !block_offsets || !k_out || !v_out) return;
    int KV_H = k_out->shape[0], N_tok = k_out->shape[1], D_h = k_out->shape[2], D_v = v_out->shape[2];
    int num_blocks = key_pool_i4->shape[0], Bk = key_pool_i4->shape[2], pk_d = key_pool_i4->shape[3], pv_d = value_pool_i4->shape[3];
    int n_kg = (key_scales->ndim >= 4 && key_scales->shape[3] > 0) ? key_scales->shape[3] : 1;
    int n_vg = (value_scales->ndim >= 4 && value_scales->shape[3] > 0) ? value_scales->shape[3] : 1;
    int g_kd = (D_h + n_kg - 1) / n_kg, g_vd = (D_v + n_vg - 1) / n_vg;
    int had_k = (use_hadamard && inverse_hadamard) ? p21k_pow2_div(D_h) : 1;
    int had_v = (use_hadamard && inverse_hadamard) ? p21k_pow2_div(D_v) : 1;
    const uint8_t* kp_raw = (const uint8_t*)key_pool_i4->data, *vp_raw = (const uint8_t*)value_pool_i4->data;
    size_t jobs = (size_t)KV_H * (size_t)N_tok;
    #pragma omp parallel for if(jobs >= 32)
    for (size_t jb = 0; jb < jobs; ++jb) {
        int kh = (int)(jb / (size_t)N_tok), ti = (int)(jb % (size_t)N_tok);
        int pblk = (int)get_value_as_int64(block_ids, (size_t)ti), bo = (int)get_value_as_int64(block_offsets, (size_t)ti);
        if (pblk < 0 || pblk >= num_blocks || bo < 0 || bo >= Bk) continue;
        float kr[256], vr[256];
        size_t sl = ((size_t)pblk * (size_t)KV_H + (size_t)kh) * (size_t)Bk + (size_t)bo;
        p21k_unpk_row(kp_raw + sl * (size_t)pk_d, key_scales, sl * (size_t)n_kg, D_h, g_kd, n_kg, kr);
        p21k_unpk_row(vp_raw + sl * (size_t)pv_d, value_scales, sl * (size_t)n_vg, D_v, g_vd, n_vg, vr);
        if (had_k > 1) p21k_fwht_f32(kr, D_h, had_k);
        if (had_v > 1) p21k_fwht_f32(vr, D_v, had_v);
        size_t ko = ((size_t)kh * (size_t)N_tok + (size_t)ti) * (size_t)D_h, vo = ((size_t)kh * (size_t)N_tok + (size_t)ti) * (size_t)D_v;
        for (int d = 0; d < D_h; ++d) p21k_wr(k_out, ko + (size_t)d, kr[d]);
        for (int d = 0; d < D_v; ++d) p21k_wr(v_out, vo + (size_t)d, vr[d]);
    }
}
static inline void p21k_copy_if_diff(const Tensor* src, Tensor* dst) {
    if (!src || !dst || !src->data || !dst->data || src->data == dst->data) return;
    size_t nb = dst->size * get_dtype_size(dst->dtype);
    if (nb > 0) memcpy(dst->data, src->data, nb);
}
void paged_kv_int4_append_state_forward(
    const Tensor* K, const Tensor* V,
    const Tensor* seq_pos, const Tensor* block_tables,
    const Tensor* past_kp, const Tensor* past_vp,
    const Tensor* past_ks, const Tensor* past_vs,
    const Tensor* past_ksum, const Tensor* past_vsum,
    Tensor* context_lens,
    Tensor* pres_kp, Tensor* pres_vp,
    Tensor* pres_ks, Tensor* pres_vs,
    Tensor* pres_ksum, Tensor* pres_vsum,
    int kv_num_heads, int use_hadamard
) {
    if (!K || !V || !block_tables || !context_lens || !pres_kp || !pres_vp || !pres_ks || !pres_vs) return;
    if (!K->data || !V->data || !block_tables->data || !context_lens->data || !pres_kp->data || !pres_vp->data || !pres_ks->data || !pres_vs->data) return;
    if ((K->ndim != 3 && K->ndim != 4) || V->ndim != K->ndim || pres_kp->ndim != 4 || pres_vp->ndim != 4 || block_tables->ndim != 2) return;
    p21k_copy_if_diff(past_kp, pres_kp); p21k_copy_if_diff(past_vp, pres_vp);
    p21k_copy_if_diff(past_ks, pres_ks); p21k_copy_if_diff(past_vs, pres_vs);
    p21k_copy_if_diff(past_ksum, pres_ksum); p21k_copy_if_diff(past_vsum, pres_vsum);
    int rank = K->ndim, B = K->shape[0];
    int KV_H = (rank == 4) ? K->shape[1] : (kv_num_heads > 0 ? kv_num_heads : pres_kp->shape[1]);
    int S_cur = (rank == 4) ? K->shape[2] : K->shape[1];
    if (B <= 0 || KV_H <= 0 || S_cur < 0) return;
    int D_h = (rank == 4) ? K->shape[3] : (K->shape[2] / KV_H);
    int D_v = (rank == 4) ? V->shape[3] : (V->shape[2] / KV_H);
    int num_blocks = pres_kp->shape[0], Bk = pres_kp->shape[2], pk_d = pres_kp->shape[3], pv_d = pres_vp->shape[3];
    int max_blks_seq = block_tables->shape[1];
    if (Bk <= 0 || D_h <= 0 || D_v <= 0 || pk_d != (D_h + 1) / 2 || pv_d != (D_v + 1) / 2) return;
    int n_kg = (pres_ks->ndim >= 4 && pres_ks->shape[3] > 0) ? pres_ks->shape[3] : 1;
    int n_vg = (pres_vs->ndim >= 4 && pres_vs->shape[3] > 0) ? pres_vs->shape[3] : 1;
    int g_kd = (D_h + n_kg - 1) / n_kg, g_vd = (D_v + n_vg - 1) / n_vg;
    int had_k = use_hadamard ? p21k_pow2_div(D_h) : 1, had_v = use_hadamard ? p21k_pow2_div(D_v) : 1;
    uint8_t* kp_raw = (uint8_t*)pres_kp->data, *vp_raw = (uint8_t*)pres_vp->data;
    int pos_stride = (seq_pos && seq_pos->ndim >= 2) ? seq_pos->shape[1] : 1;
    for (int b = 0; b < B; ++b) {
        int start_pos = (seq_pos && seq_pos->data && seq_pos->size > (size_t)b * (size_t)pos_stride)
            ? (int)get_value_as_int64(seq_pos, (size_t)b * (size_t)pos_stride) : 0;
        if (start_pos < 0) start_pos = 0;
        int new_len = start_pos + S_cur;
        if (context_lens->dtype == DTYPE_INT32) ((int32_t*)context_lens->data)[b] = (int32_t)new_len;
        else if (context_lens->dtype == DTYPE_INT64) ((int64_t*)context_lens->data)[b] = (int64_t)new_len;
        else set_tensor_value_from_float(context_lens, (size_t)b, (double)new_len);
        if (S_cur <= 0) continue;
        size_t p_jobs = (size_t)KV_H * (size_t)S_cur;
        #pragma omp parallel for if(p_jobs >= 32)
        for (size_t jb = 0; jb < p_jobs; ++jb) {
            int kh = (int)(jb / (size_t)S_cur), ti = (int)(jb % (size_t)S_cur);
            int abs_t = start_pos + ti, lb = abs_t / Bk, bo = abs_t % Bk;
            if (lb < 0 || lb >= max_blks_seq) continue;
            int pblk = (int)get_value_as_int64(block_tables, (size_t)b * (size_t)max_blks_seq + (size_t)lb);
            if (pblk < 0 || pblk >= num_blocks) continue;
            float kr[256], vr[256];
            size_t ko = (rank == 4) ? ((((size_t)b * (size_t)KV_H + (size_t)kh) * (size_t)S_cur + (size_t)ti) * (size_t)D_h)
                                    : ((((size_t)b * (size_t)S_cur + (size_t)ti) * (size_t)KV_H + (size_t)kh) * (size_t)D_h);
            size_t vo = (rank == 4) ? ((((size_t)b * (size_t)KV_H + (size_t)kh) * (size_t)S_cur + (size_t)ti) * (size_t)D_v)
                                    : ((((size_t)b * (size_t)S_cur + (size_t)ti) * (size_t)KV_H + (size_t)kh) * (size_t)D_v);
            for (int d = 0; d < D_h; ++d) kr[d] = p21k_rd(K, ko + (size_t)d);
            for (int d = 0; d < D_v; ++d) vr[d] = p21k_rd(V, vo + (size_t)d);
            if (had_k > 1) p21k_fwht_f32(kr, D_h, had_k);
            if (had_v > 1) p21k_fwht_f32(vr, D_v, had_v);
            size_t sl = ((size_t)pblk * (size_t)KV_H + (size_t)kh) * (size_t)Bk + (size_t)bo;
            p21k_pack_one(kr, kp_raw + sl * (size_t)pk_d, pres_ks, sl * (size_t)n_kg, D_h, pk_d, g_kd, n_kg);
            p21k_pack_one(vr, vp_raw + sl * (size_t)pv_d, pres_vs, sl * (size_t)n_vg, D_v, pv_d, g_vd, n_vg);
        }
        int has_ks = (pres_ksum && pres_ksum->data && pres_ksum->size >= (size_t)num_blocks * (size_t)KV_H * (size_t)D_h) ? 1 : 0;
        int has_vs = (pres_vsum && pres_vsum->data && pres_vsum->size >= (size_t)num_blocks * (size_t)KV_H * (size_t)D_v) ? 1 : 0;
        if (has_ks || has_vs) {
            int lb0 = start_pos / Bk, lb1 = (new_len - 1) / Bk;
            if (lb1 >= max_blks_seq) lb1 = max_blks_seq - 1;
            for (int lb = lb0; lb <= lb1; ++lb) {
                int pblk = (int)get_value_as_int64(block_tables, (size_t)b * (size_t)max_blks_seq + (size_t)lb);
                if (pblk < 0 || pblk >= num_blocks) continue;
                int tcnt = (new_len - lb * Bk > Bk) ? Bk : (new_len - lb * Bk);
                if (tcnt <= 0) continue;
                float inv_n = 1.0f / (float)tcnt;
                for (int kh = 0; kh < KV_H; ++kh) {
                    float ka[256] = {0}, va[256] = {0}, dqk[256], dqv[256];
                    size_t ph = (size_t)pblk * (size_t)KV_H + (size_t)kh;
                    for (int bo = 0; bo < tcnt; ++bo) {
                        size_t sl = ph * (size_t)Bk + (size_t)bo;
                        if (has_ks) { p21k_unpk_row(kp_raw + sl * (size_t)pk_d, pres_ks, sl * (size_t)n_kg, D_h, g_kd, n_kg, dqk); for (int d = 0; d < D_h; ++d) ka[d] += dqk[d]; }
                        if (has_vs) { p21k_unpk_row(vp_raw + sl * (size_t)pv_d, pres_vs, sl * (size_t)n_vg, D_v, g_vd, n_vg, dqv); for (int d = 0; d < D_v; ++d) va[d] += dqv[d]; }
                    }
                    if (has_ks) for (int d = 0; d < D_h; ++d) p21k_wr(pres_ksum, ph * (size_t)D_h + (size_t)d, ka[d] * inv_n);
                    if (has_vs) for (int d = 0; d < D_v; ++d) p21k_wr(pres_vsum, ph * (size_t)D_v + (size_t)d, va[d] * inv_n);
                }
            }
        }
    }
}
