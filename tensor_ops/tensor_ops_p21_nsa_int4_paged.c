#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "tensor_ops_internal.h"
#include "internal/fast_math.h"
static inline int p21_pow2_div(int d) { int p = 1; while ((p << 1) <= d && (d % (p << 1)) == 0) p <<= 1; return p; }
static inline void p21_fwht_f32(float* x, int dim, int blk) {
    if (blk <= 1 || (blk & (blk - 1)) != 0 || (dim % blk) != 0) return;
    float inv = 1.0f / sqrtf((float)blk);
    for (int off = 0; off < dim; off += blk) {
        float* v = x + off;
        for (int len = 1; len < blk; len <<= 1)
            for (int i = 0; i < blk; i += (len << 1))
                for (int j = 0; j < len; ++j) { float a = v[i + j], b = v[i + j + len]; v[i + j] = a + b; v[i + j + len] = a - b; }
        for (int i = 0; i < blk; ++i) v[i] *= inv;
    }
}
static inline int8_t p21_unpk_i4(const uint8_t* p, int d) {
    uint8_t nib = (d & 1) ? ((p[d >> 1] >> 4) & 0x0FU) : (p[d >> 1] & 0x0FU);
    return (nib & 0x08U) ? (int8_t)(nib | 0xF0U) : (int8_t)nib;
}
static inline float p21_q_tc(float x, int tc_mode) {
    if (tc_mode == NSA_TC_MODE_FP16_TC) return float16_to_float(float_to_float16(x));
    return (tc_mode == NSA_TC_MODE_BF16_TC) ? bfloat16_to_float(float_to_bfloat16(x)) : x;
}
static inline int p21_res_tc(int tc_mode, DataType dt) {
    if (tc_mode == NSA_TC_MODE_FP16_TC || tc_mode == NSA_TC_MODE_BF16_TC || tc_mode == NSA_TC_MODE_FP32) return tc_mode;
    if (dt == DTYPE_BFLOAT16) return NSA_TC_MODE_BF16_TC;
    return (dt == DTYPE_FLOAT64) ? NSA_TC_MODE_FP32 : NSA_TC_MODE_FP16_TC;
}
static inline float p21_sig(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}
static inline float p21_gate_act(float x, int gate_mode) {
    if (gate_mode == NSA_GATE_SIGMOID) return p21_sig(x);
    if (gate_mode == NSA_GATE_SWISH) return (x < -80.0f) ? 0.0f : ((x > 80.0f) ? x : (x / (1.0f + expf(-x))));
    return 1.0f;
}
static inline size_t p21_q_off(int rank, int b, int qh, int sq, int Q_H, int S_q, int D) {
    return (rank == 4) ? ((((size_t)b * (size_t)Q_H + (size_t)qh) * (size_t)S_q + (size_t)sq) * (size_t)D)
                       : ((((size_t)b * (size_t)S_q + (size_t)sq) * (size_t)Q_H + (size_t)qh) * (size_t)D);
}
static inline float p21_rd(const Tensor* t, size_t idx) {
    if (t->dtype == DTYPE_FLOAT32) return ((const float*)t->data)[idx];
    if (t->dtype == DTYPE_FLOAT16) return float16_to_float(((const uint16_t*)t->data)[idx]);
    return (float)get_value_as_double(t, idx);
}
static inline void p21_wr(Tensor* t, size_t idx, float v) {
    if (t->dtype == DTYPE_FLOAT32) ((float*)t->data)[idx] = v;
    else if (t->dtype == DTYPE_FLOAT16) ((uint16_t*)t->data)[idx] = float_to_float16(v);
    else set_tensor_value_from_float(t, idx, (double)v);
}
static inline void p21_unpk_row(const uint8_t* qrow, const Tensor* sc_t, size_t sc_base, int D, int g_dim, int n_grp, int tc_mode, float* dst) {
    for (int g = 0; g < n_grp; ++g) {
        int d0 = g * g_dim, d1 = (d0 + g_dim < D) ? (d0 + g_dim) : D;
        float sc = p21_rd(sc_t, sc_base + (size_t)g);
        for (int d = d0; d < d1; ++d) dst[d] = p21_q_tc((float)p21_unpk_i4(qrow, d) * sc, tc_mode);
    }
}
static inline void p21_online_upd(
    const float* scs, const float* V_blk, int s0, int tcnt, int w_min, int D_v, int eff_tc,
    float* m_io, float* l_io, float* o_io
) {
    float mt = -INFINITY;
    for (int bo = 0; bo < tcnt; ++bo) if (s0 + bo >= w_min && scs[bo] > mt) mt = scs[bo];
    if (!isfinite(mt)) return;
    float mn = (*m_io > mt) ? *m_io : mt;
    float al = isfinite(*m_io) ? expf(*m_io - mn) : 0.0f;
    for (int d = 0; d < D_v; ++d) o_io[d] *= al;
    float la = (*l_io) * al;
    for (int bo = 0; bo < tcnt; ++bo) {
        if (s0 + bo < w_min || !isfinite(scs[bo])) continue;
        float p = expf(scs[bo] - mn), pq = p21_q_tc(p, eff_tc);
        la += p;
        const float* vr = V_blk + (size_t)bo * (size_t)D_v;
        for (int d = 0; d < D_v; ++d) o_io[d] += pq * vr[d];
    }
    *m_io = mn; *l_io = la;
}
void paged_nsa_kv_int4_attention_forward(
    const Tensor* Q, const Tensor* key_cache_i4, const Tensor* value_cache_i4, const Tensor* key_scales, const Tensor* value_scales,
    const Tensor* block_tables, const Tensor* context_lens, const Tensor* key_summary, const Tensor* value_summary,
    const Tensor* attn_gate, const Tensor* branch_gates, Tensor* Y, int q_num_heads, int kv_num_heads,
    float scale, int is_causal, int top_k_blocks, int init_blocks, int local_window_tokens,
    int gate_mode, int tc_mode, int use_hadamard, int value_head_dim, float cmp_weight, float softcap
) {
    if (!Q || !key_cache_i4 || !value_cache_i4 || !key_scales || !value_scales || !block_tables || !context_lens || !Y) return;
    if (!Q->data || !key_cache_i4->data || !value_cache_i4->data || !key_scales->data || !value_scales->data || !block_tables->data || !context_lens->data || !Y->data) return;
    if ((Q->ndim != 3 && Q->ndim != 4) || key_cache_i4->ndim != 4 || value_cache_i4->ndim != 4 || block_tables->ndim != 2 || context_lens->ndim != 1) return;
    int rank = Q->ndim, B = Q->shape[0];
    int Q_H = (rank == 4) ? Q->shape[1] : q_num_heads, S_q = (rank == 4) ? Q->shape[2] : Q->shape[1];
    if (B <= 0 || Q_H <= 0 || S_q <= 0) return;
    int D_h = (rank == 4) ? Q->shape[3] : (Q->shape[2] / Q_H);
    int num_blocks = key_cache_i4->shape[0], KV_H = key_cache_i4->shape[1], Bk = key_cache_i4->shape[2];
    int pk_d = key_cache_i4->shape[3], pv_d = value_cache_i4->shape[3];
    int D_v = (value_head_dim > 0) ? value_head_dim : (pv_d * 2);
    if ((kv_num_heads > 0 && KV_H != kv_num_heads) || KV_H <= 0 || (Q_H % KV_H) != 0 || Bk <= 0 || D_h <= 0 || D_v <= 0) return;
    if (pk_d != (D_h + 1) / 2 || pv_d != (D_v + 1) / 2 || value_cache_i4->shape[0] != num_blocks || value_cache_i4->shape[1] != KV_H || value_cache_i4->shape[2] != Bk) return;
    if (block_tables->shape[0] != B || context_lens->shape[0] != B) return;
    int max_blks_seq = block_tables->shape[1], grp = Q_H / KV_H;
    int n_kg = (key_scales->ndim >= 4 && key_scales->shape[3] > 0) ? key_scales->shape[3] : 1;
    int n_vg = (value_scales->ndim >= 4 && value_scales->shape[3] > 0) ? value_scales->shape[3] : 1;
    int g_kd = (D_h + n_kg - 1) / n_kg, g_vd = (D_v + n_vg - 1) / n_vg;
    int had_k = use_hadamard ? p21_pow2_div(D_h) : 1, had_v = use_hadamard ? p21_pow2_div(D_v) : 1;
    int eff_tc = p21_res_tc(tc_mode, Q->dtype);
    int eff_top_k = (top_k_blocks > 0) ? top_k_blocks : 4, eff_init = (init_blocks >= 0) ? init_blocks : 1, eff_win = local_window_tokens;
    float eff_sc = (scale == 0.0f) ? (1.0f / sqrtf((float)D_h)) : scale;
    int has_ksum = (key_summary && key_summary->data && key_summary->size >= (size_t)num_blocks * (size_t)KV_H * (size_t)D_h) ? 1 : 0;
    int has_vsum = (value_summary && value_summary->data && value_summary->size >= (size_t)num_blocks * (size_t)KV_H * (size_t)D_v) ? 1 : 0;
    int has_gate = (attn_gate && attn_gate->data && gate_mode != NSA_GATE_NONE && attn_gate->size >= Y->size) ? 1 : 0;
    int gate_rank = has_gate ? attn_gate->ndim : rank;
    int has_bg = (branch_gates && branch_gates->data && branch_gates->size >= (size_t)B * (size_t)Q_H * (size_t)S_q * 3U) ? 1 : 0;
    int mode_3br = (has_bg || cmp_weight > 0.0f) ? 1 : 0;
    const uint8_t* kp_raw = (const uint8_t*)key_cache_i4->data, *vp_raw = (const uint8_t*)value_cache_i4->data;
    int Bq = (is_causal == 2 && S_q <= 16) ? 1 : 16, num_qt = (S_q + Bq - 1) / Bq;
    size_t jobs = (size_t)B * (size_t)KV_H * (size_t)num_qt;
    #pragma omp parallel if(jobs >= 2)
    {
        int max_rows = grp * Bq;
        size_t ws_cnt = (size_t)max_rows * ((size_t)D_h + 3U * (size_t)D_v + (size_t)max_blks_seq + 4U) +
                        (size_t)max_blks_seq * (1U + (size_t)D_h + (size_t)D_v) + (size_t)Bk * (size_t)(D_h + D_v + 1) + (size_t)D_v;
        float* ws = (float*)malloc(ws_cnt * sizeof(float));
        int* ibuf = (int*)malloc((size_t)max_blks_seq * 2U * sizeof(int));
        if (ws && ibuf) {
            float* Q_grp = ws, *O_slc = Q_grp + (size_t)max_rows * (size_t)D_h;
            float* O_cmp = O_slc + (size_t)max_rows * (size_t)D_v, *O_win = O_cmp + (size_t)max_rows * (size_t)D_v;
            float* P_cmp = O_win + (size_t)max_rows * (size_t)D_v, *imp = P_cmp + (size_t)max_rows * (size_t)max_blks_seq;
            float* kc_loc = imp + (size_t)max_blks_seq, *vc_loc = kc_loc + (size_t)max_blks_seq * (size_t)D_h;
            float* K_blk = vc_loc + (size_t)max_blks_seq * (size_t)D_v, *V_blk = K_blk + (size_t)Bk * (size_t)D_h;
            float* scs = V_blk + (size_t)Bk * (size_t)D_v, *ms = scs + Bk, *ls = ms + max_rows, *mw = ls + max_rows, *lw = mw + max_rows, *orow = lw + max_rows;
            int* sel_idx = ibuf, *mask_blk = ibuf + max_blks_seq;
            #pragma omp for
            for (size_t job = 0; job < jobs; ++job) {
                int qt = (int)(job % (size_t)num_qt);
                size_t bkh = job / (size_t)num_qt;
                int b = (int)(bkh / (size_t)KV_H), kvh = (int)(bkh % (size_t)KV_H);
                int q0 = qt * Bq, br = (q0 + Bq <= S_q) ? Bq : (S_q - q0);
                int ctx_len = (int)get_value_as_int64(context_lens, (size_t)b);
                if (ctx_len <= 0) {
                    for (int j = 0; j < grp; ++j) for (int r = 0; r < br; ++r) {
                        size_t yo = p21_q_off(rank, b, kvh * grp + j, q0 + r, Q_H, S_q, D_v);
                        for (int d = 0; d < D_v; ++d) p21_wr(Y, yo + (size_t)d, 0.0f);
                    }
                    continue;
                }
                int q_abs0 = (ctx_len >= S_q) ? (ctx_len - S_q + q0) : q0, q_abs_last = q_abs0 + br - 1;
                int lim_max = is_causal ? ((q_abs_last + 1 < ctx_len) ? (q_abs_last + 1) : ctx_len) : ctx_len;
                int n_act = (lim_max + Bk - 1) / Bk;
                if (n_act > max_blks_seq) n_act = max_blks_seq;
                int rows = grp * br;
                for (int j = 0; j < grp; ++j) {
                    int qh = kvh * grp + j;
                    for (int r = 0; r < br; ++r) {
                        size_t qo = p21_q_off(rank, b, qh, q0 + r, Q_H, S_q, D_h);
                        float* qd = Q_grp + (size_t)(j * br + r) * (size_t)D_h;
                        for (int d = 0; d < D_h; ++d) qd[d] = p21_rd(Q, qo + (size_t)d);
                        if (had_k > 1) p21_fwht_f32(qd, D_h, had_k);
                        for (int d = 0; d < D_h; ++d) qd[d] = p21_q_tc(qd[d], eff_tc);
                    }
                }
                for (int lb = 0; lb < n_act; ++lb) {
                    int pblk = (int)get_value_as_int64(block_tables, (size_t)b * (size_t)max_blks_seq + (size_t)lb);
                    float* kcd = kc_loc + (size_t)lb * (size_t)D_h, *vcd = vc_loc + (size_t)lb * (size_t)D_v;
                    if (pblk < 0 || pblk >= num_blocks) {
                        memset(kcd, 0, (size_t)D_h * sizeof(float));
                        if (mode_3br) memset(vcd, 0, (size_t)D_v * sizeof(float));
                        continue;
                    }
                    int tcnt = (lim_max - lb * Bk > Bk) ? Bk : (lim_max - lb * Bk);
                    size_t ph_idx = (size_t)pblk * (size_t)KV_H + (size_t)kvh;
                    if (has_ksum && tcnt == Bk) {
                        for (int d = 0; d < D_h; ++d) kcd[d] = p21_q_tc(p21_rd(key_summary, ph_idx * (size_t)D_h + (size_t)d), eff_tc);
                    } else {
                        memset(kcd, 0, (size_t)D_h * sizeof(float));
                        float inv_n = 1.0f / (float)(tcnt > 0 ? tcnt : 1);
                        for (int bo = 0; bo < tcnt; ++bo) {
                            size_t sl = ph_idx * (size_t)Bk + (size_t)bo;
                            p21_unpk_row(kp_raw + sl * (size_t)pk_d, key_scales, sl * (size_t)n_kg, D_h, g_kd, n_kg, NSA_TC_MODE_FP32, K_blk);
                            for (int d = 0; d < D_h; ++d) kcd[d] += K_blk[d];
                        }
                        for (int d = 0; d < D_h; ++d) kcd[d] = p21_q_tc(kcd[d] * inv_n, eff_tc);
                    }
                    if (mode_3br) {
                        if (has_vsum && tcnt == Bk) {
                            for (int d = 0; d < D_v; ++d) vcd[d] = p21_q_tc(p21_rd(value_summary, ph_idx * (size_t)D_v + (size_t)d), eff_tc);
                        } else {
                            memset(vcd, 0, (size_t)D_v * sizeof(float));
                            float inv_n = 1.0f / (float)(tcnt > 0 ? tcnt : 1);
                            for (int bo = 0; bo < tcnt; ++bo) {
                                size_t sl = ph_idx * (size_t)Bk + (size_t)bo;
                                p21_unpk_row(vp_raw + sl * (size_t)pv_d, value_scales, sl * (size_t)n_vg, D_v, g_vd, n_vg, NSA_TC_MODE_FP32, V_blk);
                                for (int d = 0; d < D_v; ++d) vcd[d] += V_blk[d];
                            }
                            for (int d = 0; d < D_v; ++d) vcd[d] = p21_q_tc(vcd[d] * inv_n, eff_tc);
                        }
                    }
                }
                memset(imp, 0, (size_t)n_act * sizeof(float));
                memset(O_cmp, 0, (size_t)rows * (size_t)D_v * sizeof(float));
                for (int r_i = 0; r_i < rows; ++r_i) {
                    int r = r_i % br, q_abs = q_abs0 + r;
                    int lim_q = is_causal ? ((q_abs + 1 < ctx_len) ? (q_abs + 1) : ctx_len) : ctx_len;
                    int nb_q = (lim_q + Bk - 1) / Bk;
                    if (nb_q > n_act) nb_q = n_act;
                    float* pr = P_cmp + (size_t)r_i * (size_t)max_blks_seq;
                    const float* qr = Q_grp + (size_t)r_i * (size_t)D_h;
                    float mc = -INFINITY;
                    for (int lb = 0; lb < nb_q; ++lb) {
                        const float* kcd = kc_loc + (size_t)lb * (size_t)D_h;
                        float dot = 0.0f;
                        for (int d = 0; d < D_h; ++d) dot += qr[d] * kcd[d];
                        float sc = dot * eff_sc;
                        if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                        pr[lb] = sc;
                        if (sc > mc) mc = sc;
                    }
                    float lc = 0.0f;
                    for (int lb = 0; lb < nb_q; ++lb) { pr[lb] = expf(pr[lb] - mc); lc += pr[lb]; }
                    float inv_lc = (lc > 0.0f) ? (1.0f / lc) : 0.0f;
                    for (int lb = 0; lb < nb_q; ++lb) {
                        float p = pr[lb] * inv_lc;
                        imp[lb] += p;
                        if (mode_3br) {
                            float pq = p21_q_tc(p, eff_tc);
                            const float* vcd = vc_loc + (size_t)lb * (size_t)D_v;
                            float* oc = O_cmp + (size_t)r_i * (size_t)D_v;
                            for (int d = 0; d < D_v; ++d) oc[d] += pq * vcd[d];
                        }
                    }
                }
                memset(mask_blk, 0, (size_t)n_act * sizeof(int));
                int win_first = (eff_win > 0) ? (((q_abs0 - eff_win + 1) > 0 ? (q_abs0 - eff_win + 1) : 0) / Bk) : n_act;
                for (int lb = 0; lb < n_act && lb < eff_init; ++lb) mask_blk[lb] |= 1;
                if (eff_win > 0) for (int lb = win_first; lb < n_act; ++lb) mask_blk[lb] |= 2;
                for (int ks = 0; ks < eff_top_k; ++ks) {
                    int best = -1;
                    float best_v = -1.0f;
                    for (int lb = 0; lb < n_act; ++lb) {
                        if (mode_3br ? (mask_blk[lb] & 1) : (mask_blk[lb] != 0)) continue;
                        if (imp[lb] > best_v) { best_v = imp[lb]; best = lb; }
                    }
                    if (best < 0) break;
                    mask_blk[best] |= 1;
                }
                int n_sel = 0;
                for (int lb = 0; lb < n_act; ++lb) if (mask_blk[lb] != 0) sel_idx[n_sel++] = lb;
                for (int r_i = 0; r_i < rows; ++r_i) { ms[r_i] = -INFINITY; ls[r_i] = 0.0f; mw[r_i] = -INFINITY; lw[r_i] = 0.0f; }
                memset(O_slc, 0, (size_t)rows * (size_t)D_v * sizeof(float));
                if (mode_3br) memset(O_win, 0, (size_t)rows * (size_t)D_v * sizeof(float));
                for (int si = 0; si < n_sel; ++si) {
                    int lb = sel_idx[si];
                    int pblk = (int)get_value_as_int64(block_tables, (size_t)b * (size_t)max_blks_seq + (size_t)lb);
                    if (pblk < 0 || pblk >= num_blocks) continue;
                    int s0 = lb * Bk, tcnt = (lim_max - s0 > Bk) ? Bk : (lim_max - s0);
                    int in_slc = mode_3br ? ((mask_blk[lb] & 1) != 0) : 1, in_win = mode_3br ? ((mask_blk[lb] & 2) != 0) : 0;
                    size_t ph_base = ((size_t)pblk * (size_t)KV_H + (size_t)kvh) * (size_t)Bk;
                    for (int bo = 0; bo < tcnt; ++bo) {
                        size_t sl = ph_base + (size_t)bo;
                        p21_unpk_row(kp_raw + sl * (size_t)pk_d, key_scales, sl * (size_t)n_kg, D_h, g_kd, n_kg, eff_tc, K_blk + (size_t)bo * (size_t)D_h);
                        p21_unpk_row(vp_raw + sl * (size_t)pv_d, value_scales, sl * (size_t)n_vg, D_v, g_vd, n_vg, eff_tc, V_blk + (size_t)bo * (size_t)D_v);
                    }
                    for (int r_i = 0; r_i < rows; ++r_i) {
                        int r = r_i % br, q_abs = q_abs0 + r;
                        int lim_q = is_causal ? ((q_abs + 1 < ctx_len) ? (q_abs + 1) : ctx_len) : ctx_len;
                        const float* qr = Q_grp + (size_t)r_i * (size_t)D_h;
                        for (int bo = 0; bo < tcnt; ++bo) {
                            if (s0 + bo >= lim_q) { scs[bo] = -INFINITY; continue; }
                            float dot = 0.0f;
                            const float* kr = K_blk + (size_t)bo * (size_t)D_h;
                            for (int d = 0; d < D_h; ++d) dot += qr[d] * kr[d];
                            float sc = dot * eff_sc;
                            if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                            scs[bo] = sc;
                        }
                        if (in_slc) p21_online_upd(scs, V_blk, s0, tcnt, 0, D_v, eff_tc, &ms[r_i], &ls[r_i], O_slc + (size_t)r_i * (size_t)D_v);
                        if (in_win) {
                            int w_min = (eff_win > 0 && (q_abs - eff_win + 1) > 0) ? (q_abs - eff_win + 1) : 0;
                            p21_online_upd(scs, V_blk, s0, tcnt, w_min, D_v, eff_tc, &mw[r_i], &lw[r_i], O_win + (size_t)r_i * (size_t)D_v);
                        }
                    }
                }
                for (int j = 0; j < grp; ++j) {
                    int qh = kvh * grp + j;
                    for (int r = 0; r < br; ++r) {
                        int r_i = j * br + r;
                        float inv_ls = (ls[r_i] > 0.0f) ? (1.0f / ls[r_i]) : 0.0f;
                        const float* os = O_slc + (size_t)r_i * (size_t)D_v;
                        size_t yo = p21_q_off(rank, b, qh, q0 + r, Q_H, S_q, D_v);
                        size_t go = has_gate ? p21_q_off(gate_rank, b, qh, q0 + r, Q_H, S_q, D_v) : 0;
                        float gc = 0.0f, gs = 1.0f, gw = 0.0f;
                        if (mode_3br) {
                            if (has_bg) {
                                size_t bgo = (((size_t)b * (size_t)S_q + (size_t)(q0 + r)) * (size_t)Q_H + (size_t)qh) * 3U;
                                gc = p21_sig(p21_rd(branch_gates, bgo));
                                gs = p21_sig(p21_rd(branch_gates, bgo + 1U));
                                gw = (eff_win > 0) ? p21_sig(p21_rd(branch_gates, bgo + 2U)) : 0.0f;
                            } else {
                                float hw = (eff_win > 0) ? 1.0f : 0.0f, inv_w = 1.0f / (1.0f + cmp_weight + hw);
                                gc = cmp_weight * inv_w; gs = inv_w; gw = hw * inv_w;
                            }
                        }
                        float inv_lw = (mode_3br && lw[r_i] > 0.0f) ? (1.0f / lw[r_i]) : 0.0f;
                        const float* oc = O_cmp + (size_t)r_i * (size_t)D_v, *ow = O_win + (size_t)r_i * (size_t)D_v;
                        for (int d = 0; d < D_v; ++d) orow[d] = mode_3br ? (gc * oc[d] + gs * (os[d] * inv_ls) + gw * (ow[d] * inv_lw)) : (os[d] * inv_ls);
                        if (had_v > 1) p21_fwht_f32(orow, D_v, had_v);
                        for (int d = 0; d < D_v; ++d) {
                            float val = orow[d];
                            if (has_gate) val *= p21_gate_act(p21_rd(attn_gate, go + (size_t)d), gate_mode);
                            p21_wr(Y, yo + (size_t)d, val);
                        }
                    }
                }
            }
        }
        free(ws);
        free(ibuf);
    }
}
