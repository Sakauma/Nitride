#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "tensor_ops_internal.h"
#include "internal/fast_math.h"
static inline float p20_q_tc(float x, int tc_mode) {
    if (tc_mode == NSA_TC_MODE_FP16_TC) return float16_to_float(float_to_float16(x));
    return (tc_mode == NSA_TC_MODE_BF16_TC) ? bfloat16_to_float(float_to_bfloat16(x)) : x;
}
static inline int p20_resolve_tc(int tc_mode, DataType dt) {
    if (tc_mode == NSA_TC_MODE_FP16_TC || tc_mode == NSA_TC_MODE_BF16_TC || tc_mode == NSA_TC_MODE_FP32) return tc_mode;
    if (dt == DTYPE_BFLOAT16) return NSA_TC_MODE_BF16_TC;
    return (dt == DTYPE_FLOAT64) ? NSA_TC_MODE_FP32 : NSA_TC_MODE_FP16_TC;
}
static inline float p20_sig(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}
static inline float p20_gate_act(float x, int gate_mode) {
    if (gate_mode == NSA_GATE_SIGMOID) return p20_sig(x);
    if (gate_mode == NSA_GATE_SWISH) return (x < -80.0f) ? 0.0f : ((x > 80.0f) ? x : (x / (1.0f + expf(-x))));
    return 1.0f;
}
static inline size_t p20_qo_off(int rank, int b, int h, int s, int H, int S, int D) {
    return (rank == 4) ? ((((size_t)b * (size_t)H + (size_t)h) * (size_t)S + (size_t)s) * (size_t)D)
                       : ((((size_t)b * (size_t)S + (size_t)s) * (size_t)H + (size_t)h) * (size_t)D);
}
static inline size_t p20_kv_cur_off(int rank, int b, int kh, int s, int KV_H, int S, int D) {
    return (rank == 4) ? ((((size_t)b * (size_t)KV_H + (size_t)kh) * (size_t)S + (size_t)s) * (size_t)D)
                       : ((((size_t)b * (size_t)S + (size_t)s) * (size_t)KV_H + (size_t)kh) * (size_t)D);
}
static inline float p20_rd(const Tensor* t, size_t idx) {
    return (t->dtype == DTYPE_FLOAT32) ? ((const float*)t->data)[idx] : (float)get_value_as_double(t, idx);
}
static inline void p20_wr(Tensor* t, size_t idx, float v) {
    if (t->dtype == DTYPE_FLOAT32) ((float*)t->data)[idx] = v;
    else set_tensor_value_from_float(t, idx, (double)v);
}
static void p20_write_kv_strided(
    const Tensor* past_t, const Tensor* cur_t, Tensor* pres_t,
    int rank, int B, int kv_heads, int past_seq, int cur_seq, int dim, int seq_stride, int past_stride
) {
    if (!pres_t || !pres_t->data || pres_t->size == 0) return;
    size_t eb = get_dtype_size(pres_t->dtype);
    int same_p = (past_t && past_t->dtype == pres_t->dtype), same_c = (cur_t && cur_t->dtype == pres_t->dtype);
    int in_place = (past_t && past_t->data == pres_t->data && seq_stride == past_stride);
    #pragma omp parallel for collapse(2) if((size_t)B * (size_t)kv_heads * (size_t)(cur_seq + 1) * (size_t)dim >= 8192)
    for (int b = 0; b < B; ++b) {
        for (int kh = 0; kh < kv_heads; ++kh) {
            size_t dst_h = ((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)seq_stride * (size_t)dim;
            if (!in_place && past_seq > 0 && past_t && past_t->data) {
                size_t src_p = ((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)past_stride * (size_t)dim;
                size_t cnt = (size_t)past_seq * (size_t)dim;
                if (same_p && eb > 0) memcpy((uint8_t*)pres_t->data + dst_h * eb, (const uint8_t*)past_t->data + src_p * eb, cnt * eb);
                else for (size_t i = 0; i < cnt; ++i) copy_tensor_element(pres_t, dst_h + i, past_t, src_p + i);
            }
            if (cur_seq > 0 && cur_t && cur_t->data) {
                size_t dst_c = dst_h + (size_t)past_seq * (size_t)dim;
                for (int s = 0; s < cur_seq; ++s) {
                    size_t src_off = p20_kv_cur_off(rank, b, kh, s, kv_heads, cur_seq, dim);
                    size_t dst_off = dst_c + (size_t)s * (size_t)dim;
                    if (same_c && eb > 0) memcpy((uint8_t*)pres_t->data + dst_off * eb, (const uint8_t*)cur_t->data + src_off * eb, (size_t)dim * eb);
                    else for (int d = 0; d < dim; ++d) copy_tensor_element(pres_t, dst_off + (size_t)d, cur_t, src_off + (size_t)d);
                }
            }
        }
    }
}
static inline float p20_kv_elem(
    const Tensor* eff_t, const Tensor* past_t, const Tensor* cur_t,
    int rank, int b, int kh, int k_idx, int kv_heads, int past_seq, int cur_seq, int dim, int seq_stride, int past_stride, int d
) {
    if (eff_t) return p20_rd(eff_t, ((((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)seq_stride + (size_t)k_idx) * (size_t)dim) + (size_t)d);
    if (k_idx < past_seq) return p20_rd(past_t, ((((size_t)b * (size_t)kv_heads + (size_t)kh) * (size_t)past_stride + (size_t)k_idx) * (size_t)dim) + (size_t)d);
    return p20_rd(cur_t, p20_kv_cur_off(rank, b, kh, k_idx - past_seq, kv_heads, cur_seq, dim) + (size_t)d);
}
static inline void p20_online_upd(
    const float* scores, const float* V_blk, int s0, int tcnt, int w_min, int D_v, int eff_tc,
    float* m_io, float* l_io, float* o_io
) {
    float mt = -INFINITY;
    for (int bo = 0; bo < tcnt; ++bo) if (s0 + bo >= w_min && scores[bo] > mt) mt = scores[bo];
    if (!isfinite(mt)) return;
    float mn = (*m_io > mt) ? *m_io : mt;
    float al = isfinite(*m_io) ? expf(*m_io - mn) : 0.0f;
    for (int d = 0; d < D_v; ++d) o_io[d] *= al;
    float la = (*l_io) * al;
    for (int bo = 0; bo < tcnt; ++bo) {
        if (s0 + bo < w_min || !isfinite(scores[bo])) continue;
        float p = expf(scores[bo] - mn), pq = p20_q_tc(p, eff_tc);
        la += p;
        const float* vr = V_blk + (size_t)bo * (size_t)D_v;
        for (int d = 0; d < D_v; ++d) o_io[d] += pq * vr[d];
    }
    *m_io = mn;
    *l_io = la;
}
void nsa_block_sparse_attention_forward(
    const Tensor* Q, const Tensor* K, const Tensor* V,
    const Tensor* attn_gate, const Tensor* past_key, const Tensor* past_value,
    const Tensor* branch_gates,
    Tensor* Y, Tensor* present_key, Tensor* present_value,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal,
    int block_size, int top_k_blocks, int init_blocks, int local_window_tokens,
    int gate_mode, int tc_mode, float cmp_weight, float softcap, int kv_seq_stride
) {
    if (!Q || !K || !V || !Y || !Q->data || !K->data || !V->data || !Y->data) return;
    if ((Q->ndim != 3 && Q->ndim != 4) || K->ndim != Q->ndim || V->ndim != Q->ndim || Y->ndim != Q->ndim) return;
    int rank = Q->ndim, B = Q->shape[0];
    int q_heads = (rank == 4) ? Q->shape[1] : q_num_heads, kv_heads = (rank == 4) ? K->shape[1] : kv_num_heads;
    if (B <= 0 || q_heads <= 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0) return;
    int q_seq = (rank == 4) ? Q->shape[2] : Q->shape[1], cur_seq = (rank == 4) ? K->shape[2] : K->shape[1];
    int D_h = (rank == 4) ? Q->shape[3] : (Q->shape[2] / q_heads), D_v = (rank == 4) ? V->shape[3] : (V->shape[2] / kv_heads);
    if (q_seq <= 0 || cur_seq < 0 || D_h <= 0 || D_v <= 0) return;
    int past_seq = (past_key && past_key->data && past_key->ndim == 4) ? past_key->shape[2] : 0;
    int total_seq = past_seq + cur_seq;
    int seq_stride = (kv_seq_stride >= total_seq) ? kv_seq_stride : total_seq;
    int past_stride = (kv_seq_stride >= past_seq && kv_seq_stride > 0) ? kv_seq_stride : past_seq;
    p20_write_kv_strided(past_key, K, present_key, rank, B, kv_heads, past_seq, cur_seq, D_h, seq_stride, past_stride);
    p20_write_kv_strided(past_value, V, present_value, rank, B, kv_heads, past_seq, cur_seq, D_v, seq_stride, past_stride);
    if (total_seq <= 0) { memset(Y->data, 0, Y->size * get_dtype_size(Y->dtype)); return; }
    int Bk = (block_size > 0) ? ((block_size + 15) & ~15) : 64;
    Bk = (Bk < 16) ? 16 : ((Bk > 128) ? 128 : Bk);
    int eff_tc = p20_resolve_tc(tc_mode, Q->dtype);
    int eff_top_k = (top_k_blocks > 0) ? top_k_blocks : 4, eff_init = (init_blocks >= 0) ? init_blocks : 1;
    int eff_win = local_window_tokens;
    float eff_sc = (scale == 0.0f) ? (1.0f / sqrtf((float)D_h)) : scale;
    int has_gate = (attn_gate && attn_gate->data && gate_mode != NSA_GATE_NONE && attn_gate->size >= Y->size) ? 1 : 0;
    int gate_rank = has_gate ? attn_gate->ndim : rank;
    int has_bg = (branch_gates && branch_gates->data && branch_gates->size >= (size_t)B * (size_t)q_heads * (size_t)q_seq * 3U) ? 1 : 0;
    int mode_3br = (has_bg || cmp_weight > 0.0f) ? 1 : 0;
    const Tensor* eff_k = (present_key && present_key->data) ? present_key : NULL;
    const Tensor* eff_v = (present_value && present_value->data) ? present_value : NULL;
    int num_blks = (total_seq + Bk - 1) / Bk;
    size_t bkh_tot = (size_t)B * (size_t)kv_heads;
    float* k_cmp = (float*)calloc(bkh_tot * (size_t)num_blks * (size_t)D_h, sizeof(float));
    float* v_cmp = mode_3br ? (float*)calloc(bkh_tot * (size_t)num_blks * (size_t)D_v, sizeof(float)) : NULL;
    if (!k_cmp || (mode_3br && !v_cmp)) { free(k_cmp); free(v_cmp); return; }
    #pragma omp parallel for collapse(2) if(bkh_tot * (size_t)total_seq * (size_t)D_h >= 16384)
    for (size_t bkh = 0; bkh < bkh_tot; ++bkh) {
        for (int lb = 0; lb < num_blks; ++lb) {
            int b = (int)(bkh / (size_t)kv_heads), kh = (int)(bkh % (size_t)kv_heads);
            int s0 = lb * Bk, s1 = (s0 + Bk <= total_seq) ? (s0 + Bk) : total_seq;
            float inv_n = 1.0f / (float)(s1 - s0);
            float* kc_dst = k_cmp + (bkh * (size_t)num_blks + (size_t)lb) * (size_t)D_h;
            for (int d = 0; d < D_h; ++d) {
                float acc = 0.0f;
                for (int ki = s0; ki < s1; ++ki) acc += p20_kv_elem(eff_k, past_key, K, rank, b, kh, ki, kv_heads, past_seq, cur_seq, D_h, seq_stride, past_stride, d);
                kc_dst[d] = p20_q_tc(acc * inv_n, eff_tc);
            }
            if (mode_3br) {
                float* vc_dst = v_cmp + (bkh * (size_t)num_blks + (size_t)lb) * (size_t)D_v;
                for (int d = 0; d < D_v; ++d) {
                    float acc = 0.0f;
                    for (int ki = s0; ki < s1; ++ki) acc += p20_kv_elem(eff_v, past_value, V, rank, b, kh, ki, kv_heads, past_seq, cur_seq, D_v, seq_stride, past_stride, d);
                    vc_dst[d] = p20_q_tc(acc * inv_n, eff_tc);
                }
            }
        }
    }
    int grp = q_heads / kv_heads, Bq = (is_causal == 2 && q_seq <= 16) ? 1 : 16, num_qt = (q_seq + Bq - 1) / Bq;
    size_t jobs = bkh_tot * (size_t)num_qt;
    #pragma omp parallel if(jobs >= 2)
    {
        int max_rows = grp * Bq;
        float* ws = (float*)malloc(((size_t)max_rows * ((size_t)D_h + 3U * (size_t)D_v + (size_t)num_blks + 4U) + (size_t)num_blks + (size_t)Bk * (size_t)(D_h + D_v + 1)) * sizeof(float));
        int* sel_idx = (int*)malloc((size_t)num_blks * 2U * sizeof(int));
        if (ws && sel_idx) {
            float* Q_grp = ws;
            float* O_slc = Q_grp + (size_t)max_rows * (size_t)D_h;
            float* O_cmp = O_slc + (size_t)max_rows * (size_t)D_v;
            float* O_win = O_cmp + (size_t)max_rows * (size_t)D_v;
            float* P_cmp = O_win + (size_t)max_rows * (size_t)D_v;
            float* imp = P_cmp + (size_t)max_rows * (size_t)num_blks;
            float* K_blk = imp + (size_t)num_blks, *V_blk = K_blk + (size_t)Bk * (size_t)D_h;
            float* scores = V_blk + (size_t)Bk * (size_t)D_v, *m_s = scores + Bk, *l_s = m_s + max_rows, *m_w = l_s + max_rows, *l_w = m_w + max_rows;
            int* mask_blk = sel_idx + num_blks;
            #pragma omp for
            for (size_t job = 0; job < jobs; ++job) {
                int qt = (int)(job % (size_t)num_qt);
                size_t bkh = job / (size_t)num_qt;
                int b = (int)(bkh / (size_t)kv_heads), kh = (int)(bkh % (size_t)kv_heads);
                int q0 = qt * Bq, br = (q0 + Bq <= q_seq) ? Bq : (q_seq - q0), rows = grp * br;
                int pos_min = past_seq + q0, lim_max = is_causal ? (past_seq + q0 + br) : total_seq;
                if (lim_max > total_seq) lim_max = total_seq;
                int n_act = (lim_max + Bk - 1) / Bk;
                for (int j = 0; j < grp; ++j) {
                    int qh = kh * grp + j;
                    for (int r = 0; r < br; ++r) {
                        size_t q_off = p20_qo_off(rank, b, qh, q0 + r, q_heads, q_seq, D_h);
                        float* qd = Q_grp + (size_t)(j * br + r) * (size_t)D_h;
                        for (int d = 0; d < D_h; ++d) qd[d] = p20_q_tc(p20_rd(Q, q_off + (size_t)d), eff_tc);
                    }
                }
                memset(imp, 0, (size_t)n_act * sizeof(float));
                memset(O_cmp, 0, (size_t)rows * (size_t)D_v * sizeof(float));
                const float* kc_base = k_cmp + bkh * (size_t)num_blks * (size_t)D_h;
                const float* vc_base = mode_3br ? (v_cmp + bkh * (size_t)num_blks * (size_t)D_v) : NULL;
                for (int r_i = 0; r_i < rows; ++r_i) {
                    int lim_q = is_causal ? (past_seq + q0 + (r_i % br) + 1) : total_seq;
                    if (lim_q > total_seq) lim_q = total_seq;
                    int nb_q = (lim_q + Bk - 1) / Bk;
                    float* pr = P_cmp + (size_t)r_i * (size_t)num_blks;
                    const float* qr = Q_grp + (size_t)r_i * (size_t)D_h;
                    float m_c = -INFINITY;
                    for (int lb = 0; lb < nb_q; ++lb) {
                        const float* kcl = kc_base + (size_t)lb * (size_t)D_h;
                        float dot = 0.0f;
                        for (int d = 0; d < D_h; ++d) dot += qr[d] * kcl[d];
                        float sc = dot * eff_sc;
                        if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                        pr[lb] = sc;
                        if (sc > m_c) m_c = sc;
                    }
                    float l_c = 0.0f;
                    for (int lb = 0; lb < nb_q; ++lb) { pr[lb] = expf(pr[lb] - m_c); l_c += pr[lb]; }
                    float inv_lc = (l_c > 0.0f) ? (1.0f / l_c) : 0.0f;
                    for (int lb = 0; lb < nb_q; ++lb) {
                        float p = pr[lb] * inv_lc;
                        imp[lb] += p;
                        if (mode_3br) {
                            float pq = p20_q_tc(p, eff_tc);
                            const float* vcl = vc_base + (size_t)lb * (size_t)D_v;
                            float* oc = O_cmp + (size_t)r_i * (size_t)D_v;
                            for (int d = 0; d < D_v; ++d) oc[d] += pq * vcl[d];
                        }
                    }
                }
                memset(mask_blk, 0, (size_t)n_act * sizeof(int));
                int win_first_blk = (eff_win > 0) ? (((pos_min - eff_win + 1) > 0 ? (pos_min - eff_win + 1) : 0) / Bk) : n_act;
                for (int lb = 0; lb < n_act && lb < eff_init; ++lb) mask_blk[lb] |= 1;
                if (eff_win > 0) for (int lb = win_first_blk; lb < n_act; ++lb) mask_blk[lb] |= 2;
                for (int k_sel = 0; k_sel < eff_top_k; ++k_sel) {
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
                for (int r_i = 0; r_i < rows; ++r_i) { m_s[r_i] = -INFINITY; l_s[r_i] = 0.0f; m_w[r_i] = -INFINITY; l_w[r_i] = 0.0f; }
                memset(O_slc, 0, (size_t)rows * (size_t)D_v * sizeof(float));
                if (mode_3br) memset(O_win, 0, (size_t)rows * (size_t)D_v * sizeof(float));
                for (int si = 0; si < n_sel; ++si) {
                    int lb = sel_idx[si], s0 = lb * Bk, tcnt = (s0 + Bk <= lim_max) ? Bk : (lim_max - s0);
                    int in_slc = mode_3br ? ((mask_blk[lb] & 1) != 0) : 1;
                    int in_win = mode_3br ? ((mask_blk[lb] & 2) != 0) : 0;
                    for (int bo = 0; bo < tcnt; ++bo) {
                        for (int d = 0; d < D_h; ++d) K_blk[bo * D_h + d] = p20_q_tc(p20_kv_elem(eff_k, past_key, K, rank, b, kh, s0 + bo, kv_heads, past_seq, cur_seq, D_h, seq_stride, past_stride, d), eff_tc);
                        for (int d = 0; d < D_v; ++d) V_blk[bo * D_v + d] = p20_q_tc(p20_kv_elem(eff_v, past_value, V, rank, b, kh, s0 + bo, kv_heads, past_seq, cur_seq, D_v, seq_stride, past_stride, d), eff_tc);
                    }
                    for (int r_i = 0; r_i < rows; ++r_i) {
                        int pos_q = past_seq + q0 + (r_i % br);
                        int lim_q = is_causal ? (pos_q + 1) : total_seq;
                        if (lim_q > total_seq) lim_q = total_seq;
                        const float* qr = Q_grp + (size_t)r_i * (size_t)D_h;
                        for (int bo = 0; bo < tcnt; ++bo) {
                            if (s0 + bo >= lim_q) { scores[bo] = -INFINITY; continue; }
                            float dot = 0.0f;
                            const float* kr = K_blk + (size_t)bo * (size_t)D_h;
                            for (int d = 0; d < D_h; ++d) dot += qr[d] * kr[d];
                            float sc = dot * eff_sc;
                            if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                            scores[bo] = sc;
                        }
                        if (in_slc) p20_online_upd(scores, V_blk, s0, tcnt, 0, D_v, eff_tc, &m_s[r_i], &l_s[r_i], O_slc + (size_t)r_i * (size_t)D_v);
                        if (in_win) {
                            int w_min = (eff_win > 0 && (pos_q - eff_win + 1) > 0) ? (pos_q - eff_win + 1) : 0;
                            p20_online_upd(scores, V_blk, s0, tcnt, w_min, D_v, eff_tc, &m_w[r_i], &l_w[r_i], O_win + (size_t)r_i * (size_t)D_v);
                        }
                    }
                }
                for (int j = 0; j < grp; ++j) {
                    int qh = kh * grp + j;
                    for (int r = 0; r < br; ++r) {
                        int r_i = j * br + r;
                        float inv_ls = (l_s[r_i] > 0.0f) ? (1.0f / l_s[r_i]) : 0.0f;
                        const float* os = O_slc + (size_t)r_i * (size_t)D_v;
                        size_t y_off = p20_qo_off(rank, b, qh, q0 + r, q_heads, q_seq, D_v);
                        size_t g_off = has_gate ? p20_qo_off(gate_rank, b, qh, q0 + r, q_heads, q_seq, D_v) : 0;
                        float gc = 0.0f, gs = 1.0f, gw = 0.0f;
                        if (mode_3br) {
                            if (has_bg) {
                                size_t bg_off = (((size_t)b * (size_t)q_seq + (size_t)(q0 + r)) * (size_t)q_heads + (size_t)qh) * 3U;
                                gc = p20_sig(p20_rd(branch_gates, bg_off));
                                gs = p20_sig(p20_rd(branch_gates, bg_off + 1U));
                                gw = (eff_win > 0) ? p20_sig(p20_rd(branch_gates, bg_off + 2U)) : 0.0f;
                            } else {
                                float hw = (eff_win > 0) ? 1.0f : 0.0f, inv_w = 1.0f / (1.0f + cmp_weight + hw);
                                gc = cmp_weight * inv_w; gs = inv_w; gw = hw * inv_w;
                            }
                        }
                        float inv_lw = (mode_3br && l_w[r_i] > 0.0f) ? (1.0f / l_w[r_i]) : 0.0f;
                        const float* oc = O_cmp + (size_t)r_i * (size_t)D_v, *ow = O_win + (size_t)r_i * (size_t)D_v;
                        for (int d = 0; d < D_v; ++d) {
                            float val = mode_3br ? (gc * oc[d] + gs * (os[d] * inv_ls) + gw * (ow[d] * inv_lw)) : (os[d] * inv_ls);
                            if (has_gate) val *= p20_gate_act(p20_rd(attn_gate, g_off + (size_t)d), gate_mode);
                            p20_wr(Y, y_off + (size_t)d, val);
                        }
                    }
                }
            }
        }
        free(ws);
        free(sel_idx);
    }
    free(k_cmp);
    free(v_cmp);
}
