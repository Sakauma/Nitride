#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "internal/otplan_ctx.h"
#include "internal/otplan_dyn_shape.h"
static inline float p19_silu_f(float x) {
    if (isnan(x)) return NAN;
    if (x < -80.0f) return 0.0f;
    return (x > 80.0f) ? x : (x / (1.0f + expf(-x)));
}
static inline float p19_sigmoid_f(float x) {
    if (isnan(x)) return NAN;
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}
static inline float p19_softplus_f(float x) {
    if (isnan(x)) return NAN;
    if (x > 30.0f) return x;
    return (x < -40.0f) ? expf(x) : ((x > 0.0f ? x : 0.0f) + log1pf(expf(-fabsf(x))));
}
static inline float p19_quant_tc(float x, int mode) {
    if (mode == GDN_TC_MODE_WY_FP16_TC) return float16_to_float(float_to_float16(x));
    return (mode == GDN_TC_MODE_WY_BF16_TC) ? bfloat16_to_float(float_to_bfloat16(x)) : x;
}
static inline float p19_rd_f32(const Tensor* t, size_t idx) {
    return (t->dtype == DTYPE_FLOAT32) ? ((const float*)t->data)[idx] : (float)get_value_as_double(t, idx);
}
static inline void p19_wr_f32(Tensor* t, size_t idx, float v) {
    if (t->dtype == DTYPE_FLOAT32) ((float*)t->data)[idx] = v;
    else set_tensor_value_from_float(t, idx, (double)v);
}
static int p19_resolve_tc_mode(int tc_mode, int T, DataType dt) {
    if (tc_mode == GDN_TC_MODE_SCALAR_SEQ) return GDN_TC_MODE_SCALAR_SEQ;
    if (tc_mode == GDN_TC_MODE_WY_FP16_TC || tc_mode == GDN_TC_MODE_WY_BF16_TC || tc_mode == GDN_TC_MODE_WY_FP32) return tc_mode;
    if (T < 16) return GDN_TC_MODE_SCALAR_SEQ;
    if (dt == DTYPE_BFLOAT16) return GDN_TC_MODE_WY_BF16_TC;
    return (dt == DTYPE_FLOAT64) ? GDN_TC_MODE_WY_FP32 : GDN_TC_MODE_WY_FP16_TC;
}
static void p19_invert_block_ut16(const float* L, float* T_inv, int C) {
    memset(T_inv, 0, (size_t)C * (size_t)C * sizeof(float));
    for (int i = 0; i < C; ++i) T_inv[i * C + i] = 1.0f;
    int nb = C >> 4;
    for (int b = 0; b < nb; ++b) {
        int base = b << 4;
        for (int r = 1; r < 16; ++r) {
            for (int c = 0; c < r; ++c) {
                float acc = 0.0f;
                for (int k = c; k < r; ++k) acc += L[(base + r) * C + (base + k)] * T_inv[(base + k) * C + (base + c)];
                T_inv[(base + r) * C + (base + c)] = -acc;
            }
        }
    }
    float tmp[256];
    for (int b = 1; b < nb; ++b) {
        int rb = b << 4;
        for (int a = 0; a < b; ++a) {
            int ca = a << 4;
            memset(tmp, 0, sizeof(tmp));
            for (int m = a; m < b; ++m) {
                int cm = m << 4;
                for (int r = 0; r < 16; ++r) {
                    float* dst = tmp + (r << 4);
                    for (int k = 0; k < 16; ++k) {
                        float lv = L[(rb + r) * C + (cm + k)];
                        const float* tr = T_inv + (cm + k) * C + ca;
                        for (int c = 0; c < 16; ++c) dst[c] += lv * tr[c];
                    }
                }
            }
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    float acc = 0.0f;
                    for (int k = 0; k <= r; ++k) acc += T_inv[(rb + r) * C + (rb + k)] * tmp[(k << 4) + c];
                    T_inv[(rb + r) * C + (ca + c)] = -acc;
                }
            }
        }
    }
}
void gated_deltanet_chunk_wy_forward(
    const Tensor* qkv, const Tensor* z, const Tensor* b_gate, const Tensor* a_gate,
    const Tensor* conv_weight, const Tensor* conv_bias, const Tensor* A_log, const Tensor* dt_bias,
    const Tensor* norm_weight, const Tensor* past_conv_state, const Tensor* past_ssm_state,
    Tensor* output, Tensor* present_conv_state, Tensor* present_ssm_state,
    int num_k_heads, int num_v_heads, int head_k_dim, int head_v_dim,
    int conv_kernel, float rms_eps, int chunk_size, int tc_mode
) {
    if (!qkv || !z || !b_gate || !a_gate || !conv_weight || !A_log || !norm_weight || !output) return;
    if (!qkv->data || !z->data || !b_gate->data || !a_gate->data || !conv_weight->data || !A_log->data || !norm_weight->data || !output->data) return;
    if (qkv->ndim != 3 || z->ndim != 3 || b_gate->ndim != 3 || a_gate->ndim != 3) return;
    if (num_k_heads <= 0 || num_v_heads <= 0 || (num_v_heads % num_k_heads) != 0 || head_k_dim <= 0 || head_v_dim <= 0) return;
    int B = qkv->shape[0], T = qkv->shape[1], C_qkv = qkv->shape[2];
    int q_dim = num_k_heads * head_k_dim, v_dim = num_v_heads * head_v_dim;
    if (B <= 0 || T <= 0 || C_qkv != (2 * q_dim + v_dim)) return;
    int eff_mode = p19_resolve_tc_mode(tc_mode, T, qkv->dtype);
    if (eff_mode == GDN_TC_MODE_SCALAR_SEQ) {
        gated_deltanet_forward(qkv, z, b_gate, a_gate, conv_weight, conv_bias, A_log, dt_bias, norm_weight,
            past_conv_state, past_ssm_state, output, present_conv_state, present_ssm_state,
            num_k_heads, num_v_heads, head_k_dim, head_v_dim, conv_kernel, rms_eps);
        return;
    }
    if (z->shape[0] != B || z->shape[1] != T || z->shape[2] != v_dim) return;
    if (b_gate->shape[0] != B || b_gate->shape[1] != T || b_gate->shape[2] != num_v_heads) return;
    if (a_gate->shape[0] != B || a_gate->shape[1] != T || a_gate->shape[2] != num_v_heads) return;
    if ((int)A_log->size < num_v_heads || (int)norm_weight->size < head_v_dim) return;
    int K = conv_kernel > 0 ? conv_kernel : (conv_weight->ndim >= 1 ? conv_weight->shape[conv_weight->ndim - 1] : 0);
    if (K <= 0 || (int)conv_weight->size < C_qkv * K) return;
    int st_len = (K > 1) ? (K - 1) : 0;
    int C = (chunk_size > 0) ? ((chunk_size + 15) & ~15) : 64;
    C = (C < 16) ? 16 : ((C > 128) ? 128 : C);
    int Dk = (head_k_dim + 15) & ~15, Dv = (head_v_dim + 15) & ~15, num_chunks = (T + C - 1) / C;
    int has_cb = (conv_bias && conv_bias->data && (int)conv_bias->size >= C_qkv) ? 1 : 0;
    int has_dtb = (dt_bias && dt_bias->data && (int)dt_bias->size >= num_v_heads) ? 1 : 0;
    int has_pconv = (st_len > 0 && past_conv_state && past_conv_state->data && (int)past_conv_state->size >= B * C_qkv * st_len) ? 1 : 0;
    int has_nconv = (st_len > 0 && present_conv_state && present_conv_state->data && (int)present_conv_state->size >= B * C_qkv * st_len) ? 1 : 0;
    size_t ssm_head_elems = (size_t)head_k_dim * (size_t)head_v_dim, ssm_tot_elems = (size_t)B * (size_t)num_v_heads * ssm_head_elems;
    int has_pssm = (past_ssm_state && past_ssm_state->data && past_ssm_state->size >= ssm_tot_elems) ? 1 : 0;
    int has_nssm = (present_ssm_state && present_ssm_state->data && present_ssm_state->size >= ssm_tot_elems) ? 1 : 0;
    size_t bt = (size_t)B * (size_t)T, bhv_tot = (size_t)B * (size_t)num_v_heads, chunks_tot = bhv_tot * (size_t)num_chunks;
    float* conv_act = (float*)malloc(bt * (size_t)C_qkv * sizeof(float));
    float* q_hat = (float*)calloc(bt * (size_t)num_k_heads * (size_t)Dk, sizeof(float));
    float* k_hat = (float*)calloc(bt * (size_t)num_k_heads * (size_t)Dk, sizeof(float));
    float* g_cum = (float*)calloc(chunks_tot * (size_t)C, sizeof(float));
    float* A_intra = (float*)calloc(chunks_tot * (size_t)C * (size_t)C, sizeof(float));
    float* U_all = (float*)calloc(chunks_tot * (size_t)C * (size_t)Dv, sizeof(float));
    float* W_all = (float*)calloc(chunks_tot * (size_t)C * (size_t)Dk, sizeof(float));
    if (!conv_act || !q_hat || !k_hat || !g_cum || !A_intra || !U_all || !W_all) {
        free(conv_act); free(q_hat); free(k_hat); free(g_cum); free(A_intra); free(U_all); free(W_all);
        return;
    }
    size_t total_bc = (size_t)B * (size_t)C_qkv;
    #pragma omp parallel for if(total_bc * (size_t)T >= 4096)
    for (size_t bc = 0; bc < total_bc; ++bc) {
        int b = (int)(bc / (size_t)C_qkv), c = (int)(bc % (size_t)C_qkv);
        float hist_stk[16];
        float* hist = (st_len <= 16) ? hist_stk : (float*)malloc((size_t)st_len * sizeof(float));
        if (!hist && st_len > 0) continue;
        size_t pc_base = bc * (size_t)st_len, w_base = (size_t)c * (size_t)K;
        for (int s = 0; s < st_len; ++s) hist[s] = has_pconv ? p19_rd_f32(past_conv_state, pc_base + (size_t)s) : 0.0f;
        float cb_val = has_cb ? p19_rd_f32(conv_bias, (size_t)c) : 0.0f;
        for (int t = 0; t < T; ++t) {
            float acc = cb_val;
            for (int j = 0; j < K; ++j) {
                int p = t + j;
                float xv = (p < st_len) ? hist[p] : p19_rd_f32(qkv, ((size_t)b * (size_t)T + (size_t)(p - st_len)) * (size_t)C_qkv + (size_t)c);
                acc += xv * p19_rd_f32(conv_weight, w_base + (size_t)j);
            }
            conv_act[((size_t)b * (size_t)T + (size_t)t) * (size_t)C_qkv + (size_t)c] = p19_silu_f(acc);
        }
        if (has_nconv) {
            for (int s = 0; s < st_len; ++s) {
                int p = T + s;
                float sv = (p < st_len) ? hist[p] : p19_rd_f32(qkv, ((size_t)b * (size_t)T + (size_t)(p - st_len)) * (size_t)C_qkv + (size_t)c);
                p19_wr_f32(present_conv_state, pc_base + (size_t)s, sv);
            }
        }
        if (hist != hist_stk) free(hist);
    }
    float inv_sqrt_dk = 1.0f / sqrtf((float)head_k_dim);
    size_t total_bthk = bt * (size_t)num_k_heads;
    #pragma omp parallel for if(total_bthk * (size_t)head_k_dim >= 4096)
    for (size_t idx = 0; idx < total_bthk; ++idx) {
        int hk = (int)(idx % (size_t)num_k_heads);
        size_t bt_i = idx / (size_t)num_k_heads;
        const float* q_src = conv_act + bt_i * (size_t)C_qkv + (size_t)(hk * head_k_dim);
        const float* k_src = conv_act + bt_i * (size_t)C_qkv + (size_t)(q_dim + hk * head_k_dim);
        float sq_q = 0.0f, sq_k = 0.0f;
        for (int d = 0; d < head_k_dim; ++d) { sq_q += q_src[d] * q_src[d]; sq_k += k_src[d] * k_src[d]; }
        float sc_q = inv_sqrt_dk / sqrtf(sq_q + rms_eps), sc_k = 1.0f / sqrtf(sq_k + rms_eps);
        float* q_dst = q_hat + idx * (size_t)Dk; float* k_dst = k_hat + idx * (size_t)Dk;
        for (int d = 0; d < head_k_dim; ++d) { q_dst[d] = q_src[d] * sc_q; k_dst[d] = k_src[d] * sc_k; }
    }
    int group = num_v_heads / num_k_heads;
    size_t s2_ws_elems = (size_t)(3 * C * Dk + C * Dv + 3 * C * C + C);
    #pragma omp parallel if(chunks_tot >= 2)
    {
        float* ws = (float*)malloc(s2_ws_elems * sizeof(float));
        if (ws) {
            float* Qc_q = ws; float* Kc_q = Qc_q + C * Dk; float* Kbg_q = Kc_q + C * Dk; float* Vb_q = Kbg_q + C * Dk;
            float* L_c = Vb_q + C * Dv; float* T_c = L_c + C * C; float* Tc_q = T_c + C * C; float* beta_c = Tc_q + C * C;
            #pragma omp for
            for (size_t job = 0; job < chunks_tot; ++job) {
                int ch = (int)(job % (size_t)num_chunks);
                size_t bhv = job / (size_t)num_chunks;
                int b = (int)(bhv / (size_t)num_v_heads), hv = (int)(bhv % (size_t)num_v_heads), hk = hv / group, c0 = ch * C;
                int cl = (c0 + C <= T) ? C : (T - c0);
                float exp_A = expf(p19_rd_f32(A_log, (size_t)hv)), dtb_v = has_dtb ? p19_rd_f32(dt_bias, (size_t)hv) : 0.0f;
                float* Gc = g_cum + job * (size_t)C;
                memset(Qc_q, 0, (size_t)(3 * C * Dk + C * Dv) * sizeof(float));
                float g_run = 0.0f;
                for (int r = 0; r < C; ++r) {
                    if (r < cl) {
                        size_t bt_i = (size_t)b * (size_t)T + (size_t)(c0 + r), g_idx = bt_i * (size_t)num_v_heads + (size_t)hv;
                        float bt_v = p19_sigmoid_f(p19_rd_f32(b_gate, g_idx));
                        g_run += -exp_A * p19_softplus_f(p19_rd_f32(a_gate, g_idx) + dtb_v);
                        Gc[r] = g_run; beta_c[r] = bt_v;
                        float bg_exp = bt_v * expf(g_run);
                        const float* qs = q_hat + (bt_i * (size_t)num_k_heads + (size_t)hk) * (size_t)Dk;
                        const float* ks = k_hat + (bt_i * (size_t)num_k_heads + (size_t)hk) * (size_t)Dk;
                        const float* vs = conv_act + bt_i * (size_t)C_qkv + (size_t)(2 * q_dim + hv * head_v_dim);
                        for (int d = 0; d < head_k_dim; ++d) {
                            Qc_q[r * Dk + d] = p19_quant_tc(qs[d], eff_mode);
                            Kc_q[r * Dk + d] = p19_quant_tc(ks[d], eff_mode);
                            Kbg_q[r * Dk + d] = p19_quant_tc(bg_exp * ks[d], eff_mode);
                        }
                        for (int m = 0; m < head_v_dim; ++m) Vb_q[r * Dv + m] = p19_quant_tc(bt_v * vs[m], eff_mode);
                    } else { Gc[r] = g_run; beta_c[r] = 0.0f; }
                }
                memset(L_c, 0, (size_t)C * (size_t)C * sizeof(float));
                float* Ac = A_intra + job * (size_t)C * (size_t)C;
                for (int r = 0; r < cl; ++r) {
                    const float* qr = Qc_q + r * Dk; const float* kr = Kc_q + r * Dk;
                    for (int i = 0; i <= r; ++i) {
                        const float* ki = Kc_q + i * Dk;
                        float m_kk = 0.0f, m_qk = 0.0f;
                        for (int d = 0; d < Dk; ++d) { m_kk += kr[d] * ki[d]; m_qk += qr[d] * ki[d]; }
                        float dec = expf(Gc[r] - Gc[i]);
                        if (i < r) L_c[r * C + i] = beta_c[r] * dec * m_kk;
                        Ac[r * C + i] = p19_quant_tc(dec * m_qk, eff_mode);
                    }
                }
                p19_invert_block_ut16(L_c, T_c, C);
                for (int i = 0; i < C * C; ++i) Tc_q[i] = p19_quant_tc(T_c[i], eff_mode);
                float* Uc = U_all + job * (size_t)C * (size_t)Dv; float* Wc = W_all + job * (size_t)C * (size_t)Dk;
                for (int r = 0; r < cl; ++r) {
                    const float* tr = Tc_q + r * C; float* ur = Uc + r * Dv; float* wr = Wc + r * Dk;
                    for (int i = 0; i <= r; ++i) {
                        float tv = tr[i];
                        const float* vbi = Vb_q + i * Dv; const float* kbgi = Kbg_q + i * Dk;
                        for (int m = 0; m < Dv; ++m) ur[m] += tv * vbi[m];
                        for (int d = 0; d < Dk; ++d) wr[d] += tv * kbgi[d];
                    }
                    for (int d = 0; d < Dk; ++d) wr[d] = p19_quant_tc(wr[d], eff_mode);
                }
            }
            free(ws);
        }
    }
    size_t s3_ws_elems = (size_t)(2 * Dk * Dv + 2 * C * Dk + 3 * C * Dv);
    #pragma omp parallel if(bhv_tot >= 2)
    {
        float* ws3 = (float*)malloc(s3_ws_elems * sizeof(float));
        if (ws3) {
            float* S = ws3; float* Sq = S + Dk * Dv; float* Qg_q = Sq + Dk * Dv;
            float* Kdec_q = Qg_q + C * Dk; float* Ut_q = Kdec_q + C * Dk; float* Oc = Ut_q + C * Dv; float* WS = Oc + C * Dv;
            #pragma omp for
            for (size_t bhv = 0; bhv < bhv_tot; ++bhv) {
                int b = (int)(bhv / (size_t)num_v_heads), hv = (int)(bhv % (size_t)num_v_heads), hk = hv / group;
                memset(S, 0, (size_t)Dk * (size_t)Dv * sizeof(float));
                size_t ssm_base = bhv * ssm_head_elems;
                if (has_pssm) {
                    for (int d = 0; d < head_k_dim; ++d)
                        for (int m = 0; m < head_v_dim; ++m)
                            S[d * Dv + m] = p19_rd_f32(past_ssm_state, ssm_base + (size_t)d * (size_t)head_v_dim + (size_t)m);
                }
                for (int ch = 0; ch < num_chunks; ++ch) {
                    size_t job = bhv * (size_t)num_chunks + (size_t)ch;
                    int c0 = ch * C, cl = (c0 + C <= T) ? C : (T - c0);
                    const float* Gc = g_cum + job * (size_t)C; const float* Ac = A_intra + job * (size_t)C * (size_t)C;
                    const float* Uc = U_all + job * (size_t)C * (size_t)Dv; const float* Wc = W_all + job * (size_t)C * (size_t)Dk;
                    float g_end = Gc[cl - 1];
                    for (int i = 0; i < Dk * Dv; ++i) Sq[i] = p19_quant_tc(S[i], eff_mode);
                    memset(Qg_q, 0, (size_t)(2 * C * Dk + 3 * C * Dv) * sizeof(float));
                    for (int r = 0; r < cl; ++r) {
                        size_t bt_i = (size_t)b * (size_t)T + (size_t)(c0 + r);
                        const float* qs = q_hat + (bt_i * (size_t)num_k_heads + (size_t)hk) * (size_t)Dk;
                        const float* ks = k_hat + (bt_i * (size_t)num_k_heads + (size_t)hk) * (size_t)Dk;
                        float eg = expf(Gc[r]), edec = expf(g_end - Gc[r]);
                        for (int d = 0; d < head_k_dim; ++d) {
                            Qg_q[r * Dk + d] = p19_quant_tc(eg * qs[d], eff_mode);
                            Kdec_q[r * Dk + d] = p19_quant_tc(edec * ks[d], eff_mode);
                        }
                    }
                    for (int r = 0; r < cl; ++r) {
                        const float* wr = Wc + r * Dk; const float* qr = Qg_q + r * Dk;
                        float* wsr = WS + r * Dv; float* ocr = Oc + r * Dv;
                        for (int d = 0; d < Dk; ++d) {
                            float wv = wr[d], qv = qr[d]; const float* sd = Sq + d * Dv;
                            for (int m = 0; m < Dv; ++m) { wsr[m] += wv * sd[m]; ocr[m] += qv * sd[m]; }
                        }
                        for (int m = 0; m < Dv; ++m) Ut_q[r * Dv + m] = p19_quant_tc(Uc[r * Dv + m] - wsr[m], eff_mode);
                    }
                    for (int r = 0; r < cl; ++r) {
                        const float* ar = Ac + r * C; float* ocr = Oc + r * Dv;
                        for (int i = 0; i <= r; ++i) {
                            float av = ar[i]; const float* uti = Ut_q + i * Dv;
                            for (int m = 0; m < Dv; ++m) ocr[m] += av * uti[m];
                        }
                        float rms_sq = 0.0f;
                        for (int m = 0; m < head_v_dim; ++m) rms_sq += ocr[m] * ocr[m];
                        float inv_rms = 1.0f / sqrtf(rms_sq / (float)head_v_dim + rms_eps);
                        size_t out_base = ((size_t)b * (size_t)T + (size_t)(c0 + r)) * (size_t)v_dim + (size_t)(hv * head_v_dim);
                        for (int m = 0; m < head_v_dim; ++m) {
                            float nw = p19_rd_f32(norm_weight, (size_t)m), zv = p19_rd_f32(z, out_base + (size_t)m);
                            p19_wr_f32(output, out_base + (size_t)m, (ocr[m] * inv_rms * nw) * p19_silu_f(zv));
                        }
                    }
                    float gamma_end = expf(g_end);
                    for (int i = 0; i < Dk * Dv; ++i) S[i] *= gamma_end;
                    for (int i = 0; i < cl; ++i) {
                        const float* kdi = Kdec_q + i * Dk; const float* uti = Ut_q + i * Dv;
                        for (int d = 0; d < Dk; ++d) {
                            float kv = kdi[d]; float* sd = S + d * Dv;
                            for (int m = 0; m < Dv; ++m) sd[m] += kv * uti[m];
                        }
                    }
                }
                if (has_nssm) {
                    for (int d = 0; d < head_k_dim; ++d)
                        for (int m = 0; m < head_v_dim; ++m)
                            p19_wr_f32(present_ssm_state, ssm_base + (size_t)d * (size_t)head_v_dim + (size_t)m, S[d * Dv + m]);
                }
            }
            free(ws3);
        }
    }
    free(conv_act); free(q_hat); free(k_hat); free(g_cum); free(A_intra); free(U_all); free(W_all);
}
