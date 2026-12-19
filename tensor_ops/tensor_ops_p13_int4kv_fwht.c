#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "internal/otplan_ctx.h"

static inline int p13_largest_pow2_div(int d) {
    int p = 1;
    while ((p << 1) <= d && (d % (p << 1)) == 0) p <<= 1;
    return p;
}

static inline void p13_fwht_norm_f32(float* x, int dim, int blk) {
    if (blk <= 1 || (blk & (blk - 1)) != 0 || (dim % blk) != 0) return;
    float inv = 1.0f / sqrtf((float)blk);
    for (int off = 0; off < dim; off += blk) {
        float* v = x + off;
        for (int len = 1; len < blk; len <<= 1) {
            int step = len << 1;
            for (int i = 0; i < blk; i += step) {
                for (int j = 0; j < len; ++j) {
                    float a = v[i + j];
                    float b = v[i + j + len];
                    v[i + j] = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < blk; ++i) v[i] *= inv;
    }
}

void fwht_last_dim_forward(const Tensor* input, Tensor* output, int block_size) {
    if (!input || !output || !input->data || !output->data || input->ndim < 1) return;
    int dim = input->shape[input->ndim - 1];
    if (dim <= 0 || output->size != input->size) return;
    int blk = (block_size > 0) ? block_size : p13_largest_pow2_div(dim);
    if (blk <= 0 || (blk & (blk - 1)) != 0 || (dim % blk) != 0) return;
    size_t rows = input->size / (size_t)dim;
    for (size_t r = 0; r < rows; ++r) {
        float stack_buf[512];
        float* row = (dim <= 512) ? stack_buf : (float*)malloc((size_t)dim * sizeof(float));
        if (!row) return;
        size_t base = r * (size_t)dim;
        for (int d = 0; d < dim; ++d) row[d] = (float)get_value_as_double(input, base + (size_t)d);
        p13_fwht_norm_f32(row, dim, blk);
        for (int d = 0; d < dim; ++d) set_tensor_value_from_float(output, base + (size_t)d, (double)row[d]);
        if (row != stack_buf) free(row);
    }
}

static void p13_apply_single_lora(const OTLoraContext* lc, const OTLoraEntryDesc* e, float mult, const Tensor* X, Tensor* Y) {
    if (!X || !Y || !X->data || !Y->data || X->ndim < 1) return;
    int K = X->shape[X->ndim - 1];
    int N = Y->shape[Y->ndim - 1];
    if (K != e->k_dim || N != e->n_dim || e->rank <= 0) return;
    size_t M = X->size / (size_t)K;
    if (Y->size != M * (size_t)N) return;
    double eff_s = (double)e->scale * (double)mult;
    if (eff_s == 0.0) return;

    int r = e->rank;
    int is_f16 = (e->dtype == DTYPE_FLOAT16);
    const uint8_t* a_raw = lc->blob + (size_t)e->a_offset;
    const uint8_t* b_raw = lc->blob + (size_t)e->b_offset;
    int a_shp[2] = {K, r};
    int b_shp[2] = {r, N};
    Tensor tA = {(void*)a_raw, a_shp, 2, (size_t)K * (size_t)r, is_f16 ? DTYPE_FLOAT16 : DTYPE_FLOAT32};
    Tensor tB = {(void*)b_raw, b_shp, 2, (size_t)r * (size_t)N, is_f16 ? DTYPE_FLOAT16 : DTYPE_FLOAT32};

    double stack_hr[128];
    double* hr = (r <= 128) ? stack_hr : (double*)malloc((size_t)r * sizeof(double));
    if (!hr) return;
    for (size_t m = 0; m < M; ++m) {
        size_t xb = m * (size_t)K;
        size_t yb = m * (size_t)N;
        for (int j = 0; j < r; ++j) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += get_value_as_double(X, xb + (size_t)k) * get_value_as_double(&tA, (size_t)k * (size_t)r + (size_t)j);
            }
            hr[j] = acc;
        }
        for (int n = 0; n < N; ++n) {
            double delta = 0.0;
            for (int j = 0; j < r; ++j) {
                delta += hr[j] * get_value_as_double(&tB, (size_t)j * (size_t)N + (size_t)n);
            }
            double cur = get_value_as_double(Y, yb + (size_t)n);
            set_tensor_value_from_float(Y, yb + (size_t)n, cur + eff_s * delta);
        }
    }
    if (hr != stack_hr) free(hr);
}

int otplan_run_graph_with_hooks(OTPlanContext* ctx) {
    if (!ctx) return 0;
    int do_prof = otplan_profiler_is_enabled();
    int has_lora = (ctx->active_lora && ctx->active_lora->num_entries > 0);
    if (!has_lora && !do_prof) {
        return graph_plan_execute(
            ctx->slots, (int)ctx->num_slots, ctx->steps, (int)ctx->num_steps,
            ctx->input_slots, (int)ctx->num_inputs, ctx->output_slots, (int)ctx->num_outputs
        );
    }
    const OTLoraContext* lc = ctx->active_lora;
    for (uint32_t s = 0; s < ctx->num_steps; ++s) {
        uint64_t t0_ns = do_prof ? otplan_prof_now_ns() : 0ULL;
        if (!graph_plan_execute(ctx->slots, (int)ctx->num_slots, &ctx->steps[s], 1,
                                ctx->input_slots, (int)ctx->num_inputs, ctx->output_slots, (int)ctx->num_outputs)) {
            return 0;
        }
        if (do_prof) otplan_prof_record_op(ctx->steps[s].opcode, otplan_prof_now_ns() - t0_ns);
        if (!has_lora) continue;
        const GraphExecStep* st = &ctx->steps[s];
        if (st->opcode != GOP_MATMUL_NBITS && st->opcode != GOP_MATMUL && st->opcode != GOP_MATMUL_TRANSB && st->opcode != GOP_VISION_LINEAR_TC) continue;
        if (st->inputs[0] < 0 || st->outputs[0] < 0) continue;
        const Tensor* X = &ctx->slots[st->inputs[0]];
        Tensor* Y = &ctx->slots[st->outputs[0]];
        int K = (X->ndim >= 1) ? X->shape[X->ndim - 1] : 0;
        int N = (Y->ndim >= 1) ? Y->shape[Y->ndim - 1] : 0;
        int occ = 0;
        for (uint32_t p = 0; p < s; ++p) {
            const GraphExecStep* pst = &ctx->steps[p];
            if (pst->opcode != GOP_MATMUL_NBITS && pst->opcode != GOP_MATMUL && pst->opcode != GOP_MATMUL_TRANSB && pst->opcode != GOP_VISION_LINEAR_TC) continue;
            if (pst->inputs[0] >= 0 && pst->outputs[0] >= 0) {
                const Tensor* px = &ctx->slots[pst->inputs[0]];
                const Tensor* py = &ctx->slots[pst->outputs[0]];
                if (px->ndim >= 1 && py->ndim >= 1 && px->shape[px->ndim - 1] == K && py->shape[py->ndim - 1] == N) occ++;
            }
        }
        for (uint32_t e_i = 0; e_i < lc->num_entries; ++e_i) {
            const OTLoraEntryDesc* e = &lc->entries[e_i];
            int match = (e->step_index >= 0) ? (e->step_index == (int32_t)s)
                                             : (e->k_dim == K && e->n_dim == N && (e->occurrence_index < 0 || e->occurrence_index == occ));
            if (match) p13_apply_single_lora(lc, e, ctx->lora_scale_mult, X, Y);
        }
    }
    return 1;
}

static inline int8_t p13_unpack_i4(const uint8_t* p, int d) {
    uint8_t b = p[d >> 1];
    uint8_t nib = (d & 1) ? ((b >> 4) & 0x0FU) : (b & 0x0FU);
    return (nib & 0x08U) ? (int8_t)(nib | 0xF0U) : (int8_t)nib;
}

static void p13_quant_append_i4(
    const Tensor* past_q, const Tensor* past_s, const Tensor* cur_f,
    Tensor* pres_q, Tensor* pres_s,
    int rank, int B, int kv_h, int past_seq, int cur_seq, int dim, int seq_stride, int past_stride, int had_blk
) {
    int pdim = (dim + 1) / 2;
    uint8_t* dst_q = (uint8_t*)pres_q->data;
    float* dst_s = (float*)pres_s->data;
    const uint8_t* pq = (past_q && past_q->data) ? (const uint8_t*)past_q->data : NULL;
    const float* ps = (past_s && past_s->data) ? (const float*)past_s->data : NULL;
    int in_place = (pq == dst_q && ps == dst_s && seq_stride == past_stride);

    for (int b = 0; b < B; ++b) {
        for (int kh = 0; kh < kv_h; ++kh) {
            size_t hb_dst = ((size_t)b * (size_t)kv_h + (size_t)kh) * (size_t)seq_stride;
            if (!in_place && past_seq > 0 && pq && ps) {
                size_t hb_src = ((size_t)b * (size_t)kv_h + (size_t)kh) * (size_t)past_stride;
                memcpy(dst_q + hb_dst * (size_t)pdim, pq + hb_src * (size_t)pdim, (size_t)past_seq * (size_t)pdim);
                memcpy(dst_s + hb_dst, ps + hb_src, (size_t)past_seq * sizeof(float));
            }
            for (int s = 0; s < cur_seq; ++s) {
                size_t src_off = (rank == 4)
                    ? ((((size_t)b * (size_t)kv_h + (size_t)kh) * (size_t)cur_seq + (size_t)s) * (size_t)dim)
                    : ((((size_t)b * (size_t)cur_seq + (size_t)s) * (size_t)kv_h + (size_t)kh) * (size_t)dim);
                float tmp[256];
                float* row = (dim <= 256) ? tmp : (float*)malloc((size_t)dim * sizeof(float));
                if (!row) return;
                for (int d = 0; d < dim; ++d) row[d] = (float)get_value_as_double(cur_f, src_off + (size_t)d);
                if (had_blk > 1) p13_fwht_norm_f32(row, dim, had_blk);
                float amax = 0.0f;
                for (int d = 0; d < dim; ++d) {
                    float av = fabsf(row[d]);
                    if (av > amax) amax = av;
                }
                float sc = (amax > 1e-12f) ? (amax / 7.0f) : 1.0f;
                float inv = 1.0f / sc;
                dst_s[hb_dst + (size_t)(past_seq + s)] = sc;
                uint8_t* qrow = dst_q + (hb_dst + (size_t)(past_seq + s)) * (size_t)pdim;
                memset(qrow, 0, (size_t)pdim);
                for (int d = 0; d < dim; ++d) {
                    int q = (int)lrintf(row[d] * inv);
                    if (q < -7) q = -7;
                    if (q > 7) q = 7;
                    uint8_t nib = (uint8_t)(q & 0x0F);
                    if (d & 1) qrow[d >> 1] |= (uint8_t)(nib << 4);
                    else qrow[d >> 1] |= nib;
                }
                if (row != tmp) free(row);
            }
        }
    }
}

void flash_attention_kv_int4_strided_forward(
    const Tensor* Q, const Tensor* K, const Tensor* V, const Tensor* attn_bias,
    const Tensor* past_k_i4, const Tensor* past_v_i4,
    const Tensor* past_ks, const Tensor* past_vs,
    Tensor* Y, Tensor* pres_k_i4, Tensor* pres_v_i4,
    Tensor* pres_ks, Tensor* pres_vs,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal, int window_size, float softcap,
    int kv_seq_stride, int use_hadamard
) {
    if (!Q || !K || !V || !Y || !pres_k_i4 || !pres_v_i4 || !pres_ks || !pres_vs) return;
    int rank = Q->ndim, B = Q->shape[0];
    int qh = (rank == 4) ? Q->shape[1] : q_num_heads;
    int kvh = (rank == 4) ? K->shape[1] : kv_num_heads;
    if (B <= 0 || qh <= 0 || kvh <= 0 || (qh % kvh) != 0) return;
    int q_seq = (rank == 4) ? Q->shape[2] : Q->shape[1];
    int cur_seq = (rank == 4) ? K->shape[2] : K->shape[1];
    int hd = (rank == 4) ? Q->shape[3] : (Q->shape[2] / qh);
    int vd = (rank == 4) ? V->shape[3] : (V->shape[2] / kvh);
    int past_seq = (past_k_i4 && past_k_i4->data && past_k_i4->ndim == 4) ? past_k_i4->shape[2] : 0;
    int tot_seq = past_seq + cur_seq;
    int seq_stride = (kv_seq_stride >= tot_seq) ? kv_seq_stride : tot_seq;
    int past_stride = (kv_seq_stride >= past_seq && kv_seq_stride > 0) ? kv_seq_stride : past_seq;
    int had_k = use_hadamard ? p13_largest_pow2_div(hd) : 1;
    int had_v = use_hadamard ? p13_largest_pow2_div(vd) : 1;
    p13_quant_append_i4(past_k_i4, past_ks, K, pres_k_i4, pres_ks, rank, B, kvh, past_seq, cur_seq, hd, seq_stride, past_stride, had_k);
    p13_quant_append_i4(past_v_i4, past_vs, V, pres_v_i4, pres_vs, rank, B, kvh, past_seq, cur_seq, vd, seq_stride, past_stride, had_v);
    if (tot_seq <= 0) return;

    float eff_scale = (scale == 0.0f) ? (1.0f / sqrtf((float)hd)) : scale;
    int group = qh / kvh;
    int p_hd = (hd + 1) / 2, p_vd = (vd + 1) / 2;
    const uint8_t* kq_base = (const uint8_t*)pres_k_i4->data;
    const uint8_t* vq_base = (const uint8_t*)pres_v_i4->data;
    const float* ks_base = (const float*)pres_ks->data;
    const float* vs_base = (const float*)pres_vs->data;

    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < qh; ++h) {
            int kh = h / group;
            size_t kv_hb = ((size_t)b * (size_t)kvh + (size_t)kh) * (size_t)seq_stride;
            for (int qi = 0; qi < q_seq; ++qi) {
                size_t q_off = (rank == 4)
                    ? ((((size_t)b * (size_t)qh + (size_t)h) * (size_t)q_seq + (size_t)qi) * (size_t)hd)
                    : ((((size_t)b * (size_t)q_seq + (size_t)qi) * (size_t)qh + (size_t)h) * (size_t)hd);
                float qv[256], ov[256];
                for (int d = 0; d < hd; ++d) qv[d] = (float)get_value_as_double(Q, q_off + (size_t)d);
                if (had_k > 1) p13_fwht_norm_f32(qv, hd, had_k);
                for (int d = 0; d < vd; ++d) ov[d] = 0.0f;
                int q_abs = past_seq + qi;
                int k_max = is_causal ? (q_abs < tot_seq - 1 ? q_abs : tot_seq - 1) : (tot_seq - 1);
                int k_min = (is_causal && window_size > 0 && (q_abs - window_size + 1) > 0) ? (q_abs - window_size + 1) : 0;
                float m_i = -INFINITY, l_i = 0.0f;
                for (int ki = k_min; ki <= k_max; ++ki) {
                    const uint8_t* kr = kq_base + (kv_hb + (size_t)ki) * (size_t)p_hd;
                    float ksc = ks_base[kv_hb + (size_t)ki];
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d) dot += qv[d] * ((float)p13_unpack_i4(kr, d) * ksc);
                    float sc_v = dot * eff_scale;
                    if (softcap > 0.0f) sc_v = softcap * tanhf(sc_v / softcap);
                    if (attn_bias && attn_bias->data && attn_bias->size > 0) {
                        size_t bi = (size_t)ki % attn_bias->size;
                        sc_v += (float)get_value_as_double(attn_bias, bi);
                    }
                    float m_new = (sc_v > m_i) ? sc_v : m_i;
                    float alpha = expf(m_i - m_new);
                    float p = expf(sc_v - m_new);
                    l_i = l_i * alpha + p;
                    const uint8_t* vr = vq_base + (kv_hb + (size_t)ki) * (size_t)p_vd;
                    float vsc = vs_base[kv_hb + (size_t)ki];
                    for (int d = 0; d < vd; ++d) ov[d] = ov[d] * alpha + p * ((float)p13_unpack_i4(vr, d) * vsc);
                    m_i = m_new;
                }
                float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                for (int d = 0; d < vd; ++d) ov[d] *= inv_l;
                if (had_v > 1) p13_fwht_norm_f32(ov, vd, had_v);
                size_t y_off = (rank == 4)
                    ? ((((size_t)b * (size_t)qh + (size_t)h) * (size_t)q_seq + (size_t)qi) * (size_t)vd)
                    : ((((size_t)b * (size_t)q_seq + (size_t)qi) * (size_t)qh + (size_t)h) * (size_t)vd);
                for (int d = 0; d < vd; ++d) set_tensor_value_from_float(Y, y_off + (size_t)d, (double)ov[d]);
            }
        }
    }
}

void flash_attention_kv_int4_forward(
    const Tensor* Q, const Tensor* K, const Tensor* V, const Tensor* attn_bias,
    const Tensor* past_k_i4, const Tensor* past_v_i4,
    const Tensor* past_ks, const Tensor* past_vs,
    Tensor* Y, Tensor* pres_k_i4, Tensor* pres_v_i4,
    Tensor* pres_ks, Tensor* pres_vs,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal, int window_size, float softcap,
    int use_hadamard
) {
    flash_attention_kv_int4_strided_forward(
        Q, K, V, attn_bias, past_k_i4, past_v_i4, past_ks, past_vs,
        Y, pres_k_i4, pres_v_i4, pres_ks, pres_vs,
        q_num_heads, kv_num_heads, scale, is_causal, window_size, softcap, 0, use_hadamard
    );
}
