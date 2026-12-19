#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "internal/otplan_ctx.h"
#include "internal/otplan_dyn_shape.h"

static inline int mask_allows_tok(const uint32_t* bitmask, int mask_words, int v) {
    if (!bitmask || mask_words <= 0) return 1;
    int w = v >> 5;
    if (w >= mask_words) return 0;
    return ((bitmask[w] >> (v & 31)) & 1U) != 0U;
}

void llm_sample_logits_masked_forward(
    const Tensor* logits,
    const Tensor* history_ids,
    const Tensor* rng_uniform,
    const uint32_t* allowed_bitmask,
    int bitmask_words,
    Tensor* next_tokens,
    int top_k,
    float temperature,
    float top_p,
    float min_p,
    float repetition_penalty,
    float presence_penalty,
    float frequency_penalty
) {
    if (!logits || !next_tokens || !logits->data || !next_tokens->data || logits->ndim < 1) return;
    int vocab = logits->shape[logits->ndim - 1];
    if (vocab <= 0) return;
    int batch = (int)(logits->size / (size_t)vocab);
    if (batch <= 0 || (int)next_tokens->size < batch) return;

    double* work = (double*)malloc((size_t)vocab * sizeof(double));
    int* counts = (int*)malloc((size_t)vocab * sizeof(int));
    int* order = (int*)malloc((size_t)vocab * sizeof(int));
    if (!work || !counts || !order) {
        free(work); free(counts); free(order);
        return;
    }

    int has_hist = (history_ids && history_ids->data && history_ids->size > 0);
    int hist_per_b = has_hist ? ((history_ids->ndim >= 2 && history_ids->shape[0] == batch) ? history_ids->shape[1] : (int)history_ids->size) : 0;

    for (int b = 0; b < batch; ++b) {
        size_t base = (size_t)b * (size_t)vocab;
        for (int v = 0; v < vocab; ++v) work[v] = get_value_as_double(logits, base + (size_t)v);

        if (has_hist && (repetition_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f)) {
            memset(counts, 0, (size_t)vocab * sizeof(int));
            size_t hb = (history_ids->ndim >= 2 && history_ids->shape[0] == batch) ? ((size_t)b * (size_t)hist_per_b) : 0U;
            for (int i = 0; i < hist_per_b; ++i) {
                int64_t tid = (int64_t)llround(get_value_as_double(history_ids, hb + (size_t)i));
                if (tid >= 0 && tid < (int64_t)vocab) counts[tid] += 1;
            }
            double rep = (repetition_penalty > 0.0f) ? (double)repetition_penalty : 1.0;
            for (int v = 0; v < vocab; ++v) {
                if (counts[v] > 0) {
                    if (rep != 1.0) work[v] = (work[v] > 0.0) ? (work[v] / rep) : (work[v] * rep);
                    work[v] -= (double)presence_penalty + (double)frequency_penalty * (double)counts[v];
                }
            }
        }

        int allowed_cnt = 0;
        if (allowed_bitmask && bitmask_words > 0) {
            for (int v = 0; v < vocab; ++v) {
                if (mask_allows_tok(allowed_bitmask, bitmask_words, v)) allowed_cnt++;
            }
            if (allowed_cnt > 0) {
                for (int v = 0; v < vocab; ++v) {
                    if (!mask_allows_tok(allowed_bitmask, bitmask_words, v)) work[v] = -INFINITY;
                }
            }
        }

        if (temperature <= 0.0f || top_k == 1) {
            int best_id = 0;
            double best_v = work[0];
            for (int v = 1; v < vocab; ++v) {
                if (work[v] > best_v) { best_v = work[v]; best_id = v; }
            }
            if (next_tokens->dtype == DTYPE_INT64) ((int64_t*)next_tokens->data)[b] = (int64_t)best_id;
            else set_tensor_value_from_float(next_tokens, (size_t)b, (double)best_id);
            continue;
        }

        double inv_t = 1.0 / (double)temperature;
        double mx = -INFINITY;
        for (int v = 0; v < vocab; ++v) {
            if (isfinite(work[v])) {
                work[v] *= inv_t;
                if (work[v] > mx) mx = work[v];
            }
        }
        double sum_exp = 0.0;
        for (int v = 0; v < vocab; ++v) {
            work[v] = (isfinite(work[v]) && isfinite(mx)) ? exp(work[v] - mx) : 0.0;
            sum_exp += work[v];
            order[v] = v;
        }
        if (sum_exp > 0.0) {
            for (int v = 0; v < vocab; ++v) work[v] /= sum_exp;
        }
        int eff_k = (top_k > 0 && top_k < vocab) ? top_k : vocab;
        if (allowed_cnt > 0 && eff_k > allowed_cnt) eff_k = allowed_cnt;
        for (int i = 0; i < eff_k; ++i) {
            int best = i;
            for (int j = i + 1; j < vocab; ++j) {
                double pj = work[order[j]], pb = work[order[best]];
                if (pj > pb || (pj == pb && order[j] < order[best])) best = j;
            }
            int tmp = order[i]; order[i] = order[best]; order[best] = tmp;
        }
        int kept = eff_k;
        if (min_p > 0.0f && kept > 1) {
            double thresh = work[order[0]] * (double)min_p;
            int mk = 1;
            while (mk < kept && work[order[mk]] >= thresh) mk++;
            kept = mk;
        }
        if (top_p > 0.0f && top_p < 1.0f && kept > 1) {
            double cum = 0.0;
            int pk = 0;
            while (pk < kept) {
                cum += work[order[pk]];
                pk++;
                if (cum >= (double)top_p) break;
            }
            kept = (pk < 1) ? 1 : pk;
        }
        double kept_sum = 0.0;
        for (int i = 0; i < kept; ++i) kept_sum += work[order[i]];
        double u = (rng_uniform && rng_uniform->data && (size_t)b < rng_uniform->size) ? get_value_as_double(rng_uniform, (size_t)b) : 0.0;
        if (u < 0.0) u = 0.0;
        if (u >= 1.0) u = 0.9999999403953552;
        int chosen = order[0];
        if (kept_sum > 0.0) {
            double target = u * kept_sum, acc_p = 0.0;
            chosen = order[kept - 1];
            for (int i = 0; i < kept; ++i) {
                acc_p += work[order[i]];
                if (target < acc_p) { chosen = order[i]; break; }
            }
        }
        if (next_tokens->dtype == DTYPE_INT64) ((int64_t*)next_tokens->data)[b] = (int64_t)chosen;
        else set_tensor_value_from_float(next_tokens, (size_t)b, (double)chosen);
    }

    free(order);
    free(counts);
    free(work);
}

int otplan_step_decode_sample_masked(
    void* handle,
    const int64_t* input_tokens,
    int batch_size,
    const int64_t* history_ids,
    int history_len,
    const uint32_t* allowed_bitmask,
    int bitmask_words,
    int top_k,
    float temperature,
    float top_p,
    float min_p,
    float repetition_penalty,
    float presence_penalty,
    float frequency_penalty,
    const float* rng_uniform,
    int64_t* out_next_tokens
) {
    if (!allowed_bitmask || bitmask_words <= 0) {
        return otplan_step_decode_sample(
            handle, input_tokens, batch_size, history_ids, history_len,
            top_k, temperature, top_p, min_p,
            repetition_penalty, presence_penalty, frequency_penalty,
            rng_uniform, out_next_tokens
        );
    }
    OTPlanContext* ctx = (OTPlanContext*)handle;
    if (!ctx || !input_tokens || !out_next_tokens || batch_size <= 0) return 0;
    if (ctx->num_inputs != 1 || ctx->num_outputs != 1) return 0;
    int out_s = ctx->output_slots[0];
    if (ctx->slots[out_s].dtype != DTYPE_FLOAT32 || ctx->init_ndims[out_s] != 3) return 0;
    int vocab = ctx->init_shapes[(size_t)out_s * 8U + 2U];
    if (vocab <= 0) return 0;

    float* logits_buf = (float*)malloc((size_t)batch_size * (size_t)vocab * sizeof(float));
    if (!logits_buf) return 0;
    const void* in_bufs[1] = {input_tokens};
    int in_ndims[1] = {2};
    int shp0[2] = {batch_size, 1};
    const int* in_shapes[1] = {shp0};
    void* out_bufs[1] = {logits_buf};
    int out_ndims[1] = {0};
    int oshp0[8] = {0};
    int* out_shapes[1] = {oshp0};
    size_t out_nb[1] = {0};
    int ok = otplan_execute_dynamic(handle, in_bufs, in_ndims, in_shapes, out_bufs, out_ndims, out_shapes, out_nb);
    if (!ok) {
        free(logits_buf);
        return 0;
    }

    int l_shp[2] = {batch_size, vocab};
    Tensor t_logits = {logits_buf, l_shp, 2, (size_t)batch_size * (size_t)vocab, DTYPE_FLOAT32};
    int h_shp[2] = {1, history_len > 0 ? history_len : 0};
    Tensor t_hist = {(void*)history_ids, h_shp, 2, history_len > 0 ? (size_t)history_len : 0U, DTYPE_INT64};
    int r_shp[1] = {batch_size};
    float zero_u[8] = {0.0f};
    const float* r_ptr = rng_uniform ? rng_uniform : zero_u;
    Tensor t_rng = {(void*)r_ptr, r_shp, 1, (size_t)batch_size, DTYPE_FLOAT32};
    int o_shp[1] = {batch_size};
    Tensor t_out = {out_next_tokens, o_shp, 1, (size_t)batch_size, DTYPE_INT64};
    llm_sample_logits_masked_forward(
        &t_logits,
        (history_ids && history_len > 0) ? &t_hist : NULL,
        (rng_uniform != NULL || batch_size <= 8) ? &t_rng : NULL,
        allowed_bitmask, bitmask_words,
        &t_out,
        top_k, temperature, top_p, min_p,
        repetition_penalty, presence_penalty, frequency_penalty
    );
    free(logits_buf);
    return 1;
}
