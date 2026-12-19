#include <stdlib.h>
#include <string.h>
#include "internal/otplan_ctx.h"
#include "internal/otplan_dyn_shape.h"

void slice_tail_tokens_forward(const Tensor* X, Tensor* Y, int keep_k, int prefill_last_only) {
    if (!X || !Y || !X->data || !Y->data || X->ndim < 2 || Y->ndim != X->ndim) return;
    int B = X->shape[0];
    int S = X->shape[1];
    int out_s = Y->shape[1];
    if (B <= 0 || S <= 0 || out_s <= 0 || out_s > S) return;
    int expected_s = S;
    if (keep_k > 0) {
        if (prefill_last_only && S > keep_k) expected_s = 1;
        else expected_s = (S < keep_k) ? S : keep_k;
    }
    if (out_s > expected_s) out_s = expected_s;
    size_t inner = 1;
    for (int d = 2; d < X->ndim; ++d) inner *= (size_t)X->shape[d];
    size_t elem_b = otplan_dt_itemsize(X->dtype);
    int start_s = S - out_s;
    if (X->dtype == Y->dtype) {
        size_t in_row_b = (size_t)S * inner * elem_b;
        size_t out_row_b = (size_t)out_s * inner * elem_b;
        size_t off_b = (size_t)start_s * inner * elem_b;
        const uint8_t* src = (const uint8_t*)X->data;
        uint8_t* dst = (uint8_t*)Y->data;
        for (int b = 0; b < B; ++b) {
            memcpy(dst + (size_t)b * out_row_b, src + (size_t)b * in_row_b + off_b, out_row_b);
        }
    } else {
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < out_s; ++t) {
                for (size_t j = 0; j < inner; ++j) {
                    size_t si = (((size_t)b * (size_t)S + (size_t)(start_s + t)) * inner) + j;
                    size_t di = (((size_t)b * (size_t)out_s + (size_t)t) * inner) + j;
                    set_tensor_value_from_float(Y, di, get_value_as_double(X, si));
                }
            }
        }
    }
}

int otplan_set_state_seq_len(void* handle, int new_seq_len) {
    OTPlanContext* ctx = (OTPlanContext*)handle;
    if (!ctx || new_seq_len < 0) return 0;
    if (new_seq_len == 0) return otplan_reset_state(handle);
    int has_kv_seq = 0;
    for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
        if (ctx->states[i].kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ) { has_kv_seq = 1; break; }
    }
    if (!has_kv_seq) {
        for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
            if (ctx->states[i].kind == OTPLAN_STORAGE_PERSISTENT_PAGED_KV) {
                if (new_seq_len > ctx->cur_state_seq) return 0;
                if (ctx->states[i].max_seq_len > 0 && new_seq_len > ctx->states[i].max_seq_len) return 0;
            }
        }
        ctx->cur_state_seq = new_seq_len;
        return 1;
    }
    if (new_seq_len > ctx->cur_state_seq) return 0;
    for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
        OTPlanStateBinding* sb = &ctx->states[i];
        if (sb->kind != OTPLAN_STORAGE_PERSISTENT_KV_SEQ) continue;
        if (sb->max_seq_len > 0 && new_seq_len > sb->max_seq_len) return 0;
        int ps = sb->past_slot;
        if (ps >= 0 && (uint32_t)ps < ctx->num_slots && ctx->slots[ps].ndim == 4) {
            int B = ctx->slots[ps].shape[0];
            int kvh = ctx->slots[ps].shape[1];
            int dim = ctx->slots[ps].shape[3];
            if (!sb->in_place_alias && ctx->cur_state_seq > new_seq_len && sb->buf) {
                size_t eb = otplan_dt_itemsize(ctx->slots[ps].dtype);
                size_t old_stride = (size_t)ctx->cur_state_seq * (size_t)dim * eb;
                size_t new_stride = (size_t)new_seq_len * (size_t)dim * eb;
                int bh_total = B * kvh;
                for (int bh = 1; bh < bh_total; ++bh) {
                    memmove(sb->buf + (size_t)bh * new_stride, sb->buf + (size_t)bh * old_stride, new_stride);
                }
            }
            ctx->slots[ps].shape[2] = new_seq_len;
            ctx->slots[ps].size = (size_t)B * (size_t)kvh * (size_t)new_seq_len * (size_t)dim;
        }
    }
    ctx->cur_state_seq = new_seq_len;
    return 1;
}

int otplan_evict_kv_window(void* handle, int sink_tokens, int keep_recent) {
    OTPlanContext* ctx = (OTPlanContext*)handle;
    if (!ctx || sink_tokens < 0 || keep_recent <= 0) return 0;
    int cur_s = ctx->cur_state_seq;
    int target_s = sink_tokens + keep_recent;
    if (cur_s <= target_s) return 1;
    int src_recent_start = cur_s - keep_recent;
    if (src_recent_start <= sink_tokens) return 1;

    for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
        OTPlanStateBinding* sb = &ctx->states[i];
        if (sb->kind != OTPLAN_STORAGE_PERSISTENT_KV_SEQ || !sb->buf) continue;
        int ps = sb->past_slot;
        if (ps < 0 || (uint32_t)ps >= ctx->num_slots || ctx->slots[ps].ndim != 4) continue;
        int B = ctx->slots[ps].shape[0];
        int kvh = ctx->slots[ps].shape[1];
        int dim = ctx->slots[ps].shape[3];
        size_t tok_b = (size_t)dim * otplan_dt_itemsize(ctx->slots[ps].dtype);
        int bh_total = B * kvh;
        if (sb->in_place_alias && sb->max_seq_len >= cur_s) {
            size_t head_stride_b = (size_t)sb->max_seq_len * tok_b;
            for (int bh = 0; bh < bh_total; ++bh) {
                uint8_t* hbase = sb->buf + (size_t)bh * head_stride_b;
                memmove(
                    hbase + (size_t)sink_tokens * tok_b,
                    hbase + (size_t)src_recent_start * tok_b,
                    (size_t)keep_recent * tok_b
                );
            }
        } else {
            size_t old_stride_b = (size_t)cur_s * tok_b;
            size_t new_stride_b = (size_t)target_s * tok_b;
            for (int bh = 0; bh < bh_total; ++bh) {
                uint8_t* src_h = sb->buf + (size_t)bh * old_stride_b;
                uint8_t* dst_h = sb->buf + (size_t)bh * new_stride_b;
                if (sink_tokens > 0 && dst_h != src_h) {
                    memmove(dst_h, src_h, (size_t)sink_tokens * tok_b);
                }
                memmove(
                    dst_h + (size_t)sink_tokens * tok_b,
                    src_h + (size_t)src_recent_start * tok_b,
                    (size_t)keep_recent * tok_b
                );
            }
        }
        ctx->slots[ps].shape[2] = target_s;
        ctx->slots[ps].size = (size_t)B * (size_t)kvh * (size_t)target_s * (size_t)dim;
    }
    ctx->cur_state_seq = target_s;
    return 1;
}

int otplan_cuda_graph_captured(const void* handle) {
    (void)handle;
    return 0;
}

int otplan_cuda_graph_launches(const void* handle) {
    (void)handle;
    return 0;
}

int otplan_step_decode_sample(
    void* handle,
    const int64_t* input_tokens,
    int batch_size,
    const int64_t* history_ids,
    int history_len,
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
    llm_sample_logits_forward(
        &t_logits,
        (history_ids && history_len > 0) ? &t_hist : NULL,
        (rng_uniform != NULL || batch_size <= 8) ? &t_rng : NULL,
        &t_out,
        top_k, temperature, top_p, min_p,
        repetition_penalty, presence_penalty, frequency_penalty
    );
    free(logits_buf);
    return 1;
}
