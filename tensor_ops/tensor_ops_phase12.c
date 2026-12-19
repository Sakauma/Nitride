#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "internal/otplan_ctx.h"
#include "internal/otplan_dyn_shape.h"

void gated_act_split_forward(const Tensor* gate_up, Tensor* out, int is_geglu, int approx, float alpha) {
    if (!gate_up || !out || !gate_up->data || !out->data || gate_up->ndim < 1) return;
    int two_d = gate_up->shape[gate_up->ndim - 1];
    if (two_d <= 0 || (two_d & 1) != 0) return;
    int D = two_d / 2;
    size_t rows = gate_up->size / (size_t)two_d;
    if (out->size != rows * (size_t)D) return;

    const double kInvSqrt2 = 0.7071067811865475244;
    const double kSqrt2Pi = 0.79788456080286535588;
    #pragma omp parallel for if(out->size >= TENSOR_OMP_THRESHOLD)
    for (size_t r = 0; r < rows; ++r) {
        size_t g_base = r * (size_t)two_d;
        size_t u_base = g_base + (size_t)D;
        size_t o_base = r * (size_t)D;
        for (int j = 0; j < D; ++j) {
            double g = get_value_as_double(gate_up, g_base + (size_t)j);
            double u = get_value_as_double(gate_up, u_base + (size_t)j);
            double act = 0.0;
            if (is_geglu) {
                act = approx ? (0.5 * g * (1.0 + tanh(kSqrt2Pi * (g + 0.044715 * g * g * g))))
                             : (0.5 * g * (1.0 + erf(g * kInvSqrt2)));
            } else {
                double z = (double)alpha * g;
                double sig = (z >= 0.0) ? (1.0 / (1.0 + exp(-z))) : (exp(z) / (1.0 + exp(z)));
                act = g * sig;
            }
            set_tensor_value_from_float(out, o_base + (size_t)j, act * u);
        }
    }
}

size_t otplan_kv_bytes_per_token(const void* handle) {
    const OTPlanContext* ctx = (const OTPlanContext*)handle;
    if (!ctx) return 0;
    size_t per_tok = 0;
    for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
        const OTPlanStateBinding* sb = &ctx->states[i];
        if (sb->kind != OTPLAN_STORAGE_PERSISTENT_KV_SEQ) continue;
        int ps = sb->past_slot;
        if (ps < 0 || (uint32_t)ps >= ctx->num_slots || ctx->init_ndims[ps] != 4) continue;
        int B = ctx->init_shapes[(size_t)ps * 8U + 0U];
        int kvh = ctx->init_shapes[(size_t)ps * 8U + 1U];
        int dim = ctx->init_shapes[(size_t)ps * 8U + 3U];
        size_t eb = otplan_dt_itemsize(ctx->slots[ps].dtype);
        per_tok += (size_t)B * (size_t)kvh * (size_t)dim * eb;
    }
    return per_tok;
}

int otplan_export_kv_prefix(const void* handle, int num_tokens, void* out_buf, size_t buf_cap) {
    const OTPlanContext* ctx = (const OTPlanContext*)handle;
    if (!ctx || num_tokens <= 0 || num_tokens > ctx->cur_state_seq || !out_buf) return 0;
    size_t per_tok = otplan_kv_bytes_per_token(handle);
    size_t needed = per_tok * (size_t)num_tokens;
    if (per_tok == 0 || buf_cap < needed) return 0;

    uint8_t* dst = (uint8_t*)out_buf;
    size_t off = 0;
    int cur_s = ctx->cur_state_seq;
    for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
        const OTPlanStateBinding* sb = &ctx->states[i];
        if (sb->kind != OTPLAN_STORAGE_PERSISTENT_KV_SEQ || !sb->buf) continue;
        int ps = sb->past_slot;
        if (ps < 0 || (uint32_t)ps >= ctx->num_slots || ctx->init_ndims[ps] != 4) continue;
        int B = ctx->init_shapes[(size_t)ps * 8U + 0U];
        int kvh = ctx->init_shapes[(size_t)ps * 8U + 1U];
        int dim = ctx->init_shapes[(size_t)ps * 8U + 3U];
        size_t tok_b = (size_t)dim * otplan_dt_itemsize(ctx->slots[ps].dtype);
        int stride_seq = (sb->in_place_alias && sb->max_seq_len >= cur_s) ? sb->max_seq_len : cur_s;
        size_t head_stride_b = (size_t)stride_seq * tok_b;
        size_t copy_b = (size_t)num_tokens * tok_b;
        int bh_total = B * kvh;
        for (int bh = 0; bh < bh_total; ++bh) {
            memcpy(dst + off, sb->buf + (size_t)bh * head_stride_b, copy_b);
            off += copy_b;
        }
    }
    return (off == needed) ? 1 : 0;
}

int otplan_import_kv_prefix(void* handle, int num_tokens, const void* in_buf, size_t buf_size) {
    OTPlanContext* ctx = (OTPlanContext*)handle;
    if (!ctx || num_tokens < 0) return 0;
    if (num_tokens == 0) return otplan_reset_state(handle);
    if (!in_buf) return 0;
    size_t per_tok = otplan_kv_bytes_per_token(handle);
    size_t needed = per_tok * (size_t)num_tokens;
    if (per_tok == 0 || buf_size < needed) return 0;

    for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
        const OTPlanStateBinding* sb = &ctx->states[i];
        if (sb->kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ && sb->max_seq_len > 0 && num_tokens > sb->max_seq_len) {
            return 0;
        }
    }

    const uint8_t* src = (const uint8_t*)in_buf;
    size_t off = 0;
    for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
        OTPlanStateBinding* sb = &ctx->states[i];
        if (sb->kind != OTPLAN_STORAGE_PERSISTENT_KV_SEQ || !sb->buf) continue;
        int ps = sb->past_slot;
        if (ps < 0 || (uint32_t)ps >= ctx->num_slots || ctx->init_ndims[ps] != 4) continue;
        int B = ctx->init_shapes[(size_t)ps * 8U + 0U];
        int kvh = ctx->init_shapes[(size_t)ps * 8U + 1U];
        int dim = ctx->init_shapes[(size_t)ps * 8U + 3U];
        size_t tok_b = (size_t)dim * otplan_dt_itemsize(ctx->slots[ps].dtype);
        int stride_seq = (sb->in_place_alias && sb->max_seq_len >= num_tokens) ? sb->max_seq_len : num_tokens;
        size_t head_stride_b = (size_t)stride_seq * tok_b;
        size_t copy_b = (size_t)num_tokens * tok_b;
        int bh_total = B * kvh;
        for (int bh = 0; bh < bh_total; ++bh) {
            memcpy(sb->buf + (size_t)bh * head_stride_b, src + off, copy_b);
            off += copy_b;
        }
        ctx->slots[ps].shape[0] = B;
        ctx->slots[ps].shape[1] = kvh;
        ctx->slots[ps].shape[2] = num_tokens;
        ctx->slots[ps].shape[3] = dim;
        ctx->slots[ps].size = (size_t)B * (size_t)kvh * (size_t)num_tokens * (size_t)dim;
    }
    ctx->cur_state_seq = num_tokens;
    ctx->shapes_dirty = 1;
    return (off == needed) ? 1 : 0;
}
