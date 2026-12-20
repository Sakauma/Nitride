#include "internal/otplan_ctx.h"
#include "internal/otplan_dyn_shape.h"
#include "internal/otplan_exec_helpers.h"

void otplan_setup_inplace_kv_aliases(OTPlanContext* ctx) {
    if (!ctx || ctx->num_state_bindings == 0) return;
    for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
        OTPlanStateBinding* sb = &ctx->states[i];
        if (sb->kind == OTPLAN_STORAGE_PERSISTENT_PAGED_KV) {
            int pns = sb->present_slot;
            if (pns >= 0 && (uint32_t)pns < ctx->num_slots) {
                int p_ext = 0;
                for (uint32_t o = 0; o < ctx->num_outputs; ++o) if (ctx->output_slots[o] == pns) { p_ext = 1; break; }
                if (!p_ext) { sb->in_place_alias = 1; ctx->slots[pns].data = sb->buf; ctx->kv_inplace_active = 1; }
            }
            continue;
        }
        if (sb->kind != OTPLAN_STORAGE_PERSISTENT_KV_SEQ || sb->max_seq_len <= 0) continue;
        int ns = sb->present_slot;
        if (ns < 0 || (uint32_t)ns >= ctx->num_slots) continue;
        int is_ext_out = 0;
        for (uint32_t o = 0; o < ctx->num_outputs; ++o) {
            if (ctx->output_slots[o] == ns) { is_ext_out = 1; break; }
        }
        if (is_ext_out) continue;
        sb->in_place_alias = 1;
        ctx->slots[ns].data = sb->buf;
        ctx->kv_inplace_active = 1;
        for (uint32_t st_i = 0; st_i < ctx->num_steps; ++st_i) {
            GraphExecStep* st = &ctx->steps[st_i];
            if (st->opcode == GOP_FLASH_ATTENTION || st->opcode == GOP_FLASH_ATTN_KV_QUANT || st->opcode == GOP_FLASH_ATTN_KV_INT4 || st->opcode == GOP_NSA_BLOCK_SPARSE_ATTN) {
                for (int ok = 1; ok < st->num_outputs && ok < 8; ++ok) {
                    if (st->outputs[ok] == ns) {
                        st->iparams[4] = sb->max_seq_len;
                    }
                }
            }
        }
    }
}

int otplan_kv_inplace_active(const void* handle) {
    return handle ? ((const OTPlanContext*)handle)->kv_inplace_active : 0;
}

int otplan_prepare_step_states(OTPlanContext* ctx, int is_static_exec) {
    if (!ctx) return 0;
    if (ctx->is_hibernated && !otplan_wake(ctx, 1)) return 0;
    if (is_static_exec && ctx->shapes_dirty) {
        for (uint32_t i = 0; i < ctx->num_inputs; ++i) {
            int s = ctx->input_slots[i];
            int nd = ctx->init_ndims[s];
            ctx->slots[s].ndim = nd;
            ctx->slots[s].size = ctx->init_sizes[s];
            for (int d = 0; d < nd; ++d) {
                ctx->slots[s].shape[d] = ctx->init_shapes[(size_t)s * 8U + (size_t)d];
            }
        }
    }
    if (ctx->num_state_bindings > 0) {
        int b_sz = 1, cur_seq = 1;
        if (ctx->num_inputs > 0) {
            int s0 = ctx->input_slots[0];
            if (ctx->slots[s0].ndim >= 2) {
                b_sz = ctx->slots[s0].shape[0];
                cur_seq = ctx->slots[s0].shape[1];
            } else if (ctx->slots[s0].ndim == 1) {
                cur_seq = ctx->slots[s0].shape[0];
            }
        }
        for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
            OTPlanStateBinding* sb = &ctx->states[i];
            int s = sb->past_slot;
            if (sb->kind == OTPLAN_STORAGE_AUTO_POS_IDS) {
                size_t total = (size_t)b_sz * (size_t)cur_seq;
                if (total * sizeof(int64_t) <= sb->cap_bytes && ctx->slots[s].shape) {
                    ctx->slots[s].ndim = 2;
                    ctx->slots[s].shape[0] = b_sz;
                    ctx->slots[s].shape[1] = cur_seq;
                    ctx->slots[s].size = total;
                    int64_t* dst = (int64_t*)sb->buf;
                    for (int b = 0; b < b_sz; ++b) {
                        for (int t = 0; t < cur_seq; ++t) {
                            dst[(size_t)b * (size_t)cur_seq + (size_t)t] = (int64_t)(ctx->cur_state_seq + t);
                        }
                    }
                }
            } else if (ctx->cur_state_seq == 0 && sb->kind == OTPLAN_STORAGE_PERSISTENT_STATE) {
                if (ctx->slots[s].ndim >= 2 && ctx->slots[s].shape && ctx->slots[s].shape[0] != b_sz) {
                    size_t rest = 1;
                    for (int d = 1; d < ctx->slots[s].ndim; ++d) rest *= (size_t)ctx->slots[s].shape[d];
                    size_t need = (size_t)b_sz * rest * otplan_dt_itemsize(ctx->slots[s].dtype);
                    if (need <= sb->cap_bytes) {
                        ctx->slots[s].shape[0] = b_sz;
                        ctx->slots[s].size = (size_t)b_sz * rest;
                    }
                }
            } else if (ctx->cur_state_seq == 0 && sb->kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ) {
                if (ctx->slots[s].ndim == 4 && ctx->slots[s].shape) {
                    ctx->slots[s].shape[0] = b_sz;
                    ctx->slots[s].shape[2] = 0;
                    ctx->slots[s].size = 0;
                }
            }
        }
    }
    if (is_static_exec && (ctx->shapes_dirty || ctx->num_state_bindings > 0)) {
        if (!otplan_propagate_dynamic_shapes(
                ctx->slots, ctx->slot_kinds, ctx->slot_caps,
                (int)ctx->num_slots, ctx->steps, (int)ctx->num_steps)) {
            return 0;
        }
        if (ctx->num_state_bindings == 0) ctx->shapes_dirty = 0;
    }
    return 1;
}

void otplan_commit_step_states(OTPlanContext* ctx) {
    if (!ctx || ctx->num_state_bindings == 0) return;
    int updated_seq = -1;
    for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
        OTPlanStateBinding* sb = &ctx->states[i];
        if (sb->kind == OTPLAN_STORAGE_PERSISTENT_STATE || sb->kind == OTPLAN_STORAGE_PERSISTENT_PAGED_KV) {
            int ps = sb->past_slot;
            int ns = sb->present_slot;
            if (ns >= 0 && (uint32_t)ns < ctx->num_slots) {
                size_t nb = ctx->slots[ns].size * otplan_dt_itemsize(ctx->slots[ns].dtype);
                if (nb <= sb->cap_bytes && ctx->slots[ns].data) {
                    if (nb > 0 && ctx->slots[ns].data != sb->buf) memcpy(sb->buf, ctx->slots[ns].data, nb);
                    ctx->slots[ps].ndim = ctx->slots[ns].ndim;
                    ctx->slots[ps].size = ctx->slots[ns].size;
                    for (int d = 0; d < ctx->slots[ns].ndim; ++d) {
                        ctx->slots[ps].shape[d] = ctx->slots[ns].shape[d];
                    }
                }
            }
        } else if (sb->kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ) {
            int ps = sb->past_slot;
            int ns = sb->present_slot;
            if (ns >= 0 && (uint32_t)ns < ctx->num_slots && ctx->slots[ns].ndim == 4) {
                int new_seq = ctx->slots[ns].shape[2];
                size_t nb = ctx->slots[ns].size * otplan_dt_itemsize(ctx->slots[ns].dtype);
                if (nb <= sb->cap_bytes && ctx->slots[ns].data &&
                    (sb->max_seq_len <= 0 || new_seq <= sb->max_seq_len)) {
                    if (!sb->in_place_alias && nb > 0 && ctx->slots[ns].data != sb->buf) {
                        memcpy(sb->buf, ctx->slots[ns].data, nb);
                    }
                    ctx->slots[ps].ndim = 4;
                    for (int d = 0; d < 4; ++d) ctx->slots[ps].shape[d] = ctx->slots[ns].shape[d];
                    ctx->slots[ps].size = ctx->slots[ns].size;
                    updated_seq = new_seq;
                }
            }
        }
    }
    if (updated_seq >= 0) {
        ctx->cur_state_seq = updated_seq;
    } else if (ctx->num_inputs > 0) {
        int s0 = ctx->input_slots[0];
        if (ctx->slots[s0].ndim >= 2) ctx->cur_state_seq += ctx->slots[s0].shape[1];
    }
}

int otplan_is_mmapped(const void* handle) {
    return handle ? ((const OTPlanContext*)handle)->is_mmapped : 0;
}

int otplan_state_seq_len(const void* handle) {
    return handle ? ((const OTPlanContext*)handle)->cur_state_seq : 0;
}

int otplan_reset_state(void* handle) {
    OTPlanContext* ctx = (OTPlanContext*)handle;
    if (!ctx) return 0;
    if (ctx->is_hibernated) return 1;
    ctx->cur_state_seq = 0;
    for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
        OTPlanStateBinding* sb = &ctx->states[i];
        memset(sb->buf, 0, sb->cap_bytes);
        int ps = sb->past_slot;
        int nd = ctx->init_ndims[ps];
        ctx->slots[ps].ndim = nd;
        for (int d = 0; d < nd; ++d) {
            ctx->slots[ps].shape[d] = ctx->init_shapes[(size_t)ps * 8U + (size_t)d];
        }
        if (sb->kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ && nd == 4) {
            ctx->slots[ps].shape[2] = 0;
            ctx->slots[ps].size = 0;
        } else {
            ctx->slots[ps].size = ctx->init_sizes[ps];
        }
    }
    return 1;
}

int otplan_dynamic_query_is_readonly(void) {
    return 1;
}

int otplan_execute_dynamic(
    void* handle,
    const void* const* input_buffers,
    const int* input_ndims,
    const int* const* input_shapes,
    void* const* output_buffers,
    int* output_ndims,
    int* const* output_shapes,
    size_t* output_nbytes
) {
    OTPlanContext* ctx = (OTPlanContext*)handle;
    if (!ctx) return 0;
    if (ctx->num_inputs > 0 && (!input_buffers || !input_ndims || !input_shapes)) return 0;

    OTPlanProbeStateDesc st_stack[64];
    OTPlanProbeStateDesc* st_descs = st_stack;
    if (ctx->num_state_bindings > 64U) {
        st_descs = (OTPlanProbeStateDesc*)malloc((size_t)ctx->num_state_bindings * sizeof(OTPlanProbeStateDesc));
        if (!st_descs) return 0;
    }
    for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
        st_descs[i].past_slot = ctx->states[i].past_slot;
        st_descs[i].kind = ctx->states[i].kind;
        st_descs[i].cap_bytes = ctx->states[i].cap_bytes;
    }
    int pv = otplan_probe_and_validate_dynamic(
        ctx->num_slots, ctx->num_steps, ctx->num_inputs, ctx->num_outputs,
        ctx->slots, ctx->shapes_pool, ctx->init_ndims, ctx->init_sizes, ctx->init_shapes,
        ctx->slot_kinds, ctx->slot_caps, ctx->steps, ctx->input_slots, ctx->output_slots,
        ctx->num_state_bindings, ctx->num_state_bindings > 0 ? st_descs : NULL,
        ctx->is_hibernated, ctx->cur_state_seq,
        input_buffers, input_ndims, input_shapes,
        output_buffers, output_ndims, output_shapes, output_nbytes, NULL
    );
    if (st_descs != st_stack) free(st_descs);
    if (pv == 0) return 0;
    if (pv == 2) return 1;

    if (ctx->is_hibernated && !otplan_wake(ctx, 1)) return 0;
    ctx->shapes_dirty = 1;

    for (uint32_t i = 0; i < ctx->num_inputs; ++i) {
        int s = ctx->input_slots[i];
        int nd = input_ndims[i];
        size_t cnt = 1;
        for (int d = 0; d < nd; ++d) cnt *= (size_t)input_shapes[i][d];
        size_t nb = cnt * otplan_dt_itemsize(ctx->slots[s].dtype);
        for (int d = 0; d < nd; ++d) ctx->slots[s].shape[d] = input_shapes[i][d];
        ctx->slots[s].ndim = nd;
        ctx->slots[s].size = cnt;
        ctx->slots[s].data = (nb > 0) ? (void*)input_buffers[i] : (void*)&ctx->dummy_word;
    }

    if (!otplan_prepare_step_states(ctx, 0)) return 0;
    if (!otplan_propagate_dynamic_shapes(
            ctx->slots, ctx->slot_kinds, ctx->slot_caps,
            (int)ctx->num_slots, ctx->steps, (int)ctx->num_steps)) {
        return 0;
    }

    for (uint32_t o = 0; o < ctx->num_outputs; ++o) {
        int s = ctx->output_slots[o];
        size_t nb = ctx->slots[s].size * otplan_dt_itemsize(ctx->slots[s].dtype);
        if (output_ndims) output_ndims[o] = ctx->slots[s].ndim;
        if (output_shapes && output_shapes[o]) {
            for (int d = 0; d < ctx->slots[s].ndim; ++d) output_shapes[o][d] = ctx->slots[s].shape[d];
        }
        if (output_nbytes) output_nbytes[o] = nb;
        if (ctx->slot_kinds[s] != OTPLAN_STORAGE_CONSTANT_BLOB) {
            ctx->slots[s].data = (nb > 0) ? output_buffers[o] : (void*)&ctx->dummy_word;
        }
    }

    int ok = otplan_run_graph_with_hooks(ctx);
    if (!ok) return 0;
    otplan_commit_step_states(ctx);

    for (uint32_t o = 0; o < ctx->num_outputs; ++o) {
        int s = ctx->output_slots[o];
        size_t nb = ctx->slots[s].size * otplan_dt_itemsize(ctx->slots[s].dtype);
        if (ctx->slot_kinds[s] == OTPLAN_STORAGE_CONSTANT_BLOB && nb > 0) {
            memcpy(output_buffers[o], ctx->slots[s].data, nb);
        }
    }
    return 1;
}
