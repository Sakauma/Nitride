#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tensor_ops_internal.h"
#include "internal/ot_trt_c_shim.h"

static char g_trt_shim_path[512] = {0};
static char g_trt_plugin_path[512] = {0};
static void* g_trt_dl_handle = NULL;
static ot_trt_create_fn g_fn_create = NULL;
static ot_trt_execute_fn g_fn_exec = NULL;
static ot_trt_destroy_fn g_fn_destroy = NULL;

typedef struct {
    const void* blob_ptr;
    size_t blob_size;
    void* session;
} TrtCachedSession;

#define TRT_MAX_CACHED_SESSIONS 32
static TrtCachedSession g_trt_sessions[TRT_MAX_CACHED_SESSIONS];
static int g_num_trt_sessions = 0;

void otplan_set_trt_shim_path(const char* shim_so_path, const char* plugin_so_path) {
    if (shim_so_path) {
        size_t n = strlen(shim_so_path);
        if (n >= sizeof(g_trt_shim_path)) n = sizeof(g_trt_shim_path) - 1;
        if (strncmp(g_trt_shim_path, shim_so_path, n) != 0 || g_trt_shim_path[n] != 0) {
            for (int i = 0; i < g_num_trt_sessions; ++i) {
                if (g_fn_destroy && g_trt_sessions[i].session) g_fn_destroy(g_trt_sessions[i].session);
            }
            g_num_trt_sessions = 0;
            if (g_trt_dl_handle) { dlclose(g_trt_dl_handle); g_trt_dl_handle = NULL; }
            g_fn_create = NULL; g_fn_exec = NULL; g_fn_destroy = NULL;
            memcpy(g_trt_shim_path, shim_so_path, n);
            g_trt_shim_path[n] = 0;
        }
    }
    if (plugin_so_path) {
        size_t n = strlen(plugin_so_path);
        if (n >= sizeof(g_trt_plugin_path)) n = sizeof(g_trt_plugin_path) - 1;
        memcpy(g_trt_plugin_path, plugin_so_path, n);
        g_trt_plugin_path[n] = 0;
    }
}

int otplan_uma_session_pool_active(const void* handle) {
    (void)handle;
    return 0;
}

int otplan_uma_ro_fallback_used(const void* handle) {
    (void)handle;
    return 0;
}

static int ot_ensure_trt_shim_loaded(void) {
    if (g_fn_create && g_fn_exec && g_fn_destroy) return 1;
    const char* cand = g_trt_shim_path[0] ? g_trt_shim_path : getenv("OT_TRT_SHIM_LIB");
    if (!cand || !cand[0]) cand = "libot_trt_c_shim.so";
    g_trt_dl_handle = dlopen(cand, RTLD_NOW | RTLD_LOCAL);
    if (!g_trt_dl_handle) return 0;
    g_fn_create = (ot_trt_create_fn)dlsym(g_trt_dl_handle, "ot_trt_create_session");
    g_fn_exec = (ot_trt_execute_fn)dlsym(g_trt_dl_handle, "ot_trt_execute");
    g_fn_destroy = (ot_trt_destroy_fn)dlsym(g_trt_dl_handle, "ot_trt_destroy_session");
    if (!g_fn_create || !g_fn_exec || !g_fn_destroy) {
        dlclose(g_trt_dl_handle);
        g_trt_dl_handle = NULL;
        g_fn_create = NULL; g_fn_exec = NULL; g_fn_destroy = NULL;
        return 0;
    }
    return 1;
}

int trt_engine_step_forward(const Tensor* engine_blob, const Tensor* const* inputs,
                            int num_inputs, Tensor* const* outputs, int num_outputs) {
    if (!engine_blob || !engine_blob->data || engine_blob->size == 0) return 0;
    if (!ot_ensure_trt_shim_loaded()) return 0;
    const char* plug = g_trt_plugin_path[0] ? g_trt_plugin_path : getenv("OT_TRT_PLUGIN_LIB");
    void* sess = NULL;
    for (int i = 0; i < g_num_trt_sessions; ++i) {
        if (g_trt_sessions[i].blob_ptr == engine_blob->data && g_trt_sessions[i].blob_size == engine_blob->size) {
            sess = g_trt_sessions[i].session;
            break;
        }
    }
    if (!sess) {
        sess = g_fn_create(engine_blob->data, engine_blob->size, plug);
        if (!sess) return 0;
        if (g_num_trt_sessions < TRT_MAX_CACHED_SESSIONS) {
            g_trt_sessions[g_num_trt_sessions].blob_ptr = engine_blob->data;
            g_trt_sessions[g_num_trt_sessions].blob_size = engine_blob->size;
            g_trt_sessions[g_num_trt_sessions].session = sess;
            g_num_trt_sessions++;
        }
    }
    const void* in_ptrs[12];
    int in_ndims[12], in_dtypes[12];
    const int* in_shapes[12];
    for (int i = 0; i < num_inputs; ++i) {
        if (!inputs[i] || !inputs[i]->data) return 0;
        in_ptrs[i] = inputs[i]->data;
        in_ndims[i] = inputs[i]->ndim;
        in_shapes[i] = inputs[i]->shape;
        in_dtypes[i] = (int)inputs[i]->dtype;
    }
    void* out_ptrs[8];
    int out_ndims[8], out_dtypes[8];
    const int* out_shapes[8];
    for (int o = 0; o < num_outputs; ++o) {
        if (!outputs[o] || !outputs[o]->data) return 0;
        out_ptrs[o] = outputs[o]->data;
        out_ndims[o] = outputs[o]->ndim;
        out_shapes[o] = outputs[o]->shape;
        out_dtypes[o] = (int)outputs[o]->dtype;
    }
    int ok = g_fn_exec(sess, num_inputs, in_ptrs, in_ndims, in_shapes, in_dtypes,
                       num_outputs, out_ptrs, out_ndims, out_shapes, out_dtypes);
    int cached = 0;
    for (int i = 0; i < g_num_trt_sessions; ++i) {
        if (g_trt_sessions[i].session == sess) { cached = 1; break; }
    }
    if (!cached) g_fn_destroy(sess);
    return ok;
}

static inline Tensor* p8_slot(Tensor* slots, int num_slots, int idx) {
    return (idx >= 0 && idx < num_slots) ? &slots[idx] : NULL;
}

int graph_plan_execute_phase8_ext(const GraphExecStep* st, Tensor* slots, int num_slots) {
    if (!st || !slots) return 0;
    Tensor* in0 = p8_slot(slots, num_slots, st->inputs[0]);
    Tensor* in1 = p8_slot(slots, num_slots, st->inputs[1]);
    Tensor* in2 = p8_slot(slots, num_slots, st->inputs[2]);
    Tensor* in3 = p8_slot(slots, num_slots, st->inputs[3]);
    Tensor* in4 = p8_slot(slots, num_slots, st->inputs[4]);
    Tensor* in5 = p8_slot(slots, num_slots, st->inputs[5]);
    Tensor* in6 = p8_slot(slots, num_slots, st->inputs[6]);
    Tensor* in7 = p8_slot(slots, num_slots, st->inputs[7]);
    Tensor* in8 = p8_slot(slots, num_slots, st->inputs[8]);
    Tensor* in9 = p8_slot(slots, num_slots, st->inputs[9]);
    Tensor* in10 = p8_slot(slots, num_slots, st->inputs[10]);
    Tensor* out0 = p8_slot(slots, num_slots, st->outputs[0]);
    Tensor* out1 = p8_slot(slots, num_slots, st->outputs[1]);
    Tensor* out2 = p8_slot(slots, num_slots, st->outputs[2]);
    Tensor* out3 = p8_slot(slots, num_slots, st->outputs[3]);
    Tensor* out4 = p8_slot(slots, num_slots, st->outputs[4]);

    switch (st->opcode) {
        case GOP_GATHER_BLOCK_QUANT:
            gather_block_quant_forward(in0, in1, in2, in3, out0, st->iparams[0], st->iparams[1], st->iparams[2]);
            return 1;
        case GOP_MATMUL_TRANSB:
            matmul_transb_forward(in0, in1, in2, out0);
            return 1;
        case GOP_FLASH_ATTN_KV_QUANT:
            flash_attention_kv_quant_strided_forward(
                in0, in1, in2, in3, in4, in5, in6, in7,
                out0, out1, out2, out3, out4,
                st->iparams[0], st->iparams[1], st->fparams[0],
                st->iparams[2], st->iparams[3], st->fparams[1], st->iparams[4]
            );
            return 1;
        case GOP_FLASH_ATTN_KV_INT4:
            flash_attention_kv_int4_strided_forward(
                in0, in1, in2, in3, in4, in5, in6, in7,
                out0, out1, out2, out3, out4,
                st->iparams[0], st->iparams[1], st->fparams[0],
                st->iparams[2], st->iparams[3], st->fparams[1], st->iparams[4], st->iparams[5]
            );
            return 1;
        case GOP_TRT_ENGINE: {
            const Tensor* ins[11] = {NULL};
            Tensor* outs[8] = {NULL};
            int n_in = (st->num_inputs > 1) ? (st->num_inputs - 1) : 0;
            if (n_in > 11) n_in = 11;
            int n_out = st->num_outputs > 8 ? 8 : st->num_outputs;
            for (int i = 0; i < n_in; ++i) ins[i] = p8_slot(slots, num_slots, st->inputs[i + 1]);
            for (int o = 0; o < n_out; ++o) outs[o] = p8_slot(slots, num_slots, st->outputs[o]);
            return trt_engine_step_forward(in0, ins, n_in, outs, n_out);
        }
        case GOP_SLICE_TAIL_TOKENS:
            slice_tail_tokens_forward(in0, out0, st->iparams[0], st->iparams[1]);
            return 1;
        case GOP_QWEN_PATCH_EMBED_3D:
            qwen_patch_embed_3d_forward(
                in0, in1, in2, in3, out0,
                st->iparams[0], st->iparams[1], st->iparams[2], st->iparams[3], st->iparams[4]
            );
            return 1;
        case GOP_DART_VISUAL_PRUNE:
            dart_visual_prune_forward(in0, out0, out1, out0 ? out0->shape[1] : st->iparams[0], st->iparams[1]);
            return 1;
        case GOP_DINOV3_PATCH_EMBED:
            dinov3_patch_embed_forward(
                in0, in1, in2, in3, in4, in5, out0,
                st->iparams[0], st->iparams[1], st->iparams[2], st->iparams[3]
            );
            return 1;
        case GOP_DINOV3_AXIAL_ROPE:
            dinov3_axial_rope_forward(
                in0, in1, in2, out0,
                st->iparams[0], st->iparams[1], st->iparams[2], st->iparams[3], st->iparams[4], st->iparams[5]
            );
            return 1;
        case GOP_SAM2_DECODE_MASKS:
            sam2_decode_masks_forward(
                in0, in1, in2, in3, out0,
                st->iparams[0], st->iparams[1], st->iparams[2], st->iparams[3]
            );
            return 1;
        case GOP_GATED_DELTANET:
            gated_deltanet_chunk_wy_forward(
                in0, in1, in2, in3, in4, in5, in6, in7, in8, in9, in10,
                out0, out1, out2,
                st->iparams[0], st->iparams[1], st->iparams[2], st->iparams[3],
                st->iparams[4], st->fparams[0],
                st->iparams[5], st->iparams[6]
            );
            return 1;
        case GOP_NSA_BLOCK_SPARSE_ATTN:
            nsa_block_sparse_attention_forward(
                in0, in1, in2, in3, in4, in5, in6,
                out0, out1, out2,
                st->iparams[0], st->iparams[1], st->fparams[0], st->iparams[2],
                st->iparams[5], st->iparams[6], st->iparams[7], st->iparams[3],
                st->iparams[8], st->iparams[9], st->fparams[2], st->fparams[1], st->iparams[4]
            );
            return 1;
        case GOP_PAGED_NSA_ATTN:
            paged_nsa_block_sparse_attention_forward(
                in0, in1, in2, in3, in4, in5, in6, in7, in8,
                out0,
                st->iparams[0], st->iparams[1], st->fparams[0], st->iparams[2],
                st->iparams[4], st->iparams[5], st->iparams[3],
                st->iparams[6], st->iparams[7], st->fparams[2], st->fparams[1]
            );
            return 1;
        case GOP_PAGED_NSA_KV_INT4:
            paged_nsa_kv_int4_attention_forward(
                in0, in1, in2, in3, in4, in5, in6, in7, in8, in9, in10,
                out0,
                st->iparams[0], st->iparams[1], st->fparams[0], st->iparams[2],
                st->iparams[4], st->iparams[5], st->iparams[3],
                st->iparams[6], st->iparams[7], st->iparams[8], st->iparams[9],
                st->fparams[2], st->fparams[1]
            );
            return 1;
        case GOP_PAGED_KV_INT4_APPEND:
            paged_kv_int4_append_state_forward(
                in0, in1, in2, in3, in4, in5, in6, in7, in8, in9,
                out0, out1, out2, out3, out4,
                p8_slot(slots, num_slots, st->outputs[5]),
                p8_slot(slots, num_slots, st->outputs[6]),
                st->iparams[0], st->iparams[1]
            );
            return 1;
        case GOP_VISION_LINEAR_TC:
            vision_linear_tc_forward(
                in0, in1, in2, in3, in4, out0,
                st->iparams[0], st->iparams[1], st->iparams[2],
                st->iparams[3], st->iparams[4], st->iparams[5]
            );
            return 1;
        default:
            return 0;
    }
}
