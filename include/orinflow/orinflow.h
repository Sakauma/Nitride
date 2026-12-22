#ifndef ORINFLOW_PUBLIC_SDK_ORINFLOW_H
#define ORINFLOW_PUBLIC_SDK_ORINFLOW_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#if defined(__has_include) && __has_include("../c_runtime/otplan_runtime.h")
#include "../c_runtime/otplan_runtime.h"
#else
#include "../../c_runtime/otplan_runtime.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define ORINFLOW_NAME "OrinFlow"
#define ORINFLOW_VERSION_MAJOR 1
#define ORINFLOW_VERSION_MINOR 0
#define ORINFLOW_VERSION_PATCH 0
#define ORINFLOW_VERSION_STR "1.0.0"
#define ORINFLOW_ABI_VERSION 13

typedef enum {
    OF_OK = 0,
    OF_ERR_INVALID_ARG = 1,
    OF_ERR_BACKEND_LOAD = 2,
    OF_ERR_MODEL_LOAD = 3,
    OF_ERR_EXECUTION = 4,
    OF_ERR_UNSUPPORTED = 5
} of_status_t;

typedef struct {
    OTPlanBackend api;
} of_runtime_t;

typedef struct {
    of_runtime_t* rt;
    void* handle;
} of_session_t;

typedef struct {
    of_runtime_t* rt;
    void* handle;
} of_lora_t;

typedef struct {
    const char* name;
    int dtype;
    int ndim;
    int shape[8];
    size_t nbytes;
} of_tensor_desc_t;

static inline const char* of_framework_name(void) { return ORINFLOW_NAME; }
static inline const char* of_framework_version(void) { return ORINFLOW_VERSION_STR; }
static inline int of_runtime_abi_version(const of_runtime_t* rt) {
    return (rt && rt->api.abi_version) ? rt->api.abi_version() : ORINFLOW_ABI_VERSION;
}

static inline of_status_t of_runtime_open(of_runtime_t* rt, const char* backend_so_path) {
    if (!rt || !backend_so_path) return OF_ERR_INVALID_ARG;
    if (!otplan_backend_open(&rt->api, backend_so_path)) return OF_ERR_BACKEND_LOAD;
    return OF_OK;
}

static inline void of_runtime_close(of_runtime_t* rt) {
    if (!rt) return;
    otplan_backend_close(&rt->api);
}

static inline of_status_t of_session_create(of_runtime_t* rt, const char* otplan_path, of_session_t* out_sess) {
    if (!rt || !otplan_path || !out_sess || !rt->api.load_file) return OF_ERR_INVALID_ARG;
    void* h = rt->api.load_file(otplan_path);
    if (!h) return OF_ERR_MODEL_LOAD;
    out_sess->rt = rt;
    out_sess->handle = h;
    return OF_OK;
}

static inline of_status_t of_session_clone_workspace(const of_session_t* base_sess, of_session_t* out_clone) {
    if (!base_sess || !base_sess->rt || !base_sess->handle || !out_clone) return OF_ERR_INVALID_ARG;
    if (!base_sess->rt->api.clone_workspace) return OF_ERR_UNSUPPORTED;
    if (!base_sess->rt->api.workspace_clone_holds_weights ||
        !base_sess->rt->api.workspace_clone_holds_weights()) {
        return OF_ERR_UNSUPPORTED;
    }
    void* h = base_sess->rt->api.clone_workspace(base_sess->handle);
    if (!h) return OF_ERR_MODEL_LOAD;
    out_clone->rt = base_sess->rt;
    out_clone->handle = h;
    return OF_OK;
}

static inline void of_session_destroy(of_session_t* sess) {
    if (!sess || !sess->rt || !sess->handle) return;
    if (sess->rt->api.destroy) sess->rt->api.destroy(sess->handle);
    sess->handle = NULL;
}

static inline int of_session_num_inputs(const of_session_t* s) {
    return (s && s->rt && s->handle) ? s->rt->api.num_inputs(s->handle) : 0;
}

static inline int of_session_num_outputs(const of_session_t* s) {
    return (s && s->rt && s->handle) ? s->rt->api.num_outputs(s->handle) : 0;
}

static inline int of_session_num_steps(const of_session_t* s) {
    return (s && s->rt && s->handle) ? s->rt->api.num_steps(s->handle) : 0;
}

static inline size_t of_session_arena_bytes(const of_session_t* s) {
    return (s && s->rt && s->handle) ? s->rt->api.arena_bytes(s->handle) : 0;
}

static inline of_status_t of_session_input_desc(const of_session_t* s, int index, of_tensor_desc_t* out_desc) {
    if (!s || !s->rt || !s->handle || !out_desc) return OF_ERR_INVALID_ARG;
    memset(out_desc, 0, sizeof(*out_desc));
    out_desc->name = s->rt->api.input_name(s->handle, index);
    if (!out_desc->name) return OF_ERR_INVALID_ARG;
    if (!s->rt->api.input_meta(s->handle, index, &out_desc->dtype, &out_desc->ndim, out_desc->shape, &out_desc->nbytes)) {
        return OF_ERR_INVALID_ARG;
    }
    return OF_OK;
}

static inline of_status_t of_session_output_desc(const of_session_t* s, int index, of_tensor_desc_t* out_desc) {
    if (!s || !s->rt || !s->handle || !out_desc) return OF_ERR_INVALID_ARG;
    memset(out_desc, 0, sizeof(*out_desc));
    out_desc->name = s->rt->api.output_name(s->handle, index);
    if (!out_desc->name) return OF_ERR_INVALID_ARG;
    if (!s->rt->api.output_meta(s->handle, index, &out_desc->dtype, &out_desc->ndim, out_desc->shape, &out_desc->nbytes)) {
        return OF_ERR_INVALID_ARG;
    }
    return OF_OK;
}

static inline of_status_t of_session_run(of_session_t* s, const void* const* inputs, void* const* outputs) {
    if (!s || !s->rt || !s->handle) return OF_ERR_INVALID_ARG;
    return s->rt->api.execute(s->handle, inputs, outputs) ? OF_OK : OF_ERR_EXECUTION;
}

static inline of_status_t of_session_run_dynamic(
    of_session_t* s,
    const void* const* inputs,
    const int* in_ndims,
    const int* const* in_shapes,
    void* const* outputs,
    int* out_ndims,
    int* const* out_shapes,
    size_t* out_nbytes
) {
    if (!s || !s->rt || !s->handle) return OF_ERR_INVALID_ARG;
    if (!s->rt->api.execute_dynamic) return OF_ERR_UNSUPPORTED;
    return s->rt->api.execute_dynamic(s->handle, inputs, in_ndims, in_shapes, outputs, out_ndims, out_shapes, out_nbytes)
        ? OF_OK
        : OF_ERR_EXECUTION;
}

static inline of_status_t of_lora_open(of_runtime_t* rt, const char* lora_path, of_lora_t* out_lora) {
    if (!rt || !lora_path || !out_lora) return OF_ERR_INVALID_ARG;
    if (!rt->api.lora_load_file) return OF_ERR_UNSUPPORTED;
    void* h = rt->api.lora_load_file(lora_path);
    if (!h) return OF_ERR_MODEL_LOAD;
    out_lora->rt = rt;
    out_lora->handle = h;
    return OF_OK;
}

static inline void of_lora_close(of_lora_t* lora) {
    if (!lora || !lora->rt || !lora->handle) return;
    if (lora->rt->api.lora_destroy) lora->rt->api.lora_destroy(lora->handle);
    lora->handle = NULL;
}

static inline of_status_t of_session_attach_lora(of_session_t* s, const of_lora_t* lora, float scale_mult) {
    if (!s || !s->rt || !s->handle || !lora || !lora->handle) return OF_ERR_INVALID_ARG;
    if (!s->rt->api.attach_lora) return OF_ERR_UNSUPPORTED;
    return s->rt->api.attach_lora(s->handle, lora->handle, scale_mult) ? OF_OK : OF_ERR_EXECUTION;
}

static inline of_status_t of_session_detach_lora(of_session_t* s) {
    if (!s || !s->rt || !s->handle) return OF_ERR_INVALID_ARG;
    if (!s->rt->api.detach_lora) return OF_ERR_UNSUPPORTED;
    return s->rt->api.detach_lora(s->handle) ? OF_OK : OF_ERR_EXECUTION;
}

static inline of_status_t of_session_hibernate(of_session_t* s) {
    if (!s || !s->rt || !s->handle) return OF_ERR_INVALID_ARG;
    if (!s->rt->api.hibernate) return OF_ERR_UNSUPPORTED;
    return s->rt->api.hibernate(s->handle) ? OF_OK : OF_ERR_EXECUTION;
}

static inline of_status_t of_session_wake(of_session_t* s, int prefetch_weights) {
    if (!s || !s->rt || !s->handle) return OF_ERR_INVALID_ARG;
    if (!s->rt->api.wake) return OF_ERR_UNSUPPORTED;
    return s->rt->api.wake(s->handle, prefetch_weights) ? OF_OK : OF_ERR_EXECUTION;
}

static inline int of_session_is_hibernated(const of_session_t* s) {
    return (s && s->rt && s->handle && s->rt->api.is_hibernated) ? s->rt->api.is_hibernated(s->handle) : 0;
}

static inline size_t of_session_footprint_bytes(const of_session_t* s) {
    return (s && s->rt && s->handle && s->rt->api.footprint_bytes) ? s->rt->api.footprint_bytes(s->handle) : 0;
}

static inline size_t of_session_active_resident_bytes(const of_session_t* s) {
    return (s && s->rt && s->handle && s->rt->api.active_resident_bytes) ? s->rt->api.active_resident_bytes(s->handle) : 0;
}

static inline size_t of_session_recurrent_state_bytes(const of_session_t* s) {
    return (s && s->rt && s->handle && s->rt->api.recurrent_state_bytes) ? s->rt->api.recurrent_state_bytes(s->handle) : 0;
}

static inline int of_session_export_recurrent_state(const of_session_t* s, void* out_buf, size_t buf_cap) {
    return (s && s->rt && s->handle && s->rt->api.export_recurrent_state)
        ? s->rt->api.export_recurrent_state(s->handle, out_buf, buf_cap)
        : 0;
}

static inline int of_session_import_recurrent_state(of_session_t* s, const void* in_buf, size_t buf_size) {
    return (s && s->rt && s->handle && s->rt->api.import_recurrent_state)
        ? s->rt->api.import_recurrent_state(s->handle, in_buf, buf_size)
        : 0;
}


#define OF_GDN_TC_MODE_AUTO 0
#define OF_GDN_TC_MODE_SCALAR_SEQ 1
#define OF_GDN_TC_MODE_WY_FP16_TC 2
#define OF_GDN_TC_MODE_WY_BF16_TC 3
#define OF_GDN_TC_MODE_WY_FP32 4

typedef struct {
    uint64_t total_calls;
    uint64_t wy_fp16_tc_calls;
    uint64_t wy_bf16_tc_calls;
    uint64_t wy_fp32_calls;
    uint64_t scalar_seq_calls;
    uint64_t total_chunks;
    uint64_t total_tokens;
    uint64_t mma_16x16x16_tiles;
    uint64_t block_ut16_inversions;
    uint64_t state_io_bytes_saved;
    int last_chunk_size;
    int last_effective_tc_mode;
} of_gdn_wy_stats_t;

static inline void of_runtime_gdn_wy_reset_stats(of_runtime_t* rt) {
    if (rt && rt->api.gdn_wy_reset_stats) rt->api.gdn_wy_reset_stats();
}

static inline of_status_t of_runtime_gdn_wy_set_policy(of_runtime_t* rt, int tc_mode, int chunk_size, int min_wy_seq_len) {
    if (!rt) return OF_ERR_INVALID_ARG;
    if (!rt->api.gdn_wy_set_default_policy) return OF_ERR_UNSUPPORTED;
    rt->api.gdn_wy_set_default_policy(tc_mode, chunk_size, min_wy_seq_len);
    return OF_OK;
}

static inline of_status_t of_runtime_gdn_wy_get_stats(const of_runtime_t* rt, of_gdn_wy_stats_t* out_stats) {
    if (!rt || !out_stats) return OF_ERR_INVALID_ARG;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!rt->api.gdn_wy_get_stats) return OF_ERR_UNSUPPORTED;
    uint64_t cnt[10] = {0};
    int prm[2] = {0};
    rt->api.gdn_wy_get_stats(cnt, prm);
    out_stats->total_calls = cnt[0];
    out_stats->wy_fp16_tc_calls = cnt[1];
    out_stats->wy_bf16_tc_calls = cnt[2];
    out_stats->wy_fp32_calls = cnt[3];
    out_stats->scalar_seq_calls = cnt[4];
    out_stats->total_chunks = cnt[5];
    out_stats->total_tokens = cnt[6];
    out_stats->mma_16x16x16_tiles = cnt[7];
    out_stats->block_ut16_inversions = cnt[8];
    out_stats->state_io_bytes_saved = cnt[9];
    out_stats->last_chunk_size = prm[0];
    out_stats->last_effective_tc_mode = prm[1];
    return OF_OK;
}


#define OF_NSA_TC_MODE_AUTO 0
#define OF_NSA_TC_MODE_FP16_TC 1
#define OF_NSA_TC_MODE_BF16_TC 2
#define OF_NSA_TC_MODE_FP32 3

#define OF_NSA_GATE_NONE 0
#define OF_NSA_GATE_SIGMOID 1
#define OF_NSA_GATE_SWISH 2

typedef struct {
    uint64_t prefill_calls;
    uint64_t paged_decode_calls;
    uint64_t fp16_tc_calls;
    uint64_t bf16_tc_calls;
    uint64_t fp32_calls;
    uint64_t total_candidate_blocks;
    uint64_t selected_active_blocks;
    uint64_t skipped_kv_blocks;
    uint64_t mma_16x16x16_tiles;
    uint64_t kv_bytes_actual_read;
    uint64_t kv_bytes_dense_baseline;
    uint64_t kv_bytes_saved;
    int last_block_size;
    int last_top_k_blocks;
    int last_window_tokens;
    int last_effective_tc_mode;
} of_nsa_stats_t;

static inline void of_runtime_nsa_reset_stats(of_runtime_t* rt) {
    if (rt && rt->api.nsa_reset_stats) rt->api.nsa_reset_stats();
}

static inline of_status_t of_runtime_nsa_set_policy(
    of_runtime_t* rt, int tc_mode, int block_size, int top_k_blocks, int window_tokens
) {
    if (!rt) return OF_ERR_INVALID_ARG;
    if (!rt->api.nsa_set_default_policy) return OF_ERR_UNSUPPORTED;
    rt->api.nsa_set_default_policy(tc_mode, block_size, top_k_blocks, window_tokens);
    return OF_OK;
}

static inline of_status_t of_runtime_nsa_get_stats(const of_runtime_t* rt, of_nsa_stats_t* out_stats) {
    if (!rt || !out_stats) return OF_ERR_INVALID_ARG;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!rt->api.nsa_get_stats) return OF_ERR_UNSUPPORTED;
    uint64_t cnt[12] = {0};
    int prm[4] = {0};
    rt->api.nsa_get_stats(cnt, prm);
    out_stats->prefill_calls = cnt[0];
    out_stats->paged_decode_calls = cnt[1];
    out_stats->fp16_tc_calls = cnt[2];
    out_stats->bf16_tc_calls = cnt[3];
    out_stats->fp32_calls = cnt[4];
    out_stats->total_candidate_blocks = cnt[5];
    out_stats->selected_active_blocks = cnt[6];
    out_stats->skipped_kv_blocks = cnt[7];
    out_stats->mma_16x16x16_tiles = cnt[8];
    out_stats->kv_bytes_actual_read = cnt[9];
    out_stats->kv_bytes_dense_baseline = cnt[10];
    out_stats->kv_bytes_saved = cnt[11];
    out_stats->last_block_size = prm[0];
    out_stats->last_top_k_blocks = prm[1];
    out_stats->last_window_tokens = prm[2];
    out_stats->last_effective_tc_mode = prm[3];
    return OF_OK;
}

typedef struct {
    uint64_t int4_paged_decode_calls;
    uint64_t hadamard_rotations;
    uint64_t int4_kv_bytes_actual_read;
    uint64_t fp16_nsa_kv_bytes_equiv;
    uint64_t dense_fp16_kv_bytes_baseline;
    uint64_t pool_resident_int4_bytes;
    uint64_t pool_resident_fp16_bytes;
    uint64_t int4_unpacked_vectors;
    int last_use_hadamard;
    int last_key_group_size;
    int last_hadamard_block_dim;
    int last_effective_tc_mode;
} of_nsa_int4_stats_t;

static inline void of_runtime_nsa_int4_reset_stats(of_runtime_t* rt) {
    if (rt && rt->api.nsa_int4_reset_stats) rt->api.nsa_int4_reset_stats();
}

static inline of_status_t of_runtime_nsa_int4_get_stats(const of_runtime_t* rt, of_nsa_int4_stats_t* out_stats) {
    if (!rt || !out_stats) return OF_ERR_INVALID_ARG;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!rt->api.nsa_int4_get_stats) return OF_ERR_UNSUPPORTED;
    uint64_t cnt[8] = {0};
    int prm[4] = {0};
    rt->api.nsa_int4_get_stats(cnt, prm);
    out_stats->int4_paged_decode_calls = cnt[0];
    out_stats->hadamard_rotations = cnt[1];
    out_stats->int4_kv_bytes_actual_read = cnt[2];
    out_stats->fp16_nsa_kv_bytes_equiv = cnt[3];
    out_stats->dense_fp16_kv_bytes_baseline = cnt[4];
    out_stats->pool_resident_int4_bytes = cnt[5];
    out_stats->pool_resident_fp16_bytes = cnt[6];
    out_stats->int4_unpacked_vectors = cnt[7];
    out_stats->last_use_hadamard = prm[0];
    out_stats->last_key_group_size = prm[1];
    out_stats->last_hadamard_block_dim = prm[2];
    out_stats->last_effective_tc_mode = prm[3];
    return OF_OK;
}


#define OF_VISION_TC_MODE_AUTO 0
#define OF_VISION_TC_MODE_FP16_TC 1
#define OF_VISION_TC_MODE_BF16_TC 2
#define OF_VISION_TC_MODE_FP32 3

#define OF_VISION_ACT_NONE 0
#define OF_VISION_ACT_GELU_TANH 1
#define OF_VISION_ACT_GELU_ERF 2
#define OF_VISION_ACT_SILU 3

typedef struct {
    uint64_t linear_tc_calls;
    uint64_t patch_tc_calls;
    uint64_t fp16_tc_calls;
    uint64_t bf16_tc_calls;
    uint64_t fp32_calls;
    uint64_t int4_linear_calls;
    uint64_t awq_scaled_calls;
    uint64_t hadamard_rotated_rows;
    uint64_t fused_activation_calls;
    uint64_t mma_16x16x16_tiles;
    uint64_t weight_bytes_actual_read;
    uint64_t weight_bytes_fp32_baseline;
    int last_group_size;
    int last_hadamard_block;
    int last_act_mode;
    int last_effective_tc_mode;
} of_vision_tc_stats_t;

static inline void of_runtime_vision_tc_reset_stats(of_runtime_t* rt) {
    if (rt && rt->api.vision_tc_reset_stats) rt->api.vision_tc_reset_stats();
}

static inline of_status_t of_runtime_vision_tc_set_policy(of_runtime_t* rt, int tc_mode, int enable_patch_tc) {
    if (!rt) return OF_ERR_INVALID_ARG;
    if (!rt->api.vision_tc_set_default_policy) return OF_ERR_UNSUPPORTED;
    rt->api.vision_tc_set_default_policy(tc_mode, enable_patch_tc);
    return OF_OK;
}

static inline of_status_t of_runtime_vision_tc_get_stats(const of_runtime_t* rt, of_vision_tc_stats_t* out_stats) {
    if (!rt || !out_stats) return OF_ERR_INVALID_ARG;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!rt->api.vision_tc_get_stats) return OF_ERR_UNSUPPORTED;
    uint64_t cnt[12] = {0};
    int prm[4] = {0};
    rt->api.vision_tc_get_stats(cnt, prm);
    out_stats->linear_tc_calls = cnt[0];
    out_stats->patch_tc_calls = cnt[1];
    out_stats->fp16_tc_calls = cnt[2];
    out_stats->bf16_tc_calls = cnt[3];
    out_stats->fp32_calls = cnt[4];
    out_stats->int4_linear_calls = cnt[5];
    out_stats->awq_scaled_calls = cnt[6];
    out_stats->hadamard_rotated_rows = cnt[7];
    out_stats->fused_activation_calls = cnt[8];
    out_stats->mma_16x16x16_tiles = cnt[9];
    out_stats->weight_bytes_actual_read = cnt[10];
    out_stats->weight_bytes_fp32_baseline = cnt[11];
    out_stats->last_group_size = prm[0];
    out_stats->last_hadamard_block = prm[1];
    out_stats->last_act_mode = prm[2];
    out_stats->last_effective_tc_mode = prm[3];
    return OF_OK;
}

#ifndef OTPLAN_MAX_PROFILE_OPCODES
#define OTPLAN_MAX_PROFILE_OPCODES 128
#endif

#define OF_UMA_PRESSURE_NOMINAL 0
#define OF_UMA_PRESSURE_ELEVATED 1
#define OF_UMA_PRESSURE_HIGH 2
#define OF_UMA_PRESSURE_CRITICAL 3

typedef struct {
    uint64_t sys_mem_total_bytes;
    uint64_t sys_mem_available_bytes;
    uint64_t sys_page_cache_bytes;
    uint64_t sys_cma_free_bytes;
    uint64_t proc_rss_bytes;
    uint64_t proc_hwm_bytes;
    uint64_t proc_rss_anon_bytes;
    uint64_t proc_rss_file_bytes;
    uint64_t runtime_active_resident_bytes;
    uint64_t runtime_peak_resident_bytes;
    uint64_t runtime_parked_mmap_bytes;
    uint64_t device_alloc_current_bytes;
    uint64_t device_alloc_peak_bytes;
    uint64_t uma_mapped_current_bytes;
    uint64_t uma_mapped_peak_bytes;
    uint64_t uma_zero_copy_hits;
    int is_tegra_orin;
    int is_integrated_uma;
    int l4t_major;
    int l4t_rev_x10;
    int active_sessions;
    int hibernated_sessions;
    int gpu_freq_mhz;
    int soc_temp_mc;
    int vdd_in_power_mw;
    int h2d_fallback_transfers;
} of_uma_watermark_t;

typedef struct {
    int opcode;
    const char* op_name;
    uint64_t calls;
    uint64_t total_ns;
    uint64_t max_ns;
} of_op_profile_stat_t;

static inline int of_uma_classify_pressure(const of_uma_watermark_t* wm, uint64_t budget_bytes) {
    if (!wm) return OF_UMA_PRESSURE_NOMINAL;
    uint64_t used = wm->runtime_active_resident_bytes + wm->device_alloc_current_bytes;
    uint64_t cap = budget_bytes;
    if (cap == 0) {
        if (wm->sys_mem_total_bytes == 0) return OF_UMA_PRESSURE_NOMINAL;
        cap = wm->sys_mem_total_bytes;
        uint64_t sys_used = (wm->sys_mem_total_bytes > wm->sys_mem_available_bytes)
            ? (wm->sys_mem_total_bytes - wm->sys_mem_available_bytes)
            : wm->proc_rss_bytes;
        if (sys_used > used) used = sys_used;
    }
    if (cap == 0) return OF_UMA_PRESSURE_NOMINAL;
    double ratio = (double)used / (double)cap;
    if (ratio >= 0.95) return OF_UMA_PRESSURE_CRITICAL;
    if (ratio >= 0.85) return OF_UMA_PRESSURE_HIGH;
    if (ratio >= 0.70) return OF_UMA_PRESSURE_ELEVATED;
    return OF_UMA_PRESSURE_NOMINAL;
}

static inline void of_runtime_uma_reset_peak(of_runtime_t* rt) {
    if (rt && rt->api.uma_reset_peak) rt->api.uma_reset_peak();
}

static inline of_status_t of_runtime_uma_sample_watermark(const of_runtime_t* rt, of_uma_watermark_t* out_wm) {
    if (!rt || !out_wm) return OF_ERR_INVALID_ARG;
    memset(out_wm, 0, sizeof(*out_wm));
    if (!rt->api.uma_sample_watermark) return OF_ERR_UNSUPPORTED;
    uint64_t u[16] = {0};
    int iv[10] = {0};
    rt->api.uma_sample_watermark(u, iv);
    out_wm->sys_mem_total_bytes = u[0];
    out_wm->sys_mem_available_bytes = u[1];
    out_wm->sys_page_cache_bytes = u[2];
    out_wm->sys_cma_free_bytes = u[3];
    out_wm->proc_rss_bytes = u[4];
    out_wm->proc_hwm_bytes = u[5];
    out_wm->proc_rss_anon_bytes = u[6];
    out_wm->proc_rss_file_bytes = u[7];
    out_wm->runtime_active_resident_bytes = u[8];
    out_wm->runtime_peak_resident_bytes = u[9];
    out_wm->runtime_parked_mmap_bytes = u[10];
    out_wm->device_alloc_current_bytes = u[11];
    out_wm->device_alloc_peak_bytes = u[12];
    out_wm->uma_mapped_current_bytes = u[13];
    out_wm->uma_mapped_peak_bytes = u[14];
    out_wm->uma_zero_copy_hits = u[15];
    out_wm->is_tegra_orin = iv[0];
    out_wm->is_integrated_uma = iv[1];
    out_wm->l4t_major = iv[2];
    out_wm->l4t_rev_x10 = iv[3];
    out_wm->active_sessions = iv[4];
    out_wm->hibernated_sessions = iv[5];
    out_wm->gpu_freq_mhz = iv[6];
    out_wm->soc_temp_mc = iv[7];
    out_wm->vdd_in_power_mw = iv[8];
    out_wm->h2d_fallback_transfers = iv[9];
    return OF_OK;
}

static inline of_status_t of_runtime_profiler_set_enabled(of_runtime_t* rt, int enable) {
    if (!rt) return OF_ERR_INVALID_ARG;
    if (!rt->api.profiler_set_enabled) return OF_ERR_UNSUPPORTED;
    rt->api.profiler_set_enabled(enable);
    return OF_OK;
}

static inline int of_runtime_profiler_is_enabled(const of_runtime_t* rt) {
    return (rt && rt->api.profiler_is_enabled) ? rt->api.profiler_is_enabled() : 0;
}

static inline void of_runtime_profiler_reset(of_runtime_t* rt) {
    if (rt && rt->api.profiler_reset) rt->api.profiler_reset();
}

static inline const char* of_runtime_opcode_name(const of_runtime_t* rt, int opcode) {
    return (rt && rt->api.opcode_name) ? rt->api.opcode_name(opcode) : "UnknownOp";
}

static inline int of_runtime_profiler_collect(
    const of_runtime_t* rt, of_op_profile_stat_t* out_entries, int max_entries
) {
    if (!rt || !out_entries || max_entries <= 0 || !rt->api.profiler_get_op_stats) return 0;
    int cap = max_entries < OTPLAN_MAX_PROFILE_OPCODES ? max_entries : OTPLAN_MAX_PROFILE_OPCODES;
    uint64_t calls[OTPLAN_MAX_PROFILE_OPCODES] = {0};
    uint64_t tot_ns[OTPLAN_MAX_PROFILE_OPCODES] = {0};
    uint64_t max_ns[OTPLAN_MAX_PROFILE_OPCODES] = {0};
    int n = rt->api.profiler_get_op_stats(calls, tot_ns, max_ns, cap);
    for (int i = 0; i < n; ++i) {
        out_entries[i].opcode = i;
        out_entries[i].op_name = of_runtime_opcode_name(rt, i);
        out_entries[i].calls = calls[i];
        out_entries[i].total_ns = tot_ns[i];
        out_entries[i].max_ns = max_ns[i];
    }
    return n;
}

#ifdef __cplusplus
}
#endif

#endif
