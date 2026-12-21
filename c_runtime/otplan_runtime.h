#ifndef ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_RUNTIME_H
#define ONNX_TRANSLATOR_C_RUNTIME_OTPLAN_RUNTIME_H

#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    void* dl_handle;
    int is_cuda;
    void* (*load_file)(const char* path);
    void* (*load_buffer)(const void* data, size_t size);
    void (*destroy)(void* handle);
    int (*num_inputs)(const void* handle);
    int (*num_outputs)(const void* handle);
    int (*num_steps)(const void* handle);
    size_t (*arena_bytes)(const void* handle);
    size_t (*unpooled_bytes)(const void* handle);
    const char* (*input_name)(const void* handle, int index);
    const char* (*output_name)(const void* handle, int index);
    int (*input_meta)(const void* handle, int index, int* out_dtype, int* out_ndim, int* out_shape, size_t* out_nbytes);
    int (*output_meta)(const void* handle, int index, int* out_dtype, int* out_ndim, int* out_shape, size_t* out_nbytes);
    int (*execute)(void* handle, const void* const* input_buffers, void* const* output_buffers);
    int (*is_mmapped)(const void* handle);
    int (*reset_state)(void* handle);
    int (*state_seq_len)(const void* handle);
    int (*uma_session_pool_active)(const void* handle);
    int (*uma_ro_fallback_used)(const void* handle);
    int (*kv_inplace_active)(const void* handle);
    int (*set_state_seq_len)(void* handle, int new_seq_len);
    int (*evict_kv_window)(void* handle, int sink_tokens, int keep_recent);
    int (*cuda_graph_captured)(const void* handle);
    int (*cuda_graph_launches)(const void* handle);
    int (*step_decode_sample)(
        void* handle, const int64_t* input_tokens, int batch_size,
        const int64_t* history_ids, int history_len, int top_k,
        float temperature, float top_p, float min_p,
        float repetition_penalty, float presence_penalty, float frequency_penalty,
        const float* rng_uniform, int64_t* out_next_tokens
    );
    int (*step_decode_sample_masked)(
        void* handle, const int64_t* input_tokens, int batch_size,
        const int64_t* history_ids, int history_len,
        const uint32_t* allowed_bitmask, int bitmask_words, int top_k,
        float temperature, float top_p, float min_p,
        float repetition_penalty, float presence_penalty, float frequency_penalty,
        const float* rng_uniform, int64_t* out_next_tokens
    );
    void (*set_trt_shim_path)(const char* shim_so_path, const char* plugin_so_path);
    size_t (*kv_bytes_per_token)(const void* handle);
    int (*export_kv_prefix)(const void* handle, int num_tokens, void* out_buf, size_t buf_cap);
    int (*import_kv_prefix)(void* handle, int num_tokens, const void* in_buf, size_t buf_size);
    const char* (*version_string)(void);
    int (*abi_version)(void);
    void* (*clone_workspace)(const void* base_handle);
    int (*export_kv_range)(const void* handle, int start_token, int num_tokens, void* out_buf, size_t buf_cap);
    int (*import_kv_range)(void* handle, int dst_start_token, int num_tokens, int new_total_seq, const void* in_buf, size_t buf_size);
    void* (*lora_load_file)(const char* path);
    void* (*lora_load_buffer)(const void* data, size_t size);
    void (*lora_destroy)(void* lora_handle);
    int (*lora_num_entries)(const void* lora_handle);
    int (*attach_lora)(void* plan_handle, const void* lora_handle, float scale_mult);
    int (*detach_lora)(void* plan_handle);
    int (*active_lora_entries)(const void* plan_handle);
    int (*hibernate)(void* plan_handle);
    int (*wake)(void* plan_handle, int prefetch_weights);
    int (*is_hibernated)(const void* plan_handle);
    size_t (*footprint_bytes)(const void* plan_handle);
    size_t (*active_resident_bytes)(const void* plan_handle);
    size_t (*recurrent_state_bytes)(const void* plan_handle);
    int (*export_recurrent_state)(const void* plan_handle, void* out_buf, size_t buf_cap);
    int (*import_recurrent_state)(void* plan_handle, const void* in_buf, size_t buf_size);
    void (*gdn_wy_reset_stats)(void);
    void (*gdn_wy_get_stats)(uint64_t* out_counters10, int* out_last_params2);
    void (*gdn_wy_set_default_policy)(int default_tc_mode, int default_chunk_size, int min_wy_seq_len);
    void (*nsa_reset_stats)(void);
    void (*nsa_get_stats)(uint64_t* out_counters12, int* out_last_params4);
    void (*nsa_set_default_policy)(int default_tc_mode, int default_block_size, int default_top_k, int default_window_tokens);
    void (*nsa_int4_reset_stats)(void);
    void (*nsa_int4_get_stats)(uint64_t* out_counters8, int* out_last_params4);
    void (*vision_tc_reset_stats)(void);
    void (*vision_tc_set_default_policy)(int default_tc_mode, int enable_patch_tc);
    void (*vision_tc_get_stats)(uint64_t* out_counters12, int* out_last_params4);
    void (*uma_reset_peak)(void);
    void (*uma_sample_watermark)(uint64_t* out_u64_16, int* out_i32_10);
    void (*profiler_set_enabled)(int enable);
    int (*profiler_is_enabled)(void);
    void (*profiler_reset)(void);
    int (*profiler_get_op_stats)(uint64_t* out_calls, uint64_t* out_total_ns, uint64_t* out_max_ns, int max_opcodes);
    const char* (*opcode_name)(int opcode);
    int (*execute_dynamic)(
        void* handle,
        const void* const* input_buffers,
        const int* input_ndims,
        const int* const* input_shapes,
        void* const* output_buffers,
        int* output_ndims,
        int* const* output_shapes,
        size_t* output_nbytes
    );
    int (*workspace_clone_holds_weights)(void);
} OTPlanBackend;

static inline int otplan_backend_open(OTPlanBackend* api, const char* so_path) {
    if (!api || !so_path) return 0;
    memset(api, 0, sizeof(*api));
#ifdef RTLD_NODELETE
    int dl_flags = RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE;
#else
    int dl_flags = RTLD_NOW | RTLD_LOCAL;
#endif
    void* h = dlopen(so_path, dl_flags);
    if (!h) return 0;
    api->dl_handle = h;
    api->is_cuda = (dlsym(h, "cuda_backend_is_available") != NULL) ? 1 : 0;

    *(void**)(&api->load_file) = dlsym(h, "otplan_load_file");
    *(void**)(&api->load_buffer) = dlsym(h, "otplan_load_buffer");
    *(void**)(&api->destroy) = dlsym(h, "otplan_destroy");
    *(void**)(&api->num_inputs) = dlsym(h, "otplan_num_inputs");
    *(void**)(&api->num_outputs) = dlsym(h, "otplan_num_outputs");
    *(void**)(&api->num_steps) = dlsym(h, "otplan_num_steps");
    *(void**)(&api->arena_bytes) = dlsym(h, "otplan_arena_bytes");
    *(void**)(&api->unpooled_bytes) = dlsym(h, "otplan_unpooled_bytes");
    *(void**)(&api->input_name) = dlsym(h, "otplan_input_name");
    *(void**)(&api->output_name) = dlsym(h, "otplan_output_name");
    *(void**)(&api->input_meta) = dlsym(h, "otplan_input_meta");
    *(void**)(&api->output_meta) = dlsym(h, "otplan_output_meta");
    *(void**)(&api->execute) = dlsym(h, "otplan_execute");
    *(void**)(&api->is_mmapped) = dlsym(h, "otplan_is_mmapped");
    *(void**)(&api->reset_state) = dlsym(h, "otplan_reset_state");
    *(void**)(&api->state_seq_len) = dlsym(h, "otplan_state_seq_len");
    *(void**)(&api->execute_dynamic) = dlsym(h, "otplan_execute_dynamic");
    *(void**)(&api->uma_session_pool_active) = dlsym(h, "otplan_uma_session_pool_active");
    *(void**)(&api->uma_ro_fallback_used) = dlsym(h, "otplan_uma_ro_fallback_used");
    *(void**)(&api->kv_inplace_active) = dlsym(h, "otplan_kv_inplace_active");
    *(void**)(&api->set_state_seq_len) = dlsym(h, "otplan_set_state_seq_len");
    *(void**)(&api->evict_kv_window) = dlsym(h, "otplan_evict_kv_window");
    *(void**)(&api->cuda_graph_captured) = dlsym(h, "otplan_cuda_graph_captured");
    *(void**)(&api->cuda_graph_launches) = dlsym(h, "otplan_cuda_graph_launches");
    *(void**)(&api->step_decode_sample) = dlsym(h, "otplan_step_decode_sample");
    *(void**)(&api->step_decode_sample_masked) = dlsym(h, "otplan_step_decode_sample_masked");
    *(void**)(&api->set_trt_shim_path) = dlsym(h, "otplan_set_trt_shim_path");
    *(void**)(&api->kv_bytes_per_token) = dlsym(h, "otplan_kv_bytes_per_token");
    *(void**)(&api->export_kv_prefix) = dlsym(h, "otplan_export_kv_prefix");
    *(void**)(&api->import_kv_prefix) = dlsym(h, "otplan_import_kv_prefix");
    *(void**)(&api->version_string) = dlsym(h, "orinflow_version_string");
    *(void**)(&api->abi_version) = dlsym(h, "orinflow_abi_version");
    *(void**)(&api->clone_workspace) = dlsym(h, "otplan_clone_workspace");
    *(void**)(&api->workspace_clone_holds_weights) = dlsym(h, "otplan_workspace_clone_holds_weights");
    *(void**)(&api->export_kv_range) = dlsym(h, "otplan_export_kv_range");
    *(void**)(&api->import_kv_range) = dlsym(h, "otplan_import_kv_range");
    *(void**)(&api->lora_load_file) = dlsym(h, "otlora_load_file");
    *(void**)(&api->lora_load_buffer) = dlsym(h, "otlora_load_buffer");
    *(void**)(&api->lora_destroy) = dlsym(h, "otlora_destroy");
    *(void**)(&api->lora_num_entries) = dlsym(h, "otlora_num_entries");
    *(void**)(&api->attach_lora) = dlsym(h, "otplan_attach_lora");
    *(void**)(&api->detach_lora) = dlsym(h, "otplan_detach_lora");
    *(void**)(&api->active_lora_entries) = dlsym(h, "otplan_active_lora_entries");
    *(void**)(&api->hibernate) = dlsym(h, "otplan_hibernate");
    *(void**)(&api->wake) = dlsym(h, "otplan_wake");
    *(void**)(&api->is_hibernated) = dlsym(h, "otplan_is_hibernated");
    *(void**)(&api->footprint_bytes) = dlsym(h, "otplan_footprint_bytes");
    *(void**)(&api->active_resident_bytes) = dlsym(h, "otplan_active_resident_bytes");
    *(void**)(&api->recurrent_state_bytes) = dlsym(h, "otplan_recurrent_state_bytes");
    *(void**)(&api->export_recurrent_state) = dlsym(h, "otplan_export_recurrent_state");
    *(void**)(&api->import_recurrent_state) = dlsym(h, "otplan_import_recurrent_state");
    *(void**)(&api->gdn_wy_reset_stats) = dlsym(h, "cuda_gdn_wy_reset_stats");
    *(void**)(&api->gdn_wy_get_stats) = dlsym(h, "cuda_gdn_wy_get_stats");
    *(void**)(&api->gdn_wy_set_default_policy) = dlsym(h, "cuda_gdn_wy_set_default_policy");
    *(void**)(&api->nsa_reset_stats) = dlsym(h, "cuda_nsa_reset_stats");
    *(void**)(&api->nsa_get_stats) = dlsym(h, "cuda_nsa_get_stats");
    *(void**)(&api->nsa_set_default_policy) = dlsym(h, "cuda_nsa_set_default_policy");
    *(void**)(&api->nsa_int4_reset_stats) = dlsym(h, "cuda_nsa_int4_reset_stats");
    *(void**)(&api->nsa_int4_get_stats) = dlsym(h, "cuda_nsa_int4_get_stats");
    *(void**)(&api->vision_tc_reset_stats) = dlsym(h, "cuda_vision_tc_reset_stats");
    *(void**)(&api->vision_tc_set_default_policy) = dlsym(h, "cuda_vision_tc_set_default_policy");
    *(void**)(&api->vision_tc_get_stats) = dlsym(h, "cuda_vision_tc_get_stats");
    *(void**)(&api->uma_reset_peak) = dlsym(h, "otplan_uma_reset_peak");
    *(void**)(&api->uma_sample_watermark) = dlsym(h, "otplan_uma_sample_watermark");
    *(void**)(&api->profiler_set_enabled) = dlsym(h, "otplan_profiler_set_enabled");
    *(void**)(&api->profiler_is_enabled) = dlsym(h, "otplan_profiler_is_enabled");
    *(void**)(&api->profiler_reset) = dlsym(h, "otplan_profiler_reset");
    *(void**)(&api->profiler_get_op_stats) = dlsym(h, "otplan_profiler_get_op_stats");
    *(void**)(&api->opcode_name) = dlsym(h, "otplan_opcode_name");

    if (!api->load_file || !api->load_buffer || !api->destroy || !api->num_inputs ||
        !api->num_outputs || !api->num_steps || !api->arena_bytes || !api->unpooled_bytes ||
        !api->input_name || !api->output_name || !api->input_meta || !api->output_meta || !api->execute) {
        dlclose(h);
        memset(api, 0, sizeof(*api));
        return 0;
    }
    return 1;
}

static inline void otplan_backend_close(OTPlanBackend* api) {
    if (!api) return;
    if (api->dl_handle) dlclose(api->dl_handle);
    memset(api, 0, sizeof(*api));
}


size_t otplan_kv_bytes_per_token(const void* handle);
int otplan_export_kv_prefix(const void* handle, int num_tokens, void* out_buf, size_t buf_cap);
int otplan_import_kv_prefix(void* handle, int num_tokens, const void* in_buf, size_t buf_size);

#ifdef __cplusplus
}
#endif

#endif
