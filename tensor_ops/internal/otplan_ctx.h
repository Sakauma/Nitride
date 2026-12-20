#ifndef TENSOR_OPS_INTERNAL_OTPLAN_CTX_H
#define TENSOR_OPS_INTERNAL_OTPLAN_CTX_H

#include "../tensor_ops_internal.h"
#include "otplan_format.h"
#include "otlora_format.h"
#include "otplan_shared_weights.h"

typedef struct {
    int past_slot;
    int present_slot;
    int kind;
    int max_seq_len;
    int in_place_alias;
    size_t cap_bytes;
    uint8_t* buf;
} OTPlanStateBinding;

typedef struct {
    uint32_t num_slots;
    uint32_t num_steps;
    uint32_t num_inputs;
    uint32_t num_outputs;
    uint32_t num_arena_buffers;
    uint32_t num_state_bindings;
    size_t total_arena_bytes;
    size_t unpooled_bytes;
    size_t const_blob_bytes;
    int is_mmapped;
    int owns_const_blob;
    int kv_inplace_active;
    int is_hibernated;
    void* mmap_base;
    size_t mmap_size;
    int cur_state_seq;
    int shapes_dirty;
    OTPlanIOTensorDesc* inputs;
    OTPlanIOTensorDesc* outputs;
    int* input_slots;
    int* output_slots;
    int* shapes_pool;
    int* init_shapes;
    int* init_ndims;
    size_t* init_sizes;
    size_t* slot_caps;
    uint8_t* slot_kinds;
    int* slot_arena_ids;
    Tensor* slots;
    GraphExecStep* steps;
    uint8_t** arena_ptrs;
    size_t* arena_caps;
    OTPlanStateBinding* states;
    uint8_t* const_blob;
    OTPlanSharedWeights* shared_weights;
    const OTLoraContext* active_lora;
    float lora_scale_mult;
    uint64_t dummy_word;
} OTPlanContext;

void otplan_setup_inplace_kv_aliases(OTPlanContext* ctx);
int otplan_prepare_step_states(OTPlanContext* ctx, int is_static_exec);
void otplan_commit_step_states(OTPlanContext* ctx);
int otplan_run_graph_with_hooks(OTPlanContext* ctx);
void otplan_prof_track_session(const OTPlanContext* ctx);
void otplan_prof_untrack_session(const OTPlanContext* ctx);
void otplan_prof_refresh_session_peak(void);
uint64_t otplan_prof_now_ns(void);
void otplan_prof_record_op(int opcode, uint64_t dur_ns);

#endif
