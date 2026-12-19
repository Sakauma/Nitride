#ifndef TENSOR_OPS_INTERNAL_OTPLAN_FORMAT_H
#define TENSOR_OPS_INTERNAL_OTPLAN_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#define OTPLAN_MAGIC "OTPLAN02"
#define OTPLAN_VERSION 2U

#define OTPLAN_STORAGE_EXTERNAL_IO 0
#define OTPLAN_STORAGE_CONSTANT_BLOB 1
#define OTPLAN_STORAGE_ARENA_POOL 2
#define OTPLAN_STORAGE_DUMMY_EMPTY 3
#define OTPLAN_STORAGE_PERSISTENT_STATE 4
#define OTPLAN_STORAGE_PERSISTENT_KV_SEQ 5
#define OTPLAN_STORAGE_AUTO_POS_IDS 6
#define OTPLAN_STORAGE_KV_INPLACE_VIEW 7
#define OTPLAN_STORAGE_PERSISTENT_PAGED_KV 8

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t num_slots;
    uint32_t num_steps;
    uint32_t num_inputs;
    uint32_t num_outputs;
    uint32_t num_arena_buffers;
    uint32_t reserved0;
    uint64_t const_blob_bytes;
    uint64_t total_arena_bytes;
    uint64_t unpooled_intermediate_bytes;
} OTPlanFileHeader;

typedef struct {
    char name[64];
    int32_t slot_index;
    int32_t dtype;
    int32_t ndim;
    int32_t shape[8];
    int32_t reserved0;
    uint64_t nbytes;
} OTPlanIOTensorDesc;

typedef struct {
    int32_t dtype;
    int32_t ndim;
    int32_t shape[8];
    uint64_t elem_count;
    uint64_t nbytes;
    int32_t storage_kind;
    int32_t arena_id;
    uint64_t const_offset;
} OTPlanSlotDesc;

#endif
