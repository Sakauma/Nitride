#ifndef TENSOR_OPS_INTERNAL_OTLORA_FORMAT_H
#define TENSOR_OPS_INTERNAL_OTLORA_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#define OTLORA_MAGIC "OTLORA01"
#define OTLORA_VERSION 1U

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t num_entries;
    uint32_t default_rank;
    float default_alpha;
    uint64_t blob_bytes;
    uint8_t reserved[32];
} OTLoraFileHeader;

typedef struct {
    int32_t step_index;
    int32_t occurrence_index;
    int32_t k_dim;
    int32_t n_dim;
    int32_t rank;
    int32_t dtype;
    float scale;
    uint32_t flags;
    uint64_t a_offset;
    uint64_t b_offset;
    uint64_t reserved_u64[2];
} OTLoraEntryDesc;

typedef struct {
    uint32_t num_entries;
    uint32_t default_rank;
    float default_alpha;
    size_t blob_bytes;
    int is_mmapped;
    int owns_blob;
    void* mmap_base;
    size_t mmap_size;
    OTLoraEntryDesc* entries;
    const uint8_t* blob;
    uint8_t* owned_blob;
} OTLoraContext;

#endif
