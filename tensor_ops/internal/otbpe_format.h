#ifndef TENSOR_OPS_INTERNAL_OTBPE_FORMAT_H
#define TENSOR_OPS_INTERNAL_OTBPE_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#define OTBPE_MAGIC "OTBPE01"
#define OTBPE_VERSION 1U
#define OTBPE_TOKEN_FLAG_SPECIAL 1U

#define OTBPE_PRETOK_SHIFT 1U
#define OTBPE_PRETOK_MASK 7U
#define OTBPE_PRETOK_WHITESPACE 0U
#define OTBPE_PRETOK_QWEN2 1U
#define OTBPE_PRETOK_LLAMA3 2U
#define OTBPE_PRETOK_GPT2 3U

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t vocab_size;
    uint32_t num_merges;
    int32_t bos_id;
    int32_t eos_id;
    int32_t unk_id;
    int32_t pad_id;
    uint64_t string_pool_bytes;
    uint64_t reserved0;
} OTBPEFileHeader;

typedef struct {
    uint32_t str_offset;
    uint16_t str_len;
    uint16_t token_flags;
    int32_t byte_val;
    int32_t reserved0;
} OTBPETokenEntry;

typedef struct {
    int32_t left_id;
    int32_t right_id;
    int32_t merged_id;
    int32_t rank;
} OTBPEMergeEntry;

#endif
