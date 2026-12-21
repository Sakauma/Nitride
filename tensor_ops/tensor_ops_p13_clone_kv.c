#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "internal/otplan_ctx.h"
#include "internal/otplan_dyn_shape.h"

static void* p13_alloc64(size_t nbytes) {
    size_t sz = (nbytes > 0) ? ((nbytes + 63U) & ~(size_t)63U) : 64U;
    void* ptr = NULL;
    if (posix_memalign(&ptr, 64, sz) != 0) ptr = malloc(sz);
    if (ptr) memset(ptr, 0, sz);
    return ptr;
}

const char* orinflow_version_string(void) { return "1.0.0"; }
int orinflow_abi_version(void) { return 13; }
int otplan_workspace_clone_holds_weights(void) { return 1; }

void* otplan_clone_workspace(const void* base_handle) {
    const OTPlanContext* b = (const OTPlanContext*)base_handle;
    if (!b) return NULL;
    if (b->is_hibernated && !otplan_wake((void*)base_handle, 1)) return NULL;
    OTPlanContext* c = (OTPlanContext*)calloc(1, sizeof(OTPlanContext));
    if (!c) return NULL;
    c->num_slots = b->num_slots;
    c->num_steps = b->num_steps;
    c->num_inputs = b->num_inputs;
    c->num_outputs = b->num_outputs;
    c->num_arena_buffers = b->num_arena_buffers;
    c->num_state_bindings = b->num_state_bindings;
    c->total_arena_bytes = b->total_arena_bytes;
    c->unpooled_bytes = b->unpooled_bytes;
    c->const_blob_bytes = b->const_blob_bytes;
    c->const_blob = b->const_blob;
    c->owns_const_blob = 0;
    c->is_mmapped = b->is_mmapped;
    c->mmap_base = b->mmap_base;
    c->mmap_size = b->mmap_size;
    c->shared_weights = otplan_sw_retain(b->shared_weights);
    c->active_lora = b->active_lora;
    c->lora_scale_mult = b->lora_scale_mult;

    c->inputs = (OTPlanIOTensorDesc*)calloc(b->num_inputs ? b->num_inputs : 1, sizeof(OTPlanIOTensorDesc));
    c->outputs = (OTPlanIOTensorDesc*)calloc(b->num_outputs ? b->num_outputs : 1, sizeof(OTPlanIOTensorDesc));
    c->input_slots = (int*)calloc(b->num_inputs ? b->num_inputs : 1, sizeof(int));
    c->output_slots = (int*)calloc(b->num_outputs ? b->num_outputs : 1, sizeof(int));
    c->shapes_pool = (int*)calloc((size_t)b->num_slots * 8U, sizeof(int));
    c->init_shapes = (int*)calloc((size_t)b->num_slots * 8U, sizeof(int));
    c->init_ndims = (int*)calloc(b->num_slots, sizeof(int));
    c->init_sizes = (size_t*)calloc(b->num_slots, sizeof(size_t));
    c->slot_caps = (size_t*)calloc(b->num_slots, sizeof(size_t));
    c->slot_kinds = (uint8_t*)calloc(b->num_slots, sizeof(uint8_t));
    c->slot_arena_ids = (int*)calloc(b->num_slots, sizeof(int));
    c->slots = (Tensor*)calloc(b->num_slots, sizeof(Tensor));
    c->steps = (GraphExecStep*)calloc(b->num_steps ? b->num_steps : 1, sizeof(GraphExecStep));
    c->arena_ptrs = (uint8_t**)calloc(b->num_arena_buffers ? b->num_arena_buffers : 1, sizeof(uint8_t*));
    c->arena_caps = (size_t*)calloc(b->num_arena_buffers ? b->num_arena_buffers : 1, sizeof(size_t));
    if (b->num_state_bindings > 0) c->states = (OTPlanStateBinding*)calloc(b->num_state_bindings, sizeof(OTPlanStateBinding));
    if (!c->inputs || !c->outputs || !c->input_slots || !c->output_slots || !c->shapes_pool ||
        !c->init_shapes || !c->init_ndims || !c->init_sizes || !c->slot_caps || !c->slot_kinds || !c->slot_arena_ids ||
        !c->slots || !c->steps || !c->arena_ptrs || !c->arena_caps || (b->num_state_bindings > 0 && !c->states)) {
        otplan_destroy(c);
        return NULL;
    }

    if (b->num_inputs > 0) {
        memcpy(c->inputs, b->inputs, (size_t)b->num_inputs * sizeof(OTPlanIOTensorDesc));
        memcpy(c->input_slots, b->input_slots, (size_t)b->num_inputs * sizeof(int));
    }
    if (b->num_outputs > 0) {
        memcpy(c->outputs, b->outputs, (size_t)b->num_outputs * sizeof(OTPlanIOTensorDesc));
        memcpy(c->output_slots, b->output_slots, (size_t)b->num_outputs * sizeof(int));
    }
    memcpy(c->init_shapes, b->init_shapes, (size_t)b->num_slots * 8U * sizeof(int));
    memcpy(c->shapes_pool, b->init_shapes, (size_t)b->num_slots * 8U * sizeof(int));
    memcpy(c->init_ndims, b->init_ndims, (size_t)b->num_slots * sizeof(int));
    memcpy(c->init_sizes, b->init_sizes, (size_t)b->num_slots * sizeof(size_t));
    memcpy(c->slot_caps, b->slot_caps, (size_t)b->num_slots * sizeof(size_t));
    memcpy(c->slot_kinds, b->slot_kinds, (size_t)b->num_slots * sizeof(uint8_t));
    if (b->slot_arena_ids) memcpy(c->slot_arena_ids, b->slot_arena_ids, (size_t)b->num_slots * sizeof(int));
    if (b->num_steps > 0) memcpy(c->steps, b->steps, (size_t)b->num_steps * sizeof(GraphExecStep));

    for (uint32_t a = 0; a < b->num_arena_buffers; ++a) {
        c->arena_caps[a] = b->arena_caps[a] > 16U ? b->arena_caps[a] : 16U;
        c->arena_ptrs[a] = (uint8_t*)p13_alloc64(c->arena_caps[a]);
        if (!c->arena_ptrs[a]) { otplan_destroy(c); return NULL; }
    }
    for (uint32_t s = 0; s < b->num_slots; ++s) {
        c->slots[s].ndim = c->init_ndims[s];
        c->slots[s].shape = (c->init_ndims[s] > 0) ? (c->shapes_pool + (size_t)s * 8U) : NULL;
        c->slots[s].size = c->init_sizes[s];
        c->slots[s].dtype = b->slots[s].dtype;
        if (c->slot_kinds[s] == OTPLAN_STORAGE_CONSTANT_BLOB) {
            c->slots[s].data = (b->slots[s].data == &b->dummy_word) ? (void*)&c->dummy_word : b->slots[s].data;
        } else if (c->slot_kinds[s] == OTPLAN_STORAGE_ARENA_POOL) {
            int found_a = -1;
            for (uint32_t a = 0; a < b->num_arena_buffers; ++a) {
                if (b->slots[s].data == b->arena_ptrs[a]) { found_a = (int)a; break; }
            }
            c->slots[s].data = (found_a >= 0) ? (void*)c->arena_ptrs[found_a] : (void*)&c->dummy_word;
        } else {
            c->slots[s].data = &c->dummy_word;
        }
    }
    for (uint32_t i = 0; i < b->num_state_bindings; ++i) {
        c->states[i] = b->states[i];
        c->states[i].in_place_alias = 0;
        c->states[i].buf = (uint8_t*)p13_alloc64(b->states[i].cap_bytes);
        if (!c->states[i].buf) { otplan_destroy(c); return NULL; }
        int ps = c->states[i].past_slot;
        c->slots[ps].data = c->states[i].buf;
        if (c->states[i].kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ && c->slots[ps].ndim == 4) {
            c->slots[ps].shape[2] = 0;
            c->slots[ps].size = 0;
        }
    }
    otplan_setup_inplace_kv_aliases(c);
    otplan_prof_track_session(c);
    return c;
}

int otplan_export_kv_range(const void* handle, int start_token, int num_tokens, void* out_buf, size_t buf_cap) {
    const OTPlanContext* ctx = (const OTPlanContext*)handle;
    if (!ctx || start_token < 0 || num_tokens <= 0 || start_token + num_tokens > ctx->cur_state_seq || !out_buf) return 0;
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
        size_t start_b = (size_t)start_token * tok_b;
        size_t copy_b = (size_t)num_tokens * tok_b;
        int bh_total = B * kvh;
        for (int bh = 0; bh < bh_total; ++bh) {
            memcpy(dst + off, sb->buf + (size_t)bh * head_stride_b + start_b, copy_b);
            off += copy_b;
        }
    }
    return (off == needed) ? 1 : 0;
}

int otplan_import_kv_range(void* handle, int dst_start_token, int num_tokens, int new_total_seq, const void* in_buf, size_t buf_size) {
    OTPlanContext* ctx = (OTPlanContext*)handle;
    if (!ctx || dst_start_token < 0 || num_tokens < 0 || new_total_seq < dst_start_token + num_tokens) return 0;
    if (num_tokens == 0) return otplan_set_state_seq_len(handle, new_total_seq);
    if (!in_buf) return 0;
    size_t per_tok = otplan_kv_bytes_per_token(handle);
    size_t needed = per_tok * (size_t)num_tokens;
    if (per_tok == 0 || buf_size < needed) return 0;
    for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
        const OTPlanStateBinding* sb = &ctx->states[i];
        if (sb->kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ && sb->max_seq_len > 0 && new_total_seq > sb->max_seq_len) return 0;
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
        int stride_seq = (sb->in_place_alias && sb->max_seq_len >= new_total_seq) ? sb->max_seq_len : new_total_seq;
        size_t head_stride_b = (size_t)stride_seq * tok_b;
        size_t start_b = (size_t)dst_start_token * tok_b;
        size_t copy_b = (size_t)num_tokens * tok_b;
        int bh_total = B * kvh;
        for (int bh = 0; bh < bh_total; ++bh) {
            memcpy(sb->buf + (size_t)bh * head_stride_b + start_b, src + off, copy_b);
            off += copy_b;
        }
        ctx->slots[ps].shape[0] = B;
        ctx->slots[ps].shape[1] = kvh;
        ctx->slots[ps].shape[2] = new_total_seq;
        ctx->slots[ps].shape[3] = dim;
        ctx->slots[ps].size = (size_t)B * (size_t)kvh * (size_t)new_total_seq * (size_t)dim;
    }
    ctx->cur_state_seq = new_total_seq;
    ctx->shapes_dirty = 1;
    return (off == needed) ? 1 : 0;
}

static OTLoraContext* otlora_parse_internal(const void* data, size_t size, int zero_copy) {
    if (!data || size < sizeof(OTLoraFileHeader)) return NULL;
    const uint8_t* base = (const uint8_t*)data;
    OTLoraFileHeader hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, OTLORA_MAGIC, 8) != 0 || hdr.version != OTLORA_VERSION) return NULL;
    if (hdr.num_entries > 65536U) return NULL;
    size_t tbl_b = (size_t)hdr.num_entries * sizeof(OTLoraEntryDesc);
    size_t blob_off = ((sizeof(OTLoraFileHeader) + tbl_b) + 63U) & ~(size_t)63U;
    if (blob_off > size || size - blob_off < (size_t)hdr.blob_bytes) return NULL;

    OTLoraContext* lc = (OTLoraContext*)calloc(1, sizeof(OTLoraContext));
    if (!lc) return NULL;
    lc->num_entries = hdr.num_entries;
    lc->default_rank = hdr.default_rank;
    lc->default_alpha = hdr.default_alpha;
    lc->blob_bytes = (size_t)hdr.blob_bytes;
    lc->entries = (OTLoraEntryDesc*)calloc(hdr.num_entries ? hdr.num_entries : 1, sizeof(OTLoraEntryDesc));
    if (!lc->entries) { free(lc); return NULL; }
    if (tbl_b > 0) memcpy(lc->entries, base + sizeof(OTLoraFileHeader), tbl_b);
    for (uint32_t i = 0; i < hdr.num_entries; ++i) {
        const OTLoraEntryDesc* e = &lc->entries[i];
        size_t eb = (e->dtype == DTYPE_FLOAT16) ? 2U : 4U;
        if (e->k_dim <= 0 || e->n_dim <= 0 || e->rank <= 0) { free(lc->entries); free(lc); return NULL; }
        size_t ab = (size_t)e->k_dim * (size_t)e->rank * eb;
        size_t bb = (size_t)e->rank * (size_t)e->n_dim * eb;
        if (e->a_offset + ab > lc->blob_bytes || e->b_offset + bb > lc->blob_bytes) { free(lc->entries); free(lc); return NULL; }
    }
    if (zero_copy) {
        lc->blob = base + blob_off;
        lc->owns_blob = 0;
    } else if (lc->blob_bytes > 0) {
        lc->owned_blob = (uint8_t*)p13_alloc64(lc->blob_bytes);
        if (!lc->owned_blob) { free(lc->entries); free(lc); return NULL; }
        memcpy(lc->owned_blob, base + blob_off, lc->blob_bytes);
        lc->blob = lc->owned_blob;
        lc->owns_blob = 1;
    }
    return lc;
}

void* otlora_load_buffer(const void* data, size_t size) { return otlora_parse_internal(data, size, 0); }

void* otlora_load_file(const char* path) {
    if (!path) return NULL;
    int fd = open(path, O_RDONLY);
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0 && st.st_size >= (off_t)sizeof(OTLoraFileHeader)) {
            size_t msz = (size_t)st.st_size;
            void* mptr = mmap(NULL, msz, PROT_READ, MAP_PRIVATE, fd, 0);
            close(fd);
            if (mptr != MAP_FAILED) {
                OTLoraContext* lc = otlora_parse_internal(mptr, msz, 1);
                if (!lc) { munmap(mptr, msz); return NULL; }
                lc->mmap_base = mptr;
                lc->mmap_size = msz;
                lc->is_mmapped = 1;
                return lc;
            }
        } else {
            close(fd);
        }
    }
    return NULL;
}

void otlora_destroy(void* lora_handle) {
    OTLoraContext* lc = (OTLoraContext*)lora_handle;
    if (!lc) return;
    if (lc->owns_blob && lc->owned_blob) free(lc->owned_blob);
    if (lc->is_mmapped && lc->mmap_base && lc->mmap_size > 0) munmap(lc->mmap_base, lc->mmap_size);
    free(lc->entries);
    free(lc);
}

int otlora_num_entries(const void* lora_handle) {
    return lora_handle ? (int)((const OTLoraContext*)lora_handle)->num_entries : 0;
}

int otplan_attach_lora(void* plan_handle, const void* lora_handle, float scale_mult) {
    OTPlanContext* ctx = (OTPlanContext*)plan_handle;
    if (!ctx || !lora_handle) return 0;
    ctx->active_lora = (const OTLoraContext*)lora_handle;
    ctx->lora_scale_mult = scale_mult;
    return 1;
}

int otplan_detach_lora(void* plan_handle) {
    OTPlanContext* ctx = (OTPlanContext*)plan_handle;
    if (!ctx) return 0;
    ctx->active_lora = NULL;
    ctx->lora_scale_mult = 1.0f;
    return 1;
}

int otplan_active_lora_entries(const void* plan_handle) {
    const OTPlanContext* ctx = (const OTPlanContext*)plan_handle;
    return (ctx && ctx->active_lora) ? (int)ctx->active_lora->num_entries : 0;
}
