#define _DEFAULT_SOURCE
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include "internal/otplan_ctx.h"

static void* p17_alloc64(size_t nbytes) {
    size_t sz = (nbytes > 0) ? ((nbytes + 63U) & ~(size_t)63U) : 64U;
    void* ptr = NULL;
    if (posix_memalign(&ptr, 64, sz) != 0) ptr = malloc(sz);
    if (ptr) memset(ptr, 0, sz);
    return ptr;
}

size_t otplan_footprint_bytes(const void* handle) {
    const OTPlanContext* ctx = (const OTPlanContext*)handle;
    if (!ctx) return 0;
    size_t total = ctx->is_mmapped ? ctx->mmap_size : ctx->const_blob_bytes;
    for (uint32_t a = 0; a < ctx->num_arena_buffers; ++a) {
        total += ctx->arena_caps ? ctx->arena_caps[a] : 0;
    }
    for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
        total += ctx->states ? ctx->states[i].cap_bytes : 0;
    }
    return total;
}

size_t otplan_active_resident_bytes(const void* handle) {
    const OTPlanContext* ctx = (const OTPlanContext*)handle;
    if (!ctx || ctx->is_hibernated) return 0;
    return otplan_footprint_bytes(handle);
}

int otplan_is_hibernated(const void* handle) {
    const OTPlanContext* ctx = (const OTPlanContext*)handle;
    return ctx ? ctx->is_hibernated : 0;
}

int otplan_hibernate(void* handle) {
    OTPlanContext* ctx = (OTPlanContext*)handle;
    if (!ctx) return 0;
    if (ctx->is_hibernated) return 1;

    if (ctx->arena_ptrs) {
        for (uint32_t a = 0; a < ctx->num_arena_buffers; ++a) {
            free(ctx->arena_ptrs[a]);
            ctx->arena_ptrs[a] = NULL;
        }
    }
    if (ctx->states) {
        for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
            free(ctx->states[i].buf);
            ctx->states[i].buf = NULL;
            ctx->states[i].in_place_alias = 0;
            int ps = ctx->states[i].past_slot;
            int ns = ctx->states[i].present_slot;
            if (ps >= 0 && (uint32_t)ps < ctx->num_slots) ctx->slots[ps].data = &ctx->dummy_word;
            if (ns >= 0 && (uint32_t)ns < ctx->num_slots && ctx->slot_kinds[ns] == OTPLAN_STORAGE_ARENA_POOL) {
                ctx->slots[ns].data = &ctx->dummy_word;
            }
        }
    }
    for (uint32_t s = 0; s < ctx->num_slots; ++s) {
        if (ctx->slot_kinds[s] == OTPLAN_STORAGE_ARENA_POOL) {
            ctx->slots[s].data = &ctx->dummy_word;
        }
    }
    ctx->cur_state_seq = 0;
    ctx->kv_inplace_active = 0;
    ctx->shapes_dirty = 0;

    if (ctx->is_mmapped && ctx->mmap_base && ctx->mmap_size > 0) {
#if defined(MADV_DONTNEED)
        (void)madvise(ctx->mmap_base, ctx->mmap_size, MADV_DONTNEED);
#elif defined(POSIX_MADV_DONTNEED)
        (void)posix_madvise(ctx->mmap_base, ctx->mmap_size, POSIX_MADV_DONTNEED);
#endif
    }
    ctx->is_hibernated = 1;
    return 1;
}

int otplan_wake(void* handle, int prefetch_weights) {
    OTPlanContext* ctx = (OTPlanContext*)handle;
    if (!ctx) return 0;
    if (!ctx->is_hibernated) return 1;

    if (prefetch_weights && ctx->is_mmapped && ctx->mmap_base && ctx->mmap_size > 0) {
#if defined(MADV_WILLNEED)
        (void)madvise(ctx->mmap_base, ctx->mmap_size, MADV_WILLNEED);
#elif defined(POSIX_MADV_WILLNEED)
        (void)posix_madvise(ctx->mmap_base, ctx->mmap_size, POSIX_MADV_WILLNEED);
#endif
    }

    for (uint32_t a = 0; a < ctx->num_arena_buffers; ++a) {
        size_t cap = (ctx->arena_caps && ctx->arena_caps[a] > 16U) ? ctx->arena_caps[a] : 16U;
        ctx->arena_ptrs[a] = (uint8_t*)p17_alloc64(cap);
        if (!ctx->arena_ptrs[a]) return 0;
    }

    for (uint32_t s = 0; s < ctx->num_slots; ++s) {
        int nd = ctx->init_ndims ? ctx->init_ndims[s] : 0;
        ctx->slots[s].ndim = nd;
        ctx->slots[s].size = ctx->init_sizes ? ctx->init_sizes[s] : 0;
        if (ctx->slots[s].shape && ctx->init_shapes) {
            for (int d = 0; d < nd && d < 8; ++d) {
                ctx->slots[s].shape[d] = ctx->init_shapes[(size_t)s * 8U + (size_t)d];
            }
        }
        if (ctx->slot_kinds[s] == OTPLAN_STORAGE_ARENA_POOL) {
            int aid = ctx->slot_arena_ids ? ctx->slot_arena_ids[s] : -1;
            if (aid >= 0 && (uint32_t)aid < ctx->num_arena_buffers && ctx->slot_caps[s] > 0) {
                ctx->slots[s].data = ctx->arena_ptrs[aid];
            } else {
                ctx->slots[s].data = &ctx->dummy_word;
            }
        }
    }

    for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) {
        OTPlanStateBinding* sb = &ctx->states[i];
        size_t cap_b = sb->cap_bytes > 64U ? sb->cap_bytes : 64U;
        sb->buf = (uint8_t*)p17_alloc64(cap_b);
        if (!sb->buf) return 0;
        sb->in_place_alias = 0;
        int ps = sb->past_slot;
        ctx->slots[ps].data = sb->buf;
        int nd = ctx->init_ndims[ps];
        ctx->slots[ps].ndim = nd;
        for (int d = 0; d < nd; ++d) ctx->slots[ps].shape[d] = ctx->init_shapes[(size_t)ps * 8U + (size_t)d];
        if (sb->kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ && nd == 4) {
            ctx->slots[ps].shape[2] = 0;
            ctx->slots[ps].size = 0;
        } else {
            ctx->slots[ps].size = ctx->init_sizes[ps];
        }
    }
    ctx->cur_state_seq = 0;
    ctx->shapes_dirty = 0;
    otplan_setup_inplace_kv_aliases(ctx);
    ctx->is_hibernated = 0;
    otplan_prof_refresh_session_peak();
    return 1;
}
