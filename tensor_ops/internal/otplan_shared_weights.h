#ifndef TENSOR_OPS_INTERNAL_OTPLAN_SHARED_WEIGHTS_H
#define TENSOR_OPS_INTERNAL_OTPLAN_SHARED_WEIGHTS_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/mman.h>

typedef struct OTPlanSharedWeights {
    int32_t refcount;
    uint8_t* const_blob;
    size_t const_blob_bytes;
    int owns_const_blob;
    void* mmap_base;
    size_t mmap_size;
    int is_mmapped;
} OTPlanSharedWeights;

#ifdef OTPLAN_SW_ON_RELEASE_HOOK
extern void otplan_sw_on_release_hook(const OTPlanSharedWeights* sw);
#endif

static inline OTPlanSharedWeights* otplan_sw_create(size_t const_blob_bytes) {
    OTPlanSharedWeights* sw = (OTPlanSharedWeights*)calloc(1, sizeof(OTPlanSharedWeights));
    if (!sw) return NULL;
    __atomic_store_n(&sw->refcount, 1, __ATOMIC_RELEASE);
    sw->const_blob_bytes = const_blob_bytes;
    return sw;
}

static inline OTPlanSharedWeights* otplan_sw_retain(OTPlanSharedWeights* sw) {
    if (!sw) return NULL;
    __atomic_fetch_add(&sw->refcount, 1, __ATOMIC_RELAXED);
    return sw;
}

static inline void otplan_sw_attach_mmap(OTPlanSharedWeights* sw, void* mmap_base, size_t mmap_size) {
    if (!sw) return;
    sw->mmap_base = mmap_base;
    sw->mmap_size = mmap_size;
    sw->is_mmapped = (mmap_base && mmap_size > 0) ? 1 : 0;
}

static inline void otplan_sw_release(OTPlanSharedWeights* sw) {
    if (!sw) return;
    if (__atomic_fetch_sub(&sw->refcount, 1, __ATOMIC_ACQ_REL) != 1) return;
#ifdef OTPLAN_SW_ON_RELEASE_HOOK
    otplan_sw_on_release_hook(sw);
#endif
    if (sw->owns_const_blob && sw->const_blob) free(sw->const_blob);
    if (sw->is_mmapped && sw->mmap_base && sw->mmap_size > 0) {
        munmap(sw->mmap_base, sw->mmap_size);
    }
    free(sw);
}

#endif
