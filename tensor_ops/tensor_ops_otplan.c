#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "internal/otplan_ctx.h"
#include "internal/otplan_exec_helpers.h"

static void* otplan_aligned_alloc64(size_t nbytes) {
    size_t sz = (nbytes > 0) ? ((nbytes + 63U) & ~(size_t)63U) : 64U;
    void* ptr = NULL;
    if (posix_memalign(&ptr, 64, sz) != 0) ptr = malloc(sz);
    if (ptr) memset(ptr, 0, sz);
    return ptr;
}

void otplan_destroy(void* handle) {
    if (!handle) return;
    OTPlanContext* ctx = (OTPlanContext*)handle;
    otplan_prof_untrack_session(ctx);
    if (ctx->arena_ptrs) {
        for (uint32_t i = 0; i < ctx->num_arena_buffers; ++i) free(ctx->arena_ptrs[i]);
        free(ctx->arena_ptrs);
    }
    if (ctx->states) {
        for (uint32_t i = 0; i < ctx->num_state_bindings; ++i) free(ctx->states[i].buf);
        free(ctx->states);
    }
    otplan_sw_release(ctx->shared_weights);
    free(ctx->arena_caps); free(ctx->steps); free(ctx->slots);
    free(ctx->slot_arena_ids); free(ctx->slot_kinds); free(ctx->slot_caps);
    free(ctx->init_sizes); free(ctx->init_ndims); free(ctx->init_shapes);
    free(ctx->shapes_pool); free(ctx->output_slots); free(ctx->input_slots);
    free(ctx->outputs); free(ctx->inputs); free(ctx);
}

static OTPlanContext* otplan_parse_internal(const void* data, size_t size, int zero_copy_mmap) {
    if (!data || size < sizeof(OTPlanFileHeader)) return NULL;
    const uint8_t* base = (const uint8_t*)data;
    OTPlanFileHeader hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, OTPLAN_MAGIC, 8) != 0 || hdr.version != OTPLAN_VERSION) return NULL;
    if (hdr.num_slots == 0 || hdr.num_slots > 1048576U || hdr.num_steps > 1048576U) return NULL;
    if (hdr.num_inputs > 4096U || hdr.num_outputs > 4096U || hdr.num_arena_buffers > 65536U) return NULL;

    size_t off = sizeof(OTPlanFileHeader);
    size_t in_bytes = (size_t)hdr.num_inputs * sizeof(OTPlanIOTensorDesc);
    size_t out_bytes = (size_t)hdr.num_outputs * sizeof(OTPlanIOTensorDesc);
    size_t arena_tbl_bytes = (size_t)hdr.num_arena_buffers * sizeof(uint64_t);
    size_t slot_tbl_bytes = (size_t)hdr.num_slots * sizeof(OTPlanSlotDesc);
    size_t steps_bytes = (size_t)hdr.num_steps * sizeof(GraphExecStep);
    if (size < off + in_bytes + out_bytes + arena_tbl_bytes + slot_tbl_bytes + steps_bytes) return NULL;

    OTPlanContext* ctx = (OTPlanContext*)calloc(1, sizeof(OTPlanContext));
    if (!ctx) return NULL;
    ctx->shared_weights = otplan_sw_create((size_t)hdr.const_blob_bytes);
    if (!ctx->shared_weights) { free(ctx); return NULL; }
    ctx->num_slots = hdr.num_slots;
    ctx->num_steps = hdr.num_steps;
    ctx->num_inputs = hdr.num_inputs;
    ctx->num_outputs = hdr.num_outputs;
    ctx->num_arena_buffers = hdr.num_arena_buffers;
    ctx->total_arena_bytes = (size_t)hdr.total_arena_bytes;
    ctx->unpooled_bytes = (size_t)hdr.unpooled_intermediate_bytes;
    ctx->const_blob_bytes = (size_t)hdr.const_blob_bytes;

    ctx->inputs = (OTPlanIOTensorDesc*)calloc(hdr.num_inputs ? hdr.num_inputs : 1, sizeof(OTPlanIOTensorDesc));
    ctx->outputs = (OTPlanIOTensorDesc*)calloc(hdr.num_outputs ? hdr.num_outputs : 1, sizeof(OTPlanIOTensorDesc));
    ctx->input_slots = (int*)calloc(hdr.num_inputs ? hdr.num_inputs : 1, sizeof(int));
    ctx->output_slots = (int*)calloc(hdr.num_outputs ? hdr.num_outputs : 1, sizeof(int));
    ctx->shapes_pool = (int*)calloc((size_t)hdr.num_slots * 8U, sizeof(int));
    ctx->init_shapes = (int*)calloc((size_t)hdr.num_slots * 8U, sizeof(int));
    ctx->init_ndims = (int*)calloc(hdr.num_slots, sizeof(int));
    ctx->init_sizes = (size_t*)calloc(hdr.num_slots, sizeof(size_t));
    ctx->slot_caps = (size_t*)calloc(hdr.num_slots, sizeof(size_t));
    ctx->slot_kinds = (uint8_t*)calloc(hdr.num_slots, sizeof(uint8_t));
    ctx->slot_arena_ids = (int*)calloc(hdr.num_slots, sizeof(int));
    ctx->slots = (Tensor*)calloc(hdr.num_slots, sizeof(Tensor));
    ctx->steps = (GraphExecStep*)calloc(hdr.num_steps ? hdr.num_steps : 1, sizeof(GraphExecStep));
    ctx->arena_ptrs = (uint8_t**)calloc(hdr.num_arena_buffers ? hdr.num_arena_buffers : 1, sizeof(uint8_t*));
    ctx->arena_caps = (size_t*)calloc(hdr.num_arena_buffers ? hdr.num_arena_buffers : 1, sizeof(size_t));

    if (!ctx->inputs || !ctx->outputs || !ctx->input_slots || !ctx->output_slots ||
        !ctx->shapes_pool || !ctx->init_shapes || !ctx->init_ndims || !ctx->init_sizes ||
        !ctx->slot_caps || !ctx->slot_kinds || !ctx->slot_arena_ids || !ctx->slots || !ctx->steps || !ctx->arena_ptrs || !ctx->arena_caps) {
        otplan_destroy(ctx);
        return NULL;
    }

    if (in_bytes > 0) memcpy(ctx->inputs, base + off, in_bytes);
    off += in_bytes;
    if (out_bytes > 0) memcpy(ctx->outputs, base + off, out_bytes);
    off += out_bytes;

    for (uint32_t i = 0; i < hdr.num_inputs; ++i) {
        ctx->inputs[i].name[63] = '\0';
        if (ctx->inputs[i].slot_index < 0 || (uint32_t)ctx->inputs[i].slot_index >= hdr.num_slots) { otplan_destroy(ctx); return NULL; }
        ctx->input_slots[i] = ctx->inputs[i].slot_index;
    }
    for (uint32_t i = 0; i < hdr.num_outputs; ++i) {
        ctx->outputs[i].name[63] = '\0';
        if (ctx->outputs[i].slot_index < 0 || (uint32_t)ctx->outputs[i].slot_index >= hdr.num_slots) { otplan_destroy(ctx); return NULL; }
        ctx->output_slots[i] = ctx->outputs[i].slot_index;
    }

    for (uint32_t a = 0; a < hdr.num_arena_buffers; ++a) {
        uint64_t cap = 0;
        memcpy(&cap, base + off + (size_t)a * sizeof(uint64_t), sizeof(uint64_t));
        ctx->arena_caps[a] = (size_t)(cap > 16U ? cap : 16U);
        ctx->arena_ptrs[a] = (uint8_t*)otplan_aligned_alloc64(ctx->arena_caps[a]);
        if (!ctx->arena_ptrs[a]) { otplan_destroy(ctx); return NULL; }
    }
    off += arena_tbl_bytes;

    const uint8_t* slot_tbl_ptr = base + off;
    off += slot_tbl_bytes;

    if (steps_bytes > 0) memcpy(ctx->steps, base + off, steps_bytes);
    off += steps_bytes;

    size_t aligned_off = (off + 63U) & ~(size_t)63U;
    if (hdr.const_blob_bytes > 0) {
        if (aligned_off > size || size - aligned_off < (size_t)hdr.const_blob_bytes) { otplan_destroy(ctx); return NULL; }
        if (zero_copy_mmap && (((uintptr_t)(base + aligned_off)) % 16U == 0U)) {
            ctx->const_blob = (uint8_t*)(uintptr_t)(base + aligned_off);
            ctx->shared_weights->const_blob = ctx->const_blob;
            ctx->shared_weights->owns_const_blob = 0;
        } else {
            ctx->const_blob = (uint8_t*)otplan_aligned_alloc64((size_t)hdr.const_blob_bytes);
            if (!ctx->const_blob) { otplan_destroy(ctx); return NULL; }
            memcpy(ctx->const_blob, base + aligned_off, (size_t)hdr.const_blob_bytes);
            ctx->shared_weights->const_blob = ctx->const_blob;
            ctx->shared_weights->owns_const_blob = 1;
        }
    }

    uint32_t state_cnt = 0;
    for (uint32_t s = 0; s < hdr.num_slots; ++s) {
        OTPlanSlotDesc sd;
        memcpy(&sd, slot_tbl_ptr + (size_t)s * sizeof(OTPlanSlotDesc), sizeof(OTPlanSlotDesc));
        if (sd.storage_kind == OTPLAN_STORAGE_PERSISTENT_STATE ||
            sd.storage_kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ ||
            sd.storage_kind == OTPLAN_STORAGE_AUTO_POS_IDS || sd.storage_kind == OTPLAN_STORAGE_PERSISTENT_PAGED_KV) {
            state_cnt++;
        }
    }
    if (state_cnt > 0) {
        ctx->states = (OTPlanStateBinding*)calloc(state_cnt, sizeof(OTPlanStateBinding));
        if (!ctx->states) { otplan_destroy(ctx); return NULL; }
        ctx->num_state_bindings = state_cnt;
    }

    uint32_t st_cursor = 0;
    for (uint32_t s = 0; s < hdr.num_slots; ++s) {
        OTPlanSlotDesc sd;
        memcpy(&sd, slot_tbl_ptr + (size_t)s * sizeof(OTPlanSlotDesc), sizeof(OTPlanSlotDesc));
        if (sd.ndim < 0 || sd.ndim > 8) { otplan_destroy(ctx); return NULL; }
        int* shp_dst = ctx->shapes_pool + (size_t)s * 8U;
        int* init_dst = ctx->init_shapes + (size_t)s * 8U;
        for (int d = 0; d < sd.ndim; ++d) { shp_dst[d] = sd.shape[d]; init_dst[d] = sd.shape[d]; }
        ctx->init_ndims[s] = sd.ndim;
        ctx->init_sizes[s] = (size_t)sd.elem_count;
        ctx->slot_caps[s] = (size_t)sd.nbytes;
        ctx->slots[s].shape = (sd.ndim > 0) ? shp_dst : NULL;
        ctx->slots[s].ndim = sd.ndim;
        ctx->slots[s].size = (size_t)sd.elem_count;
        ctx->slots[s].dtype = (DataType)sd.dtype;
        ctx->slot_kinds[s] = (uint8_t)sd.storage_kind;
        ctx->slot_arena_ids[s] = sd.arena_id;

        if (sd.storage_kind == OTPLAN_STORAGE_CONSTANT_BLOB) {
            if (sd.nbytes == 0) ctx->slots[s].data = &ctx->dummy_word;
            else {
                if (!ctx->const_blob || sd.const_offset + sd.nbytes > hdr.const_blob_bytes) { otplan_destroy(ctx); return NULL; }
                ctx->slots[s].data = ctx->const_blob + (size_t)sd.const_offset;
            }
        } else if (sd.storage_kind == OTPLAN_STORAGE_ARENA_POOL) {
            if (sd.nbytes == 0) ctx->slots[s].data = &ctx->dummy_word;
            else {
                if (sd.arena_id < 0 || (uint32_t)sd.arena_id >= hdr.num_arena_buffers) { otplan_destroy(ctx); return NULL; }
                ctx->slots[s].data = ctx->arena_ptrs[sd.arena_id];
            }
        } else if (sd.storage_kind == OTPLAN_STORAGE_PERSISTENT_STATE ||
                   sd.storage_kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ ||
                   sd.storage_kind == OTPLAN_STORAGE_AUTO_POS_IDS || sd.storage_kind == OTPLAN_STORAGE_PERSISTENT_PAGED_KV) {
            size_t cap_b = (size_t)(sd.nbytes > 64U ? sd.nbytes : 64U);
            uint8_t* sbuf = (uint8_t*)otplan_aligned_alloc64(cap_b);
            if (!sbuf) { otplan_destroy(ctx); return NULL; }
            ctx->states[st_cursor].past_slot = (int)s;
            ctx->states[st_cursor].present_slot = (int)(uint32_t)(sd.const_offset & 0xFFFFFFFFULL);
            ctx->states[st_cursor].kind = sd.storage_kind;
            ctx->states[st_cursor].max_seq_len = (int)(uint32_t)(sd.const_offset >> 32);
            ctx->states[st_cursor].cap_bytes = cap_b;
            ctx->states[st_cursor].buf = sbuf;
            ctx->slots[s].data = sbuf;
            if (sd.storage_kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ && sd.ndim == 4) {
                shp_dst[2] = 0;
                ctx->slots[s].size = 0;
            }
            st_cursor++;
        } else {
            ctx->slots[s].data = &ctx->dummy_word;
        }
    }
    otplan_setup_inplace_kv_aliases(ctx);
    return ctx;
}

void* otplan_load_buffer(const void* data, size_t size) {
    OTPlanContext* ctx = otplan_parse_internal(data, size, 0);
    if (ctx) otplan_prof_track_session(ctx);
    return ctx;
}

void* otplan_load_file(const char* path) {
    if (!path) return NULL;
    int fd = open(path, O_RDONLY);
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0 && st.st_size >= (off_t)sizeof(OTPlanFileHeader)) {
            size_t msz = (size_t)st.st_size;
            void* mptr = mmap(NULL, msz, PROT_READ, MAP_PRIVATE, fd, 0);
            close(fd);
            if (mptr != MAP_FAILED) {
                OTPlanContext* ctx = otplan_parse_internal(mptr, msz, 1);
                if (!ctx) {
                    munmap(mptr, msz);
                    return NULL;
                }
                otplan_sw_attach_mmap(ctx->shared_weights, mptr, msz);
                ctx->mmap_base = mptr;
                ctx->mmap_size = msz;
                ctx->is_mmapped = 1;
                otplan_prof_track_session(ctx);
                return ctx;
            }
        } else {
            close(fd);
        }
    }
    FILE* fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long fsz = ftell(fp);
    if (fsz <= 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    uint8_t* buf = (uint8_t*)malloc((size_t)fsz);
    if (!buf) { fclose(fp); return NULL; }
    size_t nr = fread(buf, 1, (size_t)fsz, fp);
    fclose(fp);
    if (nr != (size_t)fsz) { free(buf); return NULL; }
    void* h = otplan_load_buffer(buf, (size_t)fsz);
    free(buf);
    return h;
}

int otplan_num_inputs(const void* h) { return h ? (int)((const OTPlanContext*)h)->num_inputs : 0; }
int otplan_num_outputs(const void* h) { return h ? (int)((const OTPlanContext*)h)->num_outputs : 0; }
int otplan_num_steps(const void* h) { return h ? (int)((const OTPlanContext*)h)->num_steps : 0; }
size_t otplan_arena_bytes(const void* h) { return h ? ((const OTPlanContext*)h)->total_arena_bytes : 0; }
size_t otplan_unpooled_bytes(const void* h) { return h ? ((const OTPlanContext*)h)->unpooled_bytes : 0; }

const char* otplan_input_name(const void* h, int idx) {
    const OTPlanContext* c = (const OTPlanContext*)h;
    return (!c || idx < 0 || (uint32_t)idx >= c->num_inputs) ? NULL : c->inputs[idx].name;
}

const char* otplan_output_name(const void* h, int idx) {
    const OTPlanContext* c = (const OTPlanContext*)h;
    return (!c || idx < 0 || (uint32_t)idx >= c->num_outputs) ? NULL : c->outputs[idx].name;
}

static int otplan_fill_meta(const OTPlanIOTensorDesc* d, int* dt, int* nd, int* shp, size_t* nb) {
    if (dt) *dt = d->dtype;
    if (nd) *nd = d->ndim;
    if (shp) { for (int k = 0; k < d->ndim && k < 8; ++k) shp[k] = d->shape[k]; }
    if (nb) *nb = (size_t)d->nbytes;
    return 1;
}

int otplan_input_meta(const void* h, int idx, int* dt, int* nd, int* shp, size_t* nb) {
    const OTPlanContext* c = (const OTPlanContext*)h;
    return (!c || idx < 0 || (uint32_t)idx >= c->num_inputs) ? 0 : otplan_fill_meta(&c->inputs[idx], dt, nd, shp, nb);
}

int otplan_output_meta(const void* h, int idx, int* dt, int* nd, int* shp, size_t* nb) {
    const OTPlanContext* c = (const OTPlanContext*)h;
    return (!c || idx < 0 || (uint32_t)idx >= c->num_outputs) ? 0 : otplan_fill_meta(&c->outputs[idx], dt, nd, shp, nb);
}

static int otplan_probe_static_state_capacity(
    const OTPlanContext* ctx,
    const void* const* input_buffers
) {
    uint32_t num_states = ctx->num_state_bindings;
    if (num_states == 0) return 1;
    OTPlanProbeStateDesc stack_descs[32];
    OTPlanProbeStateDesc* descs = stack_descs;
    if (num_states > 32) {
        descs = (OTPlanProbeStateDesc*)malloc((size_t)num_states * sizeof(OTPlanProbeStateDesc));
        if (!descs) return 0;
    }
    for (uint32_t i = 0; i < num_states; ++i) {
        descs[i].past_slot = ctx->states[i].past_slot;
        descs[i].present_slot = ctx->states[i].present_slot;
        descs[i].kind = ctx->states[i].kind;
        descs[i].max_seq_len = ctx->states[i].max_seq_len;
        descs[i].cap_bytes = ctx->states[i].cap_bytes;
    }
    int ok = otplan_probe_dynamic_shapes_readonly(
        ctx->num_slots, ctx->num_steps, ctx->num_inputs, ctx->num_outputs,
        ctx->slots, ctx->shapes_pool,
        ctx->init_ndims, ctx->init_sizes, ctx->init_shapes,
        ctx->slot_kinds, ctx->slot_caps,
        ctx->steps, ctx->input_slots, ctx->output_slots,
        num_states, descs, ctx->is_hibernated, ctx->cur_state_seq,
        input_buffers, NULL, NULL,
        NULL, NULL, NULL, NULL, NULL
    );
    if (descs != stack_descs) free(descs);
    return ok;
}

int otplan_execute(void* handle, const void* const* input_buffers, void* const* output_buffers) {
    OTPlanContext* ctx = (OTPlanContext*)handle;
    if (!ctx) return 0;
    if (!otplan_validate_static_io_buffers(ctx->num_inputs, ctx->inputs, input_buffers, ctx->num_outputs, ctx->outputs, output_buffers)) return 0;
    if (!otplan_probe_static_state_capacity(ctx, input_buffers)) return 0;
    if (ctx->is_hibernated && !otplan_wake(ctx, 1)) return 0;

    for (uint32_t i = 0; i < ctx->num_inputs; ++i) {
        int s = ctx->input_slots[i];
        ctx->slots[s].data = (ctx->inputs[i].nbytes > 0) ? (void*)input_buffers[i] : (void*)&ctx->dummy_word;
    }
    if (!otplan_prepare_step_states(ctx, 1)) return 0;
    return otplan_cpu_run_outputs_and_commit(ctx, output_buffers, 1, NULL, NULL, NULL);
}
