#ifndef TENSOR_OPS_INTERNAL_OTPLAN_EXEC_HELPERS_H
#define TENSOR_OPS_INTERNAL_OTPLAN_EXEC_HELPERS_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "otplan_dyn_shape.h"

typedef struct {
    int past_slot;
    int kind;
    size_t cap_bytes;
} OTPlanProbeStateDesc;

typedef struct {
    int ndim;
    int shape[8];
    int dtype;
    size_t nbytes;
} OTPlanProbedOutSpec;

static inline int otplan_ptr_ranges_overlap(const void* a, size_t na, const void* b, size_t nb) {
    if (!a || !b || na == 0 || nb == 0) return 0;
    uintptr_t a0 = (uintptr_t)a;
    uintptr_t b0 = (uintptr_t)b;
    uintptr_t a1 = (a0 <= UINTPTR_MAX - na) ? (a0 + na) : UINTPTR_MAX;
    uintptr_t b1 = (b0 <= UINTPTR_MAX - nb) ? (b0 + nb) : UINTPTR_MAX;
    return (a0 < b1 && b0 < a1) ? 1 : 0;
}

static inline int otplan_validate_io_buffers(
    uint32_t num_inputs,
    const void* const* input_buffers,
    const size_t* input_nbytes,
    uint32_t num_outputs,
    void* const* output_buffers,
    const size_t* output_nbytes
) {
    if (num_inputs > 0 && (!input_buffers || !input_nbytes)) return 0;
    if (num_outputs > 0 && (!output_buffers || !output_nbytes)) return 0;
    for (uint32_t i = 0; i < num_inputs; ++i) {
        if (input_nbytes[i] > 0 && !input_buffers[i]) return 0;
    }
    for (uint32_t o = 0; o < num_outputs; ++o) {
        if (output_nbytes[o] > 0 && !output_buffers[o]) return 0;
    }
    for (uint32_t o = 0; o < num_outputs; ++o) {
        size_t onb = output_nbytes[o];
        if (onb == 0) continue;
        for (uint32_t i = 0; i < num_inputs; ++i) {
            size_t inb = input_nbytes[i];
            if (inb == 0) continue;
            if (otplan_ptr_ranges_overlap(output_buffers[o], onb, input_buffers[i], inb)) {
                return 0;
            }
        }
        for (uint32_t o2 = o + 1; o2 < num_outputs; ++o2) {
            size_t onb2 = output_nbytes[o2];
            if (onb2 == 0) continue;
            if (otplan_ptr_ranges_overlap(output_buffers[o], onb, output_buffers[o2], onb2)) {
                return 0;
            }
        }
    }
    return 1;
}

static inline int otplan_validate_static_io_buffers(
    uint32_t num_inputs,
    const OTPlanIOTensorDesc* inputs,
    const void* const* input_buffers,
    uint32_t num_outputs,
    const OTPlanIOTensorDesc* outputs,
    void* const* output_buffers
) {
    if (num_inputs > 0 && (!inputs || !input_buffers)) return 0;
    if (num_outputs > 0 && (!outputs || !output_buffers)) return 0;
    for (uint32_t i = 0; i < num_inputs; ++i) {
        if (inputs[i].nbytes > 0 && !input_buffers[i]) return 0;
    }
    for (uint32_t o = 0; o < num_outputs; ++o) {
        if (outputs[o].nbytes > 0 && !output_buffers[o]) return 0;
    }
    for (uint32_t o = 0; o < num_outputs; ++o) {
        size_t onb = (size_t)outputs[o].nbytes;
        if (onb == 0) continue;
        for (uint32_t i = 0; i < num_inputs; ++i) {
            size_t inb = (size_t)inputs[i].nbytes;
            if (inb == 0) continue;
            if (otplan_ptr_ranges_overlap(output_buffers[o], onb, input_buffers[i], inb)) {
                return 0;
            }
        }
        for (uint32_t o2 = o + 1; o2 < num_outputs; ++o2) {
            size_t onb2 = (size_t)outputs[o2].nbytes;
            if (onb2 == 0) continue;
            if (otplan_ptr_ranges_overlap(output_buffers[o], onb, output_buffers[o2], onb2)) {
                return 0;
            }
        }
    }
    return 1;
}

static inline int otplan_probe_dynamic_shapes_readonly(
    uint32_t num_slots,
    uint32_t num_steps,
    uint32_t num_inputs,
    uint32_t num_outputs,
    const Tensor* ctx_slots,
    const int* ctx_shapes_pool,
    const int* init_ndims,
    const size_t* init_sizes,
    const int* init_shapes,
    const uint8_t* slot_kinds,
    const size_t* slot_caps,
    const GraphExecStep* steps,
    const int* input_slots,
    const int* output_slots,
    uint32_t num_states,
    const OTPlanProbeStateDesc* states,
    int is_hibernated,
    int cur_state_seq,
    const void* const* input_buffers,
    const int* input_ndims,
    const int* const* input_shapes,
    size_t* out_input_nbytes,
    int* out_output_ndims,
    int* const* out_output_shapes,
    size_t* out_output_nbytes,
    OTPlanProbedOutSpec* out_output_specs
) {
    if (num_slots == 0 || !ctx_slots || !slot_kinds || !slot_caps) return 0;
    if (num_steps > 0 && !steps) return 0;
    if (num_inputs > 0 && (!input_slots || !input_buffers)) return 0;
    if (num_outputs > 0 && !output_slots) return 0;
    if (num_states > 0 && !states) return 0;
    int use_static_inputs = (!input_ndims && !input_shapes) ? 1 : 0;
    if (!use_static_inputs && num_inputs > 0 && (!input_ndims || !input_shapes)) return 0;

    Tensor* tmp_slots = (Tensor*)calloc((size_t)num_slots, sizeof(Tensor));
    int* tmp_shapes = (int*)calloc((size_t)num_slots * 8U, sizeof(int));
    if (!tmp_slots || !tmp_shapes) {
        free(tmp_slots);
        free(tmp_shapes);
        return 0;
    }

    int eff_cur_state_seq = 0;
    if (is_hibernated) {
        for (uint32_t s = 0; s < num_slots; ++s) {
            tmp_slots[s] = ctx_slots[s];
            tmp_slots[s].data = NULL;
            int* sp = tmp_shapes + (size_t)s * 8U;
            int nd = init_ndims ? init_ndims[s] : 0;
            if (nd < 0) nd = 0;
            if (nd > 8) nd = 8;
            tmp_slots[s].ndim = nd;
            tmp_slots[s].size = init_sizes ? init_sizes[s] : 0;
            if (init_shapes) {
                for (int d = 0; d < nd; ++d) {
                    sp[d] = init_shapes[(size_t)s * 8U + (size_t)d];
                }
            }
            tmp_slots[s].shape = (ctx_slots[s].shape != NULL) ? sp : NULL;
        }
        for (uint32_t i = 0; i < num_states; ++i) {
            int ps = states[i].past_slot;
            if (ps < 0 || (uint32_t)ps >= num_slots) continue;
            int nd = init_ndims ? init_ndims[ps] : 0;
            if (nd < 0) nd = 0;
            if (nd > 8) nd = 8;
            tmp_slots[ps].ndim = nd;
            if (tmp_slots[ps].shape && init_shapes) {
                for (int d = 0; d < nd; ++d) {
                    tmp_slots[ps].shape[d] = init_shapes[(size_t)ps * 8U + (size_t)d];
                }
            }
            if (states[i].kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ && nd == 4 && tmp_slots[ps].shape) {
                tmp_slots[ps].shape[2] = 0;
                tmp_slots[ps].size = 0;
            } else {
                tmp_slots[ps].size = init_sizes ? init_sizes[ps] : 0;
            }
        }
        eff_cur_state_seq = 0;
    } else {
        for (uint32_t s = 0; s < num_slots; ++s) {
            tmp_slots[s] = ctx_slots[s];
            tmp_slots[s].data = NULL;
            int* sp = tmp_shapes + (size_t)s * 8U;
            if (ctx_shapes_pool) {
                for (int d = 0; d < 8; ++d) sp[d] = ctx_shapes_pool[(size_t)s * 8U + (size_t)d];
            } else if (ctx_slots[s].shape) {
                int nd_c = ctx_slots[s].ndim;
                if (nd_c > 8) nd_c = 8;
                for (int d = 0; d < nd_c; ++d) sp[d] = ctx_slots[s].shape[d];
            }
            tmp_slots[s].shape = (ctx_slots[s].shape != NULL) ? sp : NULL;
        }
        eff_cur_state_seq = cur_state_seq;
    }

    for (uint32_t i = 0; i < num_inputs; ++i) {
        int s = input_slots[i];
        if (s < 0 || (uint32_t)s >= num_slots) goto fail;
        int nd = use_static_inputs ? (init_ndims ? init_ndims[s] : 0) : input_ndims[i];
        if (nd < 0 || nd > 8) goto fail;
        const int* dims = use_static_inputs
            ? (init_shapes ? (init_shapes + (size_t)s * 8U) : NULL)
            : input_shapes[i];
        if (nd > 0 && (!dims || !tmp_slots[s].shape)) goto fail;
        size_t cnt = 1;
        for (int d = 0; d < nd; ++d) {
            if (dims[d] < 0) goto fail;
            if (dims[d] > 0 && cnt > SIZE_MAX / (size_t)dims[d]) goto fail;
            cnt *= (size_t)dims[d];
        }
        size_t item_b = otplan_dt_itemsize(tmp_slots[s].dtype);
        if (item_b > 0 && cnt > SIZE_MAX / item_b) goto fail;
        size_t nb = cnt * item_b;
        if (!use_static_inputs && nb > slot_caps[s]) goto fail;
        if (nb > 0 && !input_buffers[i]) goto fail;
        for (int d = 0; d < nd; ++d) tmp_slots[s].shape[d] = dims[d];
        tmp_slots[s].ndim = nd;
        tmp_slots[s].size = cnt;
        if (out_input_nbytes) out_input_nbytes[i] = nb;
    }

    if (num_states > 0) {
        int b_sz = 1, cur_seq = 1;
        if (num_inputs > 0) {
            int s0 = input_slots[0];
            if (tmp_slots[s0].ndim >= 2 && tmp_slots[s0].shape) {
                b_sz = tmp_slots[s0].shape[0];
                cur_seq = tmp_slots[s0].shape[1];
            } else if (tmp_slots[s0].ndim == 1 && tmp_slots[s0].shape) {
                cur_seq = tmp_slots[s0].shape[0];
            }
        }
        for (uint32_t i = 0; i < num_states; ++i) {
            int s = states[i].past_slot;
            if (s < 0 || (uint32_t)s >= num_slots) continue;
            int kind = states[i].kind;
            size_t cap_bytes = states[i].cap_bytes;
            if (kind == OTPLAN_STORAGE_AUTO_POS_IDS) {
                if (b_sz >= 0 && cur_seq >= 0 &&
                    (cur_seq == 0 || (size_t)b_sz <= SIZE_MAX / (size_t)cur_seq)) {
                    size_t total = (size_t)b_sz * (size_t)cur_seq;
                    if (total <= SIZE_MAX / sizeof(int64_t) &&
                        total * sizeof(int64_t) <= cap_bytes && tmp_slots[s].shape) {
                        tmp_slots[s].ndim = 2;
                        tmp_slots[s].shape[0] = b_sz;
                        tmp_slots[s].shape[1] = cur_seq;
                        tmp_slots[s].size = total;
                    }
                }
            } else if (eff_cur_state_seq == 0 && kind == OTPLAN_STORAGE_PERSISTENT_STATE) {
                if (tmp_slots[s].ndim >= 2 && tmp_slots[s].shape && tmp_slots[s].shape[0] != b_sz && b_sz >= 0) {
                    size_t rest = 1;
                    for (int d = 1; d < tmp_slots[s].ndim; ++d) rest *= (size_t)tmp_slots[s].shape[d];
                    size_t item_b = otplan_dt_itemsize(tmp_slots[s].dtype);
                    if (rest == 0 || (size_t)b_sz <= SIZE_MAX / rest) {
                        size_t tot = (size_t)b_sz * rest;
                        if (item_b == 0 || tot <= SIZE_MAX / item_b) {
                            size_t need = tot * item_b;
                            if (need <= cap_bytes) {
                                tmp_slots[s].shape[0] = b_sz;
                                tmp_slots[s].size = tot;
                            }
                        }
                    }
                }
            } else if (eff_cur_state_seq == 0 && kind == OTPLAN_STORAGE_PERSISTENT_KV_SEQ) {
                if (tmp_slots[s].ndim == 4 && tmp_slots[s].shape) {
                    tmp_slots[s].shape[0] = b_sz;
                    tmp_slots[s].shape[2] = 0;
                    tmp_slots[s].size = 0;
                }
            }
        }
    }

    if (!otplan_propagate_dynamic_shapes(
            tmp_slots, slot_kinds, slot_caps,
            (int)num_slots, steps, (int)num_steps)) {
        goto fail;
    }

    for (uint32_t o = 0; o < num_outputs; ++o) {
        int s = output_slots[o];
        if (s < 0 || (uint32_t)s >= num_slots) goto fail;
        int nd = tmp_slots[s].ndim;
        if (nd < 0 || nd > 8) goto fail;
        size_t nb = tmp_slots[s].size * otplan_dt_itemsize(tmp_slots[s].dtype);
        if (out_output_ndims) out_output_ndims[o] = nd;
        if (out_output_shapes && out_output_shapes[o]) {
            for (int d = 0; d < nd; ++d) {
                out_output_shapes[o][d] = tmp_slots[s].shape ? tmp_slots[s].shape[d] : 0;
            }
        }
        if (out_output_nbytes) out_output_nbytes[o] = nb;
        if (out_output_specs) {
            out_output_specs[o].ndim = nd;
            out_output_specs[o].dtype = (int)tmp_slots[s].dtype;
            out_output_specs[o].nbytes = nb;
            for (int d = 0; d < 8; ++d) {
                out_output_specs[o].shape[d] = (d < nd && tmp_slots[s].shape) ? tmp_slots[s].shape[d] : 0;
            }
        }
    }

    free(tmp_slots);
    free(tmp_shapes);
    return 1;

fail:
    free(tmp_slots);
    free(tmp_shapes);
    return 0;
}

/*
 * Combined pure read-only probe + pre-exec I/O buffer validation for dynamic execution.
 * Returns:
 *   0: probe or I/O validation failed (ctx untouched)
 *   2: output_buffers == NULL read-only query succeeded (caller should return 1 immediately)
 *   1: output_buffers != NULL probe & I/O validation succeeded (safe to wake & execute)
 */
static inline int otplan_probe_and_validate_dynamic(
    uint32_t num_slots,
    uint32_t num_steps,
    uint32_t num_inputs,
    uint32_t num_outputs,
    const Tensor* ctx_slots,
    const int* ctx_shapes_pool,
    const int* init_ndims,
    const size_t* init_sizes,
    const int* init_shapes,
    const uint8_t* slot_kinds,
    const size_t* slot_caps,
    const GraphExecStep* steps,
    const int* input_slots,
    const int* output_slots,
    uint32_t num_states,
    const OTPlanProbeStateDesc* states,
    int is_hibernated,
    int cur_state_seq,
    const void* const* input_buffers,
    const int* input_ndims,
    const int* const* input_shapes,
    void* const* output_buffers,
    int* output_ndims,
    int* const* output_shapes,
    size_t* output_nbytes,
    OTPlanProbedOutSpec* out_first_spec
) {
    size_t in_nb_stack[32];
    size_t out_nb_stack[32];
    OTPlanProbedOutSpec spec_stack[32];
    size_t* probed_in_nb = in_nb_stack;
    size_t* probed_out_nb = out_nb_stack;
    OTPlanProbedOutSpec* probed_specs = out_first_spec ? spec_stack : NULL;
    if (num_inputs > 32U) {
        probed_in_nb = (size_t*)malloc((size_t)num_inputs * sizeof(size_t));
    }
    if (num_outputs > 32U) {
        probed_out_nb = (size_t*)malloc((size_t)num_outputs * sizeof(size_t));
        if (out_first_spec) {
            probed_specs = (OTPlanProbedOutSpec*)malloc((size_t)num_outputs * sizeof(OTPlanProbedOutSpec));
        }
    }
    if ((num_inputs > 32U && !probed_in_nb) ||
        (num_outputs > 32U && (!probed_out_nb || (out_first_spec && !probed_specs)))) {
        if (probed_in_nb != in_nb_stack) free(probed_in_nb);
        if (probed_out_nb != out_nb_stack) free(probed_out_nb);
        if (probed_specs && probed_specs != spec_stack) free(probed_specs);
        return 0;
    }

    int probe_ok = otplan_probe_dynamic_shapes_readonly(
        num_slots, num_steps, num_inputs, num_outputs,
        ctx_slots, ctx_shapes_pool, init_ndims, init_sizes, init_shapes,
        slot_kinds, slot_caps, steps, input_slots, output_slots,
        num_states, states, is_hibernated, cur_state_seq,
        input_buffers, input_ndims, input_shapes,
        num_inputs > 0 ? probed_in_nb : NULL,
        !output_buffers ? output_ndims : NULL,
        !output_buffers ? output_shapes : NULL,
        num_outputs > 0 ? probed_out_nb : NULL,
        (num_outputs > 0 && probed_specs) ? probed_specs : NULL
    );
    if (!probe_ok) {
        if (probed_in_nb != in_nb_stack) free(probed_in_nb);
        if (probed_out_nb != out_nb_stack) free(probed_out_nb);
        if (probed_specs && probed_specs != spec_stack) free(probed_specs);
        return 0;
    }

    if (!output_buffers) {
        if (output_nbytes) {
            for (uint32_t o = 0; o < num_outputs; ++o) output_nbytes[o] = probed_out_nb[o];
        }
        if (probed_in_nb != in_nb_stack) free(probed_in_nb);
        if (probed_out_nb != out_nb_stack) free(probed_out_nb);
        if (probed_specs && probed_specs != spec_stack) free(probed_specs);
        return 2;
    }

    int io_ok = otplan_validate_io_buffers(
        num_inputs, input_buffers, num_inputs > 0 ? probed_in_nb : NULL,
        num_outputs, output_buffers, num_outputs > 0 ? probed_out_nb : NULL
    );
    if (io_ok && out_first_spec && num_outputs > 0 && probed_specs) {
        *out_first_spec = probed_specs[0];
    }
    if (probed_in_nb != in_nb_stack) free(probed_in_nb);
    if (probed_out_nb != out_nb_stack) free(probed_out_nb);
    if (probed_specs && probed_specs != spec_stack) free(probed_specs);
    return io_ok ? 1 : 0;
}

#endif
