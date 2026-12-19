#ifndef TENSOR_OPS_INTERNAL_OT_TRT_C_SHIM_H
#define TENSOR_OPS_INTERNAL_OT_TRT_C_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* (*ot_trt_create_fn)(const void* engine_bytes, size_t engine_size, const char* plugin_so_path);
typedef int (*ot_trt_execute_fn)(
    void* session,
    int num_inputs,
    const void* const* inputs,
    const int* in_ndims,
    const int* const* in_shapes,
    const int* in_dtypes,
    int num_outputs,
    void* const* outputs,
    const int* out_ndims,
    const int* const* out_shapes,
    const int* out_dtypes
);
typedef int (*ot_trt_execute_stream_fn)(
    void* session,
    int num_inputs,
    const void* const* inputs,
    const int* in_ndims,
    const int* const* in_shapes,
    const int* in_dtypes,
    int num_outputs,
    void* const* outputs,
    const int* out_ndims,
    const int* const* out_shapes,
    const int* out_dtypes,
    void* cuda_stream,
    int sync_stream
);
typedef void (*ot_trt_destroy_fn)(void* session);

#ifdef __cplusplus
}
#endif

#endif
