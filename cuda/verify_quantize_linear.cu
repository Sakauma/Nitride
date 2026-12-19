#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "verify_common.cuh"
#include <math.h>

__device__ double saturate_cast_int8(double val) {
    if (val > 127.0) return 127.0;
    if (val < -128.0) return -128.0;
    return val;
}

__device__ double saturate_cast_int4(double val) {
    if (val > 7.0) return 7.0;
    if (val < -8.0) return -8.0;
    return val;
}

__device__ double saturate_cast_uint4(double val) {
    if (val > 15.0) return 15.0;
    if (val < 0.0) return 0.0;
    return val;
}

__device__ double saturate_cast_int2(double val) {
    if (val > 1.0) return 1.0;
    if (val < -2.0) return -2.0;
    return val;
}

__device__ double saturate_cast_uint2(double val) {
    if (val > 3.0) return 3.0;
    if (val < 0.0) return 0.0;
    return val;
}

__device__ double saturate_cast_uint8(double val) {
    if (val > 255.0) return 255.0;
    if (val < 0.0) return 0.0;
    return val;
}

__device__ double saturate_cast_int16(double val) {
    if (val > 32767.0) return 32767.0;
    if (val < -32768.0) return -32768.0;
    return val;
}

__device__ double saturate_cast_uint16(double val) {
    if (val > 65535.0) return 65535.0;
    if (val < 0.0) return 0.0;
    return val;
}

__device__ double quantize_float8_e4m3_value(double val, int saturate) {
    if (isnan(val)) return NAN;
    if (saturate) {
        if (val > 448.0) return 448.0;
        if (val < -448.0) return -448.0;
    } else {
        if (val > 464.0 || val < -464.0) return NAN;
    }
    return val;
}

__device__ double quantize_float8_e5m2_value(double val, int saturate) {
    if (isnan(val)) return NAN;
    if (saturate) {
        if (val > 57344.0) return 57344.0;
        if (val < -57344.0) return -57344.0;
    } else {
        if (val >= 61440.0) return INFINITY;
        if (val <= -61440.0) return -INFINITY;
    }
    return val;
}

__device__ double quantize_float8_e4m3fnuz_value(double val, int saturate) {
    if (isnan(val)) return NAN;
    if (saturate) {
        if (val > 240.0) return 240.0;
        if (val < -240.0) return -240.0;
    } else {
        if (val >= 248.0 || val <= -248.0) return NAN;
    }
    return val;
}

__device__ double quantize_float8_e5m2fnuz_value(double val, int saturate) {
    if (isnan(val)) return NAN;
    if (saturate) {
        if (val > 57344.0) return 57344.0;
        if (val < -57344.0) return -57344.0;
    } else {
        if (val >= 61440.0 || val <= -61440.0) return NAN;
    }
    return val;
}

__device__ double quantize_float4_e2m1_value(double val) {
    if (isnan(val)) return NAN;
    if (val > 6.0) return 6.0;
    if (val < -6.0) return -6.0;
    return val;
}

__device__ double quantize_float8_e8m0_value(double val) {
    if (!isfinite(val) || val <= 0.0) return NAN;
    if (val < 5.877471754111438e-39) return 5.877471754111438e-39;
    if (val > 1.7014118346046923e38) return 1.7014118346046923e38;
    return val;
}

__device__ double saturate_quantized(double val, int target_dtype_code, int saturate) {
    if (target_dtype_code == 1) return saturate_cast_int8(val);
    if (target_dtype_code == 2) return saturate_cast_uint16(val);
    if (target_dtype_code == 3) return saturate_cast_int16(val);
    if (target_dtype_code == 4) return quantize_float8_e4m3_value(val, saturate);
    if (target_dtype_code == 5) return quantize_float8_e5m2_value(val, saturate);
    if (target_dtype_code == 6) return quantize_float8_e4m3fnuz_value(val, saturate);
    if (target_dtype_code == 7) return quantize_float8_e5m2fnuz_value(val, saturate);
    if (target_dtype_code == 8) return saturate_cast_uint4(val);
    if (target_dtype_code == 9) return saturate_cast_int4(val);
    if (target_dtype_code == 10) return saturate_cast_uint2(val);
    if (target_dtype_code == 11) return saturate_cast_int2(val);
    if (target_dtype_code == 12) return quantize_float4_e2m1_value(val);
    if (target_dtype_code == 13) return quantize_float8_e8m0_value(val);
    return saturate_cast_uint8(val);
}

__device__ int target_dtype_is_float_quantized(int target_dtype_code) {
    return target_dtype_code >= 4 && target_dtype_code <= 7 || target_dtype_code == 12 || target_dtype_code == 13;
}

__device__ float materialize_quantize_division_value(float value, int division_mode) {
    if (division_mode == 2) {
        return __half2float(__float2half_rn(value));
    }
    if (division_mode == 3) {
        return __bfloat162float(__float2bfloat16_rn(value));
    }
    return value;
}

__device__ size_t qdq_param_index(
    size_t idx,
    size_t param_count,
    size_t output_count,
    int axis_dim,
    size_t axis_stride,
    const int* input_shape,
    const int* scale_shape,
    int rank,
    int axis,
    int block_size,
    int scale_rank
) {
    if (param_count <= 1) return 0;
    if (param_count == output_count) return idx;
    if (axis_dim > 0 && param_count == (size_t)axis_dim && axis_stride > 0) {
        return (idx / axis_stride) % (size_t)axis_dim;
    }
    if (block_size > 0 && input_shape && scale_shape && scale_rank == rank && axis >= 0 && axis < rank) {
        size_t scale_total = 1;
        for (int dim = 0; dim < rank; ++dim) {
            if (scale_shape[dim] <= 0) return idx % param_count;
            scale_total *= (size_t)scale_shape[dim];
        }
        if (scale_total == param_count) {
            size_t remain = idx;
            size_t scale_idx = 0;
            size_t scale_stride = 1;
            for (int dim = rank - 1; dim >= 0; --dim) {
                int input_dim = input_shape[dim] > 0 ? input_shape[dim] : 1;
                int coord = (int)(remain % (size_t)input_dim);
                remain /= (size_t)input_dim;
                int scale_coord = (dim == axis) ? (coord / block_size) : coord;
                if (scale_shape[dim] == 1) {
                    scale_coord = 0;
                } else if (scale_coord >= scale_shape[dim]) {
                    scale_coord = scale_shape[dim] - 1;
                }
                scale_idx += (size_t)scale_coord * scale_stride;
                scale_stride *= (size_t)scale_shape[dim];
            }
            return scale_idx;
        }
    }
    return idx % param_count;
}

__global__ void quantize_kernel(
    const double* x,
    const double* scale,
    const double* zp,
    double* out,
    size_t n,
    size_t scale_count,
    size_t zp_count,
    int axis_dim,
    size_t axis_stride,
    const int* input_shape,
    const int* scale_shape,
    int rank,
    int axis,
    int block_size,
    int scale_rank,
    int target_dtype_code,
    int division_mode,
    int saturate
) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        size_t scale_idx = qdq_param_index(idx, scale_count, n, axis_dim, axis_stride, input_shape, scale_shape, rank, axis, block_size, scale_rank);
        size_t zp_idx = qdq_param_index(idx, zp_count, n, axis_dim, axis_stride, input_shape, scale_shape, rank, axis, block_size, scale_rank);
        double s = scale[scale_idx];
        double z = zp[zp_idx];
        double res = z;
        int output_is_float_dtype = target_dtype_is_float_quantized(target_dtype_code);
        if (division_mode != 0) {
            float xf = materialize_quantize_division_value((float)x[idx], division_mode);
            float sf = materialize_quantize_division_value((float)s, division_mode);
            float zf = (float)z;
            if (sf != 0.0f) {
                float quotient = materialize_quantize_division_value(xf / sf, division_mode);
                float scaled = quotient + zf;
                res = output_is_float_dtype ? (double)scaled : (double)rintf(quotient) + z;
            }
        } else if (s != 0.0) {
            double scaled = x[idx] / s + z;
            res = output_is_float_dtype ? scaled : rint(x[idx] / s) + z;
        }

        out[idx] = saturate_quantized(res, target_dtype_code, saturate);
    }
}

int main(int argc, char** argv) {
    if (argc < 7) return 1;
    size_t n = atol(argv[1]);
    size_t x_bytes = n * sizeof(double);

    int target_dtype_code = 1;
    int division_mode = 1;
    int saturate = 1;
    int rank = 1;
    int axis = 0;
    size_t scale_count = n;
    size_t zp_count = n;
    int block_size = 0;
    int scale_rank = 0;
    int axis_dim = 0;
    size_t axis_stride = 1;
    int* input_shape = NULL;
    int* scale_shape = NULL;
    FILE *fp = fopen(argv[5], "rb");
    if (fp) {
        fseek(fp, 0, SEEK_END);
        long param_bytes = ftell(fp);
        rewind(fp);
        size_t param_count = (size_t)param_bytes / sizeof(int);
        int* params = (int*)malloc(param_count * sizeof(int));
        if (params && param_count > 0) {
            verify_fread_exact(params, sizeof(int), param_count, fp);
            if (param_count >= 2) {
                target_dtype_code = params[0];
                division_mode = params[1];
            }
            if (param_count >= 9 && (params[2] == 0 || params[2] == 1)) {
                saturate = params[2];
                rank = params[3];
                axis = params[4];
                scale_count = (size_t)params[5];
                zp_count = (size_t)params[6];
                block_size = params[7];
                scale_rank = params[8];
                if (rank > 0 && param_count >= (size_t)(9 + rank)) {
                    input_shape = (int*)calloc((size_t)rank, sizeof(int));
                    scale_shape = (int*)calloc((size_t)rank, sizeof(int));
                    for (int i = 0; i < rank; ++i) {
                        input_shape[i] = params[9 + i];
                    }
                    if (scale_rank == rank && param_count >= (size_t)(9 + 2 * rank)) {
                        for (int i = 0; i < rank; ++i) {
                            scale_shape[i] = params[9 + rank + i];
                        }
                    }
                }
                if (rank > 0 && axis >= 0 && axis < rank && input_shape) {
                    axis_dim = input_shape[axis];
                    axis_stride = 1;
                    for (int i = axis + 1; i < rank; ++i) {
                        axis_stride *= (size_t)input_shape[i];
                    }
                }
            } else if (param_count >= 8) {
                rank = params[2];
                axis = params[3];
                scale_count = (size_t)params[4];
                zp_count = (size_t)params[5];
                block_size = params[6];
                scale_rank = params[7];
                if (rank > 0 && param_count >= (size_t)(8 + rank)) {
                    input_shape = (int*)calloc((size_t)rank, sizeof(int));
                    scale_shape = (int*)calloc((size_t)rank, sizeof(int));
                    for (int i = 0; i < rank; ++i) {
                        input_shape[i] = params[8 + i];
                    }
                    if (scale_rank == rank && param_count >= (size_t)(8 + 2 * rank)) {
                        for (int i = 0; i < rank; ++i) {
                            scale_shape[i] = params[8 + rank + i];
                        }
                    }
                }
                if (rank > 0 && axis >= 0 && axis < rank && input_shape) {
                    axis_dim = input_shape[axis];
                    axis_stride = 1;
                    for (int i = axis + 1; i < rank; ++i) {
                        axis_stride *= (size_t)input_shape[i];
                    }
                }
            } else if (param_count >= 6) {
                rank = params[2];
                axis = params[3];
                scale_count = (size_t)params[4];
                zp_count = (size_t)params[5];
                if (rank > 0 && param_count >= (size_t)(6 + rank)) {
                    input_shape = (int*)calloc((size_t)rank, sizeof(int));
                    scale_shape = (int*)calloc((size_t)rank, sizeof(int));
                    for (int i = 0; i < rank; ++i) {
                        input_shape[i] = params[6 + i];
                    }
                    if (axis >= 0 && axis < rank) {
                        axis_dim = input_shape[axis];
                        axis_stride = 1;
                        for (int i = axis + 1; i < rank; ++i) {
                            axis_stride *= (size_t)input_shape[i];
                        }
                    }
                }
            }
            free(params);
        }
        verify_close_file(fp);
    }
    if (scale_count == 0) scale_count = 1;
    if (zp_count == 0) zp_count = 1;

    size_t scale_bytes = scale_count * sizeof(double);
    size_t zp_bytes = zp_count * sizeof(double);
    double *h_x = (double*)malloc(x_bytes);
    double *h_s = (double*)calloc(scale_count, sizeof(double));
    double *h_z = (double*)calloc(zp_count, sizeof(double));
    double *h_out = (double*)malloc(x_bytes);

    FILE *fx = fopen(argv[2], "rb"); verify_fread_exact(h_x, 1, x_bytes, fx); verify_close_file(fx);
    FILE *fs = fopen(argv[3], "rb"); verify_fread_exact(h_s, 1, scale_bytes, fs); verify_close_file(fs);
    FILE *fz = fopen(argv[4], "rb"); verify_fread_exact(h_z, 1, zp_bytes, fz); verify_close_file(fz);

    double *d_x, *d_s, *d_z, *d_out;
    int *d_input_shape = NULL, *d_scale_shape = NULL;
    CUDA_CHECK(cudaMalloc(&d_x, x_bytes));
    CUDA_CHECK(cudaMalloc(&d_s, scale_bytes));
    CUDA_CHECK(cudaMalloc(&d_z, zp_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, x_bytes));
    if (input_shape && rank > 0) {
        CUDA_CHECK(cudaMalloc(&d_input_shape, (size_t)rank * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_input_shape, input_shape, (size_t)rank * sizeof(int), cudaMemcpyHostToDevice));
    }
    if (scale_shape && rank > 0) {
        CUDA_CHECK(cudaMalloc(&d_scale_shape, (size_t)rank * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_scale_shape, scale_shape, (size_t)rank * sizeof(int), cudaMemcpyHostToDevice));
    }

    CUDA_CHECK(cudaMemcpy(d_x, h_x, x_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s, h_s, scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, h_z, zp_bytes, cudaMemcpyHostToDevice));

    quantize_kernel<<<(n + 255)/256, 256>>>(d_x, d_s, d_z, d_out, n, scale_count, zp_count, axis_dim, axis_stride, d_input_shape, d_scale_shape, rank, axis, block_size, scale_rank, target_dtype_code, division_mode, saturate);
    CUDA_CHECK_LAUNCH();

    CUDA_CHECK(cudaMemcpy(h_out, d_out, x_bytes, cudaMemcpyDeviceToHost));
    FILE *fout = fopen(argv[6], "wb"); verify_fwrite_exact(h_out, 1, x_bytes, fout); verify_close_file(fout);

    free(h_x); free(h_s); free(h_z); free(h_out);
    if (input_shape) free(input_shape);
    if (scale_shape) free(scale_shape);
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_s));
    CUDA_CHECK(cudaFree(d_z));
    CUDA_CHECK(cudaFree(d_out));
    if (d_input_shape) CUDA_CHECK(cudaFree(d_input_shape));
    if (d_scale_shape) CUDA_CHECK(cudaFree(d_scale_shape));
    return 0;
}
