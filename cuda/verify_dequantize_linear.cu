#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "verify_common.cuh"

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

__global__ void dequantize_kernel(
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
    int scale_rank
) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        size_t scale_idx = qdq_param_index(idx, scale_count, n, axis_dim, axis_stride, input_shape, scale_shape, rank, axis, block_size, scale_rank);
        size_t zp_idx = qdq_param_index(idx, zp_count, n, axis_dim, axis_stride, input_shape, scale_shape, rank, axis, block_size, scale_rank);
        out[idx] = (x[idx] - zp[zp_idx]) * scale[scale_idx];
    }
}

int main(int argc, char** argv) {
    if (argc != 6 && argc != 7) return 1;
    size_t n = atol(argv[1]);
    size_t x_bytes = n * sizeof(double);
    const char* out_path = (argc == 7) ? argv[6] : argv[5];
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

    if (argc == 7) {
        FILE *fp = fopen(argv[5], "rb");
        if (fp) {
            fseek(fp, 0, SEEK_END);
            long param_bytes = ftell(fp);
            rewind(fp);
            size_t param_count = (size_t)param_bytes / sizeof(int);
            int* params = (int*)malloc(param_count * sizeof(int));
            if (params && param_count > 0) {
                verify_fread_exact(params, sizeof(int), param_count, fp);
                if (param_count >= 6) {
                    rank = params[0];
                    axis = params[1];
                    scale_count = (size_t)params[2];
                    zp_count = (size_t)params[3];
                    block_size = params[4];
                    scale_rank = params[5];
                    if (rank > 0 && param_count >= (size_t)(6 + rank)) {
                        input_shape = (int*)calloc((size_t)rank, sizeof(int));
                        scale_shape = (int*)calloc((size_t)rank, sizeof(int));
                        for (int i = 0; i < rank; ++i) {
                            input_shape[i] = params[6 + i];
                        }
                        if (scale_rank == rank && param_count >= (size_t)(6 + 2 * rank)) {
                            for (int i = 0; i < rank; ++i) {
                                scale_shape[i] = params[6 + rank + i];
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
                }
                free(params);
            }
            verify_close_file(fp);
        }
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

    dequantize_kernel<<<(n + 255)/256, 256>>>(d_x, d_s, d_z, d_out, n, scale_count, zp_count, axis_dim, axis_stride, d_input_shape, d_scale_shape, rank, axis, block_size, scale_rank);
    CUDA_CHECK_LAUNCH();

    CUDA_CHECK(cudaMemcpy(h_out, d_out, x_bytes, cudaMemcpyDeviceToHost));
    FILE *fout = fopen(out_path, "wb"); verify_fwrite_exact(h_out, 1, x_bytes, fout); verify_close_file(fout);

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
