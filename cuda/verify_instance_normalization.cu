#include <cuda_runtime.h>
#include "verify_common.cuh"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

struct InstanceNormParams {
    int32_t batch;
    int32_t channels;
    int32_t spatial_size;
    float epsilon;
};

__global__ void instance_norm_kernel(
    const double* x,
    const double* scale,
    const double* bias,
    double* out,
    InstanceNormParams p,
    size_t total
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid >= total) return;

    int c = (int)((tid / (size_t)p.spatial_size) % (size_t)p.channels);
    size_t base = (tid / (size_t)p.spatial_size) * (size_t)p.spatial_size;

    double sum = 0.0;
    for (int i = 0; i < p.spatial_size; i++) {
        sum += x[base + (size_t)i];
    }
    double mean = sum / (double)p.spatial_size;

    double square_sum = 0.0;
    for (int i = 0; i < p.spatial_size; i++) {
        double diff = x[base + (size_t)i] - mean;
        square_sum += diff * diff;
    }
    double variance = square_sum / (double)p.spatial_size;
    double inv_std = 1.0 / sqrt(variance + (double)p.epsilon);
    out[tid] = (x[tid] - mean) * inv_std * scale[c] + bias[c];
}

static int read_instance_norm_params(const char* params_path, InstanceNormParams* params) {
    FILE* fp = fopen(params_path, "rb");
    if (!fp) {
        fprintf(stderr, "open params failed\n");
        return 0;
    }

    int32_t dims[3];
    if (fread(dims, sizeof(int32_t), 3, fp) != 3) {
        fprintf(stderr, "read params dims failed\n");
        verify_close_file(fp);
        return 0;
    }
    if (fread(&params->epsilon, sizeof(float), 1, fp) != 1) {
        fprintf(stderr, "read epsilon failed\n");
        verify_close_file(fp);
        return 0;
    }
    verify_close_file(fp);

    params->batch = dims[0];
    params->channels = dims[1];
    params->spatial_size = dims[2];
    return params->batch > 0 && params->channels > 0 && params->spatial_size > 0;
}

static int read_double_array(const char* path, double* data, size_t count, const char* label) {
    FILE* fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "open %s failed\n", label);
        return 0;
    }
    size_t read_count = fread(data, sizeof(double), count, fp);
    verify_close_file(fp);
    if (read_count != count) {
        fprintf(stderr, "read %s failed\n", label);
        return 0;
    }
    return 1;
}

int main(int argc, char** argv) {

    if (argc != 7) {
        fprintf(stderr, "Usage: %s <out_len> <x.bin> <scale.bin> <bias.bin> <params.bin> <out.bin>\n", argv[0]);
        return 1;
    }

    size_t out_len = (size_t)atoll(argv[1]);
    const char* x_path = argv[2];
    const char* scale_path = argv[3];
    const char* bias_path = argv[4];
    const char* params_path = argv[5];
    const char* out_path = argv[6];

    InstanceNormParams params;
    if (!read_instance_norm_params(params_path, &params)) {
        return 1;
    }

    size_t expected_len = (size_t)params.batch * (size_t)params.channels * (size_t)params.spatial_size;
    if (out_len != expected_len) {
        fprintf(stderr, "output length mismatch\n");
        return 1;
    }

    size_t x_bytes = out_len * sizeof(double);
    size_t param_bytes = (size_t)params.channels * sizeof(double);
    double* h_x = (double*)malloc(x_bytes);
    double* h_scale = (double*)malloc(param_bytes);
    double* h_bias = (double*)malloc(param_bytes);
    double* h_out = (double*)malloc(x_bytes);
    if (!h_x || !h_scale || !h_bias || !h_out) {
        fprintf(stderr, "host alloc failed\n");
        free(h_x);
        free(h_scale);
        free(h_bias);
        free(h_out);
        return 1;
    }

    if (
        !read_double_array(x_path, h_x, out_len, "x")
        || !read_double_array(scale_path, h_scale, (size_t)params.channels, "scale")
        || !read_double_array(bias_path, h_bias, (size_t)params.channels, "bias")
    ) {
        free(h_x);
        free(h_scale);
        free(h_bias);
        free(h_out);
        return 1;
    }

    double* d_x = NULL;
    double* d_scale = NULL;
    double* d_bias = NULL;
    double* d_out = NULL;
    CUDA_CHECK(cudaMalloc((void**)&d_x, x_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_scale, param_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_bias, param_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_out, x_bytes));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, x_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scale, h_scale, param_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias, param_bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (int)((out_len + (size_t)threads - 1) / (size_t)threads);
    instance_norm_kernel<<<blocks, threads>>>(d_x, d_scale, d_bias, d_out, params, out_len);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, x_bytes, cudaMemcpyDeviceToHost));

    FILE* fp = fopen(out_path, "wb");
    if (!fp) {
        fprintf(stderr, "open output failed\n");
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_scale));
        CUDA_CHECK(cudaFree(d_bias));
        CUDA_CHECK(cudaFree(d_out));
        free(h_x);
        free(h_scale);
        free(h_bias);
        free(h_out);
        return 1;
    }
    size_t write_count = fwrite(h_out, sizeof(double), out_len, fp);
    verify_close_file(fp);
    if (write_count != out_len) {
        fprintf(stderr, "write output failed\n");
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_scale));
        CUDA_CHECK(cudaFree(d_bias));
        CUDA_CHECK(cudaFree(d_out));
        free(h_x);
        free(h_scale);
        free(h_bias);
        free(h_out);
        return 1;
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_scale));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_out));
    free(h_x);
    free(h_scale);
    free(h_bias);
    free(h_out);
    return 0;
}
