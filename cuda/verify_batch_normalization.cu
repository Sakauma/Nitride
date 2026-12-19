#include <cuda_runtime.h>
#include "verify_common.cuh"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

struct BatchNormParams {
    int32_t batch;
    int32_t channels;
    int32_t spatial_size;
    int32_t training_mode;
    float epsilon;
    float momentum;
};

__global__ void batch_norm_kernel(
    const double* x,
    const double* scale,
    const double* bias,
    const double* mean,
    const double* var,
    double* out,
    BatchNormParams p,
    size_t total
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid >= total) return;

    int c = (int)((tid / (size_t)p.spatial_size) % (size_t)p.channels);
    double inv_std = 1.0 / sqrt(var[c] + (double)p.epsilon);
    out[tid] = scale[c] * (x[tid] - mean[c]) * inv_std + bias[c];
}

__global__ void batch_norm_training_kernel(
    const double* x,
    const double* scale,
    const double* bias,
    const double* mean,
    const double* var,
    double* out,
    double* running_mean,
    double* running_var,
    BatchNormParams p
) {
    int c = blockIdx.x;
    if (c >= p.channels || threadIdx.x != 0) return;

    size_t sample_count = (size_t)p.batch * (size_t)p.spatial_size;
    double sum = 0.0;
    double sumsq = 0.0;
    for (int n = 0; n < p.batch; n++) {
        size_t base = (size_t)n * (size_t)p.channels * (size_t)p.spatial_size + (size_t)c * (size_t)p.spatial_size;
        for (int s = 0; s < p.spatial_size; s++) {
            double value = x[base + (size_t)s];
            sum += value;
            sumsq += value * value;
        }
    }

    double saved_mean = sum / (double)sample_count;
    double saved_var = sumsq / (double)sample_count - saved_mean * saved_mean;
    if (saved_var < 0.0 && saved_var > -1e-12) saved_var = 0.0;

    running_mean[c] = mean[c] * (double)p.momentum + saved_mean * (1.0 - (double)p.momentum);
    running_var[c] = var[c] * (double)p.momentum + saved_var * (1.0 - (double)p.momentum);

    double inv_std = 1.0 / sqrt(saved_var + (double)p.epsilon);
    for (int n = 0; n < p.batch; n++) {
        size_t base = (size_t)n * (size_t)p.channels * (size_t)p.spatial_size + (size_t)c * (size_t)p.spatial_size;
        for (int s = 0; s < p.spatial_size; s++) {
            out[base + (size_t)s] = scale[c] * (x[base + (size_t)s] - saved_mean) * inv_std + bias[c];
        }
    }
}

static int read_batch_norm_params(const char* params_path, BatchNormParams* params) {
    FILE* fp = fopen(params_path, "rb");
    if (!fp) {
        fprintf(stderr, "open params failed\n");
        return 0;
    }

    int32_t dims[4];
    if (fread(dims, sizeof(int32_t), 4, fp) != 4) {
        fprintf(stderr, "read params dims failed\n");
        verify_close_file(fp);
        return 0;
    }
    if (fread(&params->epsilon, sizeof(float), 1, fp) != 1) {
        fprintf(stderr, "read epsilon failed\n");
        verify_close_file(fp);
        return 0;
    }
    if (fread(&params->momentum, sizeof(float), 1, fp) != 1) {
        fprintf(stderr, "read momentum failed\n");
        verify_close_file(fp);
        return 0;
    }
    verify_close_file(fp);

    params->batch = dims[0];
    params->channels = dims[1];
    params->spatial_size = dims[2];
    params->training_mode = dims[3];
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

static int write_double_array(const char* path, const double* data, size_t count, const char* label) {
    FILE* fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "open %s output failed\n", label);
        return 0;
    }
    size_t write_count = fwrite(data, sizeof(double), count, fp);
    verify_close_file(fp);
    if (write_count != count) {
        fprintf(stderr, "write %s output failed\n", label);
        return 0;
    }
    return 1;
}

int main(int argc, char** argv) {

    if (argc != 9) {
        fprintf(stderr, "Usage: %s <out_len> <x.bin> <scale.bin> <bias.bin> <mean.bin> <var.bin> <params.bin> <out.bin>\n", argv[0]);
        return 1;
    }

    size_t out_len = (size_t)atoll(argv[1]);
    const char* x_path = argv[2];
    const char* scale_path = argv[3];
    const char* bias_path = argv[4];
    const char* mean_path = argv[5];
    const char* var_path = argv[6];
    const char* params_path = argv[7];
    const char* out_path = argv[8];

    BatchNormParams params;
    if (!read_batch_norm_params(params_path, &params)) {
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
    double* h_mean = (double*)malloc(param_bytes);
    double* h_var = (double*)malloc(param_bytes);
    double* h_out = (double*)malloc(x_bytes);
    double* h_running_mean = (double*)malloc(param_bytes);
    double* h_running_var = (double*)malloc(param_bytes);
    if (!h_x || !h_scale || !h_bias || !h_mean || !h_var || !h_out || !h_running_mean || !h_running_var) {
        fprintf(stderr, "host alloc failed\n");
        free(h_x);
        free(h_scale);
        free(h_bias);
        free(h_mean);
        free(h_var);
        free(h_out);
        free(h_running_mean);
        free(h_running_var);
        return 1;
    }

    if (
        !read_double_array(x_path, h_x, out_len, "x")
        || !read_double_array(scale_path, h_scale, (size_t)params.channels, "scale")
        || !read_double_array(bias_path, h_bias, (size_t)params.channels, "bias")
        || !read_double_array(mean_path, h_mean, (size_t)params.channels, "mean")
        || !read_double_array(var_path, h_var, (size_t)params.channels, "var")
    ) {
        free(h_x);
        free(h_scale);
        free(h_bias);
        free(h_mean);
        free(h_var);
        free(h_out);
        free(h_running_mean);
        free(h_running_var);
        return 1;
    }

    double* d_x = NULL;
    double* d_scale = NULL;
    double* d_bias = NULL;
    double* d_mean = NULL;
    double* d_var = NULL;
    double* d_out = NULL;
    double* d_running_mean = NULL;
    double* d_running_var = NULL;
    CUDA_CHECK(cudaMalloc((void**)&d_x, x_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_scale, param_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_bias, param_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_mean, param_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_var, param_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_out, x_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_running_mean, param_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_running_var, param_bytes));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, x_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scale, h_scale, param_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias, param_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mean, h_mean, param_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_var, h_var, param_bytes, cudaMemcpyHostToDevice));

    if (params.training_mode) {
        batch_norm_training_kernel<<<params.channels, 1>>>(
            d_x, d_scale, d_bias, d_mean, d_var, d_out, d_running_mean, d_running_var, params
        );
        CUDA_CHECK_LAUNCH();
    } else {
        int threads = 256;
        int blocks = (int)((out_len + (size_t)threads - 1) / (size_t)threads);
        batch_norm_kernel<<<blocks, threads>>>(d_x, d_scale, d_bias, d_mean, d_var, d_out, params, out_len);
        CUDA_CHECK_LAUNCH();
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, x_bytes, cudaMemcpyDeviceToHost));
    if (params.training_mode) {
        CUDA_CHECK(cudaMemcpy(h_running_mean, d_running_mean, param_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_running_var, d_running_var, param_bytes, cudaMemcpyDeviceToHost));
    }

    int write_ok = write_double_array(out_path, h_out, out_len, "y");
    if (params.training_mode) {
        write_ok = write_ok && write_double_array("tmp_batch_norm_running_mean.bin", h_running_mean, (size_t)params.channels, "running_mean");
        write_ok = write_ok && write_double_array("tmp_batch_norm_running_var.bin", h_running_var, (size_t)params.channels, "running_var");
    }
    if (!write_ok) {
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_scale));
        CUDA_CHECK(cudaFree(d_bias));
        CUDA_CHECK(cudaFree(d_mean));
        CUDA_CHECK(cudaFree(d_var));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_running_mean));
        CUDA_CHECK(cudaFree(d_running_var));
        free(h_x);
        free(h_scale);
        free(h_bias);
        free(h_mean);
        free(h_var);
        free(h_out);
        free(h_running_mean);
        free(h_running_var);
        return 1;
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_scale));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_mean));
    CUDA_CHECK(cudaFree(d_var));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_running_mean));
    CUDA_CHECK(cudaFree(d_running_var));
    free(h_x);
    free(h_scale);
    free(h_bias);
    free(h_mean);
    free(h_var);
    free(h_out);
    free(h_running_mean);
    free(h_running_var);
    return 0;
}
