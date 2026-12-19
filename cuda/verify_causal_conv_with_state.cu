#include <cuda_runtime.h>
#include "verify_common.cuh"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

struct CausalConvParams {
    int32_t batch_size;
    int32_t channels;
    int32_t length;
    int32_t kernel_size;
    int32_t has_bias;
    int32_t has_past;
    int32_t activation_mode;
};

__global__ void causal_conv_kernel(const double* input, const double* weight, const double* bias,
                                   const double* past_state, double* output, double* present_state,
                                   CausalConvParams p) {
    size_t bc_total = (size_t)p.batch_size * (size_t)p.channels;
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid >= bc_total) return;

    int c = (int)(tid % (size_t)p.channels);
    int b = (int)(tid / (size_t)p.channels);
    int state_len = p.kernel_size - 1;
    double b_val = p.has_bias ? bias[c] : 0.0;
    size_t w_base = (size_t)c * (size_t)p.kernel_size;
    size_t in_base = tid * (size_t)p.length;
    size_t st_base = tid * (size_t)state_len;

    for (int t = 0; t < p.length; ++t) {
        double acc = b_val;
        for (int j = 0; j < p.kernel_size; ++j) {
            int pad_pos = t + j;
            double x_val = 0.0;
            if (pad_pos < state_len) {
                if (p.has_past) x_val = past_state[st_base + (size_t)pad_pos];
            } else {
                x_val = input[in_base + (size_t)(pad_pos - state_len)];
            }
            acc += x_val * weight[w_base + (size_t)j];
        }
        if (p.activation_mode == 1) {
            double sig = acc >= 0.0 ? 1.0 / (1.0 + exp(-acc)) : exp(acc) / (1.0 + exp(acc));
            acc = acc * sig;
        }
        output[in_base + (size_t)t] = acc;
    }

    if (present_state && state_len > 0) {
        for (int s = 0; s < state_len; ++s) {
            int pad_pos = p.length + s;
            double val = 0.0;
            if (pad_pos < state_len) {
                if (p.has_past) val = past_state[st_base + (size_t)pad_pos];
            } else {
                val = input[in_base + (size_t)(pad_pos - state_len)];
            }
            present_state[st_base + (size_t)s] = val;
        }
    }
}

template <typename T>
static int read_vec(const char* path, std::vector<T>& data) {
    FILE* fp = fopen(path, "rb");
    if (!fp) return 0;
    size_t n = fread(data.data(), sizeof(T), data.size(), fp);
    verify_close_file(fp);
    return n == data.size();
}

int main(int argc, char** argv) {

    if (argc != 8) {
        fprintf(stderr, "Usage: %s <out_len> <input.bin> <weight.bin> <bias|null> <past|null> <params.bin> <out.bin>\n", argv[0]);
        return 1;
    }
    size_t out_len = (size_t)atoll(argv[1]);
    CausalConvParams p;
    FILE* fp = fopen(argv[6], "rb");
    if (!fp) return 2;
    if (fread(&p, sizeof(CausalConvParams), 1, fp) != 1) {
        verify_close_file(fp);
        return 3;
    }
    verify_close_file(fp);

    size_t bc = (size_t)p.batch_size * (size_t)p.channels;
    size_t in_len = bc * (size_t)p.length;
    size_t w_len = (size_t)p.channels * (size_t)p.kernel_size;
    size_t state_len = (size_t)(p.kernel_size > 1 ? p.kernel_size - 1 : 0);
    size_t st_total = bc * state_len;
    if (out_len != in_len) return 4;

    std::vector<double> h_in(in_len), h_w(w_len), h_b((size_t)p.channels, 0.0);
    std::vector<double> h_past(st_total > 0 ? st_total : 1, 0.0);
    std::vector<double> h_out(out_len > 0 ? out_len : 1, 0.0);
    std::vector<double> h_present(st_total > 0 ? st_total : 1, 0.0);
    if (!read_vec(argv[2], h_in) || !read_vec(argv[3], h_w)) return 5;
    if (p.has_bias && (strcmp(argv[4], "null") == 0 || !read_vec(argv[4], h_b))) return 6;
    if (p.has_past && st_total > 0 && (strcmp(argv[5], "null") == 0 || !read_vec(argv[5], h_past))) return 7;

    double *d_in = NULL, *d_w = NULL, *d_b = NULL, *d_past = NULL, *d_out = NULL, *d_present = NULL;
    CUDA_CHECK(cudaMalloc((void**)&d_in, (in_len > 0 ? in_len : 1) * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_w, w_len * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_b, (size_t)p.channels * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_past, h_past.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_out, h_out.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_present, h_present.size() * sizeof(double)));

    if (in_len > 0) CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), in_len * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), w_len * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), (size_t)p.channels * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_past, h_past.data(), h_past.size() * sizeof(double), cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (int)((bc + (size_t)threads - 1) / (size_t)threads);
    if (blocks > 0) {
        causal_conv_kernel<<<blocks, threads>>>(d_in, d_w, d_b, d_past, d_out, d_present, p);
        CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    if (out_len > 0) CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_len * sizeof(double), cudaMemcpyDeviceToHost));
    if (st_total > 0) CUDA_CHECK(cudaMemcpy(h_present.data(), d_present, st_total * sizeof(double), cudaMemcpyDeviceToHost));

    fp = fopen(argv[7], "wb");
    if (!fp) return 8;
    if (out_len > 0) verify_fwrite_exact(h_out.data(), sizeof(double), out_len, fp);
    verify_close_file(fp);

    FILE* fs = fopen("tmp_causal_conv_present_state.bin", "wb");
    if (!fs) return 9;
    if (st_total > 0) verify_fwrite_exact(h_present.data(), sizeof(double), st_total, fs);
    verify_close_file(fs);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_past));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_present));
    return 0;
}
