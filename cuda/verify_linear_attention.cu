#include <cuda_runtime.h>
#include "verify_common.cuh"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

struct LinearAttentionParams {
    int32_t batch_size;
    int32_t seq_len;
    int32_t q_heads;
    int32_t kv_heads;
    int32_t d_k;
    int32_t d_v;
    int32_t has_past;
    int32_t has_decay;
    int32_t decay_per_dim;
    int32_t has_beta;
    int32_t beta_broadcast;
    int32_t update_rule;
    float scale;
};

__global__ void linear_attention_kernel(const double* query, const double* key, const double* value,
                                        const double* past_state, const double* decay, const double* beta,
                                        double* output, double* present_state, float* scratch_state,
                                        LinearAttentionParams p) {
    size_t bh_total = (size_t)p.batch_size * (size_t)p.kv_heads;
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid >= bh_total) return;

    int h_kv = (int)(tid % (size_t)p.kv_heads);
    int b = (int)(tid / (size_t)p.kv_heads);
    int group_size = p.q_heads / p.kv_heads;
    size_t state_elems = (size_t)p.d_k * (size_t)p.d_v;
    size_t state_base = tid * state_elems;
    float* state = scratch_state + state_base;

    for (size_t idx = 0; idx < state_elems; ++idx) {
        state[idx] = p.has_past ? (float)past_state[state_base + idx] : 0.0f;
    }

    int gating = (p.update_rule == 1 || p.update_rule == 3);
    int delta_corr = (p.update_rule == 2 || p.update_rule == 3);
    float scale_val = (p.scale == 0.0f) ? (1.0f / sqrtf((float)p.d_k)) : p.scale;

    for (int t = 0; t < p.seq_len; ++t) {
        size_t k_base = (((size_t)b * (size_t)p.seq_len + (size_t)t) * (size_t)p.kv_heads + (size_t)h_kv) * (size_t)p.d_k;
        size_t v_base = (((size_t)b * (size_t)p.seq_len + (size_t)t) * (size_t)p.kv_heads + (size_t)h_kv) * (size_t)p.d_v;

        if (gating) {
            if (!p.decay_per_dim) {
                size_t dec_idx = ((size_t)b * (size_t)p.seq_len + (size_t)t) * (size_t)p.kv_heads + (size_t)h_kv;
                float dec = expf((float)decay[dec_idx]);
                for (size_t idx = 0; idx < state_elems; ++idx) state[idx] *= dec;
            } else {
                for (int d = 0; d < p.d_k; ++d) {
                    float dec = expf((float)decay[k_base + (size_t)d]);
                    for (int m = 0; m < p.d_v; ++m) state[(size_t)d * (size_t)p.d_v + (size_t)m] *= dec;
                }
            }
        }

        for (int m = 0; m < p.d_v; ++m) {
            float v_val = (float)value[v_base + (size_t)m];
            if (delta_corr) {
                size_t beta_idx = p.beta_broadcast
                    ? ((size_t)b * (size_t)p.seq_len + (size_t)t)
                    : (((size_t)b * (size_t)p.seq_len + (size_t)t) * (size_t)p.kv_heads + (size_t)h_kv);
                float retrieved = 0.0f;
                for (int d = 0; d < p.d_k; ++d) {
                    retrieved += state[(size_t)d * (size_t)p.d_v + (size_t)m] * (float)key[k_base + (size_t)d];
                }
                v_val = (float)beta[beta_idx] * (v_val - retrieved);
            }
            for (int d = 0; d < p.d_k; ++d) {
                state[(size_t)d * (size_t)p.d_v + (size_t)m] += (float)key[k_base + (size_t)d] * v_val;
            }
        }

        for (int g = 0; g < group_size; ++g) {
            int h_q = h_kv * group_size + g;
            size_t q_base = (((size_t)b * (size_t)p.seq_len + (size_t)t) * (size_t)p.q_heads + (size_t)h_q) * (size_t)p.d_k;
            size_t o_base = (((size_t)b * (size_t)p.seq_len + (size_t)t) * (size_t)p.q_heads + (size_t)h_q) * (size_t)p.d_v;
            for (int m = 0; m < p.d_v; ++m) {
                float acc = 0.0f;
                for (int d = 0; d < p.d_k; ++d) {
                    acc += (float)query[q_base + (size_t)d] * state[(size_t)d * (size_t)p.d_v + (size_t)m];
                }
                output[o_base + (size_t)m] = (double)(scale_val * acc);
            }
        }
    }

    for (size_t idx = 0; idx < state_elems; ++idx) {
        present_state[state_base + idx] = (double)state[idx];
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

    if (argc != 10) {
        fprintf(stderr, "Usage: %s <out_len> <q> <k> <v> <past|null> <decay|null> <beta|null> <params> <out>\n", argv[0]);
        return 1;
    }
    size_t out_len = (size_t)atoll(argv[1]);
    LinearAttentionParams p;
    FILE* fp = fopen(argv[8], "rb");
    if (!fp) return 2;
    if (fread(&p, sizeof(LinearAttentionParams), 1, fp) != 1) {
        verify_close_file(fp);
        return 3;
    }
    verify_close_file(fp);

    size_t bt = (size_t)p.batch_size * (size_t)p.seq_len;
    size_t q_len = bt * (size_t)p.q_heads * (size_t)p.d_k;
    size_t k_len = bt * (size_t)p.kv_heads * (size_t)p.d_k;
    size_t v_len = bt * (size_t)p.kv_heads * (size_t)p.d_v;
    size_t st_len = (size_t)p.batch_size * (size_t)p.kv_heads * (size_t)p.d_k * (size_t)p.d_v;
    size_t dec_len = p.decay_per_dim ? k_len : bt * (size_t)p.kv_heads;
    size_t beta_len = p.beta_broadcast ? bt : bt * (size_t)p.kv_heads;
    if (out_len != bt * (size_t)p.q_heads * (size_t)p.d_v) return 4;

    std::vector<double> h_q(q_len > 0 ? q_len : 1), h_k(k_len > 0 ? k_len : 1), h_v(v_len > 0 ? v_len : 1);
    std::vector<double> h_past(st_len > 0 ? st_len : 1, 0.0);
    std::vector<double> h_dec(dec_len > 0 ? dec_len : 1, 0.0);
    std::vector<double> h_beta(beta_len > 0 ? beta_len : 1, 0.0);
    std::vector<double> h_out(out_len > 0 ? out_len : 1, 0.0);
    std::vector<double> h_present(st_len > 0 ? st_len : 1, 0.0);

    if (q_len > 0 && (!read_vec(argv[2], h_q) || !read_vec(argv[3], h_k) || !read_vec(argv[4], h_v))) return 5;
    if (p.has_past && st_len > 0 && (strcmp(argv[5], "null") == 0 || !read_vec(argv[5], h_past))) return 6;
    if (p.has_decay && dec_len > 0 && (strcmp(argv[6], "null") == 0 || !read_vec(argv[6], h_dec))) return 7;
    if (p.has_beta && beta_len > 0 && (strcmp(argv[7], "null") == 0 || !read_vec(argv[7], h_beta))) return 8;

    double *d_q = NULL, *d_k = NULL, *d_v = NULL, *d_past = NULL, *d_dec = NULL, *d_beta = NULL, *d_out = NULL, *d_present = NULL;
    float *d_scratch = NULL;
    CUDA_CHECK(cudaMalloc((void**)&d_q, h_q.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_k, h_k.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_v, h_v.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_past, h_past.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_dec, h_dec.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_beta, h_beta.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_out, h_out.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_present, h_present.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_scratch, h_present.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_past, h_past.data(), h_past.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dec, h_dec.data(), h_dec.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(double), cudaMemcpyHostToDevice));

    size_t bh_total = (size_t)p.batch_size * (size_t)p.kv_heads;
    int threads = 256;
    int blocks = (int)((bh_total + (size_t)threads - 1) / (size_t)threads);
    if (blocks > 0) {
        linear_attention_kernel<<<blocks, threads>>>(d_q, d_k, d_v, d_past, d_dec, d_beta, d_out, d_present, d_scratch, p);
        CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    if (out_len > 0) CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_len * sizeof(double), cudaMemcpyDeviceToHost));
    if (st_len > 0) CUDA_CHECK(cudaMemcpy(h_present.data(), d_present, st_len * sizeof(double), cudaMemcpyDeviceToHost));

    fp = fopen(argv[9], "wb");
    if (!fp) return 9;
    if (out_len > 0) verify_fwrite_exact(h_out.data(), sizeof(double), out_len, fp);
    verify_close_file(fp);

    FILE* fs = fopen("tmp_linear_attention_present_state.bin", "wb");
    if (!fs) return 10;
    if (st_len > 0) verify_fwrite_exact(h_present.data(), sizeof(double), st_len, fs);
    verify_close_file(fs);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_past));
    CUDA_CHECK(cudaFree(d_dec));
    CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_present));
    CUDA_CHECK(cudaFree(d_scratch));
    return 0;
}
