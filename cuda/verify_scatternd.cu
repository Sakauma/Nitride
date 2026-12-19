#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "verify_common.cuh"

struct ScatterNDParams {
    int M;
    int N;
    int I;
};

__global__ void scatternd_2d_points(
    const float* data,
    const long long* indices,
    const float* updates,
    float* out,
    int M, int N, int I
) {
    int t = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int total = M * N;

    if (t < total) out[t] = data[t];
    __syncthreads();
}

__global__ void scatternd_apply_updates(
    float* out,
    const long long* indices,
    const float* updates,
    int M, int N, int I
) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < I) {
        long long r = indices[i * 2 + 0];
        long long c = indices[i * 2 + 1];
        if (r < 0) r += M;
        if (c < 0) c += N;

        if (r < 0) r = 0;
        if (r >= M) r = M - 1;
        if (c < 0) c = 0;
        if (c >= N) c = N - 1;

        out[(int)r * N + (int)c] = updates[i];
    }
}

int main(int argc, char** argv) {

    if (argc != 7) {
        printf("Usage: %s <out_len> <data.bin> <indices.bin> <updates.bin> <params.bin> <out.bin>\n", argv[0]);
        return 1;
    }

    size_t out_len = (size_t)atoll(argv[1]);
    const char* data_path    = argv[2];
    const char* indices_path = argv[3];
    const char* updates_path = argv[4];
    const char* p_path       = argv[5];
    const char* out_path     = argv[6];

    ScatterNDParams p;
    FILE* fp = fopen(p_path, "rb");
    if (!fp) { printf("open params failed\n"); return 1; }
    size_t pr = fread(&p, sizeof(ScatterNDParams), 1, fp);
    verify_close_file(fp);
    if (pr != 1) { printf("read params failed\n"); return 1; }

    int M = p.M, N = p.N, I = p.I;
    if (out_len != (size_t)(M * N)) {
        printf("out_len mismatch: got %zu expected %d\n", out_len, M * N);
        return 1;
    }

    size_t data_len = (size_t)M * (size_t)N;
    size_t idx_len  = (size_t)I * 2;
    size_t upd_len  = (size_t)I;

    size_t data_bytes = data_len * sizeof(float);
    size_t idx_bytes  = idx_len  * sizeof(long long);
    size_t upd_bytes  = upd_len  * sizeof(float);
    size_t out_bytes  = out_len  * sizeof(float);

    float* h_data = (float*)malloc(data_bytes);
    long long* h_idx = (long long*)malloc(idx_bytes);
    float* h_upd = (float*)malloc(upd_bytes);
    float* h_out = (float*)malloc(out_bytes);
    if (!h_data || !h_idx || !h_upd || !h_out) { printf("malloc failed\n"); return 1; }

    FILE* fd = fopen(data_path, "rb");
    FILE* fi = fopen(indices_path, "rb");
    FILE* fu = fopen(updates_path, "rb");
    if (!fd || !fi || !fu) { printf("open input failed\n"); return 1; }

    size_t rd = fread(h_data, sizeof(float), data_len, fd);
    size_t ri = fread(h_idx, sizeof(long long), idx_len, fi);
    size_t ru = fread(h_upd, sizeof(float), upd_len, fu);
    verify_close_file(fd); verify_close_file(fi); verify_close_file(fu);
    if (rd != data_len || ri != idx_len || ru != upd_len) { printf("fread mismatch\n"); return 1; }

    float *d_data=NULL, *d_upd=NULL, *d_out=NULL;
    long long* d_idx=NULL;
    CUDA_CHECK(cudaMalloc(&d_data, data_bytes));
    CUDA_CHECK(cudaMalloc(&d_idx,  idx_bytes));
    CUDA_CHECK(cudaMalloc(&d_upd,  upd_bytes));
    CUDA_CHECK(cudaMalloc(&d_out,  out_bytes));

    CUDA_CHECK(cudaMemcpy(d_data, h_data, data_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idx,  h_idx,  idx_bytes,  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_upd,  h_upd,  upd_bytes,  cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_out, d_data, data_bytes, cudaMemcpyDeviceToDevice));

    int threads = 256;
    int blocks = (I + threads - 1) / threads;
    scatternd_apply_updates<<<blocks, threads>>>(d_out, d_idx, d_upd, M, N, I);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_out, d_out, out_bytes, cudaMemcpyDeviceToHost));

    FILE* fo = fopen(out_path, "wb");
    if (!fo) { printf("open output failed\n"); return 1; }
    size_t wo = fwrite(h_out, sizeof(float), out_len, fo);
    verify_close_file(fo);
    if (wo != out_len) { printf("fwrite mismatch\n"); return 1; }

    CUDA_CHECK(cudaFree(d_data));
    CUDA_CHECK(cudaFree(d_idx));
    CUDA_CHECK(cudaFree(d_upd));
    CUDA_CHECK(cudaFree(d_out));
    free(h_data); free(h_idx); free(h_upd); free(h_out);
    return 0;
}
