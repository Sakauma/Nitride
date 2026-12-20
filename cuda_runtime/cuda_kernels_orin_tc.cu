#include <algorithm>
#include <vector>
#include "cuda_runtime_internal.cuh"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

CRT_HOST_DEVICE static inline float crt_q4k_fp16_to_f32(uint16_t h) {
#if defined(__CUDA_ARCH__)
    return __half2float(*reinterpret_cast<const __half*>(&h));
#else
    return crt_f16_to_f32(h);
#endif
}

CRT_HOST_DEVICE static inline void crt_q4k_decode_header(const uint8_t* hdr16, float eff_sc[8], float eff_min[8]) {
    uint16_t db = (uint16_t)hdr16[0] | ((uint16_t)hdr16[1] << 8);
    uint16_t mb = (uint16_t)hdr16[2] | ((uint16_t)hdr16[3] << 8);
    float d = crt_q4k_fp16_to_f32(db);
    float dmin = crt_q4k_fp16_to_f32(mb);
    const uint8_t* sm = hdr16 + 4;
    for (int sb = 0; sb < 4; ++sb) {
        eff_sc[sb] = d * (float)(sm[sb] & 63U);
        eff_min[sb] = dmin * (float)(sm[sb + 4] & 63U);
        eff_sc[sb + 4] = d * (float)((sm[sb + 8] & 0x0FU) | ((sm[sb] >> 6) << 4));
        eff_min[sb + 4] = dmin * (float)((sm[sb + 8] >> 4) | ((sm[sb + 4] >> 6) << 4));
    }
}

#if defined(__CUDACC__)
__device__ __forceinline__ void crt_cp_async16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_sz = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_u32), "l"(gmem_ptr), "r"(src_sz));
#else
    if (pred) {
        uint4 v = *reinterpret_cast<const uint4*>(gmem_ptr);
        *reinterpret_cast<uint4*>(smem_ptr) = v;
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0U, 0U, 0U, 0U);
    }
#endif
}

__device__ __forceinline__ void crt_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void crt_cp_async_wait_one() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}

__device__ __forceinline__ void crt_cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}
#endif

#if defined(__CUDACC__)
#include <mma.h>

static cudaStream_t crt_orin_stream(CrtWorkspace& ws) {
    if (!ws.stream_ready) {
        if (cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking) == cudaSuccess) {
            ws.stream_ready = true;
        }
    }
    return ws.stream;
}

CRT_DEVICE static inline void crt_resolve_batch_offs(
    int batch, int M, int K, int N,
    const CrtShapeArr& sa, const CrtShapeArr& sb, const CrtShapeArr& sy,
    int bcast_batch, size_t& a_batch_off, size_t& b_batch_off
) {
    a_batch_off = 0;
    b_batch_off = 0;
    if (!bcast_batch) {
        a_batch_off = (sa.ndim <= 2) ? 0 : (size_t)batch * (size_t)M * (size_t)K;
        b_batch_off = (sb.ndim <= 2) ? 0 : (size_t)batch * (size_t)K * (size_t)N;
        return;
    }
    int bdims = sy.ndim - 2;
    int rem = batch;
    int off_a = bdims - (sa.ndim - 2);
    int off_b = bdims - (sb.ndim - 2);
    size_t str_a = (size_t)M * (size_t)K;
    size_t str_b = (size_t)K * (size_t)N;
    int coords[CUDA_RT_MAX_NDIM] = {0};
    for (int d = bdims - 1; d >= 0; --d) {
        int sz = sy.dims[d] > 0 ? sy.dims[d] : 1;
        coords[d] = rem % sz;
        rem /= sz;
    }
    for (int d = sa.ndim - 3; d >= 0; --d) {
        int c = (sa.dims[d] == 1) ? 0 : coords[d + off_a];
        a_batch_off += (size_t)c * str_a;
        str_a *= (size_t)(sa.dims[d] > 0 ? sa.dims[d] : 1);
    }
    for (int d = sb.ndim - 3; d >= 0; --d) {
        int c = (sb.dims[d] == 1) ? 0 : coords[d + off_b];
        b_batch_off += (size_t)c * str_b;
        str_b *= (size_t)(sb.dims[d] > 0 ? sb.dims[d] : 1);
    }
}

CRT_GLOBAL static void crt_matmul_f32_reg2x2_kernel(
    const float* A, const float* B, float* Y,
    int M, int K, int N, int batch_count,
    CrtShapeArr sa, CrtShapeArr sb, CrtShapeArr sy, int bcast_batch
) {
    __shared__ float As[32][33];
    __shared__ float Bs[32][33];

    int batch = (int)blockIdx.z;
    if (batch >= batch_count) return;
    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int row0 = (int)blockIdx.y * 32 + ty * 2;
    int col0 = (int)blockIdx.x * 32 + tx * 2;

    size_t a_off = 0, b_off = 0;
    crt_resolve_batch_offs(batch, M, K, N, sa, sb, sy, bcast_batch, a_off, b_off);

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    int num_tiles = (K + 31) / 32;
    for (int t = 0; t < num_tiles; ++t) {
        int k_base = t * 32;
        for (int dr = 0; dr < 2; ++dr) {
            int r = row0 + dr;
            for (int dc = 0; dc < 2; ++dc) {
                int kc = tx * 2 + dc;
                int gk = k_base + kc;
                As[ty * 2 + dr][kc] = (r < M && gk < K) ? A[a_off + (size_t)r * (size_t)K + (size_t)gk] : 0.0f;
            }
        }
        for (int dr = 0; dr < 2; ++dr) {
            int kr = ty * 2 + dr;
            int gk = k_base + kr;
            for (int dc = 0; dc < 2; ++dc) {
                int c = col0 + dc;
                Bs[kr][tx * 2 + dc] = (gk < K && c < N) ? B[b_off + (size_t)gk * (size_t)N + (size_t)c] : 0.0f;
            }
        }
        __syncthreads();
        for (int k = 0; k < 32; ++k) {
            float a0 = As[ty * 2][k];
            float a1 = As[ty * 2 + 1][k];
            float b0 = Bs[k][tx * 2];
            float b1 = Bs[k][tx * 2 + 1];
            c00 = fmaf(a0, b0, c00);
            c01 = fmaf(a0, b1, c01);
            c10 = fmaf(a1, b0, c10);
            c11 = fmaf(a1, b1, c11);
        }
        __syncthreads();
    }
    size_t y_base = (size_t)batch * (size_t)M * (size_t)N;
    if (row0 < M && col0 < N) Y[y_base + (size_t)row0 * (size_t)N + (size_t)col0] = c00;
    if (row0 < M && col0 + 1 < N) Y[y_base + (size_t)row0 * (size_t)N + (size_t)(col0 + 1)] = c01;
    if (row0 + 1 < M && col0 < N) Y[y_base + (size_t)(row0 + 1) * (size_t)N + (size_t)col0] = c10;
    if (row0 + 1 < M && col0 + 1 < N) Y[y_base + (size_t)(row0 + 1) * (size_t)N + (size_t)(col0 + 1)] = c11;
}

CRT_GLOBAL static void crt_matmul_f16_wmma_kernel(
    const half* A, const half* B, void* Y, int out_dt,
    int M, int K, int N, int batch_count,
    CrtShapeArr sa, CrtShapeArr sb, CrtShapeArr sy, int bcast_batch
) {
    int batch = (int)blockIdx.z;
    if (batch >= batch_count) return;
    size_t a_off = 0, b_off = 0;
    crt_resolve_batch_offs(batch, M, K, N, sa, sb, sy, bcast_batch, a_off, b_off);
    int tile_m = (int)blockIdx.y * 16;
    int tile_n = (int)blockIdx.x * 16;
    int tid = (int)threadIdx.x;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    __shared__ alignas(16) half sA[2][384];
    __shared__ alignas(16) half sB[2][384];
    __shared__ alignas(16) float sC[256];

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> frag_a;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::row_major> frag_b;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> frag_c;
    nvcuda::wmma::fill_fragment(frag_c, 0.0f);

    bool vec_aligned = ((K & 7) == 0) && ((N & 7) == 0) && ((a_off & 7U) == 0U) && ((b_off & 7U) == 0U);
    auto stage_tile = [&](int stg, int t_idx) {
        int kb = t_idx * 16;
        if (vec_aligned) {
            int r = tid >> 1;
            int c8 = (tid & 1) << 3;
            bool pa = (tile_m + r < M) && (kb + c8 + 7 < K);
            bool pb = (kb + r < K) && (tile_n + c8 + 7 < N);
            crt_cp_async16(&sA[stg][r * 24 + c8], &A[a_off + (size_t)(tile_m + r) * (size_t)K + (size_t)(kb + c8)], pa);
            crt_cp_async16(&sB[stg][r * 24 + c8], &B[b_off + (size_t)(kb + r) * (size_t)N + (size_t)(tile_n + c8)], pb);
        } else {
            for (int idx = tid; idx < 256; idx += 32) {
                int r = idx >> 4;
                int c = idx & 15;
                sA[stg][r * 24 + c] = (tile_m + r < M && kb + c < K)
                    ? A[a_off + (size_t)(tile_m + r) * (size_t)K + (size_t)(kb + c)]
                    : __float2half(0.0f);
                sB[stg][r * 24 + c] = (kb + r < K && tile_n + c < N)
                    ? B[b_off + (size_t)(kb + r) * (size_t)N + (size_t)(tile_n + c)]
                    : __float2half(0.0f);
            }
        }
        crt_cp_async_commit();
    };

    int num_tiles = (K + 15) / 16;
    if (num_tiles > 0) {
        stage_tile(0, 0);
        for (int t = 0; t < num_tiles; ++t) {
            if (t + 1 < num_tiles) {
                stage_tile((t + 1) & 1, t + 1);
                crt_cp_async_wait_one();
            } else {
                crt_cp_async_wait_all();
            }
            __syncwarp();
            nvcuda::wmma::load_matrix_sync(frag_a, sA[t & 1], 24);
            nvcuda::wmma::load_matrix_sync(frag_b, sB[t & 1], 24);
            nvcuda::wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
            __syncwarp();
        }
    }
    nvcuda::wmma::store_matrix_sync(sC, frag_c, 16, nvcuda::wmma::mem_row_major);
    __syncwarp();
    size_t y_base = (size_t)batch * (size_t)M * (size_t)N;
    for (int idx = tid; idx < 256; idx += 32) {
        int r = tile_m + (idx >> 4);
        int c = tile_n + (idx & 15);
        if (r < M && c < N) {
            size_t yi = y_base + (size_t)r * (size_t)N + (size_t)c;
            if (out_dt == DTYPE_FLOAT16) ((half*)Y)[yi] = __float2half(sC[idx]);
            else ((float*)Y)[yi] = sC[idx];
        }
    }
#else
    size_t y_base = (size_t)batch * (size_t)M * (size_t)N;
    for (int idx = tid; idx < 256; idx += 32) {
        int r = tile_m + (idx >> 4);
        int c = tile_n + (idx & 15);
        if (r < M && c < N) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += __half2float(A[a_off + (size_t)r * (size_t)K + (size_t)k]) *
                       __half2float(B[b_off + (size_t)k * (size_t)N + (size_t)c]);
            }
            size_t yi = y_base + (size_t)r * (size_t)N + (size_t)c;
            if (out_dt == DTYPE_FLOAT16) ((half*)Y)[yi] = __float2half(acc);
            else ((float*)Y)[yi] = acc;
        }
    }
#endif
}

CRT_GLOBAL static void crt_nbits_w4_sh_tiled_kernel(
    const float* da, const uint8_t* dq,
    const void* ds, int dt_s,
    const void* dzp, int dt_zp, int has_zp, size_t zp_size,
    const void* db, int dt_b, int has_bias,
    float* dy, int M, int K, int N, int block_size, int n_blocks, int blob_size
) {
    __shared__ float s_a[64];
    int m = (int)blockIdx.y;
    int n = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (m >= M) return;

    float total = 0.0f;
    if (n < N && has_bias && db) {
        total = (float)crt_read_as_double(db, dt_b, (size_t)n);
    }
    const uint8_t* q_n = (n < N) ? (dq + (size_t)n * (size_t)n_blocks * (size_t)blob_size) : nullptr;
    size_t packed_cols = (size_t)((n_blocks + 1) / 2);
    size_t total_blks = (size_t)N * (size_t)n_blocks;

    for (int blk = 0; blk < n_blocks; ++blk) {
        int k0 = blk * block_size;
        int vk = (k0 + block_size <= K) ? block_size : (K - k0);
        for (int j = (int)threadIdx.x; j < vk; j += (int)blockDim.x) {
            s_a[j] = da[(size_t)m * (size_t)K + (size_t)(k0 + j)];
        }
        __syncthreads();

        if (n < N) {
            const uint8_t* q_blk = q_n + (size_t)blk * (size_t)blob_size;
            float sc = (float)crt_read_as_double(ds, dt_s, (size_t)n * (size_t)n_blocks + (size_t)blk);
            float zp = 8.0f;
            if (has_zp && dzp && zp_size > 0) {
                if (dt_zp == DTYPE_UINT8 && zp_size == (size_t)N * packed_cols && zp_size != total_blks) {
                    uint8_t bv = ((const uint8_t*)dzp)[(size_t)n * packed_cols + (size_t)(blk >> 1)];
                    zp = (float)((blk & 1) ? ((bv >> 4) & 0x0FU) : (bv & 0x0FU));
                } else {
                    size_t zi = (size_t)n * (size_t)n_blocks + (size_t)blk;
                    if (zi < zp_size) zp = (float)crt_read_as_double(dzp, dt_zp, zi);
                }
            }
            float acc = 0.0f;
            int j = 0;
            if ((((uintptr_t)q_blk) & 3U) == 0U) {
                for (; j + 8 <= vk; j += 8) {
                    uint32_t w32 = *(const uint32_t*)(q_blk + (j >> 1));
                    for (int u = 0; u < 8; ++u) {
                        float qv = (float)((w32 >> (u * 4)) & 0x0FU) - zp;
                        acc = fmaf(s_a[j + u], qv, acc);
                    }
                }
            }
            for (; j < vk; ++j) {
                uint8_t bv = q_blk[j >> 1];
                int qv = (j & 1) ? ((bv >> 4) & 0x0F) : (bv & 0x0F);
                acc = fmaf(s_a[j], (float)qv - zp, acc);
            }
            total = fmaf(sc, acc, total);
        }
        __syncthreads();
    }
    if (n < N) {
        dy[(size_t)m * (size_t)N + (size_t)n] = total;
    }
}
#endif

int crt_try_orin_tc_matmul(
    CrtWorkspace& ws,
    const Tensor* A, const void* da,
    const Tensor* B, const void* db,
    Tensor* Y, void* dy,
    int M, int K, int N, int batch_count,
    const CrtShapeArr& sa, const CrtShapeArr& sb, const CrtShapeArr& sy, int bcast_batch
) {
#if defined(__CUDACC__)
    if (A->dtype == DTYPE_FLOAT16 && B->dtype == DTYPE_FLOAT16 &&
        (Y->dtype == DTYPE_FLOAT16 || Y->dtype == DTYPE_FLOAT32)) {
        dim3 block(32, 1, 1);
        dim3 grid((unsigned)((N + 15) / 16), (unsigned)((M + 15) / 16), (unsigned)batch_count);
        crt_matmul_f16_wmma_kernel<<<grid, block, 0, crt_orin_stream(ws)>>>(
            (const half*)da, (const half*)db, dy, (int)Y->dtype,
            M, K, N, batch_count, sa, sb, sy, bcast_batch
        );
        return 1;
    }
    if (A->dtype == DTYPE_FLOAT32 && B->dtype == DTYPE_FLOAT32 && Y->dtype == DTYPE_FLOAT32 &&
        (M >= 16 && N >= 16)) {
        dim3 block(16, 16, 1);
        dim3 grid((unsigned)((N + 31) / 32), (unsigned)((M + 31) / 32), (unsigned)batch_count);
        crt_matmul_f32_reg2x2_kernel<<<grid, block, 0, crt_orin_stream(ws)>>>(
            (const float*)da, (const float*)db, (float*)dy,
            M, K, N, batch_count, sa, sb, sy, bcast_batch
        );
        return 1;
    }
    return 0;
#else
    (void)ws;
    (void)sa;
    (void)sb;
    (void)sy;
    if (!bcast_batch && batch_count == 1 &&
        A->dtype == DTYPE_FLOAT16 && B->dtype == DTYPE_FLOAT16 &&
        (Y->dtype == DTYPE_FLOAT16 || Y->dtype == DTYPE_FLOAT32)) {
        const uint16_t* pa = (const uint16_t*)da;
        const uint16_t* pb = (const uint16_t*)db;
        std::vector<float> af((size_t)M * (size_t)K);
        std::vector<float> bf((size_t)K * (size_t)N);
        for (size_t i = 0; i < af.size(); ++i) af[i] = crt_f16_to_f32(pa[i]);
        for (size_t i = 0; i < bf.size(); ++i) bf[i] = crt_f16_to_f32(pb[i]);
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < N; ++c) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += af[(size_t)r * (size_t)K + (size_t)k] * bf[(size_t)k * (size_t)N + (size_t)c];
                size_t yi = (size_t)r * (size_t)N + (size_t)c;
                if (Y->dtype == DTYPE_FLOAT16) ((uint16_t*)dy)[yi] = crt_f32_to_f16(acc);
                else ((float*)dy)[yi] = acc;
            }
        }
        return 1;
    }
    return 0;
#endif
}

int crt_try_orin_tiled_nbits(
    CrtWorkspace& ws,
    const Tensor* A, const void* da,
    const uint8_t* dq,
    const Tensor* scales, const void* ds,
    const void* dzp, int dt_zp, int has_zp, size_t zp_size,
    const void* db, int dt_b, int has_bias,
    Tensor* Y, void* dy,
    size_t M, int K, int N, int block_size, int bits
) {
    if (bits != 4 || block_size > 64 || A->dtype != DTYPE_FLOAT32 || Y->dtype != DTYPE_FLOAT32) {
        return 0;
    }
    int n_blocks = (K + block_size - 1) / block_size;
    int blob_size = (block_size + 1) / 2;
#if defined(__CUDACC__)
    if (M > 65535) return 0;
    dim3 block(64, 1, 1);
    dim3 grid((unsigned)((N + 63) / 64), (unsigned)M, 1);
    crt_nbits_w4_sh_tiled_kernel<<<grid, block, 0, crt_orin_stream(ws)>>>(
        (const float*)da, dq, ds, (int)scales->dtype,
        dzp, dt_zp, has_zp, zp_size, db, dt_b, has_bias,
        (float*)dy, (int)M, K, N, block_size, n_blocks, blob_size
    );
    return 1;
#else
    (void)ws;
    const float* pa = (const float*)da;
    float* py = (float*)dy;
    size_t packed_cols = (size_t)((n_blocks + 1) / 2);
    size_t total_blks = (size_t)N * (size_t)n_blocks;
    for (size_t m = 0; m < M; ++m) {
        const float* am = pa + m * (size_t)K;
        for (int n = 0; n < N; ++n) {
            float total = (has_bias && db) ? (float)crt_read_as_double(db, dt_b, (size_t)n) : 0.0f;
            const uint8_t* q_n = dq + (size_t)n * (size_t)n_blocks * (size_t)blob_size;
            for (int blk = 0; blk < n_blocks; ++blk) {
                int k0 = blk * block_size;
                int vk = (k0 + block_size <= K) ? block_size : (K - k0);
                const uint8_t* q_blk = q_n + (size_t)blk * (size_t)blob_size;
                float sc = (float)crt_read_as_double(ds, (int)scales->dtype, (size_t)n * (size_t)n_blocks + (size_t)blk);
                float zp = 8.0f;
                if (has_zp && dzp && zp_size > 0) {
                    if (dt_zp == DTYPE_UINT8 && zp_size == (size_t)N * packed_cols && zp_size != total_blks) {
                        uint8_t bv = ((const uint8_t*)dzp)[(size_t)n * packed_cols + (size_t)(blk >> 1)];
                        zp = (float)((blk & 1) ? ((bv >> 4) & 0x0FU) : (bv & 0x0FU));
                    } else {
                        size_t zi = (size_t)n * (size_t)n_blocks + (size_t)blk;
                        if (zi < zp_size) zp = (float)crt_read_as_double(dzp, dt_zp, zi);
                    }
                }
                float acc = 0.0f;
                int j = 0;
                for (; j + 8 <= vk; j += 8) {
                    uint32_t w32 = 0;
                    memcpy(&w32, q_blk + (j >> 1), sizeof(uint32_t));
                    for (int u = 0; u < 8; ++u) {
                        float qv = (float)((w32 >> (u * 4)) & 0x0FU) - zp;
                        acc += am[k0 + j + u] * qv;
                    }
                }
                for (; j < vk; ++j) {
                    uint8_t bv = q_blk[j >> 1];
                    int qv = (j & 1) ? ((bv >> 4) & 0x0F) : (bv & 0x0F);
                    acc += am[k0 + j] * ((float)qv - zp);
                }
                total += sc * acc;
            }
            py[m * (size_t)N + (size_t)n] = total;
        }
    }
    return 1;
#endif
}

struct CrtNbitsInt8Cfg {
    size_t M;
    int K;
    int N;
    int block_size;
    int bits;
    int n_blocks;
    int blob_size;
    int dt_a;
    int dt_s;
    int dt_zp;
    int dt_b;
    int dt_y;
    int has_zp;
    int has_bias;
    size_t zp_size;
};

CRT_HOST_DEVICE static inline int32_t crt_dp4a_s8(int32_t w_pack, int32_t a_pack, int32_t acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(w_pack, a_pack, acc);
#else
    const int8_t* wp = (const int8_t*)&w_pack;
    const int8_t* ap = (const int8_t*)&a_pack;
    return acc + (int32_t)wp[0] * (int32_t)ap[0] + (int32_t)wp[1] * (int32_t)ap[1] +
           (int32_t)wp[2] * (int32_t)ap[2] + (int32_t)wp[3] * (int32_t)ap[3];
#endif
}

CRT_HOST_DEVICE static void crt_eval_nbits_int8_row(
    size_t m, int n, const CrtNbitsInt8Cfg& cfg,
    const void* da, const uint8_t* dq, const void* ds, const void* dzp, const void* db, void* dy
) {
    float total = cfg.has_bias ? (float)crt_read_as_double(db, cfg.dt_b, (size_t)n) : 0.0f;
    const uint8_t* q_n = dq + (size_t)n * (size_t)cfg.n_blocks * (size_t)cfg.blob_size;
    size_t a_base = m * (size_t)cfg.K;
    int def_zp = (cfg.bits == 4) ? 8 : 128;
    size_t total_blks = (size_t)cfg.N * (size_t)cfg.n_blocks;
    size_t packed_cols = (size_t)((cfg.n_blocks + 1) / 2);

    int8_t aq_buf[128];
    for (int blk = 0; blk < cfg.n_blocks; ++blk) {
        int k0 = blk * cfg.block_size;
        int vk = (k0 + cfg.block_size <= cfg.K) ? cfg.block_size : (cfg.K - k0);
        int step_lim = vk <= 128 ? vk : 128;

        float amax = 0.0f;
        for (int j = 0; j < step_lim; ++j) {
            float av = fabsf((float)crt_read_as_double(da, cfg.dt_a, a_base + (size_t)(k0 + j)));
            if (av > amax) amax = av;
        }
        if (amax <= 1e-30f) continue;

        float a_sc = amax / 127.0f;
        float inv_a_sc = 127.0f / amax;
        int32_t a_sum = 0;
        for (int j = 0; j < step_lim; ++j) {
            float v = (float)crt_read_as_double(da, cfg.dt_a, a_base + (size_t)(k0 + j)) * inv_a_sc;
            int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            if (iv > 127) iv = 127;
            if (iv < -127) iv = -127;
            aq_buf[j] = (int8_t)iv;
            a_sum += iv;
        }
        for (int j = step_lim; j < ((step_lim + 3) & ~3); ++j) aq_buf[j] = 0;

        const uint8_t* q_blk = q_n + (size_t)blk * (size_t)cfg.blob_size;
        float w_sc = (float)crt_read_as_double(ds, cfg.dt_s, (size_t)n * (size_t)cfg.n_blocks + (size_t)blk);
        int zp = def_zp;
        if (cfg.has_zp && dzp && cfg.zp_size > 0) {
            if (cfg.bits == 4 && cfg.dt_zp == DTYPE_UINT8 && cfg.zp_size == (size_t)cfg.N * packed_cols && cfg.zp_size != total_blks) {
                uint8_t bv = ((const uint8_t*)dzp)[(size_t)n * packed_cols + (size_t)(blk >> 1)];
                zp = (int)((blk & 1) ? ((bv >> 4) & 0x0FU) : (bv & 0x0FU));
            } else {
                size_t zi = (size_t)n * (size_t)cfg.n_blocks + (size_t)blk;
                if (zi < cfg.zp_size) zp = (int)rint(crt_read_as_double(dzp, cfg.dt_zp, zi));
            }
        }

        int32_t dot_i32 = 0;
        if (cfg.bits == 4) {
            int j = 0;
            for (; j + 4 <= step_lim; j += 4) {
                uint8_t b0 = q_blk[(j + 0) >> 1];
                uint8_t b1 = q_blk[(j + 2) >> 1];
                int8_t w4[4] = {
                    (int8_t)(b0 & 0x0F),
                    (int8_t)((b0 >> 4) & 0x0F),
                    (int8_t)(b1 & 0x0F),
                    (int8_t)((b1 >> 4) & 0x0F)
                };
                int32_t wp = 0, ap = 0;
                memcpy(&wp, w4, 4);
                memcpy(&ap, aq_buf + j, 4);
                dot_i32 = crt_dp4a_s8(wp, ap, dot_i32);
            }
            for (; j < step_lim; ++j) {
                uint8_t bv = q_blk[j >> 1];
                int qv = (j & 1) ? ((bv >> 4) & 0x0F) : (bv & 0x0F);
                dot_i32 += qv * (int32_t)aq_buf[j];
            }
            dot_i32 -= zp * a_sum;
        } else {
            for (int j = 0; j < step_lim; ++j) {
                dot_i32 += ((int32_t)q_blk[j] - zp) * (int32_t)aq_buf[j];
            }
        }
        total += (a_sc * w_sc) * (float)dot_i32;
    }
    crt_write_from_double(dy, cfg.dt_y, m * (size_t)cfg.N + (size_t)n, (double)total);
}

#if defined(__CUDACC__)
CRT_GLOBAL static void crt_nbits_w4a8_warp_dp4a_kernel(
    size_t total_out, CrtNbitsInt8Cfg cfg,
    const void* da, const uint8_t* dq, const void* ds, const void* dzp, const void* db, void* dy
) {
    int warp_global = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) >> 5;
    int lane = (int)threadIdx.x & 31;
    if ((size_t)warp_global >= total_out) return;
    size_t m = (size_t)warp_global / (size_t)cfg.N;
    int n = (int)((size_t)warp_global % (size_t)cfg.N);

    float total = (lane == 0 && cfg.has_bias) ? (float)crt_read_as_double(db, cfg.dt_b, (size_t)n) : 0.0f;
    const uint8_t* q_n = dq + (size_t)n * (size_t)cfg.n_blocks * (size_t)cfg.blob_size;
    size_t a_base = m * (size_t)cfg.K;
    int def_zp = (cfg.bits == 4) ? 8 : 128;
    size_t total_blks = (size_t)cfg.N * (size_t)cfg.n_blocks;
    size_t packed_cols = (size_t)((cfg.n_blocks + 1) / 2);

    for (int blk = lane; blk < cfg.n_blocks; blk += 32) {
        int k0 = blk * cfg.block_size;
        int vk = (k0 + cfg.block_size <= cfg.K) ? cfg.block_size : (cfg.K - k0);
        int step_lim = vk <= 128 ? vk : 128;
        float amax = 0.0f;
        for (int j = 0; j < step_lim; ++j) {
            float av = fabsf((float)crt_read_as_double(da, cfg.dt_a, a_base + (size_t)(k0 + j)));
            if (av > amax) amax = av;
        }
        if (amax <= 1e-30f) continue;
        float a_sc = amax / 127.0f;
        float inv_a_sc = 127.0f / amax;
        int8_t aq_buf[128];
        int32_t a_sum = 0;
        for (int j = 0; j < step_lim; ++j) {
            float v = (float)crt_read_as_double(da, cfg.dt_a, a_base + (size_t)(k0 + j)) * inv_a_sc;
            int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
            aq_buf[j] = (int8_t)iv;
            a_sum += iv;
        }
        for (int j = step_lim; j < ((step_lim + 3) & ~3); ++j) aq_buf[j] = 0;

        const uint8_t* q_blk = q_n + (size_t)blk * (size_t)cfg.blob_size;
        float w_sc = (float)crt_read_as_double(ds, cfg.dt_s, (size_t)n * (size_t)cfg.n_blocks + (size_t)blk);
        int zp = def_zp;
        if (cfg.has_zp && dzp && cfg.zp_size > 0) {
            if (cfg.bits == 4 && cfg.dt_zp == DTYPE_UINT8 && cfg.zp_size == (size_t)cfg.N * packed_cols && cfg.zp_size != total_blks) {
                uint8_t bv = ((const uint8_t*)dzp)[(size_t)n * packed_cols + (size_t)(blk >> 1)];
                zp = (int)((blk & 1) ? ((bv >> 4) & 0x0FU) : (bv & 0x0FU));
            } else {
                size_t zi = (size_t)n * (size_t)cfg.n_blocks + (size_t)blk;
                if (zi < cfg.zp_size) zp = (int)rint(crt_read_as_double(dzp, cfg.dt_zp, zi));
            }
        }
        int32_t dot_i32 = 0;
        if (cfg.bits == 4) {
            int j = 0;
            for (; j + 8 <= step_lim; j += 8) {
                uint32_t w32 = 0;
                memcpy(&w32, q_blk + (j >> 1), 4);
                int8_t w0[4] = {(int8_t)(w32 & 0xFU), (int8_t)((w32 >> 4) & 0xFU), (int8_t)((w32 >> 8) & 0xFU), (int8_t)((w32 >> 12) & 0xFU)};
                int8_t w1[4] = {(int8_t)((w32 >> 16) & 0xFU), (int8_t)((w32 >> 20) & 0xFU), (int8_t)((w32 >> 24) & 0xFU), (int8_t)((w32 >> 28) & 0xFU)};
                int32_t wp0 = 0, wp1 = 0, ap0 = 0, ap1 = 0;
                memcpy(&wp0, w0, 4); memcpy(&wp1, w1, 4);
                memcpy(&ap0, aq_buf + j, 4); memcpy(&ap1, aq_buf + j + 4, 4);
                dot_i32 = crt_dp4a_s8(wp0, ap0, dot_i32);
                dot_i32 = crt_dp4a_s8(wp1, ap1, dot_i32);
            }
            for (; j < step_lim; ++j) {
                uint8_t bv = q_blk[j >> 1];
                int qv = (j & 1) ? ((bv >> 4) & 0x0F) : (bv & 0x0F);
                dot_i32 += qv * (int32_t)aq_buf[j];
            }
            dot_i32 -= zp * a_sum;
        } else {
            int j = 0;
            for (; j + 4 <= step_lim; j += 4) {
                uint32_t u32 = 0;
                memcpy(&u32, q_blk + j, 4);
                int8_t ws[4] = {(int8_t)((int)(u32 & 0xFFU) - 128), (int8_t)((int)((u32 >> 8) & 0xFFU) - 128),
                                (int8_t)((int)((u32 >> 16) & 0xFFU) - 128), (int8_t)((int)((u32 >> 24) & 0xFFU) - 128)};
                int32_t wp = 0, ap = 0;
                memcpy(&wp, ws, 4); memcpy(&ap, aq_buf + j, 4);
                dot_i32 = crt_dp4a_s8(wp, ap, dot_i32);
            }
            for (; j < step_lim; ++j) dot_i32 += ((int32_t)q_blk[j] - 128) * (int32_t)aq_buf[j];
            dot_i32 += (128 - zp) * a_sum;
        }
        total += (a_sc * w_sc) * (float)dot_i32;
    }
    for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xffffffffU, total, off);
    if (lane == 0) crt_write_from_double(dy, cfg.dt_y, (size_t)warp_global, (double)total);
}
#endif

#if defined(__CUDACC__)
CRT_GLOBAL static void crt_nbits_int8_kernel(
    size_t total, CrtNbitsInt8Cfg cfg,
    const void* da, const uint8_t* dq, const void* ds, const void* dzp, const void* db, void* dy
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total) return;
    size_t m = idx / (size_t)cfg.N;
    int n = (int)(idx % (size_t)cfg.N);
    crt_eval_nbits_int8_row(m, n, cfg, da, dq, ds, dzp, db, dy);
}
#endif


#if defined(__CUDACC__)
CRT_GLOBAL static void crt_nbits_w4a8_cpasync_swar_kernel(
    CrtNbitsInt8Cfg cfg, int is_q4k,
    const void* da, const uint8_t* dq, const void* ds, const void* dzp, const void* db, void* dy
) {
    __shared__ int32_t sm_aq_even[36];
    __shared__ int32_t sm_aq_odd[36];
    __shared__ float sm_asc[8];
    __shared__ int32_t sm_asum[8];
    __shared__ alignas(16) uint8_t sm_wq[2][8][144];

    int warp_id = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    size_t m = (size_t)blockIdx.y;
    int n_col = (int)blockIdx.x * 8 + warp_id;
    if (m >= cfg.M) return;

    int n_sup = (cfg.K + 255) / 256;
    float total = (lane == 0 && n_col < cfg.N && cfg.has_bias && db)
        ? (float)crt_read_as_double(db, cfg.dt_b, (size_t)n_col)
        : 0.0f;

    auto prefetch_weights = [&](int stg, int sp) {
        uint8_t* dst = sm_wq[stg][warp_id];
        if (n_col < cfg.N && sp < n_sup) {
            if (is_q4k) {
                const uint8_t* q_src = dq + ((size_t)n_col * (size_t)n_sup + (size_t)sp) * 128U;
                const uint8_t* s_src = (const uint8_t*)ds + ((size_t)n_col * (size_t)n_sup + (size_t)sp) * 16U;
                if (lane < 8) {
                    bool aligned = ((((uintptr_t)q_src) & 15U) == 0U);
                    if (aligned) {
                        crt_cp_async16(dst + lane * 16, q_src + lane * 16, true);
                    } else {
                        memcpy(dst + lane * 16, q_src + lane * 16, 16);
                    }
                } else if (lane == 8) {
                    if ((((uintptr_t)s_src) & 15U) == 0U) {
                        crt_cp_async16(dst + 128, s_src, true);
                    } else {
                        memcpy(dst + 128, s_src, 16);
                    }
                }
            } else {
                int k_base = sp * 256;
                int rem_k = cfg.K - k_base;
                int bytes_valid = (rem_k >= 256) ? 128 : ((rem_k > 0) ? ((rem_k + 1) >> 1) : 0);
                size_t byte_off = (size_t)n_col * (size_t)cfg.n_blocks * (size_t)cfg.blob_size + (size_t)(sp * 128);
                const uint8_t* q_src = dq + byte_off;
                if (lane < 8) {
                    int chunk_off = lane * 16;
                    if (chunk_off + 16 <= bytes_valid && ((((uintptr_t)(q_src + chunk_off)) & 15U) == 0U)) {
                        crt_cp_async16(dst + chunk_off, q_src + chunk_off, true);
                    } else {
                        for (int b = 0; b < 16; ++b) {
                            dst[chunk_off + b] = (chunk_off + b < bytes_valid) ? q_src[chunk_off + b] : 0U;
                        }
                    }
                }
            }
        } else if (lane < 9) {
            memset(dst + lane * 16, 0, 16);
        }
        crt_cp_async_commit();
    };

    if (n_sup > 0) {
        prefetch_weights(0, 0);
    }

    size_t a_row_base = m * (size_t)cfg.K;
    size_t packed_cols = (size_t)((cfg.n_blocks + 1) / 2);
    size_t total_blks = (size_t)cfg.N * (size_t)cfg.n_blocks;

    for (int sp = 0; sp < n_sup; ++sp) {
        if (sp + 1 < n_sup) {
            prefetch_weights((sp + 1) & 1, sp + 1);
        }

        __shared__ float sm_amax[8];
        int sb = warp_id;
        int k0 = sp * 256 + sb * 32;
        float aval = (k0 + lane < cfg.K) ? (float)crt_read_as_double(da, cfg.dt_a, a_row_base + (size_t)(k0 + lane)) : 0.0f;
        float amax = fabsf(aval);
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, off));
        }
        if (lane == 0) sm_amax[sb] = amax;
        __syncthreads();
        int act_grp = is_q4k ? 1 : ((cfg.block_size >= 128) ? 4 : ((cfg.block_size >= 64) ? 2 : 1));
        int grp_base = (sb / act_grp) * act_grp;
        float blk_amax = 0.0f;
        for (int g = 0; g < act_grp; ++g) {
            if (sm_amax[grp_base + g] > blk_amax) blk_amax = sm_amax[grp_base + g];
        }
        float a_sc = (blk_amax > 1e-30f) ? (blk_amax / 127.0f) : 0.0f;
        float inv_a = (blk_amax > 1e-30f) ? (127.0f / blk_amax) : 0.0f;
        int iv = 0;
        if (a_sc > 0.0f && (k0 + lane < cfg.K)) {
            float qf = aval * inv_a;
            iv = (int)(qf >= 0.0f ? (qf + 0.5f) : (qf - 0.5f));
            iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
        }
        int asum = iv;
        for (int off = 16; off > 0; off >>= 1) {
            asum += __shfl_down_sync(0xffffffffU, asum, off);
        }
        if (lane == 0) {
            sm_asc[sb] = a_sc;
            sm_asum[sb] = asum;
        }
        int grp8 = lane >> 3;
        int sub8 = lane & 7;
        uint32_t byte_u = (uint32_t)(uint8_t)(int8_t)iv;
        uint32_t even_part = ((sub8 & 1) == 0) ? (byte_u << ((sub8 >> 1) * 8)) : 0U;
        uint32_t odd_part = ((sub8 & 1) == 1) ? (byte_u << ((sub8 >> 1) * 8)) : 0U;
        for (int off = 4; off > 0; off >>= 1) {
            even_part |= __shfl_xor_sync(0xffffffffU, even_part, off);
            odd_part |= __shfl_xor_sync(0xffffffffU, odd_part, off);
        }
        if (sub8 == 0) {
            int v8_idx = sb * 4 + grp8;
            sm_aq_even[v8_idx] = (int32_t)even_part;
            sm_aq_odd[v8_idx] = (int32_t)odd_part;
        }

        if (sp + 1 < n_sup) crt_cp_async_wait_one();
        else crt_cp_async_wait_all();
        __syncthreads();

        if (n_col < cfg.N && lane < 32) {
            const uint8_t* w_stg = sm_wq[sp & 1][warp_id];
            int my_sb = lane >> 2;
            int k_sub = sp * 256 + my_sb * 32;
            float lane_contrib = 0.0f;
            if (k_sub < cfg.K && sm_asc[my_sb] > 0.0f) {
                uint32_t w32 = 0;
                memcpy(&w32, w_stg + lane * 4, 4);
                int32_t wp_even = (int32_t)(w32 & 0x0F0F0F0FU);
                int32_t wp_odd = (int32_t)((w32 >> 4) & 0x0F0F0F0FU);
                int32_t dot_i32 = crt_dp4a_s8(wp_even, sm_aq_even[lane], 0);
                dot_i32 = crt_dp4a_s8(wp_odd, sm_aq_odd[lane], dot_i32);

                if (is_q4k) {
                    float eff_sc[8], eff_min[8];
                    crt_q4k_decode_header(w_stg + 128, eff_sc, eff_min);
                    lane_contrib = sm_asc[my_sb] * eff_sc[my_sb] * (float)dot_i32;
                    if ((lane & 3) == 0) {
                        lane_contrib -= sm_asc[my_sb] * eff_min[my_sb] * (float)sm_asum[my_sb];
                    }
                } else {
                    int blk = k_sub / cfg.block_size;
                    float w_sc = (float)crt_read_as_double(ds, cfg.dt_s, (size_t)n_col * (size_t)cfg.n_blocks + (size_t)blk);
                    int zp = 8;
                    if (cfg.has_zp && dzp && cfg.zp_size > 0) {
                        if (cfg.dt_zp == DTYPE_UINT8 && cfg.zp_size == (size_t)cfg.N * packed_cols && cfg.zp_size != total_blks) {
                            uint8_t bv = ((const uint8_t*)dzp)[(size_t)n_col * packed_cols + (size_t)(blk >> 1)];
                            zp = (int)((blk & 1) ? ((bv >> 4) & 0x0FU) : (bv & 0x0FU));
                        } else {
                            size_t zi = (size_t)n_col * (size_t)cfg.n_blocks + (size_t)blk;
                            if (zi < cfg.zp_size) zp = (int)rint(crt_read_as_double(dzp, cfg.dt_zp, zi));
                        }
                    }
                    lane_contrib = (sm_asc[my_sb] * w_sc) * (float)dot_i32;
                    if ((lane & 3) == 0) {
                        lane_contrib -= (sm_asc[my_sb] * w_sc) * (float)(zp * sm_asum[my_sb]);
                    }
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                lane_contrib += __shfl_down_sync(0xffffffffU, lane_contrib, off);
            }
            if (lane == 0) total += lane_contrib;
        }
        __syncthreads();
    }

    if (n_col < cfg.N && lane == 0) {
        crt_write_from_double(dy, cfg.dt_y, m * (size_t)cfg.N + (size_t)n_col, (double)total);
    }
}

CRT_GLOBAL static void crt_nbits_q4k_cpasync_f32_kernel(
    size_t M, int K, int N, int dt_a, int dt_b, int has_bias, int dt_y,
    const void* da, const uint8_t* dq, const uint8_t* ds, const void* db, void* dy
) {
    __shared__ float sm_a[260];
    __shared__ float sm_asum[8];
    __shared__ alignas(16) uint8_t sm_wq[2][8][144];

    int warp_id = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    size_t m = (size_t)blockIdx.y;
    int n_col = (int)blockIdx.x * 8 + warp_id;
    if (m >= M) return;

    int n_sup = (K + 255) / 256;
    float total = (lane == 0 && n_col < N && has_bias && db) ? (float)crt_read_as_double(db, dt_b, (size_t)n_col) : 0.0f;

    auto prefetch_q4k = [&](int stg, int sp) {
        uint8_t* dst = sm_wq[stg][warp_id];
        if (n_col < N && sp < n_sup) {
            const uint8_t* q_src = dq + ((size_t)n_col * (size_t)n_sup + (size_t)sp) * 128U;
            const uint8_t* s_src = ds + ((size_t)n_col * (size_t)n_sup + (size_t)sp) * 16U;
            if (lane < 8) {
                if ((((uintptr_t)q_src) & 15U) == 0U) crt_cp_async16(dst + lane * 16, q_src + lane * 16, true);
                else memcpy(dst + lane * 16, q_src + lane * 16, 16);
            } else if (lane == 8) {
                if ((((uintptr_t)s_src) & 15U) == 0U) crt_cp_async16(dst + 128, s_src, true);
                else memcpy(dst + 128, s_src, 16);
            }
        } else if (lane < 9) {
            memset(dst + lane * 16, 0, 16);
        }
        crt_cp_async_commit();
    };

    if (n_sup > 0) prefetch_q4k(0, 0);

    size_t a_base = m * (size_t)K;
    for (int sp = 0; sp < n_sup; ++sp) {
        if (sp + 1 < n_sup) prefetch_q4k((sp + 1) & 1, sp + 1);

        int idx = (int)threadIdx.x;
        float av = (sp * 256 + idx < K) ? (float)crt_read_as_double(da, dt_a, a_base + (size_t)(sp * 256 + idx)) : 0.0f;
        sm_a[idx] = av;
        float sub_s = av;
        for (int off = 16; off > 0; off >>= 1) sub_s += __shfl_down_sync(0xffffffffU, sub_s, off);
        if (lane == 0) sm_asum[warp_id] = sub_s;

        if (sp + 1 < n_sup) crt_cp_async_wait_one();
        else crt_cp_async_wait_all();
        __syncthreads();

        if (n_col < N) {
            const uint8_t* w_stg = sm_wq[sp & 1][warp_id];
            float eff_sc[8], eff_min[8];
            crt_q4k_decode_header(w_stg + 128, eff_sc, eff_min);
            int my_sb = lane >> 2;
            int a_off = lane * 8;
            uint32_t w32 = 0;
            memcpy(&w32, w_stg + lane * 4, 4);
            float dot = 0.0f;
            for (int u = 0; u < 8; ++u) {
                float qv = (float)((w32 >> (u * 4)) & 0x0FU);
                dot = fmaf(sm_a[a_off + u], qv, dot);
            }
            float contrib = eff_sc[my_sb] * dot;
            if ((lane & 3) == 0) contrib -= eff_min[my_sb] * sm_asum[my_sb];
            for (int off = 16; off > 0; off >>= 1) contrib += __shfl_down_sync(0xffffffffU, contrib, off);
            if (lane == 0) total += contrib;
        }
        __syncthreads();
    }

    if (n_col < N && lane == 0) {
        crt_write_from_double(dy, dt_y, m * (size_t)N + (size_t)n_col, (double)total);
    }
}

CRT_GLOBAL static void crt_nbits_w4a8_int8_tc_mma_kernel(
    CrtNbitsInt8Cfg cfg, int qkind,
    const void* da, const uint8_t* dq, const void* ds, const void* dzp, const void* db, void* dy
);
#endif

extern "C" void matmul_nbits_q4k_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
) {
    if (!A || !B_quant || !scales || !Y || !A->data || !B_quant->data || !scales->data || !Y->data) return;
    if (A->ndim < 1 || Y->ndim < 1 || A->shape[A->ndim - 1] != K || Y->shape[Y->ndim - 1] != N) return;
    size_t M = A->size / (size_t)K;
    if (M == 0 || Y->size != M * (size_t)N) return;
    int has_bias = (bias && bias->data && bias->size >= (size_t)N) ? 1 : 0;
    int dt_b = has_bias ? (int)bias->dtype : DTYPE_FLOAT32;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* da = crt_upload_input(0, A);
    const uint8_t* dq = (const uint8_t*)crt_upload_input(1, B_quant);
    const uint8_t* ds = (const uint8_t*)crt_upload_input(2, scales);
    const void* db = has_bias ? crt_upload_input(3, bias) : nullptr;
    void* dy = crt_prepare_output(4, Y);
    if (!da || !dq || !ds || !dy) return;

#if defined(__CUDACC__)
    dim3 grid((unsigned int)((N + 7) / 8), (unsigned int)M, 1U);
    crt_nbits_q4k_cpasync_f32_kernel<<<grid, 256, 0, crt_orin_stream(ws)>>>(
        M, K, N, (int)A->dtype, dt_b, has_bias, (int)Y->dtype, da, dq, ds, db, dy
    );
#else
    int n_sup = (K + 255) / 256;
    for (size_t m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double total = has_bias ? crt_read_as_double(db, dt_b, (size_t)n) : 0.0;
            const uint8_t* q_n = dq + (size_t)n * (size_t)n_sup * 128U;
            const uint8_t* s_n = ds + (size_t)n * (size_t)n_sup * 16U;
            for (int sp = 0; sp < n_sup; ++sp) {
                float eff_sc[8], eff_min[8];
                crt_q4k_decode_header(s_n + (size_t)sp * 16U, eff_sc, eff_min);
                const uint8_t* q_sp = q_n + (size_t)sp * 128U;
                for (int sb = 0; sb < 8; ++sb) {
                    int k0 = sp * 256 + sb * 32;
                    if (k0 >= K) break;
                    int vk = (k0 + 32 <= K) ? 32 : (K - k0);
                    const uint8_t* q_sb = q_sp + (size_t)sb * 16U;
                    for (int j = 0; j < vk; ++j) {
                        uint8_t bv = q_sb[j >> 1];
                        int qv = (j & 1) ? ((bv >> 4) & 0x0F) : (bv & 0x0F);
                        double wv = (double)eff_sc[sb] * (double)qv - (double)eff_min[sb];
                        total += crt_read_as_double(da, (int)A->dtype, m * (size_t)K + (size_t)(k0 + j)) * wv;
                    }
                }
            }
            crt_write_from_double(dy, (int)Y->dtype, m * (size_t)N + (size_t)n, total);
        }
    }
#endif
    crt_download_output(Y, dy);
}

extern "C" void matmul_nbits_q4k_int8_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
) {
    if (!A || !B_quant || !scales || !Y || !A->data || !B_quant->data || !scales->data || !Y->data) return;
    if (A->ndim < 1 || Y->ndim < 1 || A->shape[A->ndim - 1] != K || Y->shape[Y->ndim - 1] != N) return;
    size_t M = A->size / (size_t)K;
    if (M == 0 || Y->size != M * (size_t)N) return;
    int has_bias = (bias && bias->data && bias->size >= (size_t)N) ? 1 : 0;

    CrtNbitsInt8Cfg cfg{};
    cfg.M = M; cfg.K = K; cfg.N = N;
    cfg.block_size = 256; cfg.bits = 4;
    cfg.n_blocks = (K + 255) / 256; cfg.blob_size = 128;
    cfg.dt_a = A->dtype; cfg.dt_s = scales->dtype;
    cfg.dt_zp = DTYPE_UINT8; cfg.dt_b = has_bias ? bias->dtype : DTYPE_FLOAT32;
    cfg.dt_y = Y->dtype; cfg.has_zp = 0; cfg.has_bias = has_bias; cfg.zp_size = 0;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* da = crt_upload_input(0, A);
    const uint8_t* dq = (const uint8_t*)crt_upload_input(1, B_quant);
    const void* ds = crt_upload_input(2, scales);
    const void* db = has_bias ? crt_upload_input(3, bias) : nullptr;
    void* dy = crt_prepare_output(4, Y);
    if (!da || !dq || !ds || !dy) return;

#if defined(__CUDACC__)
    if (M >= 16 && (K % 32 == 0)) {
        dim3 grid((unsigned int)((N + 7) / 8), (unsigned int)((M + 15) / 16), 1U);
        crt_nbits_w4a8_int8_tc_mma_kernel<<<grid, 32, 0, crt_orin_stream(ws)>>>(
            cfg, 1, da, dq, ds, nullptr, db, dy
        );
    } else {
        dim3 grid((unsigned int)((N + 7) / 8), (unsigned int)M, 1U);
        crt_nbits_w4a8_cpasync_swar_kernel<<<grid, 256, 0, crt_orin_stream(ws)>>>(
            cfg, 1, da, dq, ds, nullptr, db, dy
        );
    }
#else
    int n_sup = cfg.n_blocks;
    for (size_t m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float total = has_bias ? (float)crt_read_as_double(db, cfg.dt_b, (size_t)n) : 0.0f;
            const uint8_t* q_n = dq + (size_t)n * (size_t)n_sup * 128U;
            const uint8_t* s_n = (const uint8_t*)ds + (size_t)n * (size_t)n_sup * 16U;
            for (int sp = 0; sp < n_sup; ++sp) {
                float eff_sc[8], eff_min[8];
                crt_q4k_decode_header(s_n + (size_t)sp * 16U, eff_sc, eff_min);
                const uint8_t* q_sp = q_n + (size_t)sp * 128U;
                for (int sb = 0; sb < 8; ++sb) {
                    int k0 = sp * 256 + sb * 32;
                    if (k0 >= K) break;
                    int vk = (k0 + 32 <= K) ? 32 : (K - k0);
                    float amax = 0.0f;
                    for (int j = 0; j < vk; ++j) {
                        float av = fabsf((float)crt_read_as_double(da, cfg.dt_a, m * (size_t)K + (size_t)(k0 + j)));
                        if (av > amax) amax = av;
                    }
                    if (amax <= 1e-30f) continue;
                    float a_sc = amax / 127.0f, inv_a = 127.0f / amax;
                    int8_t aq[32] = {0};
                    int32_t asum = 0;
                    for (int j = 0; j < vk; ++j) {
                        float v = (float)crt_read_as_double(da, cfg.dt_a, m * (size_t)K + (size_t)(k0 + j)) * inv_a;
                        int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
                        iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
                        aq[j] = (int8_t)iv;
                        asum += iv;
                    }
                    const uint8_t* q_sb = q_sp + (size_t)sb * 16U;
                    int32_t dot = 0;
                    for (int j = 0; j < vk; ++j) {
                        uint8_t bv = q_sb[j >> 1];
                        int qv = (j & 1) ? ((bv >> 4) & 0x0F) : (bv & 0x0F);
                        dot += qv * (int32_t)aq[j];
                    }
                    total += a_sc * (eff_sc[sb] * (float)dot - eff_min[sb] * (float)asum);
                }
            }
            crt_write_from_double(dy, cfg.dt_y, m * (size_t)N + (size_t)n, (double)total);
        }
    }
#endif
    crt_download_output(Y, dy);
}


CRT_HOST_DEVICE static inline int8_t crt_iq4nl_lut(uint8_t idx) {
    static const int8_t tbl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    return tbl[idx & 0x0FU];
}

CRT_HOST_DEVICE static inline void crt_q3k_decode_header(const uint8_t* hdr14, float eff_sc[16]) {
    uint16_t db = (uint16_t)hdr14[12] | ((uint16_t)hdr14[13] << 8);
    float d = crt_q4k_fp16_to_f32(db);
    for (int j = 0; j < 4; ++j) {
        uint8_t h = hdr14[8 + j];
        eff_sc[j] = d * (float)((int)((hdr14[j] & 0x0FU) | (((h >> 0) & 3U) << 4)) - 32);
        eff_sc[j + 4] = d * (float)((int)((hdr14[4 + j] & 0x0FU) | (((h >> 2) & 3U) << 4)) - 32);
        eff_sc[j + 8] = d * (float)((int)(((hdr14[j] >> 4) & 0x0FU) | (((h >> 4) & 3U) << 4)) - 32);
        eff_sc[j + 12] = d * (float)((int)(((hdr14[4 + j] >> 4) & 0x0FU) | (((h >> 6) & 3U) << 4)) - 32);
    }
}

CRT_HOST_DEVICE static inline int8_t crt_q3k_unpack_q3(const uint8_t* qb96, int off) {
    int hf = off >> 7;
    int rem = off & 127;
    int grp = rem >> 5;
    int l = rem & 31;
    uint8_t low2 = (qb96[hf * 32 + l] >> (grp * 2)) & 3U;
    uint8_t hbit = (qb96[64 + l] >> (hf * 4 + grp)) & 1U;
    return (int8_t)((int)(low2 | (hbit << 2)) - 4);
}

#if defined(__CUDACC__)
__device__ __forceinline__ static void crt_mma_m16n8k32_s8(
    int32_t d[4], const uint32_t a[4], const uint32_t b[2], const int32_t c[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
#else
    d[0] = crt_dp4a_s8((int32_t)a[0], (int32_t)b[0], c[0]);
    d[1] = crt_dp4a_s8((int32_t)a[1], (int32_t)b[0], c[1]);
    d[2] = crt_dp4a_s8((int32_t)a[2], (int32_t)b[1], c[2]);
    d[3] = crt_dp4a_s8((int32_t)a[3], (int32_t)b[1], c[3]);
#endif
}

__device__ static inline void crt_run_warp_mma_s8_tile(
    int lane, const int8_t sm_a_i8[16][40], const int8_t sm_b_i8[8][40], int32_t sm_c_tile[16][12]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int gid = lane >> 2;
    int tid_in_g = lane & 3;
    uint32_t frag_a[4];
    uint32_t frag_b[2];
    memcpy(&frag_a[0], &sm_a_i8[gid][tid_in_g * 4], 4);
    memcpy(&frag_a[1], &sm_a_i8[gid + 8][tid_in_g * 4], 4);
    memcpy(&frag_a[2], &sm_a_i8[gid][16 + tid_in_g * 4], 4);
    memcpy(&frag_a[3], &sm_a_i8[gid + 8][16 + tid_in_g * 4], 4);
    memcpy(&frag_b[0], &sm_b_i8[gid][tid_in_g * 4], 4);
    memcpy(&frag_b[1], &sm_b_i8[gid][16 + tid_in_g * 4], 4);
    int32_t zero_c[4] = {0, 0, 0, 0};
    int32_t frag_d[4];
    crt_mma_m16n8k32_s8(frag_d, frag_a, frag_b, zero_c);
    sm_c_tile[gid][tid_in_g * 2 + 0] = frag_d[0];
    sm_c_tile[gid][tid_in_g * 2 + 1] = frag_d[1];
    sm_c_tile[gid + 8][tid_in_g * 2 + 0] = frag_d[2];
    sm_c_tile[gid + 8][tid_in_g * 2 + 1] = frag_d[3];
#else
    if (lane < 8) {
        for (int r = 0; r < 16; ++r) {
            int32_t dot = 0;
            for (int j = 0; j < 32; j += 4) {
                int32_t pa = 0, pb = 0;
                memcpy(&pa, &sm_a_i8[r][j], 4);
                memcpy(&pb, &sm_b_i8[lane][j], 4);
                dot = crt_dp4a_s8(pa, pb, dot);
            }
            sm_c_tile[r][lane] = dot;
        }
    }
#endif
}

CRT_GLOBAL static void crt_nbits_w4a8_int8_tc_mma_kernel(
    CrtNbitsInt8Cfg cfg, int qkind,
    const void* da, const uint8_t* dq, const void* ds, const void* dzp, const void* db, void* dy
) {
    __shared__ alignas(16) int8_t sm_a_i8[16][40];
    __shared__ alignas(16) int8_t sm_b_i8[8][40];
    __shared__ float sm_a_sc[16];
    __shared__ int32_t sm_a_sum[16];
    __shared__ float sm_b_sc[8];
    __shared__ float sm_b_min[8];
    __shared__ float sm_b_sc2[8];
    __shared__ int32_t sm_c_tile[16][12];

    int lane = (int)threadIdx.x & 31;
    int tile_m = (int)blockIdx.y * 16;
    int tile_n = (int)blockIdx.x * 8;
    if (tile_m >= (int)cfg.M || tile_n >= cfg.N) return;

    float out_acc[16] = {0.0f};
    if (lane < 8 && (tile_n + lane) < cfg.N && cfg.has_bias && db) {
        float bv = (float)crt_read_as_double(db, cfg.dt_b, (size_t)(tile_n + lane));
        for (int r = 0; r < 16; ++r) out_acc[r] = bv;
    }

    int n_sup = (cfg.K + 255) / 256;
    int n_blk32 = (cfg.K + 31) / 32;
    size_t packed_cols = (size_t)((cfg.n_blocks + 1) / 2);
    size_t total_blks = (size_t)cfg.N * (size_t)cfg.n_blocks;

    for (int k0 = 0; k0 < cfg.K; k0 += 32) {
        int vk = (k0 + 32 <= cfg.K) ? 32 : (cfg.K - k0);
        for (int r = lane; r < 16; r += 32) {
            int gm = tile_m + r;
            float amax = 0.0f;
            if (gm < (int)cfg.M) {
                for (int j = 0; j < vk; ++j) {
                    float av = fabsf((float)crt_read_as_double(da, cfg.dt_a, (size_t)gm * (size_t)cfg.K + (size_t)(k0 + j)));
                    if (av > amax) amax = av;
                }
            }
            float asc = (amax > 1e-16f) ? (amax / 127.0f) : 0.0f;
            float inv = (amax > 1e-16f) ? (127.0f / amax) : 0.0f;
            int32_t asum = 0;
            for (int j = 0; j < 32; ++j) {
                int iv = 0;
                if (gm < (int)cfg.M && j < vk && asc > 0.0f) {
                    float qf = (float)crt_read_as_double(da, cfg.dt_a, (size_t)gm * (size_t)cfg.K + (size_t)(k0 + j)) * inv;
                    iv = (int)lrintf(qf);
                    iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
                }
                sm_a_i8[r][j] = (int8_t)iv;
                asum += iv;
            }
            sm_a_sc[r] = asc;
            sm_a_sum[r] = asum;
        }

        if (qkind == 2) {
            if (lane < 8) {
                int gn = tile_n + lane;
                float sc0 = 0.0f, sc1 = 0.0f;
                for (int j = 0; j < 32; ++j) sm_b_i8[lane][j] = 0;
                if (gn < cfg.N) {
                    int sp = k0 >> 8;
                    int sb0 = (k0 & 255) >> 4;
                    float esc[16];
                    crt_q3k_decode_header((const uint8_t*)ds + ((size_t)gn * (size_t)n_sup + (size_t)sp) * 14U, esc);
                    sc0 = esc[sb0];
                    sc1 = esc[sb0 + 1];
                    const uint8_t* qb = dq + ((size_t)gn * (size_t)n_sup + (size_t)sp) * 96U;
                    for (int j = 0; j < 16 && j < vk; ++j) {
                        sm_b_i8[lane][j] = crt_q3k_unpack_q3(qb, sb0 * 16 + j);
                    }
                }
                sm_b_sc[lane] = sc0;
                sm_b_sc2[lane] = sc1;
            }
            __syncwarp();
            crt_run_warp_mma_s8_tile(lane, sm_a_i8, sm_b_i8, sm_c_tile);
            __syncwarp();
            if (lane < 8 && (tile_n + lane) < cfg.N) {
                for (int r = 0; r < 16; ++r) {
                    if (sm_a_sc[r] > 0.0f) out_acc[r] += sm_a_sc[r] * sm_b_sc[lane] * (float)sm_c_tile[r][lane];
                }
                int gn = tile_n + lane;
                int sp = k0 >> 8;
                int sb1 = ((k0 & 255) >> 4) + 1;
                const uint8_t* qb = dq + ((size_t)gn * (size_t)n_sup + (size_t)sp) * 96U;
                for (int j = 0; j < 16; ++j) sm_b_i8[lane][j] = 0;
                for (int j = 0; j < 16; ++j) {
                    sm_b_i8[lane][16 + j] = (16 + j < vk) ? crt_q3k_unpack_q3(qb, sb1 * 16 + j) : 0;
                }
            }
            __syncwarp();
            crt_run_warp_mma_s8_tile(lane, sm_a_i8, sm_b_i8, sm_c_tile);
            __syncwarp();
            if (lane < 8 && (tile_n + lane) < cfg.N) {
                for (int r = 0; r < 16; ++r) {
                    if (sm_a_sc[r] > 0.0f) out_acc[r] += sm_a_sc[r] * sm_b_sc2[lane] * (float)sm_c_tile[r][lane];
                }
            }
            __syncwarp();
            continue;
        }

        if (lane < 8) {
            int gn = tile_n + lane;
            float bsc = 0.0f, bmin = 0.0f;
            if (gn < cfg.N) {
                if (qkind == 1) {
                    int sp = k0 >> 8;
                    int sb = (k0 & 255) >> 5;
                    float esc[8], emin[8];
                    crt_q4k_decode_header((const uint8_t*)ds + ((size_t)gn * (size_t)n_sup + (size_t)sp) * 16U, esc, emin);
                    bsc = esc[sb];
                    bmin = emin[sb];
                    const uint8_t* q_sb = dq + ((size_t)gn * (size_t)n_sup + (size_t)sp) * 128U + (size_t)sb * 16U;
                    for (int j = 0; j < 32; ++j) {
                        uint8_t bv = (j < vk) ? q_sb[j >> 1] : 0U;
                        sm_b_i8[lane][j] = (int8_t)((j & 1) ? ((bv >> 4) & 0x0FU) : (bv & 0x0FU));
                    }
                } else if (qkind == 3) {
                    int blk = k0 >> 5;
                    const uint8_t* sp = (const uint8_t*)ds + ((size_t)gn * (size_t)n_blk32 + (size_t)blk) * 2U;
                    bsc = crt_q4k_fp16_to_f32((uint16_t)sp[0] | ((uint16_t)sp[1] << 8));
                    bmin = 0.0f;
                    const uint8_t* qb = dq + ((size_t)gn * (size_t)n_blk32 + (size_t)blk) * 16U;
                    for (int j = 0; j < 16; ++j) {
                        sm_b_i8[lane][j] = (j < vk) ? crt_iq4nl_lut(qb[j] & 0x0FU) : 0;
                        sm_b_i8[lane][16 + j] = (16 + j < vk) ? crt_iq4nl_lut(qb[j] >> 4) : 0;
                    }
                } else {
                    int blk = k0 / cfg.block_size;
                    int off = k0 - blk * cfg.block_size;
                    bsc = (float)crt_read_as_double(ds, cfg.dt_s, (size_t)gn * (size_t)cfg.n_blocks + (size_t)blk);
                    int zp = 8;
                    if (cfg.has_zp && dzp && cfg.zp_size > 0) {
                        if (cfg.dt_zp == DTYPE_UINT8 && cfg.zp_size == (size_t)cfg.N * packed_cols && cfg.zp_size != total_blks) {
                            uint8_t bv = ((const uint8_t*)dzp)[(size_t)gn * packed_cols + (size_t)(blk >> 1)];
                            zp = (int)((blk & 1) ? ((bv >> 4) & 0x0FU) : (bv & 0x0FU));
                        } else {
                            size_t zi = (size_t)gn * (size_t)cfg.n_blocks + (size_t)blk;
                            if (zi < cfg.zp_size) zp = (int)rint(crt_read_as_double(dzp, cfg.dt_zp, zi));
                        }
                    }
                    bmin = bsc * (float)zp;
                    const uint8_t* q_blk = dq + ((size_t)gn * (size_t)cfg.n_blocks + (size_t)blk) * (size_t)cfg.blob_size + (size_t)(off >> 1);
                    for (int j = 0; j < 32; ++j) {
                        uint8_t bv = (j < vk) ? q_blk[j >> 1] : 0U;
                        sm_b_i8[lane][j] = (int8_t)((j & 1) ? ((bv >> 4) & 0x0FU) : (bv & 0x0FU));
                    }
                }
            } else {
                for (int j = 0; j < 32; ++j) sm_b_i8[lane][j] = 0;
            }
            sm_b_sc[lane] = bsc;
            sm_b_min[lane] = bmin;
        }
        __syncwarp();
        crt_run_warp_mma_s8_tile(lane, sm_a_i8, sm_b_i8, sm_c_tile);
        __syncwarp();
        if (lane < 8 && (tile_n + lane) < cfg.N) {
            for (int r = 0; r < 16; ++r) {
                if (sm_a_sc[r] > 0.0f) {
                    out_acc[r] += sm_a_sc[r] * (sm_b_sc[lane] * (float)sm_c_tile[r][lane] - sm_b_min[lane] * (float)sm_a_sum[r]);
                }
            }
        }
        __syncwarp();
    }

    if (lane < 8 && (tile_n + lane) < cfg.N) {
        int gn = tile_n + lane;
        for (int r = 0; r < 16; ++r) {
            int gm = tile_m + r;
            if (gm < (int)cfg.M) {
                crt_write_from_double(dy, cfg.dt_y, (size_t)gm * (size_t)cfg.N + (size_t)gn, (double)out_acc[r]);
            }
        }
    }
}

CRT_GLOBAL static void crt_iq4nl_f32_warp_kernel(
    size_t M, int K, int N, int n_blk, int dta, int dtb, int hb, int dty,
    const void* da, const uint8_t* dq, const uint8_t* ds, const void* db, void* dy
) {
    size_t warp_g = ((size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x) >> 5;
    int lane = (int)threadIdx.x & 31;
    if (warp_g >= M * (size_t)N) return;
    size_t m = warp_g / (size_t)N;
    int n = (int)(warp_g % (size_t)N);
    double acc = 0.0;
    for (int blk = lane; blk < n_blk; blk += 32) {
        int k0 = blk * 32;
        int vk = (k0 + 32 <= K) ? 32 : (K - k0);
        const uint8_t* sp = ds + ((size_t)n * (size_t)n_blk + (size_t)blk) * 2U;
        float d = crt_q4k_fp16_to_f32((uint16_t)sp[0] | ((uint16_t)sp[1] << 8));
        const uint8_t* qb = dq + ((size_t)n * (size_t)n_blk + (size_t)blk) * 16U;
        double bsum = 0.0;
        for (int j = 0; j < 16 && j < vk; ++j) {
            bsum += crt_read_as_double(da, dta, m * (size_t)K + (size_t)(k0 + j)) * (double)crt_iq4nl_lut(qb[j] & 0x0FU);
        }
        for (int j = 0; j < 16 && (j + 16) < vk; ++j) {
            bsum += crt_read_as_double(da, dta, m * (size_t)K + (size_t)(k0 + 16 + j)) * (double)crt_iq4nl_lut(qb[j] >> 4);
        }
        acc += (double)d * bsum;
    }
    float facc = (float)acc;
    for (int off = 16; off > 0; off >>= 1) facc += __shfl_down_sync(0xffffffffU, facc, off);
    if (lane == 0) {
        if (hb && db) facc += (float)crt_read_as_double(db, dtb, (size_t)n);
        crt_write_from_double(dy, dty, warp_g, (double)facc);
    }
}

CRT_GLOBAL static void crt_iq4nl_int8_warp_kernel(
    size_t M, int K, int N, int n_blk, int dta, int dtb, int hb, int dty,
    const void* da, const uint8_t* dq, const uint8_t* ds, const void* db, void* dy
) {
    size_t warp_g = ((size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x) >> 5;
    int lane = (int)threadIdx.x & 31;
    if (warp_g >= M * (size_t)N) return;
    size_t m = warp_g / (size_t)N;
    int n = (int)(warp_g % (size_t)N);
    float acc = 0.0f;
    for (int blk = lane; blk < n_blk; blk += 32) {
        int k0 = blk * 32;
        int vk = (k0 + 32 <= K) ? 32 : (K - k0);
        float amax = 0.0f;
        for (int j = 0; j < vk; ++j) {
            float av = fabsf((float)crt_read_as_double(da, dta, m * (size_t)K + (size_t)(k0 + j)));
            if (av > amax) amax = av;
        }
        if (amax <= 1e-16f) continue;
        float a_sc = amax / 127.0f, inv_a = 127.0f / amax;
        int8_t aq[32] = {0}, wq[32] = {0};
        for (int j = 0; j < vk; ++j) {
            int iv = (int)lrintf((float)crt_read_as_double(da, dta, m * (size_t)K + (size_t)(k0 + j)) * inv_a);
            aq[j] = (int8_t)(iv > 127 ? 127 : (iv < -127 ? -127 : iv));
        }
        const uint8_t* qb = dq + ((size_t)n * (size_t)n_blk + (size_t)blk) * 16U;
        for (int j = 0; j < 16; ++j) {
            wq[j] = (j < vk) ? crt_iq4nl_lut(qb[j] & 0x0FU) : 0;
            wq[j + 16] = (j + 16 < vk) ? crt_iq4nl_lut(qb[j] >> 4) : 0;
        }
        int32_t dot = 0;
        for (int j = 0; j < 32; j += 4) {
            int32_t pw = 0, pa = 0;
            memcpy(&pw, wq + j, 4);
            memcpy(&pa, aq + j, 4);
            dot = crt_dp4a_s8(pw, pa, dot);
        }
        const uint8_t* sp = ds + ((size_t)n * (size_t)n_blk + (size_t)blk) * 2U;
        float d = crt_q4k_fp16_to_f32((uint16_t)sp[0] | ((uint16_t)sp[1] << 8));
        acc += (a_sc * d) * (float)dot;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffU, acc, off);
    if (lane == 0) {
        if (hb && db) acc += (float)crt_read_as_double(db, dtb, (size_t)n);
        crt_write_from_double(dy, dty, warp_g, (double)acc);
    }
}

CRT_GLOBAL static void crt_q3k_f32_warp_kernel(
    size_t M, int K, int N, int n_sup, int dta, int dtb, int hb, int dty,
    const void* da, const uint8_t* dq, const uint8_t* ds, const void* db, void* dy
) {
    size_t warp_g = ((size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x) >> 5;
    int lane = (int)threadIdx.x & 31;
    if (warp_g >= M * (size_t)N) return;
    size_t m = warp_g / (size_t)N;
    int n = (int)(warp_g % (size_t)N);
    int total_sb = n_sup * 16;
    float acc = 0.0f;
    for (int gsb = lane; gsb < total_sb; gsb += 32) {
        int k0 = gsb * 16;
        if (k0 >= K) break;
        int sp = gsb >> 4;
        int sb = gsb & 15;
        float eff_sc[16];
        crt_q3k_decode_header(ds + ((size_t)n * (size_t)n_sup + (size_t)sp) * 14U, eff_sc);
        const uint8_t* qb = dq + ((size_t)n * (size_t)n_sup + (size_t)sp) * 96U;
        int vk = (k0 + 16 <= K) ? 16 : (K - k0);
        float s_acc = 0.0f;
        for (int j = 0; j < vk; ++j) {
            s_acc += (float)crt_read_as_double(da, dta, m * (size_t)K + (size_t)(k0 + j)) * (float)crt_q3k_unpack_q3(qb, sb * 16 + j);
        }
        acc += eff_sc[sb] * s_acc;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffU, acc, off);
    if (lane == 0) {
        if (hb && db) acc += (float)crt_read_as_double(db, dtb, (size_t)n);
        crt_write_from_double(dy, dty, warp_g, (double)acc);
    }
}

CRT_GLOBAL static void crt_q3k_int8_warp_kernel(
    size_t M, int K, int N, int n_sup, int dta, int dtb, int hb, int dty,
    const void* da, const uint8_t* dq, const uint8_t* ds, const void* db, void* dy
) {
    size_t warp_g = ((size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x) >> 5;
    int lane = (int)threadIdx.x & 31;
    if (warp_g >= M * (size_t)N) return;
    size_t m = warp_g / (size_t)N;
    int n = (int)(warp_g % (size_t)N);
    int total_s32 = n_sup * 8;
    float acc = 0.0f;
    for (int gs32 = lane; gs32 < total_s32; gs32 += 32) {
        int k32 = gs32 * 32;
        if (k32 >= K) break;
        int sp = gs32 >> 3;
        int s32 = gs32 & 7;
        float eff_sc[16];
        crt_q3k_decode_header(ds + ((size_t)n * (size_t)n_sup + (size_t)sp) * 14U, eff_sc);
        const uint8_t* qb = dq + ((size_t)n * (size_t)n_sup + (size_t)sp) * 96U;
        int vk32 = (k32 + 32 <= K) ? 32 : (K - k32);
        float amax = 0.0f;
        for (int j = 0; j < vk32; ++j) {
            float av = fabsf((float)crt_read_as_double(da, dta, m * (size_t)K + (size_t)(k32 + j)));
            if (av > amax) amax = av;
        }
        if (amax <= 1e-16f) continue;
        float a_sc = amax / 127.0f, inv_a = 127.0f / amax;
        int8_t aq[32] = {0};
        for (int j = 0; j < vk32; ++j) {
            int iv = (int)lrintf((float)crt_read_as_double(da, dta, m * (size_t)K + (size_t)(k32 + j)) * inv_a);
            aq[j] = (int8_t)(iv > 127 ? 127 : (iv < -127 ? -127 : iv));
        }
        for (int h = 0; h < 2; ++h) {
            int sb = s32 * 2 + h;
            int k0 = k32 + h * 16;
            if (k0 >= K) break;
            int vk = (k0 + 16 <= K) ? 16 : (K - k0);
            int8_t wq[16] = {0};
            for (int j = 0; j < vk; ++j) wq[j] = crt_q3k_unpack_q3(qb, sb * 16 + j);
            int32_t dot = 0;
            for (int j = 0; j < 16; j += 4) {
                int32_t pw = 0, pa = 0;
                memcpy(&pw, wq + j, 4);
                memcpy(&pa, aq + h * 16 + j, 4);
                dot = crt_dp4a_s8(pw, pa, dot);
            }
            acc += (a_sc * eff_sc[sb]) * (float)dot;
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffU, acc, off);
    if (lane == 0) {
        if (hb && db) acc += (float)crt_read_as_double(db, dtb, (size_t)n);
        crt_write_from_double(dy, dty, warp_g, (double)acc);
    }
}
#endif

extern "C" void matmul_nbits_iq4nl_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
) {
    if (!A || !B_quant || !scales || !Y || !A->data || !B_quant->data || !scales->data || !Y->data) return;
    if (A->ndim < 1 || Y->ndim < 1 || A->shape[A->ndim - 1] != K || Y->shape[Y->ndim - 1] != N) return;
    size_t M = A->size / (size_t)K;
    if (M == 0 || Y->size != M * (size_t)N) return;
    int has_bias = (bias && bias->data && bias->size >= (size_t)N) ? 1 : 0;
    int dt_b = has_bias ? (int)bias->dtype : DTYPE_FLOAT32;
    int n_blk = (K + 31) / 32;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* da = crt_upload_input(0, A);
    const uint8_t* dq = (const uint8_t*)crt_upload_input(1, B_quant);
    const uint8_t* ds = (const uint8_t*)crt_upload_input(2, scales);
    const void* db = has_bias ? crt_upload_input(3, bias) : nullptr;
    void* dy = crt_prepare_output(4, Y);
    if (!da || !dq || !ds || !dy) return;

#if defined(__CUDACC__)
    size_t total = M * (size_t)N;
    unsigned int warps_per_blk = 4;
    unsigned int grd = (unsigned int)((total + warps_per_blk - 1) / warps_per_blk);
    crt_iq4nl_f32_warp_kernel<<<grd, warps_per_blk * 32, 0, crt_orin_stream(ws)>>>(
        M, K, N, n_blk, (int)A->dtype, dt_b, has_bias, (int)Y->dtype, da, dq, ds, db, dy
    );
#else
    for (size_t m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double total = has_bias ? crt_read_as_double(db, dt_b, (size_t)n) : 0.0;
            const uint8_t* q_n = dq + (size_t)n * (size_t)n_blk * 16U;
            const uint8_t* s_n = ds + (size_t)n * (size_t)n_blk * 2U;
            for (int blk = 0; blk < n_blk; ++blk) {
                int k0 = blk * 32;
                int vk = (k0 + 32 <= K) ? 32 : (K - k0);
                const uint8_t* sp = s_n + (size_t)blk * 2U;
                float d = crt_q4k_fp16_to_f32((uint16_t)sp[0] | ((uint16_t)sp[1] << 8));
                const uint8_t* qb = q_n + (size_t)blk * 16U;
                double bsum = 0.0;
                for (int j = 0; j < 16 && j < vk; ++j) {
                    bsum += crt_read_as_double(da, (int)A->dtype, m * (size_t)K + (size_t)(k0 + j)) * (double)crt_iq4nl_lut(qb[j] & 0x0FU);
                }
                for (int j = 0; j < 16 && (j + 16) < vk; ++j) {
                    bsum += crt_read_as_double(da, (int)A->dtype, m * (size_t)K + (size_t)(k0 + 16 + j)) * (double)crt_iq4nl_lut(qb[j] >> 4);
                }
                total += (double)d * bsum;
            }
            crt_write_from_double(dy, (int)Y->dtype, m * (size_t)N + (size_t)n, total);
        }
    }
#endif
    crt_download_output(Y, dy);
}

extern "C" void matmul_nbits_iq4nl_int8_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
) {
    if (!A || !B_quant || !scales || !Y || !A->data || !B_quant->data || !scales->data || !Y->data) return;
    if (A->ndim < 1 || Y->ndim < 1 || A->shape[A->ndim - 1] != K || Y->shape[Y->ndim - 1] != N) return;
    size_t M = A->size / (size_t)K;
    if (M == 0 || Y->size != M * (size_t)N) return;
    int has_bias = (bias && bias->data && bias->size >= (size_t)N) ? 1 : 0;
    int dt_b = has_bias ? (int)bias->dtype : DTYPE_FLOAT32;
    int n_blk = (K + 31) / 32;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* da = crt_upload_input(0, A);
    const uint8_t* dq = (const uint8_t*)crt_upload_input(1, B_quant);
    const uint8_t* ds = (const uint8_t*)crt_upload_input(2, scales);
    const void* db = has_bias ? crt_upload_input(3, bias) : nullptr;
    void* dy = crt_prepare_output(4, Y);
    if (!da || !dq || !ds || !dy) return;

#if defined(__CUDACC__)
    if (M >= 16 && (K % 32 == 0)) {
        CrtNbitsInt8Cfg cfg{};
        cfg.M = M; cfg.K = K; cfg.N = N; cfg.block_size = 32; cfg.bits = 4;
        cfg.n_blocks = n_blk; cfg.blob_size = 16;
        cfg.dt_a = (int)A->dtype; cfg.dt_s = DTYPE_UINT8; cfg.dt_zp = DTYPE_UINT8;
        cfg.dt_b = dt_b; cfg.dt_y = (int)Y->dtype; cfg.has_zp = 0; cfg.has_bias = has_bias;
        dim3 grid((unsigned int)((N + 7) / 8), (unsigned int)((M + 15) / 16), 1U);
        crt_nbits_w4a8_int8_tc_mma_kernel<<<grid, 32, 0, crt_orin_stream(ws)>>>(cfg, 3, da, dq, ds, nullptr, db, dy);
    } else {
        size_t total = M * (size_t)N;
        unsigned int warps_per_blk = 4;
        unsigned int grd = (unsigned int)((total + warps_per_blk - 1) / warps_per_blk);
        crt_iq4nl_int8_warp_kernel<<<grd, warps_per_blk * 32, 0, crt_orin_stream(ws)>>>(
            M, K, N, n_blk, (int)A->dtype, dt_b, has_bias, (int)Y->dtype, da, dq, ds, db, dy
        );
    }
#else
    for (size_t m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float total = has_bias ? (float)crt_read_as_double(db, dt_b, (size_t)n) : 0.0f;
            const uint8_t* q_n = dq + (size_t)n * (size_t)n_blk * 16U;
            const uint8_t* s_n = ds + (size_t)n * (size_t)n_blk * 2U;
            for (int blk = 0; blk < n_blk; ++blk) {
                int k0 = blk * 32;
                int vk = (k0 + 32 <= K) ? 32 : (K - k0);
                float amax = 0.0f;
                for (int j = 0; j < vk; ++j) {
                    float av = fabsf((float)crt_read_as_double(da, (int)A->dtype, m * (size_t)K + (size_t)(k0 + j)));
                    if (av > amax) amax = av;
                }
                if (amax <= 1e-16f) continue;
                float a_sc = amax / 127.0f, inv_a = 127.0f / amax;
                int8_t aq[32] = {0}, wq[32] = {0};
                for (int j = 0; j < vk; ++j) {
                    int iv = (int)lrintf((float)crt_read_as_double(da, (int)A->dtype, m * (size_t)K + (size_t)(k0 + j)) * inv_a);
                    aq[j] = (int8_t)(iv > 127 ? 127 : (iv < -127 ? -127 : iv));
                }
                const uint8_t* qb = q_n + (size_t)blk * 16U;
                for (int j = 0; j < 16; ++j) {
                    wq[j] = (j < vk) ? crt_iq4nl_lut(qb[j] & 0x0FU) : 0;
                    wq[j + 16] = (j + 16 < vk) ? crt_iq4nl_lut(qb[j] >> 4) : 0;
                }
                int32_t dot = 0;
                for (int j = 0; j < 32; j += 4) {
                    int32_t pw = 0, pa = 0;
                    memcpy(&pw, wq + j, 4);
                    memcpy(&pa, aq + j, 4);
                    dot = crt_dp4a_s8(pw, pa, dot);
                }
                const uint8_t* sp = s_n + (size_t)blk * 2U;
                float d = crt_q4k_fp16_to_f32((uint16_t)sp[0] | ((uint16_t)sp[1] << 8));
                total += (a_sc * d) * (float)dot;
            }
            crt_write_from_double(dy, (int)Y->dtype, m * (size_t)N + (size_t)n, (double)total);
        }
    }
#endif
    crt_download_output(Y, dy);
}

extern "C" void matmul_nbits_q3k_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
) {
    if (!A || !B_quant || !scales || !Y || !A->data || !B_quant->data || !scales->data || !Y->data) return;
    if (A->ndim < 1 || Y->ndim < 1 || A->shape[A->ndim - 1] != K || Y->shape[Y->ndim - 1] != N) return;
    size_t M = A->size / (size_t)K;
    if (M == 0 || Y->size != M * (size_t)N) return;
    int has_bias = (bias && bias->data && bias->size >= (size_t)N) ? 1 : 0;
    int dt_b = has_bias ? (int)bias->dtype : DTYPE_FLOAT32;
    int n_sup = (K + 255) / 256;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* da = crt_upload_input(0, A);
    const uint8_t* dq = (const uint8_t*)crt_upload_input(1, B_quant);
    const uint8_t* ds = (const uint8_t*)crt_upload_input(2, scales);
    const void* db = has_bias ? crt_upload_input(3, bias) : nullptr;
    void* dy = crt_prepare_output(4, Y);
    if (!da || !dq || !ds || !dy) return;

#if defined(__CUDACC__)
    size_t total = M * (size_t)N;
    unsigned int warps_per_blk = 4;
    unsigned int grd = (unsigned int)((total + warps_per_blk - 1) / warps_per_blk);
    crt_q3k_f32_warp_kernel<<<grd, warps_per_blk * 32, 0, crt_orin_stream(ws)>>>(
        M, K, N, n_sup, (int)A->dtype, dt_b, has_bias, (int)Y->dtype, da, dq, ds, db, dy
    );
#else
    for (size_t m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double total = has_bias ? crt_read_as_double(db, dt_b, (size_t)n) : 0.0;
            const uint8_t* q_n = dq + (size_t)n * (size_t)n_sup * 96U;
            const uint8_t* s_n = ds + (size_t)n * (size_t)n_sup * 14U;
            for (int sp = 0; sp < n_sup; ++sp) {
                float eff_sc[16];
                crt_q3k_decode_header(s_n + (size_t)sp * 14U, eff_sc);
                const uint8_t* qb = q_n + (size_t)sp * 96U;
                for (int sb = 0; sb < 16; ++sb) {
                    int k0 = sp * 256 + sb * 16;
                    if (k0 >= K) break;
                    int vk = (k0 + 16 <= K) ? 16 : (K - k0);
                    double s_acc = 0.0;
                    for (int j = 0; j < vk; ++j) {
                        s_acc += crt_read_as_double(da, (int)A->dtype, m * (size_t)K + (size_t)(k0 + j)) * (double)crt_q3k_unpack_q3(qb, sb * 16 + j);
                    }
                    total += (double)eff_sc[sb] * s_acc;
                }
            }
            crt_write_from_double(dy, (int)Y->dtype, m * (size_t)N + (size_t)n, total);
        }
    }
#endif
    crt_download_output(Y, dy);
}

extern "C" void matmul_nbits_q3k_int8_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
) {
    if (!A || !B_quant || !scales || !Y || !A->data || !B_quant->data || !scales->data || !Y->data) return;
    if (A->ndim < 1 || Y->ndim < 1 || A->shape[A->ndim - 1] != K || Y->shape[Y->ndim - 1] != N) return;
    size_t M = A->size / (size_t)K;
    if (M == 0 || Y->size != M * (size_t)N) return;
    int has_bias = (bias && bias->data && bias->size >= (size_t)N) ? 1 : 0;
    int dt_b = has_bias ? (int)bias->dtype : DTYPE_FLOAT32;
    int n_sup = (K + 255) / 256;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* da = crt_upload_input(0, A);
    const uint8_t* dq = (const uint8_t*)crt_upload_input(1, B_quant);
    const uint8_t* ds = (const uint8_t*)crt_upload_input(2, scales);
    const void* db = has_bias ? crt_upload_input(3, bias) : nullptr;
    void* dy = crt_prepare_output(4, Y);
    if (!da || !dq || !ds || !dy) return;

#if defined(__CUDACC__)
    if (M >= 16 && (K % 32 == 0)) {
        CrtNbitsInt8Cfg cfg{};
        cfg.M = M; cfg.K = K; cfg.N = N; cfg.block_size = 256; cfg.bits = 4;
        cfg.n_blocks = n_sup; cfg.blob_size = 96;
        cfg.dt_a = (int)A->dtype; cfg.dt_s = DTYPE_UINT8; cfg.dt_zp = DTYPE_UINT8;
        cfg.dt_b = dt_b; cfg.dt_y = (int)Y->dtype; cfg.has_zp = 0; cfg.has_bias = has_bias;
        dim3 grid((unsigned int)((N + 7) / 8), (unsigned int)((M + 15) / 16), 1U);
        crt_nbits_w4a8_int8_tc_mma_kernel<<<grid, 32, 0, crt_orin_stream(ws)>>>(cfg, 2, da, dq, ds, nullptr, db, dy);
    } else {
        size_t total = M * (size_t)N;
        unsigned int warps_per_blk = 4;
        unsigned int grd = (unsigned int)((total + warps_per_blk - 1) / warps_per_blk);
        crt_q3k_int8_warp_kernel<<<grd, warps_per_blk * 32, 0, crt_orin_stream(ws)>>>(
            M, K, N, n_sup, (int)A->dtype, dt_b, has_bias, (int)Y->dtype, da, dq, ds, db, dy
        );
    }
#else
    for (size_t m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float total = has_bias ? (float)crt_read_as_double(db, dt_b, (size_t)n) : 0.0f;
            const uint8_t* q_n = dq + (size_t)n * (size_t)n_sup * 96U;
            const uint8_t* s_n = ds + (size_t)n * (size_t)n_sup * 14U;
            for (int sp = 0; sp < n_sup; ++sp) {
                float eff_sc[16];
                crt_q3k_decode_header(s_n + (size_t)sp * 14U, eff_sc);
                const uint8_t* qb = q_n + (size_t)sp * 96U;
                for (int s32 = 0; s32 < 8; ++s32) {
                    int k32 = sp * 256 + s32 * 32;
                    if (k32 >= K) break;
                    int vk32 = (k32 + 32 <= K) ? 32 : (K - k32);
                    float amax = 0.0f;
                    for (int j = 0; j < vk32; ++j) {
                        float av = fabsf((float)crt_read_as_double(da, (int)A->dtype, m * (size_t)K + (size_t)(k32 + j)));
                        if (av > amax) amax = av;
                    }
                    if (amax <= 1e-16f) continue;
                    float a_sc = amax / 127.0f, inv_a = 127.0f / amax;
                    int8_t aq[32] = {0};
                    for (int j = 0; j < vk32; ++j) {
                        int iv = (int)lrintf((float)crt_read_as_double(da, (int)A->dtype, m * (size_t)K + (size_t)(k32 + j)) * inv_a);
                        aq[j] = (int8_t)(iv > 127 ? 127 : (iv < -127 ? -127 : iv));
                    }
                    for (int h = 0; h < 2; ++h) {
                        int sb = s32 * 2 + h;
                        int k0 = k32 + h * 16;
                        if (k0 >= K) break;
                        int vk = (k0 + 16 <= K) ? 16 : (K - k0);
                        int8_t wq[16] = {0};
                        for (int j = 0; j < vk; ++j) wq[j] = crt_q3k_unpack_q3(qb, sb * 16 + j);
                        int32_t dot = 0;
                        for (int j = 0; j < 16; j += 4) {
                            int32_t pw = 0, pa = 0;
                            memcpy(&pw, wq + j, 4);
                            memcpy(&pa, aq + h * 16 + j, 4);
                            dot = crt_dp4a_s8(pw, pa, dot);
                        }
                        total += (a_sc * eff_sc[sb]) * (float)dot;
                    }
                }
            }
            crt_write_from_double(dy, (int)Y->dtype, m * (size_t)N + (size_t)n, (double)total);
        }
    }
#endif
    crt_download_output(Y, dy);
}

extern "C" void matmul_nbits_int8_forward(
    const Tensor* A, const Tensor* B_quant,
    const Tensor* scales, const Tensor* zero_points,
    const Tensor* bias, Tensor* Y,
    int K, int N, int block_size, int bits
) {
    if (!A || !B_quant || !scales || !Y) return;
    if (!A->data || !B_quant->data || !scales->data || !Y->data) return;
    if (A->ndim < 1 || Y->ndim < 1 || K <= 0 || N <= 0 || block_size <= 0) return;
    if (bits != 4 && bits != 8) return;
    if (crt_is_q4k_superblock(B_quant, scales, zero_points, K, N, block_size, bits)) {
        matmul_nbits_q4k_int8_forward(A, B_quant, scales, bias, Y, K, N);
        return;
    }
    if (crt_is_q3k_superblock(B_quant, scales, zero_points, K, N, block_size, bits)) {
        matmul_nbits_q3k_int8_forward(A, B_quant, scales, bias, Y, K, N);
        return;
    }
    if (crt_is_iq4nl_block(B_quant, scales, zero_points, K, N, block_size, bits)) {
        matmul_nbits_iq4nl_int8_forward(A, B_quant, scales, bias, Y, K, N);
        return;
    }
    if (block_size > 128) {
        matmul_nbits_forward(A, B_quant, scales, zero_points, bias, Y, K, N, block_size, bits);
        return;
    }
    if (B_quant->dtype != DTYPE_UINT8) return;
    if (A->shape[A->ndim - 1] != K || Y->shape[Y->ndim - 1] != N) return;

    size_t M = A->size / (size_t)K;
    if (M == 0 || Y->size != M * (size_t)N) return;
    int n_blocks = (K + block_size - 1) / block_size;
    int blob_size = (bits == 4) ? ((block_size + 1) / 2) : block_size;
    if (B_quant->size < (size_t)N * (size_t)n_blocks * (size_t)blob_size) return;
    if (scales->size < (size_t)N * (size_t)n_blocks) return;

    CrtNbitsInt8Cfg cfg{};
    cfg.M = M;
    cfg.K = K;
    cfg.N = N;
    cfg.block_size = block_size;
    cfg.bits = bits;
    cfg.n_blocks = n_blocks;
    cfg.blob_size = blob_size;
    cfg.dt_a = A->dtype;
    cfg.dt_s = scales->dtype;
    cfg.dt_zp = (zero_points && zero_points->data) ? zero_points->dtype : DTYPE_UINT8;
    cfg.dt_b = (bias && bias->data) ? bias->dtype : DTYPE_FLOAT32;
    cfg.dt_y = Y->dtype;
    cfg.has_zp = (zero_points && zero_points->data && zero_points->size > 0) ? 1 : 0;
    cfg.has_bias = (bias && bias->data && bias->size >= (size_t)N) ? 1 : 0;
    cfg.zp_size = cfg.has_zp ? zero_points->size : 0;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* da = crt_upload_input(0, A);
    const void* dq = crt_upload_input(1, B_quant);
    const void* ds = crt_upload_input(2, scales);
    const void* dzp = cfg.has_zp ? crt_upload_input(3, zero_points) : nullptr;
    const void* db = cfg.has_bias ? crt_upload_input(4, bias) : nullptr;
    void* dy = crt_prepare_output(5, Y);
    if (!da || !dq || !ds || !dy) return;

    size_t total = M * (size_t)N;
#if defined(__CUDACC__)
    if (bits == 4 && M >= 16 && (cfg.block_size == 32 || cfg.block_size == 64 || cfg.block_size == 128) && (cfg.K % 32 == 0)) {
        dim3 grid((unsigned int)((N + 7) / 8), (unsigned int)((M + 15) / 16), 1U);
        crt_nbits_w4a8_int8_tc_mma_kernel<<<grid, 32, 0, crt_orin_stream(ws)>>>(
            cfg, 0, da, (const uint8_t*)dq, ds, dzp, db, dy
        );
    } else if (bits == 4 && M <= 16 && (cfg.block_size == 32 || cfg.block_size == 64 || cfg.block_size == 128) && (cfg.K % 32 == 0)) {
        dim3 grid((unsigned int)((N + 7) / 8), (unsigned int)M, 1U);
        crt_nbits_w4a8_cpasync_swar_kernel<<<grid, 256, 0, crt_orin_stream(ws)>>>(
            cfg, 0, da, (const uint8_t*)dq, ds, dzp, db, dy
        );
    } else if (M <= 8 && cfg.n_blocks >= 4) {
        unsigned int warps_per_blk = 4;
        unsigned int grd = (unsigned int)((total + warps_per_blk - 1) / warps_per_blk);
        crt_nbits_w4a8_warp_dp4a_kernel<<<grd, warps_per_blk * 32, 0, crt_orin_stream(ws)>>>(
            total, cfg, da, (const uint8_t*)dq, ds, dzp, db, dy
        );
    } else {
        unsigned int blk = 256;
        unsigned int grd = (unsigned int)((total + blk - 1) / blk);
        crt_nbits_int8_kernel<<<grd, blk, 0, crt_orin_stream(ws)>>>(
            total, cfg, da, (const uint8_t*)dq, ds, dzp, db, dy
        );
    }
#else
    for (size_t idx = 0; idx < total; ++idx) {
        crt_eval_nbits_int8_row(idx / (size_t)N, (int)(idx % (size_t)N), cfg, da, (const uint8_t*)dq, ds, dzp, db, dy);
    }
#endif
    crt_download_output(Y, dy);
}
