#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>
#include "cuda_runtime_internal.cuh"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>

static cudaStream_t crt_p23_stream(CrtWorkspace& ws) {
    if (!ws.stream_ready) {
        if (cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking) == cudaSuccess) {
            ws.stream_ready = true;
        }
    }
    return ws.stream;
}

__device__ __forceinline__ void crt_p23_cp_async16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_sz = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_u32), "l"(gmem_ptr), "r"(src_sz));
#else
    if (pred) {
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0U, 0U, 0U, 0U);
    }
#endif
}

__device__ __forceinline__ void crt_p23_cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void crt_p23_cp_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}
#endif

namespace {

struct CrtVisionTcTelemetry {
    std::atomic<uint64_t> linear_tc_calls{0};
    std::atomic<uint64_t> patch_tc_calls{0};
    std::atomic<uint64_t> fp16_tc_calls{0};
    std::atomic<uint64_t> bf16_tc_calls{0};
    std::atomic<uint64_t> fp32_calls{0};
    std::atomic<uint64_t> int4_linear_calls{0};
    std::atomic<uint64_t> awq_scaled_calls{0};
    std::atomic<uint64_t> hadamard_rotated_rows{0};
    std::atomic<uint64_t> fused_activation_calls{0};
    std::atomic<uint64_t> mma_16x16x16_tiles{0};
    std::atomic<uint64_t> weight_bytes_actual_read{0};
    std::atomic<uint64_t> weight_bytes_fp32_baseline{0};
    std::atomic<int> last_group_size{0};
    std::atomic<int> last_hadamard_block{0};
    std::atomic<int> last_act_mode{0};
    std::atomic<int> last_effective_tc_mode{0};
    std::atomic<int> default_tc_mode{VISION_TC_MODE_AUTO};
    std::atomic<int> enable_patch_tc{1};
};

CrtVisionTcTelemetry& crt_vtc_tel() {
    static CrtVisionTcTelemetry st;
    return st;
}

template <typename Fn>
void crt_p23_parallel_for(size_t count, bool enable_mt, Fn&& fn) {
    if (count == 0) return;
    if (!enable_mt || count < 2) {
        fn(0, count);
        return;
    }
    unsigned int hw = std::thread::hardware_concurrency();
    size_t nw = hw > 0 ? (size_t)hw : 4U;
    if (nw > 8U) nw = 8U;
    if (nw > count) nw = count;
    if (nw <= 1U) {
        fn(0, count);
        return;
    }
    std::vector<std::jthread> workers;
    workers.reserve(nw - 1U);
    size_t chunk = (count + nw - 1U) / nw;
    for (size_t w = 0; w < nw - 1U; ++w) {
        size_t s = w * chunk;
        size_t e = std::min(count, s + chunk);
        if (s >= e) break;
        workers.emplace_back([s, e, &fn]() { fn(s, e); });
    }
    size_t s_last = (nw - 1U) * chunk;
    if (s_last < count) fn(s_last, count);
}

struct Int4PairTable {
    float pair[256][2];
    Int4PairTable() {
        for (int b = 0; b < 256; ++b) {
            int lo = b & 0x0F;
            int hi = (b >> 4) & 0x0F;
            if (lo & 0x08) lo |= -16;
            if (hi & 0x08) hi |= -16;
            pair[b][0] = (float)lo;
            pair[b][1] = (float)hi;
        }
    }
};

const Int4PairTable& crt_p23_lut() {
    static const Int4PairTable tbl;
    return tbl;
}

}

CRT_HOST_DEVICE static inline int crt_p23_resolve_had_blk(int dim, int req_blk) {
    if (req_blk <= 1 || dim <= 1) return 1;
    if ((req_blk & (req_blk - 1)) == 0 && (dim % req_blk) == 0) return req_blk;
    int p = 1;
    while ((p << 1) <= req_blk && (p << 1) <= dim) {
        if ((dim % (p << 1)) == 0) p <<= 1;
        else break;
    }
    return p;
}

CRT_HOST_DEVICE static inline void crt_p23_fwht_f32(float* x, int dim, int blk) {
    if (blk <= 1 || (blk & (blk - 1)) != 0 || (dim % blk) != 0) return;
    float inv = 1.0f / sqrtf((float)blk);
    for (int off = 0; off < dim; off += blk) {
        float* v = x + off;
        for (int len = 1; len < blk; len <<= 1) {
            int step = len << 1;
            for (int i = 0; i < blk; i += step) {
                for (int j = 0; j < len; ++j) {
                    float a = v[i + j];
                    float b = v[i + j + len];
                    v[i + j] = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < blk; ++i) v[i] *= inv;
    }
}

CRT_HOST_DEVICE static inline float crt_p23_apply_act(float v, int act_mode) {
    if (act_mode == VISION_ACT_GELU_TANH) {
        float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
        return 0.5f * v * (1.0f + tanhf(inner));
    }
    if (act_mode == VISION_ACT_GELU_ERF) {
        return 0.5f * v * (1.0f + erff(v * 0.7071067812f));
    }
    if (act_mode == VISION_ACT_SILU) {
        return v / (1.0f + expf(-v));
    }
    return v;
}

CRT_HOST_DEVICE static inline float crt_p23_round_tc(float v, int eff_tc) {
    if (eff_tc == VISION_TC_MODE_FP16_TC) return crt_f16_to_f32(crt_f32_to_f16(v));
    if (eff_tc == VISION_TC_MODE_BF16_TC) return crt_bf16_to_f32(crt_f32_to_bf16(v));
    return v;
}

int crt_p23_resolve_tc_mode(int req_tc, int weight_dt) {
    int pol = crt_vtc_tel().default_tc_mode.load(std::memory_order_relaxed);
    int mode = (pol != VISION_TC_MODE_AUTO) ? pol : req_tc;
    if (mode == VISION_TC_MODE_AUTO) {
        if (weight_dt == DTYPE_UINT8 || weight_dt == DTYPE_FLOAT16) return VISION_TC_MODE_FP16_TC;
        if (weight_dt == DTYPE_BFLOAT16) return VISION_TC_MODE_BF16_TC;
        return VISION_TC_MODE_FP32;
    }
    return mode;
}

void crt_p23_record_patch_tc_telemetry(int eff_tc, uint64_t mma_tiles, uint64_t act_w_bytes, uint64_t fp32_w_bytes) {
    auto& tel = crt_vtc_tel();
    tel.patch_tc_calls.fetch_add(1, std::memory_order_relaxed);
    if (eff_tc == VISION_TC_MODE_FP16_TC) tel.fp16_tc_calls.fetch_add(1, std::memory_order_relaxed);
    else if (eff_tc == VISION_TC_MODE_BF16_TC) tel.bf16_tc_calls.fetch_add(1, std::memory_order_relaxed);
    else tel.fp32_calls.fetch_add(1, std::memory_order_relaxed);
    tel.mma_16x16x16_tiles.fetch_add(mma_tiles, std::memory_order_relaxed);
    tel.weight_bytes_actual_read.fetch_add(act_w_bytes, std::memory_order_relaxed);
    tel.weight_bytes_fp32_baseline.fetch_add(fp32_w_bytes, std::memory_order_relaxed);
    tel.last_effective_tc_mode.store(eff_tc, std::memory_order_relaxed);
}

int crt_p23_patch_tc_enabled(int weight_dt) {
    if (weight_dt == DTYPE_FLOAT16 || weight_dt == DTYPE_BFLOAT16) return 1;
    int pol = crt_vtc_tel().default_tc_mode.load(std::memory_order_relaxed);
    int en = crt_vtc_tel().enable_patch_tc.load(std::memory_order_relaxed);
    return (en && (pol == VISION_TC_MODE_FP16_TC || pol == VISION_TC_MODE_BF16_TC)) ? 1 : 0;
}

#if defined(__CUDACC__)
template <typename TcT, bool UseBf16>
__global__ static void crt_p23_x_preproc_fwht_kernel(
    const void* dx, int dt_x, const void* dpre, int dt_pre, int has_pre,
    TcT* dx_out, int M, int K, int M_pad, int K_pad, int had_blk
) {
    extern __shared__ float sm_row[];
    int m = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (m >= M_pad) return;
    if (m >= M) {
        for (int k = tid; k < K_pad; k += (int)blockDim.x) {
            dx_out[(size_t)m * (size_t)K_pad + (size_t)k] = UseBf16 ? (TcT)__float2bfloat16(0.0f) : (TcT)__float2half(0.0f);
        }
        return;
    }
    size_t xb = (size_t)m * (size_t)K;
    for (int k = tid; k < K; k += (int)blockDim.x) {
        float v = (float)crt_read_as_double(dx, dt_x, xb + (size_t)k);
        if (has_pre && dpre) v *= (float)crt_read_as_double(dpre, dt_pre, (size_t)k);
        sm_row[k] = v;
    }
    __syncthreads();

    if (had_blk > 1) {
        float inv = rsqrtf((float)had_blk);
        int n_chunks = K / had_blk;
        int half_b = had_blk >> 1;
        int total_pairs = n_chunks * half_b;
        for (int len = 1; len < had_blk; len <<= 1) {
            for (int p = tid; p < total_pairs; p += (int)blockDim.x) {
                int c = p / half_b;
                int local_p = p % half_b;
                int grp = local_p / len;
                int off = local_p % len;
                int i0 = c * had_blk + grp * (len << 1) + off;
                int i1 = i0 + len;
                float a = sm_row[i0];
                float b = sm_row[i1];
                sm_row[i0] = a + b;
                sm_row[i1] = a - b;
            }
            __syncthreads();
        }
        for (int k = tid; k < K; k += (int)blockDim.x) sm_row[k] *= inv;
        __syncthreads();
    }

    for (int k = tid; k < K_pad; k += (int)blockDim.x) {
        float v = (k < K) ? sm_row[k] : 0.0f;
        dx_out[(size_t)m * (size_t)K_pad + (size_t)k] = UseBf16 ? (TcT)__float2bfloat16(v) : (TcT)__float2half(v);
    }
}

template <typename TcT, bool UseBf16>
__global__ static void crt_p23_vision_w4_wmma_tc_kernel(
    const TcT* dx_pad, const uint8_t* dw_q4, const void* dw_sc, int dt_sc,
    const void* dbias, int dt_b, int has_bias, void* dy, int dt_y,
    int M, int K, int N, int K_pad, int pk, int eff_gs, int n_grp, int act_mode
) {
    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int wm = warp_id >> 1;
    int wn = warp_id & 1;
    int block_m = (int)blockIdx.y * 32;
    int block_n = (int)blockIdx.x * 32;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ alignas(16) TcT sA[32 * 40];
    __shared__ alignas(16) TcT sB[32 * 40];
    __shared__ alignas(16) uint8_t sWq[32 * 16];
    __shared__ alignas(16) float sC[4][256];

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, TcT, nvcuda::wmma::row_major> frag_a;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, TcT, nvcuda::wmma::col_major> frag_b;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> frag_c;
    nvcuda::wmma::fill_fragment(frag_c, 0.0f);

    for (int k0 = 0; k0 < K_pad; k0 += 32) {
        for (int idx = tid; idx < 128; idx += 128) {
            int r = idx >> 2;
            int c8 = (idx & 3) << 3;
            crt_p23_cp_async16(&sA[r * 40 + c8], &dx_pad[(size_t)(block_m + r) * (size_t)K_pad + (size_t)(k0 + c8)], true);
        }
        int byte_k0 = k0 >> 1;
        for (int idx = tid; idx < 512; idx += 128) {
            int n_loc = idx >> 4;
            int b_loc = idx & 15;
            int gn = block_n + n_loc;
            int gb = byte_k0 + b_loc;
            sWq[idx] = (gn < N && gb < pk) ? dw_q4[(size_t)gn * (size_t)pk + (size_t)gb] : 0U;
        }
        crt_p23_cp_commit();
        crt_p23_cp_wait_all();
        __syncthreads();

        for (int idx = tid; idx < 512; idx += 128) {
            int n_loc = idx >> 4;
            int b_loc = idx & 15;
            int gn = block_n + n_loc;
            int gk0 = k0 + (b_loc << 1);
            uint8_t bv = sWq[idx];
            int lo = bv & 0x0F;
            int hi = (bv >> 4) & 0x0F;
            if (lo & 0x08) lo |= -16;
            if (hi & 0x08) hi |= -16;
            float sc0 = (gn < N && gk0 < K)
                ? (float)crt_read_as_double(dw_sc, dt_sc, (size_t)gn * (size_t)n_grp + (size_t)(gk0 / eff_gs))
                : 0.0f;
            float sc1 = (gn < N && (gk0 + 1) < K)
                ? (float)crt_read_as_double(dw_sc, dt_sc, (size_t)gn * (size_t)n_grp + (size_t)((gk0 + 1) / eff_gs))
                : 0.0f;
            float v0 = (gn < N && gk0 < K) ? ((float)lo * sc0) : 0.0f;
            float v1 = (gn < N && (gk0 + 1) < K) ? ((float)hi * sc1) : 0.0f;
            sB[n_loc * 40 + (b_loc << 1)] = UseBf16 ? (TcT)__float2bfloat16(v0) : (TcT)__float2half(v0);
            sB[n_loc * 40 + (b_loc << 1) + 1] = UseBf16 ? (TcT)__float2bfloat16(v1) : (TcT)__float2half(v1);
        }
        __syncthreads();

        nvcuda::wmma::load_matrix_sync(frag_a, &sA[(wm * 16) * 40 + 0], 40);
        nvcuda::wmma::load_matrix_sync(frag_b, &sB[(wn * 16) * 40 + 0], 40);
        nvcuda::wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);

        nvcuda::wmma::load_matrix_sync(frag_a, &sA[(wm * 16) * 40 + 16], 40);
        nvcuda::wmma::load_matrix_sync(frag_b, &sB[(wn * 16) * 40 + 16], 40);
        nvcuda::wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
        __syncthreads();
    }

    nvcuda::wmma::store_matrix_sync(sC[warp_id], frag_c, 16, nvcuda::wmma::mem_row_major);
    __syncwarp();
    int lane = tid & 31;
    for (int idx = lane; idx < 256; idx += 32) {
        int gm = block_m + wm * 16 + (idx >> 4);
        int gn = block_n + wn * 16 + (idx & 15);
        if (gm < M && gn < N) {
            float acc = sC[warp_id][idx];
            if (has_bias && dbias) acc += (float)crt_read_as_double(dbias, dt_b, (size_t)gn);
            acc = crt_p23_apply_act(acc, act_mode);
            crt_write_from_double(dy, dt_y, (size_t)gm * (size_t)N + (size_t)gn, (double)acc);
        }
    }
#else
    (void)wm; (void)wn; (void)K_pad;
    for (int idx = tid; idx < 1024; idx += 128) {
        int gm = block_m + (idx >> 5);
        int gn = block_n + (idx & 31);
        if (gm < M && gn < N) {
            float acc = (has_bias && dbias) ? (float)crt_read_as_double(dbias, dt_b, (size_t)gn) : 0.0f;
            for (int k = 0; k < K; ++k) {
                uint8_t bv = dw_q4[(size_t)gn * (size_t)pk + (size_t)(k >> 1)];
                int nib = (k & 1) ? ((bv >> 4) & 0x0F) : (bv & 0x0F);
                if (nib & 0x08) nib |= -16;
                float sc = (float)crt_read_as_double(dw_sc, dt_sc, (size_t)gn * (size_t)n_grp + (size_t)(k / eff_gs));
                float xv = UseBf16
                    ? __bfloat162float(((const __nv_bfloat16*)dx_pad)[(size_t)gm * (size_t)K_pad + (size_t)k])
                    : __half2float(((const __half*)dx_pad)[(size_t)gm * (size_t)K_pad + (size_t)k]);
                acc += xv * ((float)nib * sc);
            }
            crt_write_from_double(dy, dt_y, (size_t)gm * (size_t)N + (size_t)gn, (double)crt_p23_apply_act(acc, act_mode));
        }
    }
#endif
}

template <typename TcT, bool UseBf16>
__global__ static void crt_p23_vision_dense_wmma_tc_kernel(
    const TcT* dx_pad, const void* dw, int dt_w,
    const void* dbias, int dt_b, int has_bias, void* dy, int dt_y,
    int M, int K, int N, int K_pad, int act_mode
) {
    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int wm = warp_id >> 1;
    int wn = warp_id & 1;
    int block_m = (int)blockIdx.y * 32;
    int block_n = (int)blockIdx.x * 32;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ alignas(16) TcT sA[32 * 40];
    __shared__ alignas(16) TcT sB[32 * 40];
    __shared__ alignas(16) float sC[4][256];

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, TcT, nvcuda::wmma::row_major> frag_a;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, TcT, nvcuda::wmma::col_major> frag_b;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> frag_c;
    nvcuda::wmma::fill_fragment(frag_c, 0.0f);

    bool direct_tc_w = (!UseBf16 && dt_w == DTYPE_FLOAT16) || (UseBf16 && dt_w == DTYPE_BFLOAT16);
    bool aligned_w = direct_tc_w && ((K & 7) == 0);

    for (int k0 = 0; k0 < K_pad; k0 += 32) {
        int r = tid >> 2;
        int c8 = (tid & 3) << 3;
        crt_p23_cp_async16(&sA[r * 40 + c8], &dx_pad[(size_t)(block_m + r) * (size_t)K_pad + (size_t)(k0 + c8)], true);
        if (aligned_w) {
            bool pw = (block_n + r < N) && (k0 + c8 + 7 < K);
            crt_p23_cp_async16(&sB[r * 40 + c8], &((const TcT*)dw)[(size_t)(block_n + r) * (size_t)K + (size_t)(k0 + c8)], pw);
        }
        crt_p23_cp_commit();
        crt_p23_cp_wait_all();
        if (!aligned_w) {
            for (int idx = tid; idx < 1024; idx += 128) {
                int nl = idx >> 5;
                int kl = idx & 31;
                int gn = block_n + nl;
                int gk = k0 + kl;
                float v = (gn < N && gk < K) ? (float)crt_read_as_double(dw, dt_w, (size_t)gn * (size_t)K + (size_t)gk) : 0.0f;
                sB[nl * 40 + kl] = UseBf16 ? (TcT)__float2bfloat16(v) : (TcT)__float2half(v);
            }
        }
        __syncthreads();

        nvcuda::wmma::load_matrix_sync(frag_a, &sA[(wm * 16) * 40 + 0], 40);
        nvcuda::wmma::load_matrix_sync(frag_b, &sB[(wn * 16) * 40 + 0], 40);
        nvcuda::wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);

        nvcuda::wmma::load_matrix_sync(frag_a, &sA[(wm * 16) * 40 + 16], 40);
        nvcuda::wmma::load_matrix_sync(frag_b, &sB[(wn * 16) * 40 + 16], 40);
        nvcuda::wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
        __syncthreads();
    }

    nvcuda::wmma::store_matrix_sync(sC[warp_id], frag_c, 16, nvcuda::wmma::mem_row_major);
    __syncwarp();
    int lane = tid & 31;
    for (int idx = lane; idx < 256; idx += 32) {
        int gm = block_m + wm * 16 + (idx >> 4);
        int gn = block_n + wn * 16 + (idx & 15);
        if (gm < M && gn < N) {
            float acc = sC[warp_id][idx];
            if (has_bias && dbias) acc += (float)crt_read_as_double(dbias, dt_b, (size_t)gn);
            acc = crt_p23_apply_act(acc, act_mode);
            crt_write_from_double(dy, dt_y, (size_t)gm * (size_t)N + (size_t)gn, (double)acc);
        }
    }
#else
    (void)wm; (void)wn;
    for (int idx = tid; idx < 1024; idx += 128) {
        int gm = block_m + (idx >> 5);
        int gn = block_n + (idx & 31);
        if (gm < M && gn < N) {
            float acc = (has_bias && dbias) ? (float)crt_read_as_double(dbias, dt_b, (size_t)gn) : 0.0f;
            for (int k = 0; k < K; ++k) {
                float wv = (float)crt_read_as_double(dw, dt_w, (size_t)gn * (size_t)K + (size_t)k);
                float xv = UseBf16
                    ? __bfloat162float(((const __nv_bfloat16*)dx_pad)[(size_t)gm * (size_t)K_pad + (size_t)k])
                    : __half2float(((const __half*)dx_pad)[(size_t)gm * (size_t)K_pad + (size_t)k]);
                acc += xv * wv;
            }
            crt_write_from_double(dy, dt_y, (size_t)gm * (size_t)N + (size_t)gn, (double)crt_p23_apply_act(acc, act_mode));
        }
    }
#endif
}

__global__ static void crt_p23_vision_fp32_kernel(
    const float* dx_prep, const void* dw, int dt_w, int is_int4,
    const void* dw_sc, int dt_sc, int pk, int eff_gs, int n_grp,
    const void* dbias, int dt_b, int has_bias, void* dy, int dt_y,
    int M, int K, int N, int act_mode
) {
    int gn = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int gm = (int)blockIdx.y;
    if (gm >= M || gn >= N) return;
    float acc = (has_bias && dbias) ? (float)crt_read_as_double(dbias, dt_b, (size_t)gn) : 0.0f;
    const float* xr = dx_prep + (size_t)gm * (size_t)K;
    if (is_int4) {
        const uint8_t* qr = (const uint8_t*)dw + (size_t)gn * (size_t)pk;
        for (int k = 0; k < K; ++k) {
            uint8_t bv = qr[k >> 1];
            int nib = (k & 1) ? ((bv >> 4) & 0x0F) : (bv & 0x0F);
            if (nib & 0x08) nib |= -16;
            float sc = (float)crt_read_as_double(dw_sc, dt_sc, (size_t)gn * (size_t)n_grp + (size_t)(k / eff_gs));
            acc = fmaf(xr[k], (float)nib * sc, acc);
        }
    } else {
        for (int k = 0; k < K; ++k) {
            acc = fmaf(xr[k], (float)crt_read_as_double(dw, dt_w, (size_t)gn * (size_t)K + (size_t)k), acc);
        }
    }
    crt_write_from_double(dy, dt_y, (size_t)gm * (size_t)N + (size_t)gn, (double)crt_p23_apply_act(acc, act_mode));
}
#endif

static void crt_p23_host_sim_gemm_epilogue(
    const float* x_prep, const float* w_nk, const float* bias_f, int has_bias,
    void* dy, int dt_y, size_t M, int K, int N, int act_mode
) {
    bool mt = (M * (size_t)N * (size_t)K >= 32768U);
    size_t m_blocks = (M + 3U) / 4U;
    crt_p23_parallel_for(m_blocks, mt, [&](size_t mb0, size_t mb1) {
        for (size_t mb = mb0; mb < mb1; ++mb) {
            size_t m0 = mb * 4U;
            size_t m_lim = std::min(M, m0 + 4U);
            int n = 0;
            for (; n + 4 <= N; n += 4) {
                float b0 = has_bias ? bias_f[n + 0] : 0.0f;
                float b1 = has_bias ? bias_f[n + 1] : 0.0f;
                float b2 = has_bias ? bias_f[n + 2] : 0.0f;
                float b3 = has_bias ? bias_f[n + 3] : 0.0f;
                const float* w0 = w_nk + (size_t)(n + 0) * (size_t)K;
                const float* w1 = w_nk + (size_t)(n + 1) * (size_t)K;
                const float* w2 = w_nk + (size_t)(n + 2) * (size_t)K;
                const float* w3 = w_nk + (size_t)(n + 3) * (size_t)K;
                for (size_t m = m0; m < m_lim; ++m) {
                    const float* xm = x_prep + m * (size_t)K;
                    float c0 = b0, c1 = b1, c2 = b2, c3 = b3;
                    int k = 0;
                    for (; k + 4 <= K; k += 4) {
                        float x0 = xm[k], x1 = xm[k + 1], x2 = xm[k + 2], x3 = xm[k + 3];
                        c0 += x0 * w0[k] + x1 * w0[k + 1] + x2 * w0[k + 2] + x3 * w0[k + 3];
                        c1 += x0 * w1[k] + x1 * w1[k + 1] + x2 * w1[k + 2] + x3 * w1[k + 3];
                        c2 += x0 * w2[k] + x1 * w2[k + 1] + x2 * w2[k + 2] + x3 * w2[k + 3];
                        c3 += x0 * w3[k] + x1 * w3[k + 1] + x2 * w3[k + 2] + x3 * w3[k + 3];
                    }
                    for (; k < K; ++k) {
                        float xv = xm[k];
                        c0 += xv * w0[k];
                        c1 += xv * w1[k];
                        c2 += xv * w2[k];
                        c3 += xv * w3[k];
                    }
                    c0 = crt_p23_apply_act(c0, act_mode);
                    c1 = crt_p23_apply_act(c1, act_mode);
                    c2 = crt_p23_apply_act(c2, act_mode);
                    c3 = crt_p23_apply_act(c3, act_mode);
                    size_t yb = m * (size_t)N + (size_t)n;
                    if (dt_y == DTYPE_FLOAT32) {
                        float* yp = (float*)dy + yb;
                        yp[0] = c0; yp[1] = c1; yp[2] = c2; yp[3] = c3;
                    } else {
                        crt_write_from_double(dy, dt_y, yb + 0, (double)c0);
                        crt_write_from_double(dy, dt_y, yb + 1, (double)c1);
                        crt_write_from_double(dy, dt_y, yb + 2, (double)c2);
                        crt_write_from_double(dy, dt_y, yb + 3, (double)c3);
                    }
                }
            }
            for (; n < N; ++n) {
                float bn = has_bias ? bias_f[n] : 0.0f;
                const float* wn = w_nk + (size_t)n * (size_t)K;
                for (size_t m = m0; m < m_lim; ++m) {
                    const float* xm = x_prep + m * (size_t)K;
                    float acc = bn;
                    for (int k = 0; k < K; ++k) acc += xm[k] * wn[k];
                    acc = crt_p23_apply_act(acc, act_mode);
                    size_t yi = m * (size_t)N + (size_t)n;
                    if (dt_y == DTYPE_FLOAT32) ((float*)dy)[yi] = acc;
                    else crt_write_from_double(dy, dt_y, yi, (double)acc);
                }
            }
        }
    });
}

void crt_p23_patch_gemm_host_tc(
    const float* patches_mk, const void* dw, int dt_w, int w_is_nk,
    int M, int K, int D, int eff_tc, float* out_md
) {
    std::vector<float> x_tc((size_t)M * (size_t)K);
    std::vector<float> w_nk((size_t)D * (size_t)K);
    bool mt_x = ((size_t)M * (size_t)K >= 16384U);
    crt_p23_parallel_for((size_t)M, mt_x, [&](size_t m0, size_t m1) {
        for (size_t m = m0; m < m1; ++m) {
            const float* src = patches_mk + m * (size_t)K;
            float* dst = x_tc.data() + m * (size_t)K;
            if (eff_tc == VISION_TC_MODE_FP32) {
                std::memcpy(dst, src, (size_t)K * sizeof(float));
            } else {
                for (int k = 0; k < K; ++k) dst[k] = crt_p23_round_tc(src[k], eff_tc);
            }
        }
    });
    bool mt_w = ((size_t)D * (size_t)K >= 16384U);
    crt_p23_parallel_for((size_t)D, mt_w, [&](size_t d0, size_t d1) {
        for (size_t d = d0; d < d1; ++d) {
            float* wr = w_nk.data() + d * (size_t)K;
            for (int k = 0; k < K; ++k) {
                size_t wi = w_is_nk ? (d * (size_t)K + (size_t)k) : ((size_t)k * (size_t)D + d);
                float v = (float)crt_read_as_double(dw, dt_w, wi);
                wr[k] = (eff_tc == VISION_TC_MODE_FP32) ? v : crt_p23_round_tc(v, eff_tc);
            }
        }
    });
    crt_p23_host_sim_gemm_epilogue(
        x_tc.data(), w_nk.data(), nullptr, 0,
        out_md, DTYPE_FLOAT32, (size_t)M, K, D, VISION_ACT_NONE
    );
}

extern "C" {

void vision_quant_pack_int4_forward(
    const Tensor* W_f32,
    const Tensor* awq_scale,
    Tensor* W_q4_out,
    Tensor* W_scales_out,
    Tensor* inv_scale_out,
    int group_size,
    int hadamard_block
) {
    if (!W_f32 || !W_q4_out || !W_scales_out || !W_f32->data || !W_q4_out->data || !W_scales_out->data) return;
    if (W_f32->ndim != 2 || W_q4_out->dtype != DTYPE_UINT8) return;
    int N = W_f32->shape[0];
    int K = W_f32->shape[1];
    if (N <= 0 || K <= 0) return;
    int eff_gs = group_size > 0 ? group_size : 32;
    int n_grp = (K + eff_gs - 1) / eff_gs;
    int pk = (K + 1) / 2;
    if (W_q4_out->size < (size_t)N * (size_t)pk || W_scales_out->size < (size_t)N * (size_t)n_grp) return;
    int has_awq = (awq_scale && awq_scale->data && awq_scale->size >= (size_t)K);
    int eff_had = crt_p23_resolve_had_blk(K, hadamard_block);
    int has_inv = (inv_scale_out && inv_scale_out->data && inv_scale_out->size >= (size_t)K);

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);

    std::vector<uint8_t> hw((size_t)N * (size_t)K * crt_dtype_bytes(W_f32->dtype));
    std::vector<uint8_t> ha(has_awq ? ((size_t)K * crt_dtype_bytes(awq_scale->dtype)) : 1U);
    if (ws.resident_dev_ptrs.count(W_f32->data)) crt_raw_d2h(hw.data(), W_f32->data, hw.size());
    else std::memcpy(hw.data(), W_f32->data, hw.size());
    if (has_awq) {
        if (ws.resident_dev_ptrs.count(awq_scale->data)) crt_raw_d2h(ha.data(), awq_scale->data, ha.size());
        else std::memcpy(ha.data(), awq_scale->data, ha.size());
    }

    std::vector<float> awq_f((size_t)K, 1.0f);
    std::vector<uint8_t> hinv(has_inv ? (inv_scale_out->size * crt_dtype_bytes(inv_scale_out->dtype)) : 1U, 0);
    for (int k = 0; k < K; ++k) {
        double sv = has_awq ? crt_read_as_double(ha.data(), (int)awq_scale->dtype, (size_t)k) : 1.0;
        if (std::fabs(sv) <= 1e-12) sv = 1.0;
        awq_f[(size_t)k] = (float)sv;
        if (has_inv) crt_write_from_double(hinv.data(), (int)inv_scale_out->dtype, (size_t)k, 1.0 / sv);
    }

    std::vector<uint8_t> hq((size_t)N * (size_t)pk, 0);
    std::vector<uint8_t> hsc(W_scales_out->size * crt_dtype_bytes(W_scales_out->dtype), 0);

    bool mt = ((size_t)N * (size_t)K >= 16384U);
    crt_p23_parallel_for((size_t)N, mt, [&](size_t n0, size_t n1) {
        std::vector<float> row((size_t)K);
        for (size_t n = n0; n < n1; ++n) {
            size_t w_off = n * (size_t)K;
            for (int k = 0; k < K; ++k) {
                row[(size_t)k] = (float)crt_read_as_double(hw.data(), (int)W_f32->dtype, w_off + (size_t)k) * awq_f[(size_t)k];
            }
            if (eff_had > 1) crt_p23_fwht_f32(row.data(), K, eff_had);
            uint8_t* q_row = hq.data() + n * (size_t)pk;
            for (int g = 0; g < n_grp; ++g) {
                int k0 = g * eff_gs;
                int k1 = std::min(K, k0 + eff_gs);
                float amax = 0.0f;
                for (int k = k0; k < k1; ++k) amax = std::max(amax, std::fabs(row[(size_t)k]));
                float sc = (amax > 1e-12f) ? (amax / 7.0f) : 1.0f;
                size_t s_idx = n * (size_t)n_grp + (size_t)g;
                crt_write_from_double(hsc.data(), (int)W_scales_out->dtype, s_idx, (double)sc);
                float sc_st = (float)crt_read_as_double(hsc.data(), (int)W_scales_out->dtype, s_idx);
                if (std::fabs(sc_st) <= 1e-15f) sc_st = 1.0f;
                float inv_s = 1.0f / sc_st;
                for (int k = k0; k < k1; ++k) {
                    int q = (int)std::lrint(row[(size_t)k] * inv_s);
                    q = std::max(-7, std::min(7, q));
                    uint8_t nib = (uint8_t)(q & 0x0F);
                    if (k & 1) q_row[k >> 1] |= (uint8_t)(nib << 4);
                    else q_row[k >> 1] |= nib;
                }
            }
        }
    });

    if (ws.resident_dev_ptrs.count(W_q4_out->data)) crt_raw_h2d(W_q4_out->data, hq.data(), hq.size());
    else std::memcpy(W_q4_out->data, hq.data(), hq.size());
    if (ws.resident_dev_ptrs.count(W_scales_out->data)) crt_raw_h2d(W_scales_out->data, hsc.data(), hsc.size());
    else std::memcpy(W_scales_out->data, hsc.data(), hsc.size());
    if (has_inv) {
        if (ws.resident_dev_ptrs.count(inv_scale_out->data)) crt_raw_h2d(inv_scale_out->data, hinv.data(), hinv.size());
        else std::memcpy(inv_scale_out->data, hinv.data(), hinv.size());
    }
}

void vision_linear_tc_forward(
    const Tensor* X,
    const Tensor* W_or_q4,
    const Tensor* W_scales,
    const Tensor* pre_scale,
    const Tensor* bias,
    Tensor* Y,
    int in_features,
    int out_features,
    int group_size,
    int hadamard_block,
    int act_mode,
    int tc_mode
) {
    if (!X || !W_or_q4 || !Y || !X->data || !W_or_q4->data || !Y->data) return;
    if (X->ndim < 2 || Y->ndim < 2) return;
    int K = in_features > 0 ? in_features : X->shape[X->ndim - 1];
    int N = out_features > 0 ? out_features : Y->shape[Y->ndim - 1];
    if (K <= 0 || N <= 0 || X->shape[X->ndim - 1] != K || Y->shape[Y->ndim - 1] != N) return;
    size_t M = X->size / (size_t)K;
    if (M == 0 || Y->size != M * (size_t)N) return;

    int is_int4 = (W_or_q4->dtype == DTYPE_UINT8);
    int eff_gs = group_size > 0 ? group_size : 32;
    int n_grp = (K + eff_gs - 1) / eff_gs;
    int pk = (K + 1) / 2;
    if (is_int4) {
        if (!W_scales || !W_scales->data) return;
        if (W_or_q4->size < (size_t)N * (size_t)pk || W_scales->size < (size_t)N * (size_t)n_grp) return;
    } else {
        if (W_or_q4->size < (size_t)N * (size_t)K) return;
    }

    int eff_tc = crt_p23_resolve_tc_mode(tc_mode, (int)W_or_q4->dtype);
    int eff_had = crt_p23_resolve_had_blk(K, hadamard_block);
    int has_pre = (pre_scale && pre_scale->data && pre_scale->size >= (size_t)K) ? 1 : 0;
    int has_bias = (bias && bias->data && bias->size >= (size_t)N) ? 1 : 0;

    int M_pad = (int)(((M + 31U) / 32U) * 32U);
    int K_pad = ((K + 31) / 32) * 32;
    int N_pad = ((N + 31) / 32) * 32;
    uint64_t mma_tiles = (eff_tc != VISION_TC_MODE_FP32)
        ? ((uint64_t)(M_pad / 16) * (uint64_t)(N_pad / 16) * (uint64_t)(K_pad / 16))
        : 0ULL;
    uint64_t fp32_w_bytes = (uint64_t)N * (uint64_t)K * 4ULL;
    uint64_t act_w_bytes = is_int4
        ? ((uint64_t)N * (uint64_t)pk + (uint64_t)N * (uint64_t)n_grp * (uint64_t)crt_dtype_bytes(W_scales->dtype))
        : ((uint64_t)N * (uint64_t)K * (uint64_t)crt_dtype_bytes(W_or_q4->dtype));
    if (has_pre) act_w_bytes += (uint64_t)K * (uint64_t)crt_dtype_bytes(pre_scale->dtype);

    {
        auto& tel = crt_vtc_tel();
        tel.linear_tc_calls.fetch_add(1, std::memory_order_relaxed);
        if (eff_tc == VISION_TC_MODE_FP16_TC) tel.fp16_tc_calls.fetch_add(1, std::memory_order_relaxed);
        else if (eff_tc == VISION_TC_MODE_BF16_TC) tel.bf16_tc_calls.fetch_add(1, std::memory_order_relaxed);
        else tel.fp32_calls.fetch_add(1, std::memory_order_relaxed);
        if (is_int4) tel.int4_linear_calls.fetch_add(1, std::memory_order_relaxed);
        if (has_pre) tel.awq_scaled_calls.fetch_add(1, std::memory_order_relaxed);
        if (eff_had > 1) tel.hadamard_rotated_rows.fetch_add((uint64_t)M, std::memory_order_relaxed);
        if (act_mode != VISION_ACT_NONE) tel.fused_activation_calls.fetch_add(1, std::memory_order_relaxed);
        tel.mma_16x16x16_tiles.fetch_add(mma_tiles, std::memory_order_relaxed);
        tel.weight_bytes_actual_read.fetch_add(act_w_bytes, std::memory_order_relaxed);
        tel.weight_bytes_fp32_baseline.fetch_add(fp32_w_bytes, std::memory_order_relaxed);
        tel.last_group_size.store(is_int4 ? eff_gs : 0, std::memory_order_relaxed);
        tel.last_hadamard_block.store(eff_had, std::memory_order_relaxed);
        tel.last_act_mode.store(act_mode, std::memory_order_relaxed);
        tel.last_effective_tc_mode.store(eff_tc, std::memory_order_relaxed);
    }

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dx = crt_upload_input(0, X);
    const void* dw = crt_upload_input(1, W_or_q4);
    const void* dsc = is_int4 ? crt_upload_input(2, W_scales) : nullptr;
    const void* dpre = has_pre ? crt_upload_input(3, pre_scale) : nullptr;
    const void* dbias = has_bias ? crt_upload_input(4, bias) : nullptr;
    void* dy = crt_prepare_output(5, Y);
    if (!dx || !dw || !dy || (is_int4 && !dsc)) return;

#if defined(__CUDACC__)
    cudaStream_t st = crt_p23_stream(ws);
    if (eff_tc == VISION_TC_MODE_FP16_TC) {
        void* dx_pad = crt_acquire_scratch(6, (size_t)M_pad * (size_t)K_pad * sizeof(__half));
        if (!dx_pad) return;
        size_t smem_b = (size_t)std::max(K, 32) * sizeof(float);
        crt_p23_x_preproc_fwht_kernel<__half, false><<<(unsigned)M_pad, 128, smem_b, st>>>(
            dx, (int)X->dtype, dpre, has_pre ? (int)pre_scale->dtype : DTYPE_FLOAT32, has_pre,
            (__half*)dx_pad, (int)M, K, M_pad, K_pad, eff_had
        );
        dim3 grid((unsigned)(N_pad / 32), (unsigned)(M_pad / 32), 1);
        if (is_int4) {
            crt_p23_vision_w4_wmma_tc_kernel<__half, false><<<grid, 128, 0, st>>>(
                (const __half*)dx_pad, (const uint8_t*)dw, dsc, (int)W_scales->dtype,
                dbias, has_bias ? (int)bias->dtype : DTYPE_FLOAT32, has_bias,
                dy, (int)Y->dtype, (int)M, K, N, K_pad, pk, eff_gs, n_grp, act_mode
            );
        } else {
            crt_p23_vision_dense_wmma_tc_kernel<__half, false><<<grid, 128, 0, st>>>(
                (const __half*)dx_pad, dw, (int)W_or_q4->dtype,
                dbias, has_bias ? (int)bias->dtype : DTYPE_FLOAT32, has_bias,
                dy, (int)Y->dtype, (int)M, K, N, K_pad, act_mode
            );
        }
    } else if (eff_tc == VISION_TC_MODE_BF16_TC) {
        void* dx_pad = crt_acquire_scratch(6, (size_t)M_pad * (size_t)K_pad * sizeof(__nv_bfloat16));
        if (!dx_pad) return;
        size_t smem_b = (size_t)std::max(K, 32) * sizeof(float);
        crt_p23_x_preproc_fwht_kernel<__nv_bfloat16, true><<<(unsigned)M_pad, 128, smem_b, st>>>(
            dx, (int)X->dtype, dpre, has_pre ? (int)pre_scale->dtype : DTYPE_FLOAT32, has_pre,
            (__nv_bfloat16*)dx_pad, (int)M, K, M_pad, K_pad, eff_had
        );
        dim3 grid((unsigned)(N_pad / 32), (unsigned)(M_pad / 32), 1);
        if (is_int4) {
            crt_p23_vision_w4_wmma_tc_kernel<__nv_bfloat16, true><<<grid, 128, 0, st>>>(
                (const __nv_bfloat16*)dx_pad, (const uint8_t*)dw, dsc, (int)W_scales->dtype,
                dbias, has_bias ? (int)bias->dtype : DTYPE_FLOAT32, has_bias,
                dy, (int)Y->dtype, (int)M, K, N, K_pad, pk, eff_gs, n_grp, act_mode
            );
        } else {
            crt_p23_vision_dense_wmma_tc_kernel<__nv_bfloat16, true><<<grid, 128, 0, st>>>(
                (const __nv_bfloat16*)dx_pad, dw, (int)W_or_q4->dtype,
                dbias, has_bias ? (int)bias->dtype : DTYPE_FLOAT32, has_bias,
                dy, (int)Y->dtype, (int)M, K, N, K_pad, act_mode
            );
        }
    } else {
        void* dx_prep = crt_acquire_scratch(6, M * (size_t)K * sizeof(float));
        if (!dx_prep) return;

        std::vector<uint8_t> hx(X->size * crt_dtype_bytes(X->dtype));
        crt_raw_d2h(hx.data(), dx, hx.size());
        std::vector<float> hxp(M * (size_t)K);
        std::vector<float> hpre((size_t)K, 1.0f);
        if (has_pre) {
            std::vector<uint8_t> hp(pre_scale->size * crt_dtype_bytes(pre_scale->dtype));
            crt_raw_d2h(hp.data(), dpre, hp.size());
            for (int k = 0; k < K; ++k) hpre[(size_t)k] = (float)crt_read_as_double(hp.data(), (int)pre_scale->dtype, (size_t)k);
        }
        for (size_t m = 0; m < M; ++m) {
            float* xr = hxp.data() + m * (size_t)K;
            for (int k = 0; k < K; ++k) {
                xr[k] = (float)crt_read_as_double(hx.data(), (int)X->dtype, m * (size_t)K + (size_t)k) * hpre[(size_t)k];
            }
            if (eff_had > 1) crt_p23_fwht_f32(xr, K, eff_had);
        }
        crt_raw_h2d(dx_prep, hxp.data(), hxp.size() * sizeof(float));
        dim3 grid((unsigned)((N + 127) / 128), (unsigned)M, 1);
        crt_p23_vision_fp32_kernel<<<grid, 128, 0, st>>>(
            (const float*)dx_prep, dw, (int)W_or_q4->dtype, is_int4,
            dsc, is_int4 ? (int)W_scales->dtype : DTYPE_FLOAT32, pk, eff_gs, n_grp,
            dbias, has_bias ? (int)bias->dtype : DTYPE_FLOAT32, has_bias,
            dy, (int)Y->dtype, (int)M, K, N, act_mode
        );
    }
#else
    std::vector<float> pre_f((size_t)K, 1.0f);
    if (has_pre) {
        for (int k = 0; k < K; ++k) pre_f[(size_t)k] = (float)crt_read_as_double(dpre, (int)pre_scale->dtype, (size_t)k);
    }
    std::vector<float> bias_f((size_t)N, 0.0f);
    if (has_bias) {
        for (int n = 0; n < N; ++n) bias_f[(size_t)n] = (float)crt_read_as_double(dbias, (int)bias->dtype, (size_t)n);
    }

    std::vector<float> x_prep(M * (size_t)K);
    bool mt_x = (M * (size_t)K >= 16384U);
    int dt_x = (int)X->dtype;
    crt_p23_parallel_for(M, mt_x, [&](size_t m0, size_t m1) {
        for (size_t m = m0; m < m1; ++m) {
            float* xr = x_prep.data() + m * (size_t)K;
            size_t xb = m * (size_t)K;
            if (dt_x == DTYPE_FLOAT32) {
                const float* xs = (const float*)dx + xb;
                if (has_pre) {
                    for (int k = 0; k < K; ++k) xr[k] = xs[k] * pre_f[(size_t)k];
                } else {
                    std::memcpy(xr, xs, (size_t)K * sizeof(float));
                }
            } else {
                for (int k = 0; k < K; ++k) {
                    float v = (float)crt_read_as_double(dx, dt_x, xb + (size_t)k);
                    xr[k] = has_pre ? (v * pre_f[(size_t)k]) : v;
                }
            }
            if (eff_had > 1) crt_p23_fwht_f32(xr, K, eff_had);
            if (eff_tc != VISION_TC_MODE_FP32) {
                for (int k = 0; k < K; ++k) xr[k] = crt_p23_round_tc(xr[k], eff_tc);
            }
        }
    });

    std::vector<float> w_nk((size_t)N * (size_t)K);
    bool mt_w = ((size_t)N * (size_t)K >= 16384U);
    const auto& lut = crt_p23_lut();
    int dt_w = (int)W_or_q4->dtype;
    int dt_sc = is_int4 ? (int)W_scales->dtype : DTYPE_FLOAT32;
    crt_p23_parallel_for((size_t)N, mt_w, [&](size_t n0, size_t n1) {
        for (size_t n = n0; n < n1; ++n) {
            float* wr = w_nk.data() + n * (size_t)K;
            if (is_int4) {
                const uint8_t* qr = (const uint8_t*)dw + n * (size_t)pk;
                for (int g = 0; g < n_grp; ++g) {
                    int k0 = g * eff_gs;
                    int k1 = std::min(K, k0 + eff_gs);
                    float sc = (dt_sc == DTYPE_FLOAT16)
                        ? crt_f16_to_f32(((const uint16_t*)dsc)[n * (size_t)n_grp + (size_t)g])
                        : (float)crt_read_as_double(dsc, dt_sc, n * (size_t)n_grp + (size_t)g);
                    int k = k0;
                    if ((k & 1) != 0 && k < k1) {
                        wr[k] = crt_p23_round_tc(lut.pair[qr[k >> 1]][1] * sc, eff_tc);
                        ++k;
                    }
                    for (; k + 2 <= k1; k += 2) {
                        const float* pr = lut.pair[qr[k >> 1]];
                        wr[k] = crt_p23_round_tc(pr[0] * sc, eff_tc);
                        wr[k + 1] = crt_p23_round_tc(pr[1] * sc, eff_tc);
                    }
                    if (k < k1) {
                        wr[k] = crt_p23_round_tc(lut.pair[qr[k >> 1]][0] * sc, eff_tc);
                    }
                }
            } else if (dt_w == DTYPE_FLOAT16) {
                const uint16_t* ws16 = (const uint16_t*)dw + n * (size_t)K;
                for (int k = 0; k < K; ++k) {
                    float v = crt_f16_to_f32(ws16[k]);
                    wr[k] = (eff_tc == VISION_TC_MODE_BF16_TC) ? crt_p23_round_tc(v, eff_tc) : v;
                }
            } else if (dt_w == DTYPE_BFLOAT16) {
                const uint16_t* ws16 = (const uint16_t*)dw + n * (size_t)K;
                for (int k = 0; k < K; ++k) {
                    float v = crt_bf16_to_f32(ws16[k]);
                    wr[k] = (eff_tc == VISION_TC_MODE_FP16_TC) ? crt_p23_round_tc(v, eff_tc) : v;
                }
            } else if (dt_w == DTYPE_FLOAT32) {
                const float* wsf = (const float*)dw + n * (size_t)K;
                if (eff_tc == VISION_TC_MODE_FP32) {
                    std::memcpy(wr, wsf, (size_t)K * sizeof(float));
                } else {
                    for (int k = 0; k < K; ++k) wr[k] = crt_p23_round_tc(wsf[k], eff_tc);
                }
            } else {
                size_t wb = n * (size_t)K;
                for (int k = 0; k < K; ++k) {
                    float v = (float)crt_read_as_double(dw, dt_w, wb + (size_t)k);
                    wr[k] = crt_p23_round_tc(v, eff_tc);
                }
            }
        }
    });

    crt_p23_host_sim_gemm_epilogue(
        x_prep.data(), w_nk.data(), bias_f.data(), has_bias,
        dy, (int)Y->dtype, M, K, N, act_mode
    );
#endif
    crt_download_output(Y, dy);
}

void cuda_vision_tc_reset_stats(void) {
    auto& tel = crt_vtc_tel();
    tel.linear_tc_calls.store(0, std::memory_order_relaxed);
    tel.patch_tc_calls.store(0, std::memory_order_relaxed);
    tel.fp16_tc_calls.store(0, std::memory_order_relaxed);
    tel.bf16_tc_calls.store(0, std::memory_order_relaxed);
    tel.fp32_calls.store(0, std::memory_order_relaxed);
    tel.int4_linear_calls.store(0, std::memory_order_relaxed);
    tel.awq_scaled_calls.store(0, std::memory_order_relaxed);
    tel.hadamard_rotated_rows.store(0, std::memory_order_relaxed);
    tel.fused_activation_calls.store(0, std::memory_order_relaxed);
    tel.mma_16x16x16_tiles.store(0, std::memory_order_relaxed);
    tel.weight_bytes_actual_read.store(0, std::memory_order_relaxed);
    tel.weight_bytes_fp32_baseline.store(0, std::memory_order_relaxed);
    tel.last_group_size.store(0, std::memory_order_relaxed);
    tel.last_hadamard_block.store(0, std::memory_order_relaxed);
    tel.last_act_mode.store(0, std::memory_order_relaxed);
    tel.last_effective_tc_mode.store(0, std::memory_order_relaxed);
}

void cuda_vision_tc_set_default_policy(int default_tc_mode, int enable_patch_tc) {
    auto& tel = crt_vtc_tel();
    if (default_tc_mode >= VISION_TC_MODE_AUTO && default_tc_mode <= VISION_TC_MODE_FP32) {
        tel.default_tc_mode.store(default_tc_mode, std::memory_order_relaxed);
    }
    if (enable_patch_tc >= 0) {
        tel.enable_patch_tc.store(enable_patch_tc ? 1 : 0, std::memory_order_relaxed);
    }
}

void cuda_vision_tc_get_stats(uint64_t* out_counters12, int* out_last_params4) {
    auto& tel = crt_vtc_tel();
    if (out_counters12) {
        out_counters12[0] = tel.linear_tc_calls.load(std::memory_order_relaxed);
        out_counters12[1] = tel.patch_tc_calls.load(std::memory_order_relaxed);
        out_counters12[2] = tel.fp16_tc_calls.load(std::memory_order_relaxed);
        out_counters12[3] = tel.bf16_tc_calls.load(std::memory_order_relaxed);
        out_counters12[4] = tel.fp32_calls.load(std::memory_order_relaxed);
        out_counters12[5] = tel.int4_linear_calls.load(std::memory_order_relaxed);
        out_counters12[6] = tel.awq_scaled_calls.load(std::memory_order_relaxed);
        out_counters12[7] = tel.hadamard_rotated_rows.load(std::memory_order_relaxed);
        out_counters12[8] = tel.fused_activation_calls.load(std::memory_order_relaxed);
        out_counters12[9] = tel.mma_16x16x16_tiles.load(std::memory_order_relaxed);
        out_counters12[10] = tel.weight_bytes_actual_read.load(std::memory_order_relaxed);
        out_counters12[11] = tel.weight_bytes_fp32_baseline.load(std::memory_order_relaxed);
    }
    if (out_last_params4) {
        out_last_params4[0] = tel.last_group_size.load(std::memory_order_relaxed);
        out_last_params4[1] = tel.last_hadamard_block.load(std::memory_order_relaxed);
        out_last_params4[2] = tel.last_act_mode.load(std::memory_order_relaxed);
        out_last_params4[3] = tel.last_effective_tc_mode.load(std::memory_order_relaxed);
    }
}

}
