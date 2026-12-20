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

static cudaStream_t crt_p19_stream(CrtWorkspace& ws) {
    if (!ws.stream_ready) {
        if (cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking) == cudaSuccess) {
            ws.stream_ready = true;
        }
    }
    return ws.stream;
}

__device__ __forceinline__ void crt_p19_cp_async16(void* smem_ptr, const void* gmem_ptr, bool pred) {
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

__device__ __forceinline__ void crt_p19_cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void crt_p19_cp_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}
#endif

namespace {

struct CrtGdnWyPolicyAndStats {
    std::atomic<int> default_tc_mode{GDN_TC_MODE_AUTO};
    std::atomic<int> default_chunk_size{64};
    std::atomic<int> min_wy_seq_len{16};
    std::atomic<uint64_t> total_calls{0};
    std::atomic<uint64_t> wy_fp16_tc_calls{0};
    std::atomic<uint64_t> wy_bf16_tc_calls{0};
    std::atomic<uint64_t> wy_fp32_calls{0};
    std::atomic<uint64_t> scalar_seq_calls{0};
    std::atomic<uint64_t> total_chunks{0};
    std::atomic<uint64_t> total_tokens{0};
    std::atomic<uint64_t> mma_16x16x16_tiles{0};
    std::atomic<uint64_t> block_ut16_inversions{0};
    std::atomic<uint64_t> state_io_bytes_saved{0};
    std::atomic<int> last_chunk_size{0};
    std::atomic<int> last_effective_tc_mode{0};
};

CrtGdnWyPolicyAndStats& crt_gdn_wy_telemetry() {
    static CrtGdnWyPolicyAndStats st;
    return st;
}

}

CRT_HOST_DEVICE static inline float crt_p19_silu_f(float x) {
    if (isnan(x)) return NAN;
    if (x < -80.0f) return 0.0f;
    return (x > 80.0f) ? x : (x / (1.0f + expf(-x)));
}

CRT_HOST_DEVICE static inline float crt_p19_sigmoid_f(float x) {
    if (isnan(x)) return NAN;
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

CRT_HOST_DEVICE static inline float crt_p19_softplus_f(float x) {
    if (isnan(x)) return NAN;
    if (x > 30.0f) return x;
    if (x < -40.0f) return expf(x);
    return (x > 0.0f ? x : 0.0f) + log1pf(expf(-fabsf(x)));
}

CRT_HOST_DEVICE static inline float crt_p19_quant_tc(float x, int mode) {
    if (mode == GDN_TC_MODE_WY_FP16_TC) return crt_f16_to_f32(crt_f32_to_f16(x));
    if (mode == GDN_TC_MODE_WY_BF16_TC) return crt_bf16_to_f32(crt_f32_to_bf16(x));
    return x;
}

CRT_HOST_DEVICE static inline float crt_p19_rd_f32(const void* data, int dt, size_t idx) {
    if (dt == DTYPE_FLOAT32) return ((const float*)data)[idx];
    return (float)crt_read_as_double(data, dt, idx);
}

CRT_HOST_DEVICE static inline void crt_p19_wr_f32(void* data, int dt, size_t idx, float v) {
    if (dt == DTYPE_FLOAT32) ((float*)data)[idx] = v;
    else crt_write_from_double(data, dt, idx, (double)v);
}

struct CrtGdnWyCfg {
    int B;
    int T;
    int C_qkv;
    int hk_cnt;
    int hv_cnt;
    int dk;
    int dv;
    int Dk;
    int Dv;
    int q_dim;
    int v_dim;
    int K;
    int st_len;
    int C;
    int num_chunks;
    int eff_mode;
    int has_cb;
    int has_dtb;
    int has_pconv;
    int has_nconv;
    int has_pssm;
    int has_nssm;
    float eps;
    int dt_qkv;
    int dt_z;
    int dt_b;
    int dt_a;
    int dt_cw;
    int dt_cb;
    int dt_alog;
    int dt_dtb;
    int dt_nw;
    int dt_pconv;
    int dt_pssm;
    int dt_out;
    int dt_nconv;
    int dt_nssm;
};

CRT_HOST_DEVICE static void crt_p19_eval_conv_bc(
    size_t bc, const CrtGdnWyCfg& cfg,
    const void* dqkv, const void* dcw, const void* dcb, const void* dpconv,
    float* dconv_act, void* dnconv
) {
    int b = (int)(bc / (size_t)cfg.C_qkv);
    int c = (int)(bc % (size_t)cfg.C_qkv);
    float hist[16];
    int eff_st = cfg.st_len <= 16 ? cfg.st_len : 16;
    size_t pc_base = bc * (size_t)cfg.st_len;
    for (int s = 0; s < eff_st; ++s) {
        hist[s] = cfg.has_pconv ? crt_p19_rd_f32(dpconv, cfg.dt_pconv, pc_base + (size_t)s) : 0.0f;
    }
    float cb_v = cfg.has_cb ? crt_p19_rd_f32(dcb, cfg.dt_cb, (size_t)c) : 0.0f;
    size_t w_base = (size_t)c * (size_t)cfg.K;
    float w_loc[16];
    int eff_k = cfg.K <= 16 ? cfg.K : 16;
    for (int j = 0; j < eff_k; ++j) w_loc[j] = crt_p19_rd_f32(dcw, cfg.dt_cw, w_base + (size_t)j);
    for (int t = 0; t < cfg.T; ++t) {
        float acc = cb_v;
        for (int j = 0; j < cfg.K; ++j) {
            int p = t + j;
            float xv = 0.0f;
            if (p < cfg.st_len) {
                xv = (p < eff_st) ? hist[p] : (cfg.has_pconv ? crt_p19_rd_f32(dpconv, cfg.dt_pconv, pc_base + (size_t)p) : 0.0f);
            } else {
                xv = crt_p19_rd_f32(dqkv, cfg.dt_qkv, ((size_t)b * (size_t)cfg.T + (size_t)(p - cfg.st_len)) * (size_t)cfg.C_qkv + (size_t)c);
            }
            float wv = (j < eff_k) ? w_loc[j] : crt_p19_rd_f32(dcw, cfg.dt_cw, w_base + (size_t)j);
            acc += xv * wv;
        }
        dconv_act[((size_t)b * (size_t)cfg.T + (size_t)t) * (size_t)cfg.C_qkv + (size_t)c] = crt_p19_silu_f(acc);
    }
    if (cfg.has_nconv && dnconv) {
        for (int s = 0; s < cfg.st_len; ++s) {
            int p = cfg.T + s;
            float sv = 0.0f;
            if (p < cfg.st_len) {
                sv = (p < eff_st) ? hist[p] : (cfg.has_pconv ? crt_p19_rd_f32(dpconv, cfg.dt_pconv, pc_base + (size_t)p) : 0.0f);
            } else {
                sv = crt_p19_rd_f32(dqkv, cfg.dt_qkv, ((size_t)b * (size_t)cfg.T + (size_t)(p - cfg.st_len)) * (size_t)cfg.C_qkv + (size_t)c);
            }
            crt_p19_wr_f32(dnconv, cfg.dt_nconv, pc_base + (size_t)s, sv);
        }
    }
}

#if defined(__CUDACC__)
CRT_GLOBAL static void crt_p19_conv_kernel(
    size_t total_bc, CrtGdnWyCfg cfg,
    const void* dqkv, const void* dcw, const void* dcb, const void* dpconv,
    float* dconv_act, void* dnconv
) {
    size_t bc = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (bc < total_bc) crt_p19_eval_conv_bc(bc, cfg, dqkv, dcw, dcb, dpconv, dconv_act, dnconv);
}

CRT_GLOBAL static void crt_p19_l2norm_qk_kernel(
    size_t total_bthk, CrtGdnWyCfg cfg,
    const float* dconv_act, float* dq_hat, float* dk_hat
) {
    size_t idx = (size_t)blockIdx.x;
    if (idx >= total_bthk) return;
    int tid = (int)threadIdx.x;
    int nthreads = (int)blockDim.x;
    int hk = (int)(idx % (size_t)cfg.hk_cnt);
    size_t bt_i = idx / (size_t)cfg.hk_cnt;
    const float* q_src = dconv_act + bt_i * (size_t)cfg.C_qkv + (size_t)(hk * cfg.dk);
    const float* k_src = dconv_act + bt_i * (size_t)cfg.C_qkv + (size_t)(cfg.q_dim + hk * cfg.dk);
    __shared__ float sm_qsq[128];
    __shared__ float sm_ksq[128];
    float lq = 0.0f, lk = 0.0f;
    for (int d = tid; d < cfg.dk; d += nthreads) {
        lq += q_src[d] * q_src[d];
        lk += k_src[d] * k_src[d];
    }
    sm_qsq[tid] = lq;
    sm_ksq[tid] = lk;
    __syncthreads();
    for (int st = nthreads >> 1; st > 0; st >>= 1) {
        if (tid < st) {
            sm_qsq[tid] += sm_qsq[tid + st];
            sm_ksq[tid] += sm_ksq[tid + st];
        }
        __syncthreads();
    }
    float sc_q = rsqrtf((float)cfg.dk) * rsqrtf(sm_qsq[0] + cfg.eps);
    float sc_k = rsqrtf(sm_ksq[0] + cfg.eps);
    float* q_dst = dq_hat + idx * (size_t)cfg.Dk;
    float* k_dst = dk_hat + idx * (size_t)cfg.Dk;
    for (int d = tid; d < cfg.Dk; d += nthreads) {
        q_dst[d] = (d < cfg.dk) ? (q_src[d] * sc_q) : 0.0f;
        k_dst[d] = (d < cfg.dk) ? (k_src[d] * sc_k) : 0.0f;
    }
}

__device__ static void crt_p19_cta_gemm_tc(
    const float* A, const float* B, float* C_out,
    int M, int K, int N, int b_transposed, int eff_mode,
    float sm_stg_a[4][256], float sm_stg_b[4][256],
    uint16_t sm_a[4][384], uint16_t sm_b[4][384], float sm_c[4][256]
) {
    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int tiles_m = M >> 4;
    int tiles_n = N >> 4;
    int total_tiles = tiles_m * tiles_n;
    int tiles_k = K >> 4;

    for (int tile_idx = warp_id; tile_idx < total_tiles; tile_idx += 4) {
        int tm = (tile_idx / tiles_n) << 4;
        int tn = (tile_idx % tiles_n) << 4;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        if (eff_mode == GDN_TC_MODE_WY_FP16_TC) {
            half* sA = reinterpret_cast<half*>(sm_a[warp_id]);
            half* sB = reinterpret_cast<half*>(sm_b[warp_id]);
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> fa;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::row_major> fb;
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc;
            nvcuda::wmma::fill_fragment(fc, 0.0f);
            for (int tk = 0; tk < tiles_k; ++tk) {
                int kb = tk << 4;
                for (int idx4 = lane; idx4 < 64; idx4 += 32) {
                    int r = idx4 >> 2, c4 = (idx4 & 3) << 2;
                    crt_p19_cp_async16(&sm_stg_a[warp_id][(r << 4) + c4], &A[(tm + r) * K + (kb + c4)], true);
                    if (!b_transposed) {
                        crt_p19_cp_async16(&sm_stg_b[warp_id][(r << 4) + c4], &B[(kb + r) * N + (tn + c4)], true);
                    }
                }
                crt_p19_cp_commit();
                crt_p19_cp_wait_all();
                __syncwarp();
                for (int i = lane; i < 256; i += 32) {
                    int r = i >> 4, c = i & 15;
                    sA[r * 24 + c] = __float2half(sm_stg_a[warp_id][i]);
                    float bv = b_transposed ? B[(tn + c) * K + (kb + r)] : sm_stg_b[warp_id][i];
                    sB[r * 24 + c] = __float2half(bv);
                }
                __syncwarp();
                nvcuda::wmma::load_matrix_sync(fa, sA, 24);
                nvcuda::wmma::load_matrix_sync(fb, sB, 24);
                nvcuda::wmma::mma_sync(fc, fa, fb, fc);
                __syncwarp();
            }
            nvcuda::wmma::store_matrix_sync(sm_c[warp_id], fc, 16, nvcuda::wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < 256; i += 32) {
                int r = i >> 4, c = i & 15;
                C_out[(tm + r) * N + (tn + c)] = sm_c[warp_id][i];
            }
            continue;
        }
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        if (eff_mode == GDN_TC_MODE_WY_BF16_TC) {
            __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(sm_a[warp_id]);
            __nv_bfloat16* sB = reinterpret_cast<__nv_bfloat16*>(sm_b[warp_id]);
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fb;
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc;
            nvcuda::wmma::fill_fragment(fc, 0.0f);
            for (int tk = 0; tk < tiles_k; ++tk) {
                int kb = tk << 4;
                for (int idx4 = lane; idx4 < 64; idx4 += 32) {
                    int r = idx4 >> 2, c4 = (idx4 & 3) << 2;
                    crt_p19_cp_async16(&sm_stg_a[warp_id][(r << 4) + c4], &A[(tm + r) * K + (kb + c4)], true);
                    if (!b_transposed) {
                        crt_p19_cp_async16(&sm_stg_b[warp_id][(r << 4) + c4], &B[(kb + r) * N + (tn + c4)], true);
                    }
                }
                crt_p19_cp_commit();
                crt_p19_cp_wait_all();
                __syncwarp();
                for (int i = lane; i < 256; i += 32) {
                    int r = i >> 4, c = i & 15;
                    sA[r * 24 + c] = __float2bfloat16(sm_stg_a[warp_id][i]);
                    float bv = b_transposed ? B[(tn + c) * K + (kb + r)] : sm_stg_b[warp_id][i];
                    sB[r * 24 + c] = __float2bfloat16(bv);
                }
                __syncwarp();
                nvcuda::wmma::load_matrix_sync(fa, sA, 24);
                nvcuda::wmma::load_matrix_sync(fb, sB, 24);
                nvcuda::wmma::mma_sync(fc, fa, fb, fc);
                __syncwarp();
            }
            nvcuda::wmma::store_matrix_sync(sm_c[warp_id], fc, 16, nvcuda::wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < 256; i += 32) {
                int r = i >> 4, c = i & 15;
                C_out[(tm + r) * N + (tn + c)] = sm_c[warp_id][i];
            }
            continue;
        }
#endif
        for (int i = lane; i < 256; i += 32) {
            int r = tm + (i >> 4), c = tn + (i & 15);
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                float av = crt_p19_quant_tc(A[r * K + k], eff_mode);
                float bv = crt_p19_quant_tc(b_transposed ? B[c * K + k] : B[k * N + c], eff_mode);
                acc += av * bv;
            }
            C_out[r * N + c] = acc;
        }
    }
    __syncthreads();
}

__device__ static void crt_p19_cta_invert_block_ut16(
    const float* L, float* T_inv, int C, float sm_tile[4][256]
) {
    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    for (int idx = tid; idx < C * C; idx += 128) {
        int r = idx / C, c = idx % C;
        T_inv[idx] = (r == c) ? 1.0f : 0.0f;
    }
    __syncthreads();
    int nb = C >> 4;
    for (int b = warp_id; b < nb; b += 4) {
        int base = b << 4;
        for (int r = 1; r < 16; ++r) {
            if (lane < r) {
                int c = lane;
                float acc = 0.0f;
                for (int k = c; k < r; ++k) {
                    acc += L[(base + r) * C + (base + k)] * T_inv[(base + k) * C + (base + c)];
                }
                T_inv[(base + r) * C + (base + c)] = -acc;
            }
            __syncwarp();
        }
    }
    __syncthreads();
    for (int b = 1; b < nb; ++b) {
        int rb = b << 4;
        for (int a = warp_id; a < b; a += 4) {
            int ca = a << 4;
            for (int i = lane; i < 256; i += 32) {
                int r = i >> 4, c = i & 15;
                float sum_v = 0.0f;
                for (int m = a; m < b; ++m) {
                    int cm = m << 4;
                    for (int k = 0; k < 16; ++k) {
                        sum_v += L[(rb + r) * C + (cm + k)] * T_inv[(cm + k) * C + (ca + c)];
                    }
                }
                sm_tile[warp_id][i] = sum_v;
            }
            __syncwarp();
            for (int i = lane; i < 256; i += 32) {
                int r = i >> 4, c = i & 15;
                float acc = 0.0f;
                for (int k = 0; k <= r; ++k) {
                    acc += T_inv[(rb + r) * C + (rb + k)] * sm_tile[warp_id][(k << 4) + c];
                }
                T_inv[(rb + r) * C + (ca + c)] = -acc;
            }
            __syncwarp();
        }
        __syncthreads();
    }
}

CRT_GLOBAL static void crt_p19_wy_factors_tc_kernel(
    CrtGdnWyCfg cfg,
    const float* dconv_act, const float* dq_hat, const float* dk_hat,
    const void* dbg, const void* dag, const void* dalog, const void* ddtb,
    float* dg_cum, float* dQc, float* dKc, float* dKbg, float* dVb,
    float* dL_all, float* dT_all, float* dA_intra, float* dU_all, float* dW_all
) {
    int ch = (int)blockIdx.x;
    size_t bhv = (size_t)blockIdx.y;
    if (ch >= cfg.num_chunks || bhv >= (size_t)cfg.B * (size_t)cfg.hv_cnt) return;
    int tid = (int)threadIdx.x;
    int b = (int)(bhv / (size_t)cfg.hv_cnt);
    int hv = (int)(bhv % (size_t)cfg.hv_cnt);
    int hk = hv / (cfg.hv_cnt / cfg.hk_cnt);
    size_t job = bhv * (size_t)cfg.num_chunks + (size_t)ch;
    int C = cfg.C, Dk = cfg.Dk, Dv = cfg.Dv;
    int c0 = ch * C;
    int cl = (c0 + C <= cfg.T) ? C : (cfg.T - c0);

    __shared__ alignas(16) float sm_stg_a[4][256];
    __shared__ alignas(16) float sm_stg_b[4][256];
    __shared__ alignas(16) uint16_t sm_a[4][384];
    __shared__ alignas(16) uint16_t sm_b[4][384];
    __shared__ alignas(16) float sm_c[4][256];
    __shared__ float sm_g[128];
    __shared__ float sm_beta[128];

    if (tid == 0) {
        float exp_A = expf(crt_p19_rd_f32(dalog, cfg.dt_alog, (size_t)hv));
        float dtb_v = cfg.has_dtb ? crt_p19_rd_f32(ddtb, cfg.dt_dtb, (size_t)hv) : 0.0f;
        float g_run = 0.0f;
        for (int r = 0; r < C; ++r) {
            if (r < cl) {
                size_t bt_i = (size_t)b * (size_t)cfg.T + (size_t)(c0 + r);
                size_t g_idx = bt_i * (size_t)cfg.hv_cnt + (size_t)hv;
                float bt_v = crt_p19_sigmoid_f(crt_p19_rd_f32(dbg, cfg.dt_b, g_idx));
                g_run += -exp_A * crt_p19_softplus_f(crt_p19_rd_f32(dag, cfg.dt_a, g_idx) + dtb_v);
                sm_g[r] = g_run;
                sm_beta[r] = bt_v;
            } else {
                sm_g[r] = g_run;
                sm_beta[r] = 0.0f;
            }
        }
    }
    __syncthreads();

    float* Gc = dg_cum + job * (size_t)C;
    for (int r = tid; r < C; r += 128) Gc[r] = sm_g[r];

    float* Qc = dQc + job * (size_t)(C * Dk);
    float* Kc = dKc + job * (size_t)(C * Dk);
    float* Kbg = dKbg + job * (size_t)(C * Dk);
    float* Vb = dVb + job * (size_t)(C * Dv);
    for (int idx = tid; idx < C * Dk; idx += 128) {
        int r = idx / Dk, d = idx % Dk;
        if (r < cl && d < cfg.dk) {
            size_t bt_i = (size_t)b * (size_t)cfg.T + (size_t)(c0 + r);
            size_t qk_off = (bt_i * (size_t)cfg.hk_cnt + (size_t)hk) * (size_t)Dk + (size_t)d;
            float qv = dq_hat[qk_off], kv = dk_hat[qk_off];
            Qc[idx] = qv;
            Kc[idx] = kv;
            Kbg[idx] = (sm_beta[r] * expf(sm_g[r])) * kv;
        } else {
            Qc[idx] = 0.0f;
            Kc[idx] = 0.0f;
            Kbg[idx] = 0.0f;
        }
    }
    for (int idx = tid; idx < C * Dv; idx += 128) {
        int r = idx / Dv, m = idx % Dv;
        if (r < cl && m < cfg.dv) {
            size_t bt_i = (size_t)b * (size_t)cfg.T + (size_t)(c0 + r);
            float vv = dconv_act[bt_i * (size_t)cfg.C_qkv + (size_t)(2 * cfg.q_dim + hv * cfg.dv + m)];
            Vb[idx] = sm_beta[r] * vv;
        } else {
            Vb[idx] = 0.0f;
        }
    }
    __syncthreads();

    float* Lc = dL_all + job * (size_t)(C * C);
    float* Tc = dT_all + job * (size_t)(C * C);
    float* Ac = dA_intra + job * (size_t)(C * C);
    float* Uc = dU_all + job * (size_t)(C * Dv);
    float* Wc = dW_all + job * (size_t)(C * Dk);

    crt_p19_cta_gemm_tc(Kc, Kc, Lc, C, Dk, C, 1, cfg.eff_mode, sm_stg_a, sm_stg_b, sm_a, sm_b, sm_c);
    crt_p19_cta_gemm_tc(Qc, Kc, Ac, C, Dk, C, 1, cfg.eff_mode, sm_stg_a, sm_stg_b, sm_a, sm_b, sm_c);

    for (int idx = tid; idx < C * C; idx += 128) {
        int r = idx / C, i = idx % C;
        if (r < cl && i < r) {
            Lc[idx] = sm_beta[r] * expf(sm_g[r] - sm_g[i]) * Lc[idx];
        } else {
            Lc[idx] = 0.0f;
        }
        if (r < cl && i <= r) {
            Ac[idx] = expf(sm_g[r] - sm_g[i]) * Ac[idx];
        } else {
            Ac[idx] = 0.0f;
        }
    }
    __syncthreads();

    crt_p19_cta_invert_block_ut16(Lc, Tc, C, sm_c);
    crt_p19_cta_gemm_tc(Tc, Vb, Uc, C, C, Dv, 0, cfg.eff_mode, sm_stg_a, sm_stg_b, sm_a, sm_b, sm_c);
    crt_p19_cta_gemm_tc(Tc, Kbg, Wc, C, C, Dk, 0, cfg.eff_mode, sm_stg_a, sm_stg_b, sm_a, sm_b, sm_c);
}

CRT_GLOBAL static void crt_p19_wy_state_scan_tc_kernel(
    CrtGdnWyCfg cfg,
    const float* dq_hat, const float* dk_hat,
    const float* dg_cum, const float* dA_intra, const float* dU_all, const float* dW_all,
    const void* dz, const void* dnw, const void* dpssm,
    float* dwork_ssm, float* dscan_ws, void* dout, void* dnssm
) {
    size_t bhv = (size_t)blockIdx.x;
    if (bhv >= (size_t)cfg.B * (size_t)cfg.hv_cnt) return;
    int tid = (int)threadIdx.x;
    int b = (int)(bhv / (size_t)cfg.hv_cnt);
    int hv = (int)(bhv % (size_t)cfg.hv_cnt);
    int hk = hv / (cfg.hv_cnt / cfg.hk_cnt);
    int C = cfg.C, Dk = cfg.Dk, Dv = cfg.Dv;

    float* S = dwork_ssm + bhv * (size_t)(Dk * Dv);
    size_t ws_stride = (size_t)(2 * C * Dk + 3 * C * Dv + Dv * C);
    float* ws = dscan_ws + bhv * ws_stride;
    float* Qg = ws;
    float* Kdec_T = Qg + C * Dk;
    float* WS = Kdec_T + Dk * C;
    float* Ut = WS + C * Dv;
    float* Oc = Ut + C * Dv;
    float* IntraO = Oc + C * Dv;

    size_t pssm_base = bhv * (size_t)cfg.dk * (size_t)cfg.dv;
    for (int idx = tid; idx < Dk * Dv; idx += 128) {
        int d = idx / Dv, m = idx % Dv;
        if (cfg.has_pssm && d < cfg.dk && m < cfg.dv) {
            S[idx] = crt_p19_rd_f32(dpssm, cfg.dt_pssm, pssm_base + (size_t)d * (size_t)cfg.dv + (size_t)m);
        } else {
            S[idx] = 0.0f;
        }
    }
    __syncthreads();

    __shared__ alignas(16) float sm_stg_a[4][256];
    __shared__ alignas(16) float sm_stg_b[4][256];
    __shared__ alignas(16) uint16_t sm_a[4][384];
    __shared__ alignas(16) uint16_t sm_b[4][384];
    __shared__ alignas(16) float sm_c[4][256];
    __shared__ float sm_red[128];

    for (int ch = 0; ch < cfg.num_chunks; ++ch) {
        size_t job = bhv * (size_t)cfg.num_chunks + (size_t)ch;
        int c0 = ch * C;
        int cl = (c0 + C <= cfg.T) ? C : (cfg.T - c0);
        const float* Gc = dg_cum + job * (size_t)C;
        const float* Ac = dA_intra + job * (size_t)(C * C);
        const float* Uc = dU_all + job * (size_t)(C * Dv);
        const float* Wc = dW_all + job * (size_t)(C * Dk);
        float g_end = Gc[cl - 1];

        for (int idx = tid; idx < C * Dk; idx += 128) {
            int r = idx / Dk, d = idx % Dk;
            if (r < cl && d < cfg.dk) {
                size_t bt_i = (size_t)b * (size_t)cfg.T + (size_t)(c0 + r);
                size_t qk_off = (bt_i * (size_t)cfg.hk_cnt + (size_t)hk) * (size_t)Dk + (size_t)d;
                Qg[idx] = expf(Gc[r]) * dq_hat[qk_off];
                Kdec_T[d * C + r] = expf(g_end - Gc[r]) * dk_hat[qk_off];
            } else {
                Qg[idx] = 0.0f;
                Kdec_T[d * C + r] = 0.0f;
            }
        }
        __syncthreads();

        crt_p19_cta_gemm_tc(Wc, S, WS, C, Dk, Dv, 0, cfg.eff_mode, sm_stg_a, sm_stg_b, sm_a, sm_b, sm_c);
        for (int idx = tid; idx < C * Dv; idx += 128) {
            int r = idx / Dv;
            Ut[idx] = (r < cl) ? (Uc[idx] - WS[idx]) : 0.0f;
        }
        __syncthreads();

        crt_p19_cta_gemm_tc(Qg, S, Oc, C, Dk, Dv, 0, cfg.eff_mode, sm_stg_a, sm_stg_b, sm_a, sm_b, sm_c);
        crt_p19_cta_gemm_tc(Ac, Ut, IntraO, C, C, Dv, 0, cfg.eff_mode, sm_stg_a, sm_stg_b, sm_a, sm_b, sm_c);

        for (int r = 0; r < cl; ++r) {
            float loc_sq = 0.0f;
            for (int m = tid; m < cfg.dv; m += 128) {
                float ov = Oc[r * Dv + m] + IntraO[r * Dv + m];
                Oc[r * Dv + m] = ov;
                loc_sq += ov * ov;
            }
            sm_red[tid] = loc_sq;
            __syncthreads();
            for (int st = 64; st > 0; st >>= 1) {
                if (tid < st) sm_red[tid] += sm_red[tid + st];
                __syncthreads();
            }
            float inv_rms = rsqrtf(sm_red[0] / (float)cfg.dv + cfg.eps);
            size_t out_base = ((size_t)b * (size_t)cfg.T + (size_t)(c0 + r)) * (size_t)cfg.v_dim + (size_t)(hv * cfg.dv);
            for (int m = tid; m < cfg.dv; m += 128) {
                float nw = crt_p19_rd_f32(dnw, cfg.dt_nw, (size_t)m);
                float zv = crt_p19_rd_f32(dz, cfg.dt_z, out_base + (size_t)m);
                crt_p19_wr_f32(dout, cfg.dt_out, out_base + (size_t)m, (Oc[r * Dv + m] * inv_rms * nw) * crt_p19_silu_f(zv));
            }
            __syncthreads();
        }

        crt_p19_cta_gemm_tc(Kdec_T, Ut, WS, Dk, C, Dv, 0, cfg.eff_mode, sm_stg_a, sm_stg_b, sm_a, sm_b, sm_c);
        float gamma_end = expf(g_end);
        for (int idx = tid; idx < Dk * Dv; idx += 128) {
            S[idx] = gamma_end * S[idx] + WS[idx];
        }
        __syncthreads();
    }

    if (cfg.has_nssm && dnssm) {
        for (int idx = tid; idx < cfg.dk * cfg.dv; idx += 128) {
            int d = idx / cfg.dv, m = idx % cfg.dv;
            crt_p19_wr_f32(dnssm, cfg.dt_nssm, pssm_base + (size_t)idx, S[d * Dv + m]);
        }
    }
}
#else
static void crt_p19_invert_ut16_host(const float* L, float* T_inv, int C) {
    memset(T_inv, 0, (size_t)C * (size_t)C * sizeof(float));
    for (int i = 0; i < C; ++i) T_inv[i * C + i] = 1.0f;
    int nb = C >> 4;
    for (int b = 0; b < nb; ++b) {
        int base = b << 4;
        for (int r = 1; r < 16; ++r) {
            for (int c = 0; c < r; ++c) {
                float acc = 0.0f;
                for (int k = c; k < r; ++k) acc += L[(base + r) * C + (base + k)] * T_inv[(base + k) * C + (base + c)];
                T_inv[(base + r) * C + (base + c)] = -acc;
            }
        }
    }
    float tmp[256];
    for (int b = 1; b < nb; ++b) {
        int rb = b << 4;
        for (int a = 0; a < b; ++a) {
            int ca = a << 4;
            memset(tmp, 0, sizeof(tmp));
            for (int m = a; m < b; ++m) {
                int cm = m << 4;
                for (int r = 0; r < 16; ++r) {
                    float* dst = tmp + (r << 4);
                    for (int k = 0; k < 16; ++k) {
                        float lv = L[(rb + r) * C + (cm + k)];
                        const float* tr = T_inv + (cm + k) * C + ca;
                        for (int c = 0; c < 16; ++c) dst[c] += lv * tr[c];
                    }
                }
            }
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    float acc = 0.0f;
                    for (int k = 0; k <= r; ++k) acc += T_inv[(rb + r) * C + (rb + k)] * tmp[(k << 4) + c];
                    T_inv[(rb + r) * C + (ca + c)] = -acc;
                }
            }
        }
    }
}

template <typename Fn>
static void crt_p19_parallel_for(size_t count, bool enable_mt, Fn&& fn) {
    if (!enable_mt || count <= 1) {
        fn(0, count);
        return;
    }
    unsigned hw = std::thread::hardware_concurrency();
    size_t nw = std::min<size_t>(count, (hw >= 2) ? std::min<size_t>((size_t)hw, 8U) : 2U);
    if (nw <= 1) {
        fn(0, count);
        return;
    }
    std::vector<std::jthread> workers;
    workers.reserve(nw - 1);
    size_t chunk = (count + nw - 1) / nw;
    for (size_t w = 1; w < nw; ++w) {
        size_t s = w * chunk;
        if (s >= count) break;
        size_t e = std::min(count, s + chunk);
        workers.emplace_back([s, e, &fn]() { fn(s, e); });
    }
    fn(0, std::min(count, chunk));
}
#endif

static int crt_p19_resolve_mode_and_chunk(int req_mode, int req_chunk, int T, int qkv_dt, int& out_chunk) {
    CrtGdnWyPolicyAndStats& st = crt_gdn_wy_telemetry();
    int def_c = st.default_chunk_size.load(std::memory_order_relaxed);
    int c = (req_chunk > 0) ? req_chunk : (def_c > 0 ? def_c : 64);
    c = (c + 15) & ~15;
    if (c < 16) c = 16;
    if (c > 128) c = 128;
    out_chunk = c;

    if (req_mode == GDN_TC_MODE_SCALAR_SEQ) return GDN_TC_MODE_SCALAR_SEQ;
    if (req_mode == GDN_TC_MODE_WY_FP16_TC || req_mode == GDN_TC_MODE_WY_BF16_TC || req_mode == GDN_TC_MODE_WY_FP32) {
        return req_mode;
    }
    int min_wy = st.min_wy_seq_len.load(std::memory_order_relaxed);
    if (T < min_wy) return GDN_TC_MODE_SCALAR_SEQ;
    int def_m = st.default_tc_mode.load(std::memory_order_relaxed);
    if (def_m == GDN_TC_MODE_SCALAR_SEQ || def_m == GDN_TC_MODE_WY_FP16_TC ||
        def_m == GDN_TC_MODE_WY_BF16_TC || def_m == GDN_TC_MODE_WY_FP32) {
        return def_m;
    }
    if (qkv_dt == DTYPE_BFLOAT16) return GDN_TC_MODE_WY_BF16_TC;
    if (qkv_dt == DTYPE_FLOAT64) return GDN_TC_MODE_WY_FP32;
    return GDN_TC_MODE_WY_FP16_TC;
}

extern "C" {

void cuda_gdn_wy_reset_stats(void) {
    CrtGdnWyPolicyAndStats& st = crt_gdn_wy_telemetry();
    st.total_calls.store(0, std::memory_order_relaxed);
    st.wy_fp16_tc_calls.store(0, std::memory_order_relaxed);
    st.wy_bf16_tc_calls.store(0, std::memory_order_relaxed);
    st.wy_fp32_calls.store(0, std::memory_order_relaxed);
    st.scalar_seq_calls.store(0, std::memory_order_relaxed);
    st.total_chunks.store(0, std::memory_order_relaxed);
    st.total_tokens.store(0, std::memory_order_relaxed);
    st.mma_16x16x16_tiles.store(0, std::memory_order_relaxed);
    st.block_ut16_inversions.store(0, std::memory_order_relaxed);
    st.state_io_bytes_saved.store(0, std::memory_order_relaxed);
    st.last_chunk_size.store(0, std::memory_order_relaxed);
    st.last_effective_tc_mode.store(0, std::memory_order_relaxed);
}

void cuda_gdn_wy_get_stats(uint64_t* out_counters10, int* out_last_params2) {
    CrtGdnWyPolicyAndStats& st = crt_gdn_wy_telemetry();
    if (out_counters10) {
        out_counters10[0] = st.total_calls.load(std::memory_order_relaxed);
        out_counters10[1] = st.wy_fp16_tc_calls.load(std::memory_order_relaxed);
        out_counters10[2] = st.wy_bf16_tc_calls.load(std::memory_order_relaxed);
        out_counters10[3] = st.wy_fp32_calls.load(std::memory_order_relaxed);
        out_counters10[4] = st.scalar_seq_calls.load(std::memory_order_relaxed);
        out_counters10[5] = st.total_chunks.load(std::memory_order_relaxed);
        out_counters10[6] = st.total_tokens.load(std::memory_order_relaxed);
        out_counters10[7] = st.mma_16x16x16_tiles.load(std::memory_order_relaxed);
        out_counters10[8] = st.block_ut16_inversions.load(std::memory_order_relaxed);
        out_counters10[9] = st.state_io_bytes_saved.load(std::memory_order_relaxed);
    }
    if (out_last_params2) {
        out_last_params2[0] = st.last_chunk_size.load(std::memory_order_relaxed);
        out_last_params2[1] = st.last_effective_tc_mode.load(std::memory_order_relaxed);
    }
}

void cuda_gdn_wy_set_default_policy(int default_tc_mode, int default_chunk_size, int min_wy_seq_len) {
    CrtGdnWyPolicyAndStats& st = crt_gdn_wy_telemetry();
    if (default_tc_mode >= GDN_TC_MODE_AUTO && default_tc_mode <= GDN_TC_MODE_WY_FP32) {
        st.default_tc_mode.store(default_tc_mode, std::memory_order_relaxed);
    }
    if (default_chunk_size > 0) {
        int c = ((default_chunk_size + 15) & ~15);
        if (c < 16) c = 16;
        if (c > 128) c = 128;
        st.default_chunk_size.store(c, std::memory_order_relaxed);
    }
    if (min_wy_seq_len >= 1) {
        st.min_wy_seq_len.store(min_wy_seq_len, std::memory_order_relaxed);
    }
}

void gated_deltanet_chunk_wy_forward(
    const Tensor* qkv, const Tensor* z,
    const Tensor* b_gate, const Tensor* a_gate,
    const Tensor* conv_weight, const Tensor* conv_bias,
    const Tensor* A_log, const Tensor* dt_bias,
    const Tensor* norm_weight,
    const Tensor* past_conv_state, const Tensor* past_ssm_state,
    Tensor* output, Tensor* present_conv_state, Tensor* present_ssm_state,
    int num_k_heads, int num_v_heads,
    int head_k_dim, int head_v_dim,
    int conv_kernel, float rms_eps,
    int chunk_size, int tc_mode
) {
    if (!qkv || !z || !b_gate || !a_gate || !conv_weight || !A_log || !norm_weight || !output) return;
    if (!qkv->data || !z->data || !b_gate->data || !a_gate->data || !conv_weight->data || !A_log->data || !norm_weight->data || !output->data) return;
    if (qkv->ndim != 3 || z->ndim != 3 || b_gate->ndim != 3 || a_gate->ndim != 3) return;
    if (num_k_heads <= 0 || num_v_heads <= 0 || (num_v_heads % num_k_heads) != 0 || head_k_dim <= 0 || head_v_dim <= 0) return;

    CrtGdnWyCfg cfg{};
    cfg.B = qkv->shape[0];
    cfg.T = qkv->shape[1];
    cfg.C_qkv = qkv->shape[2];
    cfg.hk_cnt = num_k_heads;
    cfg.hv_cnt = num_v_heads;
    cfg.dk = head_k_dim;
    cfg.dv = head_v_dim;
    cfg.Dk = (head_k_dim + 15) & ~15;
    cfg.Dv = (head_v_dim + 15) & ~15;
    cfg.q_dim = num_k_heads * head_k_dim;
    cfg.v_dim = num_v_heads * head_v_dim;
    if (cfg.B <= 0 || cfg.T <= 0 || cfg.C_qkv != (2 * cfg.q_dim + cfg.v_dim)) return;
    if (z->shape[0] != cfg.B || z->shape[1] != cfg.T || z->shape[2] != cfg.v_dim) return;
    if (b_gate->shape[0] != cfg.B || b_gate->shape[1] != cfg.T || b_gate->shape[2] != cfg.hv_cnt) return;
    if (a_gate->shape[0] != cfg.B || a_gate->shape[1] != cfg.T || a_gate->shape[2] != cfg.hv_cnt) return;
    if ((int)A_log->size < cfg.hv_cnt || (int)norm_weight->size < cfg.dv) return;

    cfg.K = conv_kernel > 0 ? conv_kernel : (conv_weight->ndim >= 1 ? conv_weight->shape[conv_weight->ndim - 1] : 0);
    if (cfg.K <= 0 || (int)conv_weight->size < cfg.C_qkv * cfg.K) return;

    int eff_chunk = 64;
    int eff_mode = crt_p19_resolve_mode_and_chunk(tc_mode, chunk_size, cfg.T, (int)qkv->dtype, eff_chunk);
    CrtGdnWyPolicyAndStats& tel = crt_gdn_wy_telemetry();
    if (eff_mode == GDN_TC_MODE_SCALAR_SEQ) {
        if (!crt_gated_deltanet_scalar_seq_forward(
            qkv, z, b_gate, a_gate, conv_weight, conv_bias, A_log, dt_bias, norm_weight,
            past_conv_state, past_ssm_state, output, present_conv_state, present_ssm_state,
            num_k_heads, num_v_heads, head_k_dim, head_v_dim, conv_kernel, rms_eps
        )) {
            return;
        }
        tel.total_calls.fetch_add(1, std::memory_order_relaxed);
        tel.total_tokens.fetch_add((uint64_t)cfg.B * (uint64_t)cfg.T, std::memory_order_relaxed);
        tel.last_effective_tc_mode.store(eff_mode, std::memory_order_relaxed);
        tel.scalar_seq_calls.fetch_add(1, std::memory_order_relaxed);
        tel.last_chunk_size.store(1, std::memory_order_relaxed);
        return;
    }

    cfg.C = eff_chunk;
    cfg.num_chunks = (cfg.T + cfg.C - 1) / cfg.C;
    cfg.eff_mode = eff_mode;
    uint64_t bhv_u = (uint64_t)cfg.B * (uint64_t)cfg.hv_cnt;
    uint64_t chunks_u = bhv_u * (uint64_t)cfg.num_chunks;
    uint64_t tc_u = (uint64_t)(cfg.C >> 4);
    uint64_t tk_u = (uint64_t)(cfg.Dk >> 4);
    uint64_t tv_u = (uint64_t)(cfg.Dv >> 4);
    uint64_t tiles_per_chunk = tc_u * (3ULL * tc_u * tk_u + 2ULL * tc_u * tv_u + 3ULL * tk_u * tv_u);
    uint64_t ut_per_chunk = (tc_u * (tc_u + 1ULL)) / 2ULL;
    uint64_t state_bytes_one = bhv_u * (uint64_t)cfg.dk * (uint64_t)cfg.dv * 4ULL;
    uint64_t scalar_sweeps = 4ULL * (uint64_t)cfg.T;
    uint64_t wy_sweeps = 2ULL * (uint64_t)cfg.num_chunks;

    cfg.st_len = (cfg.K > 1) ? (cfg.K - 1) : 0;
    cfg.has_cb = (conv_bias && conv_bias->data && (int)conv_bias->size >= cfg.C_qkv) ? 1 : 0;
    cfg.has_dtb = (dt_bias && dt_bias->data && (int)dt_bias->size >= cfg.hv_cnt) ? 1 : 0;
    cfg.has_pconv = (cfg.st_len > 0 && past_conv_state && past_conv_state->data &&
                     (int)past_conv_state->size >= cfg.B * cfg.C_qkv * cfg.st_len) ? 1 : 0;
    cfg.has_nconv = (cfg.st_len > 0 && present_conv_state && present_conv_state->data &&
                     (int)present_conv_state->size >= cfg.B * cfg.C_qkv * cfg.st_len) ? 1 : 0;
    size_t ssm_head_elems = (size_t)cfg.dk * (size_t)cfg.dv;
    size_t ssm_tot_elems = (size_t)cfg.B * (size_t)cfg.hv_cnt * ssm_head_elems;
    cfg.has_pssm = (past_ssm_state && past_ssm_state->data && past_ssm_state->size >= ssm_tot_elems) ? 1 : 0;
    cfg.has_nssm = (present_ssm_state && present_ssm_state->data && present_ssm_state->size >= ssm_tot_elems) ? 1 : 0;
    cfg.eps = rms_eps;

    cfg.dt_qkv = (int)qkv->dtype;
    cfg.dt_z = (int)z->dtype;
    cfg.dt_b = (int)b_gate->dtype;
    cfg.dt_a = (int)a_gate->dtype;
    cfg.dt_cw = (int)conv_weight->dtype;
    cfg.dt_cb = cfg.has_cb ? (int)conv_bias->dtype : 0;
    cfg.dt_alog = (int)A_log->dtype;
    cfg.dt_dtb = cfg.has_dtb ? (int)dt_bias->dtype : 0;
    cfg.dt_nw = (int)norm_weight->dtype;
    cfg.dt_pconv = cfg.has_pconv ? (int)past_conv_state->dtype : 0;
    cfg.dt_pssm = cfg.has_pssm ? (int)past_ssm_state->dtype : 0;
    cfg.dt_out = (int)output->dtype;
    cfg.dt_nconv = cfg.has_nconv ? (int)present_conv_state->dtype : 0;
    cfg.dt_nssm = cfg.has_nssm ? (int)present_ssm_state->dtype : 0;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dqkv = crt_upload_input(0, qkv);
    const void* dz = crt_upload_input(1, z);
    const void* dbg = crt_upload_input(2, b_gate);
    const void* dag = crt_upload_input(3, a_gate);
    const void* dcw = crt_upload_input(4, conv_weight);
    const void* dcb = cfg.has_cb ? crt_upload_input(5, conv_bias) : nullptr;
    const void* dalog = crt_upload_input(6, A_log);
    const void* ddtb = cfg.has_dtb ? crt_upload_input(7, dt_bias) : nullptr;
    const void* dnw = crt_upload_input(8, norm_weight);
    const void* dpconv = cfg.has_pconv ? crt_upload_input(9, past_conv_state) : nullptr;
    const void* dpssm = cfg.has_pssm ? crt_upload_input(10, past_ssm_state) : nullptr;

    void* dout = crt_prepare_output(11, output);
    void* dnconv = nullptr;
    if (cfg.has_nconv) {
        dnconv = (cfg.has_pconv && present_conv_state->data == past_conv_state->data)
            ? const_cast<void*>(dpconv)
            : crt_prepare_output(12, present_conv_state);
    }
    void* dnssm = nullptr;
    if (cfg.has_nssm) {
        dnssm = (cfg.has_pssm && present_ssm_state->data == past_ssm_state->data)
            ? const_cast<void*>(dpssm)
            : crt_prepare_output(13, present_ssm_state);
    }

    size_t bt = (size_t)cfg.B * (size_t)cfg.T;
    size_t bhv_tot = (size_t)cfg.B * (size_t)cfg.hv_cnt;
    size_t chunks_tot = bhv_tot * (size_t)cfg.num_chunks;
    size_t C = (size_t)cfg.C, Dk = (size_t)cfg.Dk, Dv = (size_t)cfg.Dv;

    float* dconv_act = (float*)crt_acquire_scratch(14, std::max<size_t>(64U, bt * (size_t)cfg.C_qkv * sizeof(float)));
    float* dq_hat = (float*)crt_acquire_scratch(15, std::max<size_t>(64U, bt * (size_t)cfg.hk_cnt * Dk * sizeof(float)));
    float* dk_hat = (float*)crt_acquire_scratch(16, std::max<size_t>(64U, bt * (size_t)cfg.hk_cnt * Dk * sizeof(float)));
    float* dg_cum = (float*)crt_acquire_scratch(17, std::max<size_t>(64U, chunks_tot * C * sizeof(float)));
    float* dA_intra = (float*)crt_acquire_scratch(18, std::max<size_t>(64U, chunks_tot * C * C * sizeof(float)));
    float* dU_all = (float*)crt_acquire_scratch(19, std::max<size_t>(64U, chunks_tot * C * Dv * sizeof(float)));
    float* dW_all = (float*)crt_acquire_scratch(20, std::max<size_t>(64U, chunks_tot * C * Dk * sizeof(float)));
    float* dwork_ssm = (float*)crt_acquire_scratch(21, std::max<size_t>(64U, bhv_tot * Dk * Dv * sizeof(float)));
    if (!dqkv || !dz || !dbg || !dag || !dcw || !dalog || !dnw || !dout ||
        !dconv_act || !dq_hat || !dk_hat || !dg_cum || !dA_intra || !dU_all || !dW_all || !dwork_ssm) {
        return;
    }

    size_t total_bc = (size_t)cfg.B * (size_t)cfg.C_qkv;
    size_t total_bthk = bt * (size_t)cfg.hk_cnt;
#if defined(__CUDACC__)
    float* dQc = (float*)crt_acquire_scratch(22, std::max<size_t>(64U, chunks_tot * C * Dk * sizeof(float)));
    float* dKc = (float*)crt_acquire_scratch(23, std::max<size_t>(64U, chunks_tot * C * Dk * sizeof(float)));
    float* dKbg = (float*)crt_acquire_scratch(24, std::max<size_t>(64U, chunks_tot * C * Dk * sizeof(float)));
    float* dVb = (float*)crt_acquire_scratch(25, std::max<size_t>(64U, chunks_tot * C * Dv * sizeof(float)));
    float* dL_all = (float*)crt_acquire_scratch(26, std::max<size_t>(64U, chunks_tot * C * C * sizeof(float)));
    float* dT_all = (float*)crt_acquire_scratch(27, std::max<size_t>(64U, chunks_tot * C * C * sizeof(float)));
    size_t scan_ws_elems = bhv_tot * (2 * C * Dk + 3 * C * Dv + Dv * C);
    float* dscan_ws = (float*)crt_acquire_scratch(28, std::max<size_t>(64U, scan_ws_elems * sizeof(float)));
    if (!dQc || !dKc || !dKbg || !dVb || !dL_all || !dT_all || !dscan_ws) return;

    cudaStream_t st = crt_p19_stream(ws);
    (void)cudaGetLastError();
    int c_blocks = (int)((total_bc + 255U) / 256U);
    crt_p19_conv_kernel<<<c_blocks, 256, 0, st>>>(total_bc, cfg, dqkv, dcw, dcb, dpconv, dconv_act, dnconv);
    if (cudaGetLastError() != cudaSuccess) return;
    crt_p19_l2norm_qk_kernel<<<(int)total_bthk, 128, 0, st>>>(total_bthk, cfg, dconv_act, dq_hat, dk_hat);
    if (cudaGetLastError() != cudaSuccess) return;

    dim3 wy_grid((unsigned int)cfg.num_chunks, (unsigned int)bhv_tot, 1U);
    crt_p19_wy_factors_tc_kernel<<<wy_grid, 128, 0, st>>>(
        cfg, dconv_act, dq_hat, dk_hat, dbg, dag, dalog, ddtb,
        dg_cum, dQc, dKc, dKbg, dVb, dL_all, dT_all, dA_intra, dU_all, dW_all
    );
    if (cudaGetLastError() != cudaSuccess) return;
    crt_p19_wy_state_scan_tc_kernel<<<(unsigned int)bhv_tot, 128, 0, st>>>(
        cfg, dq_hat, dk_hat, dg_cum, dA_intra, dU_all, dW_all,
        dz, dnw, dpssm, dwork_ssm, dscan_ws, dout, dnssm
    );
    if (cudaGetLastError() != cudaSuccess) return;
#else
    bool enable_mt = (cfg.T >= 64) && (chunks_tot >= 4);
    crt_p19_parallel_for(total_bc, enable_mt && (total_bc * (size_t)cfg.T >= 16384U), [&](size_t s, size_t e) {
        for (size_t bc = s; bc < e; ++bc) {
            crt_p19_eval_conv_bc(bc, cfg, dqkv, dcw, dcb, dpconv, dconv_act, dnconv);
        }
    });

    float inv_sqrt_dk = 1.0f / sqrtf((float)cfg.dk);
    crt_p19_parallel_for(total_bthk, enable_mt && (total_bthk * Dk >= 16384U), [&](size_t s, size_t e) {
        for (size_t idx = s; idx < e; ++idx) {
            int hk = (int)(idx % (size_t)cfg.hk_cnt);
            size_t bt_i = idx / (size_t)cfg.hk_cnt;
            const float* q_src = dconv_act + bt_i * (size_t)cfg.C_qkv + (size_t)(hk * cfg.dk);
            const float* k_src = dconv_act + bt_i * (size_t)cfg.C_qkv + (size_t)(cfg.q_dim + hk * cfg.dk);
            float sq_q = 0.0f, sq_k = 0.0f;
            for (int d = 0; d < cfg.dk; ++d) {
                sq_q += q_src[d] * q_src[d];
                sq_k += k_src[d] * k_src[d];
            }
            float sc_q = inv_sqrt_dk / sqrtf(sq_q + cfg.eps);
            float sc_k = 1.0f / sqrtf(sq_k + cfg.eps);
            float* q_dst = dq_hat + idx * Dk;
            float* k_dst = dk_hat + idx * Dk;
            memset(q_dst, 0, Dk * sizeof(float));
            memset(k_dst, 0, Dk * sizeof(float));
            for (int d = 0; d < cfg.dk; ++d) {
                q_dst[d] = q_src[d] * sc_q;
                k_dst[d] = k_src[d] * sc_k;
            }
        }
    });

    int group = cfg.hv_cnt / cfg.hk_cnt;
    crt_p19_parallel_for(chunks_tot, enable_mt, [&](size_t s, size_t e) {
        std::vector<float> buf(3 * C * Dk + C * Dv + 3 * C * C + C, 0.0f);
        float* Qc_q = buf.data();
        float* Kc_q = Qc_q + C * Dk;
        float* Kbg_q = Kc_q + C * Dk;
        float* Vb_q = Kbg_q + C * Dk;
        float* L_c = Vb_q + C * Dv;
        float* T_c = L_c + C * C;
        float* Tc_q = T_c + C * C;
        float* beta_c = Tc_q + C * C;
        for (size_t job = s; job < e; ++job) {
            int ch = (int)(job % (size_t)cfg.num_chunks);
            size_t bhv = job / (size_t)cfg.num_chunks;
            int b = (int)(bhv / (size_t)cfg.hv_cnt);
            int hv = (int)(bhv % (size_t)cfg.hv_cnt);
            int hk = hv / group;
            int c0 = ch * cfg.C;
            int cl = (c0 + cfg.C <= cfg.T) ? cfg.C : (cfg.T - c0);
            float exp_A = expf(crt_p19_rd_f32(dalog, cfg.dt_alog, (size_t)hv));
            float dtb_v = cfg.has_dtb ? crt_p19_rd_f32(ddtb, cfg.dt_dtb, (size_t)hv) : 0.0f;
            float* Gc = dg_cum + job * C;
            memset(Qc_q, 0, (3 * C * Dk + C * Dv + C * C) * sizeof(float));
            float g_run = 0.0f;
            for (int r = 0; r < cfg.C; ++r) {
                if (r < cl) {
                    size_t bt_i = (size_t)b * (size_t)cfg.T + (size_t)(c0 + r);
                    size_t g_idx = bt_i * (size_t)cfg.hv_cnt + (size_t)hv;
                    float bt_v = crt_p19_sigmoid_f(crt_p19_rd_f32(dbg, cfg.dt_b, g_idx));
                    g_run += -exp_A * crt_p19_softplus_f(crt_p19_rd_f32(dag, cfg.dt_a, g_idx) + dtb_v);
                    Gc[r] = g_run;
                    beta_c[r] = bt_v;
                    float bg_exp = bt_v * expf(g_run);
                    const float* qs = dq_hat + (bt_i * (size_t)cfg.hk_cnt + (size_t)hk) * Dk;
                    const float* ks = dk_hat + (bt_i * (size_t)cfg.hk_cnt + (size_t)hk) * Dk;
                    const float* vs = dconv_act + bt_i * (size_t)cfg.C_qkv + (size_t)(2 * cfg.q_dim + hv * cfg.dv);
                    for (int d = 0; d < cfg.dk; ++d) {
                        Qc_q[(size_t)r * Dk + (size_t)d] = crt_p19_quant_tc(qs[d], cfg.eff_mode);
                        Kc_q[(size_t)r * Dk + (size_t)d] = crt_p19_quant_tc(ks[d], cfg.eff_mode);
                        Kbg_q[(size_t)r * Dk + (size_t)d] = crt_p19_quant_tc(bg_exp * ks[d], cfg.eff_mode);
                    }
                    for (int m = 0; m < cfg.dv; ++m) {
                        Vb_q[(size_t)r * Dv + (size_t)m] = crt_p19_quant_tc(bt_v * vs[m], cfg.eff_mode);
                    }
                } else {
                    Gc[r] = g_run;
                    beta_c[r] = 0.0f;
                }
            }
            float* Ac = dA_intra + job * C * C;
            memset(Ac, 0, C * C * sizeof(float));
            for (int r = 0; r < cl; ++r) {
                const float* qr = Qc_q + (size_t)r * Dk;
                const float* kr = Kc_q + (size_t)r * Dk;
                for (int i = 0; i <= r; ++i) {
                    const float* ki = Kc_q + (size_t)i * Dk;
                    float m_kk = 0.0f, m_qk = 0.0f;
                    for (int d = 0; d < cfg.Dk; ++d) {
                        m_kk += kr[d] * ki[d];
                        m_qk += qr[d] * ki[d];
                    }
                    float dec = expf(Gc[r] - Gc[i]);
                    if (i < r) L_c[(size_t)r * C + (size_t)i] = beta_c[r] * dec * m_kk;
                    Ac[(size_t)r * C + (size_t)i] = crt_p19_quant_tc(dec * m_qk, cfg.eff_mode);
                }
            }
            crt_p19_invert_ut16_host(L_c, T_c, cfg.C);
            for (size_t i = 0; i < C * C; ++i) Tc_q[i] = crt_p19_quant_tc(T_c[i], cfg.eff_mode);
            float* Uc = dU_all + job * C * Dv;
            float* Wc = dW_all + job * C * Dk;
            memset(Uc, 0, C * Dv * sizeof(float));
            memset(Wc, 0, C * Dk * sizeof(float));
            for (int r = 0; r < cl; ++r) {
                const float* tr = Tc_q + (size_t)r * C;
                float* ur = Uc + (size_t)r * Dv;
                float* wr = Wc + (size_t)r * Dk;
                for (int i = 0; i <= r; ++i) {
                    float tv = tr[i];
                    const float* vbi = Vb_q + (size_t)i * Dv;
                    const float* kbgi = Kbg_q + (size_t)i * Dk;
                    for (int m = 0; m < cfg.Dv; ++m) ur[m] += tv * vbi[m];
                    for (int d = 0; d < cfg.Dk; ++d) wr[d] += tv * kbgi[d];
                }
                for (int d = 0; d < cfg.Dk; ++d) wr[d] = crt_p19_quant_tc(wr[d], cfg.eff_mode);
            }
        }
    });

    std::vector<float> nw_loc((size_t)cfg.dv);
    for (int m = 0; m < cfg.dv; ++m) nw_loc[(size_t)m] = crt_p19_rd_f32(dnw, cfg.dt_nw, (size_t)m);

    crt_p19_parallel_for(bhv_tot, enable_mt && (bhv_tot >= 2U), [&](size_t s, size_t e) {
        std::vector<float> buf(Dk * Dv + 2 * C * Dk + 3 * C * Dv, 0.0f);
        float* Sq = buf.data();
        float* Qg_q = Sq + Dk * Dv;
        float* Kdec_q = Qg_q + C * Dk;
        float* Ut_q = Kdec_q + C * Dk;
        float* Oc = Ut_q + C * Dv;
        float* WS = Oc + C * Dv;
        for (size_t bhv = s; bhv < e; ++bhv) {
            int b = (int)(bhv / (size_t)cfg.hv_cnt);
            int hv = (int)(bhv % (size_t)cfg.hv_cnt);
            int hk = hv / group;
            float* S = dwork_ssm + bhv * Dk * Dv;
            memset(S, 0, Dk * Dv * sizeof(float));
            size_t ssm_base = bhv * ssm_head_elems;
            if (cfg.has_pssm) {
                for (int d = 0; d < cfg.dk; ++d) {
                    for (int m = 0; m < cfg.dv; ++m) {
                        S[(size_t)d * Dv + (size_t)m] = crt_p19_rd_f32(dpssm, cfg.dt_pssm, ssm_base + (size_t)d * (size_t)cfg.dv + (size_t)m);
                    }
                }
            }
            for (int ch = 0; ch < cfg.num_chunks; ++ch) {
                size_t job = bhv * (size_t)cfg.num_chunks + (size_t)ch;
                int c0 = ch * cfg.C;
                int cl = (c0 + cfg.C <= cfg.T) ? cfg.C : (cfg.T - c0);
                const float* Gc = dg_cum + job * C;
                const float* Ac = dA_intra + job * C * C;
                const float* Uc = dU_all + job * C * Dv;
                const float* Wc = dW_all + job * C * Dk;
                float g_end = Gc[cl - 1];
                for (size_t i = 0; i < Dk * Dv; ++i) Sq[i] = crt_p19_quant_tc(S[i], cfg.eff_mode);
                memset(Qg_q, 0, (2 * C * Dk + 3 * C * Dv) * sizeof(float));
                for (int r = 0; r < cl; ++r) {
                    size_t bt_i = (size_t)b * (size_t)cfg.T + (size_t)(c0 + r);
                    const float* qs = dq_hat + (bt_i * (size_t)cfg.hk_cnt + (size_t)hk) * Dk;
                    const float* ks = dk_hat + (bt_i * (size_t)cfg.hk_cnt + (size_t)hk) * Dk;
                    float eg = expf(Gc[r]), edec = expf(g_end - Gc[r]);
                    for (int d = 0; d < cfg.dk; ++d) {
                        Qg_q[(size_t)r * Dk + (size_t)d] = crt_p19_quant_tc(eg * qs[d], cfg.eff_mode);
                        Kdec_q[(size_t)r * Dk + (size_t)d] = crt_p19_quant_tc(edec * ks[d], cfg.eff_mode);
                    }
                }
                for (int r = 0; r < cl; ++r) {
                    const float* wr = Wc + (size_t)r * Dk;
                    const float* qr = Qg_q + (size_t)r * Dk;
                    float* wsr = WS + (size_t)r * Dv;
                    float* ocr = Oc + (size_t)r * Dv;
                    for (int d = 0; d < cfg.Dk; ++d) {
                        float wv = wr[d], qv = qr[d];
                        const float* sd = Sq + (size_t)d * Dv;
                        for (int m = 0; m < cfg.Dv; ++m) {
                            wsr[m] += wv * sd[m];
                            ocr[m] += qv * sd[m];
                        }
                    }
                    for (int m = 0; m < cfg.Dv; ++m) {
                        Ut_q[(size_t)r * Dv + (size_t)m] = crt_p19_quant_tc(Uc[(size_t)r * Dv + (size_t)m] - wsr[m], cfg.eff_mode);
                    }
                }
                for (int r = 0; r < cl; ++r) {
                    const float* ar = Ac + (size_t)r * C;
                    float* ocr = Oc + (size_t)r * Dv;
                    for (int i = 0; i <= r; ++i) {
                        float av = ar[i];
                        const float* uti = Ut_q + (size_t)i * Dv;
                        for (int m = 0; m < cfg.Dv; ++m) ocr[m] += av * uti[m];
                    }
                    float rms_sq = 0.0f;
                    for (int m = 0; m < cfg.dv; ++m) rms_sq += ocr[m] * ocr[m];
                    float inv_rms = 1.0f / sqrtf(rms_sq / (float)cfg.dv + cfg.eps);
                    size_t out_base = ((size_t)b * (size_t)cfg.T + (size_t)(c0 + r)) * (size_t)cfg.v_dim + (size_t)(hv * cfg.dv);
                    for (int m = 0; m < cfg.dv; ++m) {
                        float zv = crt_p19_rd_f32(dz, cfg.dt_z, out_base + (size_t)m);
                        crt_p19_wr_f32(dout, cfg.dt_out, out_base + (size_t)m, (ocr[m] * inv_rms * nw_loc[(size_t)m]) * crt_p19_silu_f(zv));
                    }
                }
                float gamma_end = expf(g_end);
                for (size_t i = 0; i < Dk * Dv; ++i) S[i] *= gamma_end;
                for (int i = 0; i < cl; ++i) {
                    const float* kdi = Kdec_q + (size_t)i * Dk;
                    const float* uti = Ut_q + (size_t)i * Dv;
                    for (int d = 0; d < cfg.Dk; ++d) {
                        float kv = kdi[d];
                        float* sd = S + (size_t)d * Dv;
                        for (int m = 0; m < cfg.Dv; ++m) sd[m] += kv * uti[m];
                    }
                }
            }
            if (cfg.has_nssm && dnssm) {
                for (int d = 0; d < cfg.dk; ++d) {
                    for (int m = 0; m < cfg.dv; ++m) {
                        crt_p19_wr_f32(dnssm, cfg.dt_nssm, ssm_base + (size_t)d * (size_t)cfg.dv + (size_t)m, S[(size_t)d * Dv + (size_t)m]);
                    }
                }
            }
        }
    });
#endif

    crt_download_output(output, dout);
    if (cfg.has_nconv && dnconv && (!cfg.has_pconv || present_conv_state->data != past_conv_state->data)) {
        crt_download_output(present_conv_state, dnconv);
    } else if (cfg.has_nconv && dnconv && ws.resident_dev_ptrs.find(dnconv) == ws.resident_dev_ptrs.end()) {
        crt_download_output(present_conv_state, dnconv);
    }
    if (cfg.has_nssm && dnssm && (!cfg.has_pssm || present_ssm_state->data != past_ssm_state->data)) {
        crt_download_output(present_ssm_state, dnssm);
    } else if (cfg.has_nssm && dnssm && ws.resident_dev_ptrs.find(dnssm) == ws.resident_dev_ptrs.end()) {
        crt_download_output(present_ssm_state, dnssm);
    }
    tel.total_calls.fetch_add(1, std::memory_order_relaxed);
    tel.total_tokens.fetch_add((uint64_t)cfg.B * (uint64_t)cfg.T, std::memory_order_relaxed);
    tel.last_effective_tc_mode.store(eff_mode, std::memory_order_relaxed);
    tel.last_chunk_size.store(cfg.C, std::memory_order_relaxed);
    if (eff_mode == GDN_TC_MODE_WY_FP16_TC) tel.wy_fp16_tc_calls.fetch_add(1, std::memory_order_relaxed);
    else if (eff_mode == GDN_TC_MODE_WY_BF16_TC) tel.wy_bf16_tc_calls.fetch_add(1, std::memory_order_relaxed);
    else tel.wy_fp32_calls.fetch_add(1, std::memory_order_relaxed);
    tel.total_chunks.fetch_add(chunks_u, std::memory_order_relaxed);
    tel.mma_16x16x16_tiles.fetch_add(chunks_u * tiles_per_chunk, std::memory_order_relaxed);
    tel.block_ut16_inversions.fetch_add(chunks_u * ut_per_chunk, std::memory_order_relaxed);
    if (scalar_sweeps > wy_sweeps) {
        tel.state_io_bytes_saved.fetch_add((scalar_sweeps - wy_sweeps) * state_bytes_one, std::memory_order_relaxed);
    }
}

}
