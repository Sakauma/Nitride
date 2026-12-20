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

static cudaStream_t crt_p20_stream(CrtWorkspace& ws) {
    if (!ws.stream_ready) {
        if (cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking) == cudaSuccess) {
            ws.stream_ready = true;
        }
    }
    return ws.stream;
}

__device__ __forceinline__ void crt_p20_cp_async16(void* smem_ptr, const void* gmem_ptr, bool pred) {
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

__device__ __forceinline__ void crt_p20_cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void crt_p20_cp_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}
#endif

namespace {

struct CrtNsaPolicyAndStats {
    std::atomic<int> default_tc_mode{NSA_TC_MODE_AUTO};
    std::atomic<int> default_block_size{64};
    std::atomic<int> default_top_k{4};
    std::atomic<int> default_window_tokens{-1};
    std::atomic<uint64_t> prefill_calls{0};
    std::atomic<uint64_t> paged_decode_calls{0};
    std::atomic<uint64_t> fp16_tc_calls{0};
    std::atomic<uint64_t> bf16_tc_calls{0};
    std::atomic<uint64_t> fp32_calls{0};
    std::atomic<uint64_t> total_candidate_blocks{0};
    std::atomic<uint64_t> selected_active_blocks{0};
    std::atomic<uint64_t> skipped_kv_blocks{0};
    std::atomic<uint64_t> mma_16x16x16_tiles{0};
    std::atomic<uint64_t> kv_bytes_actual_read{0};
    std::atomic<uint64_t> kv_bytes_dense_baseline{0};
    std::atomic<uint64_t> kv_bytes_saved{0};
    std::atomic<int> last_block_size{0};
    std::atomic<int> last_top_k_blocks{0};
    std::atomic<int> last_window_tokens{0};
    std::atomic<int> last_effective_tc_mode{0};
};

CrtNsaPolicyAndStats& crt_nsa_telemetry() {
    static CrtNsaPolicyAndStats st;
    return st;
}

template <typename Fn>
void crt_p20_parallel_for(size_t count, bool enable_mt, Fn&& fn) {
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

}

CRT_HOST_DEVICE static inline float crt_p20_sig(float x) {
    if (isnan(x)) return NAN;
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

CRT_HOST_DEVICE static inline float crt_p20_gate_act(float x, int gate_mode) {
    if (gate_mode == NSA_GATE_SIGMOID) return crt_p20_sig(x);
    if (gate_mode == NSA_GATE_SWISH) {
        if (isnan(x)) return NAN;
        return (x < -80.0f) ? 0.0f : ((x > 80.0f) ? x : (x / (1.0f + expf(-x))));
    }
    return 1.0f;
}

CRT_HOST_DEVICE static inline float crt_p20_quant_tc(float x, int tc_mode) {
    if (tc_mode == NSA_TC_MODE_FP16_TC) return crt_f16_to_f32(crt_f32_to_f16(x));
    if (tc_mode == NSA_TC_MODE_BF16_TC) return crt_bf16_to_f32(crt_f32_to_bf16(x));
    return x;
}

static inline int crt_p20_resolve_tc(int tc_mode, int q_dt) {
    if (tc_mode == NSA_TC_MODE_FP16_TC || tc_mode == NSA_TC_MODE_BF16_TC || tc_mode == NSA_TC_MODE_FP32) {
        return tc_mode;
    }
    int pol = crt_nsa_telemetry().default_tc_mode.load(std::memory_order_relaxed);
    if (pol == NSA_TC_MODE_FP16_TC || pol == NSA_TC_MODE_BF16_TC || pol == NSA_TC_MODE_FP32) {
        return pol;
    }
    if (q_dt == DTYPE_BFLOAT16) return NSA_TC_MODE_BF16_TC;
    return (q_dt == DTYPE_FLOAT64) ? NSA_TC_MODE_FP32 : NSA_TC_MODE_FP16_TC;
}

CRT_HOST_DEVICE static inline float crt_p20_rd_f32(const void* data, int dt, size_t idx) {
    if (dt == DTYPE_FLOAT32) return ((const float*)data)[idx];
    if (dt == DTYPE_FLOAT16) return crt_f16_to_f32(((const uint16_t*)data)[idx]);
    if (dt == DTYPE_BFLOAT16) return crt_bf16_to_f32(((const uint16_t*)data)[idx]);
    return (float)crt_read_as_double(data, dt, idx);
}

CRT_HOST_DEVICE static inline void crt_p20_wr_f32(void* data, int dt, size_t idx, float v) {
    if (dt == DTYPE_FLOAT32) ((float*)data)[idx] = v;
    else if (dt == DTYPE_FLOAT16) ((uint16_t*)data)[idx] = crt_f32_to_f16(v);
    else if (dt == DTYPE_BFLOAT16) ((uint16_t*)data)[idx] = crt_f32_to_bf16(v);
    else crt_write_from_double(data, dt, idx, (double)v);
}

CRT_HOST_DEVICE static inline size_t crt_p20_qo_off(int rank, int b, int h, int s, int H, int S, int D) {
    return (rank == 4) ? ((((size_t)b * (size_t)H + (size_t)h) * (size_t)S + (size_t)s) * (size_t)D)
                       : ((((size_t)b * (size_t)S + (size_t)s) * (size_t)H + (size_t)h) * (size_t)D);
}

CRT_HOST_DEVICE static inline size_t crt_p20_kv_cur_off(int rank, int b, int kh, int s, int KV_H, int S, int D) {
    return (rank == 4) ? ((((size_t)b * (size_t)KV_H + (size_t)kh) * (size_t)S + (size_t)s) * (size_t)D)
                       : ((((size_t)b * (size_t)S + (size_t)s) * (size_t)KV_H + (size_t)kh) * (size_t)D);
}

CRT_HOST_DEVICE static inline void crt_p20_load_quant_vec(
    const void* src, int dt, size_t off, float* dst, int dim, int dim_pad, int eff_tc
) {
    if (dt == DTYPE_FLOAT32) {
        const float* p = (const float*)src + off;
        if (eff_tc == NSA_TC_MODE_FP32) {
            for (int d = 0; d < dim; ++d) dst[d] = p[d];
        } else {
            for (int d = 0; d < dim; ++d) dst[d] = crt_p20_quant_tc(p[d], eff_tc);
        }
    } else if (dt == DTYPE_FLOAT16 && eff_tc == NSA_TC_MODE_FP16_TC) {
        const uint16_t* p = (const uint16_t*)src + off;
        for (int d = 0; d < dim; ++d) dst[d] = crt_f16_to_f32(p[d]);
    } else if (dt == DTYPE_BFLOAT16 && eff_tc == NSA_TC_MODE_BF16_TC) {
        const uint16_t* p = (const uint16_t*)src + off;
        for (int d = 0; d < dim; ++d) dst[d] = crt_bf16_to_f32(p[d]);
    } else {
        for (int d = 0; d < dim; ++d) dst[d] = crt_p20_quant_tc(crt_p20_rd_f32(src, dt, off + (size_t)d), eff_tc);
    }
    for (int d = dim; d < dim_pad; ++d) dst[d] = 0.0f;
}

CRT_HOST_DEVICE static inline void crt_p20_online_upd_row(
    const float* scs, const float* V_blk, int s0, int tcnt, int w_min, int D_v, int V_stride, int eff_tc,
    float* m_io, float* l_io, float* o_io
) {
    float mt = -INFINITY;
    for (int bo = 0; bo < tcnt; ++bo) {
        if (s0 + bo >= w_min && scs[bo] > mt) mt = scs[bo];
    }
    if (!isfinite(mt)) return;
    float mn = (*m_io > mt) ? *m_io : mt;
    float al = isfinite(*m_io) ? expf(*m_io - mn) : 0.0f;
    for (int d = 0; d < D_v; ++d) o_io[d] *= al;
    float la = (*l_io) * al;
    for (int bo = 0; bo < tcnt; ++bo) {
        float sv = scs[bo];
        if (s0 + bo < w_min || !isfinite(sv)) continue;
        float p = expf(sv - mn);
        float pq = crt_p20_quant_tc(p, eff_tc);
        la += p;
        const float* vr = V_blk + (size_t)bo * (size_t)V_stride;
        for (int d = 0; d < D_v; ++d) o_io[d] += pq * vr[d];
    }
    *m_io = mn;
    *l_io = la;
}

struct CrtNsaPrefillCfg {
    int rank;
    int gate_rank;
    int B;
    int Q_H;
    int KV_H;
    int grp;
    int S_q;
    int cur_seq;
    int past_seq;
    int total_seq;
    int seq_stride;
    int past_stride;
    int D_h;
    int D_v;
    int D_h_pad;
    int D_v_pad;
    int Bk;
    int Bq;
    int num_blks;
    int num_qt;
    int max_rows_pad;
    int is_causal;
    int eff_top_k;
    int eff_init;
    int eff_win;
    int gate_mode;
    int eff_tc;
    int has_gate;
    int has_bg;
    int mode_3br;
    int has_eff_k;
    int has_eff_v;
    float scale;
    float softcap;
    float cmp_weight;
    int dt_q;
    int dt_k;
    int dt_v;
    int dt_pk;
    int dt_pv;
    int dt_ek;
    int dt_ev;
    int dt_gate;
    int dt_bg;
    int dt_y;
};

struct CrtNsaPagedCfg {
    int rank;
    int gate_rank;
    int B;
    int Q_H;
    int KV_H;
    int grp;
    int S_q;
    int D_h;
    int D_v;
    int D_h_pad;
    int D_v_pad;
    int num_blocks;
    int Bk;
    int Bk_pad;
    int Bq;
    int max_blks_seq;
    int max_blks_pad;
    int num_qt;
    int max_rows_pad;
    int is_causal;
    int eff_top_k;
    int eff_init;
    int eff_win;
    int gate_mode;
    int eff_tc;
    int has_ksum;
    int has_vsum;
    int has_gate;
    int has_bg;
    int mode_3br;
    float scale;
    float softcap;
    float cmp_weight;
    int dt_q;
    int dt_kc;
    int dt_vc;
    int dt_bt;
    int dt_cl;
    int dt_ksum;
    int dt_vsum;
    int dt_gate;
    int dt_bg;
    int dt_y;
};

CRT_HOST_DEVICE static inline int64_t crt_p20_rd_i64(const void* data, int dt, size_t idx) {
    if (dt == DTYPE_INT32) return (int64_t)((const int32_t*)data)[idx];
    if (dt == DTYPE_INT64) return ((const int64_t*)data)[idx];
    return crt_read_as_int64(data, dt, idx);
}

CRT_HOST_DEVICE static inline float crt_p20_prefill_kv_elem(
    const CrtNsaPrefillCfg& cfg, bool is_v,
    const void* dek, const void* dpk, const void* dk,
    int b, int kh, int ki, int d
) {
    int dim = is_v ? cfg.D_v : cfg.D_h;
    int has_eff = is_v ? cfg.has_eff_v : cfg.has_eff_k;
    if (has_eff && dek) {
        int dt_e = is_v ? cfg.dt_ev : cfg.dt_ek;
        size_t off = (((size_t)b * (size_t)cfg.KV_H + (size_t)kh) * (size_t)cfg.seq_stride + (size_t)ki) * (size_t)dim + (size_t)d;
        return crt_p20_rd_f32(dek, dt_e, off);
    }
    if (ki < cfg.past_seq) {
        int dt_p = is_v ? cfg.dt_pv : cfg.dt_pk;
        size_t off = (((size_t)b * (size_t)cfg.KV_H + (size_t)kh) * (size_t)cfg.past_stride + (size_t)ki) * (size_t)dim + (size_t)d;
        return crt_p20_rd_f32(dpk, dt_p, off);
    }
    int dt_c = is_v ? cfg.dt_v : cfg.dt_k;
    size_t off = crt_p20_kv_cur_off(cfg.rank, b, kh, ki - cfg.past_seq, cfg.KV_H, cfg.cur_seq, dim) + (size_t)d;
    return crt_p20_rd_f32(dk, dt_c, off);
}

#if defined(__CUDACC__)

CRT_GLOBAL static void crt_p20_write_kv_strided_kernel(
    size_t total_elems, int rank, int B, int KV_H, int past_seq, int cur_seq, int dim,
    int seq_stride, int past_stride, int in_place,
    const void* dpast, int dt_past, const void* dcur, int dt_cur, void* dpres, int dt_pres
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    int tot_s = past_seq + cur_seq;
    if (idx >= total_elems || tot_s <= 0) return;
    int d = (int)(idx % (size_t)dim);
    size_t rem = idx / (size_t)dim;
    int s = (int)(rem % (size_t)tot_s);
    rem /= (size_t)tot_s;
    int kh = (int)(rem % (size_t)KV_H);
    int b = (int)(rem / (size_t)KV_H);
    size_t dst_off = (((size_t)b * (size_t)KV_H + (size_t)kh) * (size_t)seq_stride + (size_t)s) * (size_t)dim + (size_t)d;
    if (s < past_seq) {
        if (in_place || !dpast) return;
        size_t src_p = (((size_t)b * (size_t)KV_H + (size_t)kh) * (size_t)past_stride + (size_t)s) * (size_t)dim + (size_t)d;
        crt_p20_wr_f32(dpres, dt_pres, dst_off, crt_p20_rd_f32(dpast, dt_past, src_p));
    } else {
        size_t src_c = crt_p20_kv_cur_off(rank, b, kh, s - past_seq, KV_H, cur_seq, dim) + (size_t)d;
        crt_p20_wr_f32(dpres, dt_pres, dst_off, crt_p20_rd_f32(dcur, dt_cur, src_c));
    }
}

CRT_GLOBAL static void crt_p20_compress_blocks_kernel(
    size_t total_jobs, CrtNsaPrefillCfg cfg,
    const void* dek, const void* dpk, const void* dk,
    const void* dev, const void* dpv, const void* dv,
    float* d_k_cmp, float* d_v_cmp
) {
    size_t job = (size_t)blockIdx.x;
    if (job >= total_jobs) return;
    int tid = (int)threadIdx.x;
    int nthreads = (int)blockDim.x;
    int lb = (int)(job % (size_t)cfg.num_blks);
    size_t bkh = job / (size_t)cfg.num_blks;
    int b = (int)(bkh / (size_t)cfg.KV_H), kh = (int)(bkh % (size_t)cfg.KV_H);
    int s0 = lb * cfg.Bk;
    int s1 = (s0 + cfg.Bk <= cfg.total_seq) ? (s0 + cfg.Bk) : cfg.total_seq;
    float inv_n = (s1 > s0) ? (1.0f / (float)(s1 - s0)) : 0.0f;
    float* kc_dst = d_k_cmp + (bkh * (size_t)cfg.num_blks + (size_t)lb) * (size_t)cfg.D_h_pad;
    for (int d = tid; d < cfg.D_h_pad; d += nthreads) {
        if (d < cfg.D_h) {
            float acc = 0.0f;
            for (int ki = s0; ki < s1; ++ki) {
                acc += crt_p20_prefill_kv_elem(cfg, false, dek, dpk, dk, b, kh, ki, d);
            }
            kc_dst[d] = crt_p20_quant_tc(acc * inv_n, cfg.eff_tc);
        } else {
            kc_dst[d] = 0.0f;
        }
    }
    if (cfg.mode_3br && d_v_cmp) {
        float* vc_dst = d_v_cmp + (bkh * (size_t)cfg.num_blks + (size_t)lb) * (size_t)cfg.D_v_pad;
        for (int d = tid; d < cfg.D_v_pad; d += nthreads) {
            if (d < cfg.D_v) {
                float acc = 0.0f;
                for (int ki = s0; ki < s1; ++ki) {
                    acc += crt_p20_prefill_kv_elem(cfg, true, dev, dpv, dv, b, kh, ki, d);
                }
                vc_dst[d] = crt_p20_quant_tc(acc * inv_n, cfg.eff_tc);
            } else {
                vc_dst[d] = 0.0f;
            }
        }
    }
}

__device__ static void crt_p20_cta_gemm_tc(
    const float* A, const float* B, float* C_out,
    int M_pad, int K_pad, int N_pad, int b_transposed, int eff_tc,
    float sm_stg_a[4][256], float sm_stg_b[4][256],
    uint16_t sm_a[4][256], uint16_t sm_b[4][256], float sm_c[4][256]
) {
    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int tiles_m = M_pad >> 4;
    int tiles_n = N_pad >> 4;
    int total_tiles = tiles_m * tiles_n;
    int tiles_k = K_pad >> 4;
    for (int tile_idx = warp_id; tile_idx < total_tiles; tile_idx += 4) {
        int tm = (tile_idx / tiles_n) << 4;
        int tn = (tile_idx % tiles_n) << 4;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        if (eff_tc == NSA_TC_MODE_FP16_TC) {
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
                    crt_p20_cp_async16(&sm_stg_a[warp_id][(r << 4) + c4], &A[(tm + r) * K_pad + (kb + c4)], true);
                    if (!b_transposed) {
                        crt_p20_cp_async16(&sm_stg_b[warp_id][(r << 4) + c4], &B[(kb + r) * N_pad + (tn + c4)], true);
                    }
                }
                crt_p20_cp_commit();
                crt_p20_cp_wait_all();
                __syncwarp();
                for (int i = lane; i < 256; i += 32) {
                    int r = i >> 4, c = i & 15;
                    sA[i] = __float2half(sm_stg_a[warp_id][i]);
                    float bv = b_transposed ? B[(tn + c) * K_pad + (kb + r)] : sm_stg_b[warp_id][i];
                    sB[i] = __float2half(bv);
                }
                __syncwarp();
                nvcuda::wmma::load_matrix_sync(fa, sA, 16);
                nvcuda::wmma::load_matrix_sync(fb, sB, 16);
                nvcuda::wmma::mma_sync(fc, fa, fb, fc);
                __syncwarp();
            }
            nvcuda::wmma::store_matrix_sync(sm_c[warp_id], fc, 16, nvcuda::wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < 256; i += 32) {
                int r = i >> 4, c = i & 15;
                C_out[(tm + r) * N_pad + (tn + c)] = sm_c[warp_id][i];
            }
            continue;
        }
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        if (eff_tc == NSA_TC_MODE_BF16_TC) {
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
                    crt_p20_cp_async16(&sm_stg_a[warp_id][(r << 4) + c4], &A[(tm + r) * K_pad + (kb + c4)], true);
                    if (!b_transposed) {
                        crt_p20_cp_async16(&sm_stg_b[warp_id][(r << 4) + c4], &B[(kb + r) * N_pad + (tn + c4)], true);
                    }
                }
                crt_p20_cp_commit();
                crt_p20_cp_wait_all();
                __syncwarp();
                for (int i = lane; i < 256; i += 32) {
                    int r = i >> 4, c = i & 15;
                    sA[i] = __float2bfloat16(sm_stg_a[warp_id][i]);
                    float bv = b_transposed ? B[(tn + c) * K_pad + (kb + r)] : sm_stg_b[warp_id][i];
                    sB[i] = __float2bfloat16(bv);
                }
                __syncwarp();
                nvcuda::wmma::load_matrix_sync(fa, sA, 16);
                nvcuda::wmma::load_matrix_sync(fb, sB, 16);
                nvcuda::wmma::mma_sync(fc, fa, fb, fc);
                __syncwarp();
            }
            nvcuda::wmma::store_matrix_sync(sm_c[warp_id], fc, 16, nvcuda::wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < 256; i += 32) {
                int r = i >> 4, c = i & 15;
                C_out[(tm + r) * N_pad + (tn + c)] = sm_c[warp_id][i];
            }
            continue;
        }
#endif
        for (int i = lane; i < 256; i += 32) {
            int r = tm + (i >> 4), c = tn + (i & 15);
            float acc = 0.0f;
            for (int k = 0; k < K_pad; ++k) {
                float av = crt_p20_quant_tc(A[r * K_pad + k], eff_tc);
                float bv = crt_p20_quant_tc(b_transposed ? B[c * K_pad + k] : B[k * N_pad + c], eff_tc);
                acc += av * bv;
            }
            C_out[r * N_pad + c] = acc;
        }
    }
    __syncthreads();
}

CRT_GLOBAL static void crt_p20_nsa_prefill_tc_kernel(
    size_t total_jobs, CrtNsaPrefillCfg cfg,
    const void* dq, const void* dek, const void* dpk, const void* dk,
    const void* dev, const void* dpv, const void* dv,
    const void* dgate, const void* dbg,
    const float* d_k_cmp, const float* d_v_cmp,
    float* d_ws_all, size_t ws_stride_f, int* d_ibuf_all, size_t ibuf_stride_i,
    void* dy
) {
    __shared__ alignas(16) float sm_stg_a[4][256];
    __shared__ alignas(16) float sm_stg_b[4][256];
    __shared__ alignas(16) uint16_t sm_a[4][256];
    __shared__ alignas(16) uint16_t sm_b[4][256];
    __shared__ alignas(16) float sm_c[4][256];
    __shared__ int sm_n_sel;

    size_t job = (size_t)blockIdx.x;
    if (job >= total_jobs) return;
    int tid = (int)threadIdx.x;
    int nthreads = (int)blockDim.x;
    int qt = (int)(job % (size_t)cfg.num_qt);
    size_t bkh = job / (size_t)cfg.num_qt;
    int b = (int)(bkh / (size_t)cfg.KV_H), kh = (int)(bkh % (size_t)cfg.KV_H);
    int q0 = qt * cfg.Bq;
    int br = (q0 + cfg.Bq <= cfg.S_q) ? cfg.Bq : (cfg.S_q - q0);
    int rows = cfg.grp * br;
    int rows_pad = (rows + 15) & ~15;
    int pos_min = cfg.past_seq + q0;
    int lim_max = cfg.is_causal ? (cfg.past_seq + q0 + br) : cfg.total_seq;
    if (lim_max > cfg.total_seq) lim_max = cfg.total_seq;
    int n_act = (lim_max + cfg.Bk - 1) / cfg.Bk;
    int n_act_pad = (n_act + 15) & ~15;
    int Bk_pad = (cfg.Bk + 15) & ~15;
    int nb_pad = (cfg.num_blks + 15) & ~15;

    float* ws = d_ws_all + job * ws_stride_f;
    int* sel_idx = d_ibuf_all + job * ibuf_stride_i;
    int* mask_blk = sel_idx + cfg.num_blks;

    float* Q_grp = ws;
    float* O_slc = Q_grp + (size_t)cfg.max_rows_pad * (size_t)cfg.D_h_pad;
    float* O_cmp = O_slc + (size_t)cfg.max_rows_pad * (size_t)cfg.D_v_pad;
    float* O_win = O_cmp + (size_t)cfg.max_rows_pad * (size_t)cfg.D_v_pad;
    float* P_cmp = O_win + (size_t)cfg.max_rows_pad * (size_t)cfg.D_v_pad;
    float* imp = P_cmp + (size_t)cfg.max_rows_pad * (size_t)nb_pad;
    float* K_blk = imp + (size_t)nb_pad;
    float* V_blk = K_blk + (size_t)Bk_pad * (size_t)cfg.D_h_pad;
    float* S_blk = V_blk + (size_t)Bk_pad * (size_t)cfg.D_v_pad;
    float* m_s = S_blk + (size_t)cfg.max_rows_pad * (size_t)Bk_pad;
    float* l_s = m_s + cfg.max_rows_pad;
    float* m_w = l_s + cfg.max_rows_pad;
    float* l_w = m_w + cfg.max_rows_pad;

    for (int idx = tid; idx < rows_pad * cfg.D_h_pad; idx += nthreads) {
        int r_i = idx / cfg.D_h_pad, d = idx % cfg.D_h_pad;
        if (r_i < rows && d < cfg.D_h) {
            int j = r_i / br, r = r_i % br;
            size_t qo = crt_p20_qo_off(cfg.rank, b, kh * cfg.grp + j, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_h);
            Q_grp[idx] = crt_p20_quant_tc(crt_p20_rd_f32(dq, cfg.dt_q, qo + (size_t)d), cfg.eff_tc);
        } else {
            Q_grp[idx] = 0.0f;
        }
    }
    for (int i = tid; i < n_act_pad; i += nthreads) imp[i] = 0.0f;
    __syncthreads();

    const float* kc_base = d_k_cmp + bkh * (size_t)cfg.num_blks * (size_t)cfg.D_h_pad;
    const float* vc_base = (cfg.mode_3br && d_v_cmp) ? (d_v_cmp + bkh * (size_t)cfg.num_blks * (size_t)cfg.D_v_pad) : nullptr;
    if (n_act_pad > 0) {
        crt_p20_cta_gemm_tc(Q_grp, kc_base, P_cmp, rows_pad, cfg.D_h_pad, n_act_pad, 1, cfg.eff_tc, sm_stg_a, sm_stg_b, sm_a, sm_b, sm_c);
    }

    for (int r_i = tid; r_i < rows_pad; r_i += nthreads) {
        float* pr = P_cmp + (size_t)r_i * (size_t)n_act_pad;
        if (r_i < rows) {
            int lim_q = cfg.is_causal ? (cfg.past_seq + q0 + (r_i % br) + 1) : cfg.total_seq;
            if (lim_q > cfg.total_seq) lim_q = cfg.total_seq;
            int nb_q = (lim_q + cfg.Bk - 1) / cfg.Bk;
            float mc = -INFINITY;
            for (int lb = 0; lb < nb_q; ++lb) {
                float sc = pr[lb] * cfg.scale;
                if (cfg.softcap > 0.0f) sc = cfg.softcap * tanhf(sc / cfg.softcap);
                pr[lb] = sc;
                if (sc > mc) mc = sc;
            }
            float lc = 0.0f;
            for (int lb = 0; lb < nb_q; ++lb) { pr[lb] = expf(pr[lb] - mc); lc += pr[lb]; }
            float inv_lc = (lc > 0.0f) ? (1.0f / lc) : 0.0f;
            for (int lb = 0; lb < n_act_pad; ++lb) {
                if (lb < nb_q) {
                    float p = pr[lb] * inv_lc;
                    atomicAdd(&imp[lb], p);
                    pr[lb] = cfg.mode_3br ? crt_p20_quant_tc(p, cfg.eff_tc) : p;
                } else {
                    pr[lb] = 0.0f;
                }
            }
        } else {
            for (int lb = 0; lb < n_act_pad; ++lb) pr[lb] = 0.0f;
        }
    }
    __syncthreads();

    if (cfg.mode_3br && vc_base && n_act_pad > 0) {
        crt_p20_cta_gemm_tc(P_cmp, vc_base, O_cmp, rows_pad, n_act_pad, cfg.D_v_pad, 0, cfg.eff_tc, sm_stg_a, sm_stg_b, sm_a, sm_b, sm_c);
    }

    if (tid == 0) {
        for (int lb = 0; lb < n_act; ++lb) mask_blk[lb] = 0;
        int win_first = (cfg.eff_win > 0) ? (((pos_min - cfg.eff_win + 1) > 0 ? (pos_min - cfg.eff_win + 1) : 0) / cfg.Bk) : n_act;
        for (int lb = 0; lb < n_act && lb < cfg.eff_init; ++lb) mask_blk[lb] |= 1;
        if (cfg.eff_win > 0) for (int lb = win_first; lb < n_act; ++lb) mask_blk[lb] |= 2;
        for (int ks = 0; ks < cfg.eff_top_k; ++ks) {
            int best = -1;
            float best_v = -1.0f;
            for (int lb = 0; lb < n_act; ++lb) {
                if (cfg.mode_3br ? (mask_blk[lb] & 1) : (mask_blk[lb] != 0)) continue;
                if (imp[lb] > best_v) { best_v = imp[lb]; best = lb; }
            }
            if (best < 0) break;
            mask_blk[best] |= 1;
        }
        int ns = 0;
        for (int lb = 0; lb < n_act; ++lb) if (mask_blk[lb] != 0) sel_idx[ns++] = lb;
        sm_n_sel = ns;
    }
    for (int r_i = tid; r_i < rows_pad; r_i += nthreads) {
        m_s[r_i] = -INFINITY; l_s[r_i] = 0.0f; m_w[r_i] = -INFINITY; l_w[r_i] = 0.0f;
    }
    for (int idx = tid; idx < rows_pad * cfg.D_v_pad; idx += nthreads) {
        O_slc[idx] = 0.0f;
        if (cfg.mode_3br) O_win[idx] = 0.0f;
    }
    __syncthreads();

    int n_sel = sm_n_sel;
    for (int si = 0; si < n_sel; ++si) {
        int lb = sel_idx[si];
        int s0 = lb * cfg.Bk;
        int tcnt = (s0 + cfg.Bk <= lim_max) ? cfg.Bk : (lim_max - s0);
        int tcnt_pad = (tcnt + 15) & ~15;
        int in_slc = cfg.mode_3br ? ((mask_blk[lb] & 1) != 0) : 1;
        int in_win = cfg.mode_3br ? ((mask_blk[lb] & 2) != 0) : 0;

        for (int idx = tid; idx < tcnt_pad * cfg.D_h_pad; idx += nthreads) {
            int bo = idx / cfg.D_h_pad, d = idx % cfg.D_h_pad;
            K_blk[idx] = (bo < tcnt && d < cfg.D_h)
                ? crt_p20_quant_tc(crt_p20_prefill_kv_elem(cfg, false, dek, dpk, dk, b, kh, s0 + bo, d), cfg.eff_tc)
                : 0.0f;
        }
        for (int idx = tid; idx < tcnt_pad * cfg.D_v_pad; idx += nthreads) {
            int bo = idx / cfg.D_v_pad, d = idx % cfg.D_v_pad;
            V_blk[idx] = (bo < tcnt && d < cfg.D_v)
                ? crt_p20_quant_tc(crt_p20_prefill_kv_elem(cfg, true, dev, dpv, dv, b, kh, s0 + bo, d), cfg.eff_tc)
                : 0.0f;
        }
        __syncthreads();

        crt_p20_cta_gemm_tc(Q_grp, K_blk, S_blk, rows_pad, cfg.D_h_pad, tcnt_pad, 1, cfg.eff_tc, sm_stg_a, sm_stg_b, sm_a, sm_b, sm_c);

        for (int r_i = tid; r_i < rows; r_i += nthreads) {
            int pos_q = cfg.past_seq + q0 + (r_i % br);
            int lim_q = cfg.is_causal ? (pos_q + 1) : cfg.total_seq;
            if (lim_q > cfg.total_seq) lim_q = cfg.total_seq;
            float* sr = S_blk + (size_t)r_i * (size_t)tcnt_pad;
            for (int bo = 0; bo < tcnt; ++bo) {
                if (s0 + bo >= lim_q) { sr[bo] = -INFINITY; continue; }
                float sc = sr[bo] * cfg.scale;
                if (cfg.softcap > 0.0f) sc = cfg.softcap * tanhf(sc / cfg.softcap);
                sr[bo] = sc;
            }
            if (in_slc) {
                crt_p20_online_upd_row(sr, V_blk, s0, tcnt, 0, cfg.D_v, cfg.D_v_pad, cfg.eff_tc, &m_s[r_i], &l_s[r_i], O_slc + (size_t)r_i * (size_t)cfg.D_v_pad);
            }
            if (in_win) {
                int w_min = (cfg.eff_win > 0 && (pos_q - cfg.eff_win + 1) > 0) ? (pos_q - cfg.eff_win + 1) : 0;
                crt_p20_online_upd_row(sr, V_blk, s0, tcnt, w_min, cfg.D_v, cfg.D_v_pad, cfg.eff_tc, &m_w[r_i], &l_w[r_i], O_win + (size_t)r_i * (size_t)cfg.D_v_pad);
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < rows * cfg.D_v; idx += nthreads) {
        int r_i = idx / cfg.D_v, d = idx % cfg.D_v;
        int j = r_i / br, r = r_i % br;
        int qh = kh * cfg.grp + j;
        float inv_ls = (l_s[r_i] > 0.0f) ? (1.0f / l_s[r_i]) : 0.0f;
        float os_v = O_slc[(size_t)r_i * (size_t)cfg.D_v_pad + (size_t)d] * inv_ls;
        float val = os_v;
        if (cfg.mode_3br) {
            float gc = 0.0f, gs = 1.0f, gw = 0.0f;
            if (cfg.has_bg && dbg) {
                size_t bgo = (((size_t)b * (size_t)cfg.S_q + (size_t)(q0 + r)) * (size_t)cfg.Q_H + (size_t)qh) * 3U;
                gc = crt_p20_sig(crt_p20_rd_f32(dbg, cfg.dt_bg, bgo));
                gs = crt_p20_sig(crt_p20_rd_f32(dbg, cfg.dt_bg, bgo + 1U));
                gw = (cfg.eff_win > 0) ? crt_p20_sig(crt_p20_rd_f32(dbg, cfg.dt_bg, bgo + 2U)) : 0.0f;
            } else {
                float hw = (cfg.eff_win > 0) ? 1.0f : 0.0f;
                float inv_w = 1.0f / (1.0f + cfg.cmp_weight + hw);
                gc = cfg.cmp_weight * inv_w; gs = inv_w; gw = hw * inv_w;
            }
            float inv_lw = (l_w[r_i] > 0.0f) ? (1.0f / l_w[r_i]) : 0.0f;
            float oc_v = O_cmp[(size_t)r_i * (size_t)cfg.D_v_pad + (size_t)d];
            float ow_v = O_win[(size_t)r_i * (size_t)cfg.D_v_pad + (size_t)d] * inv_lw;
            val = gc * oc_v + gs * os_v + gw * ow_v;
        }
        size_t yo = crt_p20_qo_off(cfg.rank, b, qh, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_v) + (size_t)d;
        if (cfg.has_gate && dgate) {
            size_t go = crt_p20_qo_off(cfg.gate_rank, b, qh, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_v) + (size_t)d;
            val *= crt_p20_gate_act(crt_p20_rd_f32(dgate, cfg.dt_gate, go), cfg.gate_mode);
        }
        crt_p20_wr_f32(dy, cfg.dt_y, yo, val);
    }
}

CRT_GLOBAL static void crt_p20_paged_nsa_tc_kernel(
    size_t total_jobs, CrtNsaPagedCfg cfg,
    const void* dq, const void* dkc, const void* dvc,
    const void* dbt, const void* dcl,
    const void* dksum, const void* dvsum,
    const void* dgate, const void* dbg,
    float* d_ws_all, size_t ws_stride_f, int* d_ibuf_all, size_t ibuf_stride_i,
    void* dy
) {
    __shared__ alignas(16) float sm_stg_a[4][256];
    __shared__ alignas(16) float sm_stg_b[4][256];
    __shared__ alignas(16) uint16_t sm_a[4][256];
    __shared__ alignas(16) uint16_t sm_b[4][256];
    __shared__ alignas(16) float sm_c[4][256];
    __shared__ int sm_n_sel;

    size_t job = (size_t)blockIdx.x;
    if (job >= total_jobs) return;
    int tid = (int)threadIdx.x;
    int nthreads = (int)blockDim.x;
    int qt = (int)(job % (size_t)cfg.num_qt);
    size_t bkh = job / (size_t)cfg.num_qt;
    int b = (int)(bkh / (size_t)cfg.KV_H), kvh = (int)(bkh % (size_t)cfg.KV_H);
    int q0 = qt * cfg.Bq;
    int br = (q0 + cfg.Bq <= cfg.S_q) ? cfg.Bq : (cfg.S_q - q0);
    int rows = cfg.grp * br;
    int rows_pad = (rows + 15) & ~15;
    int ctx_len = (int)crt_p20_rd_i64(dcl, cfg.dt_cl, (size_t)b);
    if (ctx_len <= 0) {
        for (int idx = tid; idx < rows * cfg.D_v; idx += nthreads) {
            int r_i = idx / cfg.D_v, d = idx % cfg.D_v;
            int qh = kvh * cfg.grp + (r_i / br), r = r_i % br;
            size_t yo = crt_p20_qo_off(cfg.rank, b, qh, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_v) + (size_t)d;
            crt_p20_wr_f32(dy, cfg.dt_y, yo, 0.0f);
        }
        return;
    }

    int q_abs0 = (ctx_len >= cfg.S_q) ? (ctx_len - cfg.S_q + q0) : q0;
    int q_abs_last = (ctx_len >= cfg.S_q) ? (ctx_len - cfg.S_q + q0 + br - 1) : (q0 + br - 1);
    int lim_max = cfg.is_causal ? (q_abs_last + 1) : ctx_len;
    if (lim_max > ctx_len) lim_max = ctx_len;
    int n_act = (lim_max + cfg.Bk - 1) / cfg.Bk;
    if (n_act > cfg.max_blks_seq) n_act = cfg.max_blks_seq;
    int n_act_pad = (n_act + 15) & ~15;

    float* ws = d_ws_all + job * ws_stride_f;
    int* sel_idx = d_ibuf_all + job * ibuf_stride_i;
    int* mask_blk = sel_idx + cfg.max_blks_seq;

    float* Q_grp = ws;
    float* O_slc = Q_grp + (size_t)cfg.max_rows_pad * (size_t)cfg.D_h_pad;
    float* O_cmp = O_slc + (size_t)cfg.max_rows_pad * (size_t)cfg.D_v_pad;
    float* O_win = O_cmp + (size_t)cfg.max_rows_pad * (size_t)cfg.D_v_pad;
    float* P_cmp = O_win + (size_t)cfg.max_rows_pad * (size_t)cfg.D_v_pad;
    float* imp = P_cmp + (size_t)cfg.max_rows_pad * (size_t)cfg.max_blks_pad;
    float* kc_loc = imp + (size_t)cfg.max_blks_pad;
    float* vc_loc = kc_loc + (size_t)cfg.max_blks_pad * (size_t)cfg.D_h_pad;
    float* K_blk = vc_loc + (size_t)cfg.max_blks_pad * (size_t)cfg.D_v_pad;
    float* V_blk = K_blk + (size_t)cfg.Bk_pad * (size_t)cfg.D_h_pad;
    float* S_blk = V_blk + (size_t)cfg.Bk_pad * (size_t)cfg.D_v_pad;
    float* ms = S_blk + (size_t)cfg.max_rows_pad * (size_t)cfg.Bk_pad;
    float* ls = ms + cfg.max_rows_pad;
    float* mw = ls + cfg.max_rows_pad;
    float* lw = mw + cfg.max_rows_pad;

    for (int idx = tid; idx < rows_pad * cfg.D_h_pad; idx += nthreads) {
        int r_i = idx / cfg.D_h_pad, d = idx % cfg.D_h_pad;
        if (r_i < rows && d < cfg.D_h) {
            int j = r_i / br, r = r_i % br;
            size_t qo = crt_p20_qo_off(cfg.rank, b, kvh * cfg.grp + j, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_h);
            Q_grp[idx] = crt_p20_quant_tc(crt_p20_rd_f32(dq, cfg.dt_q, qo + (size_t)d), cfg.eff_tc);
        } else {
            Q_grp[idx] = 0.0f;
        }
    }

    for (int idx = tid; idx < n_act_pad * cfg.D_h_pad; idx += nthreads) {
        int lb = idx / cfg.D_h_pad, d = idx % cfg.D_h_pad;
        if (lb < n_act && d < cfg.D_h) {
            int pblk = (int)crt_p20_rd_i64(dbt, cfg.dt_bt, (size_t)b * (size_t)cfg.max_blks_seq + (size_t)lb);
            int tcnt = lim_max - lb * cfg.Bk;
            if (tcnt > cfg.Bk) tcnt = cfg.Bk;
            if (pblk < 0 || pblk >= cfg.num_blocks || tcnt <= 0) {
                kc_loc[idx] = 0.0f;
            } else if (cfg.has_ksum && dksum && tcnt == cfg.Bk) {
                size_t ks_off = ((size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.D_h + (size_t)d;
                kc_loc[idx] = crt_p20_quant_tc(crt_p20_rd_f32(dksum, cfg.dt_ksum, ks_off), cfg.eff_tc);
            } else {
                size_t kb = (((size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.Bk) * (size_t)cfg.D_h;
                float acc = 0.0f;
                for (int bo = 0; bo < tcnt; ++bo) acc += crt_p20_rd_f32(dkc, cfg.dt_kc, kb + (size_t)bo * (size_t)cfg.D_h + (size_t)d);
                kc_loc[idx] = crt_p20_quant_tc(acc / (float)tcnt, cfg.eff_tc);
            }
        } else {
            kc_loc[idx] = 0.0f;
        }
    }
    if (cfg.mode_3br) {
        for (int idx = tid; idx < n_act_pad * cfg.D_v_pad; idx += nthreads) {
            int lb = idx / cfg.D_v_pad, d = idx % cfg.D_v_pad;
            if (lb < n_act && d < cfg.D_v) {
                int pblk = (int)crt_p20_rd_i64(dbt, cfg.dt_bt, (size_t)b * (size_t)cfg.max_blks_seq + (size_t)lb);
                int tcnt = lim_max - lb * cfg.Bk;
                if (tcnt > cfg.Bk) tcnt = cfg.Bk;
                if (pblk < 0 || pblk >= cfg.num_blocks || tcnt <= 0) {
                    vc_loc[idx] = 0.0f;
                } else if (cfg.has_vsum && dvsum && tcnt == cfg.Bk) {
                    size_t vs_off = ((size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.D_v + (size_t)d;
                    vc_loc[idx] = crt_p20_quant_tc(crt_p20_rd_f32(dvsum, cfg.dt_vsum, vs_off), cfg.eff_tc);
                } else {
                    size_t vb = (((size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.Bk) * (size_t)cfg.D_v;
                    float acc = 0.0f;
                    for (int bo = 0; bo < tcnt; ++bo) acc += crt_p20_rd_f32(dvc, cfg.dt_vc, vb + (size_t)bo * (size_t)cfg.D_v + (size_t)d);
                    vc_loc[idx] = crt_p20_quant_tc(acc / (float)tcnt, cfg.eff_tc);
                }
            } else {
                vc_loc[idx] = 0.0f;
            }
        }
    }
    for (int i = tid; i < n_act_pad; i += nthreads) imp[i] = 0.0f;
    __syncthreads();

    if (n_act_pad > 0) {
        crt_p20_cta_gemm_tc(Q_grp, kc_loc, P_cmp, rows_pad, cfg.D_h_pad, n_act_pad, 1, cfg.eff_tc, sm_stg_a, sm_stg_b, sm_a, sm_b, sm_c);
    }

    for (int r_i = tid; r_i < rows_pad; r_i += nthreads) {
        float* pr = P_cmp + (size_t)r_i * (size_t)n_act_pad;
        if (r_i < rows) {
            int r = r_i % br;
            int q_abs = (ctx_len >= cfg.S_q) ? (ctx_len - cfg.S_q + q0 + r) : (q0 + r);
            int lim_q = cfg.is_causal ? (q_abs + 1) : ctx_len;
            if (lim_q > ctx_len) lim_q = ctx_len;
            int nb_q = (lim_q + cfg.Bk - 1) / cfg.Bk;
            if (nb_q > n_act) nb_q = n_act;
            float mc = -INFINITY;
            for (int lb = 0; lb < nb_q; ++lb) {
                float sc = pr[lb] * cfg.scale;
                if (cfg.softcap > 0.0f) sc = cfg.softcap * tanhf(sc / cfg.softcap);
                pr[lb] = sc;
                if (sc > mc) mc = sc;
            }
            float lc = 0.0f;
            for (int lb = 0; lb < nb_q; ++lb) { pr[lb] = expf(pr[lb] - mc); lc += pr[lb]; }
            float inv_lc = (lc > 0.0f) ? (1.0f / lc) : 0.0f;
            for (int lb = 0; lb < n_act_pad; ++lb) {
                if (lb < nb_q) {
                    float p = pr[lb] * inv_lc;
                    atomicAdd(&imp[lb], p);
                    pr[lb] = cfg.mode_3br ? crt_p20_quant_tc(p, cfg.eff_tc) : p;
                } else {
                    pr[lb] = 0.0f;
                }
            }
        } else {
            for (int lb = 0; lb < n_act_pad; ++lb) pr[lb] = 0.0f;
        }
    }
    __syncthreads();

    if (cfg.mode_3br && n_act_pad > 0) {
        crt_p20_cta_gemm_tc(P_cmp, vc_loc, O_cmp, rows_pad, n_act_pad, cfg.D_v_pad, 0, cfg.eff_tc, sm_stg_a, sm_stg_b, sm_a, sm_b, sm_c);
    }

    if (tid == 0) {
        for (int lb = 0; lb < n_act; ++lb) mask_blk[lb] = 0;
        int win_first = (cfg.eff_win > 0) ? (((q_abs0 - cfg.eff_win + 1) > 0 ? (q_abs0 - cfg.eff_win + 1) : 0) / cfg.Bk) : n_act;
        for (int lb = 0; lb < n_act && lb < cfg.eff_init; ++lb) mask_blk[lb] |= 1;
        if (cfg.eff_win > 0) for (int lb = win_first; lb < n_act; ++lb) mask_blk[lb] |= 2;
        for (int ks = 0; ks < cfg.eff_top_k; ++ks) {
            int best = -1;
            float best_v = -1.0f;
            for (int lb = 0; lb < n_act; ++lb) {
                if (cfg.mode_3br ? (mask_blk[lb] & 1) : (mask_blk[lb] != 0)) continue;
                if (imp[lb] > best_v) { best_v = imp[lb]; best = lb; }
            }
            if (best < 0) break;
            mask_blk[best] |= 1;
        }
        int ns = 0;
        for (int lb = 0; lb < n_act; ++lb) if (mask_blk[lb] != 0) sel_idx[ns++] = lb;
        sm_n_sel = ns;
    }
    for (int r_i = tid; r_i < rows_pad; r_i += nthreads) {
        ms[r_i] = -INFINITY; ls[r_i] = 0.0f; mw[r_i] = -INFINITY; lw[r_i] = 0.0f;
    }
    for (int idx = tid; idx < rows_pad * cfg.D_v_pad; idx += nthreads) {
        O_slc[idx] = 0.0f;
        if (cfg.mode_3br) O_win[idx] = 0.0f;
    }
    __syncthreads();

    int n_sel = sm_n_sel;
    for (int si = 0; si < n_sel; ++si) {
        int lb = sel_idx[si];
        int pblk = (int)crt_p20_rd_i64(dbt, cfg.dt_bt, (size_t)b * (size_t)cfg.max_blks_seq + (size_t)lb);
        if (pblk < 0 || pblk >= cfg.num_blocks) continue;
        int s0 = lb * cfg.Bk;
        int tcnt = lim_max - s0;
        if (tcnt > cfg.Bk) tcnt = cfg.Bk;
        int tcnt_pad = (tcnt + 15) & ~15;
        int in_slc = cfg.mode_3br ? ((mask_blk[lb] & 1) != 0) : 1;
        int in_win = cfg.mode_3br ? ((mask_blk[lb] & 2) != 0) : 0;
        size_t kb = (((size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.Bk) * (size_t)cfg.D_h;
        size_t vb = (((size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.Bk) * (size_t)cfg.D_v;

        for (int idx = tid; idx < tcnt_pad * cfg.D_h_pad; idx += nthreads) {
            int bo = idx / cfg.D_h_pad, d = idx % cfg.D_h_pad;
            K_blk[idx] = (bo < tcnt && d < cfg.D_h)
                ? crt_p20_quant_tc(crt_p20_rd_f32(dkc, cfg.dt_kc, kb + (size_t)bo * (size_t)cfg.D_h + (size_t)d), cfg.eff_tc)
                : 0.0f;
        }
        for (int idx = tid; idx < tcnt_pad * cfg.D_v_pad; idx += nthreads) {
            int bo = idx / cfg.D_v_pad, d = idx % cfg.D_v_pad;
            V_blk[idx] = (bo < tcnt && d < cfg.D_v)
                ? crt_p20_quant_tc(crt_p20_rd_f32(dvc, cfg.dt_vc, vb + (size_t)bo * (size_t)cfg.D_v + (size_t)d), cfg.eff_tc)
                : 0.0f;
        }
        __syncthreads();

        crt_p20_cta_gemm_tc(Q_grp, K_blk, S_blk, rows_pad, cfg.D_h_pad, tcnt_pad, 1, cfg.eff_tc, sm_stg_a, sm_stg_b, sm_a, sm_b, sm_c);

        for (int r_i = tid; r_i < rows; r_i += nthreads) {
            int r = r_i % br;
            int q_abs = (ctx_len >= cfg.S_q) ? (ctx_len - cfg.S_q + q0 + r) : (q0 + r);
            int lim_q = cfg.is_causal ? (q_abs + 1) : ctx_len;
            if (lim_q > ctx_len) lim_q = ctx_len;
            float* sr = S_blk + (size_t)r_i * (size_t)tcnt_pad;
            for (int bo = 0; bo < tcnt; ++bo) {
                if (s0 + bo >= lim_q) { sr[bo] = -INFINITY; continue; }
                float sc = sr[bo] * cfg.scale;
                if (cfg.softcap > 0.0f) sc = cfg.softcap * tanhf(sc / cfg.softcap);
                sr[bo] = sc;
            }
            if (in_slc) {
                crt_p20_online_upd_row(sr, V_blk, s0, tcnt, 0, cfg.D_v, cfg.D_v_pad, cfg.eff_tc, &ms[r_i], &ls[r_i], O_slc + (size_t)r_i * (size_t)cfg.D_v_pad);
            }
            if (in_win) {
                int w_min = (cfg.eff_win > 0 && (q_abs - cfg.eff_win + 1) > 0) ? (q_abs - cfg.eff_win + 1) : 0;
                crt_p20_online_upd_row(sr, V_blk, s0, tcnt, w_min, cfg.D_v, cfg.D_v_pad, cfg.eff_tc, &mw[r_i], &lw[r_i], O_win + (size_t)r_i * (size_t)cfg.D_v_pad);
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < rows * cfg.D_v; idx += nthreads) {
        int r_i = idx / cfg.D_v, d = idx % cfg.D_v;
        int j = r_i / br, r = r_i % br;
        int qh = kvh * cfg.grp + j;
        float inv_ls = (ls[r_i] > 0.0f) ? (1.0f / ls[r_i]) : 0.0f;
        float os_v = O_slc[(size_t)r_i * (size_t)cfg.D_v_pad + (size_t)d] * inv_ls;
        float val = os_v;
        if (cfg.mode_3br) {
            float gc = 0.0f, gs = 1.0f, gw = 0.0f;
            if (cfg.has_bg && dbg) {
                size_t bgo = (((size_t)b * (size_t)cfg.S_q + (size_t)(q0 + r)) * (size_t)cfg.Q_H + (size_t)qh) * 3U;
                gc = crt_p20_sig(crt_p20_rd_f32(dbg, cfg.dt_bg, bgo));
                gs = crt_p20_sig(crt_p20_rd_f32(dbg, cfg.dt_bg, bgo + 1U));
                gw = (cfg.eff_win > 0) ? crt_p20_sig(crt_p20_rd_f32(dbg, cfg.dt_bg, bgo + 2U)) : 0.0f;
            } else {
                float hw = (cfg.eff_win > 0) ? 1.0f : 0.0f;
                float inv_w = 1.0f / (1.0f + cfg.cmp_weight + hw);
                gc = cfg.cmp_weight * inv_w; gs = inv_w; gw = hw * inv_w;
            }
            float inv_lw = (lw[r_i] > 0.0f) ? (1.0f / lw[r_i]) : 0.0f;
            float oc_v = O_cmp[(size_t)r_i * (size_t)cfg.D_v_pad + (size_t)d];
            float ow_v = O_win[(size_t)r_i * (size_t)cfg.D_v_pad + (size_t)d] * inv_lw;
            val = gc * oc_v + gs * os_v + gw * ow_v;
        }
        size_t yo = crt_p20_qo_off(cfg.rank, b, qh, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_v) + (size_t)d;
        if (cfg.has_gate && dgate) {
            size_t go = crt_p20_qo_off(cfg.gate_rank, b, qh, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_v) + (size_t)d;
            val *= crt_p20_gate_act(crt_p20_rd_f32(dgate, cfg.dt_gate, go), cfg.gate_mode);
        }
        crt_p20_wr_f32(dy, cfg.dt_y, yo, val);
    }
}

#else

static void crt_p20_write_kv_strided_host(
    int rank, int B, int KV_H, int past_seq, int cur_seq, int dim,
    int seq_stride, int past_stride, int in_place,
    const void* dpast, int dt_past, const void* dcur, int dt_cur, void* dpres, int dt_pres
) {
    if (!dpres || (past_seq + cur_seq) <= 0) return;
    size_t eb = crt_dtype_bytes((DataType)dt_pres);
    bool same_p = (dpast && dt_past == dt_pres);
    bool same_c = (dcur && dt_cur == dt_pres);
    for (int b = 0; b < B; ++b) {
        for (int kh = 0; kh < KV_H; ++kh) {
            size_t dst_h = ((size_t)b * (size_t)KV_H + (size_t)kh) * (size_t)seq_stride * (size_t)dim;
            if (!in_place && past_seq > 0 && dpast) {
                size_t src_p = ((size_t)b * (size_t)KV_H + (size_t)kh) * (size_t)past_stride * (size_t)dim;
                size_t cnt = (size_t)past_seq * (size_t)dim;
                if (same_p && eb > 0) {
                    memcpy((uint8_t*)dpres + dst_h * eb, (const uint8_t*)dpast + src_p * eb, cnt * eb);
                } else {
                    for (size_t i = 0; i < cnt; ++i) crt_p20_wr_f32(dpres, dt_pres, dst_h + i, crt_p20_rd_f32(dpast, dt_past, src_p + i));
                }
            }
            if (cur_seq > 0 && dcur) {
                size_t dst_c = dst_h + (size_t)past_seq * (size_t)dim;
                for (int s = 0; s < cur_seq; ++s) {
                    size_t src_c = crt_p20_kv_cur_off(rank, b, kh, s, KV_H, cur_seq, dim);
                    size_t dst_o = dst_c + (size_t)s * (size_t)dim;
                    if (same_c && eb > 0) {
                        memcpy((uint8_t*)dpres + dst_o * eb, (const uint8_t*)dcur + src_c * eb, (size_t)dim * eb);
                    } else {
                        for (int d = 0; d < dim; ++d) crt_p20_wr_f32(dpres, dt_pres, dst_o + (size_t)d, crt_p20_rd_f32(dcur, dt_cur, src_c + (size_t)d));
                    }
                }
            }
        }
    }
}

#endif

static inline int crt_p20_count_active_blks(
    int n_act, int eff_init, int eff_top_k, int eff_win, int pos_min, int Bk, int mode_3br
) {
    if (n_act <= 0) return 0;
    int init_c = std::min(n_act, std::max(0, eff_init));
    int win_first = (eff_win > 0) ? (std::max(0, pos_min - eff_win + 1) / Bk) : n_act;
    int win_c = (eff_win > 0 && win_first < n_act) ? (n_act - win_first) : 0;
    if (!mode_3br) {
        int union_anchor_win = init_c + ((win_first >= init_c) ? win_c : std::max(0, n_act - init_c));
        return std::min(n_act, union_anchor_win + std::max(0, eff_top_k));
    }
    int slc_c = std::min(n_act, init_c + std::max(0, eff_top_k));
    return std::min(n_act, std::max(slc_c, win_c) + std::min(slc_c, win_c));
}

extern "C" {

void cuda_nsa_reset_stats(void) {
    auto& st = crt_nsa_telemetry();
    st.prefill_calls.store(0, std::memory_order_relaxed);
    st.paged_decode_calls.store(0, std::memory_order_relaxed);
    st.fp16_tc_calls.store(0, std::memory_order_relaxed);
    st.bf16_tc_calls.store(0, std::memory_order_relaxed);
    st.fp32_calls.store(0, std::memory_order_relaxed);
    st.total_candidate_blocks.store(0, std::memory_order_relaxed);
    st.selected_active_blocks.store(0, std::memory_order_relaxed);
    st.skipped_kv_blocks.store(0, std::memory_order_relaxed);
    st.mma_16x16x16_tiles.store(0, std::memory_order_relaxed);
    st.kv_bytes_actual_read.store(0, std::memory_order_relaxed);
    st.kv_bytes_dense_baseline.store(0, std::memory_order_relaxed);
    st.kv_bytes_saved.store(0, std::memory_order_relaxed);
    st.last_block_size.store(0, std::memory_order_relaxed);
    st.last_top_k_blocks.store(0, std::memory_order_relaxed);
    st.last_window_tokens.store(0, std::memory_order_relaxed);
    st.last_effective_tc_mode.store(0, std::memory_order_relaxed);
    cuda_nsa_int4_reset_stats();
}

void crt_nsa_query_policy(int* out_tc, int* out_bs, int* out_topk, int* out_win) {
    auto& st = crt_nsa_telemetry();
    if (out_tc) *out_tc = st.default_tc_mode.load(std::memory_order_relaxed);
    if (out_bs) *out_bs = st.default_block_size.load(std::memory_order_relaxed);
    if (out_topk) *out_topk = st.default_top_k.load(std::memory_order_relaxed);
    if (out_win) *out_win = st.default_window_tokens.load(std::memory_order_relaxed);
}

void crt_nsa_record_paged_external(
    int eff_tc, int bk, int eff_top_k, int eff_win,
    uint64_t cand_blks, uint64_t sel_blks, uint64_t mma_tiles,
    uint64_t actual_bytes, uint64_t dense_bytes
) {
    auto& st_tel = crt_nsa_telemetry();
    uint64_t saved_bytes = (dense_bytes > actual_bytes) ? (dense_bytes - actual_bytes) : 0ULL;
    st_tel.paged_decode_calls.fetch_add(1, std::memory_order_relaxed);
    if (eff_tc == NSA_TC_MODE_FP16_TC) st_tel.fp16_tc_calls.fetch_add(1, std::memory_order_relaxed);
    else if (eff_tc == NSA_TC_MODE_BF16_TC) st_tel.bf16_tc_calls.fetch_add(1, std::memory_order_relaxed);
    else st_tel.fp32_calls.fetch_add(1, std::memory_order_relaxed);
    st_tel.total_candidate_blocks.fetch_add(cand_blks, std::memory_order_relaxed);
    st_tel.selected_active_blocks.fetch_add(sel_blks, std::memory_order_relaxed);
    if (cand_blks > sel_blks) st_tel.skipped_kv_blocks.fetch_add(cand_blks - sel_blks, std::memory_order_relaxed);
    if (eff_tc != NSA_TC_MODE_FP32) st_tel.mma_16x16x16_tiles.fetch_add(mma_tiles, std::memory_order_relaxed);
    st_tel.kv_bytes_actual_read.fetch_add(actual_bytes, std::memory_order_relaxed);
    st_tel.kv_bytes_dense_baseline.fetch_add(dense_bytes, std::memory_order_relaxed);
    st_tel.kv_bytes_saved.fetch_add(saved_bytes, std::memory_order_relaxed);
    st_tel.last_block_size.store(bk, std::memory_order_relaxed);
    st_tel.last_top_k_blocks.store(eff_top_k, std::memory_order_relaxed);
    st_tel.last_window_tokens.store(eff_win, std::memory_order_relaxed);
    st_tel.last_effective_tc_mode.store(eff_tc, std::memory_order_relaxed);
}

void cuda_nsa_get_stats(uint64_t* out_counters12, int* out_last_params4) {
    auto& st = crt_nsa_telemetry();
    if (out_counters12) {
        out_counters12[0] = st.prefill_calls.load(std::memory_order_relaxed);
        out_counters12[1] = st.paged_decode_calls.load(std::memory_order_relaxed);
        out_counters12[2] = st.fp16_tc_calls.load(std::memory_order_relaxed);
        out_counters12[3] = st.bf16_tc_calls.load(std::memory_order_relaxed);
        out_counters12[4] = st.fp32_calls.load(std::memory_order_relaxed);
        out_counters12[5] = st.total_candidate_blocks.load(std::memory_order_relaxed);
        out_counters12[6] = st.selected_active_blocks.load(std::memory_order_relaxed);
        out_counters12[7] = st.skipped_kv_blocks.load(std::memory_order_relaxed);
        out_counters12[8] = st.mma_16x16x16_tiles.load(std::memory_order_relaxed);
        out_counters12[9] = st.kv_bytes_actual_read.load(std::memory_order_relaxed);
        out_counters12[10] = st.kv_bytes_dense_baseline.load(std::memory_order_relaxed);
        out_counters12[11] = st.kv_bytes_saved.load(std::memory_order_relaxed);
    }
    if (out_last_params4) {
        out_last_params4[0] = st.last_block_size.load(std::memory_order_relaxed);
        out_last_params4[1] = st.last_top_k_blocks.load(std::memory_order_relaxed);
        out_last_params4[2] = st.last_window_tokens.load(std::memory_order_relaxed);
        out_last_params4[3] = st.last_effective_tc_mode.load(std::memory_order_relaxed);
    }
}

void cuda_nsa_set_default_policy(int default_tc_mode, int default_block_size, int default_top_k, int default_window_tokens) {
    auto& st = crt_nsa_telemetry();
    if (default_tc_mode >= NSA_TC_MODE_AUTO && default_tc_mode <= NSA_TC_MODE_FP32) {
        st.default_tc_mode.store(default_tc_mode, std::memory_order_relaxed);
    }
    if (default_block_size >= 16 && default_block_size <= 128) {
        st.default_block_size.store((default_block_size + 15) & ~15, std::memory_order_relaxed);
    }
    if (default_top_k > 0) {
        st.default_top_k.store(default_top_k, std::memory_order_relaxed);
    }
    st.default_window_tokens.store(default_window_tokens, std::memory_order_relaxed);
}

void nsa_block_sparse_attention_forward(
    const Tensor* Q, const Tensor* K, const Tensor* V,
    const Tensor* attn_gate, const Tensor* past_key, const Tensor* past_value,
    const Tensor* branch_gates,
    Tensor* Y, Tensor* present_key, Tensor* present_value,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal,
    int block_size, int top_k_blocks, int init_blocks, int local_window_tokens,
    int gate_mode, int tc_mode, float cmp_weight, float softcap, int kv_seq_stride
) {
    if (!Q || !K || !V || !Y || !Q->data || !K->data || !V->data || !Y->data) return;
    if ((Q->ndim != 3 && Q->ndim != 4) || K->ndim != Q->ndim || V->ndim != Q->ndim || Y->ndim != Q->ndim) return;

    auto& st_tel = crt_nsa_telemetry();
    CrtNsaPrefillCfg cfg{};
    cfg.rank = Q->ndim;
    cfg.B = Q->shape[0];
    cfg.Q_H = (cfg.rank == 4) ? Q->shape[1] : q_num_heads;
    cfg.KV_H = (cfg.rank == 4) ? K->shape[1] : kv_num_heads;
    if (cfg.B <= 0 || cfg.Q_H <= 0 || cfg.KV_H <= 0 || (cfg.Q_H % cfg.KV_H) != 0) return;
    cfg.grp = cfg.Q_H / cfg.KV_H;
    cfg.S_q = (cfg.rank == 4) ? Q->shape[2] : Q->shape[1];
    cfg.cur_seq = (cfg.rank == 4) ? K->shape[2] : K->shape[1];
    cfg.D_h = (cfg.rank == 4) ? Q->shape[3] : (Q->shape[2] / cfg.Q_H);
    cfg.D_v = (cfg.rank == 4) ? V->shape[3] : (V->shape[2] / cfg.KV_H);
    if (cfg.S_q <= 0 || cfg.cur_seq < 0 || cfg.D_h <= 0 || cfg.D_v <= 0) return;
    cfg.D_h_pad = (cfg.D_h + 15) & ~15;
    cfg.D_v_pad = (cfg.D_v + 15) & ~15;
    cfg.past_seq = (past_key && past_key->data && past_key->ndim == 4) ? past_key->shape[2] : 0;
    cfg.total_seq = cfg.past_seq + cfg.cur_seq;
    cfg.seq_stride = (kv_seq_stride >= cfg.total_seq) ? kv_seq_stride : cfg.total_seq;
    cfg.past_stride = (kv_seq_stride >= cfg.past_seq && kv_seq_stride > 0) ? kv_seq_stride : cfg.past_seq;

    int pol_bs = st_tel.default_block_size.load(std::memory_order_relaxed);
    int raw_bs = (block_size > 0) ? block_size : pol_bs;
    cfg.Bk = (raw_bs + 15) & ~15;
    if (cfg.Bk < 16) cfg.Bk = 16;
    if (cfg.Bk > 128) cfg.Bk = 128;
    cfg.Bq = (is_causal == 2 && cfg.S_q <= 16) ? 1 : 16;
    cfg.eff_tc = crt_p20_resolve_tc(tc_mode, (int)Q->dtype);
    cfg.eff_top_k = (top_k_blocks > 0) ? top_k_blocks : st_tel.default_top_k.load(std::memory_order_relaxed);
    cfg.eff_init = (init_blocks >= 0) ? init_blocks : 1;
    int pol_win = st_tel.default_window_tokens.load(std::memory_order_relaxed);
    cfg.eff_win = (local_window_tokens >= 0) ? local_window_tokens : (pol_win > 0 ? pol_win : 0);
    cfg.is_causal = is_causal;
    cfg.gate_mode = gate_mode;
    cfg.scale = (scale == 0.0f) ? (1.0f / sqrtf((float)cfg.D_h)) : scale;
    cfg.softcap = softcap;
    cfg.cmp_weight = cmp_weight;
    cfg.has_gate = (attn_gate && attn_gate->data && gate_mode != NSA_GATE_NONE && attn_gate->size >= Y->size) ? 1 : 0;
    cfg.gate_rank = cfg.has_gate ? attn_gate->ndim : cfg.rank;
    cfg.has_bg = (branch_gates && branch_gates->data && branch_gates->size >= (size_t)cfg.B * (size_t)cfg.Q_H * (size_t)cfg.S_q * 3U) ? 1 : 0;
    cfg.mode_3br = (cfg.has_bg || cmp_weight > 0.0f) ? 1 : 0;
    cfg.dt_q = (int)Q->dtype;
    cfg.dt_k = (int)K->dtype;
    cfg.dt_v = (int)V->dtype;
    cfg.dt_y = (int)Y->dtype;
    cfg.dt_gate = cfg.has_gate ? (int)attn_gate->dtype : 0;
    cfg.dt_bg = cfg.has_bg ? (int)branch_gates->dtype : 0;

    int has_pk = (past_key && past_key->data && cfg.past_seq > 0) ? 1 : 0;
    int has_pv = (past_value && past_value->data && cfg.past_seq > 0) ? 1 : 0;
    int write_nk = (present_key && present_key->data && present_key->size > 0) ? 1 : 0;
    int write_nv = (present_value && present_value->data && present_value->size > 0) ? 1 : 0;
    cfg.dt_pk = has_pk ? (int)past_key->dtype : 0;
    cfg.dt_pv = has_pv ? (int)past_value->dtype : 0;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);

    Tensor pk_view, pv_view, nk_view, nv_view;
    if (has_pk) {
        pk_view = *past_key;
        pk_view.size = (size_t)cfg.B * (size_t)cfg.KV_H * (size_t)cfg.past_stride * (size_t)cfg.D_h;
    }
    if (has_pv) {
        pv_view = *past_value;
        pv_view.size = (size_t)cfg.B * (size_t)cfg.KV_H * (size_t)cfg.past_stride * (size_t)cfg.D_v;
    }
    if (write_nk) {
        nk_view = *present_key;
        nk_view.size = (size_t)cfg.B * (size_t)cfg.KV_H * (size_t)cfg.seq_stride * (size_t)cfg.D_h;
    }
    if (write_nv) {
        nv_view = *present_value;
        nv_view.size = (size_t)cfg.B * (size_t)cfg.KV_H * (size_t)cfg.seq_stride * (size_t)cfg.D_v;
    }

    const void* dq = crt_upload_input(0, Q);
    const void* dk = crt_upload_input(1, K);
    const void* dv = crt_upload_input(2, V);
    const void* dgate = cfg.has_gate ? crt_upload_input(3, attn_gate) : nullptr;
    const void* dpk = has_pk ? crt_upload_input(4, &pk_view) : nullptr;
    const void* dpv = has_pv ? crt_upload_input(5, &pv_view) : nullptr;
    const void* dbg = cfg.has_bg ? crt_upload_input(6, branch_gates) : nullptr;
    void* dy = crt_prepare_output(7, Y);
    bool k_alias_host = (has_pk && write_nk && past_key->data == present_key->data && cfg.seq_stride == cfg.past_stride);
    bool v_alias_host = (has_pv && write_nv && past_value->data == present_value->data && cfg.seq_stride == cfg.past_stride);
    void* dnk = write_nk ? (k_alias_host ? const_cast<void*>(dpk) : crt_prepare_output(8, &nk_view)) : nullptr;
    void* dnv = write_nv ? (v_alias_host ? const_cast<void*>(dpv) : crt_prepare_output(9, &nv_view)) : nullptr;
    if (!dq || !dk || !dv || !dy) return;

    int k_in_place = (dpk && dnk && dpk == dnk && cfg.seq_stride == cfg.past_stride) ? 1 : 0;
    int v_in_place = (dpv && dnv && dpv == dnv && cfg.seq_stride == cfg.past_stride) ? 1 : 0;

    if (write_nk && dnk) {
#if defined(__CUDACC__)
        size_t tot_k = (size_t)cfg.B * (size_t)cfg.KV_H * (size_t)cfg.total_seq * (size_t)cfg.D_h;
        if (tot_k > 0) {
            crt_p20_write_kv_strided_kernel<<<(unsigned int)((tot_k + 255U) / 256U), 256, 0, crt_p20_stream(ws)>>>(
                tot_k, cfg.rank, cfg.B, cfg.KV_H, cfg.past_seq, cfg.cur_seq, cfg.D_h,
                cfg.seq_stride, cfg.past_stride, k_in_place, dpk, cfg.dt_pk, dk, cfg.dt_k, dnk, (int)present_key->dtype
            );
        }
#else
        crt_p20_write_kv_strided_host(
            cfg.rank, cfg.B, cfg.KV_H, cfg.past_seq, cfg.cur_seq, cfg.D_h,
            cfg.seq_stride, cfg.past_stride, k_in_place, dpk, cfg.dt_pk, dk, cfg.dt_k, dnk, (int)present_key->dtype
        );
#endif
        cfg.has_eff_k = 1;
        cfg.dt_ek = (int)present_key->dtype;
    }
    if (write_nv && dnv) {
#if defined(__CUDACC__)
        size_t tot_v = (size_t)cfg.B * (size_t)cfg.KV_H * (size_t)cfg.total_seq * (size_t)cfg.D_v;
        if (tot_v > 0) {
            crt_p20_write_kv_strided_kernel<<<(unsigned int)((tot_v + 255U) / 256U), 256, 0, crt_p20_stream(ws)>>>(
                tot_v, cfg.rank, cfg.B, cfg.KV_H, cfg.past_seq, cfg.cur_seq, cfg.D_v,
                cfg.seq_stride, cfg.past_stride, v_in_place, dpv, cfg.dt_pv, dv, cfg.dt_v, dnv, (int)present_value->dtype
            );
        }
#else
        crt_p20_write_kv_strided_host(
            cfg.rank, cfg.B, cfg.KV_H, cfg.past_seq, cfg.cur_seq, cfg.D_v,
            cfg.seq_stride, cfg.past_stride, v_in_place, dpv, cfg.dt_pv, dv, cfg.dt_v, dnv, (int)present_value->dtype
        );
#endif
        cfg.has_eff_v = 1;
        cfg.dt_ev = (int)present_value->dtype;
    }

    if (cfg.total_seq <= 0) {
#if defined(__CUDACC__)
        cudaMemsetAsync(dy, 0, Y->size * crt_dtype_bytes(Y->dtype), crt_p20_stream(ws));
#else
        memset(dy, 0, Y->size * crt_dtype_bytes(Y->dtype));
#endif
        crt_download_output(Y, dy);
        return;
    }

    cfg.num_blks = (cfg.total_seq + cfg.Bk - 1) / cfg.Bk;
    cfg.num_qt = (cfg.S_q + cfg.Bq - 1) / cfg.Bq;
    cfg.max_rows_pad = ((cfg.grp * cfg.Bq) + 15) & ~15;
    size_t bkh_tot = (size_t)cfg.B * (size_t)cfg.KV_H;
    size_t jobs = bkh_tot * (size_t)cfg.num_qt;
    size_t eb_k = crt_dtype_bytes(K->dtype);
    size_t eb_v = crt_dtype_bytes(V->dtype);

    uint64_t cand_blks_acc = 0, sel_blks_acc = 0, mma_tiles_acc = 0;
    uint64_t dense_bytes_acc = 0;
    uint64_t cmp_build_bytes = (uint64_t)bkh_tot * (uint64_t)cfg.total_seq * (uint64_t)(cfg.D_h * eb_k + (cfg.mode_3br ? cfg.D_v * eb_v : 0));
    uint64_t sparse_tile_bytes = 0;
    int tiles_m = cfg.max_rows_pad >> 4;
    int tiles_dh = cfg.D_h_pad >> 4;
    int tiles_dv = cfg.D_v_pad >> 4;
    int tiles_bk = ((cfg.Bk + 15) & ~15) >> 4;

    for (int qt = 0; qt < cfg.num_qt; ++qt) {
        int q0 = qt * cfg.Bq;
        int br = (q0 + cfg.Bq <= cfg.S_q) ? cfg.Bq : (cfg.S_q - q0);
        int lim_max = cfg.is_causal ? std::min(cfg.total_seq, cfg.past_seq + q0 + br) : cfg.total_seq;
        int n_act = (lim_max + cfg.Bk - 1) / cfg.Bk;
        int n_sel_est = crt_p20_count_active_blks(n_act, cfg.eff_init, cfg.eff_top_k, cfg.eff_win, cfg.past_seq + q0, cfg.Bk, cfg.mode_3br);
        int n_act_tiles = ((n_act + 15) & ~15) >> 4;
        cand_blks_acc += (uint64_t)bkh_tot * (uint64_t)n_act;
        sel_blks_acc += (uint64_t)bkh_tot * (uint64_t)n_sel_est;
        uint64_t mma_qt = (uint64_t)tiles_m * (uint64_t)n_act_tiles * (uint64_t)tiles_dh;
        if (cfg.mode_3br) mma_qt += (uint64_t)tiles_m * (uint64_t)tiles_dv * (uint64_t)n_act_tiles;
        mma_qt += (uint64_t)n_sel_est * (uint64_t)tiles_m * (uint64_t)tiles_bk * (uint64_t)(tiles_dh + tiles_dv);
        mma_tiles_acc += (uint64_t)bkh_tot * mma_qt;
        dense_bytes_acc += (uint64_t)bkh_tot * (uint64_t)lim_max * (uint64_t)(cfg.D_h * eb_k + cfg.D_v * eb_v);
        uint64_t sel_toks = (uint64_t)std::min(lim_max, n_sel_est * cfg.Bk);
        uint64_t sum_bytes_qt = (uint64_t)n_act * (uint64_t)(cfg.D_h * sizeof(uint16_t) + (cfg.mode_3br ? cfg.D_v * sizeof(uint16_t) : 0));
        sparse_tile_bytes += (uint64_t)bkh_tot * (sum_bytes_qt + sel_toks * (uint64_t)(cfg.D_h * eb_k + cfg.D_v * eb_v));
    }
    uint64_t actual_bytes_acc = (cfg.num_qt > 1) ? (cmp_build_bytes + sparse_tile_bytes) : sparse_tile_bytes;
    uint64_t saved_bytes = (dense_bytes_acc > actual_bytes_acc) ? (dense_bytes_acc - actual_bytes_acc) : 0ULL;

#if defined(__CUDACC__)
    int nb_pad = (cfg.num_blks + 15) & ~15;
    int Bk_pad = (cfg.Bk + 15) & ~15;
    size_t k_cmp_elems = bkh_tot * (size_t)cfg.num_blks * (size_t)cfg.D_h_pad;
    size_t v_cmp_elems = cfg.mode_3br ? (bkh_tot * (size_t)cfg.num_blks * (size_t)cfg.D_v_pad) : 1U;
    size_t ws_stride_f = (size_t)cfg.max_rows_pad * ((size_t)cfg.D_h_pad + 3U * (size_t)cfg.D_v_pad + (size_t)nb_pad + (size_t)Bk_pad + 4U) +
                         (size_t)nb_pad + (size_t)Bk_pad * (size_t)(cfg.D_h_pad + cfg.D_v_pad);
    size_t ibuf_stride_i = (size_t)cfg.num_blks * 2U;
    float* d_cmp_buf = (float*)crt_acquire_scratch(10, (k_cmp_elems + v_cmp_elems) * sizeof(float));
    float* d_ws_all = (float*)crt_acquire_scratch(11, jobs * ws_stride_f * sizeof(float));
    int* d_ibuf_all = (int*)crt_acquire_scratch(12, jobs * ibuf_stride_i * sizeof(int));
    if (!d_cmp_buf || !d_ws_all || !d_ibuf_all) return;
    float* d_k_cmp = d_cmp_buf;
    float* d_v_cmp = cfg.mode_3br ? (d_cmp_buf + k_cmp_elems) : nullptr;
    size_t cmp_jobs = bkh_tot * (size_t)cfg.num_blks;
    cudaStream_t strm = crt_p20_stream(ws);
    (void)cudaGetLastError();
    crt_p20_compress_blocks_kernel<<<(unsigned int)cmp_jobs, 128, 0, strm>>>(
        cmp_jobs, cfg, dnk, dpk, dk, dnv, dpv, dv, d_k_cmp, d_v_cmp
    );
    if (cudaGetLastError() != cudaSuccess) return;
    crt_p20_nsa_prefill_tc_kernel<<<(unsigned int)jobs, 128, 0, strm>>>(
        jobs, cfg, dq, dnk, dpk, dk, dnv, dpv, dv, dgate, dbg,
        d_k_cmp, d_v_cmp, d_ws_all, ws_stride_f, d_ibuf_all, ibuf_stride_i, dy
    );
    if (cudaGetLastError() != cudaSuccess) return;
#else
    size_t k_cmp_elems = bkh_tot * (size_t)cfg.num_blks * (size_t)cfg.D_h_pad;
    size_t v_cmp_elems = cfg.mode_3br ? (bkh_tot * (size_t)cfg.num_blks * (size_t)cfg.D_v_pad) : 1U;
    float* d_cmp_buf = (float*)crt_acquire_scratch(10, (k_cmp_elems + v_cmp_elems) * sizeof(float));
    if (!d_cmp_buf) return;
    float* k_cmp = d_cmp_buf;
    float* v_cmp = cfg.mode_3br ? (d_cmp_buf + k_cmp_elems) : nullptr;

    size_t cmp_jobs = bkh_tot * (size_t)cfg.num_blks;
    bool enable_mt = (bkh_tot * (size_t)cfg.S_q * (size_t)cfg.D_h >= 16384U);
    crt_p20_parallel_for(cmp_jobs, enable_mt && (cmp_jobs >= 8U), [&](size_t s, size_t e) {
        std::vector<float> tmp((size_t)std::max(cfg.D_h_pad, cfg.D_v_pad), 0.0f);
        for (size_t cj = s; cj < e; ++cj) {
            int lb = (int)(cj % (size_t)cfg.num_blks);
            size_t bkh = cj / (size_t)cfg.num_blks;
            int b = (int)(bkh / (size_t)cfg.KV_H), kh = (int)(bkh % (size_t)cfg.KV_H);
            int s0 = lb * cfg.Bk, s1 = std::min(cfg.total_seq, s0 + cfg.Bk);
            float inv_n = (s1 > s0) ? (1.0f / (float)(s1 - s0)) : 0.0f;
            float* kc_dst = k_cmp + cj * (size_t)cfg.D_h_pad;
            memset(kc_dst, 0, (size_t)cfg.D_h_pad * sizeof(float));
            if (cfg.has_eff_k && dnk && cfg.dt_ek == DTYPE_FLOAT32) {
                const float* kb = (const float*)dnk + (((size_t)b * (size_t)cfg.KV_H + (size_t)kh) * (size_t)cfg.seq_stride + (size_t)s0) * (size_t)cfg.D_h;
                for (int ki = 0; ki < (s1 - s0); ++ki) {
                    const float* row = kb + (size_t)ki * (size_t)cfg.D_h;
                    for (int d = 0; d < cfg.D_h; ++d) kc_dst[d] += row[d];
                }
            } else {
                for (int ki = s0; ki < s1; ++ki) {
                    for (int d = 0; d < cfg.D_h; ++d) kc_dst[d] += crt_p20_prefill_kv_elem(cfg, false, dnk, dpk, dk, b, kh, ki, d);
                }
            }
            for (int d = 0; d < cfg.D_h; ++d) kc_dst[d] = crt_p20_quant_tc(kc_dst[d] * inv_n, cfg.eff_tc);
            if (cfg.mode_3br && v_cmp) {
                float* vc_dst = v_cmp + cj * (size_t)cfg.D_v_pad;
                memset(vc_dst, 0, (size_t)cfg.D_v_pad * sizeof(float));
                for (int ki = s0; ki < s1; ++ki) {
                    for (int d = 0; d < cfg.D_v; ++d) vc_dst[d] += crt_p20_prefill_kv_elem(cfg, true, dnv, dpv, dv, b, kh, ki, d);
                }
                for (int d = 0; d < cfg.D_v; ++d) vc_dst[d] = crt_p20_quant_tc(vc_dst[d] * inv_n, cfg.eff_tc);
            }
        }
    });

    crt_p20_parallel_for(jobs, enable_mt, [&](size_t s, size_t e) {
        int max_rows = cfg.grp * cfg.Bq;
        std::vector<float> buf(
            (size_t)max_rows * ((size_t)cfg.D_h_pad + 3U * (size_t)cfg.D_v_pad + (size_t)cfg.num_blks + 4U) +
            (size_t)cfg.num_blks + (size_t)cfg.Bk * (size_t)(cfg.D_h_pad + cfg.D_v_pad + 1U),
            0.0f
        );
        std::vector<int> ibuf((size_t)cfg.num_blks * 2U, 0);
        float* Q_grp = buf.data();
        float* O_slc = Q_grp + (size_t)max_rows * (size_t)cfg.D_h_pad;
        float* O_cmp = O_slc + (size_t)max_rows * (size_t)cfg.D_v_pad;
        float* O_win = O_cmp + (size_t)max_rows * (size_t)cfg.D_v_pad;
        float* P_cmp = O_win + (size_t)max_rows * (size_t)cfg.D_v_pad;
        float* imp = P_cmp + (size_t)max_rows * (size_t)cfg.num_blks;
        float* K_blk = imp + (size_t)cfg.num_blks;
        float* V_blk = K_blk + (size_t)cfg.Bk * (size_t)cfg.D_h_pad;
        float* scs = V_blk + (size_t)cfg.Bk * (size_t)cfg.D_v_pad;
        float* m_s = scs + cfg.Bk;
        float* l_s = m_s + max_rows;
        float* m_w = l_s + max_rows;
        float* l_w = m_w + max_rows;
        int* sel_idx = ibuf.data();
        int* mask_blk = sel_idx + cfg.num_blks;

        for (size_t job = s; job < e; ++job) {
            int qt = (int)(job % (size_t)cfg.num_qt);
            size_t bkh = job / (size_t)cfg.num_qt;
            int b = (int)(bkh / (size_t)cfg.KV_H), kh = (int)(bkh % (size_t)cfg.KV_H);
            int q0 = qt * cfg.Bq;
            int br = std::min(cfg.Bq, cfg.S_q - q0);
            int rows = cfg.grp * br;
            int pos_min = cfg.past_seq + q0;
            int lim_max = cfg.is_causal ? std::min(cfg.total_seq, cfg.past_seq + q0 + br) : cfg.total_seq;
            int n_act = (lim_max + cfg.Bk - 1) / cfg.Bk;

            for (int j = 0; j < cfg.grp; ++j) {
                int qh = kh * cfg.grp + j;
                for (int r = 0; r < br; ++r) {
                    size_t qo = crt_p20_qo_off(cfg.rank, b, qh, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_h);
                    crt_p20_load_quant_vec(dq, cfg.dt_q, qo, Q_grp + (size_t)(j * br + r) * (size_t)cfg.D_h_pad, cfg.D_h, cfg.D_h_pad, cfg.eff_tc);
                }
            }

            memset(imp, 0, (size_t)n_act * sizeof(float));
            if (cfg.mode_3br) memset(O_cmp, 0, (size_t)rows * (size_t)cfg.D_v_pad * sizeof(float));
            const float* kc_base = k_cmp + bkh * (size_t)cfg.num_blks * (size_t)cfg.D_h_pad;
            const float* vc_base = (cfg.mode_3br && v_cmp) ? (v_cmp + bkh * (size_t)cfg.num_blks * (size_t)cfg.D_v_pad) : nullptr;

            for (int r_i = 0; r_i < rows; ++r_i) {
                int lim_q = cfg.is_causal ? std::min(cfg.total_seq, cfg.past_seq + q0 + (r_i % br) + 1) : cfg.total_seq;
                int nb_q = (lim_q + cfg.Bk - 1) / cfg.Bk;
                float* pr = P_cmp + (size_t)r_i * (size_t)cfg.num_blks;
                const float* qr = Q_grp + (size_t)r_i * (size_t)cfg.D_h_pad;
                float mc = -INFINITY;
                for (int lb = 0; lb < nb_q; ++lb) {
                    const float* kcl = kc_base + (size_t)lb * (size_t)cfg.D_h_pad;
                    float dot = 0.0f;
                    for (int d = 0; d < cfg.D_h; ++d) dot += qr[d] * kcl[d];
                    float sc = dot * cfg.scale;
                    if (cfg.softcap > 0.0f) sc = cfg.softcap * tanhf(sc / cfg.softcap);
                    pr[lb] = sc;
                    if (sc > mc) mc = sc;
                }
                float lc = 0.0f;
                for (int lb = 0; lb < nb_q; ++lb) { pr[lb] = expf(pr[lb] - mc); lc += pr[lb]; }
                float inv_lc = (lc > 0.0f) ? (1.0f / lc) : 0.0f;
                for (int lb = 0; lb < nb_q; ++lb) {
                    float p = pr[lb] * inv_lc;
                    imp[lb] += p;
                    if (cfg.mode_3br && vc_base) {
                        float pq = crt_p20_quant_tc(p, cfg.eff_tc);
                        const float* vcl = vc_base + (size_t)lb * (size_t)cfg.D_v_pad;
                        float* oc = O_cmp + (size_t)r_i * (size_t)cfg.D_v_pad;
                        for (int d = 0; d < cfg.D_v; ++d) oc[d] += pq * vcl[d];
                    }
                }
            }

            memset(mask_blk, 0, (size_t)n_act * sizeof(int));
            int win_first = (cfg.eff_win > 0) ? (std::max(0, pos_min - cfg.eff_win + 1) / cfg.Bk) : n_act;
            for (int lb = 0; lb < n_act && lb < cfg.eff_init; ++lb) mask_blk[lb] |= 1;
            if (cfg.eff_win > 0) for (int lb = win_first; lb < n_act; ++lb) mask_blk[lb] |= 2;
            for (int ks = 0; ks < cfg.eff_top_k; ++ks) {
                int best = -1;
                float best_v = -1.0f;
                for (int lb = 0; lb < n_act; ++lb) {
                    if (cfg.mode_3br ? (mask_blk[lb] & 1) : (mask_blk[lb] != 0)) continue;
                    if (imp[lb] > best_v) { best_v = imp[lb]; best = lb; }
                }
                if (best < 0) break;
                mask_blk[best] |= 1;
            }
            int n_sel = 0;
            for (int lb = 0; lb < n_act; ++lb) if (mask_blk[lb] != 0) sel_idx[n_sel++] = lb;

            for (int r_i = 0; r_i < rows; ++r_i) { m_s[r_i] = -INFINITY; l_s[r_i] = 0.0f; m_w[r_i] = -INFINITY; l_w[r_i] = 0.0f; }
            memset(O_slc, 0, (size_t)rows * (size_t)cfg.D_v_pad * sizeof(float));
            if (cfg.mode_3br) memset(O_win, 0, (size_t)rows * (size_t)cfg.D_v_pad * sizeof(float));

            for (int si = 0; si < n_sel; ++si) {
                int lb = sel_idx[si];
                int s0 = lb * cfg.Bk;
                int tcnt = std::min(cfg.Bk, lim_max - s0);
                int in_slc = cfg.mode_3br ? ((mask_blk[lb] & 1) != 0) : 1;
                int in_win = cfg.mode_3br ? ((mask_blk[lb] & 2) != 0) : 0;

                if (cfg.has_eff_k && dnk) {
                    size_t kb = (((size_t)b * (size_t)cfg.KV_H + (size_t)kh) * (size_t)cfg.seq_stride + (size_t)s0) * (size_t)cfg.D_h;
                    for (int bo = 0; bo < tcnt; ++bo) {
                        crt_p20_load_quant_vec(dnk, cfg.dt_ek, kb + (size_t)bo * (size_t)cfg.D_h, K_blk + (size_t)bo * (size_t)cfg.D_h_pad, cfg.D_h, cfg.D_h_pad, cfg.eff_tc);
                    }
                } else {
                    for (int bo = 0; bo < tcnt; ++bo) {
                        float* kd = K_blk + (size_t)bo * (size_t)cfg.D_h_pad;
                        for (int d = 0; d < cfg.D_h; ++d) kd[d] = crt_p20_quant_tc(crt_p20_prefill_kv_elem(cfg, false, dnk, dpk, dk, b, kh, s0 + bo, d), cfg.eff_tc);
                    }
                }
                if (cfg.has_eff_v && dnv) {
                    size_t vb = (((size_t)b * (size_t)cfg.KV_H + (size_t)kh) * (size_t)cfg.seq_stride + (size_t)s0) * (size_t)cfg.D_v;
                    for (int bo = 0; bo < tcnt; ++bo) {
                        crt_p20_load_quant_vec(dnv, cfg.dt_ev, vb + (size_t)bo * (size_t)cfg.D_v, V_blk + (size_t)bo * (size_t)cfg.D_v_pad, cfg.D_v, cfg.D_v_pad, cfg.eff_tc);
                    }
                } else {
                    for (int bo = 0; bo < tcnt; ++bo) {
                        float* vd = V_blk + (size_t)bo * (size_t)cfg.D_v_pad;
                        for (int d = 0; d < cfg.D_v; ++d) vd[d] = crt_p20_quant_tc(crt_p20_prefill_kv_elem(cfg, true, dnv, dpv, dv, b, kh, s0 + bo, d), cfg.eff_tc);
                    }
                }

                for (int r_i = 0; r_i < rows; ++r_i) {
                    int pos_q = cfg.past_seq + q0 + (r_i % br);
                    int lim_q = cfg.is_causal ? std::min(cfg.total_seq, pos_q + 1) : cfg.total_seq;
                    const float* qr = Q_grp + (size_t)r_i * (size_t)cfg.D_h_pad;
                    for (int bo = 0; bo < tcnt; ++bo) {
                        if (s0 + bo >= lim_q) { scs[bo] = -INFINITY; continue; }
                        const float* kr = K_blk + (size_t)bo * (size_t)cfg.D_h_pad;
                        float dot = 0.0f;
                        for (int d = 0; d < cfg.D_h; ++d) dot += qr[d] * kr[d];
                        float sc = dot * cfg.scale;
                        if (cfg.softcap > 0.0f) sc = cfg.softcap * tanhf(sc / cfg.softcap);
                        scs[bo] = sc;
                    }
                    if (in_slc) {
                        crt_p20_online_upd_row(scs, V_blk, s0, tcnt, 0, cfg.D_v, cfg.D_v_pad, cfg.eff_tc, &m_s[r_i], &l_s[r_i], O_slc + (size_t)r_i * (size_t)cfg.D_v_pad);
                    }
                    if (in_win) {
                        int w_min = (cfg.eff_win > 0) ? std::max(0, pos_q - cfg.eff_win + 1) : 0;
                        crt_p20_online_upd_row(scs, V_blk, s0, tcnt, w_min, cfg.D_v, cfg.D_v_pad, cfg.eff_tc, &m_w[r_i], &l_w[r_i], O_win + (size_t)r_i * (size_t)cfg.D_v_pad);
                    }
                }
            }

            for (int j = 0; j < cfg.grp; ++j) {
                int qh = kh * cfg.grp + j;
                for (int r = 0; r < br; ++r) {
                    int r_i = j * br + r;
                    float inv_ls = (l_s[r_i] > 0.0f) ? (1.0f / l_s[r_i]) : 0.0f;
                    const float* os = O_slc + (size_t)r_i * (size_t)cfg.D_v_pad;
                    size_t yo = crt_p20_qo_off(cfg.rank, b, qh, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_v);
                    size_t go = cfg.has_gate ? crt_p20_qo_off(cfg.gate_rank, b, qh, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_v) : 0U;
                    float gc = 0.0f, gs = 1.0f, gw = 0.0f;
                    if (cfg.mode_3br) {
                        if (cfg.has_bg && dbg) {
                            size_t bgo = (((size_t)b * (size_t)cfg.S_q + (size_t)(q0 + r)) * (size_t)cfg.Q_H + (size_t)qh) * 3U;
                            gc = crt_p20_sig(crt_p20_rd_f32(dbg, cfg.dt_bg, bgo));
                            gs = crt_p20_sig(crt_p20_rd_f32(dbg, cfg.dt_bg, bgo + 1U));
                            gw = (cfg.eff_win > 0) ? crt_p20_sig(crt_p20_rd_f32(dbg, cfg.dt_bg, bgo + 2U)) : 0.0f;
                        } else {
                            float hw = (cfg.eff_win > 0) ? 1.0f : 0.0f;
                            float inv_w = 1.0f / (1.0f + cfg.cmp_weight + hw);
                            gc = cfg.cmp_weight * inv_w; gs = inv_w; gw = hw * inv_w;
                        }
                    }
                    float inv_lw = (cfg.mode_3br && l_w[r_i] > 0.0f) ? (1.0f / l_w[r_i]) : 0.0f;
                    const float* oc = O_cmp + (size_t)r_i * (size_t)cfg.D_v_pad;
                    const float* ow = O_win + (size_t)r_i * (size_t)cfg.D_v_pad;
                    for (int d = 0; d < cfg.D_v; ++d) {
                        float val = cfg.mode_3br ? (gc * oc[d] + gs * (os[d] * inv_ls) + gw * (ow[d] * inv_lw)) : (os[d] * inv_ls);
                        if (cfg.has_gate && dgate) val *= crt_p20_gate_act(crt_p20_rd_f32(dgate, cfg.dt_gate, go + (size_t)d), cfg.gate_mode);
                        crt_p20_wr_f32(dy, cfg.dt_y, yo + (size_t)d, val);
                    }
                }
            }
        }
    });
#endif

    crt_download_output(Y, dy);
    if (write_nk && dnk) crt_download_output(&nk_view, dnk);
    if (write_nv && dnv) crt_download_output(&nv_view, dnv);
    st_tel.prefill_calls.fetch_add(1, std::memory_order_relaxed);
    if (cfg.eff_tc == NSA_TC_MODE_FP16_TC) st_tel.fp16_tc_calls.fetch_add(1, std::memory_order_relaxed);
    else if (cfg.eff_tc == NSA_TC_MODE_BF16_TC) st_tel.bf16_tc_calls.fetch_add(1, std::memory_order_relaxed);
    else st_tel.fp32_calls.fetch_add(1, std::memory_order_relaxed);
    st_tel.total_candidate_blocks.fetch_add(cand_blks_acc, std::memory_order_relaxed);
    st_tel.selected_active_blocks.fetch_add(sel_blks_acc, std::memory_order_relaxed);
    if (cand_blks_acc > sel_blks_acc) st_tel.skipped_kv_blocks.fetch_add(cand_blks_acc - sel_blks_acc, std::memory_order_relaxed);
    if (cfg.eff_tc != NSA_TC_MODE_FP32) st_tel.mma_16x16x16_tiles.fetch_add(mma_tiles_acc, std::memory_order_relaxed);
    st_tel.kv_bytes_actual_read.fetch_add(actual_bytes_acc, std::memory_order_relaxed);
    st_tel.kv_bytes_dense_baseline.fetch_add(dense_bytes_acc, std::memory_order_relaxed);
    st_tel.kv_bytes_saved.fetch_add(saved_bytes, std::memory_order_relaxed);
    st_tel.last_block_size.store(cfg.Bk, std::memory_order_relaxed);
    st_tel.last_top_k_blocks.store(cfg.eff_top_k, std::memory_order_relaxed);
    st_tel.last_window_tokens.store(cfg.eff_win, std::memory_order_relaxed);
    st_tel.last_effective_tc_mode.store(cfg.eff_tc, std::memory_order_relaxed);
}

void paged_nsa_block_sparse_attention_forward(
    const Tensor* Q, const Tensor* key_cache, const Tensor* value_cache,
    const Tensor* block_tables, const Tensor* context_lens,
    const Tensor* key_summary, const Tensor* value_summary,
    const Tensor* attn_gate, const Tensor* branch_gates,
    Tensor* Y,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal,
    int top_k_blocks, int init_blocks, int local_window_tokens,
    int gate_mode, int tc_mode, float cmp_weight, float softcap
) {
    if (!Q || !key_cache || !value_cache || !block_tables || !context_lens || !Y) return;
    if (!Q->data || !key_cache->data || !value_cache->data || !block_tables->data || !context_lens->data || !Y->data) return;
    if ((Q->ndim != 3 && Q->ndim != 4) || key_cache->ndim != 4 || value_cache->ndim != 4) return;
    if (block_tables->ndim != 2 || context_lens->ndim != 1) return;

    auto& st_tel = crt_nsa_telemetry();
    CrtNsaPagedCfg cfg{};
    cfg.rank = Q->ndim;
    cfg.B = Q->shape[0];
    cfg.Q_H = (cfg.rank == 4) ? Q->shape[1] : q_num_heads;
    cfg.S_q = (cfg.rank == 4) ? Q->shape[2] : Q->shape[1];
    if (cfg.B <= 0 || cfg.Q_H <= 0 || cfg.S_q <= 0) return;
    cfg.D_h = (cfg.rank == 4) ? Q->shape[3] : (Q->shape[2] / cfg.Q_H);
    cfg.num_blocks = key_cache->shape[0];
    cfg.KV_H = key_cache->shape[1];
    cfg.Bk = key_cache->shape[2];
    cfg.D_v = value_cache->shape[3];
    if (kv_num_heads > 0 && cfg.KV_H != kv_num_heads) return;
    if (cfg.KV_H <= 0 || (cfg.Q_H % cfg.KV_H) != 0 || cfg.Bk <= 0 || cfg.D_h <= 0 || cfg.D_v <= 0) return;
    if (key_cache->shape[3] != cfg.D_h || value_cache->shape[0] != cfg.num_blocks || value_cache->shape[1] != cfg.KV_H || value_cache->shape[2] != cfg.Bk) return;
    if (block_tables->shape[0] != cfg.B || context_lens->shape[0] != cfg.B) return;

    cfg.grp = cfg.Q_H / cfg.KV_H;
    cfg.D_h_pad = (cfg.D_h + 15) & ~15;
    cfg.D_v_pad = (cfg.D_v + 15) & ~15;
    cfg.Bk_pad = (cfg.Bk + 15) & ~15;
    cfg.Bq = 16;
    cfg.max_blks_seq = block_tables->shape[1];
    cfg.max_blks_pad = (cfg.max_blks_seq + 15) & ~15;
    cfg.num_qt = (cfg.S_q + cfg.Bq - 1) / cfg.Bq;
    cfg.max_rows_pad = ((cfg.grp * std::min(cfg.S_q, cfg.Bq)) + 15) & ~15;
    cfg.eff_tc = crt_p20_resolve_tc(tc_mode, (int)Q->dtype);
    cfg.eff_top_k = (top_k_blocks > 0) ? top_k_blocks : st_tel.default_top_k.load(std::memory_order_relaxed);
    cfg.eff_init = (init_blocks >= 0) ? init_blocks : 1;
    int pol_win = st_tel.default_window_tokens.load(std::memory_order_relaxed);
    cfg.eff_win = (local_window_tokens >= 0) ? local_window_tokens : (pol_win > 0 ? pol_win : 0);
    cfg.is_causal = is_causal;
    cfg.gate_mode = gate_mode;
    cfg.scale = (scale == 0.0f) ? (1.0f / sqrtf((float)cfg.D_h)) : scale;
    cfg.softcap = softcap;
    cfg.cmp_weight = cmp_weight;
    cfg.has_ksum = (key_summary && key_summary->data && key_summary->size >= (size_t)cfg.num_blocks * (size_t)cfg.KV_H * (size_t)cfg.D_h) ? 1 : 0;
    cfg.has_vsum = (value_summary && value_summary->data && value_summary->size >= (size_t)cfg.num_blocks * (size_t)cfg.KV_H * (size_t)cfg.D_v) ? 1 : 0;
    cfg.has_gate = (attn_gate && attn_gate->data && gate_mode != NSA_GATE_NONE && attn_gate->size >= Y->size) ? 1 : 0;
    cfg.gate_rank = cfg.has_gate ? attn_gate->ndim : cfg.rank;
    cfg.has_bg = (branch_gates && branch_gates->data && branch_gates->size >= (size_t)cfg.B * (size_t)cfg.Q_H * (size_t)cfg.S_q * 3U) ? 1 : 0;
    cfg.mode_3br = (cfg.has_bg || cmp_weight > 0.0f) ? 1 : 0;
    cfg.dt_q = (int)Q->dtype;
    cfg.dt_kc = (int)key_cache->dtype;
    cfg.dt_vc = (int)value_cache->dtype;
    cfg.dt_bt = (int)block_tables->dtype;
    cfg.dt_cl = (int)context_lens->dtype;
    cfg.dt_ksum = cfg.has_ksum ? (int)key_summary->dtype : 0;
    cfg.dt_vsum = cfg.has_vsum ? (int)value_summary->dtype : 0;
    cfg.dt_gate = cfg.has_gate ? (int)attn_gate->dtype : 0;
    cfg.dt_bg = cfg.has_bg ? (int)branch_gates->dtype : 0;
    cfg.dt_y = (int)Y->dtype;

    std::vector<int> host_cl((size_t)cfg.B, 0);
    for (int b = 0; b < cfg.B; ++b) {
        host_cl[(size_t)b] = std::max(0, (int)crt_p20_rd_i64(context_lens->data, cfg.dt_cl, (size_t)b));
    }

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dq = crt_upload_input(0, Q);
    const void* dkc = crt_upload_input(1, key_cache);
    const void* dvc = crt_upload_input(2, value_cache);
    const void* dbt = crt_upload_input(3, block_tables);
    const void* dcl = crt_upload_input(4, context_lens);
    const void* dksum = cfg.has_ksum ? crt_upload_input(5, key_summary) : nullptr;
    const void* dvsum = cfg.has_vsum ? crt_upload_input(6, value_summary) : nullptr;
    const void* dgate = cfg.has_gate ? crt_upload_input(7, attn_gate) : nullptr;
    const void* dbg = cfg.has_bg ? crt_upload_input(8, branch_gates) : nullptr;
    void* dy = crt_prepare_output(9, Y);
    if (!dq || !dkc || !dvc || !dbt || !dcl || !dy) return;

    size_t jobs = (size_t)cfg.B * (size_t)cfg.KV_H * (size_t)cfg.num_qt;
    size_t eb_kc = crt_dtype_bytes(key_cache->dtype);
    size_t eb_vc = crt_dtype_bytes(value_cache->dtype);
    size_t eb_ks = cfg.has_ksum ? crt_dtype_bytes(key_summary->dtype) : eb_kc;
    size_t eb_vs = cfg.has_vsum ? crt_dtype_bytes(value_summary->dtype) : eb_vc;

    uint64_t cand_blks_acc = 0, sel_blks_acc = 0, mma_tiles_acc = 0;
    uint64_t dense_bytes_acc = 0, actual_bytes_acc = 0;
    int tiles_m = cfg.max_rows_pad >> 4;
    int tiles_dh = cfg.D_h_pad >> 4;
    int tiles_dv = cfg.D_v_pad >> 4;
    int tiles_bk = cfg.Bk_pad >> 4;

    for (int b = 0; b < cfg.B; ++b) {
        int cl = host_cl[(size_t)b];
        if (cl <= 0) continue;
        for (int qt = 0; qt < cfg.num_qt; ++qt) {
            int q0 = qt * cfg.Bq;
            int br = std::min(cfg.Bq, cfg.S_q - q0);
            int q_abs0 = (cl >= cfg.S_q) ? (cl - cfg.S_q + q0) : q0;
            int q_abs_last = (cl >= cfg.S_q) ? (cl - cfg.S_q + q0 + br - 1) : (q0 + br - 1);
            int lim_max = cfg.is_causal ? std::min(cl, q_abs_last + 1) : cl;
            int n_act = std::min(cfg.max_blks_seq, (lim_max + cfg.Bk - 1) / cfg.Bk);
            int n_sel_est = crt_p20_count_active_blks(n_act, cfg.eff_init, cfg.eff_top_k, cfg.eff_win, q_abs0, cfg.Bk, cfg.mode_3br);
            int n_act_tiles = ((n_act + 15) & ~15) >> 4;
            cand_blks_acc += (uint64_t)cfg.KV_H * (uint64_t)n_act;
            sel_blks_acc += (uint64_t)cfg.KV_H * (uint64_t)n_sel_est;
            uint64_t mma_qt = (uint64_t)tiles_m * (uint64_t)n_act_tiles * (uint64_t)tiles_dh;
            if (cfg.mode_3br) mma_qt += (uint64_t)tiles_m * (uint64_t)tiles_dv * (uint64_t)n_act_tiles;
            mma_qt += (uint64_t)n_sel_est * (uint64_t)tiles_m * (uint64_t)tiles_bk * (uint64_t)(tiles_dh + tiles_dv);
            mma_tiles_acc += (uint64_t)cfg.KV_H * mma_qt;
            dense_bytes_acc += (uint64_t)cfg.KV_H * (uint64_t)lim_max * (uint64_t)(cfg.D_h * eb_kc + cfg.D_v * eb_vc);

            int full_pages = lim_max / cfg.Bk;
            int tail_toks = lim_max - full_pages * cfg.Bk;
            uint64_t sum_k_b = cfg.has_ksum
                ? ((uint64_t)full_pages * (uint64_t)cfg.D_h * eb_ks + (uint64_t)tail_toks * (uint64_t)cfg.D_h * eb_kc)
                : ((uint64_t)lim_max * (uint64_t)cfg.D_h * eb_kc);
            uint64_t sum_v_b = cfg.mode_3br
                ? (cfg.has_vsum
                    ? ((uint64_t)full_pages * (uint64_t)cfg.D_v * eb_vs + (uint64_t)tail_toks * (uint64_t)cfg.D_v * eb_vc)
                    : ((uint64_t)lim_max * (uint64_t)cfg.D_v * eb_vc))
                : 0ULL;
            uint64_t sel_toks = (uint64_t)std::min(lim_max, n_sel_est * cfg.Bk);
            uint64_t sel_kv_b = sel_toks * (uint64_t)(cfg.D_h * eb_kc + cfg.D_v * eb_vc);
            actual_bytes_acc += (uint64_t)cfg.KV_H * (sum_k_b + sum_v_b + sel_kv_b);
        }
    }
    uint64_t saved_bytes = (dense_bytes_acc > actual_bytes_acc) ? (dense_bytes_acc - actual_bytes_acc) : 0ULL;

#if defined(__CUDACC__)
    size_t ws_stride_f = (size_t)cfg.max_rows_pad * ((size_t)cfg.D_h_pad + 3U * (size_t)cfg.D_v_pad + (size_t)cfg.max_blks_pad + (size_t)cfg.Bk_pad + 4U) +
                         (size_t)cfg.max_blks_pad * (1U + (size_t)cfg.D_h_pad + (size_t)cfg.D_v_pad) +
                         (size_t)cfg.Bk_pad * (size_t)(cfg.D_h_pad + cfg.D_v_pad);
    size_t ibuf_stride_i = (size_t)cfg.max_blks_seq * 2U;
    float* d_ws_all = (float*)crt_acquire_scratch(10, jobs * ws_stride_f * sizeof(float));
    int* d_ibuf_all = (int*)crt_acquire_scratch(11, jobs * ibuf_stride_i * sizeof(int));
    if (!d_ws_all || !d_ibuf_all) return;
    (void)cudaGetLastError();
    crt_p20_paged_nsa_tc_kernel<<<(unsigned int)jobs, 128, 0, crt_p20_stream(ws)>>>(
        jobs, cfg, dq, dkc, dvc, dbt, dcl, dksum, dvsum, dgate, dbg,
        d_ws_all, ws_stride_f, d_ibuf_all, ibuf_stride_i, dy
    );
    if (cudaGetLastError() != cudaSuccess) return;
#else
    bool enable_mt = (jobs >= 2U && cand_blks_acc >= 32ULL);
    crt_p20_parallel_for(jobs, enable_mt, [&](size_t s, size_t e) {
        int max_rows = cfg.grp * std::min(cfg.S_q, cfg.Bq);
        std::vector<float> buf(
            (size_t)max_rows * ((size_t)cfg.D_h_pad + 3U * (size_t)cfg.D_v_pad + (size_t)cfg.max_blks_seq + 4U) +
            (size_t)cfg.max_blks_seq * (1U + (size_t)cfg.D_h_pad + (size_t)cfg.D_v_pad) +
            (size_t)cfg.Bk * (size_t)(cfg.D_h_pad + cfg.D_v_pad + 1U),
            0.0f
        );
        std::vector<int> ibuf((size_t)cfg.max_blks_seq * 2U, 0);
        float* Q_grp = buf.data();
        float* O_slc = Q_grp + (size_t)max_rows * (size_t)cfg.D_h_pad;
        float* O_cmp = O_slc + (size_t)max_rows * (size_t)cfg.D_v_pad;
        float* O_win = O_cmp + (size_t)max_rows * (size_t)cfg.D_v_pad;
        float* P_cmp = O_win + (size_t)max_rows * (size_t)cfg.D_v_pad;
        float* imp = P_cmp + (size_t)max_rows * (size_t)cfg.max_blks_seq;
        float* kc_loc = imp + (size_t)cfg.max_blks_seq;
        float* vc_loc = kc_loc + (size_t)cfg.max_blks_seq * (size_t)cfg.D_h_pad;
        float* K_blk = vc_loc + (size_t)cfg.max_blks_seq * (size_t)cfg.D_v_pad;
        float* V_blk = K_blk + (size_t)cfg.Bk * (size_t)cfg.D_h_pad;
        float* scs = V_blk + (size_t)cfg.Bk * (size_t)cfg.D_v_pad;
        float* ms = scs + cfg.Bk;
        float* ls = ms + max_rows;
        float* mw = ls + max_rows;
        float* lw = mw + max_rows;
        int* sel_idx = ibuf.data();
        int* mask_blk = sel_idx + cfg.max_blks_seq;

        for (size_t job = s; job < e; ++job) {
            int qt = (int)(job % (size_t)cfg.num_qt);
            size_t bkh = job / (size_t)cfg.num_qt;
            int b = (int)(bkh / (size_t)cfg.KV_H), kvh = (int)(bkh % (size_t)cfg.KV_H);
            int q0 = qt * cfg.Bq;
            int br = std::min(cfg.Bq, cfg.S_q - q0);
            int ctx_len = (int)crt_p20_rd_i64(dcl, cfg.dt_cl, (size_t)b);
            if (ctx_len <= 0) {
                for (int j = 0; j < cfg.grp; ++j) {
                    for (int r = 0; r < br; ++r) {
                        size_t yo = crt_p20_qo_off(cfg.rank, b, kvh * cfg.grp + j, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_v);
                        for (int d = 0; d < cfg.D_v; ++d) crt_p20_wr_f32(dy, cfg.dt_y, yo + (size_t)d, 0.0f);
                    }
                }
                continue;
            }
            int q_abs0 = (ctx_len >= cfg.S_q) ? (ctx_len - cfg.S_q + q0) : q0;
            int q_abs_last = (ctx_len >= cfg.S_q) ? (ctx_len - cfg.S_q + q0 + br - 1) : (q0 + br - 1);
            int lim_max = cfg.is_causal ? std::min(ctx_len, q_abs_last + 1) : ctx_len;
            int n_act = std::min(cfg.max_blks_seq, (lim_max + cfg.Bk - 1) / cfg.Bk);
            int rows = cfg.grp * br;

            for (int j = 0; j < cfg.grp; ++j) {
                int qh = kvh * cfg.grp + j;
                for (int r = 0; r < br; ++r) {
                    size_t qo = crt_p20_qo_off(cfg.rank, b, qh, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_h);
                    crt_p20_load_quant_vec(dq, cfg.dt_q, qo, Q_grp + (size_t)(j * br + r) * (size_t)cfg.D_h_pad, cfg.D_h, cfg.D_h_pad, cfg.eff_tc);
                }
            }

            for (int lb = 0; lb < n_act; ++lb) {
                int pblk = (int)crt_p20_rd_i64(dbt, cfg.dt_bt, (size_t)b * (size_t)cfg.max_blks_seq + (size_t)lb);
                float* kcd = kc_loc + (size_t)lb * (size_t)cfg.D_h_pad;
                float* vcd = vc_loc + (size_t)lb * (size_t)cfg.D_v_pad;
                if (pblk < 0 || pblk >= cfg.num_blocks) {
                    memset(kcd, 0, (size_t)cfg.D_h_pad * sizeof(float));
                    if (cfg.mode_3br) memset(vcd, 0, (size_t)cfg.D_v_pad * sizeof(float));
                    continue;
                }
                int tcnt = std::min(cfg.Bk, lim_max - lb * cfg.Bk);
                if (cfg.has_ksum && dksum && tcnt == cfg.Bk) {
                    size_t ks_off = ((size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.D_h;
                    crt_p20_load_quant_vec(dksum, cfg.dt_ksum, ks_off, kcd, cfg.D_h, cfg.D_h_pad, cfg.eff_tc);
                } else {
                    size_t kb = (((size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.Bk) * (size_t)cfg.D_h;
                    float inv_n = 1.0f / (float)std::max(1, tcnt);
                    memset(kcd, 0, (size_t)cfg.D_h_pad * sizeof(float));
                    for (int bo = 0; bo < tcnt; ++bo) {
                        for (int d = 0; d < cfg.D_h; ++d) kcd[d] += crt_p20_rd_f32(dkc, cfg.dt_kc, kb + (size_t)bo * (size_t)cfg.D_h + (size_t)d);
                    }
                    for (int d = 0; d < cfg.D_h; ++d) kcd[d] = crt_p20_quant_tc(kcd[d] * inv_n, cfg.eff_tc);
                }
                if (cfg.mode_3br) {
                    if (cfg.has_vsum && dvsum && tcnt == cfg.Bk) {
                        size_t vs_off = ((size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.D_v;
                        crt_p20_load_quant_vec(dvsum, cfg.dt_vsum, vs_off, vcd, cfg.D_v, cfg.D_v_pad, cfg.eff_tc);
                    } else {
                        size_t vb = (((size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.Bk) * (size_t)cfg.D_v;
                        float inv_n = 1.0f / (float)std::max(1, tcnt);
                        memset(vcd, 0, (size_t)cfg.D_v_pad * sizeof(float));
                        for (int bo = 0; bo < tcnt; ++bo) {
                            for (int d = 0; d < cfg.D_v; ++d) vcd[d] += crt_p20_rd_f32(dvc, cfg.dt_vc, vb + (size_t)bo * (size_t)cfg.D_v + (size_t)d);
                        }
                        for (int d = 0; d < cfg.D_v; ++d) vcd[d] = crt_p20_quant_tc(vcd[d] * inv_n, cfg.eff_tc);
                    }
                }
            }

            memset(imp, 0, (size_t)n_act * sizeof(float));
            if (cfg.mode_3br) memset(O_cmp, 0, (size_t)rows * (size_t)cfg.D_v_pad * sizeof(float));
            for (int r_i = 0; r_i < rows; ++r_i) {
                int r = r_i % br;
                int q_abs = (ctx_len >= cfg.S_q) ? (ctx_len - cfg.S_q + q0 + r) : (q0 + r);
                int lim_q = cfg.is_causal ? std::min(ctx_len, q_abs + 1) : ctx_len;
                int nb_q = std::min(n_act, (lim_q + cfg.Bk - 1) / cfg.Bk);
                float* pr = P_cmp + (size_t)r_i * (size_t)cfg.max_blks_seq;
                const float* qr = Q_grp + (size_t)r_i * (size_t)cfg.D_h_pad;
                float mc = -INFINITY;
                for (int lb = 0; lb < nb_q; ++lb) {
                    const float* kcd = kc_loc + (size_t)lb * (size_t)cfg.D_h_pad;
                    float dot = 0.0f;
                    for (int d = 0; d < cfg.D_h; ++d) dot += qr[d] * kcd[d];
                    float sc = dot * cfg.scale;
                    if (cfg.softcap > 0.0f) sc = cfg.softcap * tanhf(sc / cfg.softcap);
                    pr[lb] = sc;
                    if (sc > mc) mc = sc;
                }
                float lc = 0.0f;
                for (int lb = 0; lb < nb_q; ++lb) { pr[lb] = expf(pr[lb] - mc); lc += pr[lb]; }
                float inv_lc = (lc > 0.0f) ? (1.0f / lc) : 0.0f;
                for (int lb = 0; lb < nb_q; ++lb) {
                    float p = pr[lb] * inv_lc;
                    imp[lb] += p;
                    if (cfg.mode_3br) {
                        float pq = crt_p20_quant_tc(p, cfg.eff_tc);
                        const float* vcd = vc_loc + (size_t)lb * (size_t)cfg.D_v_pad;
                        float* oc = O_cmp + (size_t)r_i * (size_t)cfg.D_v_pad;
                        for (int d = 0; d < cfg.D_v; ++d) oc[d] += pq * vcd[d];
                    }
                }
            }

            memset(mask_blk, 0, (size_t)n_act * sizeof(int));
            int win_first = (cfg.eff_win > 0) ? (std::max(0, q_abs0 - cfg.eff_win + 1) / cfg.Bk) : n_act;
            for (int lb = 0; lb < n_act && lb < cfg.eff_init; ++lb) mask_blk[lb] |= 1;
            if (cfg.eff_win > 0) for (int lb = win_first; lb < n_act; ++lb) mask_blk[lb] |= 2;
            for (int ks = 0; ks < cfg.eff_top_k; ++ks) {
                int best = -1;
                float best_v = -1.0f;
                for (int lb = 0; lb < n_act; ++lb) {
                    if (cfg.mode_3br ? (mask_blk[lb] & 1) : (mask_blk[lb] != 0)) continue;
                    if (imp[lb] > best_v) { best_v = imp[lb]; best = lb; }
                }
                if (best < 0) break;
                mask_blk[best] |= 1;
            }
            int n_sel = 0;
            for (int lb = 0; lb < n_act; ++lb) if (mask_blk[lb] != 0) sel_idx[n_sel++] = lb;

            for (int r_i = 0; r_i < rows; ++r_i) { ms[r_i] = -INFINITY; ls[r_i] = 0.0f; mw[r_i] = -INFINITY; lw[r_i] = 0.0f; }
            memset(O_slc, 0, (size_t)rows * (size_t)cfg.D_v_pad * sizeof(float));
            if (cfg.mode_3br) memset(O_win, 0, (size_t)rows * (size_t)cfg.D_v_pad * sizeof(float));

            for (int si = 0; si < n_sel; ++si) {
                int lb = sel_idx[si];
                int pblk = (int)crt_p20_rd_i64(dbt, cfg.dt_bt, (size_t)b * (size_t)cfg.max_blks_seq + (size_t)lb);
                if (pblk < 0 || pblk >= cfg.num_blocks) continue;
                int s0 = lb * cfg.Bk;
                int tcnt = std::min(cfg.Bk, lim_max - s0);
                int in_slc = cfg.mode_3br ? ((mask_blk[lb] & 1) != 0) : 1;
                int in_win = cfg.mode_3br ? ((mask_blk[lb] & 2) != 0) : 0;
                size_t kb = (((size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.Bk) * (size_t)cfg.D_h;
                size_t vb = (((size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.Bk) * (size_t)cfg.D_v;

                for (int bo = 0; bo < tcnt; ++bo) {
                    crt_p20_load_quant_vec(dkc, cfg.dt_kc, kb + (size_t)bo * (size_t)cfg.D_h, K_blk + (size_t)bo * (size_t)cfg.D_h_pad, cfg.D_h, cfg.D_h_pad, cfg.eff_tc);
                    crt_p20_load_quant_vec(dvc, cfg.dt_vc, vb + (size_t)bo * (size_t)cfg.D_v, V_blk + (size_t)bo * (size_t)cfg.D_v_pad, cfg.D_v, cfg.D_v_pad, cfg.eff_tc);
                }

                for (int r_i = 0; r_i < rows; ++r_i) {
                    int r = r_i % br;
                    int q_abs = (ctx_len >= cfg.S_q) ? (ctx_len - cfg.S_q + q0 + r) : (q0 + r);
                    int lim_q = cfg.is_causal ? std::min(ctx_len, q_abs + 1) : ctx_len;
                    const float* qr = Q_grp + (size_t)r_i * (size_t)cfg.D_h_pad;
                    for (int bo = 0; bo < tcnt; ++bo) {
                        if (s0 + bo >= lim_q) { scs[bo] = -INFINITY; continue; }
                        const float* kr = K_blk + (size_t)bo * (size_t)cfg.D_h_pad;
                        float dot = 0.0f;
                        for (int d = 0; d < cfg.D_h; ++d) dot += qr[d] * kr[d];
                        float sc = dot * cfg.scale;
                        if (cfg.softcap > 0.0f) sc = cfg.softcap * tanhf(sc / cfg.softcap);
                        scs[bo] = sc;
                    }
                    if (in_slc) {
                        crt_p20_online_upd_row(scs, V_blk, s0, tcnt, 0, cfg.D_v, cfg.D_v_pad, cfg.eff_tc, &ms[r_i], &ls[r_i], O_slc + (size_t)r_i * (size_t)cfg.D_v_pad);
                    }
                    if (in_win) {
                        int w_min = (cfg.eff_win > 0) ? std::max(0, q_abs - cfg.eff_win + 1) : 0;
                        crt_p20_online_upd_row(scs, V_blk, s0, tcnt, w_min, cfg.D_v, cfg.D_v_pad, cfg.eff_tc, &mw[r_i], &lw[r_i], O_win + (size_t)r_i * (size_t)cfg.D_v_pad);
                    }
                }
            }

            for (int j = 0; j < cfg.grp; ++j) {
                int qh = kvh * cfg.grp + j;
                for (int r = 0; r < br; ++r) {
                    int r_i = j * br + r;
                    float inv_ls = (ls[r_i] > 0.0f) ? (1.0f / ls[r_i]) : 0.0f;
                    const float* os = O_slc + (size_t)r_i * (size_t)cfg.D_v_pad;
                    size_t yo = crt_p20_qo_off(cfg.rank, b, qh, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_v);
                    size_t go = cfg.has_gate ? crt_p20_qo_off(cfg.gate_rank, b, qh, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_v) : 0U;
                    float gc = 0.0f, gs = 1.0f, gw = 0.0f;
                    if (cfg.mode_3br) {
                        if (cfg.has_bg && dbg) {
                            size_t bgo = (((size_t)b * (size_t)cfg.S_q + (size_t)(q0 + r)) * (size_t)cfg.Q_H + (size_t)qh) * 3U;
                            gc = crt_p20_sig(crt_p20_rd_f32(dbg, cfg.dt_bg, bgo));
                            gs = crt_p20_sig(crt_p20_rd_f32(dbg, cfg.dt_bg, bgo + 1U));
                            gw = (cfg.eff_win > 0) ? crt_p20_sig(crt_p20_rd_f32(dbg, cfg.dt_bg, bgo + 2U)) : 0.0f;
                        } else {
                            float hw = (cfg.eff_win > 0) ? 1.0f : 0.0f;
                            float inv_w = 1.0f / (1.0f + cfg.cmp_weight + hw);
                            gc = cfg.cmp_weight * inv_w; gs = inv_w; gw = hw * inv_w;
                        }
                    }
                    float inv_lw = (cfg.mode_3br && lw[r_i] > 0.0f) ? (1.0f / lw[r_i]) : 0.0f;
                    const float* oc = O_cmp + (size_t)r_i * (size_t)cfg.D_v_pad;
                    const float* ow = O_win + (size_t)r_i * (size_t)cfg.D_v_pad;
                    for (int d = 0; d < cfg.D_v; ++d) {
                        float val = cfg.mode_3br ? (gc * oc[d] + gs * (os[d] * inv_ls) + gw * (ow[d] * inv_lw)) : (os[d] * inv_ls);
                        if (cfg.has_gate && dgate) val *= crt_p20_gate_act(crt_p20_rd_f32(dgate, cfg.dt_gate, go + (size_t)d), cfg.gate_mode);
                        crt_p20_wr_f32(dy, cfg.dt_y, yo + (size_t)d, val);
                    }
                }
            }
        }
    });
#endif

    crt_download_output(Y, dy);
    st_tel.paged_decode_calls.fetch_add(1, std::memory_order_relaxed);
    if (cfg.eff_tc == NSA_TC_MODE_FP16_TC) st_tel.fp16_tc_calls.fetch_add(1, std::memory_order_relaxed);
    else if (cfg.eff_tc == NSA_TC_MODE_BF16_TC) st_tel.bf16_tc_calls.fetch_add(1, std::memory_order_relaxed);
    else st_tel.fp32_calls.fetch_add(1, std::memory_order_relaxed);
    st_tel.total_candidate_blocks.fetch_add(cand_blks_acc, std::memory_order_relaxed);
    st_tel.selected_active_blocks.fetch_add(sel_blks_acc, std::memory_order_relaxed);
    if (cand_blks_acc > sel_blks_acc) st_tel.skipped_kv_blocks.fetch_add(cand_blks_acc - sel_blks_acc, std::memory_order_relaxed);
    if (cfg.eff_tc != NSA_TC_MODE_FP32) st_tel.mma_16x16x16_tiles.fetch_add(mma_tiles_acc, std::memory_order_relaxed);
    st_tel.kv_bytes_actual_read.fetch_add(actual_bytes_acc, std::memory_order_relaxed);
    st_tel.kv_bytes_dense_baseline.fetch_add(dense_bytes_acc, std::memory_order_relaxed);
    st_tel.kv_bytes_saved.fetch_add(saved_bytes, std::memory_order_relaxed);
    st_tel.last_block_size.store(cfg.Bk, std::memory_order_relaxed);
    st_tel.last_top_k_blocks.store(cfg.eff_top_k, std::memory_order_relaxed);
    st_tel.last_window_tokens.store(cfg.eff_win, std::memory_order_relaxed);
    st_tel.last_effective_tc_mode.store(cfg.eff_tc, std::memory_order_relaxed);
}

}
