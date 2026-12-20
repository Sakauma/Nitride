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

static cudaStream_t crt_p21_stream(CrtWorkspace& ws) {
    if (!ws.stream_ready) {
        if (cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking) == cudaSuccess) {
            ws.stream_ready = true;
        }
    }
    return ws.stream;
}

__device__ __forceinline__ void crt_p21_cp_async16(void* smem_ptr, const void* gmem_ptr, bool pred) {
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

__device__ __forceinline__ void crt_p21_cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void crt_p21_cp_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}
#endif

namespace {

struct CrtNsaInt4Telemetry {
    std::atomic<uint64_t> int4_paged_decode_calls{0};
    std::atomic<uint64_t> hadamard_rotations{0};
    std::atomic<uint64_t> int4_kv_bytes_actual_read{0};
    std::atomic<uint64_t> fp16_nsa_kv_bytes_equiv{0};
    std::atomic<uint64_t> dense_fp16_kv_bytes_baseline{0};
    std::atomic<uint64_t> pool_resident_int4_bytes{0};
    std::atomic<uint64_t> pool_resident_fp16_bytes{0};
    std::atomic<uint64_t> int4_unpacked_vectors{0};
    std::atomic<int> last_use_hadamard{0};
    std::atomic<int> last_key_group_size{0};
    std::atomic<int> last_hadamard_block_dim{0};
    std::atomic<int> last_effective_tc_mode{0};
};

CrtNsaInt4Telemetry& crt_nsa_int4_tel() {
    static CrtNsaInt4Telemetry st;
    return st;
}

template <typename Fn>
void crt_p21_parallel_for(size_t count, bool enable_mt, Fn&& fn) {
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

struct CrtNsaInt4Cfg {
    int rank;
    int B;
    int Q_H;
    int KV_H;
    int grp;
    int S_q;
    int D_h;
    int D_v;
    int pk_d;
    int pv_d;
    int n_kg;
    int n_vg;
    int g_kd;
    int g_vd;
    int had_k;
    int had_v;
    int D_h_pad;
    int D_v_pad;
    int Bk;
    int Bk_pad;
    int Bq;
    int num_blocks;
    int max_blks_seq;
    int max_blks_pad;
    int num_qt;
    int max_rows_pad;
    int eff_tc;
    int eff_top_k;
    int eff_init;
    int eff_win;
    int is_causal;
    int gate_mode;
    int mode_3br;
    int has_ksum;
    int has_vsum;
    int has_gate;
    int gate_rank;
    int has_bg;
    int dt_q;
    int dt_ks;
    int dt_vs;
    int dt_bt;
    int dt_cl;
    int dt_ksum;
    int dt_vsum;
    int dt_gate;
    int dt_bg;
    int dt_y;
    float scale;
    float softcap;
    float cmp_weight;
};

}

CRT_HOST_DEVICE static inline int crt_p21_pow2_div(int d) {
    int p = 1;
    while ((p << 1) <= d && (d % (p << 1)) == 0) p <<= 1;
    return p;
}

CRT_HOST_DEVICE static inline void crt_p21_fwht_f32(float* x, int dim, int blk) {
    if (blk <= 1 || (blk & (blk - 1)) != 0 || (dim % blk) != 0) return;
    float inv = 1.0f / sqrtf((float)blk);
    for (int off = 0; off < dim; off += blk) {
        float* v = x + off;
        for (int len = 1; len < blk; len <<= 1) {
            int step = len << 1;
            for (int i = 0; i < blk; i += step) {
                for (int j = 0; j < len; ++j) {
                    float a = v[i + j], b = v[i + j + len];
                    v[i + j] = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < blk; ++i) v[i] *= inv;
    }
}

CRT_HOST_DEVICE static inline int8_t crt_p21_unpk_i4(const uint8_t* p, int d) {
    uint8_t b = p[d >> 1];
    uint8_t nib = (d & 1) ? ((b >> 4) & 0x0FU) : (b & 0x0FU);
    return (nib & 0x08U) ? (int8_t)(nib | 0xF0U) : (int8_t)nib;
}

CRT_HOST_DEVICE static inline float crt_p21_sig(float x) {
    if (isnan(x)) return NAN;
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

CRT_HOST_DEVICE static inline float crt_p21_gate_act(float x, int gate_mode) {
    if (gate_mode == NSA_GATE_SIGMOID) return crt_p21_sig(x);
    if (gate_mode == NSA_GATE_SWISH) {
        if (isnan(x)) return NAN;
        return (x < -80.0f) ? 0.0f : ((x > 80.0f) ? x : (x / (1.0f + expf(-x))));
    }
    return 1.0f;
}

CRT_HOST_DEVICE static inline float crt_p21_quant_tc(float x, int tc_mode) {
    if (tc_mode == NSA_TC_MODE_FP16_TC) return crt_f16_to_f32(crt_f32_to_f16(x));
    if (tc_mode == NSA_TC_MODE_BF16_TC) return crt_bf16_to_f32(crt_f32_to_bf16(x));
    return x;
}

CRT_HOST_DEVICE static inline float crt_p21_rd_f32(const void* data, int dt, size_t idx) {
    if (dt == DTYPE_FLOAT32) return static_cast<const float*>(data)[idx];
    if (dt == DTYPE_FLOAT16) return crt_f16_to_f32(static_cast<const uint16_t*>(data)[idx]);
    if (dt == DTYPE_BFLOAT16) return crt_bf16_to_f32(static_cast<const uint16_t*>(data)[idx]);
    return (float)crt_read_as_double(data, dt, idx);
}

CRT_HOST_DEVICE static inline void crt_p21_wr_f32(void* data, int dt, size_t idx, float val) {
    if (dt == DTYPE_FLOAT32) {
        static_cast<float*>(data)[idx] = val;
    } else if (dt == DTYPE_FLOAT16) {
        static_cast<uint16_t*>(data)[idx] = crt_f32_to_f16(val);
    } else if (dt == DTYPE_BFLOAT16) {
        static_cast<uint16_t*>(data)[idx] = crt_f32_to_bf16(val);
    } else {
        crt_write_from_double(data, dt, idx, (double)val);
    }
}

CRT_HOST_DEVICE static inline int64_t crt_p21_rd_i64(const void* data, int dt, size_t idx) {
    if (dt == DTYPE_INT32) return (int64_t)static_cast<const int32_t*>(data)[idx];
    if (dt == DTYPE_INT64) return static_cast<const int64_t*>(data)[idx];
    return crt_read_as_int64(data, dt, idx);
}

CRT_HOST_DEVICE static inline size_t crt_p21_qo_off(int rank, int b, int h, int s, int H, int S, int D) {
    return (rank == 4)
        ? ((((size_t)b * (size_t)H + (size_t)h) * (size_t)S + (size_t)s) * (size_t)D)
        : ((((size_t)b * (size_t)S + (size_t)s) * (size_t)H + (size_t)h) * (size_t)D);
}

CRT_HOST_DEVICE static inline void crt_p21_unpack_vec(
    const uint8_t* qrow, const void* sc_ptr, int sc_dt, size_t sc_base,
    int D, int D_pad, int g_dim, int n_grp, int tc_mode, float* dst
) {
    for (int g = 0; g < n_grp; ++g) {
        int d0 = g * g_dim;
        int d1 = (d0 + g_dim < D) ? (d0 + g_dim) : D;
        float sc = crt_p21_rd_f32(sc_ptr, sc_dt, sc_base + (size_t)g);
        for (int d = d0; d < d1; ++d) {
            dst[d] = crt_p21_quant_tc((float)crt_p21_unpk_i4(qrow, d) * sc, tc_mode);
        }
    }
    for (int d = D; d < D_pad; ++d) dst[d] = 0.0f;
}

static inline int crt_p21_count_active_blks(int n_act, int eff_init, int eff_top_k, int eff_win, int pos_min, int Bk, int mode_3br) {
    if (n_act <= 0) return 0;
    int win_first = (eff_win > 0) ? (std::max(0, pos_min - eff_win + 1) / Bk) : n_act;
    int init_c = std::min(n_act, std::max(0, eff_init));
    if (!mode_3br) {
        int base_u = 0;
        for (int lb = 0; lb < n_act; ++lb) {
            if (lb < init_c || (eff_win > 0 && lb >= win_first)) ++base_u;
        }
        return std::min(n_act, base_u + std::max(1, eff_top_k));
    }
    int slc_c = std::min(n_act, init_c + std::max(1, eff_top_k));
    int win_c = (eff_win > 0 && win_first < n_act) ? (n_act - win_first) : 0;
    return std::min(n_act, std::max(slc_c, win_c) + std::min(slc_c, std::max(0, n_act - win_c)));
}

CRT_HOST_DEVICE static inline void crt_p21_online_upd_row(
    const float* scs, const float* V_blk, int s0, int tcnt, int w_min,
    int D_v, int D_v_pad, int eff_tc, float* m_io, float* l_io, float* o_io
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
        if (s0 + bo < w_min || !isfinite(scs[bo])) continue;
        float p = expf(scs[bo] - mn);
        float pq = crt_p21_quant_tc(p, eff_tc);
        la += p;
        const float* vr = V_blk + (size_t)bo * (size_t)D_v_pad;
        for (int d = 0; d < D_v; ++d) o_io[d] += pq * vr[d];
    }
    *m_io = mn;
    *l_io = la;
}

#if defined(__CUDACC__)

struct CrtP21SharedTiles {
    alignas(16) uint16_t sm_a[256];
    alignas(16) uint16_t sm_b[256];
    alignas(16) float sm_c[4][256];
    alignas(16) uint8_t sm_i4[2048];
    alignas(16) float sm_vec[256];
};

__device__ static void crt_p21_smem_fwht(float* vec, int dim, int blk, int tid) {
    if (blk <= 1 || (blk & (blk - 1)) != 0 || (dim % blk) != 0) return;
    __syncthreads();
    int pairs = dim >> 1;
    for (int len = 1; len < blk; len <<= 1) {
        for (int p = tid; p < pairs; p += 128) {
            int blk_id = p / (blk >> 1);
            int in_p = p % (blk >> 1);
            int grp = in_p / len;
            int j = in_p % len;
            int idx0 = blk_id * blk + grp * (len << 1) + j;
            int idx1 = idx0 + len;
            float a = vec[idx0];
            float b = vec[idx1];
            vec[idx0] = a + b;
            vec[idx1] = a - b;
        }
        __syncthreads();
    }
    float inv = rsqrtf((float)blk);
    for (int d = tid; d < dim; d += 128) vec[d] *= inv;
    __syncthreads();
}

__device__ static void crt_p21_cta_gemm_tc(
    int tid,
    const float* A, int lda,
    const float* B_mat, int ldb,
    float* C, int ldc,
    int M_pad, int N_pad, int K_pad,
    bool b_transposed,
    int eff_tc,
    CrtP21SharedTiles& sh
) {
    int warp_id = tid >> 5;
    int total_tiles = (M_pad >> 4) * (N_pad >> 4);
    int n_tiles = N_pad >> 4;

    if (eff_tc == NSA_TC_MODE_FP32) {
        for (int idx = tid; idx < M_pad * N_pad; idx += 128) {
            int r = idx / N_pad;
            int c = idx % N_pad;
            float acc = 0.0f;
            for (int k = 0; k < K_pad; ++k) {
                float bv = b_transposed ? B_mat[c * ldb + k] : B_mat[k * ldb + c];
                acc += A[r * lda + k] * bv;
            }
            C[r * ldc + c] = acc;
        }
        __syncthreads();
        return;
    }

    for (int t_idx = 0; t_idx < total_tiles; ++t_idx) {
        int tm = (t_idx / n_tiles) << 4;
        int tn = (t_idx % n_tiles) << 4;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        if (eff_tc == NSA_TC_MODE_FP16_TC) {
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc_frag;
            nvcuda::wmma::fill_fragment(acc_frag, 0.0f);
            for (int tk = warp_id << 4; tk < K_pad; tk += 64) {
                for (int e = tid; e < 256; e += 128) {
                    int r = e >> 4, c = e & 15;
                    reinterpret_cast<half*>(sh.sm_a)[e] = __float2half(A[(tm + r) * lda + (tk + c)]);
                    float bv = b_transposed ? B_mat[(tn + c) * ldb + (tk + r)] : B_mat[(tk + r) * ldb + (tn + c)];
                    reinterpret_cast<half*>(sh.sm_b)[e] = __float2half(bv);
                }
                __syncthreads();
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> a_frag;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::row_major> b_frag;
                nvcuda::wmma::load_matrix_sync(a_frag, reinterpret_cast<const half*>(sh.sm_a), 16);
                nvcuda::wmma::load_matrix_sync(b_frag, reinterpret_cast<const half*>(sh.sm_b), 16);
                nvcuda::wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                __syncthreads();
            }
            nvcuda::wmma::store_matrix_sync(sh.sm_c[warp_id], acc_frag, 16, nvcuda::wmma::mem_row_major);
            __syncthreads();
            for (int e = tid; e < 256; e += 128) {
                int r = e >> 4, c = e & 15;
                C[(tm + r) * ldc + (tn + c)] = sh.sm_c[0][e] + sh.sm_c[1][e] + sh.sm_c[2][e] + sh.sm_c[3][e];
            }
            __syncthreads();
            continue;
        }
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        if (eff_tc == NSA_TC_MODE_BF16_TC) {
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc_frag;
            nvcuda::wmma::fill_fragment(acc_frag, 0.0f);
            for (int tk = warp_id << 4; tk < K_pad; tk += 64) {
                for (int e = tid; e < 256; e += 128) {
                    int r = e >> 4, c = e & 15;
                    reinterpret_cast<__nv_bfloat16*>(sh.sm_a)[e] = __float2bfloat16(A[(tm + r) * lda + (tk + c)]);
                    float bv = b_transposed ? B_mat[(tn + c) * ldb + (tk + r)] : B_mat[(tk + r) * ldb + (tn + c)];
                    reinterpret_cast<__nv_bfloat16*>(sh.sm_b)[e] = __float2bfloat16(bv);
                }
                __syncthreads();
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a_frag;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> b_frag;
                nvcuda::wmma::load_matrix_sync(a_frag, reinterpret_cast<const __nv_bfloat16*>(sh.sm_a), 16);
                nvcuda::wmma::load_matrix_sync(b_frag, reinterpret_cast<const __nv_bfloat16*>(sh.sm_b), 16);
                nvcuda::wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                __syncthreads();
            }
            nvcuda::wmma::store_matrix_sync(sh.sm_c[warp_id], acc_frag, 16, nvcuda::wmma::mem_row_major);
            __syncthreads();
            for (int e = tid; e < 256; e += 128) {
                int r = e >> 4, c = e & 15;
                C[(tm + r) * ldc + (tn + c)] = sh.sm_c[0][e] + sh.sm_c[1][e] + sh.sm_c[2][e] + sh.sm_c[3][e];
            }
            __syncthreads();
            continue;
        }
#endif
        for (int e = tid; e < 256; e += 128) {
            int r = e >> 4, c = e & 15;
            float acc = 0.0f;
            for (int k = 0; k < K_pad; ++k) {
                float av = crt_p21_quant_tc(A[(tm + r) * lda + k], eff_tc);
                float bv = b_transposed ? B_mat[(tn + c) * ldb + k] : B_mat[k * ldb + (tn + c)];
                acc += av * crt_p21_quant_tc(bv, eff_tc);
            }
            C[(tm + r) * ldc + (tn + c)] = acc;
        }
        __syncthreads();
    }
}

__global__ static void crt_p21_paged_nsa_int4_tc_kernel(
    size_t jobs,
    CrtNsaInt4Cfg cfg,
    const void* dq,
    const uint8_t* dkc_i4,
    const uint8_t* dvc_i4,
    const void* dks,
    const void* dvs,
    const void* dbt,
    const void* dcl,
    const void* dksum,
    const void* dvsum,
    const void* dgate,
    const void* dbg,
    float* ws_all,
    size_t ws_stride_f,
    int* ibuf_all,
    size_t ibuf_stride_i,
    void* dy
) {
    size_t job = (size_t)blockIdx.x;
    if (job >= jobs) return;
    int tid = (int)threadIdx.x;
    __shared__ CrtP21SharedTiles sh;

    int qt = (int)(job % (size_t)cfg.num_qt);
    size_t bkh = job / (size_t)cfg.num_qt;
    int b = (int)(bkh / (size_t)cfg.KV_H);
    int kvh = (int)(bkh % (size_t)cfg.KV_H);
    int q0 = qt * cfg.Bq;
    int br = min(cfg.Bq, cfg.S_q - q0);
    int ctx_len = (int)crt_p21_rd_i64(dcl, cfg.dt_cl, (size_t)b);
    if (ctx_len <= 0) {
        for (int idx = tid; idx < cfg.grp * br * cfg.D_v; idx += 128) {
            int r_i = idx / cfg.D_v, d = idx % cfg.D_v;
            int j = r_i / br, r = r_i % br;
            size_t yo = crt_p21_qo_off(cfg.rank, b, kvh * cfg.grp + j, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_v);
            crt_p21_wr_f32(dy, cfg.dt_y, yo + (size_t)d, 0.0f);
        }
        return;
    }

    int q_abs0 = (ctx_len >= cfg.S_q) ? (ctx_len - cfg.S_q + q0) : q0;
    int q_abs_last = q_abs0 + br - 1;
    int lim_max = cfg.is_causal ? min(ctx_len, q_abs_last + 1) : ctx_len;
    int n_act = min(cfg.max_blks_seq, (lim_max + cfg.Bk - 1) / cfg.Bk);
    int n_act_pad = (n_act + 15) & ~15;
    int rows = cfg.grp * br;
    int rows_pad = (rows + 15) & ~15;

    float* ws = ws_all + job * ws_stride_f;
    int* ibuf = ibuf_all + job * ibuf_stride_i;
    float* Q_grp = ws;
    float* O_slc = Q_grp + (size_t)cfg.max_rows_pad * (size_t)cfg.D_h_pad;
    float* O_cmp = O_slc + (size_t)cfg.max_rows_pad * (size_t)cfg.D_v_pad;
    float* O_win = O_cmp + (size_t)cfg.max_rows_pad * (size_t)cfg.D_v_pad;
    float* P_cmp = O_win + (size_t)cfg.max_rows_pad * (size_t)cfg.D_v_pad;
    float* S_blk = P_cmp + (size_t)cfg.max_rows_pad * (size_t)cfg.max_blks_pad;
    float* imp = S_blk + (size_t)cfg.max_rows_pad * (size_t)cfg.Bk_pad;
    float* kc_loc = imp + (size_t)cfg.max_blks_pad;
    float* vc_loc = kc_loc + (size_t)cfg.max_blks_pad * (size_t)cfg.D_h_pad;
    float* K_blk = vc_loc + (size_t)cfg.max_blks_pad * (size_t)cfg.D_v_pad;
    float* V_blk = K_blk + (size_t)cfg.Bk_pad * (size_t)cfg.D_h_pad;
    float* ms = V_blk + (size_t)cfg.Bk_pad * (size_t)cfg.D_v_pad;
    float* ls = ms + cfg.max_rows_pad;
    float* mw = ls + cfg.max_rows_pad;
    float* lw = mw + cfg.max_rows_pad;
    int* sel_idx = ibuf;
    int* mask_blk = sel_idx + cfg.max_blks_seq;

    for (int idx = tid; idx < rows_pad * cfg.D_h_pad; idx += 128) Q_grp[idx] = 0.0f;
    __syncthreads();

    for (int r_i = 0; r_i < rows; ++r_i) {
        int j = r_i / br, r = r_i % br;
        size_t qo = crt_p21_qo_off(cfg.rank, b, kvh * cfg.grp + j, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_h);
        for (int d = tid; d < cfg.D_h; d += 128) sh.sm_vec[d] = crt_p21_rd_f32(dq, cfg.dt_q, qo + (size_t)d);
        if (cfg.had_k > 1) crt_p21_smem_fwht(sh.sm_vec, cfg.D_h, cfg.had_k, tid);
        else __syncthreads();
        for (int d = tid; d < cfg.D_h; d += 128) {
            Q_grp[r_i * cfg.D_h_pad + d] = crt_p21_quant_tc(sh.sm_vec[d], cfg.eff_tc);
        }
        __syncthreads();
    }

    for (int idx = tid; idx < n_act_pad * cfg.D_h_pad; idx += 128) kc_loc[idx] = 0.0f;
    if (cfg.mode_3br) {
        for (int idx = tid; idx < n_act_pad * cfg.D_v_pad; idx += 128) vc_loc[idx] = 0.0f;
    }
    __syncthreads();

    for (int lb = tid; lb < n_act; lb += 128) {
        int pblk = (int)crt_p21_rd_i64(dbt, cfg.dt_bt, (size_t)b * (size_t)cfg.max_blks_seq + (size_t)lb);
        if (pblk < 0 || pblk >= cfg.num_blocks) continue;
        int tcnt = min(cfg.Bk, lim_max - lb * cfg.Bk);
        size_t ph_idx = (size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh;
        float* kcd = kc_loc + (size_t)lb * (size_t)cfg.D_h_pad;
        if (cfg.has_ksum && dksum && tcnt == cfg.Bk) {
            for (int d = 0; d < cfg.D_h; ++d) {
                kcd[d] = crt_p21_quant_tc(crt_p21_rd_f32(dksum, cfg.dt_ksum, ph_idx * (size_t)cfg.D_h + (size_t)d), cfg.eff_tc);
            }
        } else {
            float inv_n = 1.0f / (float)max(1, tcnt);
            for (int bo = 0; bo < tcnt; ++bo) {
                size_t sl = ph_idx * (size_t)cfg.Bk + (size_t)bo;
                const uint8_t* qrow = dkc_i4 + sl * (size_t)cfg.pk_d;
                for (int g = 0; g < cfg.n_kg; ++g) {
                    int d0 = g * cfg.g_kd, d1 = min(cfg.D_h, d0 + cfg.g_kd);
                    float sc = crt_p21_rd_f32(dks, cfg.dt_ks, sl * (size_t)cfg.n_kg + (size_t)g);
                    for (int d = d0; d < d1; ++d) kcd[d] += (float)crt_p21_unpk_i4(qrow, d) * sc;
                }
            }
            for (int d = 0; d < cfg.D_h; ++d) kcd[d] = crt_p21_quant_tc(kcd[d] * inv_n, cfg.eff_tc);
        }
        if (cfg.mode_3br) {
            float* vcd = vc_loc + (size_t)lb * (size_t)cfg.D_v_pad;
            if (cfg.has_vsum && dvsum && tcnt == cfg.Bk) {
                for (int d = 0; d < cfg.D_v; ++d) {
                    vcd[d] = crt_p21_quant_tc(crt_p21_rd_f32(dvsum, cfg.dt_vsum, ph_idx * (size_t)cfg.D_v + (size_t)d), cfg.eff_tc);
                }
            } else {
                float inv_n = 1.0f / (float)max(1, tcnt);
                for (int bo = 0; bo < tcnt; ++bo) {
                    size_t sl = ph_idx * (size_t)cfg.Bk + (size_t)bo;
                    const uint8_t* qrow = dvc_i4 + sl * (size_t)cfg.pv_d;
                    for (int g = 0; g < cfg.n_vg; ++g) {
                        int d0 = g * cfg.g_vd, d1 = min(cfg.D_v, d0 + cfg.g_vd);
                        float sc = crt_p21_rd_f32(dvs, cfg.dt_vs, sl * (size_t)cfg.n_vg + (size_t)g);
                        for (int d = d0; d < d1; ++d) vcd[d] += (float)crt_p21_unpk_i4(qrow, d) * sc;
                    }
                }
                for (int d = 0; d < cfg.D_v; ++d) vcd[d] = crt_p21_quant_tc(vcd[d] * inv_n, cfg.eff_tc);
            }
        }
    }
    __syncthreads();

    crt_p21_cta_gemm_tc(tid, Q_grp, cfg.D_h_pad, kc_loc, cfg.D_h_pad, P_cmp, cfg.max_blks_pad, rows_pad, n_act_pad, cfg.D_h_pad, true, cfg.eff_tc, sh);

    for (int lb = tid; lb < n_act_pad; lb += 128) imp[lb] = 0.0f;
    __syncthreads();

    for (int r_i = tid; r_i < rows_pad; r_i += 128) {
        float* pr = P_cmp + (size_t)r_i * (size_t)cfg.max_blks_pad;
        if (r_i >= rows) {
            for (int lb = 0; lb < n_act_pad; ++lb) pr[lb] = 0.0f;
            continue;
        }
        int q_abs = q_abs0 + (r_i % br);
        int lim_q = cfg.is_causal ? min(ctx_len, q_abs + 1) : ctx_len;
        int nb_q = min(n_act, (lim_q + cfg.Bk - 1) / cfg.Bk);
        float mc = -INFINITY;
        for (int lb = 0; lb < nb_q; ++lb) {
            float sc = pr[lb] * cfg.scale;
            if (cfg.softcap > 0.0f) sc = cfg.softcap * tanhf(sc / cfg.softcap);
            pr[lb] = sc;
            if (sc > mc) mc = sc;
        }
        float lc = 0.0f;
        for (int lb = 0; lb < nb_q; ++lb) {
            pr[lb] = expf(pr[lb] - mc);
            lc += pr[lb];
        }
        float inv_lc = (lc > 0.0f) ? (1.0f / lc) : 0.0f;
        for (int lb = 0; lb < nb_q; ++lb) {
            float p = pr[lb] * inv_lc;
            atomicAdd(&imp[lb], p);
            pr[lb] = crt_p21_quant_tc(p, cfg.eff_tc);
        }
        for (int lb = nb_q; lb < n_act_pad; ++lb) pr[lb] = 0.0f;
    }
    __syncthreads();

    if (cfg.mode_3br) {
        crt_p21_cta_gemm_tc(tid, P_cmp, cfg.max_blks_pad, vc_loc, cfg.D_v_pad, O_cmp, cfg.D_v_pad, rows_pad, cfg.D_v_pad, n_act_pad, false, cfg.eff_tc, sh);
    }

    __shared__ int s_nsel;
    if (tid == 0) {
        for (int lb = 0; lb < n_act; ++lb) mask_blk[lb] = 0;
        int win_first = (cfg.eff_win > 0) ? (max(0, q_abs0 - cfg.eff_win + 1) / cfg.Bk) : n_act;
        for (int lb = 0; lb < n_act && lb < cfg.eff_init; ++lb) mask_blk[lb] |= 1;
        if (cfg.eff_win > 0) {
            for (int lb = win_first; lb < n_act; ++lb) mask_blk[lb] |= 2;
        }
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
        s_nsel = ns;
    }
    for (int r_i = tid; r_i < rows_pad; r_i += 128) {
        ms[r_i] = -INFINITY; ls[r_i] = 0.0f; mw[r_i] = -INFINITY; lw[r_i] = 0.0f;
    }
    for (int idx = tid; idx < rows_pad * cfg.D_v_pad; idx += 128) {
        O_slc[idx] = 0.0f;
        if (cfg.mode_3br) O_win[idx] = 0.0f;
    }
    __syncthreads();

    int n_sel = s_nsel;
    for (int si = 0; si < n_sel; ++si) {
        int lb = sel_idx[si];
        int pblk = (int)crt_p21_rd_i64(dbt, cfg.dt_bt, (size_t)b * (size_t)cfg.max_blks_seq + (size_t)lb);
        if (pblk < 0 || pblk >= cfg.num_blocks) continue;
        int s0 = lb * cfg.Bk;
        int tcnt = min(cfg.Bk, lim_max - s0);
        int in_slc = cfg.mode_3br ? ((mask_blk[lb] & 1) != 0) : 1;
        int in_win = cfg.mode_3br ? ((mask_blk[lb] & 2) != 0) : 0;
        size_t ph_base = ((size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.Bk;

        for (int idx = tid; idx < cfg.Bk_pad * cfg.D_h_pad; idx += 128) K_blk[idx] = 0.0f;
        for (int idx = tid; idx < cfg.Bk_pad * cfg.D_v_pad; idx += 128) V_blk[idx] = 0.0f;
        __syncthreads();

        size_t page_k_bytes = (size_t)tcnt * (size_t)cfg.pk_d;
        if (page_k_bytes <= 2048U && (cfg.pk_d % 16) == 0 && ((uintptr_t)(dkc_i4 + ph_base * (size_t)cfg.pk_d) % 16U) == 0U) {
            size_t vec16 = page_k_bytes >> 4;
            const uint8_t* gptr = dkc_i4 + ph_base * (size_t)cfg.pk_d;
            for (size_t v16 = (size_t)tid; v16 < vec16; v16 += 128U) {
                crt_p21_cp_async16(sh.sm_i4 + (v16 << 4), gptr + (v16 << 4), true);
            }
            crt_p21_cp_commit();
            crt_p21_cp_wait_all();
            __syncthreads();
            for (int bo = tid; bo < tcnt; bo += 128) {
                crt_p21_unpack_vec(
                    sh.sm_i4 + (size_t)bo * (size_t)cfg.pk_d, dks, cfg.dt_ks, (ph_base + (size_t)bo) * (size_t)cfg.n_kg,
                    cfg.D_h, cfg.D_h_pad, cfg.g_kd, cfg.n_kg, cfg.eff_tc, K_blk + (size_t)bo * (size_t)cfg.D_h_pad
                );
            }
        } else {
            for (int bo = tid; bo < tcnt; bo += 128) {
                size_t sl = ph_base + (size_t)bo;
                crt_p21_unpack_vec(
                    dkc_i4 + sl * (size_t)cfg.pk_d, dks, cfg.dt_ks, sl * (size_t)cfg.n_kg,
                    cfg.D_h, cfg.D_h_pad, cfg.g_kd, cfg.n_kg, cfg.eff_tc, K_blk + (size_t)bo * (size_t)cfg.D_h_pad
                );
            }
        }
        __syncthreads();

        size_t page_v_bytes = (size_t)tcnt * (size_t)cfg.pv_d;
        if (page_v_bytes <= 2048U && (cfg.pv_d % 16) == 0 && ((uintptr_t)(dvc_i4 + ph_base * (size_t)cfg.pv_d) % 16U) == 0U) {
            size_t vec16 = page_v_bytes >> 4;
            const uint8_t* gptr = dvc_i4 + ph_base * (size_t)cfg.pv_d;
            for (size_t v16 = (size_t)tid; v16 < vec16; v16 += 128U) {
                crt_p21_cp_async16(sh.sm_i4 + (v16 << 4), gptr + (v16 << 4), true);
            }
            crt_p21_cp_commit();
            crt_p21_cp_wait_all();
            __syncthreads();
            for (int bo = tid; bo < tcnt; bo += 128) {
                crt_p21_unpack_vec(
                    sh.sm_i4 + (size_t)bo * (size_t)cfg.pv_d, dvs, cfg.dt_vs, (ph_base + (size_t)bo) * (size_t)cfg.n_vg,
                    cfg.D_v, cfg.D_v_pad, cfg.g_vd, cfg.n_vg, cfg.eff_tc, V_blk + (size_t)bo * (size_t)cfg.D_v_pad
                );
            }
        } else {
            for (int bo = tid; bo < tcnt; bo += 128) {
                size_t sl = ph_base + (size_t)bo;
                crt_p21_unpack_vec(
                    dvc_i4 + sl * (size_t)cfg.pv_d, dvs, cfg.dt_vs, sl * (size_t)cfg.n_vg,
                    cfg.D_v, cfg.D_v_pad, cfg.g_vd, cfg.n_vg, cfg.eff_tc, V_blk + (size_t)bo * (size_t)cfg.D_v_pad
                );
            }
        }
        __syncthreads();

        crt_p21_cta_gemm_tc(tid, Q_grp, cfg.D_h_pad, K_blk, cfg.D_h_pad, S_blk, cfg.Bk_pad, rows_pad, cfg.Bk_pad, cfg.D_h_pad, true, cfg.eff_tc, sh);

        for (int r_i = tid; r_i < rows; r_i += 128) {
            int q_abs = q_abs0 + (r_i % br);
            int lim_q = cfg.is_causal ? min(ctx_len, q_abs + 1) : ctx_len;
            float* sr = S_blk + (size_t)r_i * (size_t)cfg.Bk_pad;
            for (int bo = 0; bo < tcnt; ++bo) {
                if (s0 + bo >= lim_q) { sr[bo] = -INFINITY; continue; }
                float sc = sr[bo] * cfg.scale;
                if (cfg.softcap > 0.0f) sc = cfg.softcap * tanhf(sc / cfg.softcap);
                sr[bo] = sc;
            }
            if (in_slc) {
                crt_p21_online_upd_row(sr, V_blk, s0, tcnt, 0, cfg.D_v, cfg.D_v_pad, cfg.eff_tc, &ms[r_i], &ls[r_i], O_slc + (size_t)r_i * (size_t)cfg.D_v_pad);
            }
            if (in_win) {
                int w_min = (cfg.eff_win > 0) ? max(0, q_abs - cfg.eff_win + 1) : 0;
                crt_p21_online_upd_row(sr, V_blk, s0, tcnt, w_min, cfg.D_v, cfg.D_v_pad, cfg.eff_tc, &mw[r_i], &lw[r_i], O_win + (size_t)r_i * (size_t)cfg.D_v_pad);
            }
        }
        __syncthreads();
    }

    for (int r_i = 0; r_i < rows; ++r_i) {
        int j = r_i / br, r = r_i % br;
        int qh = kvh * cfg.grp + j;
        float inv_ls = (ls[r_i] > 0.0f) ? (1.0f / ls[r_i]) : 0.0f;
        float inv_lw = (cfg.mode_3br && lw[r_i] > 0.0f) ? (1.0f / lw[r_i]) : 0.0f;
        float gc = 0.0f, gs = 1.0f, gw = 0.0f;
        if (cfg.mode_3br) {
            if (cfg.has_bg && dbg) {
                size_t bgo = (((size_t)b * (size_t)cfg.S_q + (size_t)(q0 + r)) * (size_t)cfg.Q_H + (size_t)qh) * 3U;
                gc = crt_p21_sig(crt_p21_rd_f32(dbg, cfg.dt_bg, bgo));
                gs = crt_p21_sig(crt_p21_rd_f32(dbg, cfg.dt_bg, bgo + 1U));
                gw = (cfg.eff_win > 0) ? crt_p21_sig(crt_p21_rd_f32(dbg, cfg.dt_bg, bgo + 2U)) : 0.0f;
            } else {
                float hw = (cfg.eff_win > 0) ? 1.0f : 0.0f;
                float inv_w = 1.0f / (1.0f + cfg.cmp_weight + hw);
                gc = cfg.cmp_weight * inv_w; gs = inv_w; gw = hw * inv_w;
            }
        }
        const float* os = O_slc + (size_t)r_i * (size_t)cfg.D_v_pad;
        const float* oc = O_cmp + (size_t)r_i * (size_t)cfg.D_v_pad;
        const float* ow = O_win + (size_t)r_i * (size_t)cfg.D_v_pad;
        for (int d = tid; d < cfg.D_v; d += 128) {
            sh.sm_vec[d] = cfg.mode_3br ? (gc * oc[d] + gs * (os[d] * inv_ls) + gw * (ow[d] * inv_lw)) : (os[d] * inv_ls);
        }
        if (cfg.had_v > 1) crt_p21_smem_fwht(sh.sm_vec, cfg.D_v, cfg.had_v, tid);
        else __syncthreads();
        size_t yo = crt_p21_qo_off(cfg.rank, b, qh, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_v);
        size_t go = cfg.has_gate ? crt_p21_qo_off(cfg.gate_rank, b, qh, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_v) : 0U;
        for (int d = tid; d < cfg.D_v; d += 128) {
            float val = sh.sm_vec[d];
            if (cfg.has_gate && dgate) val *= crt_p21_gate_act(crt_p21_rd_f32(dgate, cfg.dt_gate, go + (size_t)d), cfg.gate_mode);
            crt_p21_wr_f32(dy, cfg.dt_y, yo + (size_t)d, val);
        }
        __syncthreads();
    }
}

#endif


#if defined(__CUDACC__)
__global__ void crt_p21_append_pack_kernel(
    int rank, int B, int KV_H, int S_cur, int D_h, int D_v,
    int num_blocks, int Bk, int pk_d, int pv_d,
    int n_kg, int n_vg, int g_kd, int g_vd, int had_k, int had_v,
    int max_blks_seq, int pos_stride, int has_pos,
    const void* dk, int dt_k, const void* dv, int dt_v,
    const void* dpos, int dt_pos, const void* dbt, int dt_bt,
    void* dcl, int dt_cl,
    uint8_t* dkp, uint8_t* dvp, void* dks, int dt_ks, void* dvs, int dt_vs
) {
    int jb = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int tot = B * KV_H * S_cur;
    if (jb == 0 && S_cur == 0) {
        for (int b = 0; b < B; ++b) {
            int sp = has_pos ? max(0, (int)crt_p21_rd_i64(dpos, dt_pos, (size_t)b * (size_t)pos_stride)) : 0;
            if (dt_cl == DTYPE_INT32) ((int32_t*)dcl)[b] = (int32_t)sp;
            else if (dt_cl == DTYPE_INT64) ((int64_t*)dcl)[b] = (int64_t)sp;
            else crt_p21_wr_f32(dcl, dt_cl, (size_t)b, (float)sp);
        }
        return;
    }
    if (jb >= tot) return;
    int b = jb / (KV_H * S_cur);
    int rem = jb % (KV_H * S_cur);
    int kh = rem / S_cur, ti = rem % S_cur;
    int sp = has_pos ? max(0, (int)crt_p21_rd_i64(dpos, dt_pos, (size_t)b * (size_t)pos_stride)) : 0;
    if (kh == 0 && ti == 0) {
        int nl = sp + S_cur;
        if (dt_cl == DTYPE_INT32) ((int32_t*)dcl)[b] = (int32_t)nl;
        else if (dt_cl == DTYPE_INT64) ((int64_t*)dcl)[b] = (int64_t)nl;
        else crt_p21_wr_f32(dcl, dt_cl, (size_t)b, (float)nl);
    }
    int abs_t = sp + ti, lb = abs_t / Bk, bo = abs_t % Bk;
    if (lb < 0 || lb >= max_blks_seq) return;
    int pblk = (int)crt_p21_rd_i64(dbt, dt_bt, (size_t)b * (size_t)max_blks_seq + (size_t)lb);
    if (pblk < 0 || pblk >= num_blocks || D_h > 256 || D_v > 256) return;
    float kr[256], vr[256];
    size_t ko = (rank == 4) ? ((((size_t)b * (size_t)KV_H + (size_t)kh) * (size_t)S_cur + (size_t)ti) * (size_t)D_h)
                            : ((((size_t)b * (size_t)S_cur + (size_t)ti) * (size_t)KV_H + (size_t)kh) * (size_t)D_h);
    size_t vo = (rank == 4) ? ((((size_t)b * (size_t)KV_H + (size_t)kh) * (size_t)S_cur + (size_t)ti) * (size_t)D_v)
                            : ((((size_t)b * (size_t)S_cur + (size_t)ti) * (size_t)KV_H + (size_t)kh) * (size_t)D_v);
    for (int d = 0; d < D_h; ++d) kr[d] = crt_p21_rd_f32(dk, dt_k, ko + (size_t)d);
    for (int d = 0; d < D_v; ++d) vr[d] = crt_p21_rd_f32(dv, dt_v, vo + (size_t)d);
    if (had_k > 1) crt_p21_fwht_f32(kr, D_h, had_k);
    if (had_v > 1) crt_p21_fwht_f32(vr, D_v, had_v);
    size_t sl = ((size_t)pblk * (size_t)KV_H + (size_t)kh) * (size_t)Bk + (size_t)bo;
    uint8_t* kd = dkp + sl * (size_t)pk_d, *vd = dvp + sl * (size_t)pv_d;
    for (int i = 0; i < pk_d; ++i) kd[i] = 0;
    for (int i = 0; i < pv_d; ++i) vd[i] = 0;
    for (int g = 0; g < n_kg; ++g) {
        int d0 = g * g_kd, d1 = min(D_h, d0 + g_kd);
        float am = 0.0f;
        for (int d = d0; d < d1; ++d) am = fmaxf(am, fabsf(kr[d]));
        float sc = (am > 1e-12f) ? (am / 7.0f) : 1.0f;
        crt_p21_wr_f32(dks, dt_ks, sl * (size_t)n_kg + (size_t)g, sc);
        float eff = crt_p21_rd_f32(dks, dt_ks, sl * (size_t)n_kg + (size_t)g);
        float inv = (eff > 1e-12f) ? (1.0f / eff) : 0.0f;
        for (int d = d0; d < d1; ++d) {
            int q = max(-7, min(7, (int)lrintf(kr[d] * inv)));
            uint8_t nib = (uint8_t)(q & 0x0F);
            if (d & 1) kd[d >> 1] |= (uint8_t)(nib << 4); else kd[d >> 1] |= nib;
        }
    }
    for (int g = 0; g < n_vg; ++g) {
        int d0 = g * g_vd, d1 = min(D_v, d0 + g_vd);
        float am = 0.0f;
        for (int d = d0; d < d1; ++d) am = fmaxf(am, fabsf(vr[d]));
        float sc = (am > 1e-12f) ? (am / 7.0f) : 1.0f;
        crt_p21_wr_f32(dvs, dt_vs, sl * (size_t)n_vg + (size_t)g, sc);
        float eff = crt_p21_rd_f32(dvs, dt_vs, sl * (size_t)n_vg + (size_t)g);
        float inv = (eff > 1e-12f) ? (1.0f / eff) : 0.0f;
        for (int d = d0; d < d1; ++d) {
            int q = max(-7, min(7, (int)lrintf(vr[d] * inv)));
            uint8_t nib = (uint8_t)(q & 0x0F);
            if (d & 1) vd[d >> 1] |= (uint8_t)(nib << 4); else vd[d >> 1] |= nib;
        }
    }
}

__global__ void crt_p21_append_summary_kernel(
    int B, int KV_H, int S_cur, int D_h, int D_v,
    int num_blocks, int Bk, int pk_d, int pv_d,
    int n_kg, int n_vg, int g_kd, int g_vd,
    int max_blks_seq, int pos_stride, int has_pos, int has_ks, int has_vs,
    const void* dpos, int dt_pos, const void* dbt, int dt_bt,
    const uint8_t* dkp, const uint8_t* dvp, const void* dks, int dt_ks, const void* dvs, int dt_vs,
    void* dksum, int dt_ksum, void* dvsum, int dt_vsum
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= B * KV_H || S_cur <= 0) return;
    int b = idx / KV_H, kh = idx % KV_H;
    int sp = has_pos ? max(0, (int)crt_p21_rd_i64(dpos, dt_pos, (size_t)b * (size_t)pos_stride)) : 0;
    int nl = sp + S_cur;
    int lb0 = sp / Bk, lb1 = min(max_blks_seq - 1, (nl - 1) / Bk);
    for (int lb = lb0; lb <= lb1; ++lb) {
        int pblk = (int)crt_p21_rd_i64(dbt, dt_bt, (size_t)b * (size_t)max_blks_seq + (size_t)lb);
        if (pblk < 0 || pblk >= num_blocks) continue;
        int tcnt = min(Bk, nl - lb * Bk);
        if (tcnt <= 0) continue;
        float inv_n = 1.0f / (float)tcnt;
        size_t ph = (size_t)pblk * (size_t)KV_H + (size_t)kh;
        if (has_ks && dksum && D_h <= 256) {
            float acc[256];
            for (int d = 0; d < D_h; ++d) acc[d] = 0.0f;
            for (int bo = 0; bo < tcnt; ++bo) {
                size_t sl = ph * (size_t)Bk + (size_t)bo;
                const uint8_t* qr = dkp + sl * (size_t)pk_d;
                for (int g = 0; g < n_kg; ++g) {
                    int d0 = g * g_kd, d1 = min(D_h, d0 + g_kd);
                    float sc = crt_p21_rd_f32(dks, dt_ks, sl * (size_t)n_kg + (size_t)g);
                    for (int d = d0; d < d1; ++d) acc[d] += (float)crt_p21_unpk_i4(qr, d) * sc;
                }
            }
            for (int d = 0; d < D_h; ++d) crt_p21_wr_f32(dksum, dt_ksum, ph * (size_t)D_h + (size_t)d, acc[d] * inv_n);
        }
        if (has_vs && dvsum && D_v <= 256) {
            float acc[256];
            for (int d = 0; d < D_v; ++d) acc[d] = 0.0f;
            for (int bo = 0; bo < tcnt; ++bo) {
                size_t sl = ph * (size_t)Bk + (size_t)bo;
                const uint8_t* qr = dvp + sl * (size_t)pv_d;
                for (int g = 0; g < n_vg; ++g) {
                    int d0 = g * g_vd, d1 = min(D_v, d0 + g_vd);
                    float sc = crt_p21_rd_f32(dvs, dt_vs, sl * (size_t)n_vg + (size_t)g);
                    for (int d = d0; d < d1; ++d) acc[d] += (float)crt_p21_unpk_i4(qr, d) * sc;
                }
            }
            for (int d = 0; d < D_v; ++d) crt_p21_wr_f32(dvsum, dt_vsum, ph * (size_t)D_v + (size_t)d, acc[d] * inv_n);
        }
    }
}
#endif

extern "C" {

void cuda_nsa_int4_reset_stats(void) {
    auto& st = crt_nsa_int4_tel();
    st.int4_paged_decode_calls.store(0, std::memory_order_relaxed);
    st.hadamard_rotations.store(0, std::memory_order_relaxed);
    st.int4_kv_bytes_actual_read.store(0, std::memory_order_relaxed);
    st.fp16_nsa_kv_bytes_equiv.store(0, std::memory_order_relaxed);
    st.dense_fp16_kv_bytes_baseline.store(0, std::memory_order_relaxed);
    st.pool_resident_int4_bytes.store(0, std::memory_order_relaxed);
    st.pool_resident_fp16_bytes.store(0, std::memory_order_relaxed);
    st.int4_unpacked_vectors.store(0, std::memory_order_relaxed);
    st.last_use_hadamard.store(0, std::memory_order_relaxed);
    st.last_key_group_size.store(0, std::memory_order_relaxed);
    st.last_hadamard_block_dim.store(0, std::memory_order_relaxed);
    st.last_effective_tc_mode.store(0, std::memory_order_relaxed);
}

void cuda_nsa_int4_get_stats(uint64_t* out_counters8, int* out_last_params4) {
    auto& st = crt_nsa_int4_tel();
    if (out_counters8) {
        out_counters8[0] = st.int4_paged_decode_calls.load(std::memory_order_relaxed);
        out_counters8[1] = st.hadamard_rotations.load(std::memory_order_relaxed);
        out_counters8[2] = st.int4_kv_bytes_actual_read.load(std::memory_order_relaxed);
        out_counters8[3] = st.fp16_nsa_kv_bytes_equiv.load(std::memory_order_relaxed);
        out_counters8[4] = st.dense_fp16_kv_bytes_baseline.load(std::memory_order_relaxed);
        out_counters8[5] = st.pool_resident_int4_bytes.load(std::memory_order_relaxed);
        out_counters8[6] = st.pool_resident_fp16_bytes.load(std::memory_order_relaxed);
        out_counters8[7] = st.int4_unpacked_vectors.load(std::memory_order_relaxed);
    }
    if (out_last_params4) {
        out_last_params4[0] = st.last_use_hadamard.load(std::memory_order_relaxed);
        out_last_params4[1] = st.last_key_group_size.load(std::memory_order_relaxed);
        out_last_params4[2] = st.last_hadamard_block_dim.load(std::memory_order_relaxed);
        out_last_params4[3] = st.last_effective_tc_mode.load(std::memory_order_relaxed);
    }
}

void paged_kv_int4_pack_tokens_forward(
    const Tensor* k_seq, const Tensor* v_seq,
    Tensor* key_pool_i4, Tensor* value_pool_i4,
    Tensor* key_scales, Tensor* value_scales,
    Tensor* key_running_sum, Tensor* value_running_sum,
    Tensor* key_summary, Tensor* value_summary,
    const Tensor* block_ids, const Tensor* block_offsets,
    int use_hadamard
) {
    if (!k_seq || !v_seq || !key_pool_i4 || !value_pool_i4 || !key_scales || !value_scales || !block_ids || !block_offsets) return;
    if (!k_seq->data || !v_seq->data || !key_pool_i4->data || !value_pool_i4->data || !key_scales->data || !value_scales->data) return;
    if (k_seq->ndim != 3 || v_seq->ndim != 3 || key_pool_i4->ndim != 4 || value_pool_i4->ndim != 4) return;
    int KV_H = k_seq->shape[0], N_tok = k_seq->shape[1], D_h = k_seq->shape[2], D_v = v_seq->shape[2];
    int num_blocks = key_pool_i4->shape[0], Bk = key_pool_i4->shape[2], pk_d = key_pool_i4->shape[3], pv_d = value_pool_i4->shape[3];
    if (KV_H <= 0 || N_tok <= 0 || D_h <= 0 || D_v <= 0 || pk_d != (D_h + 1) / 2 || pv_d != (D_v + 1) / 2) return;
    int n_kg = (key_scales->ndim >= 4 && key_scales->shape[3] > 0) ? key_scales->shape[3] : 1;
    int n_vg = (value_scales->ndim >= 4 && value_scales->shape[3] > 0) ? value_scales->shape[3] : 1;
    int g_kd = (D_h + n_kg - 1) / n_kg, g_vd = (D_v + n_vg - 1) / n_vg;
    int had_k = use_hadamard ? crt_p21_pow2_div(D_h) : 1, had_v = use_hadamard ? crt_p21_pow2_div(D_v) : 1;
    uint8_t* kp_raw = static_cast<uint8_t*>(key_pool_i4->data);
    uint8_t* vp_raw = static_cast<uint8_t*>(value_pool_i4->data);
    size_t pack_jobs = (size_t)KV_H * (size_t)N_tok;

    crt_p21_parallel_for(pack_jobs, pack_jobs >= 32U, [&](size_t s, size_t e) {
        std::vector<float> kr((size_t)D_h, 0.0f), vr((size_t)D_v, 0.0f);
        for (size_t jb = s; jb < e; ++jb) {
            int kh = (int)(jb / (size_t)N_tok), ti = (int)(jb % (size_t)N_tok);
            int pblk = (int)crt_p21_rd_i64(block_ids->data, (int)block_ids->dtype, (size_t)ti);
            int bo = (int)crt_p21_rd_i64(block_offsets->data, (int)block_offsets->dtype, (size_t)ti);
            if (pblk < 0 || pblk >= num_blocks || bo < 0 || bo >= Bk) continue;
            size_t ks_in = ((size_t)kh * (size_t)N_tok + (size_t)ti) * (size_t)D_h;
            size_t vs_in = ((size_t)kh * (size_t)N_tok + (size_t)ti) * (size_t)D_v;
            for (int d = 0; d < D_h; ++d) kr[(size_t)d] = crt_p21_rd_f32(k_seq->data, (int)k_seq->dtype, ks_in + (size_t)d);
            for (int d = 0; d < D_v; ++d) vr[(size_t)d] = crt_p21_rd_f32(v_seq->data, (int)v_seq->dtype, vs_in + (size_t)d);
            if (had_k > 1) crt_p21_fwht_f32(kr.data(), D_h, had_k);
            if (had_v > 1) crt_p21_fwht_f32(vr.data(), D_v, had_v);
            size_t slot_idx = ((size_t)pblk * (size_t)KV_H + (size_t)kh) * (size_t)Bk + (size_t)bo;
            uint8_t* kdst = kp_raw + slot_idx * (size_t)pk_d;
            uint8_t* vdst = vp_raw + slot_idx * (size_t)pv_d;
            memset(kdst, 0, (size_t)pk_d);
            memset(vdst, 0, (size_t)pv_d);
            for (int g = 0; g < n_kg; ++g) {
                int d0 = g * g_kd, d1 = std::min(D_h, d0 + g_kd);
                float am = 0.0f;
                for (int d = d0; d < d1; ++d) am = std::max(am, fabsf(kr[(size_t)d]));
                float sc = (am > 1e-12f) ? (am / 7.0f) : 1.0f;
                crt_p21_wr_f32(key_scales->data, (int)key_scales->dtype, slot_idx * (size_t)n_kg + (size_t)g, sc);
                float eff_s = crt_p21_rd_f32(key_scales->data, (int)key_scales->dtype, slot_idx * (size_t)n_kg + (size_t)g);
                float inv = (eff_s > 1e-12f) ? (1.0f / eff_s) : 0.0f;
                for (int d = d0; d < d1; ++d) {
                    int q = std::clamp((int)lrintf(kr[(size_t)d] * inv), -7, 7);
                    uint8_t nib = (uint8_t)(q & 0x0F);
                    if (d & 1) kdst[d >> 1] |= (uint8_t)(nib << 4); else kdst[d >> 1] |= nib;
                }
            }
            for (int g = 0; g < n_vg; ++g) {
                int d0 = g * g_vd, d1 = std::min(D_v, d0 + g_vd);
                float am = 0.0f;
                for (int d = d0; d < d1; ++d) am = std::max(am, fabsf(vr[(size_t)d]));
                float sc = (am > 1e-12f) ? (am / 7.0f) : 1.0f;
                crt_p21_wr_f32(value_scales->data, (int)value_scales->dtype, slot_idx * (size_t)n_vg + (size_t)g, sc);
                float eff_s = crt_p21_rd_f32(value_scales->data, (int)value_scales->dtype, slot_idx * (size_t)n_vg + (size_t)g);
                float inv = (eff_s > 1e-12f) ? (1.0f / eff_s) : 0.0f;
                for (int d = d0; d < d1; ++d) {
                    int q = std::clamp((int)lrintf(vr[(size_t)d] * inv), -7, 7);
                    uint8_t nib = (uint8_t)(q & 0x0F);
                    if (d & 1) vdst[d >> 1] |= (uint8_t)(nib << 4); else vdst[d >> 1] |= nib;
                }
            }
        }
    });

    if (key_running_sum && key_running_sum->data && value_running_sum && value_running_sum->data &&
        key_summary && key_summary->data && value_summary && value_summary->data) {
        float* k_rs = static_cast<float*>(key_running_sum->data);
        float* v_rs = static_cast<float*>(value_running_sum->data);
        crt_p21_parallel_for((size_t)KV_H, (KV_H >= 2 && N_tok >= 16), [&](size_t s, size_t e) {
            std::vector<float> dq_k((size_t)D_h, 0.0f), dq_v((size_t)D_v, 0.0f);
            for (size_t kh = s; kh < e; ++kh) {
                for (int ti = 0; ti < N_tok; ++ti) {
                    int pblk = (int)crt_p21_rd_i64(block_ids->data, (int)block_ids->dtype, (size_t)ti);
                    int bo = (int)crt_p21_rd_i64(block_offsets->data, (int)block_offsets->dtype, (size_t)ti);
                    if (pblk < 0 || pblk >= num_blocks || bo < 0 || bo >= Bk) continue;
                    size_t ph_idx = (size_t)pblk * (size_t)KV_H + kh;
                    size_t slot_idx = ph_idx * (size_t)Bk + (size_t)bo;
                    crt_p21_unpack_vec(kp_raw + slot_idx * (size_t)pk_d, key_scales->data, (int)key_scales->dtype, slot_idx * (size_t)n_kg, D_h, D_h, g_kd, n_kg, NSA_TC_MODE_FP32, dq_k.data());
                    crt_p21_unpack_vec(vp_raw + slot_idx * (size_t)pv_d, value_scales->data, (int)value_scales->dtype, slot_idx * (size_t)n_vg, D_v, D_v, g_vd, n_vg, NSA_TC_MODE_FP32, dq_v.data());
                    float* kacc = k_rs + ph_idx * (size_t)D_h;
                    float* vacc = v_rs + ph_idx * (size_t)D_v;
                    float inv_cnt = 1.0f / (float)(bo + 1);
                    for (int d = 0; d < D_h; ++d) {
                        kacc[d] = (bo == 0) ? dq_k[(size_t)d] : (kacc[d] + dq_k[(size_t)d]);
                        crt_p21_wr_f32(key_summary->data, (int)key_summary->dtype, ph_idx * (size_t)D_h + (size_t)d, kacc[d] * inv_cnt);
                    }
                    for (int d = 0; d < D_v; ++d) {
                        vacc[d] = (bo == 0) ? dq_v[(size_t)d] : (vacc[d] + dq_v[(size_t)d]);
                        crt_p21_wr_f32(value_summary->data, (int)value_summary->dtype, ph_idx * (size_t)D_v + (size_t)d, vacc[d] * inv_cnt);
                    }
                }
            }
        });
    }
}

void paged_kv_int4_dequant_tokens_forward(
    const Tensor* key_pool_i4, const Tensor* value_pool_i4,
    const Tensor* key_scales, const Tensor* value_scales,
    const Tensor* block_ids, const Tensor* block_offsets,
    Tensor* k_out, Tensor* v_out,
    int use_hadamard, int inverse_hadamard
) {
    if (!key_pool_i4 || !value_pool_i4 || !key_scales || !value_scales || !block_ids || !block_offsets || !k_out || !v_out) return;
    int KV_H = k_out->shape[0], N_tok = k_out->shape[1], D_h = k_out->shape[2], D_v = v_out->shape[2];
    int num_blocks = key_pool_i4->shape[0], Bk = key_pool_i4->shape[2], pk_d = key_pool_i4->shape[3], pv_d = value_pool_i4->shape[3];
    int n_kg = (key_scales->ndim >= 4 && key_scales->shape[3] > 0) ? key_scales->shape[3] : 1;
    int n_vg = (value_scales->ndim >= 4 && value_scales->shape[3] > 0) ? value_scales->shape[3] : 1;
    int g_kd = (D_h + n_kg - 1) / n_kg, g_vd = (D_v + n_vg - 1) / n_vg;
    int had_k = (use_hadamard && inverse_hadamard) ? crt_p21_pow2_div(D_h) : 1;
    int had_v = (use_hadamard && inverse_hadamard) ? crt_p21_pow2_div(D_v) : 1;
    const uint8_t* kp_raw = static_cast<const uint8_t*>(key_pool_i4->data);
    const uint8_t* vp_raw = static_cast<const uint8_t*>(value_pool_i4->data);
    size_t jobs = (size_t)KV_H * (size_t)N_tok;
    crt_p21_parallel_for(jobs, jobs >= 32U, [&](size_t s, size_t e) {
        std::vector<float> kr((size_t)D_h, 0.0f), vr((size_t)D_v, 0.0f);
        for (size_t jb = s; jb < e; ++jb) {
            int kh = (int)(jb / (size_t)N_tok), ti = (int)(jb % (size_t)N_tok);
            int pblk = (int)crt_p21_rd_i64(block_ids->data, (int)block_ids->dtype, (size_t)ti);
            int bo = (int)crt_p21_rd_i64(block_offsets->data, (int)block_offsets->dtype, (size_t)ti);
            if (pblk < 0 || pblk >= num_blocks || bo < 0 || bo >= Bk) continue;
            size_t sl = ((size_t)pblk * (size_t)KV_H + (size_t)kh) * (size_t)Bk + (size_t)bo;
            crt_p21_unpack_vec(kp_raw + sl * (size_t)pk_d, key_scales->data, (int)key_scales->dtype, sl * (size_t)n_kg, D_h, D_h, g_kd, n_kg, NSA_TC_MODE_FP32, kr.data());
            crt_p21_unpack_vec(vp_raw + sl * (size_t)pv_d, value_scales->data, (int)value_scales->dtype, sl * (size_t)n_vg, D_v, D_v, g_vd, n_vg, NSA_TC_MODE_FP32, vr.data());
            if (had_k > 1) crt_p21_fwht_f32(kr.data(), D_h, had_k);
            if (had_v > 1) crt_p21_fwht_f32(vr.data(), D_v, had_v);
            size_t ko = ((size_t)kh * (size_t)N_tok + (size_t)ti) * (size_t)D_h;
            size_t vo = ((size_t)kh * (size_t)N_tok + (size_t)ti) * (size_t)D_v;
            for (int d = 0; d < D_h; ++d) crt_p21_wr_f32(k_out->data, (int)k_out->dtype, ko + (size_t)d, kr[(size_t)d]);
            for (int d = 0; d < D_v; ++d) crt_p21_wr_f32(v_out->data, (int)v_out->dtype, vo + (size_t)d, vr[(size_t)d]);
        }
    });
}

void paged_nsa_kv_int4_attention_forward(
    const Tensor* Q, const Tensor* key_cache_i4, const Tensor* value_cache_i4,
    const Tensor* key_scales, const Tensor* value_scales,
    const Tensor* block_tables, const Tensor* context_lens,
    const Tensor* key_summary, const Tensor* value_summary,
    const Tensor* attn_gate, const Tensor* branch_gates,
    Tensor* Y,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal,
    int top_k_blocks, int init_blocks, int local_window_tokens,
    int gate_mode, int tc_mode, int use_hadamard, int value_head_dim,
    float cmp_weight, float softcap
) {
    if (!Q || !key_cache_i4 || !value_cache_i4 || !key_scales || !value_scales || !block_tables || !context_lens || !Y) return;
    if (!Q->data || !key_cache_i4->data || !value_cache_i4->data || !key_scales->data || !value_scales->data || !block_tables->data || !context_lens->data || !Y->data) return;
    if ((Q->ndim != 3 && Q->ndim != 4) || key_cache_i4->ndim != 4 || value_cache_i4->ndim != 4 || block_tables->ndim != 2 || context_lens->ndim != 1) return;

    int pol_tc = NSA_TC_MODE_AUTO, pol_bs = 64, pol_topk = 4, pol_win = -1;
    crt_nsa_query_policy(&pol_tc, &pol_bs, &pol_topk, &pol_win);

    CrtNsaInt4Cfg cfg{};
    cfg.rank = Q->ndim;
    cfg.B = Q->shape[0];
    cfg.Q_H = (cfg.rank == 4) ? Q->shape[1] : q_num_heads;
    cfg.S_q = (cfg.rank == 4) ? Q->shape[2] : Q->shape[1];
    if (cfg.B <= 0 || cfg.Q_H <= 0 || cfg.S_q <= 0) return;
    cfg.D_h = (cfg.rank == 4) ? Q->shape[3] : (Q->shape[2] / cfg.Q_H);
    cfg.num_blocks = key_cache_i4->shape[0];
    cfg.KV_H = key_cache_i4->shape[1];
    cfg.Bk = key_cache_i4->shape[2];
    cfg.pk_d = key_cache_i4->shape[3];
    cfg.pv_d = value_cache_i4->shape[3];
    cfg.D_v = (value_head_dim > 0) ? value_head_dim : (cfg.pv_d * 2);
    if ((kv_num_heads > 0 && cfg.KV_H != kv_num_heads) || cfg.KV_H <= 0 || (cfg.Q_H % cfg.KV_H) != 0 || cfg.Bk <= 0 || cfg.D_h <= 0 || cfg.D_v <= 0) return;
    if (cfg.pk_d != (cfg.D_h + 1) / 2 || cfg.pv_d != (cfg.D_v + 1) / 2) return;
    if (value_cache_i4->shape[0] != cfg.num_blocks || value_cache_i4->shape[1] != cfg.KV_H || value_cache_i4->shape[2] != cfg.Bk) return;
    if (block_tables->shape[0] != cfg.B || context_lens->shape[0] != cfg.B) return;

    cfg.grp = cfg.Q_H / cfg.KV_H;
    cfg.n_kg = (key_scales->ndim >= 4 && key_scales->shape[3] > 0) ? key_scales->shape[3] : 1;
    cfg.n_vg = (value_scales->ndim >= 4 && value_scales->shape[3] > 0) ? value_scales->shape[3] : 1;
    cfg.g_kd = (cfg.D_h + cfg.n_kg - 1) / cfg.n_kg;
    cfg.g_vd = (cfg.D_v + cfg.n_vg - 1) / cfg.n_vg;
    cfg.had_k = use_hadamard ? crt_p21_pow2_div(cfg.D_h) : 1;
    cfg.had_v = use_hadamard ? crt_p21_pow2_div(cfg.D_v) : 1;
    cfg.D_h_pad = (cfg.D_h + 15) & ~15;
    cfg.D_v_pad = (cfg.D_v + 15) & ~15;
    cfg.Bk_pad = (cfg.Bk + 15) & ~15;
    cfg.Bq = (is_causal == 2 && cfg.S_q <= 16) ? 1 : 16;
    cfg.max_blks_seq = block_tables->shape[1];
    cfg.max_blks_pad = (cfg.max_blks_seq + 15) & ~15;
    cfg.num_qt = (cfg.S_q + cfg.Bq - 1) / cfg.Bq;
    cfg.max_rows_pad = ((cfg.grp * std::min(cfg.S_q, cfg.Bq)) + 15) & ~15;

    int req_tc = (tc_mode == NSA_TC_MODE_AUTO) ? pol_tc : tc_mode;
    if (req_tc == NSA_TC_MODE_FP16_TC || req_tc == NSA_TC_MODE_BF16_TC || req_tc == NSA_TC_MODE_FP32) cfg.eff_tc = req_tc;
    else if (Q->dtype == DTYPE_BFLOAT16) cfg.eff_tc = NSA_TC_MODE_BF16_TC;
    else if (Q->dtype == DTYPE_FLOAT64) cfg.eff_tc = NSA_TC_MODE_FP32;
    else cfg.eff_tc = NSA_TC_MODE_FP16_TC;

    cfg.eff_top_k = (top_k_blocks > 0) ? top_k_blocks : pol_topk;
    cfg.eff_init = (init_blocks >= 0) ? init_blocks : 1;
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
    cfg.dt_ks = (int)key_scales->dtype;
    cfg.dt_vs = (int)value_scales->dtype;
    cfg.dt_bt = (int)block_tables->dtype;
    cfg.dt_cl = (int)context_lens->dtype;
    cfg.dt_ksum = cfg.has_ksum ? (int)key_summary->dtype : 0;
    cfg.dt_vsum = cfg.has_vsum ? (int)value_summary->dtype : 0;
    cfg.dt_gate = cfg.has_gate ? (int)attn_gate->dtype : 0;
    cfg.dt_bg = cfg.has_bg ? (int)branch_gates->dtype : 0;
    cfg.dt_y = (int)Y->dtype;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    std::vector<int> host_cl((size_t)cfg.B, 0);
    {
        size_t cl_b = (size_t)cfg.B * crt_dtype_bytes(context_lens->dtype);
        std::vector<uint8_t> cl_tmp(cl_b > 0 ? cl_b : 8U, 0);
        const void* cl_src = context_lens->data;
#if defined(__CUDACC__)
        if (ws.resident_dev_ptrs.find(context_lens->data) != ws.resident_dev_ptrs.end()) {
            crt_raw_d2h(cl_tmp.data(), context_lens->data, cl_b);
            cl_src = cl_tmp.data();
        }
#endif
        for (int b = 0; b < cfg.B; ++b) {
            host_cl[(size_t)b] = std::max(0, (int)crt_p21_rd_i64(cl_src, cfg.dt_cl, (size_t)b));
        }
    }
    const void* dq = crt_upload_input(0, Q);
    const uint8_t* dkc_i4 = static_cast<const uint8_t*>(crt_upload_input(1, key_cache_i4));
    const uint8_t* dvc_i4 = static_cast<const uint8_t*>(crt_upload_input(2, value_cache_i4));
    const void* dks = crt_upload_input(3, key_scales);
    const void* dvs = crt_upload_input(4, value_scales);
    const void* dbt = crt_upload_input(5, block_tables);
    const void* dcl = crt_upload_input(6, context_lens);
    const void* dksum = cfg.has_ksum ? crt_upload_input(7, key_summary) : nullptr;
    const void* dvsum = cfg.has_vsum ? crt_upload_input(8, value_summary) : nullptr;
    const void* dgate = cfg.has_gate ? crt_upload_input(9, attn_gate) : nullptr;
    const void* dbg = cfg.has_bg ? crt_upload_input(10, branch_gates) : nullptr;
    void* dy = crt_prepare_output(11, Y);
    if (!dq || !dkc_i4 || !dvc_i4 || !dks || !dvs || !dbt || !dcl || !dy) return;

    size_t jobs = (size_t)cfg.B * (size_t)cfg.KV_H * (size_t)cfg.num_qt;
    size_t eb_ks_sc = crt_dtype_bytes(key_scales->dtype);
    size_t eb_vs_sc = crt_dtype_bytes(value_scales->dtype);
    size_t eb_ksum = cfg.has_ksum ? crt_dtype_bytes(key_summary->dtype) : 2U;
    size_t eb_vsum = cfg.has_vsum ? crt_dtype_bytes(value_summary->dtype) : 2U;
    size_t tok_i4_k_b = (size_t)cfg.pk_d + (size_t)cfg.n_kg * eb_ks_sc;
    size_t tok_i4_v_b = (size_t)cfg.pv_d + (size_t)cfg.n_vg * eb_vs_sc;

    uint64_t cand_blks_acc = 0, sel_blks_acc = 0, mma_tiles_acc = 0;
    uint64_t dense_fp16_bytes_acc = 0, fp16_nsa_equiv_acc = 0, actual_int4_bytes_acc = 0, unpack_vecs_acc = 0;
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
            int q_abs_last = q_abs0 + br - 1;
            int lim_max = cfg.is_causal ? std::min(cl, q_abs_last + 1) : cl;
            int n_act = std::min(cfg.max_blks_seq, (lim_max + cfg.Bk - 1) / cfg.Bk);
            int n_sel_est = crt_p21_count_active_blks(n_act, cfg.eff_init, cfg.eff_top_k, cfg.eff_win, q_abs0, cfg.Bk, cfg.mode_3br);
            int n_act_tiles = ((n_act + 15) & ~15) >> 4;
            cand_blks_acc += (uint64_t)cfg.KV_H * (uint64_t)n_act;
            sel_blks_acc += (uint64_t)cfg.KV_H * (uint64_t)n_sel_est;
            uint64_t mma_qt = (uint64_t)tiles_m * (uint64_t)n_act_tiles * (uint64_t)tiles_dh;
            if (cfg.mode_3br) mma_qt += (uint64_t)tiles_m * (uint64_t)tiles_dv * (uint64_t)n_act_tiles;
            mma_qt += (uint64_t)n_sel_est * (uint64_t)tiles_m * (uint64_t)tiles_bk * (uint64_t)(tiles_dh + tiles_dv);
            mma_tiles_acc += (uint64_t)cfg.KV_H * mma_qt;

            dense_fp16_bytes_acc += (uint64_t)cfg.KV_H * (uint64_t)lim_max * (uint64_t)(cfg.D_h + cfg.D_v) * 2ULL;

            int full_pages = lim_max / cfg.Bk;
            int tail_toks = lim_max - full_pages * cfg.Bk;
            uint64_t sum_k_b = cfg.has_ksum
                ? ((uint64_t)full_pages * (uint64_t)cfg.D_h * eb_ksum + (uint64_t)tail_toks * tok_i4_k_b)
                : ((uint64_t)lim_max * tok_i4_k_b);
            uint64_t sum_v_b = cfg.mode_3br
                ? (cfg.has_vsum
                    ? ((uint64_t)full_pages * (uint64_t)cfg.D_v * eb_vsum + (uint64_t)tail_toks * tok_i4_v_b)
                    : ((uint64_t)lim_max * tok_i4_v_b))
                : 0ULL;
            uint64_t sel_toks = (uint64_t)std::min(lim_max, n_sel_est * cfg.Bk);
            actual_int4_bytes_acc += (uint64_t)cfg.KV_H * (sum_k_b + sum_v_b + sel_toks * (tok_i4_k_b + tok_i4_v_b));

            uint64_t fp16_sum_b = (uint64_t)full_pages * (uint64_t)cfg.D_h * 2ULL + (uint64_t)tail_toks * (uint64_t)cfg.D_h * 2ULL;
            if (cfg.mode_3br) fp16_sum_b += (uint64_t)full_pages * (uint64_t)cfg.D_v * 2ULL + (uint64_t)tail_toks * (uint64_t)cfg.D_v * 2ULL;
            fp16_nsa_equiv_acc += (uint64_t)cfg.KV_H * (fp16_sum_b + sel_toks * (uint64_t)(cfg.D_h + cfg.D_v) * 2ULL);
            unpack_vecs_acc += (uint64_t)cfg.KV_H * sel_toks * 2ULL;
        }
    }

    uint64_t pool_int4_b = (uint64_t)cfg.num_blocks * (uint64_t)cfg.KV_H * (
        (uint64_t)cfg.Bk * (tok_i4_k_b + tok_i4_v_b) +
        (cfg.has_ksum ? ((uint64_t)cfg.D_h * eb_ksum) : 0ULL) +
        ((cfg.mode_3br && cfg.has_vsum) ? ((uint64_t)cfg.D_v * eb_vsum) : 0ULL)
    );
    uint64_t pool_fp16_b = (uint64_t)cfg.num_blocks * (uint64_t)cfg.KV_H * (
        (uint64_t)cfg.Bk * (uint64_t)(cfg.D_h + cfg.D_v) * 2ULL +
        (cfg.has_ksum ? ((uint64_t)cfg.D_h * 2ULL) : 0ULL) +
        ((cfg.mode_3br && cfg.has_vsum) ? ((uint64_t)cfg.D_v * 2ULL) : 0ULL)
    );
    uint64_t had_rots = ((cfg.had_k > 1 ? 1ULL : 0ULL) + (cfg.had_v > 1 ? 1ULL : 0ULL)) * (uint64_t)cfg.B * (uint64_t)cfg.Q_H * (uint64_t)cfg.S_q;

#if defined(__CUDACC__)
    size_t ws_stride_f = (size_t)cfg.max_rows_pad * ((size_t)cfg.D_h_pad + 3U * (size_t)cfg.D_v_pad + (size_t)cfg.max_blks_pad + (size_t)cfg.Bk_pad + 4U) +
                         (size_t)cfg.max_blks_pad * (1U + (size_t)cfg.D_h_pad + (size_t)cfg.D_v_pad) +
                         (size_t)cfg.Bk_pad * (size_t)(cfg.D_h_pad + cfg.D_v_pad);
    size_t ibuf_stride_i = (size_t)cfg.max_blks_seq * 2U;
    float* d_ws_all = static_cast<float*>(crt_acquire_scratch(12, jobs * ws_stride_f * sizeof(float)));
    int* d_ibuf_all = static_cast<int*>(crt_acquire_scratch(13, jobs * ibuf_stride_i * sizeof(int)));
    if (!d_ws_all || !d_ibuf_all) return;
    (void)cudaGetLastError();
    crt_p21_paged_nsa_int4_tc_kernel<<<(unsigned int)jobs, 128, 0, crt_p21_stream(ws)>>>(
        jobs, cfg, dq, dkc_i4, dvc_i4, dks, dvs, dbt, dcl, dksum, dvsum, dgate, dbg,
        d_ws_all, ws_stride_f, d_ibuf_all, ibuf_stride_i, dy
    );
    if (cudaGetLastError() != cudaSuccess) return;
#else
    bool enable_mt = (jobs >= 2U && cand_blks_acc >= 32ULL);
    crt_p21_parallel_for(jobs, enable_mt, [&](size_t s, size_t e) {
        int max_rows = cfg.grp * std::min(cfg.S_q, cfg.Bq);
        std::vector<float> buf(
            (size_t)max_rows * ((size_t)cfg.D_h_pad + 3U * (size_t)cfg.D_v_pad + (size_t)cfg.max_blks_seq + 4U) +
            (size_t)cfg.max_blks_seq * (1U + (size_t)cfg.D_h_pad + (size_t)cfg.D_v_pad) +
            (size_t)cfg.Bk * (size_t)(cfg.D_h_pad + cfg.D_v_pad + 1U) + (size_t)cfg.D_v_pad,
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
        float* orow = lw + max_rows;
        int* sel_idx = ibuf.data();
        int* mask_blk = sel_idx + cfg.max_blks_seq;

        for (size_t job = s; job < e; ++job) {
            int qt = (int)(job % (size_t)cfg.num_qt);
            size_t bkh = job / (size_t)cfg.num_qt;
            int b = (int)(bkh / (size_t)cfg.KV_H), kvh = (int)(bkh % (size_t)cfg.KV_H);
            int q0 = qt * cfg.Bq;
            int br = std::min(cfg.Bq, cfg.S_q - q0);
            int ctx_len = (int)crt_p21_rd_i64(dcl, cfg.dt_cl, (size_t)b);
            if (ctx_len <= 0) {
                for (int j = 0; j < cfg.grp; ++j) {
                    for (int r = 0; r < br; ++r) {
                        size_t yo = crt_p21_qo_off(cfg.rank, b, kvh * cfg.grp + j, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_v);
                        for (int d = 0; d < cfg.D_v; ++d) crt_p21_wr_f32(dy, cfg.dt_y, yo + (size_t)d, 0.0f);
                    }
                }
                continue;
            }
            int q_abs0 = (ctx_len >= cfg.S_q) ? (ctx_len - cfg.S_q + q0) : q0;
            int q_abs_last = q_abs0 + br - 1;
            int lim_max = cfg.is_causal ? std::min(ctx_len, q_abs_last + 1) : ctx_len;
            int n_act = std::min(cfg.max_blks_seq, (lim_max + cfg.Bk - 1) / cfg.Bk);
            int rows = cfg.grp * br;

            for (int j = 0; j < cfg.grp; ++j) {
                int qh = kvh * cfg.grp + j;
                for (int r = 0; r < br; ++r) {
                    size_t qo = crt_p21_qo_off(cfg.rank, b, qh, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_h);
                    float* qd = Q_grp + (size_t)(j * br + r) * (size_t)cfg.D_h_pad;
                    for (int d = 0; d < cfg.D_h; ++d) qd[d] = crt_p21_rd_f32(dq, cfg.dt_q, qo + (size_t)d);
                    for (int d = cfg.D_h; d < cfg.D_h_pad; ++d) qd[d] = 0.0f;
                    if (cfg.had_k > 1) crt_p21_fwht_f32(qd, cfg.D_h, cfg.had_k);
                    for (int d = 0; d < cfg.D_h; ++d) qd[d] = crt_p21_quant_tc(qd[d], cfg.eff_tc);
                }
            }

            for (int lb = 0; lb < n_act; ++lb) {
                int pblk = (int)crt_p21_rd_i64(dbt, cfg.dt_bt, (size_t)b * (size_t)cfg.max_blks_seq + (size_t)lb);
                float* kcd = kc_loc + (size_t)lb * (size_t)cfg.D_h_pad;
                float* vcd = vc_loc + (size_t)lb * (size_t)cfg.D_v_pad;
                if (pblk < 0 || pblk >= cfg.num_blocks) {
                    memset(kcd, 0, (size_t)cfg.D_h_pad * sizeof(float));
                    if (cfg.mode_3br) memset(vcd, 0, (size_t)cfg.D_v_pad * sizeof(float));
                    continue;
                }
                int tcnt = std::min(cfg.Bk, lim_max - lb * cfg.Bk);
                size_t ph_idx = (size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh;
                if (cfg.has_ksum && dksum && tcnt == cfg.Bk) {
                    size_t ks_off = ph_idx * (size_t)cfg.D_h;
                    for (int d = 0; d < cfg.D_h; ++d) kcd[d] = crt_p21_quant_tc(crt_p21_rd_f32(dksum, cfg.dt_ksum, ks_off + (size_t)d), cfg.eff_tc);
                    for (int d = cfg.D_h; d < cfg.D_h_pad; ++d) kcd[d] = 0.0f;
                } else {
                    memset(kcd, 0, (size_t)cfg.D_h_pad * sizeof(float));
                    float inv_n = 1.0f / (float)std::max(1, tcnt);
                    for (int bo = 0; bo < tcnt; ++bo) {
                        size_t sl = ph_idx * (size_t)cfg.Bk + (size_t)bo;
                        crt_p21_unpack_vec(dkc_i4 + sl * (size_t)cfg.pk_d, dks, cfg.dt_ks, sl * (size_t)cfg.n_kg, cfg.D_h, cfg.D_h_pad, cfg.g_kd, cfg.n_kg, NSA_TC_MODE_FP32, K_blk);
                        for (int d = 0; d < cfg.D_h; ++d) kcd[d] += K_blk[d];
                    }
                    for (int d = 0; d < cfg.D_h; ++d) kcd[d] = crt_p21_quant_tc(kcd[d] * inv_n, cfg.eff_tc);
                }
                if (cfg.mode_3br) {
                    if (cfg.has_vsum && dvsum && tcnt == cfg.Bk) {
                        size_t vs_off = ph_idx * (size_t)cfg.D_v;
                        for (int d = 0; d < cfg.D_v; ++d) vcd[d] = crt_p21_quant_tc(crt_p21_rd_f32(dvsum, cfg.dt_vsum, vs_off + (size_t)d), cfg.eff_tc);
                        for (int d = cfg.D_v; d < cfg.D_v_pad; ++d) vcd[d] = 0.0f;
                    } else {
                        memset(vcd, 0, (size_t)cfg.D_v_pad * sizeof(float));
                        float inv_n = 1.0f / (float)std::max(1, tcnt);
                        for (int bo = 0; bo < tcnt; ++bo) {
                            size_t sl = ph_idx * (size_t)cfg.Bk + (size_t)bo;
                            crt_p21_unpack_vec(dvc_i4 + sl * (size_t)cfg.pv_d, dvs, cfg.dt_vs, sl * (size_t)cfg.n_vg, cfg.D_v, cfg.D_v_pad, cfg.g_vd, cfg.n_vg, NSA_TC_MODE_FP32, V_blk);
                            for (int d = 0; d < cfg.D_v; ++d) vcd[d] += V_blk[d];
                        }
                        for (int d = 0; d < cfg.D_v; ++d) vcd[d] = crt_p21_quant_tc(vcd[d] * inv_n, cfg.eff_tc);
                    }
                }
            }

            memset(imp, 0, (size_t)n_act * sizeof(float));
            if (cfg.mode_3br) memset(O_cmp, 0, (size_t)rows * (size_t)cfg.D_v_pad * sizeof(float));
            for (int r_i = 0; r_i < rows; ++r_i) {
                int r = r_i % br;
                int q_abs = q_abs0 + r;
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
                        float pq = crt_p21_quant_tc(p, cfg.eff_tc);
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
                int pblk = (int)crt_p21_rd_i64(dbt, cfg.dt_bt, (size_t)b * (size_t)cfg.max_blks_seq + (size_t)lb);
                if (pblk < 0 || pblk >= cfg.num_blocks) continue;
                int s0 = lb * cfg.Bk;
                int tcnt = std::min(cfg.Bk, lim_max - s0);
                int in_slc = cfg.mode_3br ? ((mask_blk[lb] & 1) != 0) : 1;
                int in_win = cfg.mode_3br ? ((mask_blk[lb] & 2) != 0) : 0;
                size_t ph_base = ((size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.Bk;

                for (int bo = 0; bo < tcnt; ++bo) {
                    size_t sl = ph_base + (size_t)bo;
                    crt_p21_unpack_vec(dkc_i4 + sl * (size_t)cfg.pk_d, dks, cfg.dt_ks, sl * (size_t)cfg.n_kg, cfg.D_h, cfg.D_h_pad, cfg.g_kd, cfg.n_kg, cfg.eff_tc, K_blk + (size_t)bo * (size_t)cfg.D_h_pad);
                    crt_p21_unpack_vec(dvc_i4 + sl * (size_t)cfg.pv_d, dvs, cfg.dt_vs, sl * (size_t)cfg.n_vg, cfg.D_v, cfg.D_v_pad, cfg.g_vd, cfg.n_vg, cfg.eff_tc, V_blk + (size_t)bo * (size_t)cfg.D_v_pad);
                }

                for (int r_i = 0; r_i < rows; ++r_i) {
                    int r = r_i % br;
                    int q_abs = q_abs0 + r;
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
                        crt_p21_online_upd_row(scs, V_blk, s0, tcnt, 0, cfg.D_v, cfg.D_v_pad, cfg.eff_tc, &ms[r_i], &ls[r_i], O_slc + (size_t)r_i * (size_t)cfg.D_v_pad);
                    }
                    if (in_win) {
                        int w_min = (cfg.eff_win > 0) ? std::max(0, q_abs - cfg.eff_win + 1) : 0;
                        crt_p21_online_upd_row(scs, V_blk, s0, tcnt, w_min, cfg.D_v, cfg.D_v_pad, cfg.eff_tc, &mw[r_i], &lw[r_i], O_win + (size_t)r_i * (size_t)cfg.D_v_pad);
                    }
                }
            }

            for (int j = 0; j < cfg.grp; ++j) {
                int qh = kvh * cfg.grp + j;
                for (int r = 0; r < br; ++r) {
                    int r_i = j * br + r;
                    float inv_ls = (ls[r_i] > 0.0f) ? (1.0f / ls[r_i]) : 0.0f;
                    const float* os = O_slc + (size_t)r_i * (size_t)cfg.D_v_pad;
                    size_t yo = crt_p21_qo_off(cfg.rank, b, qh, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_v);
                    size_t go = cfg.has_gate ? crt_p21_qo_off(cfg.gate_rank, b, qh, q0 + r, cfg.Q_H, cfg.S_q, cfg.D_v) : 0U;
                    float gc = 0.0f, gs = 1.0f, gw = 0.0f;
                    if (cfg.mode_3br) {
                        if (cfg.has_bg && dbg) {
                            size_t bgo = (((size_t)b * (size_t)cfg.S_q + (size_t)(q0 + r)) * (size_t)cfg.Q_H + (size_t)qh) * 3U;
                            gc = crt_p21_sig(crt_p21_rd_f32(dbg, cfg.dt_bg, bgo));
                            gs = crt_p21_sig(crt_p21_rd_f32(dbg, cfg.dt_bg, bgo + 1U));
                            gw = (cfg.eff_win > 0) ? crt_p21_sig(crt_p21_rd_f32(dbg, cfg.dt_bg, bgo + 2U)) : 0.0f;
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
                        orow[d] = cfg.mode_3br ? (gc * oc[d] + gs * (os[d] * inv_ls) + gw * (ow[d] * inv_lw)) : (os[d] * inv_ls);
                    }
                    if (cfg.had_v > 1) crt_p21_fwht_f32(orow, cfg.D_v, cfg.had_v);
                    for (int d = 0; d < cfg.D_v; ++d) {
                        float val = orow[d];
                        if (cfg.has_gate && dgate) val *= crt_p21_gate_act(crt_p21_rd_f32(dgate, cfg.dt_gate, go + (size_t)d), cfg.gate_mode);
                        crt_p21_wr_f32(dy, cfg.dt_y, yo + (size_t)d, val);
                    }
                }
            }
        }
    });
#endif

    crt_download_output(Y, dy);
    crt_nsa_record_paged_external(
        cfg.eff_tc, cfg.Bk, cfg.eff_top_k, cfg.eff_win,
        cand_blks_acc, sel_blks_acc, mma_tiles_acc, actual_int4_bytes_acc, dense_fp16_bytes_acc
    );
    auto& st4 = crt_nsa_int4_tel();
    st4.int4_paged_decode_calls.fetch_add(1, std::memory_order_relaxed);
    st4.hadamard_rotations.fetch_add(had_rots, std::memory_order_relaxed);
    st4.int4_kv_bytes_actual_read.fetch_add(actual_int4_bytes_acc, std::memory_order_relaxed);
    st4.fp16_nsa_kv_bytes_equiv.fetch_add(fp16_nsa_equiv_acc, std::memory_order_relaxed);
    st4.dense_fp16_kv_bytes_baseline.fetch_add(dense_fp16_bytes_acc, std::memory_order_relaxed);
    st4.pool_resident_int4_bytes.store(pool_int4_b, std::memory_order_relaxed);
    st4.pool_resident_fp16_bytes.store(pool_fp16_b, std::memory_order_relaxed);
    st4.int4_unpacked_vectors.fetch_add(unpack_vecs_acc, std::memory_order_relaxed);
    st4.last_use_hadamard.store(use_hadamard ? 1 : 0, std::memory_order_relaxed);
    st4.last_key_group_size.store(cfg.g_kd, std::memory_order_relaxed);
    st4.last_hadamard_block_dim.store(cfg.had_k, std::memory_order_relaxed);
    st4.last_effective_tc_mode.store(cfg.eff_tc, std::memory_order_relaxed);
}


void paged_kv_int4_append_state_forward(
    const Tensor* K, const Tensor* V,
    const Tensor* seq_pos, const Tensor* block_tables,
    const Tensor* past_kp, const Tensor* past_vp,
    const Tensor* past_ks, const Tensor* past_vs,
    const Tensor* past_ksum, const Tensor* past_vsum,
    Tensor* context_lens,
    Tensor* pres_kp, Tensor* pres_vp,
    Tensor* pres_ks, Tensor* pres_vs,
    Tensor* pres_ksum, Tensor* pres_vsum,
    int kv_num_heads, int use_hadamard
) {
    if (!K || !V || !block_tables || !context_lens || !pres_kp || !pres_vp || !pres_ks || !pres_vs) return;
    if (!K->data || !V->data || !block_tables->data || !context_lens->data || !pres_kp->data || !pres_vp->data || !pres_ks->data || !pres_vs->data) return;
    if ((K->ndim != 3 && K->ndim != 4) || V->ndim != K->ndim || pres_kp->ndim != 4 || pres_vp->ndim != 4 || block_tables->ndim != 2) return;
    int rank = K->ndim, B = K->shape[0];
    int KV_H = (rank == 4) ? K->shape[1] : (kv_num_heads > 0 ? kv_num_heads : pres_kp->shape[1]);
    int S_cur = (rank == 4) ? K->shape[2] : K->shape[1];
    if (B <= 0 || KV_H <= 0 || S_cur < 0) return;
    int D_h = (rank == 4) ? K->shape[3] : (K->shape[2] / KV_H);
    int D_v = (rank == 4) ? V->shape[3] : (V->shape[2] / KV_H);
    int num_blocks = pres_kp->shape[0], Bk = pres_kp->shape[2], pk_d = pres_kp->shape[3], pv_d = pres_vp->shape[3];
    int max_blks_seq = block_tables->shape[1];
    if (Bk <= 0 || D_h <= 0 || D_v <= 0 || pk_d != (D_h + 1) / 2 || pv_d != (D_v + 1) / 2) return;
    int n_kg = (pres_ks->ndim >= 4 && pres_ks->shape[3] > 0) ? pres_ks->shape[3] : 1;
    int n_vg = (pres_vs->ndim >= 4 && pres_vs->shape[3] > 0) ? pres_vs->shape[3] : 1;
    int g_kd = (D_h + n_kg - 1) / n_kg, g_vd = (D_v + n_vg - 1) / n_vg;
    int had_k = use_hadamard ? crt_p21_pow2_div(D_h) : 1, had_v = use_hadamard ? crt_p21_pow2_div(D_v) : 1;
    int has_pos = (seq_pos && seq_pos->data && seq_pos->size > 0) ? 1 : 0;
    int pos_stride = (seq_pos && seq_pos->ndim >= 2) ? seq_pos->shape[1] : 1;
    int has_ks = (pres_ksum && pres_ksum->data && pres_ksum->size >= (size_t)num_blocks * (size_t)KV_H * (size_t)D_h) ? 1 : 0;
    int has_vs = (pres_vsum && pres_vsum->data && pres_vsum->size >= (size_t)num_blocks * (size_t)KV_H * (size_t)D_v) ? 1 : 0;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dk = crt_upload_input(0, K);
    const void* dv = crt_upload_input(1, V);
    const void* dpos = has_pos ? crt_upload_input(2, seq_pos) : nullptr;
    const void* dbt = crt_upload_input(3, block_tables);
    const void* dpkp = (past_kp && past_kp->data) ? crt_upload_input(4, past_kp) : nullptr;
    const void* dpvp = (past_vp && past_vp->data) ? crt_upload_input(5, past_vp) : nullptr;
    const void* dpks = (past_ks && past_ks->data) ? crt_upload_input(6, past_ks) : nullptr;
    const void* dpvs = (past_vs && past_vs->data) ? crt_upload_input(7, past_vs) : nullptr;
    const void* dpksum = (has_ks && past_ksum && past_ksum->data) ? crt_upload_input(8, past_ksum) : nullptr;
    const void* dpvsum = (has_vs && past_vsum && past_vsum->data) ? crt_upload_input(9, past_vsum) : nullptr;
    void* dcl = crt_prepare_output(10, context_lens);
    uint8_t* dkp = static_cast<uint8_t*>(crt_prepare_output(11, pres_kp));
    uint8_t* dvp = static_cast<uint8_t*>(crt_prepare_output(12, pres_vp));
    void* dks = crt_prepare_output(13, pres_ks);
    void* dvs = crt_prepare_output(14, pres_vs);
    void* dksum = has_ks ? crt_prepare_output(15, pres_ksum) : nullptr;
    void* dvsum = has_vs ? crt_prepare_output(16, pres_vsum) : nullptr;
    if (!dk || !dv || !dbt || !dcl || !dkp || !dvp || !dks || !dvs) return;

    auto copy_dev_if_diff = [&](const void* src, void* dst, const Tensor* t) {
        if (!src || !dst || src == dst || !t) return;
        size_t nb = t->size * crt_dtype_bytes(t->dtype);
        if (nb == 0) return;
#if defined(__CUDACC__)
        cudaMemcpyAsync(dst, src, nb, cudaMemcpyDeviceToDevice, crt_p21_stream(ws));
#else
        memcpy(dst, src, nb);
#endif
    };
    copy_dev_if_diff(dpkp, dkp, pres_kp);
    copy_dev_if_diff(dpvp, dvp, pres_vp);
    copy_dev_if_diff(dpks, dks, pres_ks);
    copy_dev_if_diff(dpvs, dvs, pres_vs);
    if (has_ks) copy_dev_if_diff(dpksum, dksum, pres_ksum);
    if (has_vs) copy_dev_if_diff(dpvsum, dvsum, pres_vsum);

#if defined(__CUDACC__)
    int tot = std::max(1, B * KV_H * S_cur);
    crt_p21_append_pack_kernel<<<(unsigned int)((tot + 127) / 128), 128, 0, crt_p21_stream(ws)>>>(
        rank, B, KV_H, S_cur, D_h, D_v, num_blocks, Bk, pk_d, pv_d,
        n_kg, n_vg, g_kd, g_vd, had_k, had_v, max_blks_seq, pos_stride, has_pos,
        dk, (int)K->dtype, dv, (int)V->dtype, dpos, has_pos ? (int)seq_pos->dtype : 0, dbt, (int)block_tables->dtype,
        dcl, (int)context_lens->dtype, dkp, dvp, dks, (int)pres_ks->dtype, dvs, (int)pres_vs->dtype
    );
    if ((has_ks || has_vs) && S_cur > 0) {
        int sj = B * KV_H;
        crt_p21_append_summary_kernel<<<(unsigned int)((sj + 63) / 64), 64, 0, crt_p21_stream(ws)>>>(
            B, KV_H, S_cur, D_h, D_v, num_blocks, Bk, pk_d, pv_d,
            n_kg, n_vg, g_kd, g_vd, max_blks_seq, pos_stride, has_pos, has_ks, has_vs,
            dpos, has_pos ? (int)seq_pos->dtype : 0, dbt, (int)block_tables->dtype,
            dkp, dvp, dks, (int)pres_ks->dtype, dvs, (int)pres_vs->dtype,
            dksum, has_ks ? (int)pres_ksum->dtype : 0, dvsum, has_vs ? (int)pres_vsum->dtype : 0
        );
    }
#else
    for (int b = 0; b < B; ++b) {
        int sp = has_pos ? std::max(0, (int)crt_p21_rd_i64(dpos, (int)seq_pos->dtype, (size_t)b * (size_t)pos_stride)) : 0;
        int nl = sp + S_cur;
        if (context_lens->dtype == DTYPE_INT32) ((int32_t*)dcl)[b] = (int32_t)nl;
        else if (context_lens->dtype == DTYPE_INT64) ((int64_t*)dcl)[b] = (int64_t)nl;
        else crt_p21_wr_f32(dcl, (int)context_lens->dtype, (size_t)b, (float)nl);
        if (S_cur <= 0) continue;
        size_t p_jobs = (size_t)KV_H * (size_t)S_cur;
        crt_p21_parallel_for(p_jobs, p_jobs >= 32U, [&](size_t s, size_t e) {
            std::vector<float> kr((size_t)D_h, 0.0f), vr((size_t)D_v, 0.0f);
            for (size_t jb = s; jb < e; ++jb) {
                int kh = (int)(jb / (size_t)S_cur), ti = (int)(jb % (size_t)S_cur);
                int abs_t = sp + ti, lb = abs_t / Bk, bo = abs_t % Bk;
                if (lb < 0 || lb >= max_blks_seq) continue;
                int pblk = (int)crt_p21_rd_i64(dbt, (int)block_tables->dtype, (size_t)b * (size_t)max_blks_seq + (size_t)lb);
                if (pblk < 0 || pblk >= num_blocks) continue;
                size_t ko = (rank == 4) ? ((((size_t)b * (size_t)KV_H + (size_t)kh) * (size_t)S_cur + (size_t)ti) * (size_t)D_h)
                                        : ((((size_t)b * (size_t)S_cur + (size_t)ti) * (size_t)KV_H + (size_t)kh) * (size_t)D_h);
                size_t vo = (rank == 4) ? ((((size_t)b * (size_t)KV_H + (size_t)kh) * (size_t)S_cur + (size_t)ti) * (size_t)D_v)
                                        : ((((size_t)b * (size_t)S_cur + (size_t)ti) * (size_t)KV_H + (size_t)kh) * (size_t)D_v);
                for (int d = 0; d < D_h; ++d) kr[(size_t)d] = crt_p21_rd_f32(dk, (int)K->dtype, ko + (size_t)d);
                for (int d = 0; d < D_v; ++d) vr[(size_t)d] = crt_p21_rd_f32(dv, (int)V->dtype, vo + (size_t)d);
                if (had_k > 1) crt_p21_fwht_f32(kr.data(), D_h, had_k);
                if (had_v > 1) crt_p21_fwht_f32(vr.data(), D_v, had_v);
                size_t sl = ((size_t)pblk * (size_t)KV_H + (size_t)kh) * (size_t)Bk + (size_t)bo;
                uint8_t* kd = dkp + sl * (size_t)pk_d;
                uint8_t* vd = dvp + sl * (size_t)pv_d;
                memset(kd, 0, (size_t)pk_d);
                memset(vd, 0, (size_t)pv_d);
                for (int g = 0; g < n_kg; ++g) {
                    int d0 = g * g_kd, d1 = std::min(D_h, d0 + g_kd);
                    float am = 0.0f;
                    for (int d = d0; d < d1; ++d) am = std::max(am, fabsf(kr[(size_t)d]));
                    float sc = (am > 1e-12f) ? (am / 7.0f) : 1.0f;
                    crt_p21_wr_f32(dks, (int)pres_ks->dtype, sl * (size_t)n_kg + (size_t)g, sc);
                    float eff = crt_p21_rd_f32(dks, (int)pres_ks->dtype, sl * (size_t)n_kg + (size_t)g);
                    float inv = (eff > 1e-12f) ? (1.0f / eff) : 0.0f;
                    for (int d = d0; d < d1; ++d) {
                        int q = std::clamp((int)lrintf(kr[(size_t)d] * inv), -7, 7);
                        uint8_t nib = (uint8_t)(q & 0x0F);
                        if (d & 1) kd[d >> 1] |= (uint8_t)(nib << 4); else kd[d >> 1] |= nib;
                    }
                }
                for (int g = 0; g < n_vg; ++g) {
                    int d0 = g * g_vd, d1 = std::min(D_v, d0 + g_vd);
                    float am = 0.0f;
                    for (int d = d0; d < d1; ++d) am = std::max(am, fabsf(vr[(size_t)d]));
                    float sc = (am > 1e-12f) ? (am / 7.0f) : 1.0f;
                    crt_p21_wr_f32(dvs, (int)pres_vs->dtype, sl * (size_t)n_vg + (size_t)g, sc);
                    float eff = crt_p21_rd_f32(dvs, (int)pres_vs->dtype, sl * (size_t)n_vg + (size_t)g);
                    float inv = (eff > 1e-12f) ? (1.0f / eff) : 0.0f;
                    for (int d = d0; d < d1; ++d) {
                        int q = std::clamp((int)lrintf(vr[(size_t)d] * inv), -7, 7);
                        uint8_t nib = (uint8_t)(q & 0x0F);
                        if (d & 1) vd[d >> 1] |= (uint8_t)(nib << 4); else vd[d >> 1] |= nib;
                    }
                }
            }
        });
        if (has_ks || has_vs) {
            int lb0 = sp / Bk, lb1 = std::min(max_blks_seq - 1, (nl - 1) / Bk);
            for (int lb = lb0; lb <= lb1; ++lb) {
                int pblk = (int)crt_p21_rd_i64(dbt, (int)block_tables->dtype, (size_t)b * (size_t)max_blks_seq + (size_t)lb);
                if (pblk < 0 || pblk >= num_blocks) continue;
                int tcnt = std::min(Bk, nl - lb * Bk);
                if (tcnt <= 0) continue;
                float inv_n = 1.0f / (float)tcnt;
                for (int kh = 0; kh < KV_H; ++kh) {
                    std::vector<float> ka((size_t)D_h, 0.0f), va((size_t)D_v, 0.0f), dqk((size_t)D_h, 0.0f), dqv((size_t)D_v, 0.0f);
                    size_t ph = (size_t)pblk * (size_t)KV_H + (size_t)kh;
                    for (int bo = 0; bo < tcnt; ++bo) {
                        size_t sl = ph * (size_t)Bk + (size_t)bo;
                        if (has_ks && dksum) {
                            crt_p21_unpack_vec(dkp + sl * (size_t)pk_d, dks, (int)pres_ks->dtype, sl * (size_t)n_kg, D_h, D_h, g_kd, n_kg, NSA_TC_MODE_FP32, dqk.data());
                            for (int d = 0; d < D_h; ++d) ka[(size_t)d] += dqk[(size_t)d];
                        }
                        if (has_vs && dvsum) {
                            crt_p21_unpack_vec(dvp + sl * (size_t)pv_d, dvs, (int)pres_vs->dtype, sl * (size_t)n_vg, D_v, D_v, g_vd, n_vg, NSA_TC_MODE_FP32, dqv.data());
                            for (int d = 0; d < D_v; ++d) va[(size_t)d] += dqv[(size_t)d];
                        }
                    }
                    if (has_ks && dksum) for (int d = 0; d < D_h; ++d) crt_p21_wr_f32(dksum, (int)pres_ksum->dtype, ph * (size_t)D_h + (size_t)d, ka[(size_t)d] * inv_n);
                    if (has_vs && dvsum) for (int d = 0; d < D_v; ++d) crt_p21_wr_f32(dvsum, (int)pres_vsum->dtype, ph * (size_t)D_v + (size_t)d, va[(size_t)d] * inv_n);
                }
            }
        }
    }
#endif
    crt_download_output(context_lens, dcl);
    crt_download_output(pres_kp, dkp);
    crt_download_output(pres_vp, dvp);
    crt_download_output(pres_ks, dks);
    crt_download_output(pres_vs, dvs);
    if (has_ks) crt_download_output(pres_ksum, dksum);
    if (has_vs) crt_download_output(pres_vsum, dvsum);
}

}
