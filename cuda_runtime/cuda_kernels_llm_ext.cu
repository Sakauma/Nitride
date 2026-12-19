#include <thread>
#include <algorithm>
#include <vector>
#include "cuda_runtime_internal.cuh"

#if defined(__CUDACC__)
static cudaStream_t crt_llm_stream(CrtWorkspace& ws) {
    if (!ws.stream_ready) {
        if (cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking) == cudaSuccess) {
            ws.stream_ready = true;
        }
    }
    return ws.stream;
}
#endif

struct CrtNbitsCfg {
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

CRT_HOST_DEVICE static void crt_eval_nbits_cell(
    size_t idx, const CrtNbitsCfg& cfg,
    const void* da, const uint8_t* dq, const void* ds, const void* dzp, const void* db, void* dy
) {
    size_t m = idx / (size_t)cfg.N;
    int n = (int)(idx % (size_t)cfg.N);
    double total = cfg.has_bias ? crt_read_as_double(db, cfg.dt_b, (size_t)n) : 0.0;
    const uint8_t* q_n = dq + (size_t)n * (size_t)cfg.n_blocks * (size_t)cfg.blob_size;
    size_t a_base = m * (size_t)cfg.K;
    double def_zp = (cfg.bits == 4) ? 8.0 : 128.0;
    size_t total_blks = (size_t)cfg.N * (size_t)cfg.n_blocks;
    size_t packed_cols = (size_t)((cfg.n_blocks + 1) / 2);

    for (int blk = 0; blk < cfg.n_blocks; ++blk) {
        int k0 = blk * cfg.block_size;
        int vk = (k0 + cfg.block_size <= cfg.K) ? cfg.block_size : (cfg.K - k0);
        const uint8_t* q_blk = q_n + (size_t)blk * (size_t)cfg.blob_size;
        double sc = crt_read_as_double(ds, cfg.dt_s, (size_t)n * (size_t)cfg.n_blocks + (size_t)blk);
        double zp = def_zp;
        if (cfg.has_zp && dzp && cfg.zp_size > 0) {
            if (cfg.bits == 4 && cfg.dt_zp == DTYPE_UINT8 && cfg.zp_size == (size_t)cfg.N * packed_cols && cfg.zp_size != total_blks) {
                uint8_t bv = ((const uint8_t*)dzp)[(size_t)n * packed_cols + (size_t)(blk >> 1)];
                zp = (double)((blk & 1) ? ((bv >> 4) & 0x0FU) : (bv & 0x0FU));
            } else {
                size_t zi = (size_t)n * (size_t)cfg.n_blocks + (size_t)blk;
                if (zi < cfg.zp_size) zp = crt_read_as_double(dzp, cfg.dt_zp, zi);
            }
        }
        double acc = 0.0;
        if (cfg.bits == 4) {
            for (int j = 0; j < vk; ++j) {
                uint8_t bv = q_blk[j >> 1];
                int qv = (j & 1) ? ((bv >> 4) & 0x0F) : (bv & 0x0F);
                acc += crt_read_as_double(da, cfg.dt_a, a_base + (size_t)(k0 + j)) * ((double)qv - zp);
            }
        } else {
            for (int j = 0; j < vk; ++j) {
                acc += crt_read_as_double(da, cfg.dt_a, a_base + (size_t)(k0 + j)) * ((double)q_blk[j] - zp);
            }
        }
        total += sc * acc;
    }
    crt_write_from_double(dy, cfg.dt_y, idx, total);
}

#if defined(__CUDACC__)
__global__ static void crt_nbits_kernel(
    size_t total, CrtNbitsCfg cfg,
    const void* da, const uint8_t* dq, const void* ds, const void* dzp, const void* db, void* dy
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx < total) crt_eval_nbits_cell(idx, cfg, da, dq, ds, dzp, db, dy);
}
#endif

extern "C" void matmul_nbits_forward(const Tensor* A, const Tensor* B_quant,
                                     const Tensor* scales, const Tensor* zero_points,
                                     const Tensor* bias, Tensor* Y,
                                     int K, int N, int block_size, int bits) {
    if (!A || !B_quant || !scales || !Y) return;
    if (!A->data || !B_quant->data || !scales->data || !Y->data) return;
    if (A->ndim < 1 || Y->ndim < 1 || K <= 0 || N <= 0 || block_size <= 0) return;
    if (bits != 4 && bits != 8) return;
    if (B_quant->dtype != DTYPE_UINT8) return;
    if (A->shape[A->ndim - 1] != K || Y->shape[Y->ndim - 1] != N) return;
    if (crt_is_q4k_superblock(B_quant, scales, zero_points, K, N, block_size, bits)) {
        matmul_nbits_q4k_forward(A, B_quant, scales, bias, Y, K, N);
        return;
    }
    if (crt_is_q3k_superblock(B_quant, scales, zero_points, K, N, block_size, bits)) {
        matmul_nbits_q3k_forward(A, B_quant, scales, bias, Y, K, N);
        return;
    }
    if (crt_is_iq4nl_block(B_quant, scales, zero_points, K, N, block_size, bits)) {
        matmul_nbits_iq4nl_forward(A, B_quant, scales, bias, Y, K, N);
        return;
    }

    size_t M = A->size / (size_t)K;
    if (M == 0 || Y->size != M * (size_t)N) return;
    int n_blocks = (K + block_size - 1) / block_size;
    int blob_size = (bits == 4) ? ((block_size + 1) / 2) : block_size;
    if (B_quant->size < (size_t)N * (size_t)n_blocks * (size_t)blob_size) return;
    if (scales->size < (size_t)N * (size_t)n_blocks) return;

    CrtNbitsCfg cfg{};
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

    if (crt_try_orin_tiled_nbits(ws, A, da, (const uint8_t*)dq, scales, ds, dzp, cfg.dt_zp, cfg.has_zp, cfg.zp_size, db, cfg.dt_b, cfg.has_bias, Y, dy, M, K, N, block_size, bits)) {
        crt_download_output(Y, dy);
        return;
    }
    size_t total = M * (size_t)N;
#if defined(__CUDACC__)
    cudaStream_t st = crt_llm_stream(ws);
    unsigned int blk = 256;
    unsigned int grd = (unsigned int)((total + blk - 1) / blk);
    crt_nbits_kernel<<<grd, blk, 0, st>>>(total, cfg, da, (const uint8_t*)dq, ds, dzp, db, dy);
#else
    for (size_t i = 0; i < total; ++i) crt_eval_nbits_cell(i, cfg, da, (const uint8_t*)dq, ds, dzp, db, dy);
#endif
    crt_download_output(Y, dy);
}

struct CrtGegluCfg {
    int dt_g;
    int dt_u;
    int dt_y;
    int approx;
    CrtShapeArr gs;
    CrtShapeArr us;
    CrtShapeArr ys;
};

CRT_HOST_DEVICE static void crt_eval_geglu(size_t idx, const CrtGegluCfg& cfg, const void* dg, const void* du, void* dy) {
    size_t gi = crt_bcast_offset(idx, cfg.ys, cfg.gs);
    size_t ui = crt_bcast_offset(idx, cfg.ys, cfg.us);
    double gv = crt_read_as_double(dg, cfg.dt_g, gi);
    double uv = crt_read_as_double(du, cfg.dt_u, ui);
    double gelu_v;
    if (cfg.approx == 1) {
        double inner = 0.7978845608028654 * (gv + 0.044715 * gv * gv * gv);
        gelu_v = 0.5 * gv * (1.0 + tanh(inner));
    } else {
        gelu_v = 0.5 * gv * (1.0 + erf(gv * 0.70710678118654752440));
    }
    crt_write_from_double(dy, cfg.dt_y, idx, gelu_v * uv);
}

#if defined(__CUDACC__)
__global__ static void crt_geglu_kernel(size_t total, CrtGegluCfg cfg, const void* dg, const void* du, void* dy) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx < total) crt_eval_geglu(idx, cfg, dg, du, dy);
}
#endif

extern "C" void geglu_forward(const Tensor* gate, const Tensor* up, Tensor* Y, int approximate) {
    if (!gate || !up || !Y || !gate->data || !up->data || !Y->data || Y->size == 0) return;
    CrtGegluCfg cfg{};
    cfg.dt_g = gate->dtype;
    cfg.dt_u = up->dtype;
    cfg.dt_y = Y->dtype;
    cfg.approx = approximate;
    cfg.gs = crt_make_shape(gate);
    cfg.us = crt_make_shape(up);
    cfg.ys = crt_make_shape(Y);

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dg = crt_upload_input(0, gate);
    const void* du = crt_upload_input(1, up);
    void* dy = crt_prepare_output(2, Y);
    if (!dg || !du || !dy) return;

#if defined(__CUDACC__)
    cudaStream_t st = crt_llm_stream(ws);
    unsigned int blk = 256;
    unsigned int grd = (unsigned int)((Y->size + blk - 1) / blk);
    crt_geglu_kernel<<<grd, blk, 0, st>>>(Y->size, cfg, dg, du, dy);
#else
    for (size_t i = 0; i < Y->size; ++i) crt_eval_geglu(i, cfg, dg, du, dy);
#endif
    crt_download_output(Y, dy);
}

struct CrtPagedAttnCfg {
    int rank;
    int B;
    int Q_H;
    int KV_H;
    int S_q;
    int D_h;
    int D_v;
    int num_blocks;
    int block_size;
    int max_blocks;
    int is_causal;
    int has_alibi;
    float eff_scale;
    float softcap;
    int dt_q;
    int dt_k;
    int dt_v;
    int dt_bt;
    int dt_cl;
    int dt_al;
    int dt_y;
};

CRT_HOST_DEVICE static inline size_t crt_paged_q_off(int rank, int b, int qh, int sq, int Q_H, int S_q, int D) {
    if (rank == 4) return (((size_t)b * (size_t)Q_H + (size_t)qh) * (size_t)S_q + (size_t)sq) * (size_t)D;
    return (((size_t)b * (size_t)S_q + (size_t)sq) * (size_t)Q_H + (size_t)qh) * (size_t)D;
}

CRT_HOST_DEVICE static void crt_eval_paged_attn(
    size_t tid, const CrtPagedAttnCfg& cfg,
    const void* dq, const void* dkc, const void* dvc, const void* dbt, const void* dcl, const void* dal, void* dy
) {
    int sq = (int)(tid % (size_t)cfg.S_q);
    size_t rem = tid / (size_t)cfg.S_q;
    int qh = (int)(rem % (size_t)cfg.Q_H);
    int b = (int)(rem / (size_t)cfg.Q_H);
    int kvh = qh / (cfg.Q_H / cfg.KV_H);

    size_t q_off = crt_paged_q_off(cfg.rank, b, qh, sq, cfg.Q_H, cfg.S_q, cfg.D_h);
    size_t y_off = crt_paged_q_off(cfg.rank, b, qh, sq, cfg.Q_H, cfg.S_q, cfg.D_v);
    int ctx_len = (int)crt_read_as_int64(dcl, cfg.dt_cl, (size_t)b);
    if (ctx_len <= 0 || cfg.D_v > 256) {
        for (int dv = 0; dv < cfg.D_v; ++dv) crt_write_from_double(dy, cfg.dt_y, y_off + (size_t)dv, 0.0);
        return;
    }

    int q_abs = (ctx_len >= cfg.S_q) ? (ctx_len - cfg.S_q + sq) : sq;
    int lim = cfg.is_causal ? (q_abs + 1) : ctx_len;
    if (lim > ctx_len) lim = ctx_len;
    if (lim <= 0) {
        for (int dv = 0; dv < cfg.D_v; ++dv) crt_write_from_double(dy, cfg.dt_y, y_off + (size_t)dv, 0.0);
        return;
    }

    double slope = cfg.has_alibi ? crt_read_as_double(dal, cfg.dt_al, (size_t)qh) : 0.0;
    double acc[256];
    for (int dv = 0; dv < cfg.D_v; ++dv) acc[dv] = 0.0;
    double m_i = -INFINITY, l_i = 0.0;

    int active_blks = (lim + cfg.block_size - 1) / cfg.block_size;
    if (active_blks > cfg.max_blocks) active_blks = cfg.max_blocks;

    for (int lb = 0; lb < active_blks; ++lb) {
        int pblk = (int)crt_read_as_int64(dbt, cfg.dt_bt, (size_t)b * (size_t)cfg.max_blocks + (size_t)lb);
        if (pblk < 0 || pblk >= cfg.num_blocks) continue;
        int t0 = lb * cfg.block_size;
        int tcnt = lim - t0;
        if (tcnt > cfg.block_size) tcnt = cfg.block_size;

        size_t kb = (((size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.block_size) * (size_t)cfg.D_h;
        size_t vb = (((size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.block_size) * (size_t)cfg.D_v;
        for (int bo = 0; bo < tcnt; ++bo) {
            double dot = 0.0;
            size_t ko = kb + (size_t)bo * (size_t)cfg.D_h;
            for (int d = 0; d < cfg.D_h; ++d) {
                dot += crt_read_as_double(dq, cfg.dt_q, q_off + (size_t)d) * crt_read_as_double(dkc, cfg.dt_k, ko + (size_t)d);
            }
            double sc = dot * (double)cfg.eff_scale;
            if (cfg.softcap > 0.0f) sc = (double)cfg.softcap * tanh(sc / (double)cfg.softcap);
            if (cfg.has_alibi) sc += slope * (double)((t0 + bo) - q_abs);

            double mn = (sc > m_i) ? sc : m_i;
            double al = isfinite(m_i) ? exp(m_i - mn) : 0.0;
            double p = exp(sc - mn);
            l_i = l_i * al + p;
            m_i = mn;

            size_t vo = vb + (size_t)bo * (size_t)cfg.D_v;
            for (int dv = 0; dv < cfg.D_v; ++dv) {
                acc[dv] = acc[dv] * al + p * crt_read_as_double(dvc, cfg.dt_v, vo + (size_t)dv);
            }
        }
    }
    double inv_l = (l_i > 0.0) ? (1.0 / l_i) : 0.0;
    for (int dv = 0; dv < cfg.D_v; ++dv) crt_write_from_double(dy, cfg.dt_y, y_off + (size_t)dv, acc[dv] * inv_l);
}

#if defined(__CUDACC__)
__global__ static void crt_paged_attn_kernel(
    size_t total, CrtPagedAttnCfg cfg,
    const void* dq, const void* dkc, const void* dvc, const void* dbt, const void* dcl, const void* dal, void* dy
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid < total) crt_eval_paged_attn(tid, cfg, dq, dkc, dvc, dbt, dcl, dal, dy);
}
#endif

extern "C" void paged_attention_forward(const Tensor* Q, const Tensor* key_cache,
                                        const Tensor* value_cache, const Tensor* block_tables,
                                        const Tensor* context_lens, const Tensor* alibi_slopes,
                                        Tensor* Y, int q_num_heads, int kv_num_heads,
                                        float scale, int is_causal, float softcap) {
    if (!Q || !key_cache || !value_cache || !block_tables || !context_lens || !Y) return;
    if (!Q->data || !key_cache->data || !value_cache->data || !block_tables->data || !context_lens->data || !Y->data) return;
    if ((Q->ndim != 3 && Q->ndim != 4) || key_cache->ndim != 4 || value_cache->ndim != 4) return;
    if (block_tables->ndim != 2 || context_lens->ndim != 1) return;

    CrtPagedAttnCfg cfg{};
    cfg.rank = Q->ndim;
    cfg.B = Q->shape[0];
    cfg.Q_H = (cfg.rank == 4) ? Q->shape[1] : q_num_heads;
    cfg.S_q = (cfg.rank == 4) ? Q->shape[2] : Q->shape[1];
    if (cfg.B <= 0 || cfg.Q_H <= 0 || cfg.S_q <= 0) return;
    cfg.D_h = (cfg.rank == 4) ? Q->shape[3] : (Q->shape[2] / cfg.Q_H);
    cfg.num_blocks = key_cache->shape[0];
    cfg.KV_H = key_cache->shape[1];
    cfg.block_size = key_cache->shape[2];
    cfg.D_v = value_cache->shape[3];
    if (kv_num_heads > 0 && cfg.KV_H != kv_num_heads) return;
    if (cfg.KV_H <= 0 || cfg.Q_H % cfg.KV_H != 0 || cfg.block_size <= 0 || cfg.D_h <= 0 || cfg.D_v <= 0) return;
    cfg.max_blocks = block_tables->shape[1];
    cfg.is_causal = is_causal;
    cfg.has_alibi = (alibi_slopes && alibi_slopes->data && alibi_slopes->size >= (size_t)cfg.Q_H) ? 1 : 0;
    cfg.eff_scale = (scale == 0.0f) ? (1.0f / sqrtf((float)cfg.D_h)) : scale;
    cfg.softcap = softcap;
    cfg.dt_q = Q->dtype;
    cfg.dt_k = key_cache->dtype;
    cfg.dt_v = value_cache->dtype;
    cfg.dt_bt = block_tables->dtype;
    cfg.dt_cl = context_lens->dtype;
    cfg.dt_al = cfg.has_alibi ? alibi_slopes->dtype : DTYPE_FLOAT32;
    cfg.dt_y = Y->dtype;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dq = crt_upload_input(0, Q);
    const void* dkc = crt_upload_input(1, key_cache);
    const void* dvc = crt_upload_input(2, value_cache);
    const void* dbt = crt_upload_input(3, block_tables);
    const void* dcl = crt_upload_input(4, context_lens);
    const void* dal = cfg.has_alibi ? crt_upload_input(5, alibi_slopes) : nullptr;
    void* dy = crt_prepare_output(6, Y);
    if (!dq || !dkc || !dvc || !dbt || !dcl || !dy) return;

    size_t total = (size_t)cfg.B * (size_t)cfg.Q_H * (size_t)cfg.S_q;
#if defined(__CUDACC__)
    cudaStream_t st = crt_llm_stream(ws);
    unsigned int blk = 128;
    unsigned int grd = (unsigned int)((total + blk - 1) / blk);
    crt_paged_attn_kernel<<<grd, blk, 0, st>>>(total, cfg, dq, dkc, dvc, dbt, dcl, dal, dy);
#else
    bool fast_pa = (
        !cfg.has_alibi && cfg.dt_q == DTYPE_FLOAT32 && cfg.dt_y == DTYPE_FLOAT32 &&
        (cfg.dt_k == DTYPE_FLOAT32 || cfg.dt_k == DTYPE_FLOAT16) &&
        cfg.dt_v == cfg.dt_k && cfg.D_v <= 256 && cfg.D_h <= 256
    );
    auto run_pa_range = [&](size_t s_i, size_t e_i) {
        if (fast_pa) {
            int grp = cfg.Q_H / cfg.KV_H;
            float k_vec[256], v_vec[256], acc[256], q_vec[256];
            for (size_t tid = s_i; tid < e_i; ++tid) {
                int sq = (int)(tid % (size_t)cfg.S_q);
                size_t rem = tid / (size_t)cfg.S_q;
                int qh = (int)(rem % (size_t)cfg.Q_H);
                int b = (int)(rem / (size_t)cfg.Q_H);
                int kvh = qh / grp;
                const float* qp = (const float*)dq + crt_paged_q_off(cfg.rank, b, qh, sq, cfg.Q_H, cfg.S_q, cfg.D_h);
                float* yp = (float*)dy + crt_paged_q_off(cfg.rank, b, qh, sq, cfg.Q_H, cfg.S_q, cfg.D_v);
                int ctx_len = (int)crt_read_as_int64(dcl, cfg.dt_cl, (size_t)b);
                if (ctx_len <= 0) {
                    for (int dv = 0; dv < cfg.D_v; ++dv) yp[dv] = 0.0f;
                    continue;
                }
                for (int d = 0; d < cfg.D_h; ++d) q_vec[d] = qp[d];
                for (int dv = 0; dv < cfg.D_v; ++dv) acc[dv] = 0.0f;
                int q_abs = (ctx_len >= cfg.S_q) ? (ctx_len - cfg.S_q + sq) : sq;
                int lim = cfg.is_causal ? std::min(ctx_len, q_abs + 1) : ctx_len;
                int active_blks = std::min(cfg.max_blocks, (lim + cfg.block_size - 1) / cfg.block_size);
                float m_i = -INFINITY, l_i = 0.0f;
                for (int lb = 0; lb < active_blks; ++lb) {
                    int pblk = (int)crt_read_as_int64(dbt, cfg.dt_bt, (size_t)b * (size_t)cfg.max_blocks + (size_t)lb);
                    if (pblk < 0 || pblk >= cfg.num_blocks) continue;
                    int tcnt = std::min(cfg.block_size, lim - lb * cfg.block_size);
                    size_t kb = (((size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.block_size) * (size_t)cfg.D_h;
                    size_t vb = (((size_t)pblk * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.block_size) * (size_t)cfg.D_v;
                    for (int bo = 0; bo < tcnt; ++bo) {
                        float dot = 0.0f;
                        if (cfg.dt_k == DTYPE_FLOAT32) {
                            const float* kp = (const float*)dkc + kb + (size_t)bo * (size_t)cfg.D_h;
                            for (int d = 0; d < cfg.D_h; ++d) dot += q_vec[d] * kp[d];
                        } else {
                            const uint16_t* kp = (const uint16_t*)dkc + kb + (size_t)bo * (size_t)cfg.D_h;
                            for (int d = 0; d < cfg.D_h; ++d) { k_vec[d] = crt_f16_to_f32(kp[d]); dot += q_vec[d] * k_vec[d]; }
                        }
                        float sc = dot * cfg.eff_scale;
                        if (cfg.softcap > 0.0f) sc = cfg.softcap * tanhf(sc / cfg.softcap);
                        float mn = (sc > m_i) ? sc : m_i;
                        float al = isfinite(m_i) ? expf(m_i - mn) : 0.0f;
                        float p = expf(sc - mn);
                        l_i = l_i * al + p;
                        m_i = mn;
                        if (cfg.dt_v == DTYPE_FLOAT32) {
                            const float* vp = (const float*)dvc + vb + (size_t)bo * (size_t)cfg.D_v;
                            for (int dv = 0; dv < cfg.D_v; ++dv) acc[dv] = acc[dv] * al + p * vp[dv];
                        } else {
                            const uint16_t* vp = (const uint16_t*)dvc + vb + (size_t)bo * (size_t)cfg.D_v;
                            for (int dv = 0; dv < cfg.D_v; ++dv) { v_vec[dv] = crt_f16_to_f32(vp[dv]); acc[dv] = acc[dv] * al + p * v_vec[dv]; }
                        }
                    }
                }
                float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                for (int dv = 0; dv < cfg.D_v; ++dv) yp[dv] = acc[dv] * inv_l;
            }
        } else {
            for (size_t i = s_i; i < e_i; ++i) crt_eval_paged_attn(i, cfg, dq, dkc, dvc, dbt, dcl, dal, dy);
        }
    };
    if (total >= 4U && cfg.max_blocks >= 8) {
        unsigned int hw = std::thread::hardware_concurrency();
        size_t nw = std::min<size_t>(total, std::min<size_t>(8U, hw > 0 ? (size_t)hw : 4U));
        if (nw > 1U) {
            std::vector<std::jthread> workers;
            workers.reserve(nw - 1U);
            size_t chunk = (total + nw - 1U) / nw;
            for (size_t w = 0; w < nw - 1U; ++w) {
                size_t s = w * chunk, e = std::min(total, s + chunk);
                if (s >= e) break;
                workers.emplace_back([s, e, &run_pa_range]() { run_pa_range(s, e); });
            }
            size_t sl = (nw - 1U) * chunk;
            if (sl < total) run_pa_range(sl, total);
        } else {
            run_pa_range(0, total);
        }
    } else {
        run_pa_range(0, total);
    }
#endif
    crt_download_output(Y, dy);
}

struct CrtQkvRopeCfg {
    int B;
    int S;
    int Q_H;
    int KV_H;
    int D;
    int total_cols;
    int rdim;
    int rhalf;
    int interleaved;
    int q_ndim;
    int k_ndim;
    int v_ndim;
    int dt_in;
    int dt_cos;
    int dt_sin;
    int dt_pos;
    int dt_q;
    int dt_k;
    int dt_v;
    int has_pos;
    CrtShapeArr cos_s;
    CrtShapeArr pos_s;
    size_t pos_total;
};

CRT_HOST_DEVICE static void crt_eval_qkv_rope(
    size_t tid, const CrtQkvRopeCfg& cfg,
    const void* din, const void* dcos, const void* dsin, const void* dpos,
    void* dq, void* dk, void* dv
) {
    int b = (int)(tid / (size_t)cfg.S);
    int s = (int)(tid % (size_t)cfg.S);
    int64_t pos = s;
    if (cfg.has_pos && dpos && cfg.pos_total > 0) {
        size_t pi = 0;
        if (cfg.pos_total == 1) pi = 0;
        else if (cfg.pos_s.ndim == 1) pi = (size_t)s;
        else if (cfg.pos_s.ndim == 2) {
            int pb = (cfg.pos_s.dims[0] == 1) ? 0 : b;
            int ps = (cfg.pos_s.dims[1] == 1) ? 0 : s;
            pi = (size_t)pb * (size_t)cfg.pos_s.dims[1] + (size_t)ps;
        } else pi = (size_t)b * (size_t)cfg.S + (size_t)s;
        if (pi >= cfg.pos_total) return;
        pos = crt_read_as_int64(dpos, cfg.dt_pos, pi);
        if (pos < 0) return;
    }
    size_t c_base = 0;
    if (cfg.cos_s.ndim == 3 && !cfg.has_pos) {
        int cb = (cfg.cos_s.dims[0] == 1) ? 0 : b;
        if (pos >= cfg.cos_s.dims[1]) return;
        c_base = ((size_t)cb * (size_t)cfg.cos_s.dims[1] + (size_t)pos) * (size_t)cfg.rhalf;
    } else {
        if (pos >= cfg.cos_s.dims[0]) return;
        c_base = (size_t)pos * (size_t)cfg.rhalf;
    }

    size_t in_row = ((size_t)b * (size_t)cfg.S + (size_t)s) * (size_t)cfg.total_cols;
    int q_cols = cfg.Q_H * cfg.D;
    int kv_cols = cfg.KV_H * cfg.D;

    for (int h = 0; h < cfg.Q_H; ++h) {
        size_t src = in_row + (size_t)h * (size_t)cfg.D;
        size_t dst = crt_paged_q_off(cfg.q_ndim, b, h, s, cfg.Q_H, cfg.S, cfg.D);
        for (int i = 0; i < cfg.rhalf; ++i) {
            double cv = crt_read_as_double(dcos, cfg.dt_cos, c_base + (size_t)i);
            double sv = crt_read_as_double(dsin, cfg.dt_sin, c_base + (size_t)i);
            size_t i0 = cfg.interleaved ? (size_t)(2 * i) : (size_t)i;
            size_t i1 = cfg.interleaved ? (size_t)(2 * i + 1) : (size_t)(i + cfg.rhalf);
            double x0 = crt_read_as_double(din, cfg.dt_in, src + i0);
            double x1 = crt_read_as_double(din, cfg.dt_in, src + i1);
            crt_write_from_double(dq, cfg.dt_q, dst + i0, x0 * cv - x1 * sv);
            crt_write_from_double(dq, cfg.dt_q, dst + i1, x0 * sv + x1 * cv);
        }
        for (int d = cfg.rdim; d < cfg.D; ++d) {
            crt_write_from_double(dq, cfg.dt_q, dst + (size_t)d, crt_read_as_double(din, cfg.dt_in, src + (size_t)d));
        }
    }
    for (int h = 0; h < cfg.KV_H; ++h) {
        size_t ks = in_row + (size_t)q_cols + (size_t)h * (size_t)cfg.D;
        size_t vs = in_row + (size_t)(q_cols + kv_cols) + (size_t)h * (size_t)cfg.D;
        size_t kd = crt_paged_q_off(cfg.k_ndim, b, h, s, cfg.KV_H, cfg.S, cfg.D);
        size_t vd = crt_paged_q_off(cfg.v_ndim, b, h, s, cfg.KV_H, cfg.S, cfg.D);
        for (int i = 0; i < cfg.rhalf; ++i) {
            double cv = crt_read_as_double(dcos, cfg.dt_cos, c_base + (size_t)i);
            double sv = crt_read_as_double(dsin, cfg.dt_sin, c_base + (size_t)i);
            size_t i0 = cfg.interleaved ? (size_t)(2 * i) : (size_t)i;
            size_t i1 = cfg.interleaved ? (size_t)(2 * i + 1) : (size_t)(i + cfg.rhalf);
            double x0 = crt_read_as_double(din, cfg.dt_in, ks + i0);
            double x1 = crt_read_as_double(din, cfg.dt_in, ks + i1);
            crt_write_from_double(dk, cfg.dt_k, kd + i0, x0 * cv - x1 * sv);
            crt_write_from_double(dk, cfg.dt_k, kd + i1, x0 * sv + x1 * cv);
        }
        for (int d = cfg.rdim; d < cfg.D; ++d) {
            crt_write_from_double(dk, cfg.dt_k, kd + (size_t)d, crt_read_as_double(din, cfg.dt_in, ks + (size_t)d));
        }
        for (int d = 0; d < cfg.D; ++d) {
            crt_write_from_double(dv, cfg.dt_v, vd + (size_t)d, crt_read_as_double(din, cfg.dt_in, vs + (size_t)d));
        }
    }
}

#if defined(__CUDACC__)
__global__ static void crt_qkv_rope_kernel(
    size_t total, CrtQkvRopeCfg cfg,
    const void* din, const void* dcos, const void* dsin, const void* dpos,
    void* dq, void* dk, void* dv
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid < total) crt_eval_qkv_rope(tid, cfg, din, dcos, dsin, dpos, dq, dk, dv);
}
#endif

extern "C" void qkv_rope_split_forward(const Tensor* qkv, const Tensor* cos_cache,
                                       const Tensor* sin_cache, const Tensor* position_ids,
                                       Tensor* Q_out, Tensor* K_out, Tensor* V_out,
                                       int q_num_heads, int kv_num_heads,
                                       int rotary_dim, int interleaved) {
    if (!qkv || !cos_cache || !sin_cache || !Q_out || !K_out || !V_out) return;
    if (!qkv->data || !cos_cache->data || !sin_cache->data || !Q_out->data || !K_out->data || !V_out->data) return;
    if (qkv->ndim != 3 || q_num_heads <= 0 || kv_num_heads <= 0) return;

    int B = qkv->shape[0];
    int S = qkv->shape[1];
    int total_cols = qkv->shape[2];
    int th = q_num_heads + 2 * kv_num_heads;
    if (B <= 0 || S <= 0 || total_cols <= 0 || total_cols % th != 0) return;
    int D = total_cols / th;
    int rdim = (rotary_dim > 0) ? rotary_dim : D;
    if (rdim <= 0 || rdim > D || (rdim & 1) != 0) return;

    CrtQkvRopeCfg cfg{};
    cfg.B = B;
    cfg.S = S;
    cfg.Q_H = q_num_heads;
    cfg.KV_H = kv_num_heads;
    cfg.D = D;
    cfg.total_cols = total_cols;
    cfg.rdim = rdim;
    cfg.rhalf = rdim / 2;
    cfg.interleaved = interleaved;
    cfg.q_ndim = Q_out->ndim;
    cfg.k_ndim = K_out->ndim;
    cfg.v_ndim = V_out->ndim;
    cfg.dt_in = qkv->dtype;
    cfg.dt_cos = cos_cache->dtype;
    cfg.dt_sin = sin_cache->dtype;
    cfg.has_pos = (position_ids && position_ids->data && position_ids->size > 0) ? 1 : 0;
    cfg.dt_pos = cfg.has_pos ? position_ids->dtype : DTYPE_INT64;
    cfg.dt_q = Q_out->dtype;
    cfg.dt_k = K_out->dtype;
    cfg.dt_v = V_out->dtype;
    cfg.cos_s = crt_make_shape(cos_cache);
    if (cfg.has_pos) {
        cfg.pos_s = crt_make_shape(position_ids);
        cfg.pos_total = position_ids->size;
    }

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, qkv);
    const void* dcos = crt_upload_input(1, cos_cache);
    const void* dsin = crt_upload_input(2, sin_cache);
    const void* dpos = cfg.has_pos ? crt_upload_input(3, position_ids) : nullptr;
    void* dq = crt_prepare_output(4, Q_out);
    void* dk = crt_prepare_output(5, K_out);
    void* dv = crt_prepare_output(6, V_out);
    if (!din || !dcos || !dsin || !dq || !dk || !dv) return;

    size_t total = (size_t)B * (size_t)S;
#if defined(__CUDACC__)
    cudaStream_t st = crt_llm_stream(ws);
    unsigned int blk = 128;
    unsigned int grd = (unsigned int)((total + blk - 1) / blk);
    crt_qkv_rope_kernel<<<grd, blk, 0, st>>>(total, cfg, din, dcos, dsin, dpos, dq, dk, dv);
#else
    for (size_t i = 0; i < total; ++i) crt_eval_qkv_rope(i, cfg, din, dcos, dsin, dpos, dq, dk, dv);
#endif
    crt_download_output(Q_out, dq);
    crt_download_output(K_out, dk);
    crt_download_output(V_out, dv);
}

struct CrtMoeCfg {
    size_t T;
    int D;
    int E;
    int I;
    int K_sel;
    int renorm;
    int scoring_mode;
    int has_shared;
    int I_shared;
    float scale_f;
    int dt_h;
    int dt_r;
    int dt_gu;
    int dt_dn;
    int dt_sgu;
    int dt_sdn;
    int dt_y;
};

CRT_HOST_DEVICE static void crt_eval_moe_token(
    size_t t, const CrtMoeCfg& cfg,
    const void* dh, const void* dr, const void* dgu, const void* ddn,
    const void* dsgu, const void* dsdn, void* dy
) {
    if (cfg.E > 256 || cfg.D > 4096) return;
    double scores[256];
    size_t rb = t * (size_t)cfg.E;
    if (cfg.scoring_mode == 1) {
        for (int e = 0; e < cfg.E; ++e) scores[e] = 1.0 / (1.0 + exp(-crt_read_as_double(dr, cfg.dt_r, rb + (size_t)e)));
    } else {
        double mx = -INFINITY, se = 0.0;
        for (int e = 0; e < cfg.E; ++e) {
            scores[e] = crt_read_as_double(dr, cfg.dt_r, rb + (size_t)e);
            if (scores[e] > mx) mx = scores[e];
        }
        for (int e = 0; e < cfg.E; ++e) {
            scores[e] = isfinite(mx) ? exp(scores[e] - mx) : 0.0;
            se += scores[e];
        }
        double inv = (se > 0.0) ? (1.0 / se) : 0.0;
        for (int e = 0; e < cfg.E; ++e) scores[e] *= inv;
    }

    int c_idx[64];
    double c_w[64];
    int ks = cfg.K_sel > 64 ? 64 : cfg.K_sel;
    double wsum = 0.0;
    for (int k = 0; k < ks; ++k) {
        int be = 0;
        double bv = -INFINITY;
        for (int e = 0; e < cfg.E; ++e) {
            if (scores[e] > bv) { bv = scores[e]; be = e; }
        }
        c_idx[k] = be;
        c_w[k] = bv;
        wsum += bv;
        scores[be] = -INFINITY;
    }
    if (cfg.renorm && wsum > 0.0) {
        for (int k = 0; k < ks; ++k) c_w[k] /= wsum;
    }

    double acc_y[4096];
    for (int d = 0; d < cfg.D; ++d) acc_y[d] = 0.0;
    size_t xo = t * (size_t)cfg.D;
    int two_I = 2 * cfg.I;
    size_t gu_st = (size_t)cfg.D * (size_t)two_I;
    size_t dn_st = (size_t)cfg.I * (size_t)cfg.D;

    for (int k = 0; k < ks; ++k) {
        double w = c_w[k] * (double)cfg.scale_f;
        if (w == 0.0) continue;
        size_t gub = (size_t)c_idx[k] * gu_st;
        size_t dnb = (size_t)c_idx[k] * dn_st;
        for (int i = 0; i < cfg.I; ++i) {
            double gs = 0.0, us = 0.0;
            for (int d = 0; d < cfg.D; ++d) {
                double xv = crt_read_as_double(dh, cfg.dt_h, xo + (size_t)d);
                size_t ro = gub + (size_t)d * (size_t)two_I;
                gs += xv * crt_read_as_double(dgu, cfg.dt_gu, ro + (size_t)i);
                us += xv * crt_read_as_double(dgu, cfg.dt_gu, ro + (size_t)(cfg.I + i));
            }
            double hv = (gs / (1.0 + exp(-gs))) * us * w;
            size_t dro = dnb + (size_t)i * (size_t)cfg.D;
            for (int d = 0; d < cfg.D; ++d) acc_y[d] += hv * crt_read_as_double(ddn, cfg.dt_dn, dro + (size_t)d);
        }
    }

    if (cfg.has_shared) {
        int stwo = 2 * cfg.I_shared;
        for (int i = 0; i < cfg.I_shared; ++i) {
            double gs = 0.0, us = 0.0;
            for (int d = 0; d < cfg.D; ++d) {
                double xv = crt_read_as_double(dh, cfg.dt_h, xo + (size_t)d);
                size_t ro = (size_t)d * (size_t)stwo;
                gs += xv * crt_read_as_double(dsgu, cfg.dt_sgu, ro + (size_t)i);
                us += xv * crt_read_as_double(dsgu, cfg.dt_sgu, ro + (size_t)(cfg.I_shared + i));
            }
            double hv = (gs / (1.0 + exp(-gs))) * us;
            size_t dro = (size_t)i * (size_t)cfg.D;
            for (int d = 0; d < cfg.D; ++d) acc_y[d] += hv * crt_read_as_double(dsdn, cfg.dt_sdn, dro + (size_t)d);
        }
    }

    for (int d = 0; d < cfg.D; ++d) crt_write_from_double(dy, cfg.dt_y, xo + (size_t)d, acc_y[d]);
}

#if defined(__CUDACC__)
__global__ static void crt_moe_kernel(
    size_t total, CrtMoeCfg cfg,
    const void* dh, const void* dr, const void* dgu, const void* ddn,
    const void* dsgu, const void* dsdn, void* dy
) {
    size_t t = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (t < total) crt_eval_moe_token(t, cfg, dh, dr, dgu, ddn, dsgu, dsdn, dy);
}
#endif

extern "C" void moe_ffn_forward(const Tensor* hidden_states, const Tensor* router_logits,
                                const Tensor* expert_gate_up, const Tensor* expert_down,
                                const Tensor* shared_gate_up, const Tensor* shared_down,
                                Tensor* Y, int top_k, int renorm, int scoring_mode,
                                float routed_scale) {
    if (!hidden_states || !router_logits || !expert_gate_up || !expert_down || !Y) return;
    if (!hidden_states->data || !router_logits->data || !expert_gate_up->data || !expert_down->data || !Y->data) return;
    if (hidden_states->ndim < 2 || router_logits->ndim < 2 || expert_gate_up->ndim != 3 || expert_down->ndim != 3) return;

    int D = hidden_states->shape[hidden_states->ndim - 1];
    int E = router_logits->shape[router_logits->ndim - 1];
    if (D <= 0 || E <= 0 || top_k <= 0) return;
    size_t T = hidden_states->size / (size_t)D;
    int two_I = expert_gate_up->shape[2];
    if (T == 0 || (two_I & 1) != 0) return;

    CrtMoeCfg cfg{};
    cfg.T = T;
    cfg.D = D;
    cfg.E = E;
    cfg.I = two_I / 2;
    cfg.K_sel = (top_k < E) ? top_k : E;
    cfg.renorm = renorm;
    cfg.scoring_mode = scoring_mode;
    cfg.has_shared = (shared_gate_up && shared_down && shared_gate_up->data && shared_down->data &&
                      shared_gate_up->ndim == 2 && shared_down->ndim == 2 &&
                      shared_gate_up->shape[0] == D && (shared_gate_up->shape[1] & 1) == 0) ? 1 : 0;
    cfg.I_shared = cfg.has_shared ? (shared_gate_up->shape[1] / 2) : 0;
    cfg.scale_f = (routed_scale == 0.0f) ? 1.0f : routed_scale;
    cfg.dt_h = hidden_states->dtype;
    cfg.dt_r = router_logits->dtype;
    cfg.dt_gu = expert_gate_up->dtype;
    cfg.dt_dn = expert_down->dtype;
    cfg.dt_sgu = cfg.has_shared ? shared_gate_up->dtype : DTYPE_FLOAT32;
    cfg.dt_sdn = cfg.has_shared ? shared_down->dtype : DTYPE_FLOAT32;
    cfg.dt_y = Y->dtype;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dh = crt_upload_input(0, hidden_states);
    const void* dr = crt_upload_input(1, router_logits);
    const void* dgu = crt_upload_input(2, expert_gate_up);
    const void* ddn = crt_upload_input(3, expert_down);
    const void* dsgu = cfg.has_shared ? crt_upload_input(4, shared_gate_up) : nullptr;
    const void* dsdn = cfg.has_shared ? crt_upload_input(5, shared_down) : nullptr;
    void* dy = crt_prepare_output(6, Y);
    if (!dh || !dr || !dgu || !ddn || !dy) return;

#if defined(__CUDACC__)
    cudaStream_t st = crt_llm_stream(ws);
    unsigned int blk = 64;
    unsigned int grd = (unsigned int)((T + blk - 1) / blk);
    crt_moe_kernel<<<grd, blk, 0, st>>>(T, cfg, dh, dr, dgu, ddn, dsgu, dsdn, dy);
#else
    for (size_t t = 0; t < T; ++t) crt_eval_moe_token(t, cfg, dh, dr, dgu, ddn, dsgu, dsdn, dy);
#endif
    crt_download_output(Y, dy);
}

extern "C" void llm_sample_logits_forward(const Tensor* logits, const Tensor* token_history,
                                          const Tensor* rng_uniform, Tensor* sampled_ids,
                                          int top_k, float temperature, float top_p,
                                          float min_p, float repetition_penalty,
                                          float presence_penalty, float frequency_penalty) {
    if (!logits || !sampled_ids || !logits->data || !sampled_ids->data) return;
    if (logits->ndim != 2 && logits->ndim != 3) return;
    int B = logits->shape[0];
    int S = (logits->ndim == 3) ? logits->shape[1] : 1;
    int V = logits->shape[logits->ndim - 1];
    if (B <= 0 || S <= 0 || V <= 0 || sampled_ids->size < (size_t)B) return;

    int has_hist = (token_history && token_history->data &&
                    token_history->ndim == 2 && token_history->shape[0] == B && token_history->shape[1] > 0) ? 1 : 0;
    int H = has_hist ? token_history->shape[1] : 0;
    int has_rng = (rng_uniform && rng_uniform->data && rng_uniform->size > 0) ? 1 : 0;

    std::vector<uint8_t> h_logits(logits->size * crt_dtype_bytes(logits->dtype));
    std::vector<uint8_t> h_hist(has_hist ? (token_history->size * crt_dtype_bytes(token_history->dtype)) : 1);
    std::vector<uint8_t> h_rng(has_rng ? (rng_uniform->size * crt_dtype_bytes(rng_uniform->dtype)) : 1);
    std::vector<uint8_t> h_out(sampled_ids->size * crt_dtype_bytes(sampled_ids->dtype), 0);

    {
        CrtWorkspace& ws = crt_workspace();
        std::lock_guard<std::mutex> lock(ws.mtx);
        if (ws.resident_dev_ptrs.count(logits->data)) {
            crt_raw_d2h(h_logits.data(), logits->data, h_logits.size());
        } else {
            memcpy(h_logits.data(), logits->data, h_logits.size());
        }
        if (has_hist) {
            if (ws.resident_dev_ptrs.count(token_history->data)) crt_raw_d2h(h_hist.data(), token_history->data, h_hist.size());
            else memcpy(h_hist.data(), token_history->data, h_hist.size());
        }
        if (has_rng) {
            if (ws.resident_dev_ptrs.count(rng_uniform->data)) crt_raw_d2h(h_rng.data(), rng_uniform->data, h_rng.size());
            else memcpy(h_rng.data(), rng_uniform->data, h_rng.size());
        }
    }

    for (int b = 0; b < B; ++b) {
        size_t ro = ((size_t)b * (size_t)S + (size_t)(S - 1)) * (size_t)V;
        std::vector<double> work((size_t)V);
        for (int v = 0; v < V; ++v) work[(size_t)v] = crt_read_as_double(h_logits.data(), logits->dtype, ro + (size_t)v);

        if (has_hist) {
            std::vector<int> cnt((size_t)V, 0);
            size_t hb = (size_t)b * (size_t)H;
            for (int h = 0; h < H; ++h) {
                int64_t tid = crt_read_as_int64(h_hist.data(), token_history->dtype, hb + (size_t)h);
                if (tid >= 0 && tid < (int64_t)V) cnt[(size_t)tid]++;
            }
            double rep = (repetition_penalty > 0.0f) ? (double)repetition_penalty : 1.0;
            for (int v = 0; v < V; ++v) {
                if (cnt[(size_t)v] > 0) {
                    if (rep != 1.0) work[(size_t)v] = (work[(size_t)v] > 0.0) ? (work[(size_t)v] / rep) : (work[(size_t)v] * rep);
                    work[(size_t)v] -= (double)presence_penalty + (double)frequency_penalty * (double)cnt[(size_t)v];
                }
            }
        }

        if (temperature <= 0.0f || top_k == 1) {
            int bi = 0;
            double bv = work[0];
            for (int v = 1; v < V; ++v) if (work[(size_t)v] > bv) { bv = work[(size_t)v]; bi = v; }
            crt_write_from_double(h_out.data(), sampled_ids->dtype, (size_t)b, (double)bi);
            continue;
        }

        double inv_t = 1.0 / (double)temperature, mx = -INFINITY;
        for (int v = 0; v < V; ++v) { work[(size_t)v] *= inv_t; if (work[(size_t)v] > mx) mx = work[(size_t)v]; }
        struct Pair { double p; int id; };
        std::vector<Pair> cands((size_t)V);
        double se = 0.0;
        for (int v = 0; v < V; ++v) {
            double ev = isfinite(mx) ? exp(work[(size_t)v] - mx) : 0.0;
            cands[(size_t)v] = {ev, v};
            se += ev;
        }
        double inv_s = (se > 0.0) ? (1.0 / se) : 0.0;
        for (int v = 0; v < V; ++v) cands[(size_t)v].p *= inv_s;
        std::sort(cands.begin(), cands.end(), [](const Pair& a, const Pair& b) {
            return (a.p != b.p) ? (a.p > b.p) : (a.id < b.id);
        });

        int kept = (top_k > 0 && top_k < V) ? top_k : V;
        if (min_p > 0.0f && kept > 1) {
            double th = cands[0].p * (double)min_p;
            int mk = 1;
            while (mk < kept && cands[(size_t)mk].p >= th) mk++;
            kept = mk;
        }
        if (top_p > 0.0f && top_p < 1.0f && kept > 1) {
            double cum = 0.0;
            int pk = 0;
            while (pk < kept) { cum += cands[(size_t)pk].p; pk++; if (cum >= (double)top_p) break; }
            kept = pk < 1 ? 1 : pk;
        }

        double ks = 0.0;
        for (int i = 0; i < kept; ++i) ks += cands[(size_t)i].p;
        double u = 0.0;
        if (has_rng) {
            size_t ri = ((size_t)b < rng_uniform->size) ? (size_t)b : 0;
            u = crt_read_as_double(h_rng.data(), rng_uniform->dtype, ri);
            if (u < 0.0) u = 0.0;
            if (u >= 1.0) u = 0.9999999403953552;
        }
        int chosen = cands[0].id;
        if (ks > 0.0) {
            double tgt = u * ks, ap = 0.0;
            chosen = cands[(size_t)(kept - 1)].id;
            for (int i = 0; i < kept; ++i) { ap += cands[(size_t)i].p; if (tgt < ap) { chosen = cands[(size_t)i].id; break; } }
        }
        crt_write_from_double(h_out.data(), sampled_ids->dtype, (size_t)b, (double)chosen);
    }

    {
        CrtWorkspace& ws = crt_workspace();
        std::lock_guard<std::mutex> lock(ws.mtx);
        if (ws.resident_dev_ptrs.count(sampled_ids->data)) {
            crt_raw_h2d(sampled_ids->data, h_out.data(), h_out.size());
        } else {
            memcpy(sampled_ids->data, h_out.data(), h_out.size());
        }
    }
}

extern "C" void llm_sample_logits_masked_forward(
    const Tensor* logits, const Tensor* token_history,
    const Tensor* rng_uniform, const uint32_t* allowed_bitmask, int bitmask_words,
    Tensor* sampled_ids, int top_k, float temperature, float top_p,
    float min_p, float repetition_penalty, float presence_penalty, float frequency_penalty
) {
    if (!allowed_bitmask || bitmask_words <= 0) {
        llm_sample_logits_forward(
            logits, token_history, rng_uniform, sampled_ids,
            top_k, temperature, top_p, min_p,
            repetition_penalty, presence_penalty, frequency_penalty
        );
        return;
    }
    if (!logits || !sampled_ids || !logits->data || !sampled_ids->data) return;
    if (logits->ndim != 2 && logits->ndim != 3) return;
    int B = logits->shape[0];
    int S = (logits->ndim == 3) ? logits->shape[1] : 1;
    int V = logits->shape[logits->ndim - 1];
    if (B <= 0 || S <= 0 || V <= 0 || sampled_ids->size < (size_t)B) return;

    int has_hist = (token_history && token_history->data && token_history->size > 0) ? 1 : 0;
    int H = has_hist ? ((token_history->ndim >= 2 && token_history->shape[0] == B) ? token_history->shape[1] : (int)token_history->size) : 0;
    int has_rng = (rng_uniform && rng_uniform->data && rng_uniform->size > 0) ? 1 : 0;

    std::vector<uint8_t> h_logits(logits->size * crt_dtype_bytes(logits->dtype));
    std::vector<uint8_t> h_hist(has_hist ? (token_history->size * crt_dtype_bytes(token_history->dtype)) : 1);
    std::vector<uint8_t> h_rng(has_rng ? (rng_uniform->size * crt_dtype_bytes(rng_uniform->dtype)) : 1);
    std::vector<uint8_t> h_out(sampled_ids->size * crt_dtype_bytes(sampled_ids->dtype), 0);

    {
        CrtWorkspace& ws = crt_workspace();
        std::lock_guard<std::mutex> lock(ws.mtx);
        if (ws.resident_dev_ptrs.count(logits->data)) crt_raw_d2h(h_logits.data(), logits->data, h_logits.size());
        else memcpy(h_logits.data(), logits->data, h_logits.size());
        if (has_hist) {
            if (ws.resident_dev_ptrs.count(token_history->data)) crt_raw_d2h(h_hist.data(), token_history->data, h_hist.size());
            else memcpy(h_hist.data(), token_history->data, h_hist.size());
        }
        if (has_rng) {
            if (ws.resident_dev_ptrs.count(rng_uniform->data)) crt_raw_d2h(h_rng.data(), rng_uniform->data, h_rng.size());
            else memcpy(h_rng.data(), rng_uniform->data, h_rng.size());
        }
    }

    auto mask_ok = [&](int v) -> bool {
        int w = v >> 5;
        return (w < bitmask_words) && (((allowed_bitmask[w] >> (v & 31)) & 1U) != 0U);
    };

    for (int b = 0; b < B; ++b) {
        size_t ro = ((size_t)b * (size_t)S + (size_t)(S - 1)) * (size_t)V;
        std::vector<double> work((size_t)V);
        for (int v = 0; v < V; ++v) work[(size_t)v] = crt_read_as_double(h_logits.data(), logits->dtype, ro + (size_t)v);

        if (has_hist && (repetition_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f)) {
            std::vector<int> cnt((size_t)V, 0);
            size_t hb = (token_history->ndim >= 2 && token_history->shape[0] == B) ? ((size_t)b * (size_t)H) : 0U;
            for (int h = 0; h < H; ++h) {
                int64_t tid = crt_read_as_int64(h_hist.data(), token_history->dtype, hb + (size_t)h);
                if (tid >= 0 && tid < (int64_t)V) cnt[(size_t)tid]++;
            }
            double rep = (repetition_penalty > 0.0f) ? (double)repetition_penalty : 1.0;
            for (int v = 0; v < V; ++v) {
                if (cnt[(size_t)v] > 0) {
                    if (rep != 1.0) work[(size_t)v] = (work[(size_t)v] > 0.0) ? (work[(size_t)v] / rep) : (work[(size_t)v] * rep);
                    work[(size_t)v] -= (double)presence_penalty + (double)frequency_penalty * (double)cnt[(size_t)v];
                }
            }
        }

        int allowed_cnt = 0;
        for (int v = 0; v < V; ++v) if (mask_ok(v)) allowed_cnt++;
        if (allowed_cnt > 0) {
            for (int v = 0; v < V; ++v) if (!mask_ok(v)) work[(size_t)v] = -INFINITY;
        }

        if (temperature <= 0.0f || top_k == 1) {
            int bi = 0;
            double bv = work[0];
            for (int v = 1; v < V; ++v) if (work[(size_t)v] > bv) { bv = work[(size_t)v]; bi = v; }
            crt_write_from_double(h_out.data(), sampled_ids->dtype, (size_t)b, (double)bi);
            continue;
        }

        double inv_t = 1.0 / (double)temperature, mx = -INFINITY;
        for (int v = 0; v < V; ++v) {
            if (isfinite(work[(size_t)v])) {
                work[(size_t)v] *= inv_t;
                if (work[(size_t)v] > mx) mx = work[(size_t)v];
            }
        }
        struct Pair { double p; int id; };
        std::vector<Pair> cands((size_t)V);
        double se = 0.0;
        for (int v = 0; v < V; ++v) {
            double ev = (isfinite(work[(size_t)v]) && isfinite(mx)) ? exp(work[(size_t)v] - mx) : 0.0;
            cands[(size_t)v] = {ev, v};
            se += ev;
        }
        double inv_s = (se > 0.0) ? (1.0 / se) : 0.0;
        for (int v = 0; v < V; ++v) cands[(size_t)v].p *= inv_s;
        std::sort(cands.begin(), cands.end(), [](const Pair& a, const Pair& b) {
            return (a.p != b.p) ? (a.p > b.p) : (a.id < b.id);
        });

        int kept = (top_k > 0 && top_k < V) ? top_k : V;
        if (allowed_cnt > 0 && kept > allowed_cnt) kept = allowed_cnt;
        if (min_p > 0.0f && kept > 1) {
            double th = cands[0].p * (double)min_p;
            int mk = 1;
            while (mk < kept && cands[(size_t)mk].p >= th) mk++;
            kept = mk;
        }
        if (top_p > 0.0f && top_p < 1.0f && kept > 1) {
            double cum = 0.0;
            int pk = 0;
            while (pk < kept) { cum += cands[(size_t)pk].p; pk++; if (cum >= (double)top_p) break; }
            kept = pk < 1 ? 1 : pk;
        }
        double ks = 0.0;
        for (int i = 0; i < kept; ++i) ks += cands[(size_t)i].p;
        double u = 0.0;
        if (has_rng) {
            size_t ri = ((size_t)b < rng_uniform->size) ? (size_t)b : 0;
            u = crt_read_as_double(h_rng.data(), rng_uniform->dtype, ri);
            if (u < 0.0) u = 0.0;
            if (u >= 1.0) u = 0.9999999403953552;
        }
        int chosen = cands[0].id;
        if (ks > 0.0) {
            double tgt = u * ks, ap = 0.0;
            chosen = cands[(size_t)(kept - 1)].id;
            for (int i = 0; i < kept; ++i) { ap += cands[(size_t)i].p; if (tgt < ap) { chosen = cands[(size_t)i].id; break; } }
        }
        crt_write_from_double(h_out.data(), sampled_ids->dtype, (size_t)b, (double)chosen);
    }

    {
        CrtWorkspace& ws = crt_workspace();
        std::lock_guard<std::mutex> lock(ws.mtx);
        if (ws.resident_dev_ptrs.count(sampled_ids->data)) crt_raw_h2d(sampled_ids->data, h_out.data(), h_out.size());
        else memcpy(sampled_ids->data, h_out.data(), h_out.size());
    }
}


#if defined(__CUDACC__)
CRT_GLOBAL static void crt_gated_act_split_kernel(
    size_t total, int D, int dt_in, int dt_out, int is_geglu, int approx, float alpha,
    const void* din, void* dout
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total) return;
    size_t r = idx / (size_t)D;
    int j = (int)(idx % (size_t)D);
    double g = crt_read_as_double(din, dt_in, r * (size_t)(2 * D) + (size_t)j);
    double u = crt_read_as_double(din, dt_in, r * (size_t)(2 * D) + (size_t)(D + j));
    double act = 0.0;
    if (is_geglu) {
        act = approx ? (0.5 * g * (1.0 + tanh(0.79788456080286535588 * (g + 0.044715 * g * g * g))))
                     : (0.5 * g * (1.0 + erf(g * 0.7071067811865475244)));
    } else {
        double z = (double)alpha * g;
        double sig = (z >= 0.0) ? (1.0 / (1.0 + exp(-z))) : (exp(z) / (1.0 + exp(z)));
        act = g * sig;
    }
    crt_write_from_double(dout, dt_out, idx, act * u);
}
#endif

extern "C" void gated_act_split_forward(const Tensor* gate_up, Tensor* out, int is_geglu, int approx, float alpha) {
    if (!gate_up || !out || !gate_up->data || !out->data || gate_up->ndim < 1) return;
    int two_d = gate_up->shape[gate_up->ndim - 1];
    if (two_d <= 0 || (two_d & 1) != 0) return;
    int D = two_d / 2;
    size_t rows = gate_up->size / (size_t)two_d;
    size_t total = rows * (size_t)D;
    if (out->size != total) return;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, gate_up);
    void* dout = crt_prepare_output(1, out);
    if (!din || !dout) return;

#if defined(__CUDACC__)
    unsigned int blk = 256;
    unsigned int grd = (unsigned int)((total + blk - 1) / blk);
    crt_gated_act_split_kernel<<<grd, blk, 0, ws.stream_ready ? ws.stream : 0>>>(
        total, D, (int)gate_up->dtype, (int)out->dtype, is_geglu, approx, alpha, din, dout
    );
#else
    for (size_t idx = 0; idx < total; ++idx) {
        size_t r = idx / (size_t)D;
        int j = (int)(idx % (size_t)D);
        double g = crt_read_as_double(din, (int)gate_up->dtype, r * (size_t)two_d + (size_t)j);
        double u = crt_read_as_double(din, (int)gate_up->dtype, r * (size_t)two_d + (size_t)(D + j));
        double act = 0.0;
        if (is_geglu) {
            act = approx ? (0.5 * g * (1.0 + tanh(0.79788456080286535588 * (g + 0.044715 * g * g * g))))
                         : (0.5 * g * (1.0 + erf(g * 0.7071067811865475244)));
        } else {
            double z = (double)alpha * g;
            double sig = (z >= 0.0) ? (1.0 / (1.0 + exp(-z))) : (exp(z) / (1.0 + exp(z)));
            act = g * sig;
        }
        crt_write_from_double(dout, (int)out->dtype, idx, act * u);
    }
#endif
    crt_download_output(out, dout);
}
