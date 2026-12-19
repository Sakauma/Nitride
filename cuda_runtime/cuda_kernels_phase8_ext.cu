#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cuda_runtime_internal.cuh"
#include "../tensor_ops/internal/ot_trt_c_shim.h"

#if defined(__CUDACC__)
static cudaStream_t crt_p8_stream(CrtWorkspace& ws) {
    if (!ws.stream_ready) {
        if (cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking) == cudaSuccess) {
            ws.stream_ready = true;
        }
    }
    return ws.stream;
}
#endif

struct CrtGatherQuantCfg {
    int vocab, K, block_size, bits, n_blocks, blob_sz;
    int dt_w, dt_sc, dt_zp, dt_idx, dt_out;
    int has_zp, zp_packed4;
};

CRT_HOST_DEVICE static void crt_eval_gather_quant(
    size_t tid, const CrtGatherQuantCfg& cfg,
    const void* dw, const void* dsc, const void* dzp, const void* didx, void* dout
) {
    size_t row = tid / (size_t)cfg.K;
    int k = (int)(tid % (size_t)cfg.K);
    int64_t idx = crt_read_as_int64(didx, cfg.dt_idx, row);
    if (idx < 0) idx += cfg.vocab;
    if (idx < 0 || idx >= cfg.vocab) {
        crt_write_from_double(dout, cfg.dt_out, tid, 0.0);
        return;
    }
    if (cfg.bits == 16) {
        double v = crt_read_as_double(dw, cfg.dt_w, (size_t)idx * (size_t)cfg.K + (size_t)k);
        crt_write_from_double(dout, cfg.dt_out, tid, v);
        return;
    }
    int blk = k / cfg.block_size;
    int off = k - blk * cfg.block_size;
    const uint8_t* qb = (const uint8_t*)dw + ((size_t)idx * (size_t)cfg.n_blocks + (size_t)blk) * (size_t)cfg.blob_sz;
    uint8_t qv = (cfg.bits == 4) ? ((off & 1) ? ((qb[off >> 1] >> 4) & 0x0F) : (qb[off >> 1] & 0x0F)) : qb[off];
    size_t sc_idx = (size_t)idx * (size_t)cfg.n_blocks + (size_t)blk;
    double sc = crt_read_as_double(dsc, cfg.dt_sc, sc_idx);
    double zv = (cfg.bits == 4) ? 8.0 : 128.0;
    if (cfg.has_zp) {
        if (cfg.zp_packed4) {
            uint8_t zb = ((const uint8_t*)dzp)[(size_t)idx * (size_t)((cfg.n_blocks + 1) / 2) + (size_t)(blk / 2)];
            zv = (double)((blk & 1) ? ((zb >> 4) & 0x0F) : (zb & 0x0F));
        } else {
            zv = crt_read_as_double(dzp, cfg.dt_zp, sc_idx);
        }
    }
    crt_write_from_double(dout, cfg.dt_out, tid, ((double)qv - zv) * sc);
}

#if defined(__CUDACC__)
__global__ static void crt_gather_quant_kernel(
    size_t total, CrtGatherQuantCfg cfg,
    const void* dw, const void* dsc, const void* dzp, const void* didx, void* dout
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid < total) crt_eval_gather_quant(tid, cfg, dw, dsc, dzp, didx, dout);
}
#endif

extern "C" void gather_block_quant_forward(
    const Tensor* weight_or_bquant, const Tensor* scales,
    const Tensor* zero_points, const Tensor* indices,
    Tensor* output, int K, int block_size, int bits
) {
    if (!weight_or_bquant || !indices || !output) return;
    if (!weight_or_bquant->data || !indices->data || !output->data || K <= 0) return;
    if (bits != 16 && ((bits != 4 && bits != 8) || block_size <= 0 || !scales || !scales->data)) return;

    CrtGatherQuantCfg cfg{};
    cfg.vocab = weight_or_bquant->shape[0];
    cfg.K = K;
    cfg.block_size = (block_size > 0) ? block_size : 1;
    cfg.bits = bits;
    cfg.n_blocks = (bits == 16) ? 1 : ((K + block_size - 1) / block_size);
    cfg.blob_sz = (bits == 4) ? ((block_size + 1) / 2) : block_size;
    cfg.dt_w = (int)weight_or_bquant->dtype;
    cfg.dt_sc = (scales && scales->data) ? (int)scales->dtype : DTYPE_FLOAT32;
    cfg.has_zp = (bits != 16 && zero_points && zero_points->data && zero_points->size > 0) ? 1 : 0;
    cfg.dt_zp = cfg.has_zp ? (int)zero_points->dtype : DTYPE_UINT8;
    cfg.zp_packed4 = (bits == 4 && cfg.has_zp && zero_points->dtype == DTYPE_UINT8 &&
                      zero_points->size == (size_t)cfg.vocab * (size_t)((cfg.n_blocks + 1) / 2) &&
                      zero_points->size != (size_t)cfg.vocab * (size_t)cfg.n_blocks) ? 1 : 0;
    cfg.dt_idx = (int)indices->dtype;
    cfg.dt_out = (int)output->dtype;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dw = crt_upload_input(0, weight_or_bquant);
    const void* dsc = (bits != 16 && scales) ? crt_upload_input(1, scales) : nullptr;
    const void* dzp = cfg.has_zp ? crt_upload_input(2, zero_points) : nullptr;
    const void* didx = crt_upload_input(3, indices);
    void* dout = crt_prepare_output(4, output);
    if (!dw || !didx || !dout || (bits != 16 && !dsc)) return;

    size_t total = output->size;
#if defined(__CUDACC__)
    cudaStream_t st = crt_p8_stream(ws);
    crt_gather_quant_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, st>>>(total, cfg, dw, dsc, dzp, didx, dout);
#else
    for (size_t i = 0; i < total; ++i) crt_eval_gather_quant(i, cfg, dw, dsc, dzp, didx, dout);
#endif
    crt_download_output(output, dout);
}

struct CrtMatMulTransBCfg {
    size_t M;
    int K, N, dt_a, dt_b, dt_bias, dt_y, has_bias;
};

CRT_HOST_DEVICE static void crt_eval_matmul_transb(
    size_t tid, const CrtMatMulTransBCfg& cfg,
    const void* da, const void* db, const void* dbias, void* dy
) {
    size_t m = tid / (size_t)cfg.N;
    int n = (int)(tid % (size_t)cfg.N);
    double acc = 0.0;
    size_t ao = m * (size_t)cfg.K;
    size_t bo = (size_t)n * (size_t)cfg.K;
    for (int k = 0; k < cfg.K; ++k) {
        acc += crt_read_as_double(da, cfg.dt_a, ao + (size_t)k) * crt_read_as_double(db, cfg.dt_b, bo + (size_t)k);
    }
    if (cfg.has_bias) acc += crt_read_as_double(dbias, cfg.dt_bias, (size_t)n);
    crt_write_from_double(dy, cfg.dt_y, tid, acc);
}

#if defined(__CUDACC__)
__global__ static void crt_matmul_transb_kernel(
    size_t total, CrtMatMulTransBCfg cfg,
    const void* da, const void* db, const void* dbias, void* dy
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid < total) crt_eval_matmul_transb(tid, cfg, da, db, dbias, dy);
}
#endif

extern "C" void matmul_transb_forward(const Tensor* A, const Tensor* B_nk, const Tensor* bias, Tensor* Y) {
    if (!A || !B_nk || !Y || !A->data || !B_nk->data || !Y->data) return;
    if (A->ndim < 2 || B_nk->ndim != 2 || Y->ndim < 2) return;
    int K = A->shape[A->ndim - 1];
    int N = B_nk->shape[0];
    if (K <= 0 || N <= 0 || B_nk->shape[1] != K || Y->shape[Y->ndim - 1] != N) return;
    size_t M = A->size / (size_t)K;
    if (Y->size != M * (size_t)N) return;

    CrtMatMulTransBCfg cfg{};
    cfg.M = M; cfg.K = K; cfg.N = N;
    cfg.dt_a = (int)A->dtype; cfg.dt_b = (int)B_nk->dtype; cfg.dt_y = (int)Y->dtype;
    cfg.has_bias = (bias && bias->data && bias->size >= (size_t)N) ? 1 : 0;
    cfg.dt_bias = cfg.has_bias ? (int)bias->dtype : DTYPE_FLOAT32;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* da = crt_upload_input(0, A);
    const void* db = crt_upload_input(1, B_nk);
    const void* dbias = cfg.has_bias ? crt_upload_input(2, bias) : nullptr;
    void* dy = crt_prepare_output(3, Y);
    if (!da || !db || !dy) return;

    size_t total = Y->size;
#if defined(__CUDACC__)
    cudaStream_t st = crt_p8_stream(ws);
    crt_matmul_transb_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, st>>>(total, cfg, da, db, dbias, dy);
#else
    for (size_t i = 0; i < total; ++i) crt_eval_matmul_transb(i, cfg, da, db, dbias, dy);
#endif
    crt_download_output(Y, dy);
}

struct CrtKvAppendI8Cfg {
    int rank, B, kv_h, past_seq, cur_seq, seq_stride, past_stride, dim, dt_cur, in_place;
    const int32_t* dev_cursor;
};

CRT_HOST_DEVICE static void crt_eval_kv_append_i8(
    size_t tid, const CrtKvAppendI8Cfg& cfg,
    const int8_t* dpq, const float* dps, const void* dcur,
    int8_t* dnq, float* dns
) {
    int eff_past = (cfg.in_place && cfg.dev_cursor) ? cfg.dev_cursor[0] : cfg.past_seq;
    int span_seq = cfg.in_place ? cfg.cur_seq : (eff_past + cfg.cur_seq);
    int s_rel = (int)(tid % (size_t)span_seq);
    size_t rem = tid / (size_t)span_seq;
    int kh = (int)(rem % (size_t)cfg.kv_h);
    int b = (int)(rem / (size_t)cfg.kv_h);

    int t = cfg.in_place ? (eff_past + s_rel) : s_rel;
    size_t dst_idx = ((size_t)b * (size_t)cfg.kv_h + (size_t)kh) * (size_t)cfg.seq_stride + (size_t)t;
    if (t < eff_past && dpq && dps) {
        size_t src_idx = ((size_t)b * (size_t)cfg.kv_h + (size_t)kh) * (size_t)cfg.past_stride + (size_t)t;
        dns[dst_idx] = dps[src_idx];
        for (int d = 0; d < cfg.dim; ++d) {
            dnq[dst_idx * (size_t)cfg.dim + (size_t)d] = dpq[src_idx * (size_t)cfg.dim + (size_t)d];
        }
        return;
    }
    int s = t - eff_past;
    if (s < 0 || s >= cfg.cur_seq) return;
    size_t src_off = (cfg.rank == 4)
        ? ((((size_t)b * (size_t)cfg.kv_h + (size_t)kh) * (size_t)cfg.cur_seq + (size_t)s) * (size_t)cfg.dim)
        : ((((size_t)b * (size_t)cfg.cur_seq + (size_t)s) * (size_t)cfg.kv_h + (size_t)kh) * (size_t)cfg.dim);
    float amax = 0.0f;
    for (int d = 0; d < cfg.dim; ++d) {
        float v = (float)crt_read_as_double(dcur, cfg.dt_cur, src_off + (size_t)d);
        float av = fabsf(v);
        if (av > amax) amax = av;
    }
    float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    float inv = 1.0f / sc;
    dns[dst_idx] = sc;
    for (int d = 0; d < cfg.dim; ++d) {
        float v = (float)crt_read_as_double(dcur, cfg.dt_cur, src_off + (size_t)d);
        int q = (int)lrintf(v * inv);
        dnq[dst_idx * (size_t)cfg.dim + (size_t)d] = (int8_t)(q < -127 ? -127 : (q > 127 ? 127 : q));
    }
}

#if defined(__CUDACC__)
__global__ static void crt_kv_append_i8_kernel(
    size_t total, CrtKvAppendI8Cfg cfg,
    const int8_t* dpq, const float* dps, const void* dcur,
    int8_t* dnq, float* dns
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid < total) crt_eval_kv_append_i8(tid, cfg, dpq, dps, dcur, dnq, dns);
}
#endif

extern "C" void flash_attention_kv_quant_strided_forward(
    const Tensor* Q, const Tensor* K, const Tensor* V, const Tensor* attn_bias,
    const Tensor* past_k_i8, const Tensor* past_v_i8,
    const Tensor* past_ks, const Tensor* past_vs,
    Tensor* Y, Tensor* pres_k_i8, Tensor* pres_v_i8,
    Tensor* pres_ks, Tensor* pres_vs,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal, int window_size, float softcap, int kv_seq_stride
) {
    if (!Q || !K || !V || !Y || !pres_k_i8 || !pres_v_i8 || !pres_ks || !pres_vs) return;
    if (!Q->data || !K->data || !V->data || !Y->data || !pres_k_i8->data || !pres_v_i8->data || !pres_ks->data || !pres_vs->data) return;
    int rank = Q->ndim;
    int B = Q->shape[0];
    int qh = (rank == 4) ? Q->shape[1] : q_num_heads;
    int kvh = (rank == 4) ? K->shape[1] : kv_num_heads;
    if (B <= 0 || qh <= 0 || kvh <= 0 || (qh % kvh) != 0) return;
    int cur_seq = (rank == 4) ? K->shape[2] : K->shape[1];
    int hd = (rank == 4) ? Q->shape[3] : (Q->shape[2] / qh);
    int vd = (rank == 4) ? V->shape[3] : (V->shape[2] / kvh);
    int past_seq = (past_k_i8 && past_k_i8->data && past_k_i8->ndim == 4) ? past_k_i8->shape[2] : 0;
    int tot_seq = past_seq + cur_seq;
    if (tot_seq <= 0) return;
    int seq_stride = (kv_seq_stride >= tot_seq) ? kv_seq_stride : tot_seq;
    int past_stride = (kv_seq_stride >= past_seq && kv_seq_stride > 0) ? kv_seq_stride : past_seq;

    {
        CrtWorkspace& ws = crt_workspace();
        std::lock_guard<std::mutex> lock(ws.mtx);
        int has_p = ((past_seq > 0 || g_crt_active_dev_seq_cursor != nullptr) && past_k_i8 && past_k_i8->data && past_ks && past_ks->data) ? 1 : 0;

        const int8_t* dpk = has_p ? (const int8_t*)crt_upload_input(0, past_k_i8) : nullptr;
        const float* dpks = has_p ? (const float*)crt_upload_input(1, past_ks) : nullptr;
        const void* dck = crt_upload_input(2, K);
        int8_t* dnk = (int8_t*)crt_prepare_output(3, pres_k_i8);
        float* dnks = (float*)crt_prepare_output(4, pres_ks);
        int k_inp = (dpk == dnk && dpks == dnks && seq_stride == past_stride) ? 1 : 0;
        int k_span = k_inp ? cur_seq : tot_seq;
        CrtKvAppendI8Cfg kcfg{rank, B, kvh, past_seq, cur_seq, seq_stride, past_stride, hd, (int)K->dtype, k_inp, g_crt_active_dev_seq_cursor};
        size_t total_k = (size_t)B * (size_t)kvh * (size_t)k_span;
        if (dck && dnk && dnks && total_k > 0) {
#if defined(__CUDACC__)
            cudaStream_t st = crt_p8_stream(ws);
            crt_kv_append_i8_kernel<<<(unsigned int)((total_k + 127) / 128), 128, 0, st>>>(total_k, kcfg, dpk, dpks, dck, dnk, dnks);
#else
            for (size_t i = 0; i < total_k; ++i) crt_eval_kv_append_i8(i, kcfg, dpk, dpks, dck, dnk, dnks);
#endif
            crt_download_output(pres_k_i8, dnk);
            crt_download_output(pres_ks, dnks);
        }

        int has_pv = ((past_seq > 0 || g_crt_active_dev_seq_cursor != nullptr) && past_v_i8 && past_v_i8->data && past_vs && past_vs->data) ? 1 : 0;
        const int8_t* dpv = has_pv ? (const int8_t*)crt_upload_input(5, past_v_i8) : nullptr;
        const float* dpvs = has_pv ? (const float*)crt_upload_input(6, past_vs) : nullptr;
        const void* dcv = crt_upload_input(7, V);
        int8_t* dnv = (int8_t*)crt_prepare_output(8, pres_v_i8);
        float* dnvs = (float*)crt_prepare_output(9, pres_vs);
        int v_inp = (dpv == dnv && dpvs == dnvs && seq_stride == past_stride) ? 1 : 0;
        int v_span = v_inp ? cur_seq : tot_seq;
        CrtKvAppendI8Cfg vcfg{rank, B, kvh, past_seq, cur_seq, seq_stride, past_stride, vd, (int)V->dtype, v_inp, g_crt_active_dev_seq_cursor};
        size_t total_v = (size_t)B * (size_t)kvh * (size_t)v_span;
        if (dcv && dnv && dnvs && total_v > 0) {
#if defined(__CUDACC__)
            cudaStream_t st = crt_p8_stream(ws);
            crt_kv_append_i8_kernel<<<(unsigned int)((total_v + 127) / 128), 128, 0, st>>>(total_v, vcfg, dpv, dpvs, dcv, dnv, dnvs);
#else
            for (size_t i = 0; i < total_v; ++i) crt_eval_kv_append_i8(i, vcfg, dpv, dpvs, dcv, dnv, dnvs);
#endif
            crt_download_output(pres_v_i8, dnv);
            crt_download_output(pres_vs, dnvs);
        }
    }

    Tensor k_sc_view = *pres_ks;
    Tensor v_sc_view = *pres_vs;
    int sc_shp[3] = {B, kvh, seq_stride};
    k_sc_view.ndim = 3; k_sc_view.shape = sc_shp; k_sc_view.size = (size_t)B * (size_t)kvh * (size_t)seq_stride;
    v_sc_view.ndim = 3; v_sc_view.shape = sc_shp; v_sc_view.size = k_sc_view.size;
    quantized_kv_attention_strided_forward(Q, pres_k_i8, pres_v_i8, &k_sc_view, &v_sc_view, attn_bias, Y, qh, kvh, scale, is_causal, window_size, softcap, seq_stride);
}

extern "C" void flash_attention_kv_quant_forward(
    const Tensor* Q, const Tensor* K, const Tensor* V, const Tensor* attn_bias,
    const Tensor* past_k_i8, const Tensor* past_v_i8,
    const Tensor* past_ks, const Tensor* past_vs,
    Tensor* Y, Tensor* pres_k_i8, Tensor* pres_v_i8,
    Tensor* pres_ks, Tensor* pres_vs,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal, int window_size, float softcap
) {
    flash_attention_kv_quant_strided_forward(
        Q, K, V, attn_bias, past_k_i8, past_v_i8, past_ks, past_vs,
        Y, pres_k_i8, pres_v_i8, pres_ks, pres_vs,
        q_num_heads, kv_num_heads, scale, is_causal, window_size, softcap, 0
    );
}

struct TrtCudaCachedSession {
    const void* blob_key;
    size_t blob_size;
    void* session;
};

static char g_cuda_trt_shim[512] = {0};
static char g_cuda_trt_plug[512] = {0};
static void* g_cuda_trt_dl = nullptr;
static ot_trt_create_fn g_c_trt_create = nullptr;
static ot_trt_execute_fn g_c_trt_exec = nullptr;
static ot_trt_execute_stream_fn g_c_trt_exec_stream = nullptr;
static ot_trt_destroy_fn g_c_trt_destroy = nullptr;
static TrtCudaCachedSession g_cuda_trt_sessions[32];
static int g_num_cuda_trt_sessions = 0;

extern "C" void otplan_set_trt_shim_path(const char* shim_so_path, const char* plugin_so_path) {
    if (shim_so_path) {
        size_t n = strlen(shim_so_path);
        if (n >= sizeof(g_cuda_trt_shim)) n = sizeof(g_cuda_trt_shim) - 1;
        if (strncmp(g_cuda_trt_shim, shim_so_path, n) != 0 || g_cuda_trt_shim[n] != 0) {
            for (int i = 0; i < g_num_cuda_trt_sessions; ++i) {
                if (g_c_trt_destroy && g_cuda_trt_sessions[i].session) g_c_trt_destroy(g_cuda_trt_sessions[i].session);
            }
            g_num_cuda_trt_sessions = 0;
            if (g_cuda_trt_dl) { dlclose(g_cuda_trt_dl); g_cuda_trt_dl = nullptr; }
            g_c_trt_create = nullptr; g_c_trt_exec = nullptr; g_c_trt_exec_stream = nullptr; g_c_trt_destroy = nullptr;
            memcpy(g_cuda_trt_shim, shim_so_path, n);
            g_cuda_trt_shim[n] = 0;
        }
    }
    if (plugin_so_path) {
        size_t n = strlen(plugin_so_path);
        if (n >= sizeof(g_cuda_trt_plug)) n = sizeof(g_cuda_trt_plug) - 1;
        memcpy(g_cuda_trt_plug, plugin_so_path, n);
        g_cuda_trt_plug[n] = 0;
    }
}

extern "C" int trt_engine_step_forward(const Tensor* engine_blob, const Tensor* const* inputs,
                                       int num_inputs, Tensor* const* outputs, int num_outputs) {
    if (!engine_blob || !engine_blob->data || engine_blob->size == 0) return 0;
    if (!g_c_trt_create) {
        const char* cand = g_cuda_trt_shim[0] ? g_cuda_trt_shim : getenv("OT_TRT_SHIM_LIB");
        if (!cand || !cand[0]) cand = "libot_trt_c_shim.so";
        g_cuda_trt_dl = dlopen(cand, RTLD_NOW | RTLD_LOCAL);
        if (!g_cuda_trt_dl) return 0;
        g_c_trt_create = (ot_trt_create_fn)dlsym(g_cuda_trt_dl, "ot_trt_create_session");
        g_c_trt_exec = (ot_trt_execute_fn)dlsym(g_cuda_trt_dl, "ot_trt_execute");
        g_c_trt_exec_stream = (ot_trt_execute_stream_fn)dlsym(g_cuda_trt_dl, "ot_trt_execute_on_stream");
        g_c_trt_destroy = (ot_trt_destroy_fn)dlsym(g_cuda_trt_dl, "ot_trt_destroy_session");
        if (!g_c_trt_create || !g_c_trt_exec || !g_c_trt_destroy) {
            dlclose(g_cuda_trt_dl);
            g_cuda_trt_dl = nullptr;
            g_c_trt_create = nullptr; g_c_trt_exec = nullptr; g_c_trt_exec_stream = nullptr; g_c_trt_destroy = nullptr;
            return 0;
        }
    }

    void* sess = nullptr;
    for (int i = 0; i < g_num_cuda_trt_sessions; ++i) {
        if (g_cuda_trt_sessions[i].blob_key == engine_blob->data && g_cuda_trt_sessions[i].blob_size == engine_blob->size) {
            sess = g_cuda_trt_sessions[i].session;
            break;
        }
    }
    void* shared_stream = nullptr;
    int all_resident = 1;
    if (!sess) {
        std::vector<uint8_t> h_blob(engine_blob->size);
        const void* blob_ptr = engine_blob->data;
        {
            CrtWorkspace& ws = crt_workspace();
            std::lock_guard<std::mutex> lock(ws.mtx);
            if (ws.resident_dev_ptrs.find(engine_blob->data) != ws.resident_dev_ptrs.end()) {
#if defined(__CUDACC__)
                cudaMemcpy(h_blob.data(), engine_blob->data, engine_blob->size, cudaMemcpyDeviceToHost);
#else
                memcpy(h_blob.data(), engine_blob->data, engine_blob->size);
#endif
                blob_ptr = h_blob.data();
            }
        }
        const char* plug = g_cuda_trt_plug[0] ? g_cuda_trt_plug : getenv("OT_TRT_PLUGIN_LIB");
        sess = g_c_trt_create(blob_ptr, engine_blob->size, plug);
        if (!sess) return 0;
        if (g_num_cuda_trt_sessions < 32) {
            g_cuda_trt_sessions[g_num_cuda_trt_sessions].blob_key = engine_blob->data;
            g_cuda_trt_sessions[g_num_cuda_trt_sessions].blob_size = engine_blob->size;
            g_cuda_trt_sessions[g_num_cuda_trt_sessions].session = sess;
            g_num_cuda_trt_sessions++;
        }
    }

    {
        CrtWorkspace& ws = crt_workspace();
        std::lock_guard<std::mutex> lock(ws.mtx);
#if defined(__CUDACC__)
        shared_stream = (void*)crt_p8_stream(ws);
#endif
        for (int i = 0; i < num_inputs; ++i) {
            if (!inputs[i] || ws.resident_dev_ptrs.find(inputs[i]->data) == ws.resident_dev_ptrs.end()) all_resident = 0;
        }
        for (int o = 0; o < num_outputs; ++o) {
            if (!outputs[o] || ws.resident_dev_ptrs.find(outputs[o]->data) == ws.resident_dev_ptrs.end()) all_resident = 0;
        }
    }

    const void* in_ptrs[12];
    int in_ndims[12], in_dtypes[12];
    const int* in_shapes[12];
    for (int i = 0; i < num_inputs; ++i) {
        if (!inputs[i] || !inputs[i]->data) return 0;
        in_ptrs[i] = inputs[i]->data;
        in_ndims[i] = inputs[i]->ndim;
        in_shapes[i] = inputs[i]->shape;
        in_dtypes[i] = (int)inputs[i]->dtype;
    }
    void* out_ptrs[8];
    int out_ndims[8], out_dtypes[8];
    const int* out_shapes[8];
    for (int o = 0; o < num_outputs; ++o) {
        if (!outputs[o] || !outputs[o]->data) return 0;
        out_ptrs[o] = outputs[o]->data;
        out_ndims[o] = outputs[o]->ndim;
        out_shapes[o] = outputs[o]->shape;
        out_dtypes[o] = (int)outputs[o]->dtype;
    }

    int ok = 0;
    if (g_c_trt_exec_stream) {
        ok = g_c_trt_exec_stream(
            sess, num_inputs, in_ptrs, in_ndims, in_shapes, in_dtypes,
            num_outputs, out_ptrs, out_ndims, out_shapes, out_dtypes,
            shared_stream, all_resident ? 0 : 1
        );
    } else {
        ok = g_c_trt_exec(
            sess, num_inputs, in_ptrs, in_ndims, in_shapes, in_dtypes,
            num_outputs, out_ptrs, out_ndims, out_shapes, out_dtypes
        );
    }
    int cached = 0;
    for (int i = 0; i < g_num_cuda_trt_sessions; ++i) {
        if (g_cuda_trt_sessions[i].session == sess) { cached = 1; break; }
    }
    if (!cached) g_c_trt_destroy(sess);
    return ok;
}
