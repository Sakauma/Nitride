#include <stdio.h>
#include <omp.h>
#include <vector>
#include "cuda_runtime_internal.cuh"
#include "../tensor_ops/internal/otbpe_format.h"
#include "../tensor_ops/internal/qwen_vl_common.h"

#if defined(__CUDACC__)
static cudaStream_t crt_vlm_stream(CrtWorkspace& ws) {
    if (!ws.stream_ready) {
        if (cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking) == cudaSuccess) {
            ws.stream_ready = true;
        }
    }
    return ws.stream;
}
#endif

struct CrtPatchCfg {
    int B, C, H, W, gh, gw, npatches, patch_h, patch_w, patch_dim, D;
    int w_is_conv, has_bias, has_pos, pos_batched, norm_ln;
    int dt_img, dt_w, dt_b, dt_p, dt_y;
};

CRT_HOST_DEVICE static void crt_eval_patch_embed(
    size_t tid, const CrtPatchCfg& cfg,
    const void* dimg, const void* dw, const void* db, const void* dp, void* dy
) {
    if (cfg.D > 4096) return;
    int b = (int)(tid / (size_t)cfg.npatches);
    int p = (int)(tid % (size_t)cfg.npatches);
    int py = (p / cfg.gw) * cfg.patch_h;
    int px = (p % cfg.gw) * cfg.patch_w;
    size_t ob = ((size_t)b * (size_t)cfg.npatches + (size_t)p) * (size_t)cfg.D;
    size_t pb = ((size_t)(cfg.pos_batched ? b : 0) * (size_t)cfg.npatches + (size_t)p) * (size_t)cfg.D;

    double row[4096];
    for (int d = 0; d < cfg.D; ++d) {
        double sum = cfg.has_bias ? crt_read_as_double(db, cfg.dt_b, (size_t)d) : 0.0;
        int ki = 0;
        for (int c = 0; c < cfg.C; ++c) {
            size_t co = ((size_t)b * (size_t)cfg.C + (size_t)c) * (size_t)cfg.H * (size_t)cfg.W;
            for (int kh = 0; kh < cfg.patch_h; ++kh) {
                size_t ro = co + (size_t)(py + kh) * (size_t)cfg.W + (size_t)px;
                for (int kw = 0; kw < cfg.patch_w; ++kw) {
                    size_t wi = cfg.w_is_conv ? ((size_t)d * (size_t)cfg.patch_dim + (size_t)ki)
                                              : ((size_t)ki * (size_t)cfg.D + (size_t)d);
                    sum += crt_read_as_double(dimg, cfg.dt_img, ro + (size_t)kw) * crt_read_as_double(dw, cfg.dt_w, wi);
                    ki++;
                }
            }
        }
        if (cfg.has_pos) sum += crt_read_as_double(dp, cfg.dt_p, pb + (size_t)d);
        row[d] = sum;
    }

    if (cfg.norm_ln) {
        double mn = 0.0;
        for (int d = 0; d < cfg.D; ++d) mn += row[d];
        mn /= (double)cfg.D;
        double vr = 0.0;
        for (int d = 0; d < cfg.D; ++d) { double df = row[d] - mn; vr += df * df; }
        double inv = 1.0 / sqrt(vr / (double)cfg.D + 1e-6);
        for (int d = 0; d < cfg.D; ++d) row[d] = (row[d] - mn) * inv;
    }
    for (int d = 0; d < cfg.D; ++d) crt_write_from_double(dy, cfg.dt_y, ob + (size_t)d, row[d]);
}

#if defined(__CUDACC__)
__global__ static void crt_patch_kernel(
    size_t total, CrtPatchCfg cfg, const void* dimg, const void* dw, const void* db, const void* dp, void* dy
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid < total) crt_eval_patch_embed(tid, cfg, dimg, dw, db, dp, dy);
}
#endif

extern "C" void vision_patch_embed_forward(const Tensor* image, const Tensor* patch_weight,
                                           const Tensor* patch_bias, const Tensor* pos_embed,
                                           Tensor* out, int patch_h, int patch_w, int normalize_norm) {
    if (!image || !patch_weight || !out || !image->data || !patch_weight->data || !out->data) return;
    if (image->ndim != 4 || out->ndim != 3 || patch_h <= 0 || patch_w <= 0) return;

    int B = image->shape[0], C = image->shape[1], H = image->shape[2], W = image->shape[3];
    if (B <= 0 || C <= 0 || H <= 0 || W <= 0 || (H % patch_h) != 0 || (W % patch_w) != 0) return;
    int gh = H / patch_h, gw = W / patch_w, npatches = gh * gw, pdim = C * patch_h * patch_w, D = out->shape[2];
    if (out->shape[0] != B || out->shape[1] != npatches || D <= 0) return;

    int w_conv = 0;
    if (patch_weight->ndim == 4 && patch_weight->shape[0] == D && patch_weight->shape[1] == C &&
        patch_weight->shape[2] == patch_h && patch_weight->shape[3] == patch_w) w_conv = 1;
    else if (!(patch_weight->ndim == 2 && patch_weight->shape[0] == pdim && patch_weight->shape[1] == D)) return;

    CrtPatchCfg cfg{};
    cfg.B = B; cfg.C = C; cfg.H = H; cfg.W = W; cfg.gh = gh; cfg.gw = gw; cfg.npatches = npatches;
    cfg.patch_h = patch_h; cfg.patch_w = patch_w; cfg.patch_dim = pdim; cfg.D = D;
    cfg.w_is_conv = w_conv;
    cfg.has_bias = (patch_bias && patch_bias->data && patch_bias->size >= (size_t)D) ? 1 : 0;
    cfg.has_pos = (pos_embed && pos_embed->data && pos_embed->size >= (size_t)npatches * (size_t)D) ? 1 : 0;
    cfg.pos_batched = (cfg.has_pos && pos_embed->ndim == 3 && pos_embed->shape[0] == B) ? 1 : 0;
    cfg.norm_ln = normalize_norm;
    cfg.dt_img = image->dtype; cfg.dt_w = patch_weight->dtype;
    cfg.dt_b = cfg.has_bias ? patch_bias->dtype : DTYPE_FLOAT32;
    cfg.dt_p = cfg.has_pos ? pos_embed->dtype : DTYPE_FLOAT32;
    cfg.dt_y = out->dtype;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dimg = crt_upload_input(0, image);
    const void* dw = crt_upload_input(1, patch_weight);
    const void* db = cfg.has_bias ? crt_upload_input(2, patch_bias) : nullptr;
    const void* dp = cfg.has_pos ? crt_upload_input(3, pos_embed) : nullptr;
    void* dy = crt_prepare_output(4, out);
    if (!dimg || !dw || !dy) return;

    size_t total = (size_t)B * (size_t)npatches;
    int record_patch_tel = 0;
    int patch_eff_tc = VISION_TC_MODE_FP16_TC;
    uint64_t patch_tiles = 0, patch_act_wb = 0, patch_fp32_wb = 0;
    if (!cfg.norm_ln && crt_p23_patch_tc_enabled(cfg.dt_w)) {
        int eff_tc = crt_p23_resolve_tc_mode(VISION_TC_MODE_AUTO, cfg.dt_w);
        if (eff_tc == VISION_TC_MODE_FP32) eff_tc = VISION_TC_MODE_FP16_TC;
        int M_p = B * npatches;
        int M_pad = ((M_p + 15) / 16) * 16, K_pad = ((pdim + 15) / 16) * 16, D_pad = ((D + 15) / 16) * 16;
        patch_eff_tc = eff_tc;
        patch_tiles = (uint64_t)(M_pad / 16) * (uint64_t)(D_pad / 16) * (uint64_t)(K_pad / 16);
        patch_act_wb = (uint64_t)D * (uint64_t)pdim * (uint64_t)crt_dtype_bytes((DataType)cfg.dt_w);
        patch_fp32_wb = (uint64_t)D * (uint64_t)pdim * 4ULL;
        record_patch_tel = 1;
#if defined(__CUDACC__)
        cudaStream_t st = crt_vlm_stream(ws);
        (void)cudaGetLastError();
        crt_patch_kernel<<<(unsigned int)((total + 127) / 128), 128, 0, st>>>(total, cfg, dimg, dw, db, dp, dy);
        if (cudaGetLastError() != cudaSuccess) return;
#else
        std::vector<float> pmat((size_t)M_p * (size_t)pdim);
        std::vector<float> omat((size_t)M_p * (size_t)D);
        for (int b = 0; b < B; ++b) {
            for (int p = 0; p < npatches; ++p) {
                int py = (p / gw) * patch_h, px = (p % gw) * patch_w, ki = 0;
                float* dst = pmat.data() + ((size_t)b * (size_t)npatches + (size_t)p) * (size_t)pdim;
                for (int c = 0; c < C; ++c) {
                    size_t co = ((size_t)b * (size_t)C + (size_t)c) * (size_t)H * (size_t)W;
                    for (int kh = 0; kh < patch_h; ++kh) {
                        size_t ro = co + (size_t)(py + kh) * (size_t)W + (size_t)px;
                        for (int kw = 0; kw < patch_w; ++kw) dst[ki++] = (float)crt_read_as_double(dimg, cfg.dt_img, ro + (size_t)kw);
                    }
                }
            }
        }
        crt_p23_patch_gemm_host_tc(pmat.data(), dw, cfg.dt_w, w_conv, M_p, pdim, D, eff_tc, omat.data());
        for (int b = 0; b < B; ++b) {
            for (int p = 0; p < npatches; ++p) {
                size_t ob = ((size_t)b * (size_t)npatches + (size_t)p) * (size_t)D;
                size_t pb = ((size_t)(cfg.pos_batched ? b : 0) * (size_t)npatches + (size_t)p) * (size_t)D;
                for (int d = 0; d < D; ++d) {
                    double v = (double)omat[ob + (size_t)d];
                    if (cfg.has_bias) v += crt_read_as_double(db, cfg.dt_b, (size_t)d);
                    if (cfg.has_pos) v += crt_read_as_double(dp, cfg.dt_p, pb + (size_t)d);
                    crt_write_from_double(dy, cfg.dt_y, ob + (size_t)d, v);
                }
            }
        }
#endif
    } else {
#if defined(__CUDACC__)
        cudaStream_t st = crt_vlm_stream(ws);
        crt_patch_kernel<<<(unsigned int)((total + 127) / 128), 128, 0, st>>>(total, cfg, dimg, dw, db, dp, dy);
#else
        for (size_t i = 0; i < total; ++i) crt_eval_patch_embed(i, cfg, dimg, dw, db, dp, dy);
#endif
    }
    crt_download_output(out, dy);
    if (record_patch_tel) {
        crt_p23_record_patch_tc_telemetry(patch_eff_tc, patch_tiles, patch_act_wb, patch_fp32_wb);
    }
}

struct CrtMropeCfg {
    int rank, B, H, S, D, sec_t, sec_h, sec_w, rhalf, rdim, interleaved;
    int cache_len, c_stride, s_stride, has_pos;
    int dt_in, dt_cos, dt_sin, dt_pos, dt_out;
    CrtShapeArr pos_s;
    size_t pos_total;
};

CRT_HOST_DEVICE static inline int64_t crt_mrope_pos(
    const void* dpos, const CrtMropeCfg& cfg, int axis, int b, int s
) {
    if (!cfg.has_pos || !dpos || cfg.pos_total == 0) return (int64_t)s;
    if (cfg.pos_s.ndim == 3) {
        int n_ax = cfg.pos_s.dims[0];
        int eax = (n_ax == 2) ? (axis > 0 ? axis - 1 : 0) : (axis < n_ax ? axis : n_ax - 1);
        int pb = (cfg.pos_s.dims[1] == 1) ? 0 : b;
        int ps = (cfg.pos_s.dims[2] == 1) ? 0 : s;
        size_t idx = ((size_t)eax * (size_t)cfg.pos_s.dims[1] + (size_t)pb) * (size_t)cfg.pos_s.dims[2] + (size_t)ps;
        return (idx < cfg.pos_total) ? crt_read_as_int64(dpos, cfg.dt_pos, idx) : 0;
    }
    if (cfg.pos_s.ndim == 2) {
        int pb = (cfg.pos_s.dims[0] == 1) ? 0 : b;
        int ps = (cfg.pos_s.dims[1] == 1) ? 0 : s;
        size_t idx = (size_t)pb * (size_t)cfg.pos_s.dims[1] + (size_t)ps;
        return (idx < cfg.pos_total) ? crt_read_as_int64(dpos, cfg.dt_pos, idx) : 0;
    }
    return ((size_t)s < cfg.pos_total) ? crt_read_as_int64(dpos, cfg.dt_pos, (size_t)s) : (int64_t)s;
}

CRT_HOST_DEVICE static void crt_eval_mrope(
    size_t tid, const CrtMropeCfg& cfg,
    const void* din, const void* dcos, const void* dsin, const void* dpos, void* dout
) {
    int s = (int)(tid % (size_t)cfg.S);
    size_t rem = tid / (size_t)cfg.S;
    int h = (int)(rem % (size_t)cfg.H);
    int b = (int)(rem / (size_t)cfg.H);

    int64_t pt = crt_mrope_pos(dpos, cfg, 0, b, s);
    int64_t ph = crt_mrope_pos(dpos, cfg, 1, b, s);
    int64_t pw = crt_mrope_pos(dpos, cfg, 2, b, s);
    if (pt < 0 || pt >= cfg.cache_len || ph < 0 || ph >= cfg.cache_len || pw < 0 || pw >= cfg.cache_len) return;

    size_t base = (cfg.rank == 4)
        ? ((((size_t)b * (size_t)cfg.H + (size_t)h) * (size_t)cfg.S + (size_t)s) * (size_t)cfg.D)
        : ((((size_t)b * (size_t)cfg.S + (size_t)s) * (size_t)cfg.H + (size_t)h) * (size_t)cfg.D);

    int pair_il = cfg.interleaved & 1, freq_il = (cfg.interleaved >> 1) & 1;
    for (int i = 0; i < cfg.rhalf; ++i) {
        int ax = qwen_mrope_axis_for_band(i, cfg.sec_t, cfg.sec_h, cfg.sec_w, freq_il);
        int64_t pu = (ax == 0) ? pt : ((ax == 1) ? ph : pw);
        double cv = crt_read_as_double(dcos, cfg.dt_cos, (size_t)pu * (size_t)cfg.c_stride + (size_t)i);
        double sv = crt_read_as_double(dsin, cfg.dt_sin, (size_t)pu * (size_t)cfg.s_stride + (size_t)i);
        size_t i0 = pair_il ? (size_t)(2 * i) : (size_t)i;
        size_t i1 = pair_il ? (size_t)(2 * i + 1) : (size_t)(i + cfg.rhalf);
        double x0 = crt_read_as_double(din, cfg.dt_in, base + i0);
        double x1 = crt_read_as_double(din, cfg.dt_in, base + i1);
        crt_write_from_double(dout, cfg.dt_out, base + i0, x0 * cv - x1 * sv);
        crt_write_from_double(dout, cfg.dt_out, base + i1, x0 * sv + x1 * cv);
    }
    for (int d = cfg.rdim; d < cfg.D; ++d) {
        crt_write_from_double(dout, cfg.dt_out, base + (size_t)d, crt_read_as_double(din, cfg.dt_in, base + (size_t)d));
    }
}

#if defined(__CUDACC__)
__global__ static void crt_mrope_kernel(
    size_t total, CrtMropeCfg cfg, const void* din, const void* dcos, const void* dsin, const void* dpos, void* dout
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid < total) crt_eval_mrope(tid, cfg, din, dcos, dsin, dpos, dout);
}
#endif

extern "C" void multimodal_rope_forward(const Tensor* input, const Tensor* cos_cache,
                                        const Tensor* sin_cache, const Tensor* position_ids,
                                        Tensor* output, int num_heads,
                                        int sec_t, int sec_h, int sec_w, int interleaved) {
    if (!input || !cos_cache || !sin_cache || !output) return;
    if (!input->data || !cos_cache->data || !sin_cache->data || !output->data) return;
    if ((input->ndim != 3 && input->ndim != 4) || cos_cache->ndim != 2 || sin_cache->ndim != 2) return;
    if (sec_t < 0 || sec_h < 0 || sec_w < 0) return;

    CrtMropeCfg cfg{};
    cfg.rank = input->ndim;
    cfg.B = input->shape[0];
    cfg.H = (cfg.rank == 4) ? input->shape[1] : num_heads;
    cfg.S = (cfg.rank == 4) ? input->shape[2] : input->shape[1];
    if (cfg.B <= 0 || cfg.H <= 0 || cfg.S <= 0) return;
    cfg.D = (cfg.rank == 4) ? input->shape[3] : (input->shape[2] / cfg.H);
    cfg.sec_t = sec_t; cfg.sec_h = sec_h; cfg.sec_w = sec_w;
    cfg.rhalf = (sec_t + sec_h + sec_w > 0) ? (sec_t + sec_h + sec_w) : (cfg.D / 2);
    cfg.rdim = 2 * cfg.rhalf;
    if (cfg.rdim > cfg.D || cos_cache->shape[1] < cfg.rhalf || sin_cache->shape[1] < cfg.rhalf) return;
    cfg.interleaved = interleaved;
    cfg.cache_len = cos_cache->shape[0];
    cfg.c_stride = cos_cache->shape[1];
    cfg.s_stride = sin_cache->shape[1];
    cfg.dt_in = input->dtype; cfg.dt_cos = cos_cache->dtype; cfg.dt_sin = sin_cache->dtype; cfg.dt_out = output->dtype;
    cfg.has_pos = (position_ids && position_ids->data && position_ids->size > 0) ? 1 : 0;
    cfg.dt_pos = cfg.has_pos ? position_ids->dtype : DTYPE_INT64;
    if (cfg.has_pos) { cfg.pos_s = crt_make_shape(position_ids); cfg.pos_total = position_ids->size; }

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, input);
    const void* dcos = crt_upload_input(1, cos_cache);
    const void* dsin = crt_upload_input(2, sin_cache);
    const void* dpos = cfg.has_pos ? crt_upload_input(3, position_ids) : nullptr;
    void* dout = crt_prepare_output(4, output);
    if (!din || !dcos || !dsin || !dout) return;

    size_t total = (size_t)cfg.B * (size_t)cfg.H * (size_t)cfg.S;
#if defined(__CUDACC__)
    cudaStream_t st = crt_vlm_stream(ws);
    crt_mrope_kernel<<<(unsigned int)((total + 127) / 128), 128, 0, st>>>(total, cfg, din, dcos, dsin, dpos, dout);
#else
    for (size_t i = 0; i < total; ++i) crt_eval_mrope(i, cfg, din, dcos, dsin, dpos, dout);
#endif
    crt_download_output(output, dout);
}

struct CrtMergeCfg {
    int B, gh, gw, mh, mw, oh, ow, D, out_d, mode;
    int dt_in, dt_out;
};

CRT_HOST_DEVICE static void crt_eval_vmerge(size_t tid, const CrtMergeCfg& cfg, const void* din, void* dout) {
    int ow = (int)(tid % (size_t)cfg.ow);
    size_t rem = tid / (size_t)cfg.ow;
    int oh = (int)(rem % (size_t)cfg.oh);
    int b = (int)(rem / (size_t)cfg.oh);
    size_t ob = (((size_t)b * (size_t)cfg.oh + (size_t)oh) * (size_t)cfg.ow + (size_t)ow) * (size_t)cfg.out_d;
    double inv = 1.0 / (double)(cfg.mh * cfg.mw);
    if (cfg.mode == 1) {
        for (int d = 0; d < cfg.D; ++d) {
            double acc = 0.0;
            for (int y = 0; y < cfg.mh; ++y) {
                for (int x = 0; x < cfg.mw; ++x) {
                    size_t ii = (((size_t)b * (size_t)cfg.gh + (size_t)(oh * cfg.mh + y)) * (size_t)cfg.gw + (size_t)(ow * cfg.mw + x)) * (size_t)cfg.D + (size_t)d;
                    acc += crt_read_as_double(din, cfg.dt_in, ii);
                }
            }
            crt_write_from_double(dout, cfg.dt_out, ob + (size_t)d, acc * inv);
        }
    } else {
        int sub = 0;
        for (int y = 0; y < cfg.mh; ++y) {
            for (int x = 0; x < cfg.mw; ++x) {
                size_t ib = (((size_t)b * (size_t)cfg.gh + (size_t)(oh * cfg.mh + y)) * (size_t)cfg.gw + (size_t)(ow * cfg.mw + x)) * (size_t)cfg.D;
                size_t db = ob + (size_t)sub * (size_t)cfg.D;
                for (int d = 0; d < cfg.D; ++d) crt_write_from_double(dout, cfg.dt_out, db + (size_t)d, crt_read_as_double(din, cfg.dt_in, ib + (size_t)d));
                sub++;
            }
        }
    }
}

#if defined(__CUDACC__)
__global__ static void crt_vmerge_kernel(size_t total, CrtMergeCfg cfg, const void* din, void* dout) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid < total) crt_eval_vmerge(tid, cfg, din, dout);
}
#endif

extern "C" void vision_token_merge_forward(const Tensor* tokens, Tensor* output,
                                           int grid_h, int grid_w, int merge_h, int merge_w, int mode) {
    if (!tokens || !output || !tokens->data || !output->data) return;
    if ((tokens->ndim != 3 && tokens->ndim != 4) || output->ndim != 3) return;
    if (merge_h <= 0 || merge_w <= 0) return;
    if (grid_h <= 0 || grid_w <= 0) {
        int r2_dyn = merge_h * merge_w;
        int nin = (tokens->ndim == 3) ? tokens->shape[1] : (tokens->shape[1] * tokens->shape[2]);
        if (nin <= 0 || (nin % r2_dyn) != 0) return;
        grid_h = (nin / r2_dyn) * merge_h;
        grid_w = merge_w;
    }
    if ((grid_h % merge_h) != 0 || (grid_w % merge_w) != 0) return;

    CrtMergeCfg cfg{};
    cfg.B = tokens->shape[0];
    cfg.D = tokens->shape[tokens->ndim - 1];
    cfg.gh = grid_h; cfg.gw = grid_w; cfg.mh = merge_h; cfg.mw = merge_w;
    cfg.oh = grid_h / merge_h; cfg.ow = grid_w / merge_w;
    cfg.mode = mode;
    cfg.out_d = (mode == 1) ? cfg.D : (cfg.D * merge_h * merge_w);
    if (output->shape[0] != cfg.B || output->shape[1] != cfg.oh * cfg.ow || output->shape[2] != cfg.out_d) return;
    cfg.dt_in = tokens->dtype; cfg.dt_out = output->dtype;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, tokens);
    void* dout = crt_prepare_output(1, output);
    if (!din || !dout) return;

    size_t total = (size_t)cfg.B * (size_t)cfg.oh * (size_t)cfg.ow;
#if defined(__CUDACC__)
    cudaStream_t st = crt_vlm_stream(ws);
    crt_vmerge_kernel<<<(unsigned int)((total + 127) / 128), 128, 0, st>>>(total, cfg, din, dout);
#else
    for (size_t i = 0; i < total; ++i) crt_eval_vmerge(i, cfg, din, dout);
#endif
    crt_download_output(output, dout);
}

CRT_HOST_DEVICE static inline int32_t crt_vlm_dp4a(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    const int8_t* pa = (const int8_t*)&a;
    const int8_t* pb = (const int8_t*)&b;
    return c + (int32_t)pa[0] * (int32_t)pb[0] + (int32_t)pa[1] * (int32_t)pb[1] +
           (int32_t)pa[2] * (int32_t)pb[2] + (int32_t)pa[3] * (int32_t)pb[3];
#endif
}

struct CrtQkvAttnCfg {
    int rank, B, Q_H, KV_H, S_q, S_kv, seq_stride, D_h, D_v, past_len, is_causal, window_size, has_bias;
    float eff_scale, softcap;
    int dt_q, dt_k, dt_v, dt_ks, dt_vs, dt_b, dt_y;
    size_t ks_size, vs_size, b_size;
    CrtShapeArr bias_s;
    const int32_t* dev_cursor;
};

CRT_HOST_DEVICE static inline double crt_qkv_sc(const void* ds, int dt, size_t sz, int B, int KV_H, int S_kv, int seq_stride, int b, int kvh, int sk) {
    if (!ds || sz == 0) return 1.0;
    if (sz == 1) return crt_read_as_double(ds, dt, 0);
    if (sz >= (size_t)B * (size_t)KV_H * (size_t)S_kv) return crt_read_as_double(ds, dt, ((size_t)b * (size_t)KV_H + (size_t)kvh) * (size_t)seq_stride + (size_t)sk);
    if (sz == (size_t)B * (size_t)KV_H) return crt_read_as_double(ds, dt, (size_t)b * (size_t)KV_H + (size_t)kvh);
    if (sz == (size_t)KV_H) return crt_read_as_double(ds, dt, (size_t)kvh);
    return crt_read_as_double(ds, dt, 0);
}

CRT_HOST_DEVICE static void crt_eval_qkv_attn(
    size_t tid, const CrtQkvAttnCfg& cfg,
    const void* dq, const void* dk, const void* dv, const void* dks, const void* dvs, const void* db, void* dy
) {
    if (cfg.D_v > 256) return;
    int sq = (int)(tid % (size_t)cfg.S_q);
    size_t rem = tid / (size_t)cfg.S_q;
    int qh = (int)(rem % (size_t)cfg.Q_H);
    int b = (int)(rem / (size_t)cfg.Q_H);
    int kvh = qh / (cfg.Q_H / cfg.KV_H);

    size_t qo = (cfg.rank == 4)
        ? ((((size_t)b * (size_t)cfg.Q_H + (size_t)qh) * (size_t)cfg.S_q + (size_t)sq) * (size_t)cfg.D_h)
        : ((((size_t)b * (size_t)cfg.S_q + (size_t)sq) * (size_t)cfg.Q_H + (size_t)qh) * (size_t)cfg.D_h);
    size_t yo = (cfg.rank == 4)
        ? ((((size_t)b * (size_t)cfg.Q_H + (size_t)qh) * (size_t)cfg.S_q + (size_t)sq) * (size_t)cfg.D_v)
        : ((((size_t)b * (size_t)cfg.S_q + (size_t)sq) * (size_t)cfg.Q_H + (size_t)qh) * (size_t)cfg.D_v);

    int eff_past = cfg.dev_cursor ? cfg.dev_cursor[0] : cfg.past_len;
    int eff_skv = cfg.dev_cursor ? cfg.dev_cursor[1] : cfg.S_kv;
    int q_abs = eff_past + sq;
    int sk0 = (cfg.window_size >= 0 && q_abs - cfg.window_size > 0) ? (q_abs - cfg.window_size) : 0;
    int sk1 = cfg.is_causal ? (q_abs + 1) : eff_skv;
    if (sk1 > eff_skv) sk1 = eff_skv;

    double acc[256];
    for (int i = 0; i < cfg.D_v; ++i) acc[i] = 0.0;
    double m_i = -INFINITY, l_i = 0.0;
    size_t khb = ((size_t)b * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.seq_stride * (size_t)cfg.D_h;
    size_t vhb = ((size_t)b * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.seq_stride * (size_t)cfg.D_v;

    for (int sk = sk0; sk < sk1; ++sk) {
        double ksc = crt_qkv_sc(dks, cfg.dt_ks, cfg.ks_size, cfg.B, cfg.KV_H, eff_skv, cfg.seq_stride, b, kvh, sk);
        double vsc = crt_qkv_sc(dvs, cfg.dt_vs, cfg.vs_size, cfg.B, cfg.KV_H, eff_skv, cfg.seq_stride, b, kvh, sk);
        size_t ko = khb + (size_t)sk * (size_t)cfg.D_h;
        double dot = 0.0;
        for (int d = 0; d < cfg.D_h; ++d) {
            dot += crt_read_as_double(dq, cfg.dt_q, qo + (size_t)d) * (crt_read_as_double(dk, cfg.dt_k, ko + (size_t)d) * ksc);
        }
        double sc = dot * (double)cfg.eff_scale;
        if (cfg.softcap > 0.0f) sc = (double)cfg.softcap * tanh(sc / (double)cfg.softcap);
        if (cfg.has_bias && db) {
            size_t bi = 0;
            if (cfg.bias_s.ndim == 4) {
                int bb = (cfg.bias_s.dims[0] == 1) ? 0 : b;
                int bh = (cfg.bias_s.dims[1] == 1) ? 0 : qh;
                int bq = (cfg.bias_s.dims[2] == 1) ? 0 : sq;
                int bk = (cfg.bias_s.dims[3] == 1) ? 0 : sk;
                bi = (((size_t)bb * (size_t)cfg.bias_s.dims[1] + (size_t)bh) * (size_t)cfg.bias_s.dims[2] + (size_t)bq) * (size_t)cfg.bias_s.dims[3] + (size_t)bk;
            } else if (cfg.bias_s.ndim == 2) {
                int bq = (cfg.bias_s.dims[0] == 1) ? 0 : sq;
                int bk = (cfg.bias_s.dims[1] == 1) ? 0 : sk;
                bi = (size_t)bq * (size_t)cfg.bias_s.dims[1] + (size_t)bk;
            } else bi = (size_t)sk % cfg.b_size;
            if (cfg.dt_b == DTYPE_BOOL) {
                if (((const uint8_t*)db)[bi] == 0) continue;
            } else sc += crt_read_as_double(db, cfg.dt_b, bi);
        }
        double mn = (sc > m_i) ? sc : m_i;
        double al = isfinite(m_i) ? exp(m_i - mn) : 0.0;
        double p = exp(sc - mn);
        l_i = l_i * al + p;
        m_i = mn;
        size_t vo = vhb + (size_t)sk * (size_t)cfg.D_v;
        for (int i = 0; i < cfg.D_v; ++i) {
            acc[i] = acc[i] * al + (p * vsc) * crt_read_as_double(dv, cfg.dt_v, vo + (size_t)i);
        }
    }
    double inv_l = (l_i > 0.0) ? (1.0 / l_i) : 0.0;
    for (int i = 0; i < cfg.D_v; ++i) crt_write_from_double(dy, cfg.dt_y, yo + (size_t)i, acc[i] * inv_l);
}

#if defined(__CUDACC__)
__global__ static void crt_qkv_attn_kernel(
    size_t total, CrtQkvAttnCfg cfg,
    const void* dq, const void* dk, const void* dv, const void* dks, const void* dvs, const void* db, void* dy
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid < total) crt_eval_qkv_attn(tid, cfg, dq, dk, dv, dks, dvs, db, dy);
}
#endif

#if defined(__CUDACC__)
__global__ static void crt_qkv_splitk_part_kernel(
    int total_q, int num_splits, CrtQkvAttnCfg cfg,
    const void* dq, const void* dk, const void* dv, const void* dks, const void* dvs, const void* db,
    float* partial_ml, float* partial_o
) {
    int q_row = (int)blockIdx.x;
    int sp = (int)blockIdx.y;
    if (q_row >= total_q || sp >= num_splits || cfg.D_v > 256 || cfg.D_h > 256) return;
    int sq = q_row % cfg.S_q;
    int rem = q_row / cfg.S_q;
    int qh = rem % cfg.Q_H;
    int b = rem / cfg.Q_H;
    int kvh = qh / (cfg.Q_H / cfg.KV_H);
    int eff_past = cfg.dev_cursor ? cfg.dev_cursor[0] : cfg.past_len;
    int eff_skv = cfg.dev_cursor ? cfg.dev_cursor[1] : cfg.S_kv;
    int q_abs = eff_past + sq;
    int sk1 = cfg.is_causal ? (q_abs + 1 < eff_skv ? q_abs + 1 : eff_skv) : eff_skv;
    int chunk = (sk1 + num_splits - 1) / num_splits;
    int sk0 = sp * chunk;
    int ske = (sk0 + chunk < sk1) ? (sk0 + chunk) : sk1;
    if (cfg.window_size >= 0 && q_abs - cfg.window_size > sk0) sk0 = q_abs - cfg.window_size;

    size_t p_idx = (size_t)q_row * (size_t)num_splits + (size_t)sp;
    if (sk0 >= ske) {
        if (threadIdx.x == 0) { partial_ml[p_idx * 2U] = -INFINITY; partial_ml[p_idx * 2U + 1U] = 0.0f; }
        for (int d = (int)threadIdx.x; d < cfg.D_v; d += (int)blockDim.x) partial_o[p_idx * (size_t)cfg.D_v + (size_t)d] = 0.0f;
        return;
    }

    size_t qo = (cfg.rank == 4)
        ? ((((size_t)b * (size_t)cfg.Q_H + (size_t)qh) * (size_t)cfg.S_q + (size_t)sq) * (size_t)cfg.D_h)
        : ((((size_t)b * (size_t)cfg.S_q + (size_t)sq) * (size_t)cfg.Q_H + (size_t)qh) * (size_t)cfg.D_h);
    size_t khb = ((size_t)b * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.seq_stride * (size_t)cfg.D_h;
    size_t vhb = ((size_t)b * (size_t)cfg.KV_H + (size_t)kvh) * (size_t)cfg.seq_stride * (size_t)cfg.D_v;

    __shared__ float sm_q[256];
    __shared__ int32_t sm_qi8_pack[64];
    __shared__ float sm_q_scale;
    __shared__ float sm_acc[256];
    __shared__ float sm_sc[2];
    for (int d = (int)threadIdx.x; d < cfg.D_h; d += (int)blockDim.x) sm_q[d] = (float)crt_read_as_double(dq, cfg.dt_q, qo + (size_t)d);
    for (int d = (int)threadIdx.x; d < cfg.D_v; d += (int)blockDim.x) sm_acc[d] = 0.0f;
    if (threadIdx.x == 0) { sm_sc[0] = -INFINITY; sm_sc[1] = 0.0f; }
    __syncthreads();
    int use_dp4a = (cfg.dt_k == DTYPE_INT8 && (cfg.D_h & 3) == 0) ? 1 : 0;
    if (use_dp4a && threadIdx.x == 0) {
        float qmax = 0.0f;
        for (int d = 0; d < cfg.D_h; ++d) { float av = fabsf(sm_q[d]); if (av > qmax) qmax = av; }
        float qsc = (qmax > 1e-12f) ? (qmax / 127.0f) : 1.0f;
        float qinv = 1.0f / qsc;
        sm_q_scale = qsc;
        for (int d4 = 0; d4 < (cfg.D_h >> 2); ++d4) {
            int8_t q4[4];
            for (int u = 0; u < 4; ++u) {
                int qi = (int)lrintf(sm_q[d4 * 4 + u] * qinv);
                q4[u] = (int8_t)(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
            }
            memcpy(&sm_qi8_pack[d4], q4, 4);
        }
    }
    __syncthreads();

    for (int sk = sk0; sk < ske; ++sk) {
        float ksc = (float)crt_qkv_sc(dks, cfg.dt_ks, cfg.ks_size, cfg.B, cfg.KV_H, eff_skv, cfg.seq_stride, b, kvh, sk);
        float vsc = (float)crt_qkv_sc(dvs, cfg.dt_vs, cfg.vs_size, cfg.B, cfg.KV_H, eff_skv, cfg.seq_stride, b, kvh, sk);
        size_t ko = khb + (size_t)sk * (size_t)cfg.D_h;
        float pdot = 0.0f;
        if (use_dp4a) {
            int32_t idot = 0;
            const int8_t* kptr = (const int8_t*)dk + ko;
            int n4 = cfg.D_h >> 2;
            for (int d4 = (int)threadIdx.x; d4 < n4; d4 += (int)blockDim.x) {
                int32_t kp = 0;
                memcpy(&kp, kptr + d4 * 4, 4);
                idot = crt_vlm_dp4a(sm_qi8_pack[d4], kp, idot);
            }
            pdot = (float)idot * (sm_q_scale * ksc);
        } else {
            for (int d = (int)threadIdx.x; d < cfg.D_h; d += (int)blockDim.x) {
                pdot += sm_q[d] * ((float)crt_read_as_double(dk, cfg.dt_k, ko + (size_t)d) * ksc);
            }
        }
        for (int off = 16; off > 0; off >>= 1) pdot += __shfl_down_sync(0xffffffffU, pdot, off);
        __shared__ float wdots[4];
        int wid = (int)threadIdx.x >> 5;
        int lane = (int)threadIdx.x & 31;
        if (lane == 0 && wid < 4) wdots[wid] = pdot;
        __syncthreads();
        if (threadIdx.x == 0) {
            int nw = ((int)blockDim.x + 31) >> 5;
            float dot = 0.0f;
            for (int w = 0; w < nw && w < 4; ++w) dot += wdots[w];
            float sc = dot * cfg.eff_scale;
            if (cfg.softcap > 0.0f) sc = cfg.softcap * tanhf(sc / cfg.softcap);
            float m_old = sm_sc[0];
            float m_new = (m_old > sc) ? m_old : sc;
            float al = isfinite(m_old) ? expf(m_old - m_new) : 0.0f;
            float pv = expf(sc - m_new);
            sm_sc[0] = m_new;
            sm_sc[1] = sm_sc[1] * al + pv;
            wdots[0] = al;
            wdots[1] = pv * vsc;
        }
        __syncthreads();
        float al = wdots[0], pv_sc = wdots[1];
        size_t vo = vhb + (size_t)sk * (size_t)cfg.D_v;
        for (int d = (int)threadIdx.x; d < cfg.D_v; d += (int)blockDim.x) {
            sm_acc[d] = sm_acc[d] * al + pv_sc * (float)crt_read_as_double(dv, cfg.dt_v, vo + (size_t)d);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { partial_ml[p_idx * 2U] = sm_sc[0]; partial_ml[p_idx * 2U + 1U] = sm_sc[1]; }
    for (int d = (int)threadIdx.x; d < cfg.D_v; d += (int)blockDim.x) partial_o[p_idx * (size_t)cfg.D_v + (size_t)d] = sm_acc[d];
}

__global__ static void crt_qkv_splitk_reduce_kernel(
    int total_q, int num_splits, CrtQkvAttnCfg cfg,
    const float* partial_ml, const float* partial_o, void* dy
) {
    int q_row = (int)blockIdx.x;
    if (q_row >= total_q) return;
    int sq = q_row % cfg.S_q;
    int rem = q_row / cfg.S_q;
    int qh = rem % cfg.Q_H;
    int b = rem / cfg.Q_H;
    float m_max = -INFINITY;
    for (int sp = 0; sp < num_splits; ++sp) {
        float ms = partial_ml[((size_t)q_row * (size_t)num_splits + (size_t)sp) * 2U];
        if (ms > m_max) m_max = ms;
    }
    float l_sum = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        size_t pi = (size_t)q_row * (size_t)num_splits + (size_t)sp;
        float ms = partial_ml[pi * 2U], ls = partial_ml[pi * 2U + 1U];
        if (ls > 0.0f && isfinite(m_max)) l_sum += ls * expf(ms - m_max);
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    size_t yo = (cfg.rank == 4)
        ? ((((size_t)b * (size_t)cfg.Q_H + (size_t)qh) * (size_t)cfg.S_q + (size_t)sq) * (size_t)cfg.D_v)
        : ((((size_t)b * (size_t)cfg.S_q + (size_t)sq) * (size_t)cfg.Q_H + (size_t)qh) * (size_t)cfg.D_v);
    for (int d = (int)threadIdx.x; d < cfg.D_v; d += (int)blockDim.x) {
        float acc = 0.0f;
        if (l_sum > 0.0f && isfinite(m_max)) {
            for (int sp = 0; sp < num_splits; ++sp) {
                size_t pi = (size_t)q_row * (size_t)num_splits + (size_t)sp;
                float ms = partial_ml[pi * 2U], ls = partial_ml[pi * 2U + 1U];
                if (ls > 0.0f) acc += expf(ms - m_max) * partial_o[pi * (size_t)cfg.D_v + (size_t)d];
            }
        }
        crt_write_from_double(dy, cfg.dt_y, yo + (size_t)d, (double)(acc * inv_l));
    }
}
#endif

extern "C" void quantized_kv_attention_strided_forward(const Tensor* Q, const Tensor* K_quant,
                                                       const Tensor* V_quant, const Tensor* K_scale,
                                                       const Tensor* V_scale, const Tensor* attn_bias,
                                                       Tensor* Y, int q_num_heads, int kv_num_heads,
                                                       float scale, int is_causal, int window_size, float softcap, int kv_seq_stride) {
    if (!Q || !K_quant || !V_quant || !K_scale || !V_scale || !Y) return;
    if (!Q->data || !K_quant->data || !V_quant->data || !K_scale->data || !V_scale->data || !Y->data) return;
    if ((Q->ndim != 3 && Q->ndim != 4) || K_quant->ndim != 4 || V_quant->ndim != 4) return;

    CrtQkvAttnCfg cfg{};
    cfg.dev_cursor = g_crt_active_dev_seq_cursor;
    cfg.rank = Q->ndim;
    cfg.B = Q->shape[0];
    cfg.Q_H = (cfg.rank == 4) ? Q->shape[1] : q_num_heads;
    cfg.S_q = (cfg.rank == 4) ? Q->shape[2] : Q->shape[1];
    cfg.KV_H = K_quant->shape[1];
    cfg.S_kv = K_quant->shape[2];
    cfg.seq_stride = (kv_seq_stride >= cfg.S_kv) ? kv_seq_stride : cfg.S_kv;
    cfg.D_h = K_quant->shape[3];
    cfg.D_v = V_quant->shape[3];
    if (kv_num_heads > 0 && cfg.KV_H != kv_num_heads) return;
    if (cfg.B <= 0 || cfg.Q_H <= 0 || cfg.KV_H <= 0 || cfg.Q_H % cfg.KV_H != 0) return;
    cfg.past_len = (cfg.S_kv >= cfg.S_q) ? (cfg.S_kv - cfg.S_q) : 0;
    cfg.is_causal = is_causal;
    cfg.window_size = window_size;
    cfg.eff_scale = (scale == 0.0f) ? (1.0f / sqrtf((float)cfg.D_h)) : scale;
    cfg.softcap = softcap;
    cfg.has_bias = (attn_bias && attn_bias->data && attn_bias->size > 0) ? 1 : 0;
    cfg.dt_q = Q->dtype; cfg.dt_k = K_quant->dtype; cfg.dt_v = V_quant->dtype;
    cfg.dt_ks = K_scale->dtype; cfg.dt_vs = V_scale->dtype;
    cfg.dt_b = cfg.has_bias ? attn_bias->dtype : DTYPE_FLOAT32;
    cfg.dt_y = Y->dtype;
    cfg.ks_size = K_scale->size; cfg.vs_size = V_scale->size;
    if (cfg.has_bias) { cfg.bias_s = crt_make_shape(attn_bias); cfg.b_size = attn_bias->size; }

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dq = crt_upload_input(0, Q);
    const void* dk = crt_upload_input(1, K_quant);
    const void* dv = crt_upload_input(2, V_quant);
    const void* dks = crt_upload_input(3, K_scale);
    const void* dvs = crt_upload_input(4, V_scale);
    const void* db = cfg.has_bias ? crt_upload_input(5, attn_bias) : nullptr;
    void* dy = crt_prepare_output(6, Y);
    if (!dq || !dk || !dv || !dks || !dvs || !dy) return;

    size_t total = (size_t)cfg.B * (size_t)cfg.Q_H * (size_t)cfg.S_q;
#if defined(__CUDACC__)
    cudaStream_t st = crt_vlm_stream(ws);
    if (!cfg.has_bias && cfg.S_q <= 4 && cfg.S_kv >= 64 && cfg.D_h <= 256 && cfg.D_v <= 256) {
        int num_splits = (cfg.S_kv + 63) / 64;
        if (num_splits > 32) num_splits = 32;
        float* d_ml = (float*)crt_acquire_scratch(10, total * (size_t)num_splits * 2U * sizeof(float));
        float* d_po = (float*)crt_acquire_scratch(11, total * (size_t)num_splits * (size_t)cfg.D_v * sizeof(float));
        if (d_ml && d_po) {
            dim3 grid((unsigned int)total, (unsigned int)num_splits, 1U);
            crt_qkv_splitk_part_kernel<<<grid, 128, 0, st>>>((int)total, num_splits, cfg, dq, dk, dv, dks, dvs, db, d_ml, d_po);
            crt_qkv_splitk_reduce_kernel<<<(unsigned int)total, 128, 0, st>>>((int)total, num_splits, cfg, d_ml, d_po, dy);
        } else {
            crt_qkv_attn_kernel<<<(unsigned int)((total + 127) / 128), 128, 0, st>>>(total, cfg, dq, dk, dv, dks, dvs, db, dy);
        }
    } else {
        crt_qkv_attn_kernel<<<(unsigned int)((total + 127) / 128), 128, 0, st>>>(total, cfg, dq, dk, dv, dks, dvs, db, dy);
    }
#else
    for (size_t i = 0; i < total; ++i) crt_eval_qkv_attn(i, cfg, dq, dk, dv, dks, dvs, db, dy);
#endif
    crt_download_output(Y, dy);
}

extern "C" void quantized_kv_attention_forward(const Tensor* Q, const Tensor* K_quant,
                                               const Tensor* V_quant, const Tensor* K_scale,
                                               const Tensor* V_scale, const Tensor* attn_bias,
                                               Tensor* Y, int q_num_heads, int kv_num_heads,
                                               float scale, int is_causal, int window_size, float softcap) {
    quantized_kv_attention_strided_forward(
        Q, K_quant, V_quant, K_scale, V_scale, attn_bias, Y,
        q_num_heads, kv_num_heads, scale, is_causal, window_size, softcap, 0
    );
}

struct CrtMelCfg {
    int B, N_samples, win_len, n_mels, n_freqs, n_fft, hop_len, pad, n_frames, win_off;
    double floor_v;
    int dt_w, dt_win, dt_m, dt_y;
};

CRT_HOST_DEVICE static inline int crt_reflect_idx(int idx, int n) {
    if (n <= 1) return 0;
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx;
        if (idx >= n) idx = 2 * n - 2 - idx;
    }
    return idx;
}

CRT_HOST_DEVICE static void crt_eval_mel_cell(
    size_t tid, const CrtMelCfg& cfg, const void* dwav, const void* dwin, const void* dmel, void* dout
) {
    int fr = (int)(tid % (size_t)cfg.n_frames);
    size_t rem = tid / (size_t)cfg.n_frames;
    int m = (int)(rem % (size_t)cfg.n_mels);
    int b = (int)(rem / (size_t)cfg.n_mels);

    size_t b_off = (size_t)b * (size_t)cfg.N_samples;
    int start_p = fr * cfg.hop_len + cfg.win_off - cfg.pad;
    double mel_e = 0.0;
    size_t mf_base = (size_t)m * (size_t)cfg.n_freqs;

    for (int f = 0; f < cfg.n_freqs; ++f) {
        double fw = crt_read_as_double(dmel, cfg.dt_m, mf_base + (size_t)f);
        if (fw == 0.0) continue;
        double re = 0.0, im = 0.0;
        for (int n = 0; n < cfg.win_len; ++n) {
            int ridx = start_p + n;
            int sidx = (ridx >= 0 && ridx < cfg.N_samples) ? ridx : crt_reflect_idx(ridx, cfg.N_samples);
            double sv = crt_read_as_double(dwav, cfg.dt_w, b_off + (size_t)sidx) * crt_read_as_double(dwin, cfg.dt_win, (size_t)n);
            double ang = 6.28318530717958647692 * (double)f * (double)(n + cfg.win_off) / (double)cfg.n_fft;
            re += sv * cos(ang);
            im -= sv * sin(ang);
        }
        mel_e += fw * (re * re + im * im);
    }
    if (mel_e < cfg.floor_v) mel_e = cfg.floor_v;
    crt_write_from_double(dout, cfg.dt_y, tid, log10(mel_e));
}

#if defined(__CUDACC__)
__global__ static void crt_mel_kernel(
    size_t total, CrtMelCfg cfg, const void* dwav, const void* dwin, const void* dmel, void* dout
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid < total) crt_eval_mel_cell(tid, cfg, dwav, dwin, dmel, dout);
}
#endif

extern "C" void log_mel_filterbank_forward(const Tensor* waveform, const Tensor* window,
                                           const Tensor* mel_filters, Tensor* out,
                                           int n_fft, int hop_length, int center_pad, float log_floor) {
    if (!waveform || !window || !mel_filters || !out) return;
    if (!waveform->data || !window->data || !mel_filters->data || !out->data) return;
    if ((waveform->ndim != 1 && waveform->ndim != 2) || window->ndim != 1 || mel_filters->ndim != 2 || out->ndim != 3) return;
    if (n_fft <= 0 || hop_length <= 0) return;

    CrtMelCfg cfg{};
    cfg.B = (waveform->ndim == 2) ? waveform->shape[0] : 1;
    cfg.N_samples = waveform->shape[waveform->ndim - 1];
    cfg.win_len = window->shape[0];
    cfg.n_mels = mel_filters->shape[0];
    cfg.n_freqs = n_fft / 2 + 1;
    cfg.n_fft = n_fft; cfg.hop_len = hop_length;
    cfg.pad = center_pad ? (n_fft / 2) : 0;
    int plen = cfg.N_samples + 2 * cfg.pad;
    if (plen < n_fft || mel_filters->shape[1] != cfg.n_freqs) return;
    cfg.n_frames = (plen - n_fft) / hop_length + 1;
    cfg.win_off = (n_fft - cfg.win_len) / 2;
    cfg.floor_v = (log_floor > 0.0f) ? (double)log_floor : 1e-10;
    cfg.dt_w = waveform->dtype; cfg.dt_win = window->dtype; cfg.dt_m = mel_filters->dtype; cfg.dt_y = out->dtype;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dwav = crt_upload_input(0, waveform);
    const void* dwin = crt_upload_input(1, window);
    const void* dmel = crt_upload_input(2, mel_filters);
    void* dout = crt_prepare_output(3, out);
    if (!dwav || !dwin || !dmel || !dout) return;

    size_t total = (size_t)cfg.B * (size_t)cfg.n_mels * (size_t)cfg.n_frames;
#if defined(__CUDACC__)
    cudaStream_t st = crt_vlm_stream(ws);
    crt_mel_kernel<<<(unsigned int)((total + 127) / 128), 128, 0, st>>>(total, cfg, dwav, dwin, dmel, dout);
#else
    for (size_t i = 0; i < total; ++i) crt_eval_mel_cell(i, cfg, dwav, dwin, dmel, dout);
#endif
    crt_download_output(out, dout);
}

extern "C" {
#include "../tensor_ops/tensor_ops_bpe.c"
}
