#include <cmath>
#include <cstring>
#include <vector>
#include "cuda_runtime_internal.cuh"

#if defined(__CUDACC__)
static cudaStream_t crt_ds_stream(CrtWorkspace& ws) {
    if (!ws.stream_ready) {
        if (cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking) == cudaSuccess) {
            ws.stream_ready = true;
        }
    }
    return ws.stream;
}
#endif

struct CrtDinoPatchCfg {
    int B, C, H, W, gh, gw, npatches, patch_h, patch_w, pdim, D;
    int has_cls, R, pfx, S_out, w_conv, has_bias;
    int cls_po, sp_po, bgh, bgw;
    int dt_img, dt_w, dt_b, dt_cls, dt_reg, dt_pos, dt_out;
};

CRT_HOST_DEVICE static void crt_eval_dinov3_patch(
    size_t tid, const CrtDinoPatchCfg& cfg,
    const void* dimg, const void* dw, const void* db,
    const void* dcls, const void* dreg, const void* dpos, void* dout
) {
    size_t row = tid / (size_t)cfg.D;
    int d = (int)(tid % (size_t)cfg.D);
    int b = (int)(row / (size_t)cfg.S_out);
    int s = (int)(row % (size_t)cfg.S_out);

    if (s == 0 && cfg.has_cls) {
        double v = crt_read_as_double(dcls, cfg.dt_cls, (size_t)d);
        if (cfg.cls_po >= 0 && dpos) v += crt_read_as_double(dpos, cfg.dt_pos, (size_t)d);
        crt_write_from_double(dout, cfg.dt_out, tid, v);
        return;
    }
    if (s < cfg.pfx) {
        int r = s - cfg.has_cls;
        double v = crt_read_as_double(dreg, cfg.dt_reg, (size_t)r * (size_t)cfg.D + (size_t)d);
        crt_write_from_double(dout, cfg.dt_out, tid, v);
        return;
    }

    int p = s - cfg.pfx;
    int ih = p / cfg.gw, iw = p % cfg.gw;
    int py = ih * cfg.patch_h, px = iw * cfg.patch_w;
    double sum = cfg.has_bias ? crt_read_as_double(db, cfg.dt_b, (size_t)d) : 0.0;
    int ki = 0;
    for (int c = 0; c < cfg.C; ++c) {
        size_t co = ((size_t)b * (size_t)cfg.C + (size_t)c) * (size_t)cfg.H * (size_t)cfg.W;
        for (int kh = 0; kh < cfg.patch_h; ++kh) {
            size_t ro = co + (size_t)(py + kh) * (size_t)cfg.W + (size_t)px;
            for (int kw = 0; kw < cfg.patch_w; ++kw) {
                size_t wi = cfg.w_conv ? ((size_t)d * (size_t)cfg.pdim + (size_t)ki)
                                       : ((size_t)ki * (size_t)cfg.D + (size_t)d);
                sum += crt_read_as_double(dimg, cfg.dt_img, ro + (size_t)kw) * crt_read_as_double(dw, cfg.dt_w, wi);
                ki++;
            }
        }
    }
    if (cfg.sp_po >= 0 && dpos && cfg.bgh > 0 && cfg.bgw > 0) {
        float fy = (cfg.gh > 1) ? ((float)ih * (float)(cfg.bgh - 1) / (float)(cfg.gh - 1)) : 0.0f;
        float fx = (cfg.gw > 1) ? ((float)iw * (float)(cfg.bgw - 1) / (float)(cfg.gw - 1)) : 0.0f;
        int y0 = (int)floorf(fy), x0 = (int)floorf(fx);
        int y1 = (y0 + 1 < cfg.bgh) ? (y0 + 1) : (cfg.bgh - 1);
        int x1 = (x0 + 1 < cfg.bgw) ? (x0 + 1) : (cfg.bgw - 1);
        double wy = (double)(fy - (float)y0), wx = (double)(fx - (float)x0);
        double v00 = crt_read_as_double(dpos, cfg.dt_pos, ((size_t)cfg.sp_po + (size_t)y0 * (size_t)cfg.bgw + (size_t)x0) * (size_t)cfg.D + (size_t)d);
        double v01 = crt_read_as_double(dpos, cfg.dt_pos, ((size_t)cfg.sp_po + (size_t)y0 * (size_t)cfg.bgw + (size_t)x1) * (size_t)cfg.D + (size_t)d);
        double v10 = crt_read_as_double(dpos, cfg.dt_pos, ((size_t)cfg.sp_po + (size_t)y1 * (size_t)cfg.bgw + (size_t)x0) * (size_t)cfg.D + (size_t)d);
        double v11 = crt_read_as_double(dpos, cfg.dt_pos, ((size_t)cfg.sp_po + (size_t)y1 * (size_t)cfg.bgw + (size_t)x1) * (size_t)cfg.D + (size_t)d);
        sum += (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11);
    }
    crt_write_from_double(dout, cfg.dt_out, tid, sum);
}

#if defined(__CUDACC__)
__global__ static void crt_dinov3_patch_kernel(
    size_t total, CrtDinoPatchCfg cfg,
    const void* dimg, const void* dw, const void* db,
    const void* dcls, const void* dreg, const void* dpos, void* dout
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid < total) crt_eval_dinov3_patch(tid, cfg, dimg, dw, db, dcls, dreg, dpos, dout);
}
#endif

extern "C" void dinov3_patch_embed_forward(
    const Tensor* image, const Tensor* patch_weight, const Tensor* patch_bias,
    const Tensor* cls_token, const Tensor* register_tokens, const Tensor* base_pos_embed,
    Tensor* output, int patch_h, int patch_w, int num_registers, int base_grid_h
) {
    if (!image || !patch_weight || !output || !image->data || !patch_weight->data || !output->data) return;
    if (image->ndim != 4 || output->ndim != 3 || patch_h <= 0 || patch_w <= 0) return;
    int B = image->shape[0], C = image->shape[1], H = image->shape[2], W = image->shape[3];
    if (B <= 0 || C <= 0 || H <= 0 || W <= 0 || (H % patch_h) != 0 || (W % patch_w) != 0) return;
    int gh = H / patch_h, gw = W / patch_w, npatches = gh * gw, pdim = C * patch_h * patch_w;
    int D = output->shape[2];
    int has_cls = (cls_token && cls_token->data && cls_token->size >= (size_t)D) ? 1 : 0;
    int R = (num_registers > 0 && register_tokens && register_tokens->data &&
             register_tokens->size >= (size_t)num_registers * (size_t)D) ? num_registers : 0;
    int pfx = has_cls + R;
    if (D <= 0 || output->shape[0] != B || output->shape[1] != pfx + npatches) return;

    int w_conv = 0;
    if (patch_weight->ndim == 4 && patch_weight->shape[0] == D && patch_weight->shape[1] == C &&
        patch_weight->shape[2] == patch_h && patch_weight->shape[3] == patch_w) w_conv = 1;
    else if (!(patch_weight->ndim == 2 && patch_weight->shape[0] == pdim && patch_weight->shape[1] == D)) return;

    CrtDinoPatchCfg cfg{};
    cfg.B = B; cfg.C = C; cfg.H = H; cfg.W = W; cfg.gh = gh; cfg.gw = gw; cfg.npatches = npatches;
    cfg.patch_h = patch_h; cfg.patch_w = patch_w; cfg.pdim = pdim; cfg.D = D;
    cfg.has_cls = has_cls; cfg.R = R; cfg.pfx = pfx; cfg.S_out = pfx + npatches;
    cfg.w_conv = w_conv;
    cfg.has_bias = (patch_bias && patch_bias->data && patch_bias->size >= (size_t)D) ? 1 : 0;
    cfg.cls_po = -1; cfg.sp_po = -1; cfg.bgh = 0; cfg.bgw = 0;
    if (base_pos_embed && base_pos_embed->data && base_pos_embed->size >= (size_t)D) {
        int rows = (int)(base_pos_embed->size / (size_t)D);
        if (base_grid_h > 0) {
            if (rows > 1 && ((rows - 1) % base_grid_h) == 0 && (rows % base_grid_h) != 0) {
                cfg.cls_po = 0; cfg.sp_po = 1; cfg.bgh = base_grid_h; cfg.bgw = (rows - 1) / base_grid_h;
            } else if ((rows % base_grid_h) == 0) {
                cfg.sp_po = 0; cfg.bgh = base_grid_h; cfg.bgw = rows / base_grid_h;
            }
        } else {
            int sq0 = (int)(std::sqrt((double)rows) + 0.5);
            if (sq0 > 0 && sq0 * sq0 == rows) {
                cfg.sp_po = 0; cfg.bgh = sq0; cfg.bgw = sq0;
            } else if (rows > 1) {
                int sq1 = (int)(std::sqrt((double)(rows - 1)) + 0.5);
                if (sq1 > 0 && sq1 * sq1 == (rows - 1)) { cfg.cls_po = 0; cfg.sp_po = 1; cfg.bgh = sq1; cfg.bgw = sq1; }
            }
        }
    }
    cfg.dt_img = image->dtype; cfg.dt_w = patch_weight->dtype;
    cfg.dt_b = cfg.has_bias ? patch_bias->dtype : DTYPE_FLOAT32;
    cfg.dt_cls = has_cls ? cls_token->dtype : DTYPE_FLOAT32;
    cfg.dt_reg = (R > 0) ? register_tokens->dtype : DTYPE_FLOAT32;
    cfg.dt_pos = (cfg.sp_po >= 0) ? base_pos_embed->dtype : DTYPE_FLOAT32;
    cfg.dt_out = output->dtype;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dimg = crt_upload_input(0, image);
    const void* dw = crt_upload_input(1, patch_weight);
    const void* db = cfg.has_bias ? crt_upload_input(2, patch_bias) : nullptr;
    const void* dcls = has_cls ? crt_upload_input(3, cls_token) : nullptr;
    const void* dreg = (R > 0) ? crt_upload_input(4, register_tokens) : nullptr;
    const void* dpos = (cfg.sp_po >= 0) ? crt_upload_input(5, base_pos_embed) : nullptr;
    void* dout = crt_prepare_output(6, output);
    if (!dimg || !dw || !dout) return;

    size_t total = (size_t)B * (size_t)cfg.S_out * (size_t)D;
    int record_patch_tel = 0;
    int patch_eff_tc = VISION_TC_MODE_FP16_TC;
    uint64_t patch_tiles = 0, patch_act_wb = 0, patch_fp32_wb = 0;
    if (crt_p23_patch_tc_enabled(cfg.dt_w)) {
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
        cudaStream_t st = crt_ds_stream(ws);
        (void)cudaGetLastError();
        crt_dinov3_patch_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, st>>>(total, cfg, dimg, dw, db, dcls, dreg, dpos, dout);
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
            size_t b_off = (size_t)b * (size_t)cfg.S_out * (size_t)D;
            for (int s = 0; s < cfg.pfx; ++s) {
                for (int d = 0; d < D; ++d) crt_eval_dinov3_patch(b_off + (size_t)s * (size_t)D + (size_t)d, cfg, dimg, dw, db, dcls, dreg, dpos, dout);
            }
            for (int p = 0; p < npatches; ++p) {
                int ih = p / gw, iw = p % gw;
                size_t po = b_off + (size_t)(cfg.pfx + p) * (size_t)D;
                const float* src = omat.data() + ((size_t)b * (size_t)npatches + (size_t)p) * (size_t)D;
                for (int d = 0; d < D; ++d) {
                    double v = (double)src[d];
                    if (cfg.has_bias) v += crt_read_as_double(db, cfg.dt_b, (size_t)d);
                    if (cfg.sp_po >= 0 && dpos && cfg.bgh > 0 && cfg.bgw > 0) {
                        float fy = (gh > 1) ? ((float)ih * (float)(cfg.bgh - 1) / (float)(gh - 1)) : 0.0f;
                        float fx = (gw > 1) ? ((float)iw * (float)(cfg.bgw - 1) / (float)(gw - 1)) : 0.0f;
                        int y0 = (int)floorf(fy), x0 = (int)floorf(fx);
                        int y1 = (y0 + 1 < cfg.bgh) ? (y0 + 1) : (cfg.bgh - 1);
                        int x1 = (x0 + 1 < cfg.bgw) ? (x0 + 1) : (cfg.bgw - 1);
                        double wy = (double)(fy - (float)y0), wx = (double)(fx - (float)x0);
                        double v00 = crt_read_as_double(dpos, cfg.dt_pos, ((size_t)cfg.sp_po + (size_t)y0 * (size_t)cfg.bgw + (size_t)x0) * (size_t)D + (size_t)d);
                        double v01 = crt_read_as_double(dpos, cfg.dt_pos, ((size_t)cfg.sp_po + (size_t)y0 * (size_t)cfg.bgw + (size_t)x1) * (size_t)D + (size_t)d);
                        double v10 = crt_read_as_double(dpos, cfg.dt_pos, ((size_t)cfg.sp_po + (size_t)y1 * (size_t)cfg.bgw + (size_t)x0) * (size_t)D + (size_t)d);
                        double v11 = crt_read_as_double(dpos, cfg.dt_pos, ((size_t)cfg.sp_po + (size_t)y1 * (size_t)cfg.bgw + (size_t)x1) * (size_t)D + (size_t)d);
                        v += (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11);
                    }
                    crt_write_from_double(dout, cfg.dt_out, po + (size_t)d, v);
                }
            }
        }
#endif
    } else {
#if defined(__CUDACC__)
        cudaStream_t st = crt_ds_stream(ws);
        crt_dinov3_patch_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, st>>>(total, cfg, dimg, dw, db, dcls, dreg, dpos, dout);
#else
        for (size_t i = 0; i < total; ++i) crt_eval_dinov3_patch(i, cfg, dimg, dw, db, dcls, dreg, dpos, dout);
#endif
    }
    crt_download_output(output, dout);
    if (record_patch_tel) {
        crt_p23_record_patch_tc_telemetry(patch_eff_tc, patch_tiles, patch_act_wb, patch_fp32_wb);
    }
}

struct CrtDinoRopeCfg {
    int rank, B, Hh, S, D, nbands, half_d, pfx, n_sp, gh, gw, coord_mode, interleaved;
    int dt_in, dt_fq, dt_out;
};

CRT_HOST_DEVICE static void crt_eval_dinov3_rope(
    size_t tid, const CrtDinoRopeCfg& cfg, const void* din, const void* dfq, void* dout
) {
    int s = (int)(tid % (size_t)cfg.S);
    size_t tmp = tid / (size_t)cfg.S;
    int h = (int)(tmp % (size_t)cfg.Hh);
    int b = (int)(tmp / (size_t)cfg.Hh);
    size_t base = (cfg.rank == 4)
        ? ((((size_t)b * (size_t)cfg.Hh + (size_t)h) * (size_t)cfg.S + (size_t)s) * (size_t)cfg.D)
        : ((((size_t)b * (size_t)cfg.S + (size_t)s) * (size_t)cfg.Hh + (size_t)h) * (size_t)cfg.D);

    if (s < cfg.pfx || cfg.n_sp <= 0 || cfg.gh <= 0 || cfg.gw <= 0) {
        for (int d = 0; d < cfg.D; ++d) {
            crt_write_from_double(dout, cfg.dt_out, base + (size_t)d, crt_read_as_double(din, cfg.dt_in, base + (size_t)d));
        }
        return;
    }
    int p = s - cfg.pfx, ih = p / cfg.gw, iw = p % cfg.gw;
    double cy = (cfg.coord_mode == 0) ? (2.0 * ((double)ih + 0.5) / (double)cfg.gh - 1.0) : (double)ih;
    double cx = (cfg.coord_mode == 0) ? (2.0 * ((double)iw + 0.5) / (double)cfg.gw - 1.0) : (double)iw;
    for (int k = 0; k < cfg.nbands; ++k) {
        double fq = crt_read_as_double(dfq, cfg.dt_fq, (size_t)k);
        double ay = cy * fq, ax = cx * fq;
        double cyc = cos(ay), cys = sin(ay), cxc = cos(ax), cxs = sin(ax);
        size_t y0 = cfg.interleaved ? (size_t)(2 * k) : (size_t)k;
        size_t y1 = cfg.interleaved ? (size_t)(2 * k + 1) : (size_t)(k + cfg.half_d);
        size_t x0 = cfg.interleaved ? (size_t)(cfg.half_d + 2 * k) : (size_t)(cfg.nbands + k);
        size_t x1 = cfg.interleaved ? (size_t)(cfg.half_d + 2 * k + 1) : (size_t)(cfg.nbands + k + cfg.half_d);
        double vy0 = crt_read_as_double(din, cfg.dt_in, base + y0);
        double vy1 = crt_read_as_double(din, cfg.dt_in, base + y1);
        double vx0 = crt_read_as_double(din, cfg.dt_in, base + x0);
        double vx1 = crt_read_as_double(din, cfg.dt_in, base + x1);
        crt_write_from_double(dout, cfg.dt_out, base + y0, vy0 * cyc - vy1 * cys);
        crt_write_from_double(dout, cfg.dt_out, base + y1, vy0 * cys + vy1 * cyc);
        crt_write_from_double(dout, cfg.dt_out, base + x0, vx0 * cxc - vx1 * cxs);
        crt_write_from_double(dout, cfg.dt_out, base + x1, vx0 * cxs + vx1 * cxc);
    }
}

#if defined(__CUDACC__)
__global__ static void crt_dinov3_rope_kernel(
    size_t total, CrtDinoRopeCfg cfg, const void* din, const void* dfq, void* dout
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid < total) crt_eval_dinov3_rope(tid, cfg, din, dfq, dout);
}
#endif

extern "C" void dinov3_axial_rope_forward(
    const Tensor* input, const Tensor* inv_freq, const Tensor* ref_image,
    Tensor* output, int num_heads, int prefix_len,
    int patch_h, int patch_w, int coord_mode, int interleaved
) {
    if (!input || !inv_freq || !output || !input->data || !inv_freq->data || !output->data) return;
    if (input->ndim != 3 && input->ndim != 4) return;
    int rank = input->ndim, B = input->shape[0];
    int Hh = (rank == 4) ? input->shape[1] : num_heads;
    int S = (rank == 4) ? input->shape[2] : input->shape[1];
    if (B <= 0 || Hh <= 0 || S <= 0) return;
    int D = (rank == 4) ? input->shape[3] : (input->shape[2] / Hh);
    if (D <= 0 || (D % 4) != 0) return;
    int nbands = D / 4;
    if ((int)inv_freq->size < nbands) return;
    int pfx = prefix_len > 0 ? prefix_len : 0;
    int n_sp = S - pfx, gh = 0, gw = 0;
    if (ref_image && ref_image->ndim == 4 && patch_h > 0 && patch_w > 0) {
        gh = ref_image->shape[2] / patch_h;
        gw = ref_image->shape[3] / patch_w;
    }
    if (gh * gw != n_sp) {
        if (patch_h > 0 && patch_w > 0 && patch_h * patch_w == n_sp) { gh = patch_h; gw = patch_w; }
        else { int sq = (int)(std::sqrt((double)(n_sp > 0 ? n_sp : 1)) + 0.5); gh = sq > 0 ? sq : 1; gw = n_sp / gh; }
    }

    CrtDinoRopeCfg cfg{};
    cfg.rank = rank; cfg.B = B; cfg.Hh = Hh; cfg.S = S; cfg.D = D;
    cfg.nbands = nbands; cfg.half_d = D / 2; cfg.pfx = pfx; cfg.n_sp = n_sp;
    cfg.gh = gh; cfg.gw = gw; cfg.coord_mode = coord_mode; cfg.interleaved = interleaved;
    cfg.dt_in = input->dtype; cfg.dt_fq = inv_freq->dtype; cfg.dt_out = output->dtype;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, input);
    const void* dfq = crt_upload_input(1, inv_freq);
    void* dout = crt_prepare_output(2, output);
    if (!din || !dfq || !dout) return;

    size_t total = (size_t)B * (size_t)Hh * (size_t)S;
#if defined(__CUDACC__)
    cudaStream_t st = crt_ds_stream(ws);
    crt_dinov3_rope_kernel<<<(unsigned int)((total + 127) / 128), 128, 0, st>>>(total, cfg, din, dfq, dout);
#else
    for (size_t i = 0; i < total; ++i) crt_eval_dinov3_rope(i, cfg, din, dfq, dout);
#endif
    crt_download_output(output, dout);
}

struct CrtSam2DecodeCfg {
    int B, S, C, M, C_up, r, up_cols, gh, gw, OH, OW, has_b, act_gelu;
    int dt_img, dt_hyp, dt_w, dt_b, dt_out;
};

CRT_HOST_DEVICE static void crt_eval_sam2_decode(
    size_t tid, const CrtSam2DecodeCfg& cfg,
    const void* dimg, const void* dhyp, const void* dw, const void* db, void* dout
) {
    int ow = (int)(tid % (size_t)cfg.OW);
    size_t t1 = tid / (size_t)cfg.OW;
    int oh = (int)(t1 % (size_t)cfg.OH);
    size_t t2 = t1 / (size_t)cfg.OH;
    int m = (int)(t2 % (size_t)cfg.M);
    int b = (int)(t2 / (size_t)cfg.M);

    int ih = oh / cfg.r, sh = oh % cfg.r;
    int iw = ow / cfg.r, sw = ow % cfg.r;
    int s_idx = ih * cfg.gw + iw;
    int sub_base = (sh * cfg.r + sw) * cfg.C_up;
    size_t x_off = ((size_t)b * (size_t)cfg.S + (size_t)s_idx) * (size_t)cfg.C;
    size_t h_off = ((size_t)b * (size_t)cfg.M + (size_t)m) * (size_t)cfg.C_up;

    double acc = 0.0;
    for (int d = 0; d < cfg.C_up; ++d) {
        int col = sub_base + d;
        double v = cfg.has_b ? crt_read_as_double(db, cfg.dt_b, (size_t)col) : 0.0;
        for (int c = 0; c < cfg.C; ++c) {
            v += crt_read_as_double(dimg, cfg.dt_img, x_off + (size_t)c) *
                 crt_read_as_double(dw, cfg.dt_w, (size_t)c * (size_t)cfg.up_cols + (size_t)col);
        }
        if (cfg.act_gelu) {
            double k = 0.7978845608028654 * (v + 0.044715 * v * v * v);
            v = 0.5 * v * (1.0 + tanh(k));
        }
        acc += crt_read_as_double(dhyp, cfg.dt_hyp, h_off + (size_t)d) * v;
    }
    crt_write_from_double(dout, cfg.dt_out, tid, acc);
}

#if defined(__CUDACC__)
__global__ static void crt_sam2_decode_kernel(
    size_t total, CrtSam2DecodeCfg cfg,
    const void* dimg, const void* dhyp, const void* dw, const void* db, void* dout
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid < total) crt_eval_sam2_decode(tid, cfg, dimg, dhyp, dw, db, dout);
}
#endif

extern "C" void sam2_decode_masks_forward(
    const Tensor* img_tokens, const Tensor* hyper_in,
    const Tensor* up_weight, const Tensor* up_bias,
    Tensor* masks_out, int grid_h, int grid_w, int scale_factor, int act_gelu
) {
    if (!img_tokens || !hyper_in || !up_weight || !masks_out) return;
    if (!img_tokens->data || !hyper_in->data || !up_weight->data || !masks_out->data) return;
    if (img_tokens->ndim != 3 || hyper_in->ndim != 3 || up_weight->ndim != 2 || masks_out->ndim != 4) return;
    int B = img_tokens->shape[0], S = img_tokens->shape[1], C = img_tokens->shape[2];
    int M = hyper_in->shape[1], C_up = hyper_in->shape[2];
    int r = scale_factor > 0 ? scale_factor : 4;
    int up_cols = r * r * C_up;
    if (B <= 0 || S <= 0 || C <= 0 || M <= 0 || C_up <= 0) return;
    if (up_weight->shape[0] != C || up_weight->shape[1] != up_cols) return;
    int gh = grid_h, gw = grid_w;
    if (gh <= 0 || gw <= 0 || gh * gw != S) {
        int sq = (int)(std::sqrt((double)S) + 0.5);
        gh = sq > 0 ? sq : 1; gw = S / gh;
    }
    if (gh * gw != S || masks_out->shape[0] != B || masks_out->shape[1] != M ||
        masks_out->shape[2] != gh * r || masks_out->shape[3] != gw * r) return;

    CrtSam2DecodeCfg cfg{};
    cfg.B = B; cfg.S = S; cfg.C = C; cfg.M = M; cfg.C_up = C_up; cfg.r = r;
    cfg.up_cols = up_cols; cfg.gh = gh; cfg.gw = gw; cfg.OH = gh * r; cfg.OW = gw * r;
    cfg.has_b = (up_bias && up_bias->data && up_bias->size >= (size_t)up_cols) ? 1 : 0;
    cfg.act_gelu = act_gelu;
    cfg.dt_img = img_tokens->dtype; cfg.dt_hyp = hyper_in->dtype;
    cfg.dt_w = up_weight->dtype; cfg.dt_b = cfg.has_b ? up_bias->dtype : DTYPE_FLOAT32;
    cfg.dt_out = masks_out->dtype;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* dimg = crt_upload_input(0, img_tokens);
    const void* dhyp = crt_upload_input(1, hyper_in);
    const void* dw = crt_upload_input(2, up_weight);
    const void* db = cfg.has_b ? crt_upload_input(3, up_bias) : nullptr;
    void* dout = crt_prepare_output(4, masks_out);
    if (!dimg || !dhyp || !dw || !dout) return;

    size_t total = (size_t)B * (size_t)M * (size_t)cfg.OH * (size_t)cfg.OW;
#if defined(__CUDACC__)
    cudaStream_t st = crt_ds_stream(ws);
    crt_sam2_decode_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, st>>>(total, cfg, dimg, dhyp, dw, db, dout);
#else
    for (size_t i = 0; i < total; ++i) crt_eval_sam2_decode(i, cfg, dimg, dhyp, dw, db, dout);
#endif
    crt_download_output(masks_out, dout);
}
