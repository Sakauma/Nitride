#include "cuda_runtime_internal.cuh"

#if defined(__CUDACC__)
static cudaStream_t crt_graph_stream(CrtWorkspace& ws) {
    if (!ws.stream_ready) {
        if (cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking) == cudaSuccess) {
            ws.stream_ready = true;
        }
    }
    return ws.stream;
}

CRT_GLOBAL static void crt_clamp_relu_kernel(void* dy, int dty, size_t n) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= n) return;
    double v = crt_read_as_double(dy, dty, idx);
    crt_write_from_double(dy, dty, idx, isnan(v) ? NAN : (v > 0.0 ? v : 0.0));
}

CRT_GLOBAL static void crt_add_norm_kernel(
    const void* da, int dta, const void* db, int dtb,
    const void* dsc, int dtsc, const void* dbi, int dtbi, int has_bi,
    void* dsum, int dtsum, int write_sum, void* dnorm, int dtnorm,
    size_t outer, size_t norm_size, float eps, int is_rms
) {
    size_t row = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (row >= outer) return;
    size_t base = row * norm_size;
    double mean = 0.0;
    if (!is_rms) {
        for (size_t i = 0; i < norm_size; ++i) {
            double s = crt_read_as_double(da, dta, base + i) + crt_read_as_double(db, dtb, base + i);
            if (write_sum) crt_write_from_double(dsum, dtsum, base + i, s);
            mean += s;
        }
        mean /= (double)norm_size;
    }
    double sq = 0.0;
    for (size_t i = 0; i < norm_size; ++i) {
        double s = crt_read_as_double(da, dta, base + i) + crt_read_as_double(db, dtb, base + i);
        if (is_rms && write_sum) crt_write_from_double(dsum, dtsum, base + i, s);
        double d = s - mean;
        sq += d * d;
    }
    double inv = 1.0 / sqrt(sq / (double)norm_size + (double)eps);
    for (size_t i = 0; i < norm_size; ++i) {
        double s = crt_read_as_double(da, dta, base + i) + crt_read_as_double(db, dtb, base + i);
        double sc = crt_read_as_double(dsc, dtsc, i);
        double bi = (!is_rms && has_bi) ? crt_read_as_double(dbi, dtbi, i) : 0.0;
        crt_write_from_double(dnorm, dtnorm, base + i, (s - mean) * inv * sc + bi);
    }
}

CRT_GLOBAL static void crt_split_cols_kernel(
    const uint8_t* src, uint8_t* dst, size_t rows, size_t src_row_bytes, size_t src_off_bytes, size_t copy_bytes
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = rows * copy_bytes;
    if (idx >= total) return;
    size_t r = idx / copy_bytes;
    size_t b = idx % copy_bytes;
    dst[r * copy_bytes + b] = src[r * src_row_bytes + src_off_bytes + b];
}
#endif

static void crt_apply_relu_inplace(Tensor* Y) {
    if (!Y || !Y->data || Y->size == 0) return;
    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, Y);
    void* dout = (din == Y->data) ? Y->data : crt_prepare_output(1, Y);
    if (!din || !dout) return;
    if (dout != din) {
#if defined(__CUDACC__)
        cudaMemcpyAsync(dout, din, Y->size * crt_dtype_bytes(Y->dtype), cudaMemcpyDeviceToDevice, crt_graph_stream(ws));
#else
        memcpy(dout, din, Y->size * crt_dtype_bytes(Y->dtype));
#endif
    }
#if defined(__CUDACC__)
    int threads = 256;
    int blocks = (int)((Y->size + (size_t)threads - 1) / (size_t)threads);
    crt_clamp_relu_kernel<<<blocks, threads, 0, crt_graph_stream(ws)>>>(dout, (int)Y->dtype, Y->size);
#else
    for (size_t i = 0; i < Y->size; ++i) {
        double v = crt_read_as_double(dout, (int)Y->dtype, i);
        crt_write_from_double(dout, (int)Y->dtype, i, isnan(v) ? NAN : (v > 0.0 ? v : 0.0));
    }
#endif
    crt_download_output(Y, dout);
}

static void crt_run_add_norm(const Tensor* A, const Tensor* B, const Tensor* scale, const Tensor* bias,
                             Tensor* sum_out, Tensor* norm_out, int axis, float epsilon, int is_rms) {
    if (!A || !B || !scale || !norm_out || !A->data || !B->data || !scale->data || !norm_out->data) return;
    if (A->size != B->size || A->size != norm_out->size || A->size == 0) return;
    int ax = axis < 0 ? (axis + A->ndim) : axis;
    if (ax < 0 || ax >= A->ndim) return;
    size_t outer = 1, norm_size = 1;
    for (int i = 0; i < ax; ++i) outer *= (size_t)A->shape[i];
    for (int i = ax; i < A->ndim; ++i) norm_size *= (size_t)A->shape[i];
    int has_bi = (!is_rms && bias && bias->data && bias->size >= norm_size) ? 1 : 0;
    int write_sum = (sum_out && sum_out->data && sum_out->size == A->size) ? 1 : 0;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* da = crt_upload_input(0, A);
    const void* db = crt_upload_input(1, B);
    const void* dsc = crt_upload_input(2, scale);
    const void* dbi = has_bi ? crt_upload_input(3, bias) : nullptr;
    void* dsum = write_sum ? crt_prepare_output(4, sum_out) : nullptr;
    void* dnorm = crt_prepare_output(5, norm_out);
    if (!da || !db || !dsc || !dnorm) return;
#if defined(__CUDACC__)
    int threads = 256;
    int blocks = (int)((outer + (size_t)threads - 1) / (size_t)threads);
    crt_add_norm_kernel<<<blocks, threads, 0, crt_graph_stream(ws)>>>(
        da, (int)A->dtype, db, (int)B->dtype, dsc, (int)scale->dtype,
        dbi, has_bi ? (int)bias->dtype : 0, has_bi,
        dsum, write_sum ? (int)sum_out->dtype : 0, write_sum,
        dnorm, (int)norm_out->dtype, outer, norm_size, epsilon, is_rms
    );
#else
    for (size_t r = 0; r < outer; ++r) {
        size_t base = r * norm_size;
        double mean = 0.0;
        if (!is_rms) {
            for (size_t i = 0; i < norm_size; ++i) {
                double s = crt_read_as_double(da, (int)A->dtype, base + i) + crt_read_as_double(db, (int)B->dtype, base + i);
                if (write_sum) crt_write_from_double(dsum, (int)sum_out->dtype, base + i, s);
                mean += s;
            }
            mean /= (double)norm_size;
        }
        double sq = 0.0;
        for (size_t i = 0; i < norm_size; ++i) {
            double s = crt_read_as_double(da, (int)A->dtype, base + i) + crt_read_as_double(db, (int)B->dtype, base + i);
            if (is_rms && write_sum) crt_write_from_double(dsum, (int)sum_out->dtype, base + i, s);
            double d = s - mean;
            sq += d * d;
        }
        double inv = 1.0 / sqrt(sq / (double)norm_size + (double)epsilon);
        for (size_t i = 0; i < norm_size; ++i) {
            double s = crt_read_as_double(da, (int)A->dtype, base + i) + crt_read_as_double(db, (int)B->dtype, base + i);
            double sc = crt_read_as_double(dsc, (int)scale->dtype, i);
            double bi = has_bi ? crt_read_as_double(dbi, (int)bias->dtype, i) : 0.0;
            crt_write_from_double(dnorm, (int)norm_out->dtype, base + i, (s - mean) * inv * sc + bi);
        }
    }
#endif
    if (write_sum) crt_download_output(sum_out, dsum);
    crt_download_output(norm_out, dnorm);
}

static inline Tensor* crt_gslot(std::vector<Tensor>& slots, int idx) {
    return (idx >= 0 && idx < (int)slots.size()) ? &slots[(size_t)idx] : nullptr;
}

#if defined(__CUDACC__)
static inline bool crt_graph_stream_capturing(cudaStream_t st) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(st, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone;
}
#endif

int crt_dispatch_graph_steps(std::vector<Tensor>& dev_slots, const GraphExecStep* steps, int num_steps) {
    int ok = 1;
    const int do_prof = crt_profiler_is_enabled();
    for (int s = 0; s < num_steps; ++s) {
        const GraphExecStep* st = &steps[s];
        uint64_t t0_ns = 0;
        if (do_prof) {
#if defined(__CUDACC__)
            CrtWorkspace& pws = crt_workspace();
            if (pws.stream_ready && !crt_graph_stream_capturing(pws.stream)) cudaStreamSynchronize(pws.stream);
#endif
            t0_ns = crt_prof_now_ns();
        }
        Tensor* in0 = crt_gslot(dev_slots, st->inputs[0]);
        Tensor* in1 = crt_gslot(dev_slots, st->inputs[1]);
        Tensor* in2 = crt_gslot(dev_slots, st->inputs[2]);
        Tensor* in3 = crt_gslot(dev_slots, st->inputs[3]);
        Tensor* in4 = crt_gslot(dev_slots, st->inputs[4]);
        Tensor* in5 = crt_gslot(dev_slots, st->inputs[5]);
        Tensor* in6 = crt_gslot(dev_slots, st->inputs[6]);
        Tensor* in7 = crt_gslot(dev_slots, st->inputs[7]);
        Tensor* in8 = crt_gslot(dev_slots, st->inputs[8]);
        Tensor* in9 = crt_gslot(dev_slots, st->inputs[9]);
        Tensor* in10 = crt_gslot(dev_slots, st->inputs[10]);
        Tensor* out0 = crt_gslot(dev_slots, st->outputs[0]);
        Tensor* out1 = crt_gslot(dev_slots, st->outputs[1]);
        Tensor* out2 = crt_gslot(dev_slots, st->outputs[2]);
        Tensor* out3 = crt_gslot(dev_slots, st->outputs[3]);

        switch (st->opcode) {
            case GOP_NOOP:
                if (in0 && out0 && in0->data && out0->data && in0->data != out0->data && out0->size > 0) {
                    if (in0->dtype == out0->dtype) {
                        CrtWorkspace& w = crt_workspace();
                        std::lock_guard<std::mutex> lk(w.mtx);
                        size_t nb = out0->size * crt_dtype_bytes(out0->dtype);
#if defined(__CUDACC__)
                        cudaMemcpyAsync(out0->data, in0->data, nb, cudaMemcpyDeviceToDevice, crt_graph_stream(w));
#else
                        memcpy(out0->data, in0->data, nb);
#endif
                    } else {
                        cast_forward(in0, out0);
                    }
                }
                break;
            case GOP_RELU: relu_forward(in0, out0); break;
            case GOP_SIGMOID: sigmoid_forward(in0, out0); break;
            case GOP_TANH: tanh_forward(in0, out0); break;
            case GOP_EXP: exp_forward(in0, out0); break;
            case GOP_LOG: log_forward(in0, out0); break;
            case GOP_SQRT: sqrt_forward(in0, out0); break;
            case GOP_ABS: abs_forward(in0, out0); break;
            case GOP_NEG: neg_forward(in0, out0); break;
            case GOP_RECIPROCAL: reciprocal_forward(in0, out0); break;
            case GOP_CEIL: ceil_forward(in0, out0); break;
            case GOP_FLOOR: floor_forward(in0, out0); break;
            case GOP_COS: cos_forward(in0, out0); break;
            case GOP_SIN: sin_forward(in0, out0); break;
            case GOP_ERF: erf_forward(in0, out0); break;
            case GOP_GELU: gelu_forward(in0, out0); break;
            case GOP_GELU_MODE: gelu_forward_mode(in0, out0, st->iparams[0]); break;
            case GOP_SWISH: swish_forward(in0, out0, st->fparams[0]); break;
            case GOP_HARD_SWISH: hard_swish_forward(in0, out0); break;
            case GOP_HARD_SIGMOID: hard_sigmoid_forward(in0, out0, st->fparams[0], st->fparams[1]); break;
            case GOP_SOFTPLUS: softplus_forward(in0, out0); break;
            case GOP_MISH: mish_forward(in0, out0); break;
            case GOP_ELU: elu_forward(in0, out0, st->fparams[0]); break;
            case GOP_SELU: selu_forward(in0, out0, st->fparams[0], st->fparams[1]); break;
            case GOP_LEAKY_RELU: leaky_relu_forward(in0, out0, st->fparams[0]); break;
            case GOP_CLIP: clip_forward(in0, out0, in1, in2); break;
            case GOP_CAST: cast_with_options_forward(in0, out0, st->iparams[0], st->iparams[1]); break;
            case GOP_IDENTITY: identity_forward(in0, out0); break;
            case GOP_ADD: add_forward(in0, in1, out0); break;
            case GOP_SUB: sub_forward(in0, in1, out0); break;
            case GOP_MUL: mul_forward(in0, in1, out0); break;
            case GOP_DIV: div_forward(in0, in1, out0); break;
            case GOP_POW: pow_forward(in0, in1, out0); break;
            case GOP_MAX: max_forward(in0, in1, out0); break;
            case GOP_MIN: min_forward(in0, in1, out0); break;
            case GOP_WHERE: where_forward(in0, in1, in2, out0); break;
            case GOP_SWIGLU: if (!in1) gated_act_split_forward(in0, out0, 0, 0, st->fparams[0]); else swiglu_forward(in0, in1, out0, st->fparams[0]); break;
            case GOP_MATMUL: matmul_forward(in0, in1, out0); break;
            case GOP_SPLIT_COLS: {
                Tensor* outs[8] = {nullptr};
                int n_out = st->num_outputs > 8 ? 8 : st->num_outputs;
                for (int k = 0; k < n_out; ++k) outs[k] = crt_gslot(dev_slots, st->outputs[k]);
                split_last_dim_forward(in0, outs, st->iparams, n_out);
                break;
            }
            case GOP_GEMM:
                gemm_forward(in0, in1, in2, out0, st->fparams[0], st->fparams[1], st->iparams[0], st->iparams[1]);
                break;
            case GOP_GEMM_RELU:
                gemm_relu_forward(in0, in1, in2, out0, st->fparams[0], st->fparams[1], st->iparams[0], st->iparams[1]);
                break;
            case GOP_CONV2D:
            case GOP_CONV2D_RELU: {
                int pads[4] = {st->iparams[0], st->iparams[1], st->iparams[2], st->iparams[3]};
                int strides[2] = {st->iparams[4], st->iparams[5]};
                int dilations[2] = {st->iparams[6], st->iparams[7]};
                ConvParams cp = {pads, strides, dilations, st->iparams[8]};
                if (st->opcode == GOP_CONV2D_RELU) conv2d_relu_forward(in0, in1, in2, out0, &cp);
                else conv2d_forward(in0, in1, in2, out0, &cp);
                break;
            }
            case GOP_SOFTMAX: softmax_forward(in0, out0, st->iparams[0]); break;
            case GOP_LOG_SOFTMAX: log_softmax_forward(in0, out0, st->iparams[0]); break;
            case GOP_LAYER_NORM: layer_norm_forward(in0, in1, in2, out0, st->iparams[0], st->fparams[0]); break;
            case GOP_LAYER_NORM_STASH: layer_norm_float_stash_forward(in0, in1, in2, out0, st->iparams[0], st->fparams[0]); break;
            case GOP_RMS_NORM: rms_normalization_forward(in0, in1, out0, st->iparams[0], st->fparams[0], st->iparams[1]); break;
            case GOP_ADD_LAYER_NORM: add_layer_norm_forward(in0, in1, in2, in3, out1, out0, st->iparams[0], st->fparams[0]); break;
            case GOP_ADD_RMS_NORM: add_rms_norm_forward(in0, in1, in2, out1, out0, st->iparams[0], st->fparams[0]); break;
            case GOP_BATCH_NORM: batch_norm_forward(in0, in1, in2, in3, in4, out0, st->fparams[0]); break;
            case GOP_GLOBAL_AVG_POOL: global_average_pool_forward(in0, out0); break;
            case GOP_MAX_POOL: {
                int pads[4] = {st->iparams[0], st->iparams[1], st->iparams[2], st->iparams[3]};
                int strides[2] = {st->iparams[4], st->iparams[5]};
                int dilations[2] = {st->iparams[6], st->iparams[7]};
                int kshape[2] = {st->iparams[8], st->iparams[9]};
                PoolParams pp = {pads, strides, dilations, kshape};
                max_pool_forward(in0, out0, &pp);
                break;
            }
            case GOP_REDUCE_MEAN:
            case GOP_REDUCE_SUM: {
                int axes[14];
                int n_ax = st->iparams[0] > 14 ? 14 : st->iparams[0];
                for (int k = 0; k < n_ax; ++k) axes[k] = st->iparams[2 + k];
                ReduceParams rp = {axes, n_ax, st->iparams[1]};
                if (st->opcode == GOP_REDUCE_MEAN) reduce_mean_forward(in0, out0, &rp);
                else reduce_sum_forward(in0, out0, &rp);
                break;
            }
            case GOP_TRANSPOSE: {
                int perm[16];
                for (int k = 0; k < 16; ++k) perm[k] = st->iparams[k];
                transpose_forward(in0, out0, perm);
                break;
            }
            case GOP_GATHER: gather_forward(in0, in1, out0, st->iparams[0]); break;
            case GOP_CONCAT: {
                const Tensor* ins[8] = {nullptr};
                int n_in = st->num_inputs > 8 ? 8 : st->num_inputs;
                for (int k = 0; k < n_in; ++k) ins[k] = crt_gslot(dev_slots, st->inputs[k]);
                concat_forward(ins, n_in, out0, st->iparams[0]);
                break;
            }
            case GOP_SLICE: {
                int starts[8], steps_a[8];
                for (int k = 0; k < 8; ++k) {
                    starts[k] = st->iparams[k];
                    steps_a[k] = st->iparams[8 + k];
                }
                slice_forward(in0, out0, starts, steps_a);
                break;
            }
            case GOP_ATTENTION_EXT:
                attention_ext_forward(
                    in0, in1, in2, in3, in4, in5, in6,
                    out0, out1, out2, out3,
                    st->iparams[0], st->iparams[1],
                    st->fparams[0], st->iparams[2], st->fparams[1],
                    st->iparams[3], st->iparams[4], st->iparams[5], st->iparams[6]
                );
                break;
            case GOP_RESIZE_EXT: {
                int nd = st->iparams[0];
                if (nd < 0 || nd > 8) { ok = 0; break; }
                resize_ext_forward(
                    in0, out0, st->dparams, st->dparams + 8, st->iparams + 7, st->iparams[1],
                    st->iparams[2], st->iparams[3], st->iparams[4],
                    st->fparams[0], st->iparams[5], st->fparams[1], st->iparams[6]
                );
                break;
            }
            case GOP_ROTARY_EMBEDDING:
                rotary_embedding_forward(in0, in1, in2, in3, out0, st->iparams[0], st->iparams[1], st->iparams[2]);
                break;
            case GOP_CAUSAL_CONV_STATE:
                causal_conv_with_state_forward(in0, in1, in2, in3, out0, out1, st->iparams[0]);
                break;
            case GOP_LINEAR_ATTENTION:
                linear_attention_forward(
                    in0, in1, in2, in3, in4, in5, out0, out1,
                    st->iparams[0], st->iparams[1], st->fparams[0], st->iparams[2]
                );
                break;
            case GOP_FLASH_ATTENTION:
                flash_attention_strided_forward(
                    in0, in1, in2, in3, in4, in5, out0, out1, out2,
                    st->iparams[0], st->iparams[1], st->fparams[0],
                    st->iparams[2], st->iparams[3], st->fparams[1], st->iparams[4]
                );
                break;
            case GOP_MAMBA_SSM:
                mamba_selective_scan_forward(
                    in0, in1, in2, in3, in4, in5, in6, in7, in8,
                    out0, out1, st->iparams[0], st->iparams[1]
                );
                break;
            case GOP_MATMUL_NBITS:
                if (st->iparams[4] == 1) {
                    matmul_nbits_int8_forward(
                        in0, in1, in2, in3, in4, out0,
                        st->iparams[0], st->iparams[1], st->iparams[2], st->iparams[3]
                    );
                } else {
                    matmul_nbits_forward(
                        in0, in1, in2, in3, in4, out0,
                        st->iparams[0], st->iparams[1], st->iparams[2], st->iparams[3]
                    );
                }
                break;
            case GOP_PAGED_ATTENTION:
                paged_attention_forward(
                    in0, in1, in2, in3, in4, in5, out0,
                    st->iparams[0], st->iparams[1], st->fparams[0],
                    st->iparams[2], st->fparams[1]
                );
                break;
            case GOP_MOE_FFN:
                moe_ffn_forward(
                    in0, in1, in2, in3, in4, in5, out0,
                    st->iparams[0], st->iparams[1], st->iparams[2], st->fparams[0]
                );
                break;
            case GOP_GEGLU:
                if (!in1) gated_act_split_forward(in0, out0, 1, st->iparams[0], 1.0f);
                else geglu_forward(in0, in1, out0, st->iparams[0]);
                break;
            case GOP_QKV_ROPE_SPLIT:
                qkv_rope_split_forward(
                    in0, in1, in2, in3, out0, out1, out2,
                    st->iparams[0], st->iparams[1], st->iparams[2], st->iparams[3]
                );
                break;
            case GOP_LLM_SAMPLE:
                llm_sample_logits_forward(
                    in0, in1, in2, out0, st->iparams[0],
                    st->fparams[0], st->fparams[1], st->fparams[2], st->fparams[3],
                    (float)st->dparams[0], (float)st->dparams[1]
                );
                break;
            case GOP_VISION_PATCH_EMBED:
                vision_patch_embed_forward(
                    in0, in1, in2, in3, out0,
                    st->iparams[0], st->iparams[1], st->iparams[2]
                );
                break;
            case GOP_MULTIMODAL_ROPE:
                multimodal_rope_forward(
                    in0, in1, in2, in3, out0,
                    st->iparams[0], st->iparams[1], st->iparams[2], st->iparams[3], st->iparams[4]
                );
                break;
            case GOP_VISION_TOKEN_MERGE:
                vision_token_merge_forward(
                    in0, out0,
                    st->iparams[0], st->iparams[1], st->iparams[2], st->iparams[3], st->iparams[4]
                );
                break;
            case GOP_QUANT_KV_ATTENTION:
                quantized_kv_attention_forward(
                    in0, in1, in2, in3, in4, in5, out0,
                    st->iparams[0], st->iparams[1], st->fparams[0],
                    st->iparams[2], st->iparams[3], st->fparams[1]
                );
                break;
            case GOP_LOG_MEL_FILTERBANK:
                log_mel_filterbank_forward(
                    in0, in1, in2, out0,
                    st->iparams[0], st->iparams[1], st->iparams[2], st->fparams[0]
                );
                break;
            case GOP_GATHER_BLOCK_QUANT:
                gather_block_quant_forward(in0, in1, in2, in3, out0, st->iparams[0], st->iparams[1], st->iparams[2]);
                break;
            case GOP_MATMUL_TRANSB:
                matmul_transb_forward(in0, in1, in2, out0);
                break;
            case GOP_FLASH_ATTN_KV_QUANT: {
                Tensor* out4 = crt_gslot(dev_slots, st->outputs[4]);
                flash_attention_kv_quant_strided_forward(
                    in0, in1, in2, in3, in4, in5, in6, in7,
                    out0, out1, out2, out3, out4,
                    st->iparams[0], st->iparams[1], st->fparams[0],
                    st->iparams[2], st->iparams[3], st->fparams[1], st->iparams[4]
                );
                break;
            }
            case GOP_TRT_ENGINE: {
                const Tensor* ins[11] = {nullptr};
                Tensor* outs[8] = {nullptr};
                int n_in = (st->num_inputs > 1) ? (st->num_inputs - 1) : 0;
                if (n_in > 11) n_in = 11;
                int n_out = st->num_outputs > 8 ? 8 : st->num_outputs;
                for (int i = 0; i < n_in; ++i) ins[i] = crt_gslot(dev_slots, st->inputs[i + 1]);
                for (int o = 0; o < n_out; ++o) outs[o] = crt_gslot(dev_slots, st->outputs[o]);
                if (!trt_engine_step_forward(in0, ins, n_in, outs, n_out)) ok = 0;
                break;
            }
            case GOP_SLICE_TAIL_TOKENS:
                slice_tail_tokens_forward(in0, out0, st->iparams[0], st->iparams[1]);
                break;
            case GOP_QWEN_PATCH_EMBED_3D:
                qwen_patch_embed_3d_forward(
                    in0, in1, in2, in3, out0,
                    st->iparams[0], st->iparams[1], st->iparams[2], st->iparams[3], st->iparams[4]
                );
                break;
            case GOP_DART_VISUAL_PRUNE:
                dart_visual_prune_forward(in0, out0, out1, out0 ? out0->shape[1] : st->iparams[0], st->iparams[1]);
                break;
            case GOP_DINOV3_PATCH_EMBED:
                dinov3_patch_embed_forward(
                    in0, in1, in2, in3, in4, in5, out0,
                    st->iparams[0], st->iparams[1], st->iparams[2], st->iparams[3]
                );
                break;
            case GOP_DINOV3_AXIAL_ROPE:
                dinov3_axial_rope_forward(
                    in0, in1, in2, out0,
                    st->iparams[0], st->iparams[1], st->iparams[2], st->iparams[3], st->iparams[4], st->iparams[5]
                );
                break;
            case GOP_SAM2_DECODE_MASKS:
                sam2_decode_masks_forward(
                    in0, in1, in2, in3, out0,
                    st->iparams[0], st->iparams[1], st->iparams[2], st->iparams[3]
                );
                break;
            case GOP_GATED_DELTANET:
                gated_deltanet_chunk_wy_forward(
                    in0, in1, in2, in3, in4, in5, in6, in7, in8, in9, in10,
                    out0, out1, out2,
                    st->iparams[0], st->iparams[1], st->iparams[2], st->iparams[3],
                    st->iparams[4], st->fparams[0],
                    st->iparams[5], st->iparams[6]
                );
                break;
            case GOP_FLASH_ATTN_KV_INT4: {
                Tensor* out4 = crt_gslot(dev_slots, st->outputs[4]);
                flash_attention_kv_int4_strided_forward(
                    in0, in1, in2, in3, in4, in5, in6, in7,
                    out0, out1, out2, out3, out4,
                    st->iparams[0], st->iparams[1], st->fparams[0],
                    st->iparams[2], st->iparams[3], st->fparams[1], st->iparams[4], st->iparams[5]
                );
                break;
            }
            case GOP_NSA_BLOCK_SPARSE_ATTN:
                nsa_block_sparse_attention_forward(
                    in0, in1, in2, in3, in4, in5, in6,
                    out0, out1, out2,
                    st->iparams[0], st->iparams[1], st->fparams[0], st->iparams[2],
                    st->iparams[5], st->iparams[6], st->iparams[7], st->iparams[3],
                    st->iparams[8], st->iparams[9], st->fparams[2], st->fparams[1], st->iparams[4]
                );
                break;
            case GOP_PAGED_NSA_ATTN:
                paged_nsa_block_sparse_attention_forward(
                    in0, in1, in2, in3, in4, in5, in6, in7, in8,
                    out0,
                    st->iparams[0], st->iparams[1], st->fparams[0], st->iparams[2],
                    st->iparams[4], st->iparams[5], st->iparams[3],
                    st->iparams[6], st->iparams[7], st->fparams[2], st->fparams[1]
                );
                break;
            case GOP_PAGED_KV_INT4_APPEND:
                paged_kv_int4_append_state_forward(
                    in0, in1, in2, in3, in4, in5, in6, in7, in8, in9,
                    out0, out1, out2, out3,
                    crt_gslot(dev_slots, st->outputs[4]),
                    crt_gslot(dev_slots, st->outputs[5]),
                    crt_gslot(dev_slots, st->outputs[6]),
                    st->iparams[0], st->iparams[1]
                );
                break;
            case GOP_PAGED_NSA_KV_INT4:
                paged_nsa_kv_int4_attention_forward(
                    in0, in1, in2, in3, in4, in5, in6, in7, in8, in9, in10,
                    out0,
                    st->iparams[0], st->iparams[1], st->fparams[0], st->iparams[2],
                    st->iparams[4], st->iparams[5], st->iparams[3],
                    st->iparams[6], st->iparams[7], st->iparams[8], st->iparams[9],
                    st->fparams[2], st->fparams[1]
                );
                break;
            case GOP_VISION_LINEAR_TC:
                vision_linear_tc_forward(
                    in0, in1, in2, in3, in4, out0,
                    st->iparams[0], st->iparams[1], st->iparams[2],
                    st->iparams[3], st->iparams[4], st->iparams[5]
                );
                break;
            default:
                ok = 0;
                break;
        }
        if (do_prof) {
#if defined(__CUDACC__)
            CrtWorkspace& pws = crt_workspace();
            if (pws.stream_ready && !crt_graph_stream_capturing(pws.stream)) cudaStreamSynchronize(pws.stream);
#endif
            crt_prof_record_op(st->opcode, crt_prof_now_ns() - t0_ns);
        }
        if (!ok) break;
    }
    return ok;
}

extern "C" {

void conv2d_relu_forward(const Tensor* X, const Tensor* W, const Tensor* B, Tensor* Y, ConvParams* params) {
    conv2d_forward(X, W, B, Y, params);
    crt_apply_relu_inplace(Y);
}

void gemm_relu_forward(const Tensor* A, const Tensor* B, const Tensor* C, Tensor* Y,
                       float alpha, float beta, int transA, int transB) {
    gemm_forward(A, B, C, Y, alpha, beta, transA, transB);
    crt_apply_relu_inplace(Y);
}

void add_rms_norm_forward(const Tensor* A, const Tensor* B, const Tensor* scale,
                          Tensor* sum_out, Tensor* norm_out, int axis, float epsilon) {
    crt_run_add_norm(A, B, scale, nullptr, sum_out, norm_out, axis, epsilon, 1);
}

void add_layer_norm_forward(const Tensor* A, const Tensor* B, const Tensor* scale, const Tensor* bias,
                            Tensor* sum_out, Tensor* norm_out, int axis, float epsilon) {
    crt_run_add_norm(A, B, scale, bias, sum_out, norm_out, axis, epsilon, 0);
}

void split_last_dim_forward(const Tensor* input, Tensor** outputs, const int* split_sizes, int num_outputs) {
    if (!input || !input->data || !outputs || !split_sizes || num_outputs <= 0 || input->ndim < 1 || input->size == 0) return;
    int total_cols = input->shape[input->ndim - 1];
    if (total_cols <= 0) return;
    size_t rows = input->size / (size_t)total_cols;
    size_t eb = crt_dtype_bytes(input->dtype);
    size_t src_row_bytes = (size_t)total_cols * eb;

    CrtWorkspace& ws = crt_workspace();
    std::lock_guard<std::mutex> lock(ws.mtx);
    const void* din = crt_upload_input(0, input);
    if (!din) return;
    int col_off = 0;
    for (int k = 0; k < num_outputs; ++k) {
        int cols_k = split_sizes[k];
        Tensor* out_k = outputs[k];
        if (out_k && out_k->data && cols_k > 0) {
            void* dout = crt_prepare_output(1 + (k % (CUDA_RT_SCRATCH_SLOTS - 1)), out_k);
            if (!dout) return;
            size_t copy_bytes = (size_t)cols_k * eb;
            size_t off_bytes = (size_t)col_off * eb;
#if defined(__CUDACC__)
            size_t total = rows * copy_bytes;
            int threads = 256;
            int blocks = (int)((total + (size_t)threads - 1) / (size_t)threads);
            crt_split_cols_kernel<<<blocks, threads, 0, crt_graph_stream(ws)>>>(
                (const uint8_t*)din, (uint8_t*)dout, rows, src_row_bytes, off_bytes, copy_bytes
            );
#else
            for (size_t r = 0; r < rows; ++r) {
                memcpy((uint8_t*)dout + r * copy_bytes, (const uint8_t*)din + r * src_row_bytes + off_bytes, copy_bytes);
            }
#endif
            crt_download_output(out_k, dout);
        }
        col_off += cols_k;
    }
}


int graph_plan_execute(Tensor* slots, int num_slots, const GraphExecStep* steps, int num_steps,
                       const int* input_slots, int num_inputs, const int* output_slots, int num_outputs) {
    if (!slots || num_slots <= 0 || (!steps && num_steps > 0)) return 0;
    for (int i = 0; i < num_slots; ++i) {
        if (slots[i].data && !crt_dtype_supported((int)slots[i].dtype)) return 0;
    }

    std::vector<Tensor> dev_slots((size_t)num_slots);
    for (int i = 0; i < num_slots; ++i) dev_slots[(size_t)i] = slots[i];

    std::vector<int> is_input((size_t)num_slots, 0);
    for (int i = 0; i < num_inputs; ++i) {
        int s = input_slots ? input_slots[i] : -1;
        if (s >= 0 && s < num_slots) is_input[(size_t)s] = 1;
    }

    std::vector<int> is_produced((size_t)num_slots, 0);
    for (int st_i = 0; st_i < num_steps; ++st_i) {
        for (int k = 0; k < 8; ++k) {
            int o = steps[st_i].outputs[k];
            if (o >= 0 && o < num_slots) is_produced[(size_t)o] = 1;
        }
    }

    std::vector<int> slot_is_uma((size_t)num_slots, 0);
    CrtWorkspace& ws = crt_workspace();
    {
        std::lock_guard<std::mutex> lock(ws.mtx);
        ws.resident_dev_ptrs.clear();
        std::unordered_map<const void*, size_t> host_max_bytes;
        for (int i = 0; i < num_slots; ++i) {
            if (!slots[i].data) continue;
            size_t nb = slots[i].size * crt_dtype_bytes(slots[i].dtype);
            if (crt_resolve_uma_dev_ptr(ws, slots[i].data, nb, false) != nullptr) continue;
            if (ws.persistent_state_dev.find(slots[i].data) != ws.persistent_state_dev.end()) continue;
            if (!is_input[(size_t)i] && !is_produced[(size_t)i]) {
                auto it = ws.static_cache.find(slots[i].data);
                if (it != ws.static_cache.end()) continue;
            }
            if (nb > host_max_bytes[slots[i].data]) host_max_bytes[slots[i].data] = nb;
        }

        std::unordered_map<const void*, void*> host_to_dev;
        size_t arena_idx = 0;
        for (int i = 0; i < num_slots; ++i) {
            const void* hp = slots[i].data;
            if (!hp) continue;
            size_t nb = slots[i].size * crt_dtype_bytes(slots[i].dtype);
            if (void* uma_dp = crt_resolve_uma_dev_ptr(ws, hp, nb, true)) {
                dev_slots[(size_t)i].data = uma_dp;
                ws.resident_dev_ptrs.insert(uma_dp);
                slot_is_uma[(size_t)i] = 1;
                continue;
            }
            auto pit = ws.persistent_state_dev.find(hp);
            if (pit != ws.persistent_state_dev.end()) {
                dev_slots[(size_t)i].data = pit->second;
                ws.resident_dev_ptrs.insert(pit->second);
                slot_is_uma[(size_t)i] = 1;
                continue;
            }
            if (!is_input[(size_t)i] && !is_produced[(size_t)i]) {
                auto sit = ws.static_cache.find(hp);
                if (sit != ws.static_cache.end()) {
                    dev_slots[(size_t)i].data = sit->second.dev_ptr;
                    ws.resident_dev_ptrs.insert(sit->second.dev_ptr);
                    if (sit->second.is_uma_alias) {
                        ws.uma_zero_copy_hits += 1;
                        slot_is_uma[(size_t)i] = 1;
                    }
                    continue;
                }
            }
            auto dit = host_to_dev.find(hp);
            if (dit == host_to_dev.end()) {
                size_t req_bytes = host_max_bytes[hp];
                void* dp = crt_acquire_arena_slot(arena_idx++, req_bytes);
                if (!dp) {
                    ws.resident_dev_ptrs.clear();
                    return 0;
                }
                host_to_dev[hp] = dp;
                ws.resident_dev_ptrs.insert(dp);
                bool any_need_h2d = false;
                for (int j = 0; j < num_slots; ++j) {
                    if (slots[j].data == hp && (is_input[(size_t)j] || !is_produced[(size_t)j])) {
                        any_need_h2d = true;
                        break;
                    }
                }
                if (any_need_h2d) {
                    if (req_bytes > 0 && !crt_raw_h2d(dp, hp, req_bytes)) {
                        ws.resident_dev_ptrs.clear();
                        return 0;
                    }
                }
            }
            dev_slots[(size_t)i].data = host_to_dev[hp];
        }
    }

    int ok = crt_dispatch_graph_steps(dev_slots, steps, num_steps);

    {
        std::lock_guard<std::mutex> lock(ws.mtx);
#if defined(__CUDACC__)
        if (ok && ws.stream_ready) cudaStreamSynchronize(ws.stream);
#endif
        if (ok && output_slots) {
            for (int i = 0; i < num_outputs; ++i) {
                int s = output_slots[i];
                if (s >= 0 && s < num_slots && slots[s].data && dev_slots[(size_t)s].data) {
                    if (slot_is_uma[(size_t)s]) continue;
                    size_t nb = slots[s].size * crt_dtype_bytes(slots[s].dtype);
                    if (nb > 0 && !crt_raw_d2h(slots[s].data, dev_slots[(size_t)s].data, nb)) {
                        ok = 0;
                        break;
                    }
                }
            }
        }
        ws.resident_dev_ptrs.clear();
    }
    return ok;
}

}
