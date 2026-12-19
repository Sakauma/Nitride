#include "internal/graph_exec.h"

static inline Tensor* gexec_slot(Tensor* slots, int num_slots, int idx) {
    return (idx >= 0 && idx < num_slots) ? &slots[idx] : NULL;
}

int graph_plan_execute(Tensor* slots, int num_slots, const GraphExecStep* steps, int num_steps,
                       const int* input_slots, int num_inputs, const int* output_slots, int num_outputs) {
    (void)input_slots;
    (void)num_inputs;
    (void)output_slots;
    (void)num_outputs;
    if (!slots || num_slots <= 0 || (!steps && num_steps > 0)) return 0;

    for (int s = 0; s < num_steps; ++s) {
        const GraphExecStep* st = &steps[s];
        Tensor* in0 = gexec_slot(slots, num_slots, st->inputs[0]);
        Tensor* in1 = gexec_slot(slots, num_slots, st->inputs[1]);
        Tensor* in2 = gexec_slot(slots, num_slots, st->inputs[2]);
        Tensor* in3 = gexec_slot(slots, num_slots, st->inputs[3]);
        Tensor* in4 = gexec_slot(slots, num_slots, st->inputs[4]);
        Tensor* in5 = gexec_slot(slots, num_slots, st->inputs[5]);
        Tensor* in6 = gexec_slot(slots, num_slots, st->inputs[6]);
        Tensor* in7 = gexec_slot(slots, num_slots, st->inputs[7]);
        Tensor* in8 = gexec_slot(slots, num_slots, st->inputs[8]);
        Tensor* out0 = gexec_slot(slots, num_slots, st->outputs[0]);
        Tensor* out1 = gexec_slot(slots, num_slots, st->outputs[1]);
        Tensor* out2 = gexec_slot(slots, num_slots, st->outputs[2]);
        Tensor* out3 = gexec_slot(slots, num_slots, st->outputs[3]);

        switch (st->opcode) {
            case GOP_NOOP:
                if (in0 && out0 && in0->data && out0->data && in0->data != out0->data && out0->size > 0) {
                    if (in0->dtype == out0->dtype) {
                        memcpy(out0->data, in0->data, out0->size * get_dtype_size(out0->dtype));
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
            case GOP_ADD:
            case GOP_SUB:
            case GOP_MUL:
            case GOP_DIV:
            case GOP_POW:
            case GOP_MAX:
            case GOP_MIN:
            case GOP_SWIGLU:
                if (!in1) gated_act_split_forward(in0, out0, 0, 0, st->fparams[0]);
                else gexec_binary_dispatch(in0, in1, out0, st->opcode, st->fparams[0]);
                break;
            case GOP_WHERE:
                gexec_where_dispatch(in0, in1, in2, out0);
                break;
            case GOP_MATMUL:
                matmul_forward(in0, in1, out0);
                break;
            case GOP_SPLIT_COLS: {
                Tensor* outs[8] = {NULL};
                int n_out = st->num_outputs > 8 ? 8 : st->num_outputs;
                for (int k = 0; k < n_out; ++k) outs[k] = gexec_slot(slots, num_slots, st->outputs[k]);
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
            case GOP_SOFTMAX:
                softmax_forward(in0, out0, st->iparams[0]);
                break;
            case GOP_LOG_SOFTMAX:
                log_softmax_forward(in0, out0, st->iparams[0]);
                break;
            case GOP_LAYER_NORM:
                layer_norm_forward(in0, in1, in2, out0, st->iparams[0], st->fparams[0]);
                break;
            case GOP_LAYER_NORM_STASH:
                layer_norm_float_stash_forward(in0, in1, in2, out0, st->iparams[0], st->fparams[0]);
                break;
            case GOP_RMS_NORM:
                rms_normalization_forward(in0, in1, out0, st->iparams[0], st->fparams[0], st->iparams[1]);
                break;
            case GOP_ADD_LAYER_NORM:
                add_layer_norm_forward(in0, in1, in2, in3, out1, out0, st->iparams[0], st->fparams[0]);
                break;
            case GOP_ADD_RMS_NORM:
                add_rms_norm_forward(in0, in1, in2, out1, out0, st->iparams[0], st->fparams[0]);
                break;
            case GOP_BATCH_NORM:
                batch_norm_forward(in0, in1, in2, in3, in4, out0, st->fparams[0]);
                break;
            case GOP_GLOBAL_AVG_POOL:
                global_average_pool_forward(in0, out0);
                break;
            case GOP_GLOBAL_MAX_POOL:
                global_max_pool_forward(in0, out0);
                break;
            case GOP_MAX_POOL:
            case GOP_AVG_POOL: {
                int pads[4] = {st->iparams[0], st->iparams[1], st->iparams[2], st->iparams[3]};
                int strides[2] = {st->iparams[4], st->iparams[5]};
                int dilations[2] = {st->iparams[6], st->iparams[7]};
                int kshape[2] = {st->iparams[8], st->iparams[9]};
                PoolParams pp = {pads, strides, dilations, kshape};
                if (st->opcode == GOP_MAX_POOL) max_pool_forward(in0, out0, &pp);
                else average_pool_forward(in0, out0, &pp, st->iparams[10]);
                break;
            }
            case GOP_REDUCE_MEAN:
            case GOP_REDUCE_SUM:
            case GOP_REDUCE_MAX:
            case GOP_REDUCE_MIN: {
                int axes[14];
                int n_ax = st->iparams[0] > 14 ? 14 : st->iparams[0];
                for (int k = 0; k < n_ax; ++k) axes[k] = st->iparams[2 + k];
                ReduceParams rp = {axes, n_ax, st->iparams[1]};
                if (st->opcode == GOP_REDUCE_MEAN) reduce_mean_forward(in0, out0, &rp);
                else if (st->opcode == GOP_REDUCE_SUM) reduce_sum_forward(in0, out0, &rp);
                else if (st->opcode == GOP_REDUCE_MAX) reduce_max_forward(in0, out0, &rp);
                else reduce_min_forward(in0, out0, &rp);
                break;
            }
            case GOP_TRANSPOSE: {
                int perm[16];
                for (int k = 0; k < 16; ++k) perm[k] = st->iparams[k];
                transpose_forward(in0, out0, perm);
                break;
            }
            case GOP_GATHER:
                gather_forward(in0, in1, out0, st->iparams[0]);
                break;
            case GOP_CONCAT: {
                const Tensor* ins[8] = {NULL};
                int n_in = st->num_inputs > 8 ? 8 : st->num_inputs;
                for (int k = 0; k < n_in; ++k) ins[k] = gexec_slot(slots, num_slots, st->inputs[k]);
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
                if (nd < 0 || nd > 8) return 0;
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
            default:
                if (!graph_plan_execute_phase8_ext(st, slots, num_slots)) return 0;
                break;
        }
    }
    return 1;
}
