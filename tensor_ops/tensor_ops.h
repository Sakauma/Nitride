#ifndef TENSOR_OPS_H
#define TENSOR_OPS_H

#include <stdint.h>
#include <string.h>

typedef enum {
    DTYPE_FLOAT8_E4M3,
    DTYPE_FLOAT8_E5M2,
    DTYPE_FLOAT16,
    DTYPE_BFLOAT16,
    DTYPE_FLOAT32,
    DTYPE_FLOAT64,
    DTYPE_INT4,
    DTYPE_INT8,
    DTYPE_UINT8,
    DTYPE_INT16,
    DTYPE_INT32,
    DTYPE_INT64,
    DTYPE_UINT16,
    DTYPE_UINT32,
    DTYPE_UINT64,
    DTYPE_BOOL,
    DTYPE_COMPLEX64,
    DTYPE_COMPLEX128,
    DTYPE_FLOAT8_E4M3FNUZ,
    DTYPE_FLOAT8_E5M2FNUZ,
    DTYPE_UINT4,
    DTYPE_INT2,
    DTYPE_UINT2,
    DTYPE_FLOAT4_E2M1,
    DTYPE_FLOAT8_E8M0,
} DataType;

typedef struct {
    void* data;
    int* shape;
    int ndim;
    size_t size;
    DataType dtype;
} Tensor;

typedef struct {
    int* pads;
    int* strides;
    int* dilations;
    int group;
} ConvParams;

typedef struct {
    int* pads;
    int* strides;
    int* dilations;
    int* kernel_shape;
} PoolParams;

typedef struct {
    int* axes;
    int num_axes;
    int keepdims;
} ReduceParams;

typedef enum {
    GOP_NOOP = 0,
    GOP_RELU = 1,
    GOP_SIGMOID = 2,
    GOP_TANH = 3,
    GOP_EXP = 4,
    GOP_LOG = 5,
    GOP_SQRT = 6,
    GOP_ABS = 7,
    GOP_NEG = 8,
    GOP_RECIPROCAL = 9,
    GOP_CEIL = 10,
    GOP_FLOOR = 11,
    GOP_COS = 12,
    GOP_SIN = 13,
    GOP_ERF = 14,
    GOP_GELU = 15,
    GOP_GELU_MODE = 16,
    GOP_SWISH = 17,
    GOP_HARD_SWISH = 18,
    GOP_HARD_SIGMOID = 19,
    GOP_SOFTPLUS = 20,
    GOP_MISH = 21,
    GOP_ELU = 22,
    GOP_SELU = 23,
    GOP_LEAKY_RELU = 24,
    GOP_CLIP = 25,
    GOP_CAST = 26,
    GOP_IDENTITY = 27,
    GOP_ADD = 28,
    GOP_SUB = 29,
    GOP_MUL = 30,
    GOP_DIV = 31,
    GOP_POW = 32,
    GOP_MAX = 33,
    GOP_MIN = 34,
    GOP_WHERE = 35,
    GOP_SWIGLU = 36,
    GOP_MATMUL = 37,
    GOP_SPLIT_COLS = 38,
    GOP_GEMM = 39,
    GOP_GEMM_RELU = 40,
    GOP_CONV2D = 41,
    GOP_CONV2D_RELU = 42,
    GOP_SOFTMAX = 43,
    GOP_LOG_SOFTMAX = 44,
    GOP_LAYER_NORM = 45,
    GOP_LAYER_NORM_STASH = 46,
    GOP_RMS_NORM = 47,
    GOP_ADD_LAYER_NORM = 48,
    GOP_ADD_RMS_NORM = 49,
    GOP_BATCH_NORM = 50,
    GOP_GLOBAL_AVG_POOL = 51,
    GOP_GLOBAL_MAX_POOL = 52,
    GOP_MAX_POOL = 53,
    GOP_AVG_POOL = 54,
    GOP_REDUCE_MEAN = 55,
    GOP_REDUCE_SUM = 56,
    GOP_REDUCE_MAX = 57,
    GOP_REDUCE_MIN = 58,
    GOP_TRANSPOSE = 59,
    GOP_GATHER = 60,
    GOP_CONCAT = 61,
    GOP_SLICE = 62,
    GOP_ATTENTION_EXT = 63,
    GOP_RESIZE_EXT = 64,
    GOP_ROTARY_EMBEDDING = 65,
    GOP_CAUSAL_CONV_STATE = 66,
    GOP_LINEAR_ATTENTION = 67,
    GOP_FLASH_ATTENTION = 68,
    GOP_MAMBA_SSM = 69,
    GOP_MATMUL_NBITS = 70,
    GOP_PAGED_ATTENTION = 71,
    GOP_MOE_FFN = 72,
    GOP_GEGLU = 73,
    GOP_QKV_ROPE_SPLIT = 74,
    GOP_LLM_SAMPLE = 75,
    GOP_VISION_PATCH_EMBED = 76,
    GOP_MULTIMODAL_ROPE = 77,
    GOP_VISION_TOKEN_MERGE = 78,
    GOP_QUANT_KV_ATTENTION = 79,
    GOP_LOG_MEL_FILTERBANK = 80,
    GOP_GATHER_BLOCK_QUANT = 81,
    GOP_MATMUL_TRANSB = 82,
    GOP_FLASH_ATTN_KV_QUANT = 83,
    GOP_TRT_ENGINE = 84,
    GOP_SLICE_TAIL_TOKENS = 85,
    GOP_FLASH_ATTN_KV_INT4 = 86,
    GOP_QWEN_PATCH_EMBED_3D = 87,
    GOP_DART_VISUAL_PRUNE = 88,
    GOP_DINOV3_PATCH_EMBED = 89,
    GOP_DINOV3_AXIAL_ROPE = 90,
    GOP_SAM2_DECODE_MASKS = 91,
    GOP_GATED_DELTANET = 92,
    GOP_NSA_BLOCK_SPARSE_ATTN = 93,
    GOP_PAGED_NSA_ATTN = 94,
    GOP_PAGED_NSA_KV_INT4 = 95,
    GOP_PAGED_KV_INT4_APPEND = 96,
    GOP_VISION_LINEAR_TC = 97,
} GraphOpCode;

typedef struct {
    int opcode;
    int num_inputs;
    int num_outputs;
    int inputs[12];
    int outputs[8];
    int iparams[16];
    float fparams[4];
    double dparams[24];
} GraphExecStep;

Tensor* create_tensor(int* shape, int ndim, DataType dtype);

void free_tensor(Tensor* tensor);

void relu_forward(const Tensor* input, Tensor* output);

void init_cos_lut(void);

void cos_forward(const Tensor* input, Tensor* output);

void abs_forward(const Tensor* input, Tensor* output);

void add_forward(const Tensor* A, const Tensor* B, Tensor* O);

void sub_forward(const Tensor* A, const Tensor* B, Tensor* O);

void mul_forward(const Tensor* A, const Tensor* B, Tensor* O);

void div_forward(const Tensor* A, const Tensor* B, Tensor* O);

void quantize_linear_forward(const Tensor* X, const Tensor* Scale, const Tensor* ZeroPoint, Tensor* Y);

void quantize_linear_forward_precision(const Tensor* X, const Tensor* Scale, const Tensor* ZeroPoint, Tensor* Y, int precision);

void quantize_linear_forward_precision_saturate(const Tensor* X, const Tensor* Scale, const Tensor* ZeroPoint, Tensor* Y, int precision, int saturate);

void dequantize_linear_forward(const Tensor* X, const Tensor* Scale, const Tensor* ZeroPoint, Tensor* Y);

void conv2d_forward(const Tensor* X, const Tensor* W, const Tensor* B, Tensor* Y, ConvParams* params);

void conv_transpose2d_forward(const Tensor* X, const Tensor* W, const Tensor* B, Tensor* Y, ConvParams* params);

void col2im_forward(const Tensor* input, const Tensor* image_shape, const Tensor* block_shape,
                    Tensor* output, ConvParams* params);

void deform_conv2d_forward(const Tensor* X, const Tensor* W, const Tensor* offset,
                           const Tensor* B, const Tensor* mask, Tensor* Y,
                           ConvParams* params, int offset_group);

void conv_integer_forward(const Tensor* X, const Tensor* W,
                          const Tensor* XZeroPoint, const Tensor* WZeroPoint,
                          Tensor* Y, ConvParams* params);

void qlinear_conv_forward(const Tensor* X, const Tensor* XScale, const Tensor* XZeroPoint,
                          const Tensor* W, const Tensor* WScale, const Tensor* WZeroPoint,
                          const Tensor* YScale, const Tensor* YZeroPoint,
                          const Tensor* Bias, Tensor* Y, ConvParams* params);

void attention_forward(const Tensor* Q, const Tensor* K, const Tensor* V,
                       const Tensor* attn_mask, Tensor* Y,
                       int q_num_heads, int kv_num_heads,
                       float scale, int is_causal, float softcap);

void max_pool_forward(const Tensor* X, Tensor* Y, PoolParams* params);

void max_unpool_forward(const Tensor* X, const Tensor* Indices, Tensor* Y, PoolParams* params);

void max_roi_pool_forward(const Tensor* X, const Tensor* rois, Tensor* Y,
                          int pooled_h, int pooled_w, float spatial_scale);

void roi_align_forward(const Tensor* X, const Tensor* rois, const Tensor* batch_indices, Tensor* Y,
                       int output_height, int output_width, int sampling_ratio,
                       float spatial_scale, int mode, int coordinate_transformation_mode);

void gemm_forward(const Tensor* A, const Tensor* B, const Tensor* C, Tensor* Y,
                  float alpha, float beta, int transA, int transB);

void softmax_forward(const Tensor* input, Tensor* output, int axis);

void exp_forward(const Tensor* input, Tensor* output);

void log_forward(const Tensor* input, Tensor* output);

void sqrt_forward(const Tensor* input, Tensor* output);

void sigmoid_forward(const Tensor* input, Tensor* output);

void tanh_forward(const Tensor* input, Tensor* output);

void flatten_forward(const Tensor* input, Tensor* output);

void reshape_forward(const Tensor* input, Tensor* output);

void transpose_forward(const Tensor* input, Tensor* output, int* perm);

void pow_forward(const Tensor* A, const Tensor* B, Tensor* O);

void max_forward(const Tensor* A, const Tensor* B, Tensor* O);

void min_forward(const Tensor* A, const Tensor* B, Tensor* O);

void concat_forward(const Tensor** inputs, int num_inputs, Tensor* output, int axis);

void slice_forward(const Tensor* input, Tensor* output, int* starts, int* steps);

void neg_forward(const Tensor* input, Tensor* output);

void reciprocal_forward(const Tensor* input, Tensor* output);

void clip_forward(const Tensor* input, Tensor* output, const Tensor* min, const Tensor* max);

void cast_forward(const Tensor* input, Tensor* output);

void bitcast_forward(const Tensor* input, Tensor* output);

void sum_forward(const Tensor** inputs, int num_inputs, Tensor* output);

void prelu_forward(const Tensor* input, const Tensor* slope, Tensor* output);

void det_forward(const Tensor* input, Tensor* output);

int unique_forward(const Tensor* input, Tensor* values, Tensor* indices, Tensor* inverse, Tensor* counts, int sorted);

void mel_weight_matrix_forward(const Tensor* num_mel_bins, const Tensor* dft_length,
                               const Tensor* sample_rate, const Tensor* lower_edge_hertz,
                               const Tensor* upper_edge_hertz, Tensor* output);

void dft_forward(const Tensor* input, Tensor* output, int axis, int inverse, int onesided, int dft_length);

void stft_forward(const Tensor* signal, const Tensor* window, Tensor* output,
                  int frame_step, int frame_length, int onesided);

void rnn_forward(const Tensor* X, const Tensor* W, const Tensor* R, const Tensor* B,
                 const Tensor* sequence_lens, const Tensor* initial_h,
                 Tensor* Y, Tensor* Y_h, int hidden_size, int direction, int layout,
                 const int* activations, const float* activation_alpha,
                 const float* activation_beta, int num_activations,
                 float clip, int has_clip);

void gru_forward(const Tensor* X, const Tensor* W, const Tensor* R, const Tensor* B,
                 const Tensor* sequence_lens, const Tensor* initial_h,
                 Tensor* Y, Tensor* Y_h, int hidden_size, int direction, int layout,
                 int linear_before_reset, const int* activations,
                 const float* activation_alpha, const float* activation_beta,
                 int num_activations, float clip, int has_clip);

void lstm_forward(const Tensor* X, const Tensor* W, const Tensor* R, const Tensor* B,
                  const Tensor* sequence_lens, const Tensor* initial_c_unused,
                  const Tensor* initial_c, const Tensor* P,
                  Tensor* Y, Tensor* Y_h, Tensor* Y_c, int hidden_size,
                  int direction, int layout, int input_forget,
                  const int* activations, const float* activation_alpha,
                  const float* activation_beta, int num_activations,
                  float clip, int has_clip);

void multinomial_forward(const Tensor* input, Tensor* output, int sample_size, uint32_t seed);

void negative_log_likelihood_loss_forward(const Tensor* input, const Tensor* target, const Tensor* weight,
                                          Tensor* output, int reduction, int has_ignore_index, int64_t ignore_index);
void softmax_cross_entropy_loss_forward(const Tensor* scores, const Tensor* labels, const Tensor* weights,
                                        Tensor* loss_output, Tensor* log_prob_output,
                                        int reduction, int has_ignore_index, int64_t ignore_index);

int non_max_suppression_forward(const Tensor* boxes, const Tensor* scores, Tensor* output,
                                int max_output_boxes_per_class, float iou_threshold,
                                float score_threshold, int center_point_box);

void grid_sample_forward(const Tensor* input, const Tensor* grid, Tensor* output,
                         int mode, int padding_mode, int align_corners);

void lrn_forward(const Tensor* input, Tensor* output, int size, float alpha, float beta, float bias);

void mean_variance_normalization_forward(const Tensor* input, Tensor* output, ReduceParams* params);

void eye_like_forward(Tensor* output, int k);

void ceil_forward(const Tensor* input, Tensor* output);

void floor_forward(const Tensor* input, Tensor* output);

void matmul_forward(const Tensor* A, const Tensor* B, Tensor* Y);

void matmul_integer_forward(const Tensor* A, const Tensor* B,
                            const Tensor* AZeroPoint, const Tensor* BZeroPoint,
                            Tensor* Y);

void qlinear_matmul_forward(const Tensor* A, const Tensor* AScale, const Tensor* AZeroPoint,
                            const Tensor* B, const Tensor* BScale, const Tensor* BZeroPoint,
                            const Tensor* YScale, const Tensor* YZeroPoint, Tensor* Y);

void gather_forward(const Tensor* data, const Tensor* indices, Tensor* output, int axis);

void expand_forward(const Tensor* input, Tensor* output);

void shape_forward(const Tensor* input, Tensor* output);

void equal_forward(const Tensor* A, const Tensor* B, Tensor* O);

void greater_forward(const Tensor* A, const Tensor* B, Tensor* O);

void less_forward(const Tensor* A, const Tensor* B, Tensor* O);

void greater_or_equal_forward(const Tensor* A, const Tensor* B, Tensor* O);

void less_or_equal_forward(const Tensor* A, const Tensor* B, Tensor* O);

void not_forward(const Tensor* input, Tensor* output);

void and_forward(const Tensor* A, const Tensor* B, Tensor* O);

void or_forward(const Tensor* A, const Tensor* B, Tensor* O);

void xor_forward(const Tensor* A, const Tensor* B, Tensor* O);

void isnan_forward(const Tensor* input, Tensor* output);

void sin_forward(const Tensor* input, Tensor* output);

void tan_forward(const Tensor* input, Tensor* output);

void atan_forward(const Tensor* input, Tensor* output);

void sign_forward(const Tensor* input, Tensor* output);

void identity_forward(const Tensor* input, Tensor* output);

void mod_forward(const Tensor* A, const Tensor* B, Tensor* O, int fmod_mode);

void where_forward(const Tensor* Cond, const Tensor* X, const Tensor* Y, Tensor* O);

void constant_of_shape_forward(Tensor* output, const Tensor* value);

void range_forward(const Tensor* start, const Tensor* limit, const Tensor* delta, Tensor* output);

void tile_forward(const Tensor* input, Tensor* output);

void pad_forward(const Tensor* data, Tensor* output, const Tensor* pads, const Tensor* constant_value, int mode);

void center_crop_pad_forward(const Tensor* input, Tensor* output);

void reduce_mean_forward(const Tensor* input, Tensor* output, ReduceParams* params);

void reduce_sum_forward(const Tensor* input, Tensor* output, ReduceParams* params);

void reduce_max_forward(const Tensor* input, Tensor* output, ReduceParams* params);

void reduce_min_forward(const Tensor* input, Tensor* output, ReduceParams* params);

void reduce_prod_forward(const Tensor* input, Tensor* output, ReduceParams* params);

void argmax_forward(const Tensor* input, Tensor* output, int axis, int select_last_index);

void argmin_forward(const Tensor* input, Tensor* output, int axis, int select_last_index);

void scatter_nd_forward(Tensor* data, const Tensor* indices, const Tensor* updates, int reduction);

void tensor_scatter_forward(const Tensor* past_cache, const Tensor* update, const Tensor* write_indices, Tensor* output, int axis, int mode);

void gather_nd_forward(const Tensor* data, const Tensor* indices, Tensor* output, int batch_dims);

void gather_elements_forward(const Tensor* data, const Tensor* indices, Tensor* output, int axis);

void nonzero_forward(const Tensor* input, Tensor* output);

void resize_forward(const Tensor* input, Tensor* output, float* scales, int coord_mode, int mode, int nearest_mode);

void affine_grid_forward(const Tensor* theta, const Tensor* size, Tensor* output, int align_corners);

void topk_forward(const Tensor* input, Tensor* values, Tensor* indices, int axis, int largest, int sorted, int K);

void cumsum_forward(const Tensor* input, Tensor* output, int axis, int exclusive, int reverse);

void cumprod_forward(const Tensor* input, Tensor* output, int axis, int exclusive, int reverse);

void random_uniform_like_forward(Tensor* output, float low, float high, float seed);

void einsum_forward(const Tensor** inputs, int num_inputs, Tensor* output,
                    int iter_dims, int* loop_limits,
                    int* input_strides, int* output_strides);

void elu_forward(const Tensor* input, Tensor* output, float alpha);
void selu_forward(const Tensor* input, Tensor* output, float alpha, float gamma);
void leaky_relu_forward(const Tensor* input, Tensor* output, float alpha);
void thresholded_relu_forward(const Tensor* input, Tensor* output, float alpha);
void hard_sigmoid_forward(const Tensor* input, Tensor* output, float alpha, float beta);
void softplus_forward(const Tensor* input, Tensor* output);
void softsign_forward(const Tensor* input, Tensor* output);
void celu_forward(const Tensor* input, Tensor* output, float alpha);
void hard_swish_forward(const Tensor* input, Tensor* output);
void swish_forward(const Tensor* input, Tensor* output, float alpha);
void shrink_forward(const Tensor* input, Tensor* output, float bias, float lambd);
void acos_forward(const Tensor* input, Tensor* output);
void asin_forward(const Tensor* input, Tensor* output);
void cosh_forward(const Tensor* input, Tensor* output);
void sinh_forward(const Tensor* input, Tensor* output);
void asinh_forward(const Tensor* input, Tensor* output);
void acosh_forward(const Tensor* input, Tensor* output);
void atanh_forward(const Tensor* input, Tensor* output);
void bitwise_and_forward(const Tensor* A, const Tensor* B, Tensor* O);
void bitwise_or_forward(const Tensor* A, const Tensor* B, Tensor* O);
void bitwise_xor_forward(const Tensor* A, const Tensor* B, Tensor* O);
void bitwise_not_forward(const Tensor* input, Tensor* output);

void bit_shift_forward(const Tensor* A, const Tensor* B, Tensor* O, int direction);
void reduce_l1_forward(const Tensor* input, Tensor* output, ReduceParams* params);
void reduce_l2_forward(const Tensor* input, Tensor* output, ReduceParams* params);
void reduce_log_sum_forward(const Tensor* input, Tensor* output, ReduceParams* params);
void reduce_log_sum_exp_forward(const Tensor* input, Tensor* output, ReduceParams* params);
void reduce_sum_square_forward(const Tensor* input, Tensor* output, ReduceParams* params);
void average_pool_forward(const Tensor* X, Tensor* Y, PoolParams* params, int count_include_pad);
void lp_pool_forward(const Tensor* X, Tensor* Y, PoolParams* params, int p);
void global_average_pool_forward(const Tensor* input, Tensor* output);
void global_max_pool_forward(const Tensor* input, Tensor* output);
void global_lp_pool_forward(const Tensor* input, Tensor* output, int p);
void mean_forward(const Tensor** inputs, int num_inputs, Tensor* output);
void size_forward(const Tensor* input, Tensor* output);
void isinf_forward(const Tensor* input, Tensor* output, int detect_pos, int detect_neg);
void one_hot_forward(const Tensor* indices, const Tensor* values, Tensor* output, int axis);
void triangular_forward(const Tensor* input, Tensor* output, int k, int upper);

void batch_norm_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                        const Tensor* mean, const Tensor* var, Tensor* output, float epsilon);
void batch_norm_training_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                                 const Tensor* mean, const Tensor* var,
                                 Tensor* output, Tensor* running_mean, Tensor* running_var,
                                 float epsilon, float momentum);

void instance_norm_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                           Tensor* output, float epsilon);

void layer_norm_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                        Tensor* output, int axis, float epsilon);
void layer_norm_multi_output_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                                     Tensor* output, Tensor* mean_output, Tensor* inv_std_output,
                                     int axis, float epsilon);
void layer_norm_float_stash_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                                    Tensor* output, int axis, float epsilon);
void layer_norm_float_stash_multi_output_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                                                 Tensor* output, Tensor* mean_output, Tensor* inv_std_output,
                                                 int axis, float epsilon);

void rms_normalization_forward(const Tensor* input, const Tensor* scale, Tensor* output,
                               int axis, float epsilon, int stash_type);

void rotary_embedding_forward(const Tensor* input, const Tensor* cos_cache, const Tensor* sin_cache,
                              const Tensor* position_ids, Tensor* output,
                              int num_heads, int rotary_embedding_dim, int interleaved);

void round_forward(const Tensor* input, Tensor* output);
void erf_forward(const Tensor* input, Tensor* output);

void hann_window_forward(const Tensor* size_tensor, Tensor* output, int periodic);
void hamming_window_forward(const Tensor* size_tensor, Tensor* output, int periodic);
void blackman_window_forward(const Tensor* size_tensor, Tensor* output, int periodic);

void random_normal_forward(Tensor* output, float mean, float scale, float seed);
void bernoulli_forward(const Tensor* input, Tensor* output, float seed);

void dropout_forward(const Tensor* input, Tensor* output, float ratio, int training_mode);

void gelu_forward(const Tensor* input, Tensor* output);

void gelu_forward_mode(const Tensor* input, Tensor* output, int approximate_mode);

void mish_forward(const Tensor* input, Tensor* output);

void hardmax_forward(const Tensor* input, Tensor* output, int axis);

void log_softmax_forward(const Tensor* input, Tensor* output, int axis);

void lp_normalization_forward(const Tensor* input, Tensor* output, int axis, int p);

void depth_to_space_forward(const Tensor* input, Tensor* output, int blocksize, int mode);

void space_to_depth_forward(const Tensor* input, Tensor* output, int blocksize);

void reverse_sequence_forward(const Tensor* input, const Tensor* sequence_lens, Tensor* output, int time_axis, int batch_axis);

void compress_forward(const Tensor* input, const Tensor* condition, Tensor* output, int axis);

void scatter_elements_forward(Tensor* data, const Tensor* indices, const Tensor* updates, int axis, int reduction);

void group_norm_forward(const Tensor* input, const Tensor* scale, const Tensor* B,
                        Tensor* output, int num_groups, float epsilon);

void binarizer_forward(const Tensor* input, Tensor* output, float threshold);

void dynamic_quantize_linear_forward(const Tensor* x, Tensor* y, Tensor* y_scale, Tensor* y_zp);

void cast_with_options_forward(const Tensor* input, Tensor* output, int saturate, int round_mode);

void space_to_depth_mode_forward(const Tensor* input, Tensor* output, int blocksize, int mode);

void range_stash_forward(const Tensor* start, const Tensor* limit, const Tensor* delta, Tensor* output, int stash_type);

void swiglu_forward(const Tensor* A, const Tensor* B, Tensor* Y, float alpha);

void causal_conv_with_state_forward(const Tensor* input, const Tensor* weight,
                                    const Tensor* bias, const Tensor* past_state,
                                    Tensor* output, Tensor* present_state,
                                    int activation_mode);

void linear_attention_forward(const Tensor* query, const Tensor* key, const Tensor* value,
                              const Tensor* past_state, const Tensor* decay, const Tensor* beta,
                              Tensor* output, Tensor* present_state,
                              int q_num_heads, int kv_num_heads,
                              float scale, int update_rule);

void attention_ext_forward(const Tensor* Q, const Tensor* K, const Tensor* V,
                           const Tensor* attn_mask, const Tensor* past_key,
                           const Tensor* past_value, const Tensor* nonpad_kv_seqlen,
                           Tensor* Y, Tensor* present_key, Tensor* present_value,
                           Tensor* qk_output, int q_num_heads, int kv_num_heads,
                           float scale, int is_causal, float softcap,
                           int softmax_precision, int qk_matmul_output_mode,
                           int left_window_size, int right_window_size);

void resize_ext_forward(const Tensor* input, Tensor* output,
                        const double* scales, const double* roi,
                        const int* active_axes, int num_active_axes,
                        int coord_mode, int mode, int nearest_mode,
                        float cubic_coeff_a, int exclude_outside,
                        float extrapolation_value, int antialias);

void conv2d_relu_forward(const Tensor* X, const Tensor* W, const Tensor* B, Tensor* Y, ConvParams* params);

void gemm_relu_forward(const Tensor* A, const Tensor* B, const Tensor* C, Tensor* Y,
                       float alpha, float beta, int transA, int transB);

void add_rms_norm_forward(const Tensor* A, const Tensor* B, const Tensor* scale,
                          Tensor* sum_out, Tensor* norm_out, int axis, float epsilon);

void add_layer_norm_forward(const Tensor* A, const Tensor* B, const Tensor* scale, const Tensor* bias,
                            Tensor* sum_out, Tensor* norm_out, int axis, float epsilon);

void split_last_dim_forward(const Tensor* input, Tensor** outputs, const int* split_sizes, int num_outputs);

int graph_plan_execute(Tensor* slots, int num_slots, const GraphExecStep* steps, int num_steps,
                       const int* input_slots, int num_inputs, const int* output_slots, int num_outputs);

void flash_attention_forward(const Tensor* Q, const Tensor* K, const Tensor* V,
                             const Tensor* attn_bias, const Tensor* past_key,
                             const Tensor* past_value, Tensor* Y,
                             Tensor* present_key, Tensor* present_value,
                             int q_num_heads, int kv_num_heads,
                             float scale, int is_causal, int window_size, float softcap);

void mamba_selective_scan_forward(const Tensor* u, const Tensor* delta,
                                  const Tensor* A, const Tensor* B_ssm, const Tensor* C_ssm,
                                  const Tensor* D_skip, const Tensor* z,
                                  const Tensor* delta_bias, const Tensor* past_state,
                                  Tensor* out, Tensor* present_state,
                                  int delta_softplus, int channel_last);

void* otplan_load_file(const char* path);

void* otplan_load_buffer(const void* data, size_t size);

void otplan_destroy(void* handle);

int otplan_num_inputs(const void* handle);

int otplan_num_outputs(const void* handle);

int otplan_num_steps(const void* handle);

size_t otplan_arena_bytes(const void* handle);

size_t otplan_unpooled_bytes(const void* handle);

const char* otplan_input_name(const void* handle, int index);

const char* otplan_output_name(const void* handle, int index);

int otplan_input_meta(const void* handle, int index, int* out_dtype, int* out_ndim, int* out_shape, size_t* out_nbytes);

int otplan_output_meta(const void* handle, int index, int* out_dtype, int* out_ndim, int* out_shape, size_t* out_nbytes);

int otplan_execute(void* handle, const void* const* input_buffers, void* const* output_buffers);

int otplan_is_mmapped(const void* handle);

int otplan_reset_state(void* handle);

int otplan_state_seq_len(const void* handle);

int otplan_execute_dynamic(
    void* handle,
    const void* const* input_buffers,
    const int* input_ndims,
    const int* const* input_shapes,
    void* const* output_buffers,
    int* output_ndims,
    int* const* output_shapes,
    size_t* output_nbytes
);

void matmul_nbits_int8_forward(const Tensor* A, const Tensor* B_quant,
                               const Tensor* scales, const Tensor* zero_points,
                               const Tensor* bias, Tensor* Y,
                               int K, int N, int block_size, int bits);

void matmul_nbits_forward(const Tensor* A, const Tensor* B_quant,
                          const Tensor* scales, const Tensor* zero_points,
                          const Tensor* bias, Tensor* Y,
                          int K, int N, int block_size, int bits);

void paged_attention_forward(const Tensor* Q, const Tensor* key_cache,
                             const Tensor* value_cache, const Tensor* block_tables,
                             const Tensor* context_lens, const Tensor* alibi_slopes,
                             Tensor* Y, int q_num_heads, int kv_num_heads,
                             float scale, int is_causal, float softcap);

void moe_ffn_forward(const Tensor* hidden_states, const Tensor* router_logits,
                     const Tensor* expert_gate_up, const Tensor* expert_down,
                     const Tensor* shared_gate_up, const Tensor* shared_down,
                     Tensor* Y, int top_k, int renorm, int scoring_mode,
                     float routed_scale);

void geglu_forward(const Tensor* gate, const Tensor* up, Tensor* Y, int approximate);

void qkv_rope_split_forward(const Tensor* qkv, const Tensor* cos_cache,
                            const Tensor* sin_cache, const Tensor* position_ids,
                            Tensor* Q_out, Tensor* K_out, Tensor* V_out,
                            int q_num_heads, int kv_num_heads,
                            int rotary_dim, int interleaved);

void llm_sample_logits_forward(const Tensor* logits, const Tensor* token_history,
                               const Tensor* rng_uniform, Tensor* sampled_ids,
                               int top_k, float temperature, float top_p,
                               float min_p, float repetition_penalty,
                               float presence_penalty, float frequency_penalty);

void vision_patch_embed_forward(const Tensor* image, const Tensor* patch_weight,
                                const Tensor* patch_bias, const Tensor* pos_embed,
                                Tensor* out, int patch_h, int patch_w, int normalize_norm);

void multimodal_rope_forward(const Tensor* input, const Tensor* cos_cache,
                             const Tensor* sin_cache, const Tensor* position_ids,
                             Tensor* output, int num_heads,
                             int sec_t, int sec_h, int sec_w, int interleaved);

void vision_token_merge_forward(const Tensor* tokens, Tensor* output,
                                int grid_h, int grid_w, int merge_h, int merge_w, int mode);

void quantized_kv_attention_forward(const Tensor* Q, const Tensor* K_quant,
                                    const Tensor* V_quant, const Tensor* K_scale,
                                    const Tensor* V_scale, const Tensor* attn_bias,
                                    Tensor* Y, int q_num_heads, int kv_num_heads,
                                    float scale, int is_causal, int window_size, float softcap);

void log_mel_filterbank_forward(const Tensor* waveform, const Tensor* window,
                                const Tensor* mel_filters, Tensor* out,
                                int n_fft, int hop_length, int center_pad, float log_floor);

void* otbpe_load_file(const char* path);

void* otbpe_load_buffer(const void* data, size_t size);

void otbpe_destroy(void* handle);

int otbpe_vocab_size(const void* handle);

int otbpe_bos_id(const void* handle);

int otbpe_eos_id(const void* handle);

int otbpe_encode(const void* handle, const char* text_utf8, size_t text_len,
                 int add_bos, int add_eos, int32_t* out_ids, int max_ids);

size_t otbpe_decode(const void* handle, const int32_t* ids, int num_ids,
                    int skip_special, char* out_utf8, size_t max_bytes);

int otbpe_pretok_mode(const void* handle);

void gather_block_quant_forward(const Tensor* weight_or_bquant, const Tensor* scales,
                                const Tensor* zero_points, const Tensor* indices,
                                Tensor* output, int K, int block_size, int bits);

void matmul_transb_forward(const Tensor* A, const Tensor* B_nk, const Tensor* bias, Tensor* Y);

void flash_attention_kv_quant_forward(
    const Tensor* Q, const Tensor* K, const Tensor* V, const Tensor* attn_bias,
    const Tensor* past_k_i8, const Tensor* past_v_i8,
    const Tensor* past_ks, const Tensor* past_vs,
    Tensor* Y, Tensor* pres_k_i8, Tensor* pres_v_i8,
    Tensor* pres_ks, Tensor* pres_vs,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal, int window_size, float softcap
);

void otplan_set_trt_shim_path(const char* shim_so_path, const char* plugin_so_path);

int otplan_uma_session_pool_active(const void* handle);

int otplan_uma_ro_fallback_used(const void* handle);

int otplan_kv_inplace_active(const void* handle);

void flash_attention_strided_forward(
    const Tensor* Q, const Tensor* K, const Tensor* V,
    const Tensor* attn_bias, const Tensor* past_key,
    const Tensor* past_value, Tensor* Y,
    Tensor* present_key, Tensor* present_value,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal, int window_size, float softcap, int kv_seq_stride
);

void quantized_kv_attention_strided_forward(
    const Tensor* Q, const Tensor* K_quant,
    const Tensor* V_quant, const Tensor* K_scale,
    const Tensor* V_scale, const Tensor* attn_bias,
    Tensor* Y, int q_num_heads, int kv_num_heads,
    float scale, int is_causal, int window_size, float softcap, int kv_seq_stride
);

void flash_attention_kv_quant_strided_forward(
    const Tensor* Q, const Tensor* K, const Tensor* V, const Tensor* attn_bias,
    const Tensor* past_k_i8, const Tensor* past_v_i8,
    const Tensor* past_ks, const Tensor* past_vs,
    Tensor* Y, Tensor* pres_k_i8, Tensor* pres_v_i8,
    Tensor* pres_ks, Tensor* pres_vs,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal, int window_size, float softcap, int kv_seq_stride
);

int trt_engine_step_forward(const Tensor* engine_blob, const Tensor* const* inputs,
                            int num_inputs, Tensor* const* outputs, int num_outputs);

void slice_tail_tokens_forward(const Tensor* X, Tensor* Y, int keep_k, int prefill_last_only);

int otplan_set_state_seq_len(void* handle, int new_seq_len);

int otplan_evict_kv_window(void* handle, int sink_tokens, int keep_recent);

int otplan_cuda_graph_captured(const void* handle);

int otplan_cuda_graph_launches(const void* handle);

int otplan_step_decode_sample(
    void* handle,
    const int64_t* input_tokens,
    int batch_size,
    const int64_t* history_ids,
    int history_len,
    int top_k,
    float temperature,
    float top_p,
    float min_p,
    float repetition_penalty,
    float presence_penalty,
    float frequency_penalty,
    const float* rng_uniform,
    int64_t* out_next_tokens
);


void matmul_nbits_q4k_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
);

void matmul_nbits_q4k_int8_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
);

int otbpe_token_bytes(const void* handle, int32_t token_id, const char** out_bytes, int* out_is_special);

void llm_sample_logits_masked_forward(
    const Tensor* logits,
    const Tensor* history_ids,
    const Tensor* rng_uniform,
    const uint32_t* allowed_bitmask,
    int bitmask_words,
    Tensor* next_tokens,
    int top_k,
    float temperature,
    float top_p,
    float min_p,
    float repetition_penalty,
    float presence_penalty,
    float frequency_penalty
);

int otplan_step_decode_sample_masked(
    void* handle,
    const int64_t* input_tokens,
    int batch_size,
    const int64_t* history_ids,
    int history_len,
    const uint32_t* allowed_bitmask,
    int bitmask_words,
    int top_k,
    float temperature,
    float top_p,
    float min_p,
    float repetition_penalty,
    float presence_penalty,
    float frequency_penalty,
    const float* rng_uniform,
    int64_t* out_next_tokens
);

int graph_plan_execute_phase8_ext(const GraphExecStep* st, Tensor* slots, int num_slots);


void matmul_nbits_q3k_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
);

void matmul_nbits_q3k_int8_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
);

void matmul_nbits_iq4nl_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
);

void matmul_nbits_iq4nl_int8_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
);

void gated_act_split_forward(
    const Tensor* gate_up, Tensor* out, int is_geglu, int approx, float alpha
);

size_t otplan_kv_bytes_per_token(const void* handle);

int otplan_export_kv_prefix(
    const void* handle, int num_tokens, void* out_buf, size_t buf_cap
);

int otplan_import_kv_prefix(
    void* handle, int num_tokens, const void* in_buf, size_t buf_size
);


const char* orinflow_version_string(void);

int orinflow_abi_version(void);

void* otplan_clone_workspace(const void* base_handle);

int otplan_export_kv_range(
    const void* handle, int start_token, int num_tokens, void* out_buf, size_t buf_cap
);

int otplan_import_kv_range(
    void* handle, int dst_start_token, int num_tokens, int new_total_seq, const void* in_buf, size_t buf_size
);

void* otlora_load_file(const char* path);

void* otlora_load_buffer(const void* data, size_t size);

void otlora_destroy(void* lora_handle);

int otlora_num_entries(const void* lora_handle);

int otplan_attach_lora(void* plan_handle, const void* lora_handle, float scale_mult);

int otplan_detach_lora(void* plan_handle);

int otplan_active_lora_entries(const void* plan_handle);

void fwht_last_dim_forward(const Tensor* input, Tensor* output, int block_size);

void flash_attention_kv_int4_strided_forward(
    const Tensor* Q, const Tensor* K, const Tensor* V, const Tensor* attn_bias,
    const Tensor* past_k_i4, const Tensor* past_v_i4,
    const Tensor* past_ks, const Tensor* past_vs,
    Tensor* Y, Tensor* pres_k_i4, Tensor* pres_v_i4,
    Tensor* pres_ks, Tensor* pres_vs,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal, int window_size, float softcap,
    int kv_seq_stride, int use_hadamard
);

void flash_attention_kv_int4_forward(
    const Tensor* Q, const Tensor* K, const Tensor* V, const Tensor* attn_bias,
    const Tensor* past_k_i4, const Tensor* past_v_i4,
    const Tensor* past_ks, const Tensor* past_vs,
    Tensor* Y, Tensor* pres_k_i4, Tensor* pres_v_i4,
    Tensor* pres_ks, Tensor* pres_vs,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal, int window_size, float softcap,
    int use_hadamard
);


void qwen_patch_embed_3d_forward(
    const Tensor* frames, const Tensor* patch_weight,
    const Tensor* patch_bias, const Tensor* base_pos_embed,
    Tensor* output, int temporal_patch_size,
    int patch_h, int patch_w, int spatial_merge_size, int base_grid_h
);

void dart_visual_prune_forward(
    const Tensor* vis_tokens, Tensor* pruned_tokens, Tensor* kept_indices,
    int keep_tokens, int num_pivots
);

void dinov3_patch_embed_forward(
    const Tensor* image, const Tensor* patch_weight, const Tensor* patch_bias,
    const Tensor* cls_token, const Tensor* register_tokens, const Tensor* base_pos_embed,
    Tensor* output, int patch_h, int patch_w, int num_registers, int base_grid_h
);

void dinov3_axial_rope_forward(
    const Tensor* input, const Tensor* inv_freq, const Tensor* ref_image,
    Tensor* output, int num_heads, int prefix_len,
    int patch_h, int patch_w, int coord_mode, int interleaved
);

void sam2_decode_masks_forward(
    const Tensor* img_tokens, const Tensor* hyper_in,
    const Tensor* up_weight, const Tensor* up_bias,
    Tensor* masks_out, int grid_h, int grid_w, int scale_factor, int act_gelu
);

int otplan_hibernate(void* handle);
int otplan_wake(void* handle, int prefetch_weights);
int otplan_is_hibernated(const void* handle);
size_t otplan_footprint_bytes(const void* handle);
size_t otplan_active_resident_bytes(const void* handle);

void gated_deltanet_forward(
    const Tensor* qkv, const Tensor* z,
    const Tensor* b_gate, const Tensor* a_gate,
    const Tensor* conv_weight, const Tensor* conv_bias,
    const Tensor* A_log, const Tensor* dt_bias,
    const Tensor* norm_weight,
    const Tensor* past_conv_state, const Tensor* past_ssm_state,
    Tensor* output, Tensor* present_conv_state, Tensor* present_ssm_state,
    int num_k_heads, int num_v_heads,
    int head_k_dim, int head_v_dim,
    int conv_kernel, float rms_eps
);

#define GDN_TC_MODE_AUTO 0
#define GDN_TC_MODE_SCALAR_SEQ 1
#define GDN_TC_MODE_WY_FP16_TC 2
#define GDN_TC_MODE_WY_BF16_TC 3
#define GDN_TC_MODE_WY_FP32 4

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
);

size_t otplan_recurrent_state_bytes(const void* handle);
int otplan_export_recurrent_state(const void* handle, void* out_buf, size_t buf_cap);
int otplan_import_recurrent_state(void* handle, const void* in_buf, size_t buf_size);


#define NSA_TC_MODE_AUTO 0
#define NSA_TC_MODE_FP16_TC 1
#define NSA_TC_MODE_BF16_TC 2
#define NSA_TC_MODE_FP32 3

#define NSA_GATE_NONE 0
#define NSA_GATE_SIGMOID 1
#define NSA_GATE_SWISH 2

void nsa_block_sparse_attention_forward(
    const Tensor* Q, const Tensor* K, const Tensor* V,
    const Tensor* attn_gate, const Tensor* past_key, const Tensor* past_value,
    const Tensor* branch_gates,
    Tensor* Y, Tensor* present_key, Tensor* present_value,
    int q_num_heads, int kv_num_heads,
    float scale, int is_causal,
    int block_size, int top_k_blocks, int init_blocks, int local_window_tokens,
    int gate_mode, int tc_mode, float cmp_weight, float softcap, int kv_seq_stride
);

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
);

void paged_kv_int4_pack_tokens_forward(
    const Tensor* k_seq, const Tensor* v_seq,
    Tensor* key_pool_i4, Tensor* value_pool_i4,
    Tensor* key_scales, Tensor* value_scales,
    Tensor* key_running_sum, Tensor* value_running_sum,
    Tensor* key_summary, Tensor* value_summary,
    const Tensor* block_ids, const Tensor* block_offsets,
    int use_hadamard
);

void paged_kv_int4_dequant_tokens_forward(
    const Tensor* key_pool_i4, const Tensor* value_pool_i4,
    const Tensor* key_scales, const Tensor* value_scales,
    const Tensor* block_ids, const Tensor* block_offsets,
    Tensor* k_out, Tensor* v_out,
    int use_hadamard, int inverse_hadamard
);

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
);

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
);


#define VISION_TC_MODE_AUTO 0
#define VISION_TC_MODE_FP16_TC 1
#define VISION_TC_MODE_BF16_TC 2
#define VISION_TC_MODE_FP32 3

#define VISION_ACT_NONE 0
#define VISION_ACT_GELU_TANH 1
#define VISION_ACT_GELU_ERF 2
#define VISION_ACT_SILU 3

void vision_quant_pack_int4_forward(
    const Tensor* W_f32,
    const Tensor* awq_scale,
    Tensor* W_q4_out,
    Tensor* W_scales_out,
    Tensor* inv_scale_out,
    int group_size,
    int hadamard_block
);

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
);

#define OTPLAN_MAX_PROFILE_OPCODES 128

void otplan_uma_reset_peak(void);
void otplan_uma_sample_watermark(uint64_t* out_u64_16, int* out_i32_10);
void otplan_profiler_set_enabled(int enable);
int otplan_profiler_is_enabled(void);
void otplan_profiler_reset(void);
int otplan_profiler_get_op_stats(
    uint64_t* out_calls,
    uint64_t* out_total_ns,
    uint64_t* out_max_ns,
    int max_opcodes
);
const char* otplan_opcode_name(int opcode);

#endif
