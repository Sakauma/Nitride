#include "tensor_ops_internal.h"
#include "internal/q4k_common.h"
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

static inline float nbits_i8_read_zp(const Tensor* zp, int N, int n_blocks, int bits, int n, int blk) {
    float def_zp = (bits == 4) ? 8.0f : 128.0f;
    if (!zp || !zp->data || zp->size == 0) return def_zp;
    size_t total_blocks = (size_t)N * (size_t)n_blocks;
    if (bits == 4 && zp->dtype == DTYPE_UINT8) {
        size_t packed_cols = (size_t)((n_blocks + 1) / 2);
        if (zp->size == (size_t)N * packed_cols && zp->size != total_blocks) {
            uint8_t bv = ((const uint8_t*)zp->data)[(size_t)n * packed_cols + (size_t)(blk >> 1)];
            return (float)((blk & 1) ? ((bv >> 4) & 0x0FU) : (bv & 0x0FU));
        }
    }
    size_t idx = (size_t)n * (size_t)n_blocks + (size_t)blk;
    return (idx < zp->size) ? get_value_as_float(zp, idx) : def_zp;
}

static inline void nbits_quant_act_blk(
    const float* a_src, int vk, int stride_k,
    int8_t* aq_dst, float* out_scale, int32_t* out_sum
) {
    float amax = 0.0f;
    for (int j = 0; j < vk; ++j) {
        float v = fabsf(a_src[j]);
        if (v > amax) amax = v;
    }
    memset(aq_dst, 0, (size_t)stride_k);
    if (amax <= 1e-16f) {
        *out_scale = 0.0f;
        *out_sum = 0;
        return;
    }
    float sc = amax / 127.0f;
    float inv_sc = 127.0f / amax;
    int32_t s_acc = 0;
    for (int j = 0; j < vk; ++j) {
        int q = (int)lrintf(a_src[j] * inv_sc);
        if (q > 127) q = 127;
        else if (q < -127) q = -127;
        aq_dst[j] = (int8_t)q;
        s_acc += q;
    }
    *out_scale = sc;
    *out_sum = s_acc;
}

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2")))
static int32_t nbits_dot_w4a8_avx2(const int8_t* aq, const uint8_t* q_blk, int vk) {
    __m256i acc = _mm256_setzero_si256();
    __m256i ones16 = _mm256_set1_epi16(1);
    __m128i mask0f = _mm_set1_epi8(0x0F);
    int j = 0;
    for (; j + 32 <= vk; j += 32) {
        __m128i raw16 = _mm_loadu_si128((const __m128i*)(q_blk + (j >> 1)));
        __m128i lo = _mm_and_si128(raw16, mask0f);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f);
        __m128i w0 = _mm_unpacklo_epi8(lo, hi);
        __m128i w1 = _mm_unpackhi_epi8(lo, hi);
        __m256i w32 = _mm256_set_m128i(w1, w0);
        __m256i a32 = _mm256_loadu_si256((const __m256i*)(aq + j));
        __m256i p16 = _mm256_maddubs_epi16(w32, a32);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
    }
    __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(1, 0, 3, 2)));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(2, 3, 0, 1)));
    int32_t total = _mm_cvtsi128_si32(sum128);
    for (; j < vk; ++j) {
        uint8_t bv = q_blk[j >> 1];
        int wv = (j & 1) ? ((bv >> 4) & 0x0F) : (bv & 0x0F);
        total += (int32_t)aq[j] * wv;
    }
    return total;
}

__attribute__((target("avx2")))
static int32_t nbits_dot_w8a8_avx2(const int8_t* aq, const uint8_t* q_blk, int vk) {
    __m256i acc = _mm256_setzero_si256();
    int j = 0;
    for (; j + 16 <= vk; j += 16) {
        __m256i w16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(q_blk + j)));
        __m256i a16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(aq + j)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w16, a16));
    }
    __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(1, 0, 3, 2)));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(2, 3, 0, 1)));
    int32_t total = _mm_cvtsi128_si32(sum128);
    for (; j < vk; ++j) total += (int32_t)aq[j] * (int32_t)q_blk[j];
    return total;
}
#elif defined(__aarch64__)
static int32_t nbits_dot_w4a8_neon(const int8_t* aq, const uint8_t* q_blk, int vk) {
    int32x4_t acc = vdupq_n_s32(0);
    uint8x16_t m0f = vdupq_n_u8(0x0F);
    int j = 0;
    for (; j + 32 <= vk; j += 32) {
        uint8x16_t raw = vld1q_u8(q_blk + (j >> 1));
        uint8x16_t lo = vandq_u8(raw, m0f);
        uint8x16_t hi = vshrq_n_u8(raw, 4);
        int8x16_t w0 = vreinterpretq_s8_u8(vzip1q_u8(lo, hi));
        int8x16_t w1 = vreinterpretq_s8_u8(vzip2q_u8(lo, hi));
        int8x16_t a0 = vld1q_s8(aq + j);
        int8x16_t a1 = vld1q_s8(aq + j + 16);
#if defined(__ARM_FEATURE_DOTPROD)
        acc = vdotq_s32(acc, w0, a0);
        acc = vdotq_s32(acc, w1, a1);
#else
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w0), vget_low_s8(a0)));
        acc = vpadalq_s16(acc, vmull_high_s8(w0, a0));
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w1), vget_low_s8(a1)));
        acc = vpadalq_s16(acc, vmull_high_s8(w1, a1));
#endif
    }
    int32_t total = vaddvq_s32(acc);
    for (; j < vk; ++j) {
        uint8_t bv = q_blk[j >> 1];
        int wv = (j & 1) ? ((bv >> 4) & 0x0F) : (bv & 0x0F);
        total += (int32_t)aq[j] * wv;
    }
    return total;
}

static int32_t nbits_dot_w8a8_neon(const int8_t* aq, const uint8_t* q_blk, int vk, int32_t aq_sum) {
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdupq_n_s32(0);
    uint8x16_t bias80 = vdupq_n_u8(0x80);
    int j = 0;
    for (; j + 16 <= vk; j += 16) {
        int8x16_t ws = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(q_blk + j), bias80));
        int8x16_t as = vld1q_s8(aq + j);
        acc = vdotq_s32(acc, ws, as);
    }
    int32_t total = vaddvq_s32(acc);
    for (; j < vk; ++j) total += (int32_t)aq[j] * ((int32_t)q_blk[j] - 128);
    return total + 128 * aq_sum;
#else
    (void)aq_sum;
    int32_t total = 0;
    for (int j = 0; j < vk; ++j) total += (int32_t)aq[j] * (int32_t)q_blk[j];
    return total;
#endif
}
#endif

static inline int32_t nbits_dot_i32_dispatch(const int8_t* aq, const uint8_t* q_blk, int vk, int bits, int32_t aq_sum) {
#if defined(__x86_64__) && defined(__GNUC__)
    static int checked = 0, has_avx2 = 0;
    if (!checked) { __builtin_cpu_init(); has_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0; checked = 1; }
    if (has_avx2) {
        (void)aq_sum;
        return (bits == 4) ? nbits_dot_w4a8_avx2(aq, q_blk, vk) : nbits_dot_w8a8_avx2(aq, q_blk, vk);
    }
#elif defined(__aarch64__)
    return (bits == 4) ? nbits_dot_w4a8_neon(aq, q_blk, vk) : nbits_dot_w8a8_neon(aq, q_blk, vk, aq_sum);
#endif
    (void)aq_sum;
    int32_t total = 0;
    if (bits == 4) {
        for (int j = 0; j < vk; ++j) {
            uint8_t bv = q_blk[j >> 1];
            int wv = (j & 1) ? ((bv >> 4) & 0x0F) : (bv & 0x0F);
            total += (int32_t)aq[j] * wv;
        }
    } else {
        for (int j = 0; j < vk; ++j) total += (int32_t)aq[j] * (int32_t)q_blk[j];
    }
    return total;
}

void matmul_nbits_int8_forward(const Tensor* A, const Tensor* B_quant,
                               const Tensor* scales, const Tensor* zero_points,
                               const Tensor* bias, Tensor* Y,
                               int K, int N, int block_size, int bits) {
    if (!A || !B_quant || !scales || !Y || !A->data || !B_quant->data || !scales->data || !Y->data) return;
    if (q4k_is_superblock_tensor(B_quant, scales, zero_points, K, N, block_size, bits)) {
        matmul_nbits_q4k_int8_forward(A, B_quant, scales, bias, Y, K, N);
        return;
    }
    if (q3k_is_superblock_tensor(B_quant, scales, zero_points, K, N, block_size, bits)) {
        matmul_nbits_q3k_int8_forward(A, B_quant, scales, bias, Y, K, N);
        return;
    }
    if (iq4nl_is_block_tensor(B_quant, scales, zero_points, K, N, block_size, bits)) {
        matmul_nbits_iq4nl_int8_forward(A, B_quant, scales, bias, Y, K, N);
        return;
    }
    if (A->dtype != DTYPE_FLOAT32 || Y->dtype != DTYPE_FLOAT32) {
        matmul_nbits_forward(A, B_quant, scales, zero_points, bias, Y, K, N, block_size, bits);
        return;
    }
    if (A->ndim < 1 || Y->ndim < 1 || K <= 0 || N <= 0 || block_size <= 0 || (bits != 4 && bits != 8)) return;
    if (B_quant->dtype != DTYPE_UINT8 || A->shape[A->ndim - 1] != K || Y->shape[Y->ndim - 1] != N) return;

    size_t M = A->size / (size_t)K;
    if (M == 0 || Y->size != M * (size_t)N) return;

    int n_blocks = (K + block_size - 1) / block_size;
    int blob_size = (bits == 4) ? ((block_size + 1) / 2) : block_size;
    int stride_k = (block_size + 31) & ~31;
    if (B_quant->size < (size_t)N * (size_t)n_blocks * (size_t)blob_size) return;
    if (scales->size < (size_t)N * (size_t)n_blocks) return;

    int8_t* aq_buf = (int8_t*)malloc(M * (size_t)n_blocks * (size_t)stride_k);
    float* asc_buf = (float*)malloc(M * (size_t)n_blocks * sizeof(float));
    int32_t* asum_buf = (int32_t*)malloc(M * (size_t)n_blocks * sizeof(int32_t));
    if (!aq_buf || !asc_buf || !asum_buf) {
        free(aq_buf); free(asc_buf); free(asum_buf);
        return;
    }

    const float* a_ptr = (const float*)A->data;
    #pragma omp parallel for collapse(2) if(M * (size_t)n_blocks >= 32)
    for (size_t m = 0; m < M; ++m) {
        for (int blk = 0; blk < n_blocks; ++blk) {
            int k0 = blk * block_size;
            int vk = (k0 + block_size <= K) ? block_size : (K - k0);
            size_t mb = m * (size_t)n_blocks + (size_t)blk;
            nbits_quant_act_blk(a_ptr + m * (size_t)K + k0, vk, stride_k, aq_buf + mb * (size_t)stride_k, &asc_buf[mb], &asum_buf[mb]);
        }
    }

    int has_bias = (bias && bias->data && bias->size >= (size_t)N);
    const float* s_f32 = (scales->dtype == DTYPE_FLOAT32) ? (const float*)scales->data : NULL;
    const float* b_f32 = (has_bias && bias->dtype == DTYPE_FLOAT32) ? (const float*)bias->data : NULL;
    const uint8_t* q_base = (const uint8_t*)B_quant->data;
    float* y_ptr = (float*)Y->data;

    #pragma omp parallel for collapse(2) if(M * (size_t)N * (size_t)K >= 32768)
    for (size_t m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            const uint8_t* q_n = q_base + (size_t)n * (size_t)n_blocks * (size_t)blob_size;
            float total = has_bias ? (b_f32 ? b_f32[n] : get_value_as_float(bias, (size_t)n)) : 0.0f;
            for (int blk = 0; blk < n_blocks; ++blk) {
                size_t mb = m * (size_t)n_blocks + (size_t)blk;
                float a_sc = asc_buf[mb];
                if (a_sc == 0.0f) continue;
                int k0 = blk * block_size;
                int vk = (k0 + block_size <= K) ? block_size : (K - k0);
                size_t s_idx = (size_t)n * (size_t)n_blocks + (size_t)blk;
                float w_sc = s_f32 ? s_f32[s_idx] : get_value_as_float(scales, s_idx);
                float zp = nbits_i8_read_zp(zero_points, N, n_blocks, bits, n, blk);
                int32_t dot_i = nbits_dot_i32_dispatch(aq_buf + mb * (size_t)stride_k, q_n + (size_t)blk * (size_t)blob_size, vk, bits, asum_buf[mb]);
                total += (a_sc * w_sc) * ((float)dot_i - zp * (float)asum_buf[mb]);
            }
            y_ptr[m * (size_t)N + (size_t)n] = total;
        }
    }
    free(asum_buf);
    free(asc_buf);
    free(aq_buf);
}
