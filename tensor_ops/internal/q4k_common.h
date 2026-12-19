#ifndef TENSOR_OPS_INTERNAL_Q4K_COMMON_H
#define TENSOR_OPS_INTERNAL_Q4K_COMMON_H

#include "../tensor_ops_internal.h"

static const int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static inline float q4k_fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
    uint32_t exp = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400U) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFU;
            bits = sign | ((exp + 112U) << 23) | (mant << 13);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(float));
    return out;
}

static inline void q4k_unpack_scale_min_k4(const uint8_t* sm, int sb, uint8_t* out_sc, uint8_t* out_m) {
    if (sb < 4) {
        *out_sc = sm[sb] & 63U;
        *out_m = sm[sb + 4] & 63U;
    } else {
        *out_sc = (uint8_t)((sm[sb + 4] & 0x0FU) | ((sm[sb - 4] >> 6) << 4));
        *out_m = (uint8_t)((sm[sb + 4] >> 4) | ((sm[sb] >> 6) << 4));
    }
}

static inline void q4k_decode_super_header(const uint8_t* hdr16, float eff_sc[8], float eff_min[8]) {
    uint16_t d_bits = (uint16_t)hdr16[0] | ((uint16_t)hdr16[1] << 8);
    uint16_t dm_bits = (uint16_t)hdr16[2] | ((uint16_t)hdr16[3] << 8);
    float d = q4k_fp16_bits_to_f32(d_bits);
    float dmin = q4k_fp16_bits_to_f32(dm_bits);
    const uint8_t* sm = hdr16 + 4;
    for (int sb = 0; sb < 8; ++sb) {
        uint8_t sq = 0, mq = 0;
        q4k_unpack_scale_min_k4(sm, sb, &sq, &mq);
        eff_sc[sb] = d * (float)sq;
        eff_min[sb] = dmin * (float)mq;
    }
}

static inline void q3k_decode_super_header(const uint8_t* hdr14, float eff_sc[16]) {
    uint16_t d_bits = (uint16_t)hdr14[12] | ((uint16_t)hdr14[13] << 8);
    float d = q4k_fp16_bits_to_f32(d_bits);
    for (int j = 0; j < 4; ++j) {
        uint8_t h = hdr14[8 + j];
        int s0 = (int)((hdr14[j] & 0x0FU) | (((h >> 0) & 3U) << 4)) - 32;
        int s1 = (int)((hdr14[4 + j] & 0x0FU) | (((h >> 2) & 3U) << 4)) - 32;
        int s2 = (int)(((hdr14[j] >> 4) & 0x0FU) | (((h >> 4) & 3U) << 4)) - 32;
        int s3 = (int)(((hdr14[4 + j] >> 4) & 0x0FU) | (((h >> 6) & 3U) << 4)) - 32;
        eff_sc[j] = d * (float)s0;
        eff_sc[j + 4] = d * (float)s1;
        eff_sc[j + 8] = d * (float)s2;
        eff_sc[j + 12] = d * (float)s3;
    }
}

static inline int8_t q3k_unpack_q3(const uint8_t* qb96, int off) {
    int hf = off >> 7;
    int rem = off & 127;
    int grp = rem >> 5;
    int l = rem & 31;
    uint8_t low2 = (qb96[hf * 32 + l] >> (grp * 2)) & 3U;
    uint8_t hbit = (qb96[64 + l] >> (hf * 4 + grp)) & 1U;
    return (int8_t)((int)(low2 | (hbit << 2)) - 4);
}

static inline int q4k_is_superblock_tensor(
    const Tensor* B_quant, const Tensor* scales, const Tensor* zero_points,
    int K, int N, int block_size, int bits
) {
    if (bits != 4 || block_size != 256 || K <= 0 || N <= 0) return 0;
    if (!B_quant || !scales || !B_quant->data || !scales->data) return 0;
    if (zero_points && zero_points->data && zero_points->size > 0) return 0;
    if (B_quant->dtype != DTYPE_UINT8 || scales->dtype != DTYPE_UINT8) return 0;
    size_t n_sup = (size_t)((K + 255) / 256);
    return (B_quant->size == (size_t)N * n_sup * 128U && scales->size == (size_t)N * n_sup * 16U) ? 1 : 0;
}

static inline int q3k_is_superblock_tensor(
    const Tensor* B_quant, const Tensor* scales, const Tensor* zero_points,
    int K, int N, int block_size, int bits
) {
    if (bits != 4 || block_size != 256 || K <= 0 || N <= 0) return 0;
    if (!B_quant || !scales || !B_quant->data || !scales->data) return 0;
    if (zero_points && zero_points->data && zero_points->size > 0) return 0;
    if (B_quant->dtype != DTYPE_UINT8 || scales->dtype != DTYPE_UINT8) return 0;
    size_t n_sup = (size_t)((K + 255) / 256);
    return (B_quant->size == (size_t)N * n_sup * 96U && scales->size == (size_t)N * n_sup * 14U) ? 1 : 0;
}

static inline int iq4nl_is_block_tensor(
    const Tensor* B_quant, const Tensor* scales, const Tensor* zero_points,
    int K, int N, int block_size, int bits
) {
    if (bits != 4 || block_size != 32 || K <= 0 || N <= 0) return 0;
    if (!B_quant || !scales || !B_quant->data || !scales->data) return 0;
    if (zero_points && zero_points->data && zero_points->size > 0) return 0;
    if (B_quant->dtype != DTYPE_UINT8 || scales->dtype != DTYPE_UINT8) return 0;
    size_t n_blk = (size_t)((K + 31) / 32);
    return (B_quant->size == (size_t)N * n_blk * 16U && scales->size == (size_t)N * n_blk * 2U) ? 1 : 0;
}

void matmul_nbits_q4k_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
);

void matmul_nbits_q4k_int8_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
);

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

#endif
