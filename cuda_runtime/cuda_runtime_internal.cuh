#ifndef ONNX_TRANSLATOR_CUDA_RUNTIME_INTERNAL_CUH
#define ONNX_TRANSLATOR_CUDA_RUNTIME_INTERNAL_CUH

#include <math.h>
#include <float.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

extern "C" {
#include "../tensor_ops/tensor_ops.h"
#include "../tensor_ops/tensor_ops_dtype.h"
}

#define CUDA_RT_MAX_NDIM 16
#define CUDA_RT_SCRATCH_SLOTS 32

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define CRT_HOST_DEVICE __host__ __device__
#define CRT_DEVICE __device__
#define CRT_GLOBAL __global__
#elif defined(ONNX_CUDA_SIMULATE_DEVICE)
#define CRT_HOST_DEVICE
#define CRT_DEVICE
#define CRT_GLOBAL
#else
#error "Compile with nvcc or define ONNX_CUDA_SIMULATE_DEVICE"
#endif

static inline size_t crt_dtype_bytes(DataType dt) {
    switch (dt) {
        case DTYPE_FLOAT64:
        case DTYPE_INT64:
        case DTYPE_UINT64:
        case DTYPE_COMPLEX64:
            return 8;
        case DTYPE_COMPLEX128:
            return 16;
        case DTYPE_FLOAT32:
        case DTYPE_INT32:
        case DTYPE_UINT32:
            return 4;
        case DTYPE_FLOAT16:
        case DTYPE_BFLOAT16:
        case DTYPE_INT16:
        case DTYPE_UINT16:
            return 2;
        default:
            return 1;
    }
}

static inline int crt_dtype_supported(int dt) {
    switch (dt) {
        case DTYPE_FLOAT8_E4M3:
        case DTYPE_FLOAT8_E5M2:
        case DTYPE_FLOAT16:
        case DTYPE_BFLOAT16:
        case DTYPE_FLOAT32:
        case DTYPE_FLOAT64:
        case DTYPE_INT8:
        case DTYPE_UINT8:
        case DTYPE_INT16:
        case DTYPE_UINT16:
        case DTYPE_INT32:
        case DTYPE_UINT32:
        case DTYPE_INT64:
        case DTYPE_UINT64:
        case DTYPE_BOOL:
            return 1;
        default:
            return 0;
    }
}

CRT_HOST_DEVICE static inline uint16_t crt_f32_to_f16(float value) {
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(uint32_t));
    uint32_t sign = (bits >> 16) & 0x8000U;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFU);
    uint32_t mant = bits & 0x007FFFFFU;
    if (exp == 255) {
        if (mant != 0) return (uint16_t)(sign | 0x7E00U | (mant >> 13));
        return (uint16_t)(sign | 0x7C00U);
    }
    if (exp == 0 && mant == 0) return (uint16_t)sign;
    int32_t new_exp = exp - 127 + 15;
    uint32_t full_mant = mant;
    if (exp != 0) full_mant |= 0x800000U;
    else new_exp++;
    int shift = 13;
    if (new_exp <= 0) {
        shift += (1 - new_exp);
        new_exp = 0;
    }
    if (shift > 24) return (uint16_t)sign;
    uint32_t mant_10 = full_mant >> shift;
    uint32_t guard = (full_mant >> (shift - 1)) & 1U;
    uint32_t mask = (1U << (shift - 1)) - 1U;
    uint32_t sticky = (full_mant & mask) != 0U;
    uint32_t lsb = mant_10 & 1U;
    if (guard && (sticky || lsb)) {
        mant_10++;
        if (new_exp == 0) {
            if (mant_10 & 0x400U) new_exp = 1;
        } else if (mant_10 & 0x800U) {
            mant_10 = 0;
            new_exp++;
        }
    }
    if (new_exp >= 31) return (uint16_t)(sign | 0x7C00U);
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | (mant_10 & 0x3FFU));
}

CRT_HOST_DEVICE static inline float crt_f16_to_f32(uint16_t value) {
    uint32_t sign = ((uint32_t)value & 0x8000U) << 16;
    uint32_t exp = (value >> 10) & 0x1FU;
    uint32_t frac = value & 0x3FFU;
    uint32_t bits = 0;
    if (exp == 0 && frac == 0) {
        bits = sign;
    } else if (exp == 31) {
        bits = sign | 0x7F800000U | (frac << 13);
    } else if (exp == 0) {
        int32_t new_exp = -14 + 127;
        while ((frac & 0x400U) == 0) {
            frac <<= 1;
            new_exp--;
        }
        frac &= 0x3FFU;
        bits = sign | ((uint32_t)new_exp << 23) | (frac << 13);
    } else {
        uint32_t new_exp = exp - 15 + 127;
        bits = sign | (new_exp << 23) | (frac << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(float));
    return out;
}

CRT_HOST_DEVICE static inline uint16_t crt_f32_to_bf16(float value) {
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(uint32_t));
    if ((bits & 0x7F800000U) == 0x7F800000U && (bits & 0x007FFFFFU) != 0U) {
        return (uint16_t)((bits >> 16) | 0x0040U);
    }
    uint32_t lsb = (bits >> 16) & 1U;
    uint32_t guard = (bits >> 15) & 1U;
    uint32_t sticky = (bits & 0x7FFFU) != 0U;
    uint32_t rounded = bits + ((guard && (sticky || lsb)) ? 0x10000U : 0U);
    if ((bits & 0x7F800000U) != 0x7F800000U && (rounded & 0x7F800000U) == 0x7F800000U) {
        return (uint16_t)(((bits & 0x80000000U) >> 16) | 0x7F80U);
    }
    return (uint16_t)(rounded >> 16);
}

CRT_HOST_DEVICE static inline float crt_bf16_to_f32(uint16_t value) {
    uint32_t bits = ((uint32_t)value) << 16;
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(float));
    return out;
}

CRT_HOST_DEVICE static inline float crt_fp8_e4m3_to_f32(uint8_t val) {
    uint32_t sign = ((uint32_t)val & 0x80U) << 24;
    uint32_t exp = (val & 0x78U) >> 3;
    uint32_t mant = (val & 0x07U);
    uint32_t bits = 0;
    if (exp == 0 && mant == 0) bits = sign;
    else if (exp == 15 && mant == 7) bits = sign | 0x7FC00000U;
    else if (exp == 0) {
        int32_t ne = -6 + 127;
        while ((mant & 0x08U) == 0) { mant <<= 1; ne--; }
        mant &= 0x07U;
        bits = sign | ((uint32_t)ne << 23) | (mant << 20);
    } else {
        bits = sign | ((exp + 120U) << 23) | (mant << 20);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(float));
    return out;
}

CRT_HOST_DEVICE static inline float crt_fp8_e5m2_to_f32(uint8_t val) {
    uint32_t sign = ((uint32_t)val & 0x80U) << 24;
    uint32_t exp = (val & 0x7CU) >> 2;
    uint32_t mant = (val & 0x03U);
    uint32_t bits = 0;
    if (exp == 0 && mant == 0) bits = sign;
    else if (exp == 31) bits = sign | 0x7F800000U | ((mant << 21) | (mant ? 0x400000U : 0U));
    else if (exp == 0) {
        int32_t ne = -14 + 127;
        while ((mant & 0x04U) == 0) { mant <<= 1; ne--; }
        mant &= 0x03U;
        bits = sign | ((uint32_t)ne << 23) | (mant << 21);
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 21);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(float));
    return out;
}

CRT_HOST_DEVICE static inline double crt_read_as_double(const void* data, int dtype, size_t idx) {
    switch (dtype) {
        case DTYPE_FLOAT8_E4M3: return (double)crt_fp8_e4m3_to_f32(((const uint8_t*)data)[idx]);
        case DTYPE_FLOAT8_E5M2: return (double)crt_fp8_e5m2_to_f32(((const uint8_t*)data)[idx]);
        case DTYPE_FLOAT32: return (double)((const float*)data)[idx];
        case DTYPE_FLOAT64: return ((const double*)data)[idx];
        case DTYPE_FLOAT16: return (double)crt_f16_to_f32(((const uint16_t*)data)[idx]);
        case DTYPE_BFLOAT16: return (double)crt_bf16_to_f32(((const uint16_t*)data)[idx]);
        case DTYPE_INT8: return (double)((const int8_t*)data)[idx];
        case DTYPE_UINT8: return (double)((const uint8_t*)data)[idx];
        case DTYPE_INT16: return (double)((const int16_t*)data)[idx];
        case DTYPE_UINT16: return (double)((const uint16_t*)data)[idx];
        case DTYPE_INT32: return (double)((const int32_t*)data)[idx];
        case DTYPE_UINT32: return (double)((const uint32_t*)data)[idx];
        case DTYPE_INT64: return (double)((const int64_t*)data)[idx];
        case DTYPE_UINT64: return (double)((const uint64_t*)data)[idx];
        case DTYPE_BOOL: return ((const uint8_t*)data)[idx] ? 1.0 : 0.0;
        default: return 0.0;
    }
}

CRT_HOST_DEVICE static inline int64_t crt_read_as_int64(const void* data, int dtype, size_t idx) {
    switch (dtype) {
        case DTYPE_INT64: return ((const int64_t*)data)[idx];
        case DTYPE_INT32: return (int64_t)((const int32_t*)data)[idx];
        case DTYPE_INT16: return (int64_t)((const int16_t*)data)[idx];
        case DTYPE_INT8: return (int64_t)((const int8_t*)data)[idx];
        case DTYPE_UINT64: {
            uint64_t v = ((const uint64_t*)data)[idx];
            return v > (uint64_t)INT64_MAX ? INT64_MAX : (int64_t)v;
        }
        case DTYPE_UINT32: return (int64_t)((const uint32_t*)data)[idx];
        case DTYPE_UINT16: return (int64_t)((const uint16_t*)data)[idx];
        case DTYPE_UINT8: return (int64_t)((const uint8_t*)data)[idx];
        case DTYPE_BOOL: return ((const uint8_t*)data)[idx] ? 1 : 0;
        default: {
            double d = crt_read_as_double(data, dtype, idx);
            if (isnan(d)) return 0;
            if (d >= 9223372036854775807.0) return INT64_MAX;
            if (d <= -9223372036854775808.0) return INT64_MIN;
            return (int64_t)d;
        }
    }
}

CRT_HOST_DEVICE static inline int64_t crt_sat_i64(double v) {
    if (isnan(v)) return 0;
    if (v >= 9223372036854775807.0) return INT64_MAX;
    if (v <= -9223372036854775808.0) return INT64_MIN;
    return (int64_t)v;
}

CRT_HOST_DEVICE static inline void crt_write_from_double(void* data, int dtype, size_t idx, double val) {
    switch (dtype) {
        case DTYPE_FLOAT32: ((float*)data)[idx] = (float)val; break;
        case DTYPE_FLOAT64: ((double*)data)[idx] = val; break;
        case DTYPE_FLOAT16: ((uint16_t*)data)[idx] = crt_f32_to_f16((float)val); break;
        case DTYPE_BFLOAT16: ((uint16_t*)data)[idx] = crt_f32_to_bf16((float)val); break;
        case DTYPE_BOOL: ((uint8_t*)data)[idx] = (val != 0.0) ? 1 : 0; break;
        case DTYPE_INT8: {
            int64_t iv = crt_sat_i64(val);
            ((int8_t*)data)[idx] = (int8_t)(iv < -128 ? -128 : (iv > 127 ? 127 : iv));
            break;
        }
        case DTYPE_UINT8: {
            int64_t iv = crt_sat_i64(val);
            ((uint8_t*)data)[idx] = (uint8_t)(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
            break;
        }
        case DTYPE_INT16: {
            int64_t iv = crt_sat_i64(val);
            ((int16_t*)data)[idx] = (int16_t)(iv < -32768 ? -32768 : (iv > 32767 ? 32767 : iv));
            break;
        }
        case DTYPE_UINT16: {
            int64_t iv = crt_sat_i64(val);
            ((uint16_t*)data)[idx] = (uint16_t)(iv < 0 ? 0 : (iv > 65535 ? 65535 : iv));
            break;
        }
        case DTYPE_INT32: {
            int64_t iv = crt_sat_i64(val);
            ((int32_t*)data)[idx] = (int32_t)(iv < INT32_MIN ? INT32_MIN : (iv > INT32_MAX ? INT32_MAX : iv));
            break;
        }
        case DTYPE_UINT32: {
            int64_t iv = crt_sat_i64(val);
            ((uint32_t*)data)[idx] = (uint32_t)(iv < 0 ? 0 : (iv > (int64_t)UINT32_MAX ? UINT32_MAX : iv));
            break;
        }
        case DTYPE_INT64: ((int64_t*)data)[idx] = crt_sat_i64(val); break;
        case DTYPE_UINT64: {
            if (isnan(val) || val <= 0.0) ((uint64_t*)data)[idx] = 0ULL;
            else if (val >= 18446744073709551615.0) ((uint64_t*)data)[idx] = UINT64_MAX;
            else ((uint64_t*)data)[idx] = (uint64_t)val;
            break;
        }
        default: break;
    }
}

struct CrtShapeArr {
    int dims[CUDA_RT_MAX_NDIM];
    int strides[CUDA_RT_MAX_NDIM];
    int ndim;
};

static inline CrtShapeArr crt_make_shape(const Tensor* t) {
    CrtShapeArr s;
    memset(&s, 0, sizeof(s));
    if (!t || t->ndim <= 0) {
        s.ndim = 0;
        return s;
    }
    s.ndim = t->ndim > CUDA_RT_MAX_NDIM ? CUDA_RT_MAX_NDIM : t->ndim;
    for (int i = 0; i < s.ndim; ++i) s.dims[i] = t->shape[i];
    if (s.ndim > 0) {
        s.strides[s.ndim - 1] = 1;
        for (int i = s.ndim - 2; i >= 0; --i) {
            s.strides[i] = s.strides[i + 1] * (s.dims[i + 1] > 0 ? s.dims[i + 1] : 1);
        }
    }
    return s;
}

CRT_HOST_DEVICE static inline size_t crt_bcast_offset(size_t out_idx, CrtShapeArr out_s, CrtShapeArr in_s) {
    if (in_s.ndim == 0) return 0;
    int off = out_s.ndim - in_s.ndim;
    size_t rem = out_idx;
    size_t flat = 0;
    for (int d = out_s.ndim - 1; d >= 0; --d) {
        int dim_sz = out_s.dims[d] > 0 ? out_s.dims[d] : 1;
        int coord = (int)(rem % (size_t)dim_sz);
        rem /= (size_t)dim_sz;
        int in_d = d - off;
        if (in_d >= 0) {
            int in_coord = (in_s.dims[in_d] == 1) ? 0 : coord;
            flat += (size_t)in_coord * (size_t)in_s.strides[in_d];
        }
    }
    return flat;
}

struct CrtStaticEntry {
    void* dev_ptr = nullptr;
    size_t nbytes = 0;
    bool is_uma_alias = false;
    bool owns_uma_reg = false;
    uint32_t protected_refs = 0;
};

struct CrtUmaRange {
    void* host_ptr;
    void* dev_ptr;
    size_t nbytes;
    bool owned;
    bool registered_cuda;
};

struct CrtWorkspace {
    std::mutex mtx;
    int current_device = 0;
    void* scratch_ptrs[CUDA_RT_SCRATCH_SLOTS] = {nullptr};
    size_t scratch_caps[CUDA_RT_SCRATCH_SLOTS] = {0};
    std::vector<void*> arena_ptrs;
    std::vector<size_t> arena_caps;
    std::unordered_set<void*> resident_dev_ptrs;
    std::unordered_map<const void*, void*> persistent_state_dev;
    std::unordered_map<const void*, CrtStaticEntry> static_cache;
    std::vector<CrtUmaRange> uma_ranges;
    bool uma_checked = false;
    int is_integrated_uma = 0;
    bool uma_zero_copy = false;
    size_t uma_zero_copy_hits = 0;
    size_t uma_mapped_peak_bytes = 0;
    size_t h2d_transfers = 0;
    size_t d2h_transfers = 0;
    size_t h2d_bytes = 0;
    size_t d2h_bytes = 0;
    uint64_t pool_epoch = 0;
#if defined(__CUDACC__)
    cudaStream_t stream = nullptr;
    bool stream_ready = false;
#else
    std::unordered_set<void*> live_sim_ptrs;
    ~CrtWorkspace() {
        for (int i = 0; i < CUDA_RT_SCRATCH_SLOTS; ++i) {
            if (scratch_ptrs[i]) {
                free(scratch_ptrs[i]);
                scratch_ptrs[i] = nullptr;
            }
        }
        for (void* p : arena_ptrs) {
            if (p) free(p);
        }
        arena_ptrs.clear();
        for (auto& kv : static_cache) {
            if (!kv.second.is_uma_alias && kv.second.dev_ptr) free(kv.second.dev_ptr);
        }
        static_cache.clear();
        for (auto& kv : persistent_state_dev) {
            if (kv.second) free(kv.second);
        }
        persistent_state_dev.clear();
        for (auto& r : uma_ranges) {
            if (r.owned && r.host_ptr) free(r.host_ptr);
        }
        uma_ranges.clear();
        live_sim_ptrs.clear();
    }
#endif
};

CrtWorkspace& crt_workspace();
extern const int32_t* g_crt_active_dev_seq_cursor;
int crt_dispatch_graph_steps(std::vector<Tensor>& dev_slots, const GraphExecStep* steps, int num_steps);

void* crt_raw_device_alloc(size_t nbytes);
void crt_raw_device_free(void* dev_ptr);
int crt_raw_h2d(void* dst_dev, const void* src_host, size_t nbytes);
int crt_raw_d2h(void* dst_host, const void* src_dev, size_t nbytes);
void* crt_acquire_scratch(int slot, size_t nbytes);
void* crt_acquire_arena_slot(size_t arena_idx, size_t nbytes);
void* crt_resolve_uma_dev_ptr(CrtWorkspace& ws, const void* host_ptr, size_t nbytes, bool count_hit = true);
int crt_uma_register_locked(CrtWorkspace& ws, const void* host_ptr, size_t nbytes);
int crt_uma_register_readonly_locked(CrtWorkspace& ws, const void* host_ptr, size_t nbytes);
void crt_uma_unregister_locked(CrtWorkspace& ws, const void* host_ptr);
void crt_uma_free_locked(CrtWorkspace& ws, void* host_ptr);
int crt_pin_static_tensor_locked(CrtWorkspace& ws, const void* host_ptr, size_t nbytes, bool add_protected_ref);
void crt_unpin_static_tensor_locked(CrtWorkspace& ws, const void* host_ptr, bool release_protected_ref);
const void* crt_upload_input(int slot, const Tensor* t);
void* crt_prepare_output(int slot, Tensor* t);
void crt_download_output(Tensor* t, const void* dev_ptr);

int crt_try_orin_tc_matmul(
    CrtWorkspace& ws,
    const Tensor* A, const void* da,
    const Tensor* B, const void* db,
    Tensor* Y, void* dy,
    int M, int K, int N, int batch_count,
    const CrtShapeArr& sa, const CrtShapeArr& sb, const CrtShapeArr& sy, int bcast_batch
);

int crt_try_orin_tiled_nbits(
    CrtWorkspace& ws,
    const Tensor* A, const void* da,
    const uint8_t* dq,
    const Tensor* scales, const void* ds,
    const void* dzp, int dt_zp, int has_zp, size_t zp_size,
    const void* db, int dt_b, int has_bias,
    Tensor* Y, void* dy,
    size_t M, int K, int N, int block_size, int bits
);

static inline int crt_is_q4k_superblock(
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

extern "C" {
void matmul_nbits_q4k_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
);
void matmul_nbits_q4k_int8_forward(
    const Tensor* A, const Tensor* B_quant, const Tensor* scales,
    const Tensor* bias, Tensor* Y, int K, int N
);
void llm_sample_logits_masked_forward(
    const Tensor* logits, const Tensor* history_ids, const Tensor* rng_uniform,
    const uint32_t* allowed_bitmask, int bitmask_words, Tensor* next_tokens,
    int top_k, float temperature, float top_p, float min_p,
    float repetition_penalty, float presence_penalty, float frequency_penalty
);
}


static const int8_t CRT_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static inline int crt_is_q3k_superblock(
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

static inline int crt_is_iq4nl_block(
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

extern "C" {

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
int otplan_export_kv_prefix(const void* handle, int num_tokens, void* out_buf, size_t buf_cap);
int otplan_import_kv_prefix(void* handle, int num_tokens, const void* in_buf, size_t buf_size);
const char* orinflow_version_string(void);
int orinflow_abi_version(void);
void* otplan_clone_workspace(const void* base_handle);
int otplan_hibernate(void* handle);
int otplan_wake(void* handle, int prefetch_weights);
int otplan_is_hibernated(const void* handle);
size_t otplan_footprint_bytes(const void* handle);
size_t otplan_active_resident_bytes(const void* handle);
size_t otplan_recurrent_state_bytes(const void* handle);
int otplan_export_recurrent_state(const void* handle, void* out_buf, size_t buf_cap);
int otplan_import_recurrent_state(void* handle, const void* in_buf, size_t buf_size);
int otplan_export_kv_range(const void* handle, int start_token, int num_tokens, void* out_buf, size_t buf_cap);
int otplan_import_kv_range(void* handle, int dst_start_token, int num_tokens, int new_total_seq, const void* in_buf, size_t buf_size);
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

int cuda_backend_is_available(void);
int cuda_backend_is_simulated(void);
int cuda_backend_device_count(void);
int cuda_backend_set_device(int device_id);
int cuda_backend_get_device(void);
void cuda_backend_synchronize(void);
void cuda_backend_reset_pool(void);
int cuda_pin_static_tensor(const void* host_ptr, size_t nbytes);
void cuda_unpin_static_tensor(const void* host_ptr);
void cuda_clear_static_cache(void);
size_t cuda_backend_cached_weight_count(void);
size_t cuda_backend_cached_weight_bytes(void);
size_t cuda_backend_h2d_transfers(void);
size_t cuda_backend_d2h_transfers(void);
size_t cuda_backend_h2d_bytes(void);
size_t cuda_backend_d2h_bytes(void);
void cuda_backend_reset_stats(void);

int cuda_backend_is_integrated_uma(void);
void cuda_backend_set_uma_zero_copy(int enable);
int cuda_backend_get_uma_zero_copy(void);
size_t cuda_backend_uma_zero_copy_hits(void);
void* cuda_uma_alloc(size_t nbytes);
void cuda_uma_free(void* host_ptr);
int cuda_uma_register_host(const void* host_ptr, size_t nbytes);
int cuda_uma_register_readonly_host(const void* host_ptr, size_t nbytes);
void cuda_uma_unregister_host(const void* host_ptr);
void crt_gated_deltanet_scalar_seq_forward(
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
void cuda_gdn_wy_reset_stats(void);
void cuda_gdn_wy_get_stats(uint64_t* out_counters10, int* out_last_params2);
void cuda_gdn_wy_set_default_policy(int default_tc_mode, int default_chunk_size, int min_wy_seq_len);
void cuda_nsa_reset_stats(void);
void cuda_nsa_get_stats(uint64_t* out_counters12, int* out_last_params4);
void cuda_nsa_set_default_policy(int default_tc_mode, int default_block_size, int default_top_k, int default_window_tokens);
void crt_nsa_query_policy(int* out_tc, int* out_bs, int* out_topk, int* out_win);
void crt_nsa_record_paged_external(
    int eff_tc, int bk, int eff_top_k, int eff_win,
    uint64_t cand_blks, uint64_t sel_blks, uint64_t mma_tiles,
    uint64_t actual_bytes, uint64_t dense_bytes
);
void cuda_nsa_int4_reset_stats(void);
void cuda_nsa_int4_get_stats(uint64_t* out_counters8, int* out_last_params4);
void cuda_vision_tc_reset_stats(void);
void cuda_vision_tc_set_default_policy(int default_tc_mode, int enable_patch_tc);
void cuda_vision_tc_get_stats(uint64_t* out_counters12, int* out_last_params4);
void otplan_uma_reset_peak(void);
void otplan_uma_sample_watermark(uint64_t* out_u64_16, int* out_i32_10);
void otplan_profiler_set_enabled(int enable);
int otplan_profiler_is_enabled(void);
void otplan_profiler_reset(void);
int otplan_profiler_get_op_stats(uint64_t* out_calls, uint64_t* out_total_ns, uint64_t* out_max_ns, int max_opcodes);
const char* otplan_opcode_name(int opcode);

}

void crt_prof_note_dev_alloc(void* ptr, size_t nbytes);
void crt_prof_note_dev_free(void* ptr);
void crt_prof_track_cuda_session(const void* handle);
void crt_prof_untrack_cuda_session(const void* handle);
void crt_prof_refresh_cuda_session_peak(void);
int crt_profiler_is_enabled(void);
uint64_t crt_prof_now_ns(void);
void crt_prof_record_op(int opcode, uint64_t dur_ns);

int crt_p23_resolve_tc_mode(int req_tc, int weight_dt);
int crt_p23_patch_tc_enabled(int weight_dt);
void crt_p23_record_patch_tc_telemetry(int eff_tc, uint64_t mma_tiles, uint64_t act_w_bytes, uint64_t fp32_w_bytes);
void crt_p23_patch_gemm_host_tc(
    const float* patches_mk, const void* dw, int dt_w, int w_is_nk,
    int M, int K, int D, int eff_tc, float* out_md
);

#endif
