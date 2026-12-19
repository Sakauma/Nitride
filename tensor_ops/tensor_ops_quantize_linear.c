#include "tensor_ops_internal.h"

static DataType quantize_linear_division_dtype(const Tensor* Scale, int precision) {
    if (precision == 11) return DTYPE_FLOAT64;
    if (precision == 10) return DTYPE_FLOAT16;
    if (precision == 16) return DTYPE_BFLOAT16;
    if (precision == 1) return DTYPE_FLOAT32;
    return Scale->dtype;
}

static float quantize_linear_materialize_float_value(float value, DataType division_dtype) {
    if (division_dtype == DTYPE_FLOAT16) {
        return float16_to_float(float_to_float16(value));
    }
    if (division_dtype == DTYPE_BFLOAT16) {
        return bfloat16_to_float(float_to_bfloat16(value));
    }
    return value;
}

static uint8_t quantize_float_to_fp8_e4m3(float f, int saturate) {
    uint32_t bits = float_to_bits(f);
    uint32_t sign = (bits & 0x80000000) >> 24;
    int32_t exp = (int32_t)((bits & 0x7F800000) >> 23);
    uint32_t mant = bits & 0x007FFFFF;

    if (exp == 255 && mant != 0) return (uint8_t)(0x7F | sign);
    if (exp == 255) return (uint8_t)((saturate ? 0x7E : 0x7F) | sign);
    if (exp == 0) return (uint8_t)sign;

    exp = exp - 127 + 7;
    if (exp < 1) {

        uint32_t subnormal = (uint32_t)rint(fabs((double)f) * 512.0);
        return (uint8_t)(sign | subnormal);
    }

    uint32_t mant_3 = mant >> 20;
    uint32_t rem = mant & 0xFFFFF;
    if (rem > 0x80000 || (rem == 0x80000 && (mant_3 & 1))) {
        mant_3 += 1;
        if (mant_3 > 7) {
            mant_3 = 0;
            exp += 1;
        }
    }

    if (exp > 15 || (exp == 15 && mant_3 == 7)) {
        return (uint8_t)((saturate ? 0x7E : 0x7F) | sign);
    }
    return (uint8_t)(sign | ((uint32_t)exp << 3) | mant_3);
}

static uint8_t quantize_float_to_fp8_e5m2(float f, int saturate) {
    uint32_t bits = float_to_bits(f);
    uint32_t sign = (bits & 0x80000000) >> 24;
    int32_t exp = (int32_t)((bits & 0x7F800000) >> 23);
    uint32_t mant = bits & 0x007FFFFF;

    if (exp == 255 && mant != 0) return (uint8_t)(sign | 0x7D);
    if (exp == 255) return (uint8_t)(sign | (saturate ? 0x7B : 0x7C));
    if (exp == 0) return (uint8_t)sign;

    exp = exp - 127 + 15;
    if (exp < 1) {

        uint32_t subnormal = (uint32_t)rint(fabs((double)f) * 65536.0);
        return (uint8_t)(sign | subnormal);
    }

    uint32_t mant_2 = mant >> 21;
    uint32_t rem = mant & 0x1FFFFF;
    if (rem > 0x100000 || (rem == 0x100000 && (mant_2 & 1))) {
        mant_2 += 1;
        if (mant_2 > 3) {
            mant_2 = 0;
            exp += 1;
        }
    }
    if (exp >= 31) return (uint8_t)(sign | (saturate ? 0x7B : 0x7C));
    return (uint8_t)(sign | ((uint32_t)exp << 2) | mant_2);
}

static void set_quantize_linear_integer_value(Tensor* Y, size_t index, double value) {
    if (isnan(value)) {

        set_tensor_value_from_float(Y, index, value);
        return;
    }

    if (Y->dtype == DTYPE_INT64) {
        if (value >= 0x1p63) {
            ((int64_t*)Y->data)[index] = INT64_MAX;
        } else if (value <= -0x1p63) {
            ((int64_t*)Y->data)[index] = INT64_MIN;
        } else {
            ((int64_t*)Y->data)[index] = (int64_t)value;
        }
        return;
    }
    if (Y->dtype == DTYPE_UINT64) {
        if (value >= 0x1p64) {
            ((uint64_t*)Y->data)[index] = UINT64_MAX;
        } else if (value <= 0.0) {
            ((uint64_t*)Y->data)[index] = 0;
        } else {
            ((uint64_t*)Y->data)[index] = (uint64_t)value;
        }
        return;
    }

    double lower = 0.0;
    double upper = 0.0;
    switch (Y->dtype) {
        case DTYPE_INT2:   lower = -2.0;          upper = 1.0;          break;
        case DTYPE_UINT2:  lower = 0.0;           upper = 3.0;          break;
        case DTYPE_INT4:   lower = -8.0;          upper = 7.0;          break;
        case DTYPE_UINT4:  lower = 0.0;           upper = 15.0;         break;
        case DTYPE_INT8:   lower = -128.0;        upper = 127.0;        break;
        case DTYPE_UINT8:  lower = 0.0;           upper = 255.0;        break;
        case DTYPE_INT16:  lower = -32768.0;      upper = 32767.0;      break;
        case DTYPE_UINT16: lower = 0.0;           upper = 65535.0;      break;
        case DTYPE_INT32:  lower = -2147483648.0; upper = 2147483647.0; break;
        case DTYPE_UINT32: lower = 0.0;           upper = 4294967295.0; break;
        default:
            set_tensor_value_from_float(Y, index, value);
            return;
    }

    if (value < lower) value = lower;
    if (value > upper) value = upper;
    set_tensor_value_from_int(Y, index, (int64_t)value);
}

static void set_quantize_linear_value(Tensor* Y, size_t index, double value, int saturate) {
    if (Y->dtype == DTYPE_FLOAT8_E4M3) {
        ((uint8_t*)Y->data)[index] = quantize_float_to_fp8_e4m3((float)value, saturate);
    } else if (Y->dtype == DTYPE_FLOAT8_E5M2) {
        ((uint8_t*)Y->data)[index] = quantize_float_to_fp8_e5m2((float)value, saturate);
    } else if (Y->dtype == DTYPE_FLOAT8_E4M3FNUZ) {
        ((uint8_t*)Y->data)[index] = float_to_fp8_e4m3fnuz_saturate((float)value, saturate);
    } else if (Y->dtype == DTYPE_FLOAT8_E5M2FNUZ) {
        ((uint8_t*)Y->data)[index] = float_to_fp8_e5m2fnuz_saturate((float)value, saturate);
    } else if (Y->dtype == DTYPE_FLOAT4_E2M1) {
        ((uint8_t*)Y->data)[index] = float_to_fp4_e2m1((float)value);
    } else if (Y->dtype == DTYPE_FLOAT8_E8M0) {
        ((uint8_t*)Y->data)[index] = float_to_fp8_e8m0((float)value);
    } else if (is_integer_dtype(Y->dtype)) {
        set_quantize_linear_integer_value(Y, index, value);
    } else {
        set_tensor_value_from_float(Y, index, value);
    }
}

static int quantize_linear_output_is_float_dtype(DataType dtype) {
    return dtype == DTYPE_FLOAT8_E4M3 ||
           dtype == DTYPE_FLOAT8_E5M2 ||
           dtype == DTYPE_FLOAT8_E4M3FNUZ ||
           dtype == DTYPE_FLOAT8_E5M2FNUZ ||
           dtype == DTYPE_FLOAT4_E2M1 ||
           dtype == DTYPE_FLOAT8_E8M0;
}

static void quantize_linear_forward_impl(const Tensor* X, const Tensor* Scale, const Tensor* ZeroPoint, Tensor* Y, int precision, int saturate) {
    if (!X || !Scale || !ZeroPoint || !Y) return;

    size_t loop_size = Y->size;
    DataType division_dtype = quantize_linear_division_dtype(Scale, precision);
    int use_double_precision = division_dtype == DTYPE_FLOAT64;
    int output_is_float_dtype = quantize_linear_output_is_float_dtype(Y->dtype);
    int preserve_signed_zero = Y->dtype == DTYPE_FLOAT8_E4M3 || Y->dtype == DTYPE_FLOAT8_E5M2;

    #pragma omp parallel for
    for (size_t i = 0; i < loop_size; i++) {
        double zp_val = get_value_as_double(ZeroPoint, i);

        double res = zp_val;
        if (use_double_precision) {
            double x_val = get_value_as_double(X, i);
            double s_val = get_value_as_double(Scale, i);
            if (s_val != 0.0) {
                double quotient = x_val / s_val;

                double scaled = (preserve_signed_zero && zp_val == 0.0)
                    ? quotient : quotient + zp_val;
                res = output_is_float_dtype ? scaled : rint(quotient) + zp_val;
            }
        } else {
            float x_val = get_value_as_float(X, i);
            float s_val = get_value_as_float(Scale, i);
            float zp_float = (float)zp_val;
            x_val = quantize_linear_materialize_float_value(x_val, division_dtype);
            s_val = quantize_linear_materialize_float_value(s_val, division_dtype);
            if (s_val != 0.0f) {
                float quotient = quantize_linear_materialize_float_value(x_val / s_val, division_dtype);
                float scaled = (preserve_signed_zero && zp_float == 0.0f)
                    ? quotient : quotient + zp_float;
                res = output_is_float_dtype ? (double)scaled : (double)rintf(quotient) + zp_val;
            }
        }
        set_quantize_linear_value(Y, i, res, saturate);
    }
}

void quantize_linear_forward(const Tensor* X, const Tensor* Scale, const Tensor* ZeroPoint, Tensor* Y) {
    quantize_linear_forward_impl(X, Scale, ZeroPoint, Y, 0, 1);
}

void quantize_linear_forward_precision(const Tensor* X, const Tensor* Scale, const Tensor* ZeroPoint, Tensor* Y, int precision) {
    quantize_linear_forward_impl(X, Scale, ZeroPoint, Y, precision, 1);
}

void quantize_linear_forward_precision_saturate(const Tensor* X, const Tensor* Scale, const Tensor* ZeroPoint, Tensor* Y, int precision, int saturate) {
    quantize_linear_forward_impl(X, Scale, ZeroPoint, Y, precision, saturate);
}

void dequantize_linear_forward(const Tensor* X, const Tensor* Scale, const Tensor* ZeroPoint, Tensor* Y) {
    if (!X || !Scale || !ZeroPoint || !Y) return;

    size_t loop_size = Y->size;

    #pragma omp parallel for
    for (size_t i = 0; i < loop_size; i++) {

        double x_val = get_value_as_double(X, i);
        double s_val = get_value_as_double(Scale, i);
        double zp_val = get_value_as_double(ZeroPoint, i);

        double res = (x_val - zp_val) * s_val;

        set_tensor_value_from_float(Y, i, res);
    }
}
