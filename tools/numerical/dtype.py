import numpy as np


def get_dtype_limits(dtype):
    if dtype == "float16":
        return -65504.0, 65504.0, False
    if dtype == "bfloat16":
        return -3.38e38, 3.38e38, False
    if dtype == "float8_e4m3":
        return -448.0, 448.0, True
    if dtype == "float8_e4m3fnuz":
        return -240.0, 240.0, True
    if dtype == "float8_e5m2":
        return -57344.0, 57344.0, False
    if dtype == "float8_e5m2fnuz":
        return -57344.0, 57344.0, True
    if dtype == "float4_e2m1":
        return -6.0, 6.0, True
    if dtype == "float8_e8m0":
        return float(np.ldexp(np.float32(1.0), -127)), float(np.ldexp(np.float32(1.0), 127)), True
    if dtype == "int8":
        return -128, 127, True
    if dtype == "int4":
        return -8, 7, True
    if dtype == "uint4":
        return 0, 15, True
    if dtype == "int2":
        return -2, 1, True
    if dtype == "uint2":
        return 0, 3, True
    if dtype == "int32":
        return -2147483648, 2147483647, False

    return -float('inf'), float('inf'), False

def float32_to_bfloat16_bits(arr_f32):
    u32 = arr_f32.astype(np.float32).view(np.uint32)
    lsb = (u32 >> 16) & 1
    guard = (u32 >> 15) & 1
    sticky = (u32 & 0x7FFF) != 0
    round_up = guard & (sticky | lsb)
    u32_rounded = u32 + (round_up.astype(np.uint32) << 16)
    is_nan = np.isnan(arr_f32)
    final_u32 = np.where(is_nan, u32, u32_rounded)

    return (final_u32 >> 16).astype(np.uint16)

def bfloat16_bits_to_float32(arr_u16):
    arr_u32 = arr_u16.astype(np.uint32) << 16
    return arr_u32.view(np.float32)

def from_float32(data, dtype):
    arr = np.asarray(data, dtype=np.float32)
    if dtype == "float8_e4m3":
        return vec_encode_e4m3(arr).astype(np.uint8)
    if dtype == "float8_e5m2":
        return vec_encode_e5m2(arr).astype(np.uint8)
    if dtype == "float8_e4m3fnuz":
        return vec_encode_e4m3fnuz(arr).astype(np.uint8)
    if dtype == "float8_e5m2fnuz":
        return vec_encode_e5m2fnuz(arr).astype(np.uint8)
    if dtype == "float4_e2m1":
        return vec_encode_float4_e2m1(arr).astype(np.uint8)
    if dtype == "float8_e8m0":
        return vec_encode_float8_e8m0(arr).astype(np.uint8)
    if dtype == "bfloat16":
        return float32_to_bfloat16_bits(arr)
    if dtype == "float16":
        with np.errstate(over="ignore", invalid="ignore"):
            return arr.astype(np.float16)
    if dtype == "int4":
        return np.clip(np.rint(arr), -8, 7).astype(np.int8)
    if dtype == "uint4":
        return np.clip(np.rint(arr), 0, 15).astype(np.uint8)
    if dtype == "int2":
        return np.clip(np.rint(arr), -2, 1).astype(np.int8)
    if dtype == "uint2":
        return np.clip(np.rint(arr), 0, 3).astype(np.uint8)
    if dtype == "float64":
        return arr.astype(np.float64)
    if dtype == "float32":
        return arr.astype(np.float32)
    return arr.astype(np.float32)

def quantize_to_dtype_float32(data, dtype):
    if dtype in {"float8_e4m3", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz", "float4_e2m1", "float8_e8m0", "float16", "bfloat16", "int4", "uint4", "int2", "uint2"}:
        return to_float32(from_float32(data, dtype), dtype)
    return np.asarray(data)

def decode_float8_e4m3(val_uint8):
    val_uint8 = int(val_uint8)
    s = (val_uint8 & 0x80) >> 7
    e = (val_uint8 & 0x78) >> 3
    m = (val_uint8 & 0x07)
    sign = -1.0 if s else 1.0
    if e == 0:
        return sign * (m / 8.0) * (2.0 ** -6) if m != 0 else np.copysign(np.float32(0.0), sign)
    elif e == 0xF and m == 0x7:
        return np.nan
    return sign * (1.0 + m / 8.0) * (2.0 ** (e - 7))

def decode_float8_e5m2(val_uint8):
    val_uint8 = int(val_uint8)
    s = (val_uint8 & 0x80) >> 7
    e = (val_uint8 & 0x7C) >> 2
    m = (val_uint8 & 0x03)
    sign = -1.0 if s else 1.0
    if e == 0:
        return sign * (m / 4.0) * (2.0 ** -14) if m != 0 else np.copysign(np.float32(0.0), sign)
    elif e == 0x1F:
        return (sign * np.inf) if m == 0 else np.nan
    return sign * (1.0 + m / 4.0) * (2.0 ** (e - 15))

def decode_float8_e4m3fnuz(val_uint8):
    val_uint8 = int(val_uint8)
    if val_uint8 == 0x80:
        return np.nan
    s = (val_uint8 & 0x80) >> 7
    e = (val_uint8 & 0x78) >> 3
    m = val_uint8 & 0x07
    sign = -1.0 if s else 1.0
    if e == 0:
        return sign * (m / 8.0) * (2.0 ** -7) if m != 0 else np.float32(0.0)
    return sign * (1.0 + m / 8.0) * (2.0 ** (e - 8))

def decode_float8_e5m2fnuz(val_uint8):
    val_uint8 = int(val_uint8)
    if val_uint8 == 0x80:
        return np.nan
    s = (val_uint8 & 0x80) >> 7
    e = (val_uint8 & 0x7C) >> 2
    m = val_uint8 & 0x03
    sign = -1.0 if s else 1.0
    if e == 0:
        return sign * (m / 4.0) * (2.0 ** -15) if m != 0 else np.float32(0.0)
    return sign * (1.0 + m / 4.0) * (2.0 ** (e - 16))

_FLOAT4_E2M1_TABLE = np.asarray(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

def decode_float4_e2m1(val_uint8):
    return _FLOAT4_E2M1_TABLE[int(val_uint8) & 0x0F]

def encode_float4_e2m1(value):
    value = np.asarray(value, dtype=np.float32).item()
    if np.isnan(value):
        return np.uint8(0x08)
    if np.isposinf(value):
        return np.uint8(0x07)
    if np.isneginf(value):
        return np.uint8(0x0F)
    sign_group = 8 if np.signbit(value) else 0
    best_code = sign_group
    best_diff = np.inf
    for offset in range(8):
        code = sign_group + offset
        diff = abs(float(value) - float(_FLOAT4_E2M1_TABLE[code]))
        if diff < best_diff or (diff == best_diff and (code & 1) == 0):
            best_diff = diff
            best_code = code
    return np.uint8(best_code)

def decode_float8_e8m0(val_uint8):
    val_uint8 = int(val_uint8)
    if val_uint8 == 0xFF:
        return np.nan
    return np.ldexp(np.float32(1.0), val_uint8 - 127)

def encode_float8_e8m0(value):
    value = np.asarray(value, dtype=np.float32).item()
    if not np.isfinite(value) or value <= 0.0:
        return np.uint8(0xFF)
    exp_code = int(np.rint(np.log2(value))) + 127
    return np.uint8(np.clip(exp_code, 0, 254))

def encode_float8_e4m3(value):
    bits = np.asarray(value, dtype=np.float32).view(np.uint32).item()
    sign = (bits & 0x80000000) >> 24
    exp = (bits & 0x7F800000) >> 23
    mant = bits & 0x007FFFFF

    if exp == 255 and mant != 0:
        return np.uint8(0x7F | sign)
    if exp == 0:
        return np.uint8(sign)

    exp = int(exp) - 127 + 7
    if exp < 1:
        return np.uint8(sign)
    if exp > 15:
        return np.uint8(0x7E | sign)

    mant_3 = (mant >> 20) & 0x7
    guard = (mant >> 19) & 1
    sticky = (mant & 0x7FFFF) != 0
    lsb = mant_3 & 1
    if guard and (sticky or lsb):
        mant_3 += 1
        if mant_3 > 7:
            mant_3 = 0
            exp += 1
    if exp > 15 or (exp == 15 and mant_3 == 7):
        return np.uint8(0x7E | sign)
    return np.uint8(sign | (exp << 3) | mant_3)

def encode_float8_e5m2(value):
    bits = np.asarray(value, dtype=np.float32).view(np.uint32).item()
    sign = (bits & 0x80000000) >> 24
    exp = (bits & 0x7F800000) >> 23
    mant = bits & 0x007FFFFF

    if exp == 255:
        return np.uint8(sign | 0x7C | (1 if mant else 0))
    if exp == 0:
        return np.uint8(sign)

    exp = int(exp) - 127 + 15
    if exp < 1:
        return np.uint8(sign)
    if exp >= 31:
        return np.uint8(sign | 0x7C)

    mant_2 = (mant >> 21) & 0x3
    guard = (mant >> 20) & 1
    sticky = (mant & 0xFFFFF) != 0
    lsb = mant_2 & 1
    if guard and (sticky or lsb):
        mant_2 += 1
        if mant_2 > 3:
            mant_2 = 0
            exp += 1
    if exp >= 31:
        return np.uint8(sign | 0x7C)
    return np.uint8(sign | (exp << 2) | mant_2)

def _encode_float8_fnuz(value, bias, mant_bits, max_exp):
    bits = np.asarray(value, dtype=np.float32).view(np.uint32).item()
    sign = (bits & 0x80000000) >> 24
    exp = (bits & 0x7F800000) >> 23
    mant = bits & 0x007FFFFF
    mant_mask = (1 << mant_bits) - 1
    max_code = (max_exp << mant_bits) | mant_mask

    if exp == 255 and mant != 0:
        return np.uint8(0x80)
    if exp == 255:
        return np.uint8(sign | max_code)
    if (bits & 0x7FFFFFFF) == 0:
        return np.uint8(0)

    abs_value = abs(float(np.asarray(value, dtype=np.float32)))
    target_exp = int(exp) - 127 + bias
    if target_exp < 1:
        sub_scale = float(1 << (bias + mant_bits - 1))
        q = int(np.rint(abs_value * sub_scale))
        if q == 0:
            return np.uint8(0)
        if q >= (1 << mant_bits):
            return np.uint8(sign | (1 << mant_bits))
        return np.uint8(sign | q)

    shift = 23 - mant_bits
    mant_q = (mant >> shift) & mant_mask
    guard = (mant >> (shift - 1)) & 1
    sticky = (mant & ((1 << (shift - 1)) - 1)) != 0
    lsb = mant_q & 1
    if guard and (sticky or lsb):
        mant_q += 1
        if mant_q > mant_mask:
            mant_q = 0
            target_exp += 1
    if target_exp > max_exp:
        return np.uint8(sign | max_code)
    return np.uint8(sign | (target_exp << mant_bits) | mant_q)

def encode_float8_e4m3fnuz(value):
    return _encode_float8_fnuz(value, bias=8, mant_bits=3, max_exp=15)

def encode_float8_e5m2fnuz(value):
    return _encode_float8_fnuz(value, bias=16, mant_bits=2, max_exp=31)

vec_decode_e4m3 = np.vectorize(decode_float8_e4m3, otypes=[np.float32])
vec_decode_e5m2 = np.vectorize(decode_float8_e5m2, otypes=[np.float32])
vec_decode_e4m3fnuz = np.vectorize(decode_float8_e4m3fnuz, otypes=[np.float32])
vec_decode_e5m2fnuz = np.vectorize(decode_float8_e5m2fnuz, otypes=[np.float32])
vec_decode_float4_e2m1 = np.vectorize(decode_float4_e2m1, otypes=[np.float32])
vec_decode_float8_e8m0 = np.vectorize(decode_float8_e8m0, otypes=[np.float32])
vec_encode_e4m3 = np.vectorize(encode_float8_e4m3, otypes=[np.uint8])
vec_encode_e5m2 = np.vectorize(encode_float8_e5m2, otypes=[np.uint8])
vec_encode_e4m3fnuz = np.vectorize(encode_float8_e4m3fnuz, otypes=[np.uint8])
vec_encode_e5m2fnuz = np.vectorize(encode_float8_e5m2fnuz, otypes=[np.uint8])
vec_encode_float4_e2m1 = np.vectorize(encode_float4_e2m1, otypes=[np.uint8])
vec_encode_float8_e8m0 = np.vectorize(encode_float8_e8m0, otypes=[np.uint8])

def to_float32(data, dtype):
    if dtype == "bfloat16":
        return bfloat16_bits_to_float32(data)

    if dtype == "float8_e4m3fnuz": return vec_decode_e4m3fnuz(data).astype(np.float32)
    if dtype == "float8_e5m2fnuz": return vec_decode_e5m2fnuz(data).astype(np.float32)
    if dtype == "float4_e2m1": return vec_decode_float4_e2m1(data).astype(np.float32)
    if dtype == "float8_e8m0": return vec_decode_float8_e8m0(data).astype(np.float32)
    if dtype == "float8_e4m3": return vec_decode_e4m3(data).astype(np.float32)
    if dtype == "float8_e5m2": return vec_decode_e5m2(data).astype(np.float32)

    if dtype == "float16": return data.astype(np.float32)

    return data.astype(np.float32)
