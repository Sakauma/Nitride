import numpy as np

import nn

from .data import generate_random_data
from .dtype import from_float32, to_float32
from .runner_params import slice_io_values


def prepare_input_samples(op_name, shapes, dtypes, init_args):
    inputs_np = []
    for s, d in zip(shapes, dtypes):
        if s is None: inputs_np.append(None)
        else: inputs_np.append(generate_random_data(s, d))

    if op_name == "clip":
        inputs_np[1] = from_float32(np.full(shapes[1], -1.0, dtype=np.float32), dtypes[1])
        inputs_np[2] = from_float32(np.full(shapes[2], 1.0, dtype=np.float32), dtypes[2])

    if op_name == "sqrt":
        inputs_np[0] = from_float32(np.abs(to_float32(inputs_np[0], dtypes[0])), dtypes[0])

    if op_name in {"equal", "greater", "less", "greater_or_equal", "less_or_equal"}:
        total = int(np.prod(shapes[0]))
        base = np.linspace(-3.0, 3.0, total, dtype=np.float32).reshape(shapes[0])
        offsets = (((np.arange(total, dtype=np.int32) % 5) - 2).astype(np.float32) * 0.25).reshape(shapes[1])
        inputs_np[0] = from_float32(base, dtypes[0])
        inputs_np[1] = from_float32(base + offsets, dtypes[1])

    if op_name == "isinf":
        total = int(np.prod(shapes[0]))
        values = np.linspace(-4.0, 4.0, total, dtype=np.float32).reshape(shapes[0])
        flat = values.reshape(-1)
        flat[0] = np.inf
        flat[1] = -np.inf
        flat[2] = 0.0
        inputs_np[0] = from_float32(values, dtypes[0])

    if op_name == "isnan":
        total = int(np.prod(shapes[0]))
        values = np.linspace(-4.0, 4.0, total, dtype=np.float32).reshape(shapes[0])
        flat = values.reshape(-1)
        flat[0] = np.nan
        if total > 1:
            flat[1] = np.inf
        if total > 2:
            flat[2] = -np.inf
        if total > 3:
            flat[3] = 0.0
        inputs_np[0] = from_float32(values, dtypes[0])

    if op_name == "identity":
        total = int(np.prod(shapes[0]))
        values = np.linspace(-3.0, 3.0, total, dtype=np.float32).reshape(shapes[0])
        inputs_np[0] = from_float32(values, dtypes[0])

    if op_name == "where":
        total = int(np.prod(shapes[0]))
        cond = ((np.arange(total).reshape(shapes[0]) % 3) != 1)
        x_values = np.linspace(-2.5, 2.5, total, dtype=np.float32).reshape(shapes[1])
        y_values = np.linspace(3.0, -3.0, total, dtype=np.float32).reshape(shapes[2])
        inputs_np[0] = cond.astype(np.bool_)
        inputs_np[1] = from_float32(x_values, dtypes[1])
        inputs_np[2] = from_float32(y_values, dtypes[2])

    if op_name in {"bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_not", "bit_shift"}:
        base_values = np.array(
            [
                0, 1, -1, 2,
                -2, 7, -8, 15,
                16, -31, 63, -64,
                127, -128, 255, -256,
            ],
            dtype=np.int32,
        ).reshape(shapes[0])
        inputs_np[0] = base_values
        if len(inputs_np) > 1:
            if op_name == "bit_shift":
                shifts = (np.arange(int(np.prod(shapes[1])), dtype=np.int32) % 5).reshape(shapes[1])
                inputs_np[1] = shifts
            else:
                rhs = np.array(
                    [
                        3, 5, -7, 9,
                        -11, 13, 17, -19,
                        23, -29, 31, -37,
                        41, -43, 47, -53,
                    ],
                    dtype=np.int32,
                ).reshape(shapes[1])
                inputs_np[1] = rhs

    if op_name == "gather":
        M, N = shapes[0]
        idx_shape = shapes[1]
        inputs_np[1] = np.random.randint(0, M, size=idx_shape).astype(np.int64)

    if op_name in ["quantize_linear", "dequantize_linear"]:
        if init_args.get("input_values") is not None:
            if dtypes[0] in {"bool", "int2", "uint2", "int4", "uint4", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"}:
                inputs_np[0] = np.asarray(init_args["input_values"], dtype=nn.DTYPE_TO_NUMPY[dtypes[0]]).reshape(shapes[0])
            else:
                input_values = np.asarray(init_args["input_values"], dtype=np.float32).reshape(shapes[0])
                inputs_np[0] = from_float32(input_values, dtypes[0])
        if inputs_np[1] is not None:
            if init_args.get("scale_values") is not None:
                scale_values = np.asarray(init_args["scale_values"], dtype=np.float32).reshape(shapes[1])
                inputs_np[1] = from_float32(scale_values, dtypes[1])
            else:
                inputs_np[1] = np.abs(inputs_np[1]) + 1e-4
        if init_args.get("omit_zero_point") and len(inputs_np) > 2:
            zp_dtype = nn.DTYPE_TO_NUMPY[dtypes[2]]
            inputs_np[2] = np.zeros(shapes[2], dtype=zp_dtype)
        elif len(inputs_np) > 2 and inputs_np[2] is not None:
            if init_args.get("zero_point_values") is not None:
                if dtypes[2] in {"float4_e2m1", "float8_e8m0"}:
                    zp_values = np.asarray(init_args["zero_point_values"], dtype=np.float32).reshape(shapes[2])
                    inputs_np[2] = from_float32(zp_values, dtypes[2])
                else:
                    zp_dtype = nn.DTYPE_TO_NUMPY[dtypes[2]]
                    inputs_np[2] = np.asarray(init_args["zero_point_values"], dtype=zp_dtype).reshape(shapes[2])
            else:
                inputs_np[2] = np.round(inputs_np[2])
                if op_name == "quantize_linear":
                    if dtypes[2] == "uint2":
                        inputs_np[2] = np.clip(inputs_np[2], 0, 3)
                    elif dtypes[2] == "int2":
                        inputs_np[2] = np.clip(inputs_np[2], -2, 1)
                    elif dtypes[2] == "uint4":
                        inputs_np[2] = np.clip(inputs_np[2], 0, 15)
                    elif dtypes[2] == "int4":
                        inputs_np[2] = np.clip(inputs_np[2], -8, 7)
                    elif dtypes[2] == "uint8":
                        inputs_np[2] = np.clip(inputs_np[2], 0, 255)
                    else:
                        inputs_np[2] = np.clip(inputs_np[2], -128, 127)
    if op_name == "scatternd":
        M, N = shapes[0]
        I, K = shapes[1]
        assert K == 2
        rng = np.random.default_rng(0)
        flat = rng.choice(M * N, size=I, replace=False)
        rows = flat // N
        cols = flat % N
        inputs_np[1] = np.stack([rows, cols], axis=1).astype(np.int64)

    if op_name == "tensor_scatter":
        cache_values = np.linspace(-2.0, 2.0, int(np.prod(shapes[0])), dtype=np.float32).reshape(shapes[0])
        update_values = np.linspace(3.0, -3.0, int(np.prod(shapes[1])), dtype=np.float32).reshape(shapes[1])
        inputs_np[0] = from_float32(cache_values, dtypes[0])
        inputs_np[1] = from_float32(update_values, dtypes[1])
        inputs_np[2] = np.asarray(init_args.get("write_indices_value", [0] * shapes[0][0]), dtype=np.int64)

    if op_name == "gather_elements":
        M, N = shapes[0]
        inputs_np[1] = np.random.randint(0, N, size=(M, N)).astype(np.int64)

    if op_name == "gathernd":
        M, N = shapes[0]
        I, K = shapes[1]
        assert K == 2
        rows = np.random.randint(0, M, size=I, dtype=np.int64)
        cols = np.random.randint(0, N, size=I, dtype=np.int64)
        inputs_np[1] = np.stack([rows, cols], axis=1).astype(np.int64)
    if op_name == "reduce_prod":
        inputs_np[0] = from_float32(np.clip(to_float32(inputs_np[0], dtypes[0]), -1.1, 1.1), dtypes[0])

    if op_name == "cumprod":
        total = int(np.prod(shapes[0]))
        values = np.linspace(0.75, 1.25, total, dtype=np.float32).reshape(shapes[0])
        inputs_np[0] = from_float32(values, dtypes[0])

    if op_name in {"reduce_l1", "reduce_l2", "reduce_log_sum", "reduce_log_sum_exp", "reduce_sum_square"}:
        total = int(np.prod(shapes[0]))
        values = np.linspace(-1.0, 1.0, total, dtype=np.float32).reshape(shapes[0])
        if op_name == "reduce_log_sum":
            values = np.abs(values) + 0.25
        inputs_np[0] = from_float32(values, dtypes[0])

    if op_name == "nonzero":
        x = to_float32(inputs_np[0], dtypes[0]).astype(np.float32)
        mask = np.random.rand(*x.shape) < 0.35
        x[mask] = 0.0
        x[~mask] = np.where(np.abs(x[~mask]) < 1e-3, 1.0, x[~mask])
        inputs_np[0] = from_float32(x, dtypes[0])

    if op_name == "argmin" or op_name == "argmax":
        M, N = shapes[0]
        row_offsets = np.arange(M, dtype=np.float32).reshape(M, 1) * 0.5
        col_values = np.arange(N, dtype=np.float32).reshape(1, N) - (N // 2)
        inputs_np[0] = from_float32(row_offsets + col_values, dtypes[0])

    if op_name == "resize":
        target_sizes = init_args.get("sizes_value", list(shapes[0]))
        inputs_np[1] = np.array([], dtype=np.float32)
        inputs_np[2] = np.array([], dtype=np.float32)
        inputs_np[3] = np.array(target_sizes, dtype=np.int64)

    if op_name == "affine_grid":
        size_value = list(map(int, init_args.get("size_value", [2, 1, 3, 4])))
        inputs_np[1] = np.array(size_value, dtype=np.int64)
        if len(size_value) == 4:
            theta_values = np.array(
                [
                    [[1.0, 0.0, 0.1], [0.0, 1.0, -0.2]],
                    [[0.8, 0.1, 0.0], [-0.1, 0.9, 0.2]],
                ],
                dtype=np.float32,
            )
        elif len(size_value) == 5:
            theta_values = np.array(
                [
                    [[1.0, 0.0, 0.0, 0.1], [0.0, 1.0, 0.0, -0.2], [0.0, 0.0, 1.0, 0.3]],
                    [[0.8, 0.1, 0.0, 0.0], [-0.1, 0.9, 0.1, 0.2], [0.0, 0.2, 0.7, -0.1]],
                ],
                dtype=np.float32,
            )
        else:
            raise ValueError(f"AffineGrid size_value must have rank 4 or 5, got {size_value}")
        inputs_np[0] = from_float32(theta_values[: size_value[0]], dtypes[0])

    if op_name == "grid_sample":
        x_values = np.linspace(-1.5, 1.5, int(np.prod(shapes[0])), dtype=np.float32).reshape(shapes[0])
        variant = init_args.get("grid_variant", "linear_reflection")
        if variant == "nearest_border":
            grid_values = np.array(
                [
                    [
                        [[-1.40, -1.30], [-0.60, -0.50], [-0.20, 0.00], [1.30, 1.20]],
                        [[0.20, 0.50], [0.60, 1.40], [-1.00, 1.00], [1.00, -1.00]],
                        [[-0.35, 0.25], [0.45, -0.75], [1.15, 0.15], [-1.15, 0.85]],
                    ]
                ],
                dtype=np.float32,
            )
        elif variant == "cubic_zeros":
            grid_values = np.array(
                [
                    [
                        [[-1.25, -1.15], [-0.75, -0.35], [-0.10, 0.20], [1.20, -0.65]],
                        [[-0.55, 0.55], [0.35, -0.15], [0.80, 0.75], [1.35, 1.15]],
                        [[-1.10, 1.05], [-0.25, 0.95], [0.55, 0.35], [1.05, -1.05]],
                    ]
                ],
                dtype=np.float32,
            )
        else:
            grid_values = np.array(
                [
                    [
                        [[-1.15, -0.85], [-0.35, -0.40], [0.25, -0.10], [1.15, 0.05]],
                        [[-0.95, 0.45], [-0.25, 0.15], [0.50, 0.35], [1.05, 0.70]],
                        [[-1.20, 1.10], [-0.45, 0.95], [0.35, 0.80], [1.25, 1.15]],
                    ]
                ],
                dtype=np.float32,
            )
        inputs_np[0] = from_float32(x_values, dtypes[0])
        inputs_np[1] = from_float32(grid_values, dtypes[1])

    if op_name == "lrn":
        values = np.linspace(-1.2, 1.3, int(np.prod(shapes[0])), dtype=np.float32).reshape(shapes[0])
        inputs_np[0] = from_float32(values, dtypes[0])

    if op_name in {"expand", "flatten", "reshape", "squeeze", "unsqueeze", "transpose", "pad", "center_crop_pad", "depth_to_space", "space_to_depth"}:
        total = int(np.prod(shapes[0]))
        values = np.linspace(-3.0, 3.0, total, dtype=np.float32).reshape(shapes[0])
        inputs_np[0] = from_float32(values, dtypes[0])

    if op_name in {"tril", "triu", "trilu"}:
        total = int(np.prod(shapes[0]))
        values = np.linspace(-3.5, 4.5, total, dtype=np.float32).reshape(shapes[0])
        inputs_np[0] = from_float32(values, dtypes[0])
        inputs_np[1] = np.asarray(init_args.get("k_value", -1), dtype=np.int64)

    if op_name == "range":
        inputs_np[0] = from_float32(np.asarray(init_args.get("start_value", -2.0), dtype=np.float32), dtypes[0])
        inputs_np[1] = from_float32(np.asarray(init_args.get("limit_value", 3.0), dtype=np.float32), dtypes[1])
        inputs_np[2] = from_float32(np.asarray(init_args.get("delta_value", 0.75), dtype=np.float32), dtypes[2])

    if op_name == "one_hot":
        indices = np.asarray([[0, 1, -1], [3, 4, -5]], dtype=np.int64).reshape(shapes[0])
        values = np.asarray(init_args.get("values_value", [-0.5, 2.0]), dtype=np.float32).reshape(shapes[2])
        inputs_np[0] = indices
        inputs_np[1] = np.asarray(init_args.get("depth_value", 4), dtype=np.int64)
        inputs_np[2] = from_float32(values, dtypes[2])

    if op_name == "reverse_sequence":
        total = int(np.prod(shapes[0]))
        values = np.linspace(-2.0, 2.0, total, dtype=np.float32).reshape(shapes[0])
        inputs_np[0] = from_float32(values, dtypes[0])
        inputs_np[1] = np.asarray(init_args.get("sequence_lens_value", [shapes[0][0]] * shapes[0][1]), dtype=np.int64)

    if op_name == "det":
        values = np.asarray(
            [
                [[2.0, -1.0, 0.5], [1.0, 3.0, -2.0], [0.0, 1.5, 4.0]],
                [[-1.0, 2.0, 1.0], [0.5, -3.0, 2.5], [3.0, 0.0, 1.0]],
            ],
            dtype=np.float32,
        ).reshape(shapes[0])
        inputs_np[0] = from_float32(values, dtypes[0])

    if op_name == "mel_weight_matrix":
        inputs_np[0] = np.asarray(init_args.get("num_mel_bins_value", 4), dtype=np.int64)
        inputs_np[1] = np.asarray(init_args.get("dft_length_value", 10), dtype=np.int64)
        inputs_np[2] = np.asarray(init_args.get("sample_rate_value", 16000), dtype=np.int64)
        inputs_np[3] = np.asarray(init_args.get("lower_edge_hertz_value", 20.0), dtype=np.float32)
        inputs_np[4] = np.asarray(init_args.get("upper_edge_hertz_value", 7600.0), dtype=np.float32)

    if op_name in {"hann_window", "hamming_window", "blackman_window"}:
        inputs_np[0] = np.asarray(init_args.get("window_size_value", 8), dtype=np.int64)

    if op_name in {"cast", "cast_like"}:
        total = int(np.prod(shapes[0]))
        values = np.linspace(-7.5, 7.5, total, dtype=np.float32).reshape(shapes[0])
        values.reshape(-1)[total // 2] = 0.0
        inputs_np[0] = from_float32(values, dtypes[0])

    if op_name == "bitcast":
        input_dtype = nn.DTYPE_TO_NUMPY[dtypes[0]]
        elem_size = np.dtype(input_dtype).itemsize
        raw = ((np.arange(int(np.prod(shapes[0])) * elem_size, dtype=np.uint16) * 37 + 11) & 0xFF).astype(np.uint8)
        inputs_np[0] = raw.view(input_dtype).reshape(shapes[0]).copy()

    if op_name == "rms_normalization":
        total = int(np.prod(shapes[0]))
        x_values = np.linspace(-2.0, 2.0, total, dtype=np.float32).reshape(shapes[0])
        scale_total = int(np.prod(shapes[1]))
        scale_values = np.linspace(0.5, 1.5, scale_total, dtype=np.float32).reshape(shapes[1])
        inputs_np[0] = from_float32(x_values, dtypes[0])
        inputs_np[1] = from_float32(scale_values, dtypes[1])

    if op_name == "mean_variance_normalization":
        total = int(np.prod(shapes[0]))
        values = np.linspace(-2.4, 2.8, total, dtype=np.float32).reshape(shapes[0])
        if len(shapes[0]) >= 2:
            channel_offsets = np.linspace(-0.35, 0.45, shapes[0][1], dtype=np.float32).reshape(
                (1, shapes[0][1]) + (1,) * (len(shapes[0]) - 2)
            )
            values = values + channel_offsets
        inputs_np[0] = from_float32(values, dtypes[0])

    if op_name == "batch_normalization":
        x_values = np.linspace(-1.2, 1.3, int(np.prod(shapes[0])), dtype=np.float32).reshape(shapes[0])
        channel_count = int(shapes[1][0])
        scale_values = np.linspace(0.75, 1.5, channel_count, dtype=np.float32).reshape(shapes[1])
        bias_values = np.linspace(-0.2, 0.3, channel_count, dtype=np.float32).reshape(shapes[2])
        mean_values = np.linspace(-0.1, 0.2, channel_count, dtype=np.float32).reshape(shapes[3])
        var_values = np.linspace(0.5, 2.0, channel_count, dtype=np.float32).reshape(shapes[4])
        inputs_np[0] = from_float32(x_values, dtypes[0])
        inputs_np[1] = from_float32(scale_values, dtypes[1])
        inputs_np[2] = from_float32(bias_values, dtypes[2])
        inputs_np[3] = from_float32(mean_values, dtypes[3])
        inputs_np[4] = from_float32(var_values, dtypes[4])

    if op_name == "instance_normalization":
        x_values = np.linspace(-1.4, 1.6, int(np.prod(shapes[0])), dtype=np.float32).reshape(shapes[0])
        scale_values = np.array([1.0, 0.5, 1.5], dtype=np.float32).reshape(shapes[1])
        bias_values = np.array([0.1, -0.2, 0.3], dtype=np.float32).reshape(shapes[2])
        inputs_np[0] = from_float32(x_values, dtypes[0])
        inputs_np[1] = from_float32(scale_values, dtypes[1])
        inputs_np[2] = from_float32(bias_values, dtypes[2])

    if op_name == "layer_normalization":
        if "input_values" in init_args:
            x_values = np.asarray(init_args["input_values"], dtype=np.float32).reshape(shapes[0])
        else:
            x_values = np.linspace(-1.8, 1.4, int(np.prod(shapes[0])), dtype=np.float32).reshape(shapes[0])
        scale_values = np.linspace(0.5, 1.7, int(np.prod(shapes[1])), dtype=np.float32).reshape(shapes[1])
        bias_values = np.linspace(-0.3, 0.3, int(np.prod(shapes[2])), dtype=np.float32).reshape(shapes[2])
        inputs_np[0] = from_float32(x_values, dtypes[0])
        inputs_np[1] = from_float32(scale_values, dtypes[1])
        inputs_np[2] = from_float32(bias_values, dtypes[2])

    if op_name == "lp_normalization":
        if "input_values" in init_args:
            values = np.asarray(init_args["input_values"], dtype=np.float32).reshape(shapes[0])
        else:
            values = np.linspace(-1.5, 1.7, int(np.prod(shapes[0])), dtype=np.float32).reshape(shapes[0])
            values = np.where(np.abs(values) < 0.05, values + 0.25, values)
        inputs_np[0] = from_float32(values, dtypes[0])

    if op_name == "group_normalization":
        x_values = np.linspace(-1.6, 1.8, int(np.prod(shapes[0])), dtype=np.float32).reshape(shapes[0])
        scale_values = np.array([1.0, 0.5, 1.5, -0.75], dtype=np.float32).reshape(shapes[1])
        bias_values = np.array([0.1, -0.2, 0.3, -0.1], dtype=np.float32).reshape(shapes[2])
        inputs_np[0] = from_float32(x_values, dtypes[0])
        inputs_np[1] = from_float32(scale_values, dtypes[1])
        inputs_np[2] = from_float32(bias_values, dtypes[2])

    if op_name == "rotary_embedding":
        total = int(np.prod(shapes[0]))
        x_values = np.linspace(-1.5, 1.5, total, dtype=np.float32).reshape(shapes[0])
        half = shapes[1][-1]
        max_pos = shapes[1][0]
        angles = np.linspace(0.0, 1.0, max_pos * half, dtype=np.float32).reshape(shapes[1])
        inputs_np[0] = from_float32(x_values, dtypes[0])
        inputs_np[1] = from_float32(np.cos(angles).astype(np.float32), dtypes[1])
        inputs_np[2] = from_float32(np.sin(angles).astype(np.float32), dtypes[2])
        inputs_np[3] = np.asarray(init_args.get("position_ids_value", [[0, 1, 2], [3, 4, 5]]), dtype=np.int64)

    if op_name == "col2im":
        total = int(np.prod(shapes[0]))
        values = np.linspace(-2.0, 2.0, total, dtype=np.float32).reshape(shapes[0])
        inputs_np[0] = from_float32(values, dtypes[0])
        inputs_np[1] = np.asarray(init_args.get("image_shape_value", [3, 3]), dtype=np.int64)
        inputs_np[2] = np.asarray(init_args.get("block_shape_value", [2, 2]), dtype=np.int64)

    if op_name == "deform_conv":
        x_values = np.linspace(-1.2, 1.2, int(np.prod(shapes[0])), dtype=np.float32).reshape(shapes[0])
        w_values = np.linspace(-0.7, 0.8, int(np.prod(shapes[1])), dtype=np.float32).reshape(shapes[1])
        offset_values = np.linspace(-0.25, 0.25, int(np.prod(shapes[2])), dtype=np.float32).reshape(shapes[2])
        inputs_np[0] = from_float32(x_values, dtypes[0])
        inputs_np[1] = from_float32(w_values, dtypes[1])
        inputs_np[2] = from_float32(offset_values, dtypes[2])
        if len(inputs_np) > 3 and inputs_np[3] is not None:
            bias_values = np.linspace(-0.1, 0.2, int(np.prod(shapes[3])), dtype=np.float32).reshape(shapes[3])
            inputs_np[3] = from_float32(bias_values, dtypes[3])
        if len(inputs_np) > 4 and inputs_np[4] is not None:
            mask_values = np.linspace(0.55, 1.0, int(np.prod(shapes[4])), dtype=np.float32).reshape(shapes[4])
            inputs_np[4] = from_float32(mask_values, dtypes[4])

    if op_name == "attention":
        q_values = np.linspace(-1.0, 1.0, int(np.prod(shapes[0])), dtype=np.float32).reshape(shapes[0])
        k_values = np.linspace(0.8, -0.9, int(np.prod(shapes[1])), dtype=np.float32).reshape(shapes[1])
        v_values = np.linspace(-0.6, 0.7, int(np.prod(shapes[2])), dtype=np.float32).reshape(shapes[2])
        inputs_np[0] = from_float32(q_values, dtypes[0])
        inputs_np[1] = from_float32(k_values, dtypes[1])
        inputs_np[2] = from_float32(v_values, dtypes[2])
        if len(inputs_np) > 3 and inputs_np[3] is not None:
            mask_shape = tuple(shapes[3])
            mask_variant = init_args.get("attention_mask_variant", "float_bias")
            if dtypes[3] == "bool":
                mask_values = np.ones(mask_shape, dtype=np.bool_)
                if mask_values.size:
                    flat = mask_values.reshape(-1)
                    flat[-1] = False
                    if mask_variant == "bool_broadcast" and flat.size > 2:
                        flat[1] = False
                inputs_np[3] = mask_values
            else:
                mask_values = np.zeros(mask_shape, dtype=np.float32)
                if mask_values.size:
                    flat = mask_values.reshape(-1)
                    flat[min(1, flat.size - 1)] = -1.0e4
                    if mask_variant == "float_bias" and flat.size > 3:
                        flat[-1] = -0.75
                inputs_np[3] = from_float32(mask_values, dtypes[3])

    if op_name in {"softmax", "hardmax", "log_softmax"}:
        total = int(np.prod(shapes[0]))
        values = np.linspace(-4.0, 4.0, total, dtype=np.float32).reshape(shapes[0])
        inputs_np[0] = from_float32(values, dtypes[0])

    if op_name in {
        "ceil", "reciprocal", "softplus", "softsign", "hard_sigmoid",
        "elu", "leaky_relu", "selu", "celu", "thresholded_relu", "prelu",
        "hard_swish", "swish", "shrink", "gelu", "mish",
        "round", "erf", "acos", "asin", "cosh", "sinh", "asinh", "acosh", "atanh",
    }:
        total = int(np.prod(shapes[0]))
        values = np.linspace(-6.0, 6.0, total, dtype=np.float32).reshape(shapes[0])
        if op_name in {"erf", "cosh", "sinh", "asinh"}:
            values = np.linspace(-2.0, 2.0, total, dtype=np.float32).reshape(shapes[0])
        if op_name in {"acos", "asin"}:
            values = np.linspace(-0.95, 0.95, total, dtype=np.float32).reshape(shapes[0])
        if op_name == "acosh":
            values = np.linspace(1.0, 4.0, total, dtype=np.float32).reshape(shapes[0])
        if op_name == "atanh":
            values = np.linspace(-0.8, 0.8, total, dtype=np.float32).reshape(shapes[0])
        if op_name == "round":
            values = np.linspace(-4.0, 4.0, total, dtype=np.float32).reshape(shapes[0])
            values.reshape(-1)[:8] = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, -3.5], dtype=np.float32)
        if op_name == "reciprocal":
            values = np.where(np.abs(values) < 0.5, np.sign(values + 0.01) * 0.5, values)
        if op_name == "hard_swish":
            values.reshape(-1)[:6] = np.array([-4.0, -3.0, -2.0, 0.0, 3.0, 4.0], dtype=np.float32)
        if op_name == "swish":
            values.reshape(-1)[:7] = np.array([-6.0, -3.0, -1.0, 0.0, 1.0, 3.0, 6.0], dtype=np.float32)
        if op_name == "shrink":
            lambd = float(init_args.get("lambd", 0.5))
            values.reshape(-1)[:7] = np.array(
                [-lambd - 1.0, -lambd, -0.5 * lambd, 0.0, 0.5 * lambd, lambd, lambd + 1.0],
                dtype=np.float32,
            )
        inputs_np[0] = from_float32(values, dtypes[0])
        if op_name == "prelu":
            slope_total = int(np.prod(shapes[1]))
            slope_values = np.linspace(0.05, 0.65, slope_total, dtype=np.float32).reshape(shapes[1])
            inputs_np[1] = from_float32(slope_values, dtypes[1])

    if op_name == "expand":
        inputs_np[1] = np.array(init_args.get("target_shape", list(shapes[0])), dtype=np.int64)

    if op_name == "reshape":
        inputs_np[1] = np.array(init_args.get("target_shape", [0, -1]), dtype=np.int64)

    if op_name == "tile":
        inputs_np[1] = np.array(init_args.get("repeats_value", [1] * len(shapes[0])), dtype=np.int64)

    if op_name == "concat":
        for idx, (shape, dtype_name) in enumerate(zip(shapes, dtypes)):
            total = int(np.prod(shape))
            values = np.linspace(-3.0 + idx, 3.0 + idx, total, dtype=np.float32).reshape(shape)
            inputs_np[idx] = from_float32(values, dtype_name)

    if op_name == "pad":
        inputs_np[1] = np.array(init_args.get("pads_value", [0] * (2 * len(shapes[0]))), dtype=np.int64)
        const_value = np.array([init_args.get("constant_value", 0.0)], dtype=np.float32)
        inputs_np[2] = from_float32(const_value, dtypes[2])

    if op_name == "center_crop_pad":
        inputs_np[1] = np.array(init_args.get("target_shape", list(shapes[0])), dtype=np.int64)

    if op_name == "slice":
        total = int(np.prod(shapes[0]))
        values = np.linspace(-3.0, 3.0, total, dtype=np.float32).reshape(shapes[0])
        starts, ends, axes, steps = slice_io_values(init_args, shapes[0])
        inputs_np[0] = from_float32(values, dtypes[0])
        inputs_np[1] = starts
        inputs_np[2] = ends
        inputs_np[3] = axes
        inputs_np[4] = steps

    if op_name == "compress":
        total = int(np.prod(shapes[0]))
        values = np.linspace(-2.5, 2.5, total, dtype=np.float32).reshape(shapes[0])
        condition = np.asarray(
            init_args.get("condition_value", [True] * int(np.prod(shapes[1]))),
            dtype=np.bool_,
        ).reshape(shapes[1])
        inputs_np[0] = from_float32(values, dtypes[0])
        inputs_np[1] = condition

    if op_name == "scatter_elements":
        data_total = int(np.prod(shapes[0]))
        update_total = int(np.prod(shapes[2]))
        axis = int(init_args.get("axis", 0))
        if axis < 0:
            axis += len(shapes[0])
        dim = int(shapes[0][axis])
        grid = np.indices(shapes[1], dtype=np.int64)
        if init_args.get("reduction") in {"max", "min"}:
            indices = np.zeros(shapes[1], dtype=np.int64)
        else:
            permutation = (np.arange(dim, dtype=np.int64) + 1) % dim
            indices = permutation[grid[axis]]
        data_values = np.linspace(-2.0, 2.0, data_total, dtype=np.float32).reshape(shapes[0])
        update_values = np.linspace(3.0, -3.0, update_total, dtype=np.float32).reshape(shapes[2])
        inputs_np[0] = from_float32(data_values, dtypes[0])
        inputs_np[1] = indices
        inputs_np[2] = from_float32(update_values, dtypes[2])

    if op_name == "constant_of_shape":
        inputs_np[0] = np.array(init_args.get("shape_value", list(shapes[0])), dtype=np.int64)

    if op_name == "eye_like":
        values = np.zeros(shapes[0], dtype=np.float32)
        inputs_np[0] = from_float32(values, dtypes[0])

    if op_name == "einsum":
        pass

    if op_name == "topk":
        M, N = shapes[0]
        k_val = init_args.get("k_value", min(4, N))

        inputs_np[1] = np.array([k_val], dtype=np.int64)

        x = to_float32(inputs_np[0], dtypes[0]).astype(np.float32)
        eps = (np.arange(x.size, dtype=np.float32).reshape(x.shape) * 1e-6)
        inputs_np[0] = from_float32(x + eps, dtypes[0])

    if op_name == "max_unpool":
        inputs_np[1] = np.array([[[[5, 7], [13, 15]]]], dtype=np.int64)

    if op_name == "max_roi_pool":
        if init_args.get("roi_variant") == "scaled_clipped":
            inputs_np[1] = np.array(
                [
                    [0.0, -2.0, -2.0, 9.0, 11.0],
                    [1.0, 2.0, 1.0, 12.0, 9.0],
                    [0.0, 30.0, 30.0, 32.0, 32.0],
                ],
                dtype=np.float32,
            )
        else:
            inputs_np[1] = np.array(
                [
                    [0.0, 0.0, 0.0, 4.0, 4.0],
                    [1.0, 1.0, 1.0, 3.0, 4.0],
                ],
                dtype=np.float32,
            )
        inputs_np[1] = from_float32(inputs_np[1], dtypes[1])

    if op_name == "roi_align":
        if init_args.get("roi_variant") == "max_output_half_pixel":
            inputs_np[1] = np.array(
                [
                    [-0.5, -0.25, 4.4, 4.2],
                    [0.75, 0.5, 6.6, 5.6],
                    [4.8, 3.9, 5.6, 4.5],
                ],
                dtype=np.float32,
            )
            inputs_np[2] = np.array([0, 1, 0], dtype=np.int64)
        else:
            inputs_np[1] = np.array(
                [
                    [0.2, 0.1, 3.8, 3.0],
                    [0.5, 0.4, 4.0, 2.6],
                ],
                dtype=np.float32,
            )
            inputs_np[2] = np.array([0, 1], dtype=np.int64)
        inputs_np[1] = from_float32(inputs_np[1], dtypes[1])

    if op_name == "dft":
        dft_variant = init_args.get("dft_variant", "real_onesided")
        if dft_variant == "complex_full":
            values = np.array(
                [[[1.0, 0.25], [2.0, -0.5], [-1.0, 0.75], [0.5, -1.25]]],
                dtype=np.float32,
            )
        elif dft_variant == "inverse_onesided":
            values = np.array([[[10.0, 0.0], [-2.0, 1.0], [3.0, 0.0]]], dtype=np.float32)
        elif dft_variant == "high_rank_axis":
            values = np.linspace(-2.0, 2.5, int(np.prod(shapes[0])), dtype=np.float32).reshape(shapes[0])
        else:
            values = np.array([[[1.0], [2.0], [3.0], [4.0]]], dtype=np.float32)
        inputs_np[0] = from_float32(values, dtypes[0])
        inputs_np[1] = np.array(init_args.get("dft_length_value", shapes[0][1]), dtype=np.int64)

    if op_name == "stft":
        stft_variant = init_args.get("stft_variant", "windowed_onesided")
        if stft_variant == "complex_no_window_full":
            signal_values = np.array(
                [[[1.0, 0.25], [2.0, -0.5], [3.0, 0.75], [4.0, -1.25], [5.0, 0.5]]],
                dtype=np.float32,
            )
            window_values = None
        elif stft_variant == "real_window_full":
            signal_values = np.array([[[1.0], [2.0], [3.0], [4.0], [5.0]]], dtype=np.float32)
            window_values = np.array([1.0, 0.5, 0.25], dtype=np.float32)
        elif stft_variant == "high_rank_prefix":
            signal_values = np.linspace(-1.5, 2.0, int(np.prod(shapes[0])), dtype=np.float32).reshape(shapes[0])
            window_values = np.array([1.0, 0.5, -0.25, 0.75], dtype=np.float32)
        else:
            signal_values = np.array([[[1.0], [2.0], [3.0], [4.0]]], dtype=np.float32)
            window_values = np.array([1.0, 0.5], dtype=np.float32)
        inputs_np[0] = from_float32(signal_values, dtypes[0])
        inputs_np[1] = np.array(init_args.get("frame_step_value", 2), dtype=np.int64)
        inputs_np[2] = None if window_values is None else from_float32(window_values, dtypes[2])
        inputs_np[3] = np.array(init_args.get("frame_length_value", 2), dtype=np.int64)

    if op_name in {"rnn", "gru", "lstm"}:
        layout = int(init_args.get("layout", 0))
        direction = init_args.get("direction", "forward")
        num_dirs = 2 if direction == "bidirectional" else 1
        x_shape = tuple(shapes[0])
        seq_len = x_shape[1] if layout == 1 else x_shape[0]
        batch = x_shape[0] if layout == 1 else x_shape[1]
        input_size = x_shape[2]
        hidden = int(init_args.get("hidden_size", shapes[2][-1]))
        gates = {"rnn": 1, "gru": 3, "lstm": 4}[op_name]
        x_values = np.linspace(-0.5, 0.6, seq_len * batch * input_size, dtype=np.float32).reshape(x_shape)
        inputs_np[0] = from_float32(x_values, dtypes[0])
        inputs_np[1] = from_float32(
            np.linspace(-0.4, 0.5, num_dirs * gates * hidden * input_size, dtype=np.float32).reshape(num_dirs, gates * hidden, input_size),
            dtypes[1],
        )
        inputs_np[2] = from_float32(
            np.linspace(0.3, -0.2, num_dirs * gates * hidden * hidden, dtype=np.float32).reshape(num_dirs, gates * hidden, hidden),
            dtypes[2],
        )
        inputs_np[3] = from_float32(
            np.linspace(-0.2, 0.2, num_dirs * 2 * gates * hidden, dtype=np.float32).reshape(num_dirs, 2 * gates * hidden),
            dtypes[3],
        )
        seq_default = [seq_len] + [max(seq_len - 1 - (idx % 2), 1) for idx in range(1, batch)]
        inputs_np[4] = np.array(init_args.get("sequence_lens_value", seq_default), dtype=np.int64)
        state_shape = (batch, num_dirs, hidden) if layout == 1 else (num_dirs, batch, hidden)
        init_values = np.linspace(0.1, -0.15, num_dirs * batch * hidden, dtype=np.float32).reshape(state_shape)
        inputs_np[5] = from_float32(init_values, dtypes[5])
        if op_name == "lstm":
            init_c_values = np.linspace(-0.05, 0.2, num_dirs * batch * hidden, dtype=np.float32).reshape(state_shape)
            peephole_values = np.linspace(-0.05, 0.05, num_dirs * 3 * hidden, dtype=np.float32).reshape(num_dirs, 3 * hidden)
            inputs_np[6] = from_float32(init_c_values, dtypes[6])
            inputs_np[7] = from_float32(peephole_values, dtypes[7])

    if op_name == "qlinear_conv":
        out_channels = shapes[3][0]
        inputs_np[0] = np.random.randint(0, 32, size=shapes[0]).astype(np.uint8)
        inputs_np[1] = np.array([0.04], dtype=np.float32)
        inputs_np[2] = np.array([12], dtype=np.uint8)
        inputs_np[3] = np.random.randint(0, 24, size=shapes[3]).astype(np.uint8)
        inputs_np[4] = np.linspace(0.03, 0.06, out_channels, dtype=np.float32)
        inputs_np[5] = np.linspace(7, 11, out_channels, dtype=np.uint8)
        inputs_np[6] = np.array([0.05], dtype=np.float32)
        inputs_np[7] = np.array([121], dtype=np.uint8)

    if op_name == "matmul_integer":
        m, _k = shapes[0]
        _k2, n = shapes[1]
        inputs_np[0] = np.random.randint(0, 32, size=shapes[0]).astype(np.uint8)
        inputs_np[1] = np.random.randint(-16, 16, size=shapes[1]).astype(np.int8)
        inputs_np[2] = np.linspace(3, 9, m, dtype=np.uint8)
        inputs_np[3] = np.linspace(-4, 4, n, dtype=np.int8)

    if op_name == "qlinear_matmul":
        m, _k = shapes[0]
        _k2, n = shapes[3]
        inputs_np[0] = np.random.randint(0, 32, size=shapes[0]).astype(np.uint8)
        inputs_np[1] = np.linspace(0.02, 0.05, m, dtype=np.float32)
        inputs_np[2] = np.linspace(5, 11, m, dtype=np.uint8)
        inputs_np[3] = np.random.randint(0, 24, size=shapes[3]).astype(np.uint8)
        inputs_np[4] = np.linspace(0.03, 0.07, n, dtype=np.float32)
        inputs_np[5] = np.linspace(6, 12, n, dtype=np.uint8)
        inputs_np[6] = np.array([0.04], dtype=np.float32)
        inputs_np[7] = np.array([117], dtype=np.uint8)

    if op_name in {"random_uniform_like", "random_normal_like"}:
        pass

    if op_name == "bernoulli":
        probs = np.asarray(
            init_args.get("prob_values", np.linspace(0.0, 1.0, int(np.prod(shapes[0])), dtype=np.float32)),
            dtype=np.float32,
        ).reshape(shapes[0])
        inputs_np[0] = from_float32(probs, dtypes[0])

    if op_name == "multinomial":
        probs = np.asarray(
            init_args.get("prob_values", np.linspace(0.1, 1.0, int(np.prod(shapes[0])), dtype=np.float32)),
            dtype=np.float32,
        ).reshape(shapes[0])
        inputs_np[0] = from_float32(probs, dtypes[0])

    if op_name == "binarizer":
        values = np.asarray(
            init_args.get("input_values", np.linspace(-1.0, 1.0, int(np.prod(shapes[0])), dtype=np.float32)),
            dtype=np.float32,
        ).reshape(shapes[0])
        inputs_np[0] = from_float32(values, dtypes[0])

    if op_name == "negative_log_likelihood_loss":
        values = np.asarray(
            init_args.get("input_values", np.linspace(-0.25, -2.5, int(np.prod(shapes[0])), dtype=np.float32)),
            dtype=np.float32,
        ).reshape(shapes[0])
        inputs_np[0] = from_float32(values, dtypes[0])
        inputs_np[1] = np.asarray(init_args.get("target_values", [0] * int(np.prod(shapes[1]))), dtype=np.int64).reshape(shapes[1])
        if len(inputs_np) > 2 and inputs_np[2] is not None:
            weights = np.asarray(init_args.get("weight_values", np.ones(shapes[2], dtype=np.float32)), dtype=np.float32).reshape(shapes[2])
            inputs_np[2] = from_float32(weights, dtypes[2])

    if op_name == "softmax_cross_entropy_loss":
        values = np.asarray(
            init_args.get("score_values", np.linspace(-1.5, 2.0, int(np.prod(shapes[0])), dtype=np.float32)),
            dtype=np.float32,
        ).reshape(shapes[0])
        inputs_np[0] = from_float32(values, dtypes[0])
        inputs_np[1] = np.asarray(init_args.get("target_values", [0] * int(np.prod(shapes[1]))), dtype=np.int64).reshape(shapes[1])
        if len(inputs_np) > 2 and inputs_np[2] is not None:
            weights = np.asarray(init_args.get("weight_values", np.ones(shapes[2], dtype=np.float32)), dtype=np.float32).reshape(shapes[2])
            inputs_np[2] = from_float32(weights, dtypes[2])

    if op_name == "non_max_suppression":
        boxes = np.asarray(
            init_args.get("boxes_values", np.linspace(0.0, 1.0, int(np.prod(shapes[0])), dtype=np.float32)),
            dtype=np.float32,
        ).reshape(shapes[0])
        scores = np.asarray(
            init_args.get("scores_values", np.linspace(0.9, 0.1, int(np.prod(shapes[1])), dtype=np.float32)),
            dtype=np.float32,
        ).reshape(shapes[1])
        inputs_np[0] = from_float32(boxes, dtypes[0])
        inputs_np[1] = from_float32(scores, dtypes[1])
        inputs_np[2] = np.asarray(init_args.get("max_output_value", 1), dtype=np.int64).reshape(shapes[2])
        inputs_np[3] = from_float32(np.asarray(init_args.get("iou_threshold_value", 0.0), dtype=np.float32).reshape(shapes[3]), dtypes[3])
        inputs_np[4] = from_float32(np.asarray(init_args.get("score_threshold_value", -np.inf), dtype=np.float32).reshape(shapes[4]), dtypes[4])

    if op_name == "dropout":
        values = np.asarray(
            init_args.get("input_values", np.linspace(0.0, 5.0, int(np.prod(shapes[0])), dtype=np.float32)),
            dtype=np.float32,
        ).reshape(shapes[0])
        inputs_np[0] = from_float32(values, dtypes[0])
        inputs_np[1] = np.asarray(init_args.get("ratio_value", 0.5), dtype=np.float32).reshape(shapes[1])
        inputs_np[2] = np.asarray(bool(init_args.get("training_mode_value", 1)), dtype=np.bool_).reshape(shapes[2])

    if op_name == "dynamic_quantize_linear":
        values = np.asarray(
            init_args.get("input_values", np.linspace(-3.0, 6.0, int(np.prod(shapes[0])), dtype=np.float32)),
            dtype=np.float32,
        ).reshape(shapes[0])
        if init_args.get("dql_zero_reference_profile"):
            if values.size == 0 or not np.all(np.isfinite(values)) or not np.all(values == 0.0):
                raise ValueError(
                    "DynamicQuantizeLinear zero-reference plan requires finite, non-empty, all-zero input"
                )
        inputs_np[0] = values

    if op_name == "split":
        values = np.asarray(
            init_args.get("input_values", np.linspace(-3.0, 6.0, int(np.prod(shapes[0])), dtype=np.float32)),
            dtype=np.float32,
        ).reshape(shapes[0])
        inputs_np[0] = from_float32(values, dtypes[0])
        if len(inputs_np) > 1:
            inputs_np[1] = np.asarray(init_args.get("split_value", [shapes[0][init_args.get("axis", 0)]]), dtype=np.int64)

    if op_name == "unique":
        if dtypes[0] == "int64":
            values = np.asarray(init_args.get("input_values", [3, 1, 3, 2, 1, 3, -1, 2]), dtype=np.int64)
            inputs_np[0] = values.reshape(shapes[0])
        else:
            values = np.asarray(
                init_args.get("input_values", [2.0, -1.0, 2.0, 0.5, -1.0, 3.0, 0.5, 4.0]),
                dtype=np.float32,
            ).reshape(shapes[0])
            inputs_np[0] = from_float32(values, dtypes[0])

    return inputs_np
