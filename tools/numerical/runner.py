import traceback

import numpy as np

from nn import DTYPE_TO_NUMPY, Tensor

from .compare import INTEGER_DTYPES, check_accuracy, compare_integer_output
from .cuda import CudaSidecarSpec, run_cuda_ground_truth
from .dtype import quantize_to_dtype_float32, to_float32
from .runner_config import resolve_verification_config
from .runner_cuda_inputs import build_cuda_inputs, resolve_cuda_output_dtype
from .runner_cuda_params import build_cuda_params
from .runner_inputs import prepare_input_samples
from .runner_nps import run_nps_forward
from .runner_shapes import (
    ShapeOracleError,
    resolve_output_dtypes,
    resolve_output_shapes,
    validate_nps_output_shapes,
)
from .output_contracts import OutputContractError, require_array, require_shape
from .runner_special_outputs import (
    SpecialOutputAction,
    SpecialOutputState,
    handle_special_output,
)


def verify_op(op_cls, op_name, shapes, dtypes, out_dtype, init_args=None, iterations=5):
    if not isinstance(iterations, (int, np.integer)) or iterations <= 0:
        raise ValueError("iterations must be a positive integer")
    init_args = init_args or {}
    print(f"🧪 Testing {op_name.upper()}: {dtypes} -> {out_dtype}")

    verification_config = resolve_verification_config(op_name, out_dtype)
    atol, rtol = verification_config.atol, verification_config.rtol

    pass_cnt = 0
    stats_abs = []
    stats_rel = []
    integer_failure_reason = None

    for i in range(iterations):
        inputs_np = prepare_input_samples(op_name, shapes, dtypes, init_args)
        inputs_tensor = []
        for data, d in zip(inputs_np, dtypes):
            if data is not None: inputs_tensor.append(Tensor(*data.shape, dtype=d, data=data))
            else: inputs_tensor.append(None)

        try:
            expected_shapes = resolve_output_shapes(op_name, inputs_np, init_args)
            expected_dtypes = resolve_output_dtypes(
                op_name, out_dtype, init_args, len(expected_shapes)
            )
        except (ShapeOracleError, TypeError, ValueError) as exc:
            print(f"  ❌ Iter {i} FAILED")
            print(f"     Independent shape oracle failed: {exc}")
            break

        try:
            nps_result = run_nps_forward(op_cls, op_name, inputs_tensor, init_args, out_dtype)
            nps_out = nps_result.output
            nps_topk_indices = nps_result.topk_indices
        except Exception as e:
            print(f"  ❌ Iter {i} Crash: {e}")
            traceback.print_exc()
            continue

        try:
            validate_nps_output_shapes(
                op_name, nps_result, expected_shapes, expected_dtypes
            )
        except ShapeOracleError as exc:
            print(f"  ❌ Iter {i} FAILED")
            print(f"     Output contract mismatch: {exc}")
            break

        params_bin = build_cuda_params(
            op_name,
            inputs_np,
            init_args,
            shapes,
            dtypes,
            out_dtype,
            None,
            expected_shapes,
        )

        special_state = SpecialOutputState(
            op_cls=op_cls,
            op_name=op_name,
            inputs_np=inputs_np,
            dtypes=dtypes,
            out_dtype=out_dtype,
            init_args=init_args,
            params_bin=params_bin,
            nps_out=nps_out,
            atol=atol,
            rtol=rtol,
            iteration=i,
            pass_count=pass_cnt,
            stats_abs=stats_abs,
            stats_rel=stats_rel,
        )
        special_action = handle_special_output(special_state)
        pass_cnt = special_state.pass_count
        if special_action is SpecialOutputAction.STOP:
            break
        if special_action is SpecialOutputAction.CONTINUE:
            continue

        if out_dtype not in INTEGER_DTYPES:
            try:
                nps_out = require_array(
                    nps_out,
                    name=f"{op_name} NPS output",
                    dtype=DTYPE_TO_NUMPY[out_dtype],
                )
            except (KeyError, OutputContractError) as exc:
                print(f"  ❌ Iter {i} FAILED")
                print(f"     Output contract mismatch: {exc}")
                break

        logical_shape = expected_shapes[0]
        expected_shape = logical_shape if logical_shape else (1,)
        if logical_shape == ():
            nps_out = np.asarray(nps_out).reshape(expected_shape)
        cuda_inputs = build_cuda_inputs(
            op_name,
            inputs_np,
            dtypes,
            init_args,
            expected_shape,
            verification_config,
        )
        out_np_dtype = resolve_cuda_output_dtype(op_name, out_dtype, verification_config)

        sidecar_specs = None
        if op_name == "topk":
            sidecar_specs = [CudaSidecarSpec("tmp_out_idx.bin", np.int64, expected_shape)]
        cuda_result = run_cuda_ground_truth(
            op_name,
            cuda_inputs,
            params_binary=params_bin,
            output_dtype=out_np_dtype,
            target_shape=expected_shape,
            sidecars=sidecar_specs,
        )

        if cuda_result is None:
            raise RuntimeError(f"CUDA verifier produced no output [{op_name}]")
        cuda_out = cuda_result.output if sidecar_specs else cuda_result

        if op_name == "topk":
            cuda_topk_indices = cuda_result.sidecars["tmp_out_idx.bin"]

            try:
                expected_topk_shape = expected_shapes[0]
                nps_out = require_shape(
                    nps_out, name="TopK NPS values", shape=expected_topk_shape
                )
                cuda_out = require_shape(
                    cuda_out, name="TopK CUDA values", shape=expected_topk_shape
                )
                nps_topk_indices = require_array(
                    nps_topk_indices,
                    name="TopK NPS indices",
                    dtype=np.int64,
                    shape=expected_topk_shape,
                )
                cuda_topk_indices = require_array(
                    cuda_topk_indices,
                    name="TopK CUDA indices sidecar",
                    dtype=np.int64,
                    shape=expected_topk_shape,
                )
            except OutputContractError as exc:
                print(f"  ❌ Iter {i} FAILED")
                print(f"     Output contract mismatch: {exc}")
                break

            if out_dtype in INTEGER_DTYPES:
                ok_vals, fail_mask, _nps_vals, cuda_out, value_reason = compare_integer_output(
                    nps_out,
                    cuda_out,
                    out_dtype,
                )
                max_abs = 0.0 if ok_vals else -1.0
                max_rel = 0.0 if ok_vals else -1.0
            else:
                nps_vals = to_float32(nps_out, out_dtype)
                ok_vals, max_abs, max_rel, fail_mask = check_accuracy(
                    nps_vals,
                    cuda_out,
                    atol,
                    rtol,
                    out_dtype,
                )
                value_reason = None

            ok_idx = np.array_equal(nps_topk_indices, cuda_topk_indices)

            if max_abs >= 0:
                stats_abs.append(max_abs)
                stats_rel.append(max_rel)

            if ok_vals and ok_idx:
                pass_cnt += 1
            else:
                print(f"  ❌ Iter {i} FAILED")
                if not ok_idx:
                    print("     TopK indices mismatch")
                elif value_reason is not None:
                    print(f"     TopK integer values mismatch: {value_reason}")
                else:
                    print(f"     Max Abs Diff: {max_abs:.6f} (Limit: {atol})")
                    print(f"     Max Rel Diff: {max_rel:.6f} (Limit: {rtol})")
                break
            continue

        if out_dtype == "bool":
            cuda_out = cuda_out.astype(np.float32)

        if op_name == "bitcast":
            nps_raw = np.ascontiguousarray(nps_out).view(np.uint8)
            cuda_raw = np.ascontiguousarray(cuda_out).view(np.uint8)
            is_ok = np.array_equal(nps_raw, cuda_raw)
            max_abs = 0.0 if is_ok else -1.0
            max_rel = 0.0 if is_ok else -1.0
            fail_mask = None if is_ok else (nps_raw != cuda_raw)
            nps_f32 = np.asarray(nps_out).reshape(expected_shape)
        elif out_dtype in INTEGER_DTYPES:
            is_ok, fail_mask, nps_int, cuda_out, integer_failure_reason = compare_integer_output(
                nps_out,
                cuda_out,
                out_dtype,
            )
            max_abs = 0.0 if is_ok else -1.0
            max_rel = 0.0 if is_ok else -1.0
            nps_f32 = nps_int
        else:
            nps_f32 = to_float32(nps_out, out_dtype)
            cuda_out = quantize_to_dtype_float32(cuda_out, out_dtype)
            is_ok, max_abs, max_rel, fail_mask = check_accuracy(nps_f32, cuda_out, atol, rtol, out_dtype)

        if max_abs >= 0:
            stats_abs.append(max_abs)
            stats_rel.append(max_rel)
        if is_ok:
            pass_cnt += 1
        else:
            print(f"  ❌ Iter {i} FAILED")
            if max_abs == -999.0: print(f"     Failed due to Overflow/Inf Logic Mismatch")
            elif integer_failure_reason is not None: print(f"     Integer comparison failed: {integer_failure_reason}")
            elif max_abs == -1.0: print(f"     Failed due to NaN/Inf Mismatch")
            else:
                print(f"     Max Abs Diff: {max_abs:.6f} (Limit: {atol})")
                print(f"     Max Rel Diff: {max_rel:.6f} (Limit: {rtol})")

            if fail_mask is not None and np.any(fail_mask):
                idx_flat = np.argmax(fail_mask)
                idx = np.unravel_index(idx_flat, fail_mask.shape)
                print(f"     🔍 Debug Sample at {idx}:")
                print(f"        GT (CUDA) = {cuda_out[idx]}")
                print(f"        NPS (C)   = {nps_f32[idx]}")
                for k, inp_arr in enumerate(inputs_np):
                    val_disp = ""
                    if inp_arr is None: val_disp = "None"
                    else:
                        try:
                            if not verification_config.complex_kernel and verification_config.broadcast_inputs:
                                val_disp = np.broadcast_to(inp_arr, expected_shape)[idx]
                            else:
                                if inp_arr.shape == expected_shape:
                                    val_disp = inp_arr[idx]
                                else:
                                    val_disp = f"Shape{inp_arr.shape} (No direct mapping)"
                        except Exception as e:
                            val_disp = f"Error: {e}"

                    print(f"        Input {k}   = {val_disp}")
            break

    if pass_cnt == iterations:
        print(f"  ✅ Pass ({pass_cnt}/{iterations})\n")
    else:
        print(f"  ⚠️  Fail\n")
    return stats_abs, stats_rel, pass_cnt == iterations
