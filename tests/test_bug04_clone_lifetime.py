from __future__ import annotations

import os
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np
import pytest

from nn import Graph, Tensor
from nn.Operators import ADD, Concat, Constant, RELU
from nn.otplan import OTPlanSession, export_graph_to_otplan


REPO_ROOT = Path(__file__).resolve().parent.parent


# === Section 4A: CPU Shared Weights Ownership & Lifetime ===

_W_ADD = np.array(
    [[1.5, -2.25, 3.75, 4.125], [-5.5, 6.0, -7.25, 8.5]],
    dtype=np.float32,
)
_B_ADD = np.array(
    [[0.25, 0.5, 0.75, 1.0], [-0.25, -0.5, -0.75, -1.0]],
    dtype=np.float32,
)


def _export_stateful_const_plan(plan_path: Path) -> Path:
    """Export a small CPU .otplan with const weights, arena buffers, and 1 persistent state."""
    g = Graph(
        [
            Constant([], ["w_const"], value=_W_ADD.copy(), dtype="float32"),
            Constant([], ["b_const"], value=_B_ADD.copy(), dtype="float32"),
            ADD(["x", "w_const"], ["t_arena"], dtype="float32"),
            ADD(["t_arena", "past"], ["present"], dtype="float32"),
            ADD(["present", "b_const"], ["y"], dtype="float32"),
        ],
        ["x", "past"],
        ["y", "present"],
        use_c_vm=True,
    )

    x_sample = Tensor(2, 4, dtype="float32", data=np.zeros((2, 4), dtype=np.float32))
    past_sample = Tensor(2, 4, dtype="float32", data=np.zeros((2, 4), dtype=np.float32))

    meta = export_graph_to_otplan(
        g,
        plan_path,
        x_sample,
        past_sample,
        prefer_cuda=False,
        state_pairs={"past": {"next_output": "present", "kind": "state"}},
        expose_state_outputs=False,
    )
    assert meta["num_state_bindings"] == 1
    assert meta["num_steps"] == 3
    return plan_path


def _export_kv_seq_const_plan(plan_path: Path) -> tuple[Path, np.ndarray]:
    """Export a small 4D multi-head PERSISTENT_KV_SEQ plan with a constant weight tensor."""
    w_kv = np.array([[[[0.5, -1.0, 1.5, -2.0]], [[2.5, -3.0, 3.5, -4.0]]]], dtype=np.float32)

    g = Graph(
        [
            Constant([], ["w_kv"], value=w_kv.copy(), dtype="float32"),
            ADD(["new_k", "w_kv"], ["scaled_k"], dtype="float32"),
            Concat(["past_k", "scaled_k"], ["present_k"], axis=2, dtype="float32"),
            ADD(["scaled_k", "w_kv"], ["y"], dtype="float32"),
        ],
        ["new_k", "past_k"],
        ["y", "present_k"],
        use_c_vm=True,
    )

    new_k_sample = Tensor(1, 2, 1, 4, dtype="float32", data=np.zeros((1, 2, 1, 4), dtype=np.float32))
    past_k_sample = Tensor(1, 2, 8, 4, dtype="float32", data=np.zeros((1, 2, 8, 4), dtype=np.float32))

    meta = export_graph_to_otplan(
        g,
        plan_path,
        new_k_sample,
        past_k_sample,
        prefer_cuda=False,
        state_pairs={"past_k": {"next_output": "present_k", "kind": "kv_seq", "max_seq_len": 8}},
        expose_state_outputs=True,
    )
    assert meta["num_state_bindings"] == 1
    return plan_path, w_kv


def _export_zero_const_relu_plan(plan_path: Path) -> Path:
    """Export a minimal CPU .otplan with const_blob_bytes == 0."""
    g = Graph(
        [RELU(["x"], ["y"], dtype="float32")],
        ["x"],
        ["y"],
        use_c_vm=True,
    )

    export_graph_to_otplan(
        g,
        plan_path,
        Tensor(2, 4, dtype="float32", data=np.zeros((2, 4), dtype=np.float32)),
        prefer_cuda=False,
    )
    return plan_path


def _clean_native_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS", "LSAN_OPTIONS", "TENSOR_OPS_LIB"):
        env.pop(k, None)
    return env


def _ensure_tensor_ops_asan(tmp_path: Path) -> Path:
    """Return an up-to-date tensor_ops_asan.so without mutating REPO_ROOT if absent/stale."""
    existing = REPO_ROOT / "tensor_ops_asan.so"
    src_dir = REPO_ROOT / "tensor_ops"
    srcs = sorted(src_dir.glob("*.c"))
    hdrs = sorted(src_dir.glob("*.h")) + sorted((src_dir / "internal").glob("*.h"))
    if existing.exists():
        lib_mtime = existing.stat().st_mtime
        newest_src = max(p.stat().st_mtime for p in [*srcs, *hdrs])
        if lib_mtime >= newest_src:
            return existing

    gcc = shutil.which("gcc")
    if not gcc:
        pytest.skip("gcc not found for standalone native ASan+UBSan+LSan test")

    out_so = tmp_path / "tensor_ops_asan.so"
    cmd = [
        gcc,
        "-O1",
        "-g",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-fopenmp",
        "-fsanitize=address,undefined",
        "-fno-omit-frame-pointer",
        "-o",
        str(out_so),
        *[str(p) for p in srcs],
        "-shared",
        "-lm",
        "-ldl",
        "-fsanitize=address,undefined",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=_clean_native_env(),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Failed to build tensor_ops_asan.so:\n{proc.stderr}"
    return out_so


@pytest.mark.parametrize("mode", ["buffer", "file"])
def test_4a_cpu_parent_close_before_child_run(tmp_path: Path, mode: str):
    plan_path = _export_stateful_const_plan(tmp_path / f"plan_{mode}.otplan")
    source = plan_path.read_bytes() if mode == "buffer" else plan_path

    parent = OTPlanSession(source, device="cpu")
    assert parent.is_mmapped is (mode == "file")
    child = parent.clone_workspace()
    parent_fp = parent.footprint_bytes

    x_p = np.full((2, 4), 1.0, dtype=np.float32)
    out_p = parent.run(x_p).data.copy()
    np.testing.assert_allclose(out_p, x_p + _W_ADD + _B_ADD, rtol=0.0, atol=1e-6)

    # Explicitly close parent before child runs (must not free const_blob / munmap).
    parent.close()

    x_c1 = np.full((2, 4), 2.0, dtype=np.float32)
    out_c1 = child.run(x_c1).data.copy()
    np.testing.assert_allclose(out_c1, x_c1 + _W_ADD + _B_ADD, rtol=0.0, atol=1e-6)

    x_c2 = np.full((2, 4), -3.0, dtype=np.float32)
    out_c2 = child.run(x_c2).data.copy()
    expected_c2 = (x_c1 + _W_ADD) + (x_c2 + _W_ADD) + _B_ADD
    np.testing.assert_allclose(out_c2, expected_c2, rtol=0.0, atol=1e-6)

    # Non-owning mmap view is preserved on surviving child for footprint/hibernate/wake.
    assert child.is_mmapped is (mode == "file")
    assert child.footprint_bytes == parent_fp

    # Surviving child can still hibernate/wake using its non-owning mmap view.
    child.hibernate()
    assert child.is_hibernated is True
    assert child.active_resident_bytes == 0
    child.wake(prefetch=True)
    assert child.is_hibernated is False
    out_c3 = child.run(x_c1).data.copy()
    np.testing.assert_allclose(out_c3, x_c1 + _W_ADD + _B_ADD, rtol=0.0, atol=1e-6)

    child.close()


@pytest.mark.parametrize("mode", ["buffer", "file"])
def test_4a_cpu_child_close_before_parent_run(tmp_path: Path, mode: str):
    plan_path = _export_stateful_const_plan(tmp_path / f"plan_child_first_{mode}.otplan")
    source = plan_path.read_bytes() if mode == "buffer" else plan_path

    parent = OTPlanSession(source, device="cpu")
    child = parent.clone_workspace()

    x_c = np.full((2, 4), 5.0, dtype=np.float32)
    np.testing.assert_allclose(child.run(x_c).data, x_c + _W_ADD + _B_ADD, rtol=0.0, atol=1e-6)
    child.close()

    x_p1 = np.full((2, 4), -1.0, dtype=np.float32)
    np.testing.assert_allclose(parent.run(x_p1).data, x_p1 + _W_ADD + _B_ADD, rtol=0.0, atol=1e-6)

    x_p2 = np.full((2, 4), 4.0, dtype=np.float32)
    out_dyn = parent.run_dynamic(x_p2).data.copy()
    np.testing.assert_allclose(out_dyn, (x_p1 + _W_ADD) + (x_p2 + _W_ADD) + _B_ADD, rtol=0.0, atol=1e-6)

    parent.close()


@pytest.mark.parametrize("mode", ["buffer", "file"])
def test_4a_cpu_multi_child_kv_state_isolation_after_parent_close(tmp_path: Path, mode: str):
    kv_path, w_kv = _export_kv_seq_const_plan(tmp_path / f"kv_{mode}.otplan")
    source = kv_path.read_bytes() if mode == "buffer" else kv_path

    parent = OTPlanSession(source, device="cpu")
    c1 = parent.clone_workspace()
    c2 = parent.clone_workspace()

    k_p = np.full((1, 2, 1, 4), 10.0, dtype=np.float32)
    y_p, pres_p = parent.run_dynamic(k_p)
    assert parent.state_seq_len == 1
    np.testing.assert_allclose(y_p.data, k_p + 2.0 * w_kv, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(pres_p.data, k_p + w_kv, rtol=0.0, atol=1e-6)
    parent.close()

    # Interleave divergent KV writes on c1 and c2 after parent is closed.
    k_a1 = np.full((1, 2, 1, 4), 1.0, dtype=np.float32)
    k_a2 = np.full((1, 2, 1, 4), 2.0, dtype=np.float32)
    k_b1 = np.full((1, 2, 1, 4), -4.0, dtype=np.float32)
    k_b2 = np.full((1, 2, 1, 4), -5.0, dtype=np.float32)
    k_b3 = np.full((1, 2, 1, 4), -6.0, dtype=np.float32)

    y_a1, pres_a1 = c1.run_dynamic(k_a1)
    assert c1.state_seq_len == 1
    assert c2.state_seq_len == 0
    np.testing.assert_allclose(y_a1.data, k_a1 + 2.0 * w_kv, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(pres_a1.data, k_a1 + w_kv, rtol=0.0, atol=1e-6)

    y_b1, pres_b1 = c2.run_dynamic(k_b1)
    assert c2.state_seq_len == 1
    np.testing.assert_allclose(y_b1.data, k_b1 + 2.0 * w_kv, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(pres_b1.data, k_b1 + w_kv, rtol=0.0, atol=1e-6)

    y_a2, pres_a2 = c1.run_dynamic(k_a2)
    assert c1.state_seq_len == 2
    assert c2.state_seq_len == 1
    exp_a2 = np.concatenate([k_a1 + w_kv, k_a2 + w_kv], axis=2)
    np.testing.assert_allclose(y_a2.data, k_a2 + 2.0 * w_kv, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(pres_a2.data, exp_a2, rtol=0.0, atol=1e-6)
    kv_a = np.frombuffer(c1.export_kv_range(0, 2), dtype=np.float32).reshape(1, 2, 2, 4)
    np.testing.assert_allclose(kv_a, exp_a2, rtol=0.0, atol=1e-6)

    c1.close()

    y_b2, pres_b2 = c2.run_dynamic(k_b2)
    y_b3, pres_b3 = c2.run_dynamic(k_b3)
    assert c2.state_seq_len == 3
    exp_b2 = np.concatenate([k_b1 + w_kv, k_b2 + w_kv], axis=2)
    exp_b3 = np.concatenate([k_b1 + w_kv, k_b2 + w_kv, k_b3 + w_kv], axis=2)
    np.testing.assert_allclose(y_b2.data, k_b2 + 2.0 * w_kv, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(pres_b2.data, exp_b2, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(y_b3.data, k_b3 + 2.0 * w_kv, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(pres_b3.data, exp_b3, rtol=0.0, atol=1e-6)
    kv_b = np.frombuffer(c2.export_kv_range(0, 3), dtype=np.float32).reshape(1, 2, 3, 4)
    np.testing.assert_allclose(kv_b, exp_b3, rtol=0.0, atol=1e-6)
    c2.close()


@pytest.mark.parametrize("mode", ["buffer", "file"])
def test_4a_cpu_nested_clones_and_hibernate_clone(tmp_path: Path, mode: str):
    plan_path = _export_stateful_const_plan(tmp_path / f"nested_{mode}.otplan")
    source = plan_path.read_bytes() if mode == "buffer" else plan_path

    p = OTPlanSession(source, device="cpu")
    c1 = p.clone_workspace()
    c2 = c1.clone_workspace()

    # Hibernating sibling c1 (including madvise MADV_DONTNEED on file-backed mmap)
    # must leave active p and c2 bit-exact.
    c1.hibernate()
    assert c1.is_hibernated is True
    x1 = np.full((2, 4), 3.0, dtype=np.float32)
    np.testing.assert_allclose(p.run(x1).data, x1 + _W_ADD + _B_ADD, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(c2.run(x1).data, x1 + _W_ADD + _B_ADD, rtol=0.0, atol=1e-6)

    # Close p -> wake & run c1 -> close c1 -> c2 remains sole survivor.
    p.close()
    c1.wake(prefetch=True)
    np.testing.assert_allclose(c1.run(x1).data, x1 + _W_ADD + _B_ADD, rtol=0.0, atol=1e-6)
    c1.close()

    x2 = np.full((2, 4), -2.0, dtype=np.float32)
    np.testing.assert_allclose(
        c2.run(x2).data,
        (x1 + _W_ADD) + (x2 + _W_ADD) + _B_ADD,
        rtol=0.0,
        atol=1e-6,
    )
    c2.hibernate()
    c2.wake(prefetch=True)
    np.testing.assert_allclose(c2.run_dynamic(x1).data, x1 + _W_ADD + _B_ADD, rtol=0.0, atol=1e-6)
    c2.close()

    # Cloning a hibernated parent auto-wakes parent and shares weights safely.
    p2 = OTPlanSession(source, device="cpu")
    p2.hibernate()
    assert p2.is_hibernated is True
    c3 = p2.clone_workspace()
    assert p2.is_hibernated is False
    p2.close()
    np.testing.assert_allclose(c3.run(x1).data, x1 + _W_ADD + _B_ADD, rtol=0.0, atol=1e-6)
    c3.close()


def _make_corrupt_slot_ndim_plan(valid_bytes: bytes) -> bytes:
    """Corrupt slot 0 ndim to 99 so otplan_parse_internal fails AFTER sw & const_blob setup."""
    buf = bytearray(valid_bytes)
    (
        _magic,
        _ver,
        _flags,
        num_slots,
        _num_steps,
        num_inputs,
        num_outputs,
        num_arenas,
        _reserved,
        _const_bytes,
        _total_arena,
        _unpooled,
    ) = struct.unpack_from("<8sIIIIIIIIQQQ", buf, 0)
    assert num_slots > 0
    # Header (64) + IO descs (120 each) + arena caps (8 each) -> slot table starts here.
    slot_tbl_off = 64 + (num_inputs + num_outputs) * 120 + num_arenas * 8
    # OTPlanSlotDesc: int32 dtype (0), int32 ndim (4), int32 shape[8] (8), ...
    struct.pack_into("<i", buf, slot_tbl_off + 4, 99)
    return bytes(buf)


def _make_corrupt_const_offset_plan(valid_bytes: bytes) -> bytes:
    """Corrupt the first CONSTANT_BLOB slot's const_offset past const_blob_bytes."""
    buf = bytearray(valid_bytes)
    (
        _magic,
        _ver,
        _flags,
        num_slots,
        _num_steps,
        num_inputs,
        num_outputs,
        num_arenas,
        _reserved,
        const_bytes,
        _total_arena,
        _unpooled,
    ) = struct.unpack_from("<8sIIIIIIIIQQQ", buf, 0)
    assert const_bytes > 0
    slot_tbl_off = 64 + (num_inputs + num_outputs) * 120 + num_arenas * 8
    patched = False
    for s in range(num_slots):
        off = slot_tbl_off + s * 72
        # OTPlanSlotDesc: storage_kind is int32 at offset 56; const_offset is uint64 at offset 64.
        storage_kind = struct.unpack_from("<i", buf, off + 56)[0]
        if storage_kind == 1:  # OTPLAN_STORAGE_CONSTANT_BLOB
            struct.pack_into("<Q", buf, off + 64, const_bytes + 64)
            patched = True
            break
    assert patched, "Expected at least one CONSTANT_BLOB slot"
    return bytes(buf)


def test_4a_native_c_asan_ubsan_lsan_shared_weights_lifetime(tmp_path: Path):
    """Standalone pure-C ASan+UBSan+LSan (detect_leaks=1) verification of BUG-04A."""
    gcc = shutil.which("gcc")
    if not gcc:
        pytest.skip("gcc not found for standalone native C ASan+UBSan+LSan test")

    asan_so = _ensure_tensor_ops_asan(tmp_path)

    plan_path = _export_stateful_const_plan(tmp_path / "native_stateful.otplan")
    zero_const_path = _export_zero_const_relu_plan(tmp_path / "native_zero_const.otplan")
    valid_bytes = plan_path.read_bytes()

    corrupt_ndim_path = tmp_path / "corrupt_ndim.otplan"
    corrupt_ndim_path.write_bytes(_make_corrupt_slot_ndim_plan(valid_bytes))

    corrupt_const_off_path = tmp_path / "corrupt_const_off.otplan"
    corrupt_const_off_path.write_bytes(_make_corrupt_const_offset_plan(valid_bytes))

    harness_c = tmp_path / "bug04a_native_asan_lsan.c"
    harness_bin = tmp_path / "bug04a_native_asan_lsan"
    harness_c.write_text(
        r'''
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include "tensor_ops/internal/otplan_ctx.h"

static size_t g_watch_munmap_len = 0;
static int g_watch_munmap_calls = 0;

int munmap(void* addr, size_t len) {
    typedef int (*real_munmap_fn)(void*, size_t);
    static real_munmap_fn real_fn = NULL;
    if (!real_fn) {
        void* sym = dlsym(RTLD_NEXT, "munmap");
        memcpy(&real_fn, &sym, sizeof(real_fn));
    }
    if (g_watch_munmap_len > 0 && len == g_watch_munmap_len) {
        __atomic_fetch_add(&g_watch_munmap_calls, 1, __ATOMIC_SEQ_CST);
    }
    return real_fn(addr, len);
}

static void reset_munmap_watch(size_t watch_len) {
    g_watch_munmap_len = watch_len;
    __atomic_store_n(&g_watch_munmap_calls, 0, __ATOMIC_SEQ_CST);
}

static int get_munmap_calls(void) {
    return __atomic_load_n(&g_watch_munmap_calls, __ATOMIC_SEQ_CST);
}

static int32_t get_sw_refcount(const void* handle) {
    const OTPlanContext* ctx = (const OTPlanContext*)handle;
    if (!ctx || !ctx->shared_weights) return -1;
    return __atomic_load_n(&ctx->shared_weights->refcount, __ATOMIC_ACQUIRE);
}

static uint8_t* read_entire_file(const char* path, size_t* out_size) {
    FILE* fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    if (!buf) { fclose(fp); return NULL; }
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) { free(buf); fclose(fp); return NULL; }
    fclose(fp);
    *out_size = (size_t)sz;
    return buf;
}

static const float kW[8] = {1.5f, -2.25f, 3.75f, 4.125f, -5.5f, 6.0f, -7.25f, 8.5f};
static const float kB[8] = {0.25f, 0.5f, 0.75f, 1.0f, -0.25f, -0.5f, -0.75f, -1.0f};

static int run_and_check_step(void* h, float x_val, float prev_state[8], const char* tag) {
    float in_buf[8];
    float out_buf[8];
    for (int i = 0; i < 8; ++i) in_buf[i] = x_val;
    const void* ins[1] = {in_buf};
    void* outs[1] = {out_buf};
    if (!otplan_execute(h, ins, outs)) {
        fprintf(stderr, "FAIL %s: otplan_execute returned 0\n", tag);
        return 0;
    }
    for (int i = 0; i < 8; ++i) {
        float new_state = prev_state[i] + x_val + kW[i];
        float expected = new_state + kB[i];
        if (fabsf(out_buf[i] - expected) > 1e-5f) {
            fprintf(stderr, "FAIL %s: idx %d got %.6f expected %.6f\n", tag, i, out_buf[i], expected);
            return 0;
        }
        prev_state[i] = new_state;
    }
    return 1;
}

static int run_and_check_step_dynamic(void* h, float x_val, float prev_state[8], const char* tag) {
    float in_buf[8];
    float out_buf[8];
    for (int i = 0; i < 8; ++i) in_buf[i] = x_val;
    const void* ins[1] = {in_buf};
    const int in_ndims[1] = {2};
    const int in_shape0[2] = {2, 4};
    const int* in_shapes[1] = {in_shape0};
    void* outs[1] = {out_buf};
    int out_ndims[1] = {0};
    int out_shape0[8] = {0};
    int* out_shapes[1] = {out_shape0};
    size_t out_nbytes[1] = {0};
    if (!otplan_execute_dynamic(h, ins, in_ndims, in_shapes, outs, out_ndims, out_shapes, out_nbytes)) {
        fprintf(stderr, "FAIL %s: otplan_execute_dynamic returned 0\n", tag);
        return 0;
    }
    if (out_ndims[0] != 2 || out_shape0[0] != 2 || out_shape0[1] != 4 || out_nbytes[0] != 32U) {
        fprintf(stderr, "FAIL %s: unexpected dynamic meta nd=%d shp=[%d,%d] nb=%zu\n",
                tag, out_ndims[0], out_shape0[0], out_shape0[1], out_nbytes[0]);
        return 0;
    }
    for (int i = 0; i < 8; ++i) {
        float new_state = prev_state[i] + x_val + kW[i];
        float expected = new_state + kB[i];
        if (fabsf(out_buf[i] - expected) > 1e-5f) {
            fprintf(stderr, "FAIL %s: idx %d got %.6f expected %.6f\n", tag, i, out_buf[i], expected);
            return 0;
        }
        prev_state[i] = new_state;
    }
    return 1;
}

static void* load_plan(int use_file, const char* path, const uint8_t* raw, size_t raw_sz) {
    return use_file ? otplan_load_file(path) : otplan_load_buffer(raw, raw_sz);
}

static int test_lifecycle_mode(int use_file, const char* path, const uint8_t* raw, size_t raw_sz) {
    const char* mode = use_file ? "file" : "buffer";
    size_t watch_sz = use_file ? raw_sz : 0;

    /* 1. Parent closes first -> child executes -> child closes. */
    reset_munmap_watch(watch_sz);
    void* p = load_plan(use_file, path, raw, raw_sz);
    if (!p || get_sw_refcount(p) != 1) { fprintf(stderr, "FAIL %s 1a\n", mode); return 0; }
    void* c = otplan_clone_workspace(p);
    if (!c || get_sw_refcount(p) != 2 || get_sw_refcount(c) != 2) { fprintf(stderr, "FAIL %s 1b\n", mode); return 0; }
    if (otplan_is_mmapped(c) != use_file) { fprintf(stderr, "FAIL %s 1c is_mmapped\n", mode); return 0; }
    float st_p[8] = {0}, st_c[8] = {0};
    if (!run_and_check_step(p, 1.0f, st_p, "1p")) return 0;
    otplan_destroy(p);
    if (get_sw_refcount(c) != 1 || get_munmap_calls() != 0) {
        fprintf(stderr, "FAIL %s 1d ref=%d munmap=%d\n", mode, get_sw_refcount(c), get_munmap_calls());
        return 0;
    }
    if (!run_and_check_step(c, 2.0f, st_c, "1c_step1")) return 0;
    if (!run_and_check_step_dynamic(c, -3.0f, st_c, "1c_step2_dyn")) return 0;
    otplan_destroy(c);
    if (get_munmap_calls() != (use_file ? 1 : 0)) {
        fprintf(stderr, "FAIL %s 1e munmap=%d\n", mode, get_munmap_calls());
        return 0;
    }

    /* 2. Child closes first -> parent executes -> parent closes. */
    reset_munmap_watch(watch_sz);
    p = load_plan(use_file, path, raw, raw_sz);
    c = otplan_clone_workspace(p);
    if (!p || !c || get_sw_refcount(p) != 2) { fprintf(stderr, "FAIL %s 2a\n", mode); return 0; }
    memset(st_p, 0, sizeof(st_p));
    memset(st_c, 0, sizeof(st_c));
    if (!run_and_check_step(c, 4.0f, st_c, "2c")) return 0;
    otplan_destroy(c);
    if (get_sw_refcount(p) != 1 || get_munmap_calls() != 0) { fprintf(stderr, "FAIL %s 2b\n", mode); return 0; }
    if (!run_and_check_step(p, -1.5f, st_p, "2p")) return 0;
    otplan_destroy(p);
    if (get_munmap_calls() != (use_file ? 1 : 0)) { fprintf(stderr, "FAIL %s 2c\n", mode); return 0; }

    /* 3. Multi-child state isolation after parent closes. */
    reset_munmap_watch(watch_sz);
    p = load_plan(use_file, path, raw, raw_sz);
    void* c1 = otplan_clone_workspace(p);
    void* c2 = otplan_clone_workspace(p);
    if (!p || !c1 || !c2 || get_sw_refcount(p) != 3) { fprintf(stderr, "FAIL %s 3a\n", mode); return 0; }
    otplan_destroy(p);
    if (get_sw_refcount(c1) != 2 || get_munmap_calls() != 0) { fprintf(stderr, "FAIL %s 3b\n", mode); return 0; }
    float st1[8] = {0}, st2[8] = {0};
    if (!run_and_check_step(c1, 1.0f, st1, "3c1_1")) return 0;
    if (!run_and_check_step(c2, -7.0f, st2, "3c2_1")) return 0;
    if (!run_and_check_step(c1, 3.0f, st1, "3c1_2")) return 0;
    otplan_destroy(c1);
    if (get_sw_refcount(c2) != 1 || get_munmap_calls() != 0) { fprintf(stderr, "FAIL %s 3c\n", mode); return 0; }
    if (!run_and_check_step(c2, 2.5f, st2, "3c2_2")) return 0;
    otplan_destroy(c2);
    if (get_munmap_calls() != (use_file ? 1 : 0)) { fprintf(stderr, "FAIL %s 3d\n", mode); return 0; }

    /* 4. Nested clone p -> c1 -> c2, close p & c1, hibernate & wake c2, run c2, close c2. */
    reset_munmap_watch(watch_sz);
    p = load_plan(use_file, path, raw, raw_sz);
    c1 = otplan_clone_workspace(p);
    c2 = otplan_clone_workspace(c1);
    if (!p || !c1 || !c2 || get_sw_refcount(c2) != 3) { fprintf(stderr, "FAIL %s 4a\n", mode); return 0; }
    otplan_destroy(p);
    if (get_sw_refcount(c2) != 2 || get_munmap_calls() != 0) { fprintf(stderr, "FAIL %s 4b\n", mode); return 0; }
    otplan_destroy(c1);
    if (get_sw_refcount(c2) != 1 || get_munmap_calls() != 0) { fprintf(stderr, "FAIL %s 4c\n", mode); return 0; }
    memset(st2, 0, sizeof(st2));
    if (!run_and_check_step(c2, 6.0f, st2, "4c2_pre_hib")) return 0;
    if (!otplan_hibernate(c2) || !otplan_is_hibernated(c2)) { fprintf(stderr, "FAIL %s 4d\n", mode); return 0; }
    if (get_munmap_calls() != 0) { fprintf(stderr, "FAIL %s 4e munmap on hibernate\n", mode); return 0; }
    if (!otplan_wake(c2, 1) || otplan_is_hibernated(c2)) { fprintf(stderr, "FAIL %s 4f\n", mode); return 0; }
    memset(st2, 0, sizeof(st2));
    if (!run_and_check_step(c2, -2.5f, st2, "4c2_post_wake")) return 0;
    otplan_destroy(c2);
    if (get_munmap_calls() != (use_file ? 1 : 0)) { fprintf(stderr, "FAIL %s 4g\n", mode); return 0; }

    /* 5. Mid-clone allocation failure rollback at L63, L87, and L110. */
    reset_munmap_watch(watch_sz);
    p = load_plan(use_file, path, raw, raw_sz);
    OTPlanContext* bp = (OTPlanContext*)p;
    if (!bp || bp->num_arena_buffers == 0 || bp->num_state_bindings == 0) {
        fprintf(stderr, "FAIL %s 5_precond\n", mode);
        return 0;
    }

    /* 5a: L63 calloc(num_state_bindings, ...) failure */
    {
        uint32_t saved_nsb = bp->num_state_bindings;
        bp->num_state_bindings = 0x7FFFFFFFU;
        void* bad = otplan_clone_workspace(p);
        bp->num_state_bindings = saved_nsb;
        if (bad != NULL || get_sw_refcount(p) != 1 || get_munmap_calls() != 0) {
            fprintf(stderr, "FAIL %s 5a L63 bad=%p ref=%d munmap=%d\n",
                    mode, bad, get_sw_refcount(p), get_munmap_calls());
            return 0;
        }
    }

    /* 5b: L87 p13_alloc64(arena_caps[last]) failure (frees any earlier arenas too) */
    {
        uint32_t last_a = bp->num_arena_buffers - 1U;
        size_t saved_cap = bp->arena_caps[last_a];
        bp->arena_caps[last_a] = ((size_t)1 << 44);
        void* bad = otplan_clone_workspace(p);
        bp->arena_caps[last_a] = saved_cap;
        if (bad != NULL || get_sw_refcount(p) != 1 || get_munmap_calls() != 0) {
            fprintf(stderr, "FAIL %s 5b L87 bad=%p ref=%d munmap=%d\n",
                    mode, bad, get_sw_refcount(p), get_munmap_calls());
            return 0;
        }
    }

    /* 5c: L110 p13_alloc64(states[0].cap_bytes) failure */
    {
        size_t saved_scap = bp->states[0].cap_bytes;
        bp->states[0].cap_bytes = ((size_t)1 << 44);
        void* bad = otplan_clone_workspace(p);
        bp->states[0].cap_bytes = saved_scap;
        if (bad != NULL || get_sw_refcount(p) != 1 || get_munmap_calls() != 0) {
            fprintf(stderr, "FAIL %s 5c L110 bad=%p ref=%d munmap=%d\n",
                    mode, bad, get_sw_refcount(p), get_munmap_calls());
            return 0;
        }
    }

    /* Parent must remain intact and executable after all 3 failed clones. */
    memset(st_p, 0, sizeof(st_p));
    if (!run_and_check_step(p, 9.0f, st_p, "5_parent_after_rollbacks")) return 0;
    otplan_destroy(p);
    if (get_munmap_calls() != (use_file ? 1 : 0)) {
        fprintf(stderr, "FAIL %s 5d final munmap=%d\n", mode, get_munmap_calls());
        return 0;
    }

    return 1;
}

static int test_parse_failure_munmap_and_leaks(const char* path, const char* tag) {
    size_t sz = 0;
    uint8_t* raw = read_entire_file(path, &sz);
    if (!raw) { fprintf(stderr, "FAIL %s: read_entire_file\n", tag); return 0; }

    /* File mode: must fail parse AFTER sw allocation and call munmap EXACTLY once. */
    reset_munmap_watch(sz);
    void* hf = otplan_load_file(path);
    int mc = get_munmap_calls();
    if (hf != NULL || mc != 1) {
        fprintf(stderr, "FAIL %s file: handle=%p munmap_calls=%d (expected NULL, 1)\n", tag, hf, mc);
        free(raw);
        return 0;
    }

    /* Buffer mode: must fail parse AFTER heap const_blob copy and leak 0 bytes (verified by LSan). */
    reset_munmap_watch(sz);
    void* hb = otplan_load_buffer(raw, sz);
    if (hb != NULL || get_munmap_calls() != 0) {
        fprintf(stderr, "FAIL %s buffer: handle=%p munmap_calls=%d\n", tag, hb, get_munmap_calls());
        free(raw);
        return 0;
    }

    free(raw);
    return 1;
}

static int test_zero_const_blob_file_clone(const char* path) {
    size_t sz = 0;
    uint8_t* raw = read_entire_file(path, &sz);
    if (!raw) { fprintf(stderr, "FAIL zero_const: read_entire_file\n"); return 0; }
    free(raw);

    reset_munmap_watch(sz);
    void* p = otplan_load_file(path);
    if (!p || ((OTPlanContext*)p)->const_blob_bytes != 0 || get_sw_refcount(p) != 1) {
        fprintf(stderr, "FAIL zero_const: load\n");
        return 0;
    }
    void* c = otplan_clone_workspace(p);
    if (!c || get_sw_refcount(c) != 2) { fprintf(stderr, "FAIL zero_const: clone\n"); return 0; }
    otplan_destroy(p);
    if (get_sw_refcount(c) != 1 || get_munmap_calls() != 0) {
        fprintf(stderr, "FAIL zero_const: after parent destroy ref=%d munmap=%d\n",
                get_sw_refcount(c), get_munmap_calls());
        return 0;
    }
    float in_buf[8] = {-4.0f, 2.0f, -1.5f, 3.5f, 0.0f, -0.25f, 7.0f, -9.0f};
    float out_buf[8] = {0};
    const void* ins[1] = {in_buf};
    void* outs[1] = {out_buf};
    if (!otplan_execute(c, ins, outs)) { fprintf(stderr, "FAIL zero_const: exec\n"); return 0; }
    for (int i = 0; i < 8; ++i) {
        float exp_v = in_buf[i] > 0.0f ? in_buf[i] : 0.0f;
        if (fabsf(out_buf[i] - exp_v) > 1e-6f) {
            fprintf(stderr, "FAIL zero_const: idx %d got %.6f exp %.6f\n", i, out_buf[i], exp_v);
            return 0;
        }
    }
    otplan_destroy(c);
    if (get_munmap_calls() != 1) {
        fprintf(stderr, "FAIL zero_const: final munmap=%d\n", get_munmap_calls());
        return 0;
    }
    return 1;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <valid_plan> <corrupt_ndim> <corrupt_const_off> <zero_const>\n", argv[0]);
        return 2;
    }
    size_t raw_sz = 0;
    uint8_t* raw = read_entire_file(argv[1], &raw_sz);
    if (!raw) { fprintf(stderr, "Failed to read %s\n", argv[1]); return 3; }

    int ok = 1;
    ok = ok && test_lifecycle_mode(0, argv[1], raw, raw_sz);
    ok = ok && test_lifecycle_mode(1, argv[1], raw, raw_sz);
    ok = ok && test_parse_failure_munmap_and_leaks(argv[2], "corrupt_ndim");
    ok = ok && test_parse_failure_munmap_and_leaks(argv[3], "corrupt_const_off");
    ok = ok && test_zero_const_blob_file_clone(argv[4]);
    free(raw);

    if (!ok) return 1;
    printf("BUG04A_NATIVE_ASAN_UBSAN_LSAN_PASS\n");
    return 0;
}
''',
        encoding="utf-8",
    )

    compile_cmd = [
        gcc,
        "-O1",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fsanitize=address,undefined",
        "-fno-omit-frame-pointer",
        f"-I{REPO_ROOT}",
        str(harness_c),
        str(asan_so),
        f"-Wl,-rpath,{asan_so.parent}",
        "-ldl",
        "-lm",
        "-o",
        str(harness_bin),
    ]
    cproc = subprocess.run(
        compile_cmd,
        cwd=str(REPO_ROOT),
        env=_clean_native_env(),
        capture_output=True,
        text=True,
    )
    assert cproc.returncode == 0, f"Native C harness compile failed:\n{cproc.stderr}"

    run_env = _clean_native_env()
    run_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1:allocator_may_return_null=1"
    run_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"

    rproc = subprocess.run(
        [
            str(harness_bin),
            str(plan_path),
            str(corrupt_ndim_path),
            str(corrupt_const_off_path),
            str(zero_const_path),
        ],
        cwd=str(tmp_path),
        env=run_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert rproc.returncode == 0, (
        f"Native ASan+UBSan+LSan harness failed (rc={rproc.returncode}):\n"
        f"STDOUT:\n{rproc.stdout}\nSTDERR:\n{rproc.stderr}"
    )
    assert "BUG04A_NATIVE_ASAN_UBSAN_LSAN_PASS" in rproc.stdout


def test_4a_native_c_shared_weights_release_hook_exact_once(tmp_path: Path):
    """Direct unit test of otplan_shared_weights.h proving release fires strictly once at 1->0."""
    gcc = shutil.which("gcc")
    if not gcc:
        pytest.skip("gcc not found for otplan_shared_weights.h release-hook unit test")

    dummy_file = tmp_path / "dummy_mmap.bin"
    dummy_file.write_bytes(b"OTPLAN_MMAP_TEST" * 256)

    unit_c = tmp_path / "test_sw_release_hook.c"
    unit_bin = tmp_path / "test_sw_release_hook"
    unit_c.write_text(
        r'''
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define OTPLAN_SW_ON_RELEASE_HOOK
#include "tensor_ops/internal/otplan_shared_weights.h"

static int g_release_hook_calls = 0;
static const OTPlanSharedWeights* g_last_released_sw = NULL;
static size_t g_watch_munmap_len = 0;
static int g_watch_munmap_calls = 0;

void otplan_sw_on_release_hook(const OTPlanSharedWeights* sw) {
    g_release_hook_calls++;
    g_last_released_sw = sw;
}

int munmap(void* addr, size_t len) {
    typedef int (*real_munmap_fn)(void*, size_t);
    static real_munmap_fn real_fn = NULL;
    if (!real_fn) {
        void* sym = dlsym(RTLD_NEXT, "munmap");
        memcpy(&real_fn, &sym, sizeof(real_fn));
    }
    if (g_watch_munmap_len > 0 && len == g_watch_munmap_len) {
        g_watch_munmap_calls++;
    }
    return real_fn(addr, len);
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;

    /* 1. NULL safety */
    if (otplan_sw_retain(NULL) != NULL) return 10;
    otplan_sw_attach_mmap(NULL, (void*)0x1000, 4096);
    otplan_sw_release(NULL);
    if (g_release_hook_calls != 0) return 11;

    /* 2. Heap-owned const_blob: retain 1->2->3, release 3->2->1->0 (hook fires once at 1->0). */
    OTPlanSharedWeights* sw1 = otplan_sw_create(128);
    if (!sw1 || __atomic_load_n(&sw1->refcount, __ATOMIC_ACQUIRE) != 1) return 20;
    sw1->const_blob = (uint8_t*)calloc(1, 128);
    if (!sw1->const_blob) return 21;
    sw1->owns_const_blob = 1;

    if (otplan_sw_retain(sw1) != sw1) return 22;
    if (otplan_sw_retain(sw1) != sw1) return 23;
    if (__atomic_load_n(&sw1->refcount, __ATOMIC_ACQUIRE) != 3) return 24;

    otplan_sw_release(sw1);
    if (g_release_hook_calls != 0 || __atomic_load_n(&sw1->refcount, __ATOMIC_ACQUIRE) != 2) return 25;
    otplan_sw_release(sw1);
    if (g_release_hook_calls != 0 || __atomic_load_n(&sw1->refcount, __ATOMIC_ACQUIRE) != 1) return 26;
    otplan_sw_release(sw1);
    if (g_release_hook_calls != 1 || g_last_released_sw != sw1) return 27;

    /* 3. Real file-backed mmap: release fires hook and munmap strictly once on final holder. */
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) return 30;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return 31; }
    size_t msz = (size_t)st.st_size;
    void* mptr = mmap(NULL, msz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mptr == MAP_FAILED) return 32;

    g_watch_munmap_len = msz;
    g_watch_munmap_calls = 0;
    g_release_hook_calls = 0;

    OTPlanSharedWeights* sw2 = otplan_sw_create(msz);
    if (!sw2) { munmap(mptr, msz); return 33; }
    otplan_sw_attach_mmap(sw2, mptr, msz);
    otplan_sw_retain(sw2);
    otplan_sw_release(sw2);
    if (g_release_hook_calls != 0 || g_watch_munmap_calls != 0) return 34;
    otplan_sw_release(sw2);
    if (g_release_hook_calls != 1 || g_watch_munmap_calls != 1 || g_last_released_sw != sw2) return 35;

    printf("BUG04A_SW_RELEASE_HOOK_PASS\n");
    return 0;
}
''',
        encoding="utf-8",
    )

    cproc = subprocess.run(
        [
            gcc,
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            f"-I{REPO_ROOT}",
            str(unit_c),
            "-ldl",
            "-o",
            str(unit_bin),
        ],
        cwd=str(REPO_ROOT),
        env=_clean_native_env(),
        capture_output=True,
        text=True,
    )
    assert cproc.returncode == 0, f"Release-hook unit compile failed:\n{cproc.stderr}"

    run_env = _clean_native_env()
    run_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
    run_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    rproc = subprocess.run(
        [str(unit_bin), str(dummy_file)],
        cwd=str(tmp_path),
        env=run_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert rproc.returncode == 0, (
        f"Release-hook unit failed (rc={rproc.returncode}):\n"
        f"STDOUT:\n{rproc.stdout}\nSTDERR:\n{rproc.stderr}"
    )
    assert "BUG04A_SW_RELEASE_HOOK_PASS" in rproc.stdout



# === Section 4B: C++ Dynamic Library Lifetime & Python Keepalive Cleanup ===

def _find_cpp20_compiler() -> str:
    env_cxx = os.environ.get("CXX", "").strip()
    candidates = [c for c in (env_cxx, "g++-13", "g++-12", "g++-11", "g++-10", "g++", "clang++") if c]
    seen: set[str] = set()
    for cand in candidates:
        exe = shutil.which(cand)
        if not exe or exe in seen:
            continue
        seen.add(exe)
        probe = subprocess.run(
            [exe, "-std=c++20", "-x", "c++", "-", "-fsyntax-only"],
            input="#include <bit>\n#include <memory>\nint main(){return std::has_single_bit(8u)?0:1;}\n",
            env=_clean_native_env(),
            capture_output=True,
            text=True,
        )
        if probe.returncode == 0:
            return exe
    pytest.skip("No C++20-capable compiler found for BUG-04B standalone C++ tests")


def test_bug04b_cpp_session_raii_and_dlclose_order_mock_so(tmp_path: Path):
    # Verify ot::Session shared ApiHolder RAII, exact dlclose ordering, and 0 LSan leaks.
    gcc = shutil.which("gcc")
    if not gcc:
        pytest.skip("gcc not found")
    cxx = _find_cpp20_compiler()

    mock_c = tmp_path / "mock_otplan.c"
    mock_so = tmp_path / "libmock_otplan.so"
    mock_unmap_so = tmp_path / "libmock_otplan_unmap.so"
    driver_cpp = tmp_path / "test_bug04b_raii.cpp"
    driver_bin = tmp_path / "test_bug04b_raii"
    evt_log = tmp_path / "events.log"

    mock_c.write_text(
        r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct MockHandle {
    int id;
    int alive;
} MockHandle;

static int g_next_id = 1;
static int g_uma_enabled = 0;

static void log_evt(const char* evt, int id) {
    const char* p = getenv("MOCK_OTPLAN_LOG");
    if (!p || !p[0]) return;
    FILE* f = fopen(p, "a");
    if (!f) return;
    if (id >= 0) fprintf(f, "%s:%d\n", evt, id);
    else fprintf(f, "%s\n", evt);
    fclose(f);
}

__attribute__((destructor))
static void mock_so_unload(void) {
    log_evt("SO_UNLOAD", -1);
}

void* otplan_load_file(const char* path) {
    if (!path || strcmp(path, "FAIL") == 0) {
        log_evt("LOAD_FILE_FAIL", -1);
        return NULL;
    }
    MockHandle* h = (MockHandle*)calloc(1, sizeof(MockHandle));
    h->id = g_next_id++;
    h->alive = 1;
    log_evt("LOAD_FILE", h->id);
    return h;
}

void* otplan_load_buffer(const void* data, size_t size) {
    if (!data || size == 0 || (size >= 4 && memcmp(data, "FAIL", 4) == 0)) {
        log_evt("LOAD_BUFFER_FAIL", -1);
        return NULL;
    }
    MockHandle* h = (MockHandle*)calloc(1, sizeof(MockHandle));
    h->id = g_next_id++;
    h->alive = 1;
    log_evt("LOAD_BUFFER", h->id);
    return h;
}

void* otplan_clone_workspace(const void* base_handle) {
    const MockHandle* b = (const MockHandle*)base_handle;
    if (!b || !b->alive) return NULL;
    MockHandle* c = (MockHandle*)calloc(1, sizeof(MockHandle));
    c->id = g_next_id++;
    c->alive = 1;
    log_evt("CLONE", c->id);
    return c;
}

int otplan_workspace_clone_holds_weights(void) { return 1; }

void otplan_destroy(void* handle) {
    MockHandle* h = (MockHandle*)handle;
    if (!h) return;
    log_evt("DESTROY", h->id);
    h->alive = 0;
    free(h);
}

int otplan_num_inputs(const void* handle) { (void)handle; return 1; }
int otplan_num_outputs(const void* handle) { (void)handle; return 1; }
int otplan_num_steps(const void* handle) { (void)handle; return 1; }
size_t otplan_arena_bytes(const void* handle) { (void)handle; return 16; }
size_t otplan_unpooled_bytes(const void* handle) { (void)handle; return 0; }
const char* otplan_input_name(const void* handle, int idx) { (void)handle; (void)idx; return "x"; }
const char* otplan_output_name(const void* handle, int idx) { (void)handle; (void)idx; return "y"; }

int otplan_input_meta(const void* handle, int idx, int* dtype, int* ndim, int* shape, size_t* nbytes) {
    (void)handle; (void)idx;
    if (dtype) *dtype = 4;
    if (ndim) *ndim = 1;
    if (shape) shape[0] = 1;
    if (nbytes) *nbytes = sizeof(float);
    return 1;
}

int otplan_output_meta(const void* handle, int idx, int* dtype, int* ndim, int* shape, size_t* nbytes) {
    (void)handle; (void)idx;
    if (dtype) *dtype = 4;
    if (ndim) *ndim = 1;
    if (shape) shape[0] = 1;
    if (nbytes) *nbytes = sizeof(float);
    return 1;
}

int otplan_execute(void* handle, const void* const* inputs, void* const* outputs) {
    MockHandle* h = (MockHandle*)handle;
    if (!h || !h->alive || !inputs || !outputs || !inputs[0] || !outputs[0]) return 0;
    float v = *(const float*)inputs[0];
    *(float*)outputs[0] = v + (float)h->id;
    log_evt("EXECUTE", h->id);
    return 1;
}

void cuda_backend_set_uma_zero_copy(int enable) { g_uma_enabled = enable ? 1 : 0; }
int cuda_backend_get_uma_zero_copy(void) { return g_uma_enabled; }
size_t cuda_backend_uma_zero_copy_hits(void) { return 42; }
''',
        encoding="utf-8",
    )

    for so_out in (mock_so, mock_unmap_so):
        res = subprocess.run(
            [gcc, "-O2", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror", str(mock_c), "-o", str(so_out)],
            env=_clean_native_env(),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Mock .so compile failed:\n{res.stderr}"

    driver_cpp.write_text(
        r'''
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include "otplan_cpp.hpp"

extern "C" int __real_dlclose(void* handle);
extern "C" int __wrap_dlclose(void* handle) {
    const char* p = std::getenv("MOCK_OTPLAN_LOG");
    if (p && p[0]) {
        FILE* f = std::fopen(p, "a");
        if (f) {
            std::fprintf(f, "DLCLOSE\n");
            std::fclose(f);
        }
    }
    return __real_dlclose(handle);
}

static std::vector<std::string> read_events(const std::string& path) {
    std::vector<std::string> evts;
    std::ifstream ifs(path);
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty()) evts.push_back(line);
    }
    return evts;
}

static void clear_log(const std::string& path) {
    std::ofstream ofs(path, std::ios::trunc);
}

static void expect_eq(const std::vector<std::string>& got, const std::vector<std::string>& want, const char* tag) {
    if (got != want) {
        std::cerr << "[" << tag << "] EVENT MISMATCH!\nGot:\n";
        for (const auto& s : got) std::cerr << "  " << s << "\n";
        std::cerr << "Want:\n";
        for (const auto& s : want) std::cerr << "  " << s << "\n";
        std::exit(1);
    }
}

static float run_one(ot::Session& sess, float x) {
    float y = 0.0f;
    const void* ins[1] = {&x};
    void* outs[1] = {&y};
    sess.run(std::span<const void* const>(ins, 1), std::span<void* const>(outs, 1));
    return y;
}

static void move_self_helper(ot::Session& a, ot::Session& b) {
    a = std::move(b);
}

int main(int argc, char** argv) {
    assert(argc == 4);
    std::string so_path = argv[1];
    std::string so_unmap_path = argv[2];
    std::string log_path = argv[3];
    setenv("MOCK_OTPLAN_LOG", log_path.c_str(), 1);

    // 1. Nested clone + parent destroy first: DLCLOSE strictly AFTER last DESTROY
    clear_log(log_path);
    {
        auto parent = std::make_unique<ot::Session>("ok.otplan", so_path, true);
        assert(parent->uma_zero_copy_enabled());
        assert(parent->uma_zero_copy_hits() == 42);
        ot::Session c1 = parent->clone_workspace();
        ot::Session c2 = c1.clone_workspace();
        parent.reset();

        assert(c1.uma_zero_copy_enabled());
        assert(c1.uma_zero_copy_hits() == 42);
        assert(c1.raw_api().execute != nullptr);
        assert(run_one(c1, 10.0f) == 12.0f);
        {
            ot::Session tmp(std::move(c1));
            assert(c1.raw_handle() == nullptr);
            assert(c1.raw_api().destroy == nullptr);
        }
        assert(run_one(c2, 20.0f) == 23.0f);
    }
    expect_eq(read_events(log_path), {
        "LOAD_FILE:1", "CLONE:2", "CLONE:3",
        "DESTROY:1", "EXECUTE:2", "DESTROY:2", "EXECUTE:3", "DESTROY:3",
        "DLCLOSE",
    }, "clone_dlclose_order");

    // 2. Constructor failures (missing .so, load_file fail, load_buffer fail)
    clear_log(log_path);
    bool threw = false;
    try { ot::Session bad("ok.otplan", "/nonexistent/libnope_bug04b.so"); }
    catch (const std::runtime_error&) { threw = true; }
    assert(threw);
    expect_eq(read_events(log_path), {}, "ctor_fail_missing_so");

    clear_log(log_path);
    threw = false;
    try { ot::Session bad("FAIL", so_path); }
    catch (const std::runtime_error&) { threw = true; }
    assert(threw);
    expect_eq(read_events(log_path), {"LOAD_FILE_FAIL", "DLCLOSE"}, "ctor_fail_load_file");

    clear_log(log_path);
    threw = false;
    const uint8_t bad_bytes[4] = {'F', 'A', 'I', 'L'};
    try { ot::Session bad(std::span<const uint8_t>(bad_bytes, 4), so_path); }
    catch (const std::runtime_error&) { threw = true; }
    assert(threw);
    expect_eq(read_events(log_path), {"LOAD_BUFFER_FAIL", "DLCLOSE"}, "ctor_fail_load_buffer");

    // 3. Move ctor, self-move, and move-assignment over live session
    clear_log(log_path);
    {
        const uint8_t ok_bytes[4] = {'O', 'K', '0', '1'};
        ot::Session s1(std::span<const uint8_t>(ok_bytes, 4), so_path);
        ot::Session s2(std::move(s1));
        assert(s1.raw_handle() == nullptr);
        assert(s1.raw_api().execute == nullptr);
        float y_a = run_one(s2, 1.0f);
        assert(y_a > 1.0f);
        move_self_helper(s2, s2);
        assert(run_one(s2, 2.0f) == y_a + 1.0f);
        ot::Session s3 = s2.clone_workspace();
        s2 = std::move(s3);
        assert(s3.raw_handle() == nullptr);
        assert(run_one(s2, 5.0f) > 5.0f);
    }
    auto m_evts = read_events(log_path);
    assert(m_evts.size() == 8);
    assert(m_evts[0].rfind("LOAD_BUFFER:", 0) == 0);
    assert(m_evts[3].rfind("CLONE:", 0) == 0);
    assert(m_evts[4].rfind("DESTROY:", 0) == 0);
    assert(m_evts[5].rfind("EXECUTE:", 0) == 0);
    assert(m_evts[6].rfind("DESTROY:", 0) == 0);
    assert(m_evts[7] == "DLCLOSE");

    // 4. Borrowed (owns_dl=false) and Owned (owns_dl=true) 3-arg ctors WITHOUT RTLD_NODELETE
    auto open_no_nodelete = [&](OTPlanBackend* api) {
        std::memset(api, 0, sizeof(*api));
        void* h = dlopen(so_unmap_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        assert(h != nullptr);
        api->dl_handle = h;
        *(void**)(&api->load_file) = dlsym(h, "otplan_load_file");
        *(void**)(&api->load_buffer) = dlsym(h, "otplan_load_buffer");
        *(void**)(&api->destroy) = dlsym(h, "otplan_destroy");
        *(void**)(&api->clone_workspace) = dlsym(h, "otplan_clone_workspace");
        *(void**)(&api->workspace_clone_holds_weights) = dlsym(h, "otplan_workspace_clone_holds_weights");
        *(void**)(&api->num_inputs) = dlsym(h, "otplan_num_inputs");
        *(void**)(&api->num_outputs) = dlsym(h, "otplan_num_outputs");
        *(void**)(&api->execute) = dlsym(h, "otplan_execute");
    };

    // 3b. Old backend without independent weight-lifetime capability must reject clone before calling it.
    clear_log(log_path);
    OTPlanBackend no_cap_api{};
    open_no_nodelete(&no_cap_api);
    no_cap_api.workspace_clone_holds_weights = nullptr;
    void* h0 = no_cap_api.load_file("ok.otplan");
    assert(h0 != nullptr);
    {
        ot::Session parent(no_cap_api, h0, false);
        threw = false;
        try { (void)parent.clone_workspace(); }
        catch (const std::runtime_error&) { threw = true; }
        assert(threw);
    }
    expect_eq(read_events(log_path), {"LOAD_FILE:1", "DESTROY:1"}, "clone_reject_missing_weight_lifetime_capability");
    otplan_backend_close(&no_cap_api);

    clear_log(log_path);
    OTPlanBackend raw_api{};
    open_no_nodelete(&raw_api);
    void* h1 = raw_api.load_file("ok.otplan");
    assert(h1 != nullptr);
    {
        ot::Session parent(raw_api, h1, false);
        assert(parent.raw_api().execute == raw_api.execute);
        ot::Session child = parent.clone_workspace();
        { ot::Session drop_parent(std::move(parent)); }
        assert(run_one(child, 3.0f) == 5.0f);
    }
    expect_eq(read_events(log_path), {
        "LOAD_FILE:1", "CLONE:2", "DESTROY:1", "EXECUTE:2", "DESTROY:2",
    }, "borrowed_no_dlclose");
    otplan_backend_close(&raw_api);
    expect_eq(read_events(log_path), {
        "LOAD_FILE:1", "CLONE:2", "DESTROY:1", "EXECUTE:2", "DESTROY:2", "DLCLOSE", "SO_UNLOAD",
    }, "borrowed_manual_close");

    clear_log(log_path);
    OTPlanBackend owned_api{};
    open_no_nodelete(&owned_api);
    void* h2 = owned_api.load_file("ok.otplan");
    assert(h2 != nullptr);
    {
        auto parent = std::make_unique<ot::Session>(owned_api, h2, true);
        ot::Session child = parent->clone_workspace();
        parent.reset();
        assert(run_one(child, 4.0f) == 6.0f);
    }
    expect_eq(read_events(log_path), {
        "LOAD_FILE:1", "CLONE:2", "DESTROY:1", "EXECUTE:2", "DESTROY:2", "DLCLOSE", "SO_UNLOAD",
    }, "owned_3arg_true_unmap");

    std::cout << "BUG04B_MOCK_CPP_RAII_PASS\n";
    return 0;
}
''',
        encoding="utf-8",
    )

    cproc = subprocess.run(
        [
            cxx,
            "-std=c++20",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            f"-I{REPO_ROOT / 'c_runtime'}",
            str(driver_cpp),
            "-Wl,--wrap=dlclose",
            "-ldl",
            "-o",
            str(driver_bin),
        ],
        cwd=str(REPO_ROOT),
        env=_clean_native_env(),
        capture_output=True,
        text=True,
    )
    assert cproc.returncode == 0, f"BUG-04B mock C++ compile failed:\n{cproc.stderr}"

    run_env = _clean_native_env()
    run_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
    run_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    rproc = subprocess.run(
        [str(driver_bin), str(mock_so), str(mock_unmap_so), str(evt_log)],
        cwd=str(tmp_path),
        env=run_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert rproc.returncode == 0, (
        f"BUG-04B mock C++ test failed (rc={rproc.returncode}):\n"
        f"STDOUT:\n{rproc.stdout}\nSTDERR:\n{rproc.stderr}"
    )
    assert "BUG04B_MOCK_CPP_RAII_PASS" in rproc.stdout


def test_bug04b_cpp_standalone_real_backend_dlclose_and_exec(tmp_path: Path):
    # Standalone C++ process (without Python preloading .so) verifying real CPU + CUDA backends.
    cxx = _find_cpp20_compiler()
    plan_path = _export_stateful_const_plan(tmp_path / "cpp_real_plan.otplan")
    cpu_so = REPO_ROOT / "tensor_ops.so"
    assert cpu_so.is_file(), "tensor_ops.so must be built before running BUG-04B standalone C++ test"

    backends: list[tuple[str, Path]] = [("cpu", cpu_so)]
    env_cuda_so = os.environ.get("ORINFLOW_BUG04B_CUDA_SO", "").strip()
    if env_cuda_so and Path(env_cuda_so).is_file():
        backends.append(("cuda_env", Path(env_cuda_so)))
    else:
        import nn as _nn

        rt = _nn.cuda_runtime_stats()
        if rt.get("available") and rt.get("library_path") and Path(rt["library_path"]).is_file():
            backends.append(("cuda_loaded", Path(rt["library_path"])))

    driver_cpp = tmp_path / "test_bug04b_real_backend.cpp"
    driver_bin = tmp_path / "test_bug04b_real_backend"
    driver_cpp.write_text(
        r'''
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include "otplan_cpp.hpp"

static std::atomic<int> g_dlclose_count{0};

extern "C" int __real_dlclose(void* handle);
extern "C" int __wrap_dlclose(void* handle) {
    g_dlclose_count.fetch_add(1, std::memory_order_seq_cst);
    return __real_dlclose(handle);
}

static const float W_ADD[8] = {1.5f, -2.25f, 3.75f, 4.125f, -5.5f, 6.0f, -7.25f, 8.5f};
static const float B_ADD[8] = {0.25f, 0.5f, 0.75f, 1.0f, -0.25f, -0.5f, -0.75f, -1.0f};

static void verify_outputs(const std::vector<uint8_t>& bytes, const float* x, const float* past) {
    assert(bytes.size() == 8 * sizeof(float));
    const float* y = reinterpret_cast<const float*>(bytes.data());
    for (int i = 0; i < 8; ++i) {
        float exp_y = x[i] + W_ADD[i] + past[i] + B_ADD[i];
        assert(std::fabs(y[i] - exp_y) < 1e-4f);
    }
}

static void run_scenario(const std::string& plan_path, const std::string& so_path, bool from_buffer) {
    g_dlclose_count.store(0);
    std::vector<uint8_t> plan_bytes;
    if (from_buffer) {
        std::ifstream ifs(plan_path, std::ios::binary);
        assert(ifs.good());
        plan_bytes.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
        assert(!plan_bytes.empty());
    }

    const float x1[8] = {1, 2, 3, 4, -1, -2, -3, -4};
    const float x2[8] = {0.5f, 0.5f, 0.5f, 0.5f, 1.0f, 1.0f, 1.0f, 1.0f};
    const float zeros[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    {
        std::unique_ptr<ot::Session> parent = from_buffer
            ? std::make_unique<ot::Session>(std::span<const uint8_t>(plan_bytes), so_path)
            : std::make_unique<ot::Session>(plan_path, so_path);

        const void* in1[1] = {x1};
        auto p_out = parent->run_allocated(std::span<const void* const>(in1, 1));
        verify_outputs(p_out[0], x1, zeros);

        ot::Session child = parent->clone_workspace();
        ot::Session grandchild = child.clone_workspace();

        // Destroy parent while child and grandchild are alive: dlclose MUST NOT have run!
        parent.reset();
        assert(g_dlclose_count.load() == 0);

        // Cloned workspace starts with fresh zeroed state (sharing immutable weights only).
        const void* in2[1] = {x2};
        auto c_out = child.run_allocated(std::span<const void* const>(in2, 1));
        verify_outputs(c_out[0], x2, zeros);

        // Dynamic execution path on child after parent destruction (accumulates child's own state)
        auto c_dyn = child.run_dynamic_allocated({x2}, {{2, 4}});
        float after_c_x2[8] = {0};
        for (int i = 0; i < 8; ++i) after_c_x2[i] = x2[i] + W_ADD[i];
        verify_outputs(c_dyn[0].data, x2, after_c_x2);

        // Destroy child via temporary move; grandchild must still keep library open & isolated!
        { ot::Session drop_child(std::move(child)); }
        assert(g_dlclose_count.load() == 0);

        auto gc_out = grandchild.run_allocated(std::span<const void* const>(in2, 1));
        verify_outputs(gc_out[0], x2, zeros);
        assert(g_dlclose_count.load() == 0);
    }
    // Strictly one dlclose after last handle (grandchild) was destroyed!
    assert(g_dlclose_count.load() == 1);
}

int main(int argc, char** argv) {
    assert(argc == 3);
    run_scenario(argv[1], argv[2], false);
    run_scenario(argv[1], argv[2], true);
    std::cout << "BUG04B_REAL_CPP_STANDALONE_PASS\n";
    return 0;
}
''',
        encoding="utf-8",
    )

    cproc = subprocess.run(
        [
            cxx,
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{REPO_ROOT / 'c_runtime'}",
            str(driver_cpp),
            "-Wl,--wrap=dlclose",
            "-ldl",
            "-o",
            str(driver_bin),
        ],
        cwd=str(REPO_ROOT),
        env=_clean_native_env(),
        capture_output=True,
        text=True,
    )
    assert cproc.returncode == 0, f"BUG-04B real C++ compile failed:\n{cproc.stderr}"

    for label, so_path in backends:
        rproc = subprocess.run(
            [str(driver_bin), str(plan_path), str(so_path)],
            cwd=str(tmp_path),
            env=_clean_native_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert rproc.returncode == 0, (
            f"BUG-04B standalone C++ failed on {label} ({so_path}, rc={rproc.returncode}):\n"
            f"STDOUT:\n{rproc.stdout}\nSTDERR:\n{rproc.stderr}"
        )
        assert "BUG04B_REAL_CPP_STANDALONE_PASS" in rproc.stdout


def _run_python_clone_gc_and_lora_check(tmp_path: Path, device: str) -> None:
    import gc
    import weakref
    from nn.hadamard_lora import export_lora_to_otlora
    from nn.otplan import OTLoraAdapter

    plan_path = _export_stateful_const_plan(tmp_path / f"py_keepalive_{device}.otplan")
    lora_path = tmp_path / f"py_keepalive_{device}.otlora"
    rng = np.random.default_rng(20261241)
    export_lora_to_otlora(
        [
            {
                "step_index": 99,
                "A": rng.standard_normal((4, 2)).astype(np.float32) * 0.05,
                "B": rng.standard_normal((2, 4)).astype(np.float32) * 0.05,
                "scale": 1.0,
            }
        ],
        lora_path,
    )

    x1 = np.array([[1.0, 2.0, 3.0, 4.0], [-1.0, -2.0, -3.0, -4.0]], dtype=np.float32)
    x2 = np.full((2, 4), 0.5, dtype=np.float32)
    zeros = np.zeros((2, 4), dtype=np.float32)
    after_x2 = x2 + _W_ADD

    for use_bytes in (False, True):
        src = plan_path.read_bytes() if use_bytes else plan_path
        parent = OTPlanSession(src, device=device)
        lora = OTLoraAdapter(lora_path, device=device)
        parent.attach_lora(lora, scale=1.0)
        parent_ref = weakref.ref(parent)
        lora_ref = weakref.ref(lora)

        y_p = parent.run(x1).data
        np.testing.assert_allclose(y_p, x1 + _W_ADD + zeros + _B_ADD, atol=1e-4)

        child = parent.clone_workspace()
        assert not hasattr(child, "_parent_keepalive")
        assert child._lib is not None
        assert child._lib.otplan_workspace_clone_holds_weights() == 1
        assert child._attached_lora is lora

        # Drop Python references to parent & local lora: parent MUST be GC'd, while child keeps _lib & _attached_lora alive!
        del parent
        del lora
        gc.collect()
        assert parent_ref() is None, "parent session was still kept alive after clone_workspace()"
        assert lora_ref() is not None, "attached LoRA adapter must stay alive while child references it"

        y_c = child.run(x2).data
        np.testing.assert_allclose(y_c, x2 + _W_ADD + zeros + _B_ADD, atol=1e-4)

        y_cd = child.run_dynamic(x2).data
        np.testing.assert_allclose(y_cd, x2 + _W_ADD + after_x2 + _B_ADD, atol=1e-4)

        child.close()

        # Also verify explicit parent.close() before child execution
        parent2 = OTPlanSession(src, device=device)
        parent2.run(x1)
        child2 = parent2.clone_workspace()
        parent2.close()
        y_c2 = child2.run(x2).data
        np.testing.assert_allclose(y_c2, x2 + _W_ADD + zeros + _B_ADD, atol=1e-4)
        child2.close()


def test_bug04b_python_clone_no_parent_keepalive_gc_and_lora_cpu(tmp_path: Path):
    # Python clone_workspace() drops _parent_keepalive, keeps _lib & LoRA alive on CPU.
    _run_python_clone_gc_and_lora_check(tmp_path, device="cpu")


def test_bug04b_python_clone_no_parent_keepalive_gc_and_lora_cuda(tmp_path: Path):
    # Python clone_workspace() drops _parent_keepalive, keeps _lib & LoRA alive on CUDA.
    import nn as _nn

    if not _nn.cuda_is_available():
        pytest.skip("CUDA backend not loaded")
    _run_python_clone_gc_and_lora_check(tmp_path, device="cuda")
    assert _nn.cuda_runtime_stats()["cached_weight_count"] == 0


def test_bug04b_python_rejects_clone_without_independent_weight_capability(tmp_path: Path):
    import gc
    import weakref

    plan_path = _export_stateful_const_plan(tmp_path / "old_capability.otplan")
    x = np.full((2, 4), 0.5, dtype=np.float32)

    class _OldBackendSpy:
        def __init__(self, real, mode: str):
            self._real = real
            self._mode = mode
            self.clone_calls = 0

        def __getattr__(self, name):
            if name == "otplan_workspace_clone_holds_weights":
                if self._mode == "missing":
                    raise AttributeError(name)
                return lambda: 0
            if name == "otplan_clone_workspace":
                def _clone(_handle):
                    self.clone_calls += 1
                    return self._real.otplan_clone_workspace(_handle)
                return _clone
            return getattr(self._real, name)

    for mode in ("missing", "zero"):
        parent = OTPlanSession(plan_path, device="cpu")
        twin = OTPlanSession(plan_path, device="cpu")
        parent.run(x)
        twin.run(x)
        spy = _OldBackendSpy(parent._lib, mode)
        parent._lib = spy
        with pytest.raises(RuntimeError, match="independent shared-weight lifetime"):
            parent.clone_workspace()
        assert spy.clone_calls == 0
        np.testing.assert_allclose(parent.run(x).data, twin.run(x).data, atol=1e-4)
        twin.close()
        if mode == "missing":
            ref = weakref.ref(parent)
            del parent
            gc.collect()
            assert ref() is None
        else:
            parent.close()


def test_bug04b_public_c_sdk_clone_capability_gate(tmp_path: Path):
    gcc = shutil.which("gcc")
    if not gcc:
        pytest.skip("gcc not found")
    src = tmp_path / "c_sdk_clone_gate.c"
    exe = tmp_path / "c_sdk_clone_gate"
    src.write_text(
        r'''
#include "include/orinflow/orinflow.h"
#include <stdio.h>
static int calls;
static void *stub(const void *handle) { ++calls; return (void *)handle; }
static int holds_no(void) { return 0; }
static int holds_yes(void) { return 1; }
int main(void) {
    of_runtime_t rt = {0};
    rt.api.clone_workspace = stub;
    of_session_t parent = {&rt, &rt}, child = {0};
    for (int i = 0; i < 3; ++i) {
        rt.api.workspace_clone_holds_weights = i == 0 ? NULL : (i == 1 ? holds_no : holds_yes);
        calls = 0;
        int rc = of_session_clone_workspace(&parent, &child);
        printf("%d %d %d\n", i == 0 ? -1 : i - 1, rc, calls);
    }
    return 0;
}
''',
        encoding="utf-8",
    )
    build = subprocess.run(
        [gcc, "-std=gnu11", "-I", str(Path(__file__).resolve().parents[1]), "-o", str(exe), str(src), "-ldl"],
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    assert run.stdout.splitlines() == ["-1 5 0", "0 5 0", "1 0 1"]
