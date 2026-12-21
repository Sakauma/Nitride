from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
IS_X86_64_LINUX = platform.system() == "Linux" and platform.machine() == "x86_64"


def _installed_c_compilers() -> list[tuple[str, str]]:
    seen_real: set[str] = set()
    found: list[tuple[str, str]] = []
    for name in ("gcc", "gcc-9", "gcc-10", "gcc-11", "gcc-12", "gcc-13", "gcc-14", "clang"):
        path = shutil.which(name)
        if not path:
            continue
        real = os.path.realpath(path)
        if real in seen_real:
            continue
        seen_real.add(real)
        found.append((name, path))
    return found


def _independent_target_clones_probe(cc_path: str) -> bool:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        probe_c = td_path / "probe.c"
        probe_so = td_path / "probe.so"
        probe_c.write_text(
            """
#include <stddef.h>
#include <omp.h>
#if !defined(__GNUC__) || defined(__clang__) || !defined(__x86_64__) || defined(__SANITIZE_ADDRESS__)
#error "unsupported"
#endif
__attribute__((target_clones("arch=x86-64-v4", "arch=x86-64-v3", "default")))
static float probe_sum(const float* a, size_t n) {
    float s = 0.0f;
    for (size_t i = 0; i < n; ++i) s += a[i];
    return s;
}
float probe_entry(const float* a, size_t n) {
    return omp_get_max_threads() > 0 ? probe_sum(a, n) : -1.0f;
}
""",
            encoding="utf-8",
        )
        res = subprocess.run(
            [
                cc_path,
                "-O3",
                "-fno-math-errno",
                "-fPIC",
                "-Wall",
                "-Wextra",
                "-fopenmp",
                "-o",
                str(probe_so),
                str(probe_c),
                "-shared",
                "-lm",
                "-ldl",
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 or not probe_so.exists():
            return False
        lib = ctypes.CDLL(str(probe_so))
        lib.probe_entry.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        lib.probe_entry.restype = ctypes.c_float
        arr = (ctypes.c_float * 4)(1.0, 2.0, 3.0, 4.0)
        return abs(float(lib.probe_entry(arr, 4)) - 10.0) <= 1e-5


def _check_required_omp_header(cc_path: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        probe_c = td_path / "deps.c"
        probe_o = td_path / "deps.o"
        probe_c.write_text(
            '#include <omp.h>\nint main(void) { return omp_get_max_threads() > 0 ? 0 : 1; }\n',
            encoding="utf-8",
        )
        res = subprocess.run(
            [cc_path, "-O3", "-fno-math-errno", "-fPIC", "-fopenmp", "-c", str(probe_c), "-o", str(probe_o)],
            capture_output=True,
            text=True,
        )
        return res.returncode == 0, res.stderr


def _write_mini_source(path: Path) -> None:
    hdr = ROOT / "tensor_ops" / "tensor_ops_internal.h"
    path.write_text(
        f"""
#include "{hdr}"

TENSOR_TARGET_CLONES
static float mini_tc_sum(const float* a, size_t n) {{
    float s = 0.0f;
    for (size_t i = 0; i < n; ++i) {{
        s += a[i];
    }}
    return s;
}}

float mini_tc_entry(const float* a, size_t n) {{
    return mini_tc_sum(a, n);
}}
""",
        encoding="utf-8",
    )


def _call_mini_entry(so_path: Path) -> float:
    lib = ctypes.CDLL(str(so_path))
    lib.mini_tc_entry.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
    lib.mini_tc_entry.restype = ctypes.c_float
    arr = (ctypes.c_float * 4)(1.0, 2.0, 3.0, 4.0)
    return float(lib.mini_tc_entry(arr, 4))


def _readelf_symbols(so_path: Path) -> str:
    readelf = shutil.which("readelf")
    if readelf:
        res = subprocess.run([readelf, "-Ws", str(so_path)], capture_output=True, text=True, check=True)
        return res.stdout
    nm = shutil.which("nm")
    if nm:
        res = subprocess.run([nm, str(so_path)], capture_output=True, text=True, check=True)
        return res.stdout
    pytest.skip("neither readelf nor nm is available")


def test_header_guards_target_clones_behind_positive_probe_macro(tmp_path):
    hdr_path = ROOT / "tensor_ops" / "tensor_ops_internal.h"
    hdr_text = hdr_path.read_text(encoding="utf-8")
    expected_guard = (
        "#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) "
        "&& !defined(__SANITIZE_ADDRESS__) && defined(TENSOR_OPS_ENABLE_TARGET_CLONES)"
    )
    assert expected_guard in hdr_text

    if not IS_X86_64_LINUX:
        return
    gcc = shutil.which("gcc")
    assert gcc is not None, "gcc not found"

    probe_c = tmp_path / "macro_check.c"
    probe_c.write_text(
        f'#include "{hdr_path}"\nTENSOR_TARGET_CLONES void marker_fn(void);\n',
        encoding="utf-8",
    )

    def preprocess(extra_flags: list[str]) -> str:
        proc = subprocess.run(
            [gcc, "-E", "-P", *extra_flags, str(probe_c)],
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout

    default_pp = preprocess(["-O3", "-fno-math-errno", "-fPIC", "-fopenmp"])
    assert "target_clones" not in default_pp

    asan_pp = preprocess(["-O1", "-fPIC", "-fsanitize=address", "-DTENSOR_OPS_ENABLE_TARGET_CLONES=1"])
    assert "target_clones" not in asan_pp

    # Clang macro disables target_clones even when probe macro is forced.
    clang_pp = preprocess(["-O3", "-fPIC", "-D__clang__=1", "-DTENSOR_OPS_ENABLE_TARGET_CLONES=1"])
    assert "target_clones" not in clang_pp

    # ARM64 cross-compiler never gets x86 target_clones even when probe macro is forced.
    arm_cc = shutil.which("aarch64-linux-gnu-gcc")
    if arm_cc:
        arm_proc = subprocess.run(
            [arm_cc, "-E", "-P", "-O3", "-fPIC", "-DTENSOR_OPS_ENABLE_TARGET_CLONES=1", str(probe_c)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "target_clones" not in arm_proc.stdout

    enabled_pp = preprocess(["-O3", "-fno-math-errno", "-fPIC", "-fopenmp", "-DTENSOR_OPS_ENABLE_TARGET_CLONES=1"])
    assert 'target_clones("arch=x86-64-v4", "arch=x86-64-v3", "default")' in enabled_pp


@pytest.mark.skipif(not IS_X86_64_LINUX, reason="x86_64 Linux toolchain check")
def test_direct_compile_bypassing_make_uses_generic_o3_path(tmp_path):
    compilers = [c for c in _installed_c_compilers() if c[0].startswith("gcc")]
    assert compilers, "expected at least one gcc compiler"

    direct_flags = ["-O3", "-fno-math-errno", "-fPIC", "-Wall", "-Wextra", "-fopenmp"]
    sources = [
        ROOT / "tensor_ops" / "tensor_ops_blas_micro.c",
        ROOT / "tensor_ops" / "tensor_ops_elementwise.c",
    ]
    for name, cc_path in compilers:
        for src in sources:
            obj = tmp_path / f"{name}_{src.stem}.o"
            proc = subprocess.run(
                [cc_path, *direct_flags, "-c", str(src), "-o", str(obj)],
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, f"{name} failed direct compile of {src.name}:\n{proc.stderr}"
            assert obj.exists() and obj.stat().st_size > 0


@pytest.mark.skipif(not IS_X86_64_LINUX, reason="x86_64 Linux toolchain check")
def test_makefile_probe_matches_installed_compilers_and_preserves_o3(tmp_path):
    compilers = _installed_c_compilers()
    assert compilers, "expected at least one C compiler"
    checked = 0

    for name, cc_path in compilers:
        has_omp, omp_err = _check_required_omp_header(cc_path)
        if not has_omp:
            missing_header = "omp.h" in omp_err and (
                "not found" in omp_err.lower() or "no such file" in omp_err.lower()
            )
            assert missing_header, f"{name} failed required OpenMP header probe unexpectedly:\n{omp_err}"
            print(f"SKIP {name}: missing required OpenMP header (environment dependency, not project failure)")
            continue
        work = tmp_path / f"build_{name}"
        work.mkdir()
        mini_c = work / "mini.c"
        _write_mini_source(mini_c)
        target_so = work / "mini_ops.so"

        supported = _independent_target_clones_probe(cc_path)
        env = os.environ.copy()
        env.pop("CFLAGS", None)
        env.pop("CC", None)

        proc = subprocess.run(
            [
                "make",
                "-f",
                str(ROOT / "Makefile"),
                f"CC={cc_path}",
                f"TARGET={target_so}",
                f"SRCS={mini_c}",
                f"HEADERS={ROOT / 'tensor_ops' / 'tensor_ops_internal.h'}",
                str(target_so),
            ],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"make failed for {name}:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        assert target_so.exists() and target_so.stat().st_size > 0
        assert "-O3" in proc.stdout
        assert "-fno-math-errno" in proc.stdout
        assert "-fopenmp" in proc.stdout

        syms = _readelf_symbols(target_so)
        if supported:
            assert "-DTENSOR_OPS_ENABLE_TARGET_CLONES=1" in proc.stdout
            assert "IFUNC" in syms
            assert "x86_64_v3" in syms and "x86_64_v4" in syms
        else:
            assert "-DTENSOR_OPS_ENABLE_TARGET_CLONES=1" not in proc.stdout
            assert "falling back to generic optimized build" in proc.stdout
            assert "x86_64_v3" not in syms and "x86_64_v4" not in syms

        got = _call_mini_entry(target_so)
        assert abs(got - 10.0) <= 1e-5, f"{name} returned {got}"
        checked += 1
    assert checked >= 1, "no compiler with required OpenMP header was available for Makefile probe checks"


@pytest.mark.skipif(not IS_X86_64_LINUX, reason="x86_64 Linux toolchain check")
def test_makefile_probe_enables_multiversioning_when_compiler_supports_clones(tmp_path):
    """Exercise the positive probe-pass -> IFUNC emit -> dlopen load+call -> macro-enable branch."""
    real_gcc = shutil.which("gcc")
    assert real_gcc is not None

    work = tmp_path / "supported_wrapper"
    work.mkdir()
    mini_c = work / "mini.c"
    _write_mini_source(mini_c)
    target_so = work / "mini_ops.so"

    wrapper = work / "cc_ifunc_wrapper.sh"
    wrapper.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
args=()
tmpfiles=()
cleanup() {{
    for f in "${{tmpfiles[@]:-}}"; do rm -f "$f"; done
}}
trap cleanup EXIT
for a in "$@"; do
    if [[ "$a" == *.c ]] && [ -f "$a" ]; then
        t="$(mktemp --suffix=.c)"
        tmpfiles+=("$t")
        sed 's/arch=x86-64-v4/avx512f/g; s/arch=x86-64-v3/avx2/g' "$a" > "$t"
        if grep -q 'tensor_ops_internal.h' "$t"; then
            hdr_copy="$(mktemp --suffix=.h)"
            tmpfiles+=("$hdr_copy")
            sed 's/arch=x86-64-v4/avx512f/g; s/arch=x86-64-v3/avx2/g' "{ROOT / 'tensor_ops' / 'tensor_ops_internal.h'}" > "$hdr_copy"
            sed -i "s|{ROOT / 'tensor_ops' / 'tensor_ops_internal.h'}|$hdr_copy|g" "$t"
            args+=("-I{ROOT / 'tensor_ops'}")
        fi
        args+=("$t")
    else
        args+=("$a")
    fi
done
exec "{real_gcc}" "${{args[@]}}"
""",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)

    env = os.environ.copy()
    env.pop("CFLAGS", None)
    env.pop("CC", None)

    proc = subprocess.run(
        [
            "make",
            "-f",
            str(ROOT / "Makefile"),
            f"CC={wrapper}",
            f"TARGET={target_so}",
            f"SRCS={mini_c}",
            f"HEADERS={ROOT / 'tensor_ops' / 'tensor_ops_internal.h'}",
            str(target_so),
        ],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"wrapper make failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "probe passed" in proc.stdout
    assert "-DTENSOR_OPS_ENABLE_TARGET_CLONES=1" in proc.stdout
    assert "-O3" in proc.stdout

    syms = _readelf_symbols(target_so)
    assert "IFUNC" in syms
    assert "mini_tc_sum.avx2" in syms
    assert "mini_tc_sum.avx512f" in syms
    assert "mini_tc_sum.default" in syms
    assert abs(_call_mini_entry(target_so) - 10.0) <= 1e-5


@pytest.mark.skipif(not IS_X86_64_LINUX, reason="x86_64 Linux toolchain check")
def test_makefile_probe_falls_back_when_runtime_load_call_fails(tmp_path):
    """Verify native runtime load+call check rejects broken dispatch even when compile+link succeeds."""
    real_gcc = shutil.which("gcc")
    assert real_gcc is not None

    work = tmp_path / "bad_dispatch_wrapper"
    work.mkdir()
    mini_c = work / "mini.c"
    _write_mini_source(mini_c)
    target_so = work / "mini_ops.so"

    wrapper = work / "cc_bad_runtime.sh"
    wrapper.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
args=()
tmpfiles=()
cleanup() {{
    for f in "${{tmpfiles[@]:-}}"; do rm -f "$f"; done
}}
trap cleanup EXIT
for a in "$@"; do
    if [[ "$a" == */probe.c ]] && [ -f "$a" ]; then
        t="$(mktemp --suffix=.c)"
        tmpfiles+=("$t")
        cat <<'CEOF' > "$t"
#include <stddef.h>
float orinflow_tc_probe_entry(const float* a, size_t n) {{
    (void)a; (void)n;
    return 0.0f;
}}
CEOF
        args+=("$t")
    else
        args+=("$a")
    fi
done
exec "{real_gcc}" "${{args[@]}}"
""",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)

    env = os.environ.copy()
    env.pop("CFLAGS", None)
    env.pop("CC", None)

    proc = subprocess.run(
        [
            "make",
            "-f",
            str(ROOT / "Makefile"),
            f"CC={wrapper}",
            f"TARGET={target_so}",
            f"SRCS={mini_c}",
            f"HEADERS={ROOT / 'tensor_ops' / 'tensor_ops_internal.h'}",
            str(target_so),
        ],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"bad-runtime make failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "runtime load/call probe failed" in proc.stdout
    assert "-DTENSOR_OPS_ENABLE_TARGET_CLONES=1" not in proc.stdout
    assert "-O3" in proc.stdout
    assert abs(_call_mini_entry(target_so) - 10.0) <= 1e-5


@pytest.mark.skipif(not IS_X86_64_LINUX, reason="x86_64 Linux toolchain check")
def test_makefile_probe_skips_host_exec_when_cross_compiling(tmp_path):
    """Cross-build skips native runtime execution while keeping compile+link probe gating."""
    real_gcc = shutil.which("gcc")
    assert real_gcc is not None

    work = tmp_path / "cross_wrapper"
    work.mkdir()
    mini_c = work / "mini.c"
    _write_mini_source(mini_c)
    target_so = work / "mini_ops.so"

    wrapper = work / "cc_cross_wrapper.sh"
    wrapper.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
args=()
tmpfiles=()
cleanup() {{
    for f in "${{tmpfiles[@]:-}}"; do rm -f "$f"; done
}}
trap cleanup EXIT
for a in "$@"; do
    if [[ "$a" == */probe.c ]] && [ -f "$a" ]; then
        t="$(mktemp --suffix=.c)"
        tmpfiles+=("$t")
        cat <<'CEOF' > "$t"
#include <stddef.h>
float orinflow_tc_probe_entry(const float* a, size_t n) {{
    (void)a; (void)n;
    return 0.0f;
}}
CEOF
        args+=("$t")
    elif [[ "$a" == *.c ]] && [ -f "$a" ] && grep -q 'tensor_ops_internal.h' "$a"; then
        t="$(mktemp --suffix=.c)"
        tmpfiles+=("$t")
        hdr_copy="$(mktemp --suffix=.h)"
        tmpfiles+=("$hdr_copy")
        sed 's/arch=x86-64-v4/avx512f/g; s/arch=x86-64-v3/avx2/g' "{ROOT / 'tensor_ops' / 'tensor_ops_internal.h'}" > "$hdr_copy"
        sed "s|{ROOT / 'tensor_ops' / 'tensor_ops_internal.h'}|$hdr_copy|g" "$a" > "$t"
        args+=("-I{ROOT / 'tensor_ops'}" "$t")
    else
        args+=("$a")
    fi
done
exec "{real_gcc}" "${{args[@]}}"
""",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)

    env = os.environ.copy()
    env.pop("CFLAGS", None)
    env.pop("CC", None)
    env["CROSS_COMPILE"] = "1"

    proc = subprocess.run(
        [
            "make",
            "-f",
            str(ROOT / "Makefile"),
            f"CC={wrapper}",
            f"TARGET={target_so}",
            f"SRCS={mini_c}",
            f"HEADERS={ROOT / 'tensor_ops' / 'tensor_ops_internal.h'}",
            str(target_so),
        ],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"cross make failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "probe passed" in proc.stdout
    assert "-DTENSOR_OPS_ENABLE_TARGET_CLONES=1" in proc.stdout


def test_built_tensor_ops_so_loads_and_preserves_abi13():
    so_path = ROOT / "tensor_ops.so"
    if not so_path.exists():
        pytest.skip("tensor_ops.so has not been built yet")
    lib = ctypes.CDLL(str(so_path))
    lib.orinflow_abi_version.argtypes = []
    lib.orinflow_abi_version.restype = ctypes.c_int
    assert int(lib.orinflow_abi_version()) == 13
