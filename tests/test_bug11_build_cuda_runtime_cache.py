from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "commands" / "build_cuda_runtime.sh"


def _write_fake_compiler(path: Path, tag: str, *, log_file: Path | None = None) -> None:
    log_stmt = f'printf "%s\\n" "$all_args" >> "{log_file}"\n' if log_file else ""
    path.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
if [ "${{1:-}}" = "--version" ]; then
  printf 'fake-{tag} 1.0\\n'
  exit 0
fi
all_args="$*"
{log_stmt}is_compile=0
out=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -c) is_compile=1; shift ;;
    -o) out="$2"; shift 2 ;;
    *) shift ;;
  esac
done
if [ "${{FAIL_COMPILE:-0}}" = "1" ] && [ "$is_compile" -eq 1 ]; then
  printf 'broken_obj\\n' > "$out"
  exit 17
fi
if [ "${{FAIL_LINK:-0}}" = "1" ] && [ "$is_compile" -eq 0 ]; then
  printf 'broken_so\\n' > "$out"
  exit 19
fi
printf '%s:%s\\n' '{tag}' "$all_args" > "$out"
""",
        encoding="utf-8",
    )
    path.chmod(0o755)


def _write_fake_gpp(path: Path, version_text: str) -> None:
    path.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
if [ "${{1:-}}" = "--version" ]; then
  printf '%s\\n' '{version_text}'
  exit 0
fi
exit 0
""",
        encoding="utf-8",
    )
    path.chmod(0o755)


def _setup_mini_cuda_tree(base: Path) -> dict[str, Path]:
    cuda_rt = base / "cuda_runtime"
    tensor_ops = base / "tensor_ops"
    internal = tensor_ops / "internal"
    cuda_rt.mkdir(parents=True)
    internal.mkdir(parents=True)

    header_top = tensor_ops / "tensor_ops.h"
    header_top.write_text("#pragma once\n// v1\n", encoding="utf-8")

    bpe_leaf = internal / "otbpe_leaf.h"
    bpe_leaf.write_text("#pragma once\n// leaf v1\n", encoding="utf-8")

    bpe_pretok = internal / "otbpe_pretok.h"
    bpe_pretok.write_text('#pragma once\n#include "otbpe_leaf.h"\n// pretok v1\n', encoding="utf-8")

    bpe_c = tensor_ops / "tensor_ops_bpe.c"
    bpe_c.write_text('#include "internal/otbpe_pretok.h"\nint bpe_dummy(void) { return 1; }\n', encoding="utf-8")

    cuh = cuda_rt / "cuda_runtime_internal.cuh"
    cuh.write_text('#pragma once\n#include "../tensor_ops/tensor_ops.h"\n', encoding="utf-8")

    cu1 = cuda_rt / "cuda_kernels_core.cu"
    cu1.write_text('#include "cuda_runtime_internal.cuh"\nint core_fn(void) { return 0; }\n', encoding="utf-8")

    cu2 = cuda_rt / "cuda_kernels_vlm_bpe.cu"
    cu2.write_text('#include "cuda_runtime_internal.cuh"\n#include "../tensor_ops/tensor_ops_bpe.c"\n', encoding="utf-8")

    return {
        "cuda_rt": cuda_rt,
        "tensor_ops_h": header_top,
        "bpe_c": bpe_c,
        "bpe_pretok": bpe_pretok,
        "bpe_leaf": bpe_leaf,
    }


def _run_build(args: list[str], env: dict[str, str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=check,
    )


def test_mode_switch_sim_and_cuda_rebuilds_both_ways_without_force(tmp_path):
    tree = _setup_mini_cuda_tree(tmp_path / "repo")
    fake_cxx = tmp_path / "fake_cxx.sh"
    fake_nvcc = tmp_path / "fake_nvcc.sh"
    _write_fake_compiler(fake_cxx, "SIM")
    _write_fake_compiler(fake_nvcc, "CUDA")
    out_so = tmp_path / "out" / "tensor_ops_cuda.so"

    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env["CUDA_RT_DIR"] = str(tree["cuda_rt"])
    env["CXX"] = str(fake_cxx)
    env["NVCC"] = str(fake_nvcc)

    r1 = _run_build(["--simulate-host", "--jobs", "2", "--output", str(out_so)], env)
    assert "Built host-simulated online CUDA runtime library" in r1.stdout
    assert out_so.read_text(encoding="utf-8").startswith("SIM:")

    r2 = _run_build(["--simulate-host", "--jobs", "2", "--output", str(out_so)], env)
    assert "is fresh" in r2.stdout

    r3 = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env)
    assert "Built online CUDA runtime library" in r3.stdout
    assert out_so.read_text(encoding="utf-8").startswith("CUDA:")
    assert "-arch=sm_87" in out_so.read_text(encoding="utf-8")

    r4 = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env)
    assert "is fresh" in r4.stdout

    r5 = _run_build(["--simulate-host", "--jobs", "2", "--output", str(out_so)], env)
    assert "Built host-simulated online CUDA runtime library" in r5.stdout
    assert out_so.read_text(encoding="utf-8").startswith("SIM:")

    r6 = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env)
    assert "Built online CUDA runtime library" in r6.stdout
    assert out_so.read_text(encoding="utf-8").startswith("CUDA:")


def test_arch_switch_and_explicit_vs_auto_arch_compare_effective_args(tmp_path):
    tree = _setup_mini_cuda_tree(tmp_path / "repo")
    nvcc_log = tmp_path / "nvcc.log"
    fake_nvcc = tmp_path / "fake_nvcc.sh"
    _write_fake_compiler(fake_nvcc, "CUDA", log_file=nvcc_log)
    out_so = tmp_path / "tensor_ops_cuda.so"

    # Provide a deterministic fake nvidia-smi returning compute_cap 8.9 (effective sm_89).
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_smi = bin_dir / "nvidia-smi"
    fake_smi.write_text("#!/usr/bin/env bash\necho '8.9'\n", encoding="utf-8")
    fake_smi.chmod(0o755)
    fake_gpp = bin_dir / "g++"
    _write_fake_gpp(fake_gpp, "g++ (fake) 10.5.0")

    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env["CUDA_RT_DIR"] = str(tree["cuda_rt"])
    env["NVCC"] = str(fake_nvcc)
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"

    # sm_87 -> sm_89 must rebuild; compile and link logs must show actual -arch.
    r1 = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env)
    assert "Built online CUDA runtime library" in r1.stdout
    assert "-arch=sm_87" in r1.stdout
    assert "-arch=sm_87" in out_so.read_text(encoding="utf-8")

    nvcc_log.write_text("", encoding="utf-8")
    r2 = _run_build(["--arch", "sm_89", "--jobs", "2", "--output", str(out_so)], env)
    assert "Built online CUDA runtime library" in r2.stdout
    assert "-arch=sm_89" in out_so.read_text(encoding="utf-8")
    log_lines = [line for line in nvcc_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(log_lines) == 3  # 2 compiles + 1 link
    assert all("-arch=sm_89" in line for line in log_lines)

    # Explicit --arch sm_89 vs omitted --arch when auto-detected arch is also sm_89 -> same effective args -> cache hit.
    r3 = _run_build(["--jobs", "2", "--output", str(out_so)], env)
    assert "is fresh" in r3.stdout

    # Explicit --arch sm_80 vs omitted --arch (auto sm_89) -> different effective args -> rebuilds both ways.
    r4 = _run_build(["--arch", "sm_80", "--jobs", "2", "--output", str(out_so)], env)
    assert "Built online CUDA runtime library" in r4.stdout
    assert "-arch=sm_80" in out_so.read_text(encoding="utf-8")

    r5 = _run_build(["--jobs", "2", "--output", str(out_so)], env)
    assert "Built online CUDA runtime library" in r5.stdout
    assert "-arch=sm_89" in out_so.read_text(encoding="utf-8")


def test_transitive_cross_directory_headers_trigger_rebuild(tmp_path):
    tree = _setup_mini_cuda_tree(tmp_path / "repo")
    fake_nvcc = tmp_path / "fake_nvcc.sh"
    _write_fake_compiler(fake_nvcc, "CUDA")
    out_so = tmp_path / "tensor_ops_cuda.so"

    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env["CUDA_RT_DIR"] = str(tree["cuda_rt"])
    env["NVCC"] = str(fake_nvcc)

    r1 = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env)
    assert "Built online CUDA runtime library" in r1.stdout
    assert "is fresh" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout

    # 1. Direct cross-dir header tensor_ops/tensor_ops.h
    tree["tensor_ops_h"].write_text("#pragma once\n// v2\n", encoding="utf-8")
    assert "Built online CUDA runtime library" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout
    assert "is fresh" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout

    # 2. Directly included C source tensor_ops/tensor_ops_bpe.c
    tree["bpe_c"].write_text('#include "internal/otbpe_pretok.h"\nint bpe_dummy(void) { return 2; }\n', encoding="utf-8")
    assert "Built online CUDA runtime library" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout
    assert "is fresh" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout

    # 3. Indirectly included BPE header tensor_ops/internal/otbpe_pretok.h (tensor_ops_bpe.c#L4)
    tree["bpe_pretok"].write_text('#pragma once\n#include "otbpe_leaf.h"\n// pretok v2\n', encoding="utf-8")
    assert "Built online CUDA runtime library" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout
    assert "is fresh" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout

    # 4. Depth-3 transitive header tensor_ops/internal/otbpe_leaf.h
    tree["bpe_leaf"].write_text("#pragma once\n// leaf v2\n", encoding="utf-8")
    assert "Built online CUDA runtime library" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout

    # 5. Dependency content replaced but mtime restored to an OLD value (e.g. tar/cp -p restore) must still rebuild.
    assert "is fresh" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout
    old_stat = tree["bpe_pretok"].stat()
    tree["bpe_pretok"].write_text('#pragma once\n#include "otbpe_leaf.h"\n// pretok v3\n', encoding="utf-8")
    os.utime(tree["bpe_pretok"], (old_stat.st_atime - 3600, old_stat.st_mtime - 3600))
    assert "Built online CUDA runtime library" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout

    # Verify real repository cuda_runtime/ transitive scan captures real indirect headers in sidecar .build-id.
    real_out = tmp_path / "real_repo_mock.so"
    real_env = env.copy()
    real_env.pop("CUDA_RT_DIR", None)
    r_real = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(real_out)], real_env)
    assert "Built online CUDA runtime library" in r_real.stdout
    build_id = (tmp_path / ".real_repo_mock.so.build-id").read_text(encoding="utf-8")
    for expected_dep in (
        "tensor_ops/tensor_ops.h",
        "tensor_ops/tensor_ops_dtype.h",
        "tensor_ops/tensor_ops_internal.h",
        "tensor_ops/tensor_ops_bpe.c",
        "tensor_ops/internal/otbpe_format.h",
        "tensor_ops/internal/otbpe_pretok.h",
        "tensor_ops/internal/otplan_format.h",
        "tensor_ops/internal/otplan_dyn_shape.h",
        "tensor_ops/internal/otlora_format.h",
    ):
        assert expected_dep in build_id, f"missing transitive dep {expected_dep} in .build-id"


def test_toolchain_and_sysroot_changes_trigger_rebuild(tmp_path):
    tree = _setup_mini_cuda_tree(tmp_path / "repo")
    out_so = tmp_path / "tensor_ops_cuda.so"

    bin_a = tmp_path / "bin_a"
    bin_b = tmp_path / "bin_b"
    bin_a.mkdir()
    bin_b.mkdir()
    _write_fake_gpp(bin_a / "g++", "g++ (host A) 9.4.0")
    _write_fake_gpp(bin_b / "g++", "g++ (host B) 10.5.0")

    nvcc_a = tmp_path / "nvcc_a.sh"
    nvcc_b = tmp_path / "nvcc_b.sh"
    _write_fake_compiler(nvcc_a, "NVCC_A")
    _write_fake_compiler(nvcc_b, "NVCC_B")

    base_path = os.environ.get("PATH", "")
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env["CUDA_RT_DIR"] = str(tree["cuda_rt"])
    env["NVCC"] = str(nvcc_a)
    env["PATH"] = f"{bin_a}:{base_path}"

    assert "Built online CUDA runtime library" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout
    assert "is fresh" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout

    # 1. Default host g++ changed on PATH -> rebuilds
    env["PATH"] = f"{bin_b}:{base_path}"
    assert "Built online CUDA runtime library" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout
    assert "is fresh" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout

    # 2. Default host g++ modified in-place (same version string, different binary checksum) -> rebuilds
    (bin_b / "g++").write_text(
        (bin_b / "g++").read_text(encoding="utf-8") + "# in-place edit\n",
        encoding="utf-8",
    )
    (bin_b / "g++").chmod(0o755)
    assert "Built online CUDA runtime library" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout

    # 3. Explicit --ccbin changed -> rebuilds
    assert "Built online CUDA runtime library" in _run_build(
        ["--arch", "sm_87", "--ccbin", str(bin_a / "g++"), "--jobs", "2", "--output", str(out_so)], env
    ).stdout
    assert "is fresh" in _run_build(
        ["--arch", "sm_87", "--ccbin", str(bin_a / "g++"), "--jobs", "2", "--output", str(out_so)], env
    ).stdout

    # 4. NVCC path changed -> rebuilds
    env["NVCC"] = str(nvcc_b)
    assert "Built online CUDA runtime library" in _run_build(
        ["--arch", "sm_87", "--ccbin", str(bin_a / "g++"), "--jobs", "2", "--output", str(out_so)], env
    ).stdout
    assert out_so.read_text(encoding="utf-8").startswith("NVCC_B:")

    # 5. --sysroot changed -> rebuilds
    sr1 = tmp_path / "sysroot1"
    sr2 = tmp_path / "sysroot2"
    sr1.mkdir()
    sr2.mkdir()
    assert "Built online CUDA runtime library" in _run_build(
        ["--arch", "sm_87", "--ccbin", str(bin_a / "g++"), "--sysroot", str(sr1), "--jobs", "2", "--output", str(out_so)],
        env,
    ).stdout
    assert "is fresh" in _run_build(
        ["--arch", "sm_87", "--ccbin", str(bin_a / "g++"), "--sysroot", str(sr1), "--jobs", "2", "--output", str(out_so)],
        env,
    ).stdout
    assert "Built online CUDA runtime library" in _run_build(
        ["--arch", "sm_87", "--ccbin", str(bin_a / "g++"), "--sysroot", str(sr2), "--jobs", "2", "--output", str(out_so)],
        env,
    ).stdout


def test_unknown_host_compiler_skips_cache_reuse(tmp_path):
    tree = _setup_mini_cuda_tree(tmp_path / "repo")
    fake_nvcc = tmp_path / "fake_nvcc.sh"
    _write_fake_compiler(fake_nvcc, "CUDA")
    out_so = tmp_path / "tensor_ops_cuda.so"

    # Case A: --ccbin points to nonexistent host compiler -> must skip cache reuse on second call.
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env["CUDA_RT_DIR"] = str(tree["cuda_rt"])
    env["NVCC"] = str(fake_nvcc)

    missing_ccbin = str(tmp_path / "nonexistent_g++")
    r1 = _run_build(["--arch", "sm_87", "--ccbin", missing_ccbin, "--jobs", "2", "--output", str(out_so)], env)
    assert "Skipping cache reuse" in r1.stdout
    assert "Built online CUDA runtime library" in r1.stdout
    assert not (tmp_path / ".tensor_ops_cuda.so.build-id").exists()

    r2 = _run_build(["--arch", "sm_87", "--ccbin", missing_ccbin, "--jobs", "2", "--output", str(out_so)], env)
    assert "Skipping cache reuse" in r2.stdout
    assert "Built online CUDA runtime library" in r2.stdout
    assert "is fresh" not in r2.stdout

    # Case B: PATH contains required shell tools but NO g++, and --ccbin omitted -> must skip cache reuse.
    minimal_bin = tmp_path / "minimal_bin"
    minimal_bin.mkdir()
    for tool in (
        "bash", "sh", "awk", "basename", "cat", "chmod", "cksum", "cmp", "dirname",
        "env", "flock", "grep", "head", "mkdir", "mktemp", "mv", "nproc",
        "readlink", "rm", "sed", "sort", "tr",
    ):
        found = shutil.which(tool)
        if found:
            (minimal_bin / tool).symlink_to(found)

    env_no_gpp = env.copy()
    env_no_gpp["PATH"] = str(minimal_bin)
    out_so2 = tmp_path / "no_gpp.so"
    r3 = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so2)], env_no_gpp)
    assert "Skipping cache reuse" in r3.stdout
    assert "Built online CUDA runtime library" in r3.stdout
    r4 = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so2)], env_no_gpp)
    assert "Skipping cache reuse" in r4.stdout
    assert "Built online CUDA runtime library" in r4.stdout
    assert "is fresh" not in r4.stdout


def test_compile_and_link_failure_do_not_leave_fake_artifact_and_auto_retry(tmp_path):
    tree = _setup_mini_cuda_tree(tmp_path / "repo")
    fake_nvcc = tmp_path / "fake_nvcc.sh"
    _write_fake_compiler(fake_nvcc, "CUDA")
    out_so = tmp_path / "tensor_ops_cuda.so"
    id_file = tmp_path / ".tensor_ops_cuda.so.build-id"

    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env["CUDA_RT_DIR"] = str(tree["cuda_rt"])
    env["NVCC"] = str(fake_nvcc)

    # 1. Compile failure on clean path must not create out_so or .build-id.
    env_fail_c = env.copy()
    env_fail_c["FAIL_COMPILE"] = "1"
    fc = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env_fail_c, check=False)
    assert fc.returncode != 0
    assert not out_so.exists()
    assert not id_file.exists()

    # 2. Clean build succeeds.
    ok1 = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env)
    assert "Built online CUDA runtime library" in ok1.stdout
    good_sm87 = out_so.read_text(encoding="utf-8")
    assert id_file.exists()

    # 3. Link failure on rebuild invalidates old identity and does NOT overwrite out_so with broken_so.
    env_fail_l = env.copy()
    env_fail_l["FAIL_LINK"] = "1"
    fl = _run_build(["--arch", "sm_89", "--jobs", "2", "--output", str(out_so)], env_fail_l, check=False)
    assert fl.returncode != 0
    assert not id_file.exists()
    assert out_so.read_text(encoding="utf-8") == good_sm87  # not overwritten with broken_so

    # 4. Next call even with original --arch sm_87 (no --force) must rebuild because old identity was cleared.
    retry = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env)
    assert "Built online CUDA runtime library" in retry.stdout
    assert "is fresh" not in retry.stdout
    assert id_file.exists()


def test_tampered_artifact_cksum_mismatch_rejects_cache_hit(tmp_path):
    tree = _setup_mini_cuda_tree(tmp_path / "repo")
    fake_nvcc = tmp_path / "fake_nvcc.sh"
    _write_fake_compiler(fake_nvcc, "CUDA")
    out_so = tmp_path / "tensor_ops_cuda.so"

    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env["CUDA_RT_DIR"] = str(tree["cuda_rt"])
    env["NVCC"] = str(fake_nvcc)

    r1 = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env)
    assert "Built online CUDA runtime library" in r1.stdout
    orig_bytes = out_so.read_bytes()
    orig_stat = out_so.stat()
    assert "is fresh" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout

    # Tamper with artifact bytes while preserving exact byte length and mtime!
    tampered = b"TAMPER" + orig_bytes[6:]
    out_so.write_bytes(tampered)
    os.utime(out_so, (orig_stat.st_atime, orig_stat.st_mtime))

    r2 = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env)
    assert "Built online CUDA runtime library" in r2.stdout
    assert "is fresh" not in r2.stdout
    rebuilt = out_so.read_bytes()
    assert rebuilt != tampered
    assert rebuilt.startswith(b"CUDA:")
    assert "is fresh" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout


def test_nvcc_ccbin_env_and_flag_overrides_and_output_permissions(tmp_path):
    """NVCC_CCBIN changes rebuild; unknown NVCC_CCBIN or -ccbin in NVCC_*_FLAGS skips reuse; output perms are 0755/0644."""
    tree = _setup_mini_cuda_tree(tmp_path / "repo")
    fake_nvcc = tmp_path / "fake_nvcc.sh"
    _write_fake_compiler(fake_nvcc, "CUDA")
    out_so = tmp_path / "tensor_ops_cuda.so"
    id_file = tmp_path / ".tensor_ops_cuda.so.build-id"

    cc_a = tmp_path / "host_cc_a.sh"
    cc_b = tmp_path / "host_cc_b.sh"
    _write_fake_gpp(cc_a, "g++ (NVCC_CCBIN A) 10.5.0")
    _write_fake_gpp(cc_b, "g++ (NVCC_CCBIN B) 11.4.0")

    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env.pop("NVCC_PREPEND_FLAGS", None)
    env.pop("NVCC_APPEND_FLAGS", None)
    env["CUDA_RT_DIR"] = str(tree["cuda_rt"])
    env["NVCC"] = str(fake_nvcc)

    # 1. NVCC_CCBIN=cc_a builds and sets readable permissions (0755 for .so, 0644 for .build-id).
    env["NVCC_CCBIN"] = str(cc_a)
    r1 = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env)
    assert "Built online CUDA runtime library" in r1.stdout
    assert (out_so.stat().st_mode & 0o777) == 0o755
    assert (id_file.stat().st_mode & 0o777) == 0o644
    assert "is fresh" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout

    # 2. Switching NVCC_CCBIN to cc_b without --ccbin or --force MUST rebuild.
    env["NVCC_CCBIN"] = str(cc_b)
    r2 = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env)
    assert "Built online CUDA runtime library" in r2.stdout
    assert "is fresh" not in r2.stdout
    assert "is fresh" in _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env).stdout

    # 3. Editing NVCC_CCBIN binary in-place MUST rebuild.
    cc_b.write_text(cc_b.read_text(encoding="utf-8") + "# updated\n", encoding="utf-8")
    cc_b.chmod(0o755)
    r3 = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env)
    assert "Built online CUDA runtime library" in r3.stdout
    assert "is fresh" not in r3.stdout

    # 4. Unresolvable NVCC_CCBIN skips cache reuse.
    env["NVCC_CCBIN"] = str(tmp_path / "nonexistent_nvcc_ccbin")
    r4 = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env)
    assert "Skipping cache reuse" in r4.stdout
    assert "Built online CUDA runtime library" in r4.stdout
    assert not id_file.exists()
    r5 = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env)
    assert "Skipping cache reuse" in r5.stdout
    assert "Built online CUDA runtime library" in r5.stdout

    # 5. -ccbin / --compiler-bindir in NVCC_PREPEND_FLAGS or NVCC_APPEND_FLAGS skips cache reuse.
    env.pop("NVCC_CCBIN", None)
    for var_name, flag_val in (
        ("NVCC_PREPEND_FLAGS", f"-ccbin {cc_a}"),
        ("NVCC_APPEND_FLAGS", f"--compiler-bindir={cc_b}"),
    ):
        env_flag = env.copy()
        env_flag[var_name] = flag_val
        rf1 = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env_flag)
        assert "Skipping cache reuse" in rf1.stdout
        assert "Built online CUDA runtime library" in rf1.stdout
        rf2 = _run_build(["--arch", "sm_87", "--jobs", "2", "--output", str(out_so)], env_flag)
        assert "Skipping cache reuse" in rf2.stdout
        assert "Built online CUDA runtime library" in rf2.stdout
        assert "is fresh" not in rf2.stdout
