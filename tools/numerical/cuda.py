from dataclasses import asdict, dataclass
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


CUDA_VERIFY_DIR = os.environ.get(
    "CUDA_VERIFY_DIR",
    str(Path(__file__).resolve().parents[2] / "cache"),
)


def compute_file_sha256(path):
    if not path:
        return None
    try:
        file_path = os.path.abspath(str(path))
        if not os.path.isfile(file_path):
            return None
        digest = hashlib.sha256()
        with open(file_path, "rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


@dataclass(frozen=True)
class ReferenceArtifact:
    artifact_kind: str
    verifier_name: str
    path: str | None
    sha256: str | None
    backend: str
    executed: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_LAST_REFERENCE_ARTIFACT: ReferenceArtifact | None = None


def reset_last_reference_artifact() -> None:
    global _LAST_REFERENCE_ARTIFACT
    _LAST_REFERENCE_ARTIFACT = None


def get_last_reference_artifact() -> ReferenceArtifact | None:
    return _LAST_REFERENCE_ARTIFACT


def unknown_reference_artifact(op_name: str) -> dict[str, object]:
    return ReferenceArtifact(
        artifact_kind="unknown",
        verifier_name=f"verify_{op_name}",
        path=None,
        sha256=None,
        backend="unknown",
        executed=False,
    ).to_dict()


@dataclass(frozen=True)
class CudaSidecarSpec:

    name: str
    dtype: object
    shape: tuple[int, ...]


@dataclass(frozen=True)
class CudaRunResult:

    output: np.ndarray
    sidecars: dict[str, np.ndarray]
    artifact: ReferenceArtifact | None = None


class CudaVerifierError(RuntimeError):
    def __init__(self, op_name, message, returncode=None, stderr=""):
        self.op_name = op_name
        self.returncode = returncode
        self.stderr = stderr
        details = f"CUDA verifier failed [{op_name}]"
        if returncode is not None:
            details += f" with exit code {returncode}"
        if message:
            details += f": {message}"
        if stderr:
            details += f"\nstderr: {stderr}"
        super().__init__(details)


def _write_array_input(op_name, path, array):
    try:
        np.ascontiguousarray(array).tofile(path)
    except OSError as exc:
        raise CudaVerifierError(op_name, f"failed to write input {path}: {exc}") from exc


def _write_params_input(op_name, path, params_binary):
    try:
        with open(path, "wb") as params_file:
            params_file.write(params_binary)
    except OSError as exc:
        raise CudaVerifierError(op_name, f"failed to write params {path}: {exc}") from exc


def _read_array_output(op_name, path, dtype, shape, label, stderr=""):
    expected_count = int(np.prod(shape))
    expected_bytes = expected_count * np.dtype(dtype).itemsize
    if not os.path.exists(path):
        raise CudaVerifierError(
            op_name,
            f"verifier did not create {label}: {path}",
            stderr=stderr,
        )
    try:
        actual_bytes = os.path.getsize(path)
        if actual_bytes != expected_bytes:
            raise CudaVerifierError(
                op_name,
                f"invalid {label} size: expected {expected_bytes} bytes, got {actual_bytes}",
                stderr=stderr,
            )
        value = np.fromfile(path, dtype=dtype)
        if value.size != expected_count:
            raise CudaVerifierError(
                op_name,
                f"invalid {label} element count: expected {expected_count}, got {value.size}",
                stderr=stderr,
            )
        return value.reshape(shape).copy()
    except CudaVerifierError:
        raise
    except (OSError, ValueError) as exc:
        raise CudaVerifierError(op_name, f"failed to read {label}: {exc}", stderr=stderr) from exc


def run_cuda_ground_truth(
    op_name,
    inputs_f32,
    params_binary=None,
    output_dtype=np.float32,
    target_shape=None,
    sidecars=None,
):
    global _LAST_REFERENCE_ARTIFACT
    _LAST_REFERENCE_ARTIFACT = None

    exe = os.path.abspath(os.path.join(CUDA_VERIFY_DIR, f"verify_{op_name}"))
    if not os.path.isfile(exe):
        _LAST_REFERENCE_ARTIFACT = ReferenceArtifact(
            artifact_kind="standalone_cuda_verifier",
            verifier_name=f"verify_{op_name}",
            path=exe,
            sha256=None,
            backend="standalone_cuda_verifier",
            executed=False,
        )
        raise CudaVerifierError(op_name, f"missing executable: {exe}")

    exe_sha256 = compute_file_sha256(exe)
    _LAST_REFERENCE_ARTIFACT = ReferenceArtifact(
        artifact_kind="standalone_cuda_verifier",
        verifier_name=f"verify_{op_name}",
        path=exe,
        sha256=exe_sha256,
        backend="standalone_cuda_verifier",
        executed=False,
    )

    cuda_inputs = list(inputs_f32)
    sidecar_specs = tuple(sidecars or ())
    for spec in sidecar_specs:
        if os.path.basename(spec.name) != spec.name:
            raise CudaVerifierError(op_name, f"sidecar name must be a basename: {spec.name}")

    try:
        with tempfile.TemporaryDirectory(prefix="onnx-translator-cuda-") as artifact_dir:
            files = []
            for i, array in enumerate(cuda_inputs):
                if array is None:
                    files.append("null")
                    continue
                input_path = os.path.abspath(os.path.join(artifact_dir, f"tmp_in_{i}.bin"))
                _write_array_input(op_name, input_path, array)
                files.append(input_path)

            if params_binary is not None:
                params_path = os.path.abspath(os.path.join(artifact_dir, "tmp_params.bin"))
                _write_params_input(op_name, params_path, params_binary)
                files.append(params_path)

            output_path = os.path.abspath(os.path.join(artifact_dir, "tmp_out.bin"))
            output_count = (
                int(np.prod(target_shape))
                if target_shape is not None
                else int(cuda_inputs[0].size)
            )
            if op_name == "resize":
                params_path = files[-1] if params_binary is not None else None
                if params_path is None:
                    raise CudaVerifierError(op_name, "resize requires params_binary")
                args = [exe, str(output_count), files[0], params_path, output_path]
            else:
                args = [exe, str(output_count), *files, output_path]

            completed = subprocess.run(
                args,
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                cwd=artifact_dir,
            )
            stderr = completed.stderr.strip()
            if completed.returncode != 0:
                raise CudaVerifierError(
                    op_name,
                    "verifier process returned a failure status",
                    returncode=completed.returncode,
                    stderr=stderr,
                )

            final_shape = tuple(target_shape) if target_shape is not None else cuda_inputs[0].shape
            output = _read_array_output(
                op_name,
                output_path,
                output_dtype,
                final_shape,
                "output",
                stderr,
            )

            verified_artifact = ReferenceArtifact(
                artifact_kind="standalone_cuda_verifier",
                verifier_name=f"verify_{op_name}",
                path=exe,
                sha256=exe_sha256,
                backend="standalone_cuda_verifier",
                executed=True,
            )

            if not sidecar_specs:
                _LAST_REFERENCE_ARTIFACT = verified_artifact
                return output

            parsed_sidecars = {}
            for spec in sidecar_specs:
                sidecar_path = os.path.abspath(os.path.join(artifact_dir, spec.name))
                parsed_sidecars[spec.name] = _read_array_output(
                    op_name,
                    sidecar_path,
                    spec.dtype,
                    tuple(spec.shape),
                    f"sidecar {spec.name}",
                    stderr,
                )
            _LAST_REFERENCE_ARTIFACT = verified_artifact
            return CudaRunResult(output=output, sidecars=parsed_sidecars, artifact=verified_artifact)
    except CudaVerifierError:
        raise
    except (OSError, ValueError) as exc:
        raise CudaVerifierError(op_name, str(exc)) from exc
