from pathlib import Path

import onnx


def load_model(file_path, *, load_external_data=True):
    if isinstance(file_path, onnx.ModelProto):
        return file_path
    model_path = Path(file_path).expanduser().resolve()
    return onnx.load_model(str(model_path), load_external_data=load_external_data)
