from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

@dataclass
class ImportContext:

    dtype_map: dict[str, int]
    strict: bool = False
    generic_nodes: list[Any] = field(default_factory=list)
    opset_versions: dict[str, int] = field(default_factory=dict)
    model_path: str | None = None

    def get_dtype(self, name, default):
        return self.dtype_map.get(name, default)

    def get_opset(self, domain):
        from .registry import canonical_domain

        normalized = canonical_domain(domain)
        if normalized not in self.opset_versions:
            shown = normalized or "ai.onnx"
            raise ValueError(f"model does not declare an opset for domain {shown!r}")
        return self.opset_versions[normalized]


class GenericNode:

    def __init__(self, op_type, inputs, outputs, name=None, attributes=None, error=None,
                 domain="", opset=None, diagnostic_kind="node"):
        self.op_type = op_type
        self.inputs = list(inputs) if inputs else []
        self.outputs = list(outputs) if outputs else []
        self.name = name if name else f"{op_type}_{outputs[0] if outputs else 'unknown'}"
        self.attributes = attributes if attributes else {}
        self.error = error
        self.domain = domain or "ai.onnx"
        self.opset = opset
        self.diagnostic_kind = diagnostic_kind
        self.executable = False

    def forward(self, *args):
        raise RuntimeError(
            f"GenericNode is diagnostic-only and cannot execute: "
            f"{self.domain}:{self.op_type} opset={self.opset}: {self.error}"
        )

    def forward_(self, *args):
        raise RuntimeError(
            f"GenericNode has no valid shape semantics: "
            f"{self.domain}:{self.op_type} opset={self.opset}: {self.error}"
        )

    @property
    def parameters(self):
        info = []
        if self.error:
            info.append(f"error={self.error}")
        info.append(f"domain={self.domain}")
        info.append(f"opset={self.opset}")
        for k, v in self.attributes.items():
            val_str = str(v)
            if len(val_str) > 20: val_str = val_str[:17] + "..."
            info.append(f"{k}={val_str}")
        return {"info": "\\n".join(info)}
