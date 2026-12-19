from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import lru_cache
from typing import Any

import onnx


DEFAULT_DOMAIN = ""


def canonical_domain(domain: str | None) -> str:
    return DEFAULT_DOMAIN if domain in (None, "", "ai.onnx") else domain


OP_FACTORY_REGISTRY: dict[tuple[str, str], Callable[..., Any]] = {}
OP_FACTORY_VERSION_SUPPORT: dict[tuple[str, str], frozenset[int]] = {}


def _key(domain: str | None, op_type: str) -> tuple[str, str]:
    return canonical_domain(domain), op_type


def register_factory(
    op_type: str,
    factory: Callable[..., Any] | None = None,
    *,
    domain: str = DEFAULT_DOMAIN,
    versions: Iterable[int] = (17,),
):
    key = _key(domain, op_type)
    supported = frozenset(int(version) for version in versions)
    if not supported:
        raise ValueError(f"Factory {key} must declare at least one supported opset")

    def _decorator(func: Callable[..., Any]):
        OP_FACTORY_REGISTRY[key] = func
        OP_FACTORY_VERSION_SUPPORT[key] = supported
        return func

    if factory is not None:
        return _decorator(factory)
    return _decorator


def declare_factory_versions(
    op_type: str,
    versions: Iterable[int],
    *,
    domain: str = DEFAULT_DOMAIN,
) -> None:
    key = _key(domain, op_type)
    if key not in OP_FACTORY_REGISTRY:
        raise KeyError(f"Cannot declare versions for unregistered factory {key}")
    OP_FACTORY_VERSION_SUPPORT[key] = frozenset(
        set(OP_FACTORY_VERSION_SUPPORT[key]) | {int(version) for version in versions}
    )


@lru_cache(maxsize=None)
def _max_known_opset(domain: str) -> int:
    return max(
        (
            schema.since_version
            for schema in onnx.defs.get_all_schemas_with_history()
            if canonical_domain(schema.domain) == domain
        ),
        default=0,
    )


def lookup_factory(domain: str | None, op_type: str, opset: int):
    normalized_domain = canonical_domain(domain)
    if opset <= 0:
        return None, f"invalid opset {opset}; opset versions must be positive"

    from nn.custom_ops import lookup_custom_op_factory

    custom_factory, custom_rejection = lookup_custom_op_factory(normalized_domain, op_type, opset)
    if custom_factory is not None or custom_rejection is not None:
        return custom_factory, custom_rejection

    from nn.arch_ops import lookup_arch_op_factory

    arch_factory, arch_rejection = lookup_arch_op_factory(normalized_domain, op_type, opset)
    if arch_factory is not None or arch_rejection is not None:
        return arch_factory, arch_rejection

    from nn.llm_ops import lookup_llm_op_factory

    llm_factory, llm_rejection = lookup_llm_op_factory(normalized_domain, op_type, opset)
    if llm_factory is not None or llm_rejection is not None:
        return llm_factory, llm_rejection

    from nn.vlm_ops import lookup_vlm_op_factory

    vlm_factory, vlm_rejection = lookup_vlm_op_factory(normalized_domain, op_type, opset)
    if vlm_factory is not None or vlm_rejection is not None:
        return vlm_factory, vlm_rejection

    known_domains = {key[0] for key in OP_FACTORY_REGISTRY}
    if normalized_domain not in known_domains:
        shown_domain = normalized_domain or "ai.onnx"
        return None, f"unimported domain {shown_domain!r}"
    max_known_opset = _max_known_opset(normalized_domain)
    if opset > max_known_opset:
        shown_domain = normalized_domain or "ai.onnx"
        return None, (
            f"future opset {opset} for domain {shown_domain!r}; "
            f"maximum understood opset is {max_known_opset}"
        )
    keys = [_key(normalized_domain, op_type)]
    if op_type.upper() != op_type:
        keys.append(_key(normalized_domain, op_type.upper()))

    for key in keys:
        factory = OP_FACTORY_REGISTRY.get(key)
        if factory is None:
            continue
        anchors = OP_FACTORY_VERSION_SUPPORT[key]
        schema_domain = key[0]
        schema_op_type = op_type
        try:
            effective_schema = onnx.defs.get_schema(schema_op_type, opset, schema_domain)
        except Exception as error:
            return None, f"no ONNX schema at opset {opset}: {error}"

        supported_revisions = set()
        for anchor in anchors:
            try:
                supported_revisions.add(
                    onnx.defs.get_schema(schema_op_type, anchor, schema_domain).since_version
                )
            except Exception:
                continue
        if effective_schema.since_version not in supported_revisions:
            shown_anchors = ", ".join(str(version) for version in sorted(anchors))
            shown_revisions = ", ".join(str(version) for version in sorted(supported_revisions)) or "none"
            return None, (
                f"unsupported opset {opset} (effective schema revision "
                f"{effective_schema.since_version}); declared anchor opset(s): {shown_anchors}; "
                f"implemented schema revision(s): {shown_revisions}"
            )
        return factory, None

    shown_domain = normalized_domain or "ai.onnx"
    return None, f"operator {op_type!r} is not registered in domain {shown_domain!r}"
