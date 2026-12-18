"""Business use-case package for the LLM inference router and ranking engine."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from types import ModuleType
from typing import Any, Dict, List, Optional, Tuple

USE_CASE_MODULES: Tuple[str, ...] = (
    "customer_support_desk",
    "global_sla_routing",
    "finops_spend_governance",
    "regulated_ops_failover",
    "enterprise_release_gate",
)

_VALID_SLUGS = frozenset(USE_CASE_MODULES)


def _validate_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    return seed


def _load_module(slug: str) -> ModuleType:
    if not isinstance(slug, str) or slug not in _VALID_SLUGS:
        raise ValueError(
            f"unknown use-case slug {slug!r}; valid slugs: {', '.join(USE_CASE_MODULES)}"
        )
    return importlib.import_module(f"use_cases.{slug}")


def _resolve_selection(only: Optional[Sequence[str]]) -> List[str]:
    if only is None:
        return list(USE_CASE_MODULES)
    if isinstance(only, (str, bytes, bytearray)) or not isinstance(only, Sequence):
        raise ValueError("only must be a sequence of use-case slugs")
    if len(only) == 0:
        raise ValueError("only must contain at least one use-case slug")

    selected: List[str] = []
    seen = set()
    for raw_slug in only:
        if not isinstance(raw_slug, str) or raw_slug not in _VALID_SLUGS:
            raise ValueError(
                f"unknown use-case slug {raw_slug!r}; valid slugs: {', '.join(USE_CASE_MODULES)}"
            )
        if raw_slug not in seen:
            seen.add(raw_slug)
            selected.append(raw_slug)
    return selected


def list_use_cases() -> List[Dict[str, str]]:
    """Return ordered metadata for every registered business use case."""
    items: List[Dict[str, str]] = []
    for slug in USE_CASE_MODULES:
        mod = _load_module(slug)
        items.append(
            {
                "slug": str(mod.SLUG),
                "title": str(mod.TITLE),
                "summary": str(mod.SUMMARY),
                "module": f"use_cases/{slug}.py",
            }
        )
    return items


def run_all(
    seed: int = 42,
    only: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Execute all (or selected) business use cases deterministically."""
    validated_seed = _validate_seed(seed)
    selected = _resolve_selection(only)
    results: List[Dict[str, Any]] = []
    for slug in selected:
        mod = _load_module(slug)
        results.append(mod.run(seed=validated_seed))
    return {"use_cases": results}


__all__ = ["USE_CASE_MODULES", "list_use_cases", "run_all"]
