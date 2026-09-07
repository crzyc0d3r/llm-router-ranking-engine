"""Model catalog.

Every number in here is an *illustrative constant* chosen to make the
routing trade-offs visible. They are not live vendor prices or measured
latencies. Swap them for real values (or feed them from the pricing API /
Prometheus adapters in ``telemetry.py``) before drawing conclusions about
any specific provider.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional


@dataclass(frozen=True)
class ModelSpec:
    """Static facts about a model that the ranking engine can use."""

    name: str
    provider: str
    input_price: float          # USD per 1M input tokens
    output_price: float         # USD per 1M output tokens
    cached_input_price: float   # USD per 1M input tokens served from the prefix cache
    base_ttft_ms: float         # time-to-first-token at a quiet hour, milliseconds
    quality: float              # 0..1 benchmark-style capability score
    benchmark_rank: int         # precomputed "optimal" ordering, 1 = best
    rpm_limit: int = 600        # requests per minute before the provider rate-limits

    def blended_price(self, output_share: float = 0.25) -> float:
        """Price per 1M tokens assuming ``output_share`` of tokens are output.

        Agent workloads are input-heavy (context is resent every turn), so the
        default assumes 3 input tokens for every output token.
        """
        return (1.0 - output_share) * self.input_price + output_share * self.output_price


class Catalog:
    """A lookup table of :class:`ModelSpec` keyed by model name."""

    def __init__(self, models: Iterable[ModelSpec]):
        self._models: Dict[str, ModelSpec] = {m.name: m for m in models}
        if not self._models:
            raise ValueError("catalog must contain at least one model")

    def get(self, name: str) -> ModelSpec:
        try:
            return self._models[name]
        except KeyError:
            raise KeyError(f"unknown model {name!r}; known: {sorted(self._models)}") from None

    def __contains__(self, name: object) -> bool:
        return name in self._models

    def names(self) -> List[str]:
        return list(self._models)

    def all(self) -> List[ModelSpec]:
        return list(self._models.values())

    def with_override(self, name: str, **changes) -> "Catalog":
        """Return a copy of the catalog with one model's fields replaced."""
        spec = self.get(name)
        updated = ModelSpec(**{**spec.__dict__, **changes})
        models = [updated if m.name == name else m for m in self._models.values()]
        return Catalog(models)


DEFAULT_MODELS: List[ModelSpec] = [
    ModelSpec("deepseek-v4-flash", "deepseek", 0.08, 0.32, 0.02, 350, 0.72, 6, rpm_limit=1200),
    ModelSpec("glm-5.2", "zai", 0.30, 1.20, 0.06, 500, 0.80, 4, rpm_limit=900),
    ModelSpec("qwen3-coder", "alibaba", 0.40, 1.60, 0.10, 600, 0.78, 5, rpm_limit=900),
    ModelSpec("gpt-5.1", "openai", 1.25, 10.00, 0.125, 700, 0.88, 3, rpm_limit=600),
    ModelSpec("claude-sonnet-4.5", "anthropic", 3.00, 15.00, 0.30, 800, 0.90, 2, rpm_limit=400),
    ModelSpec("claude-opus-5", "anthropic", 5.00, 25.00, 0.50, 1100, 0.95, 1, rpm_limit=200),
]

DEFAULT_CATALOG = Catalog(DEFAULT_MODELS)


def estimate_tokens(text: Optional[str]) -> int:
    """Cheap token estimate (~4 characters per token) used everywhere in the lab."""
    if not text:
        return 0
    return len(text) // 4 + 1
