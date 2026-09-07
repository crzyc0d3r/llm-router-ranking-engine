"""Phase 2 of a routing decision: rank a task's model pool.

Once intent resolution has narrowed the request to a task, the router
holds a pool of up to three models and must pick one. A fixed order is
brittle because prices change, latency drifts through the day and rate
limits affect availability, so the pool is re-sorted on every decision
using the latest metrics snapshot and the policy the task was configured
with:

* ``cost_efficiency``    – sort by token price (blended input/output)
* ``speed_optimization`` – sort by time to first token
* ``manual_ranking``     – keep the order written in the config
* ``optimal``            – use the benchmarked ordering from the catalog

Unavailable or rate-limited models are excluded (with a reason) rather than
ranked last, so a caller can tell "chosen because cheapest" apart from
"chosen because everything else was down".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Sequence, Tuple

from .catalog import Catalog, DEFAULT_CATALOG
from .telemetry import MetricsSnapshot


class Policy(str, Enum):
    COST_EFFICIENCY = "cost_efficiency"
    SPEED_OPTIMIZATION = "speed_optimization"
    MANUAL_RANKING = "manual_ranking"
    OPTIMAL = "optimal"


@dataclass(frozen=True)
class RankedCandidate:
    model: str
    rank: int
    score: float
    ttft_ms: float
    blended_price: float
    reason: str


@dataclass
class RankingResult:
    policy: Policy
    candidates: List[RankedCandidate] = field(default_factory=list)
    excluded: List[Tuple[str, str]] = field(default_factory=list)

    def ordered_models(self) -> List[str]:
        return [c.model for c in self.candidates]

    @property
    def best(self) -> RankedCandidate:
        if not self.candidates:
            raise LookupError("no usable candidates")
        return self.candidates[0]


def rank_pool(
    pool: Sequence[str],
    policy: Policy,
    snapshot: MetricsSnapshot,
    catalog: Catalog = DEFAULT_CATALOG,
    output_share: float = 0.25,
) -> RankingResult:
    """Order ``pool`` according to ``policy`` using ``snapshot``.

    Sorting is stable, so ties keep the configured order.
    """
    result = RankingResult(policy=policy)
    keyed = []
    for position, model in enumerate(pool):
        spec = catalog.get(model)
        lat = snapshot.latency.get(model)
        if lat is not None and not lat.available:
            result.excluded.append((model, "unavailable"))
            continue
        if lat is not None and lat.rate_limited:
            result.excluded.append((model, "rate_limited"))
            continue
        price = snapshot.prices.get(model)
        blended = (
            (1.0 - output_share) * price.input_price + output_share * price.output_price
            if price is not None
            else spec.blended_price(output_share)
        )
        ttft = lat.ttft_ms if lat is not None else spec.base_ttft_ms

        if policy is Policy.COST_EFFICIENCY:
            key, reason = blended, f"blended price ${blended:.3f}/M"
        elif policy is Policy.SPEED_OPTIMIZATION:
            key, reason = ttft, f"ttft {ttft:.0f} ms"
        elif policy is Policy.MANUAL_RANKING:
            key, reason = float(position), f"configured position {position + 1}"
        elif policy is Policy.OPTIMAL:
            key, reason = float(spec.benchmark_rank), f"benchmark rank {spec.benchmark_rank}"
        else:  # pragma: no cover - Enum makes this unreachable
            raise ValueError(f"unknown policy {policy!r}")
        keyed.append((key, position, model, ttft, blended, reason))

    keyed.sort(key=lambda k: (k[0], k[1]))
    for rank, (key, _pos, model, ttft, blended, reason) in enumerate(keyed, start=1):
        result.candidates.append(
            RankedCandidate(
                model=model,
                rank=rank,
                score=round(key, 4),
                ttft_ms=round(ttft, 1),
                blended_price=round(blended, 4),
                reason=reason,
            )
        )
    return result
