"""The router itself: route -> cascade -> pin.

Every request goes through the same steps:

1. **Pinned?** If the request carries an ``X-Model-Affinity`` id that is
   already pinned (and the pinned model is still usable), skip routing.
2. **Resolve intent.** Compare the conversation with the task descriptions.
3. **Rank the pool.** Sort the matched task's models by its policy using the
   in-memory metrics snapshot. If no task matched, use the fallback list.
4. **Cascade.** Try candidates in order. A model that is down or
   rate-limited is skipped; after the pool is exhausted the router-level
   fallbacks are tried in their configured order.
5. **Pin.** If an affinity id was supplied, pin the model that answered so
   the rest of the session stays on it.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .affinity import AffinityStore
from .analytics import Analytics, RequestRecord
from .catalog import Catalog, DEFAULT_CATALOG
from .config import RouterConfig
from .intent import BaseIntentResolver, HeuristicIntentResolver, IntentResult
from .providers import BaseProvider, CompletionResult, MockProvider, ProviderError
from .ranking import Policy, rank_pool
from .telemetry import MetricsRefresher

Message = Dict[str, str]


class NoModelAvailable(Exception):
    """Every candidate, including the fallbacks, failed."""


@dataclass
class RoutingDecision:
    task: Optional[str]
    policy: Optional[Policy]
    candidates: List[str]
    pool_size: int                      # how many of ``candidates`` came from the task pool
    excluded: List[Tuple[str, str]]
    fallback: bool                      # no task matched -> fallback list used
    pinned: bool
    intent: Optional[IntentResult]
    decision_ms: float                  # measured time spent deciding
    classifier_overhead_ms: float       # modelled cost of a real routing model (0 when pinned)
    snapshot_hour: float
    notes: List[str] = field(default_factory=list)

    @property
    def model(self) -> str:
        return self.candidates[0]

    def to_dict(self) -> Dict:
        return {
            "task": self.task,
            "policy": self.policy.value if self.policy else None,
            "candidates": list(self.candidates),
            "pool_size": self.pool_size,
            "excluded": [list(e) for e in self.excluded],
            "fallback": self.fallback,
            "pinned": self.pinned,
            "intent": self.intent.to_dict() if self.intent else None,
            "decision_ms": round(self.decision_ms, 3),
            "classifier_overhead_ms": self.classifier_overhead_ms,
            "snapshot_hour": round(self.snapshot_hour, 2),
            "notes": list(self.notes),
        }


@dataclass
class Attempt:
    model: str
    ok: bool
    error: Optional[str] = None


@dataclass
class RoutedResponse:
    decision: RoutingDecision
    result: CompletionResult
    attempts: List[Attempt]
    affinity_id: Optional[str]
    router_name: str
    fallback_used: bool

    @property
    def pinned(self) -> bool:
        return self.decision.pinned

    @property
    def model(self) -> str:
        return self.result.model

    def to_openai_dict(self) -> Dict:
        r = self.result
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": r.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": r.content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": r.input_tokens,
                "completion_tokens": r.output_tokens,
                "total_tokens": r.input_tokens + r.output_tokens,
                "prompt_tokens_details": {"cached_tokens": r.cached_tokens},
            },
            "pinned": self.decision.pinned,
            "routing": {
                "router": self.router_name,
                "affinity_id": self.affinity_id,
                "fallback_used": self.fallback_used,
                "attempts": [{"model": a.model, "ok": a.ok, "error": a.error} for a in self.attempts],
                "estimated_cost_usd": round(r.cost_usd, 6),
                "ttft_ms": round(r.ttft_ms, 1),
                **self.decision.to_dict(),
            },
        }


class InferenceRouter:
    def __init__(
        self,
        config: RouterConfig,
        catalog: Catalog = DEFAULT_CATALOG,
        metrics: Optional[MetricsRefresher] = None,
        intent_resolver: Optional[BaseIntentResolver] = None,
        provider: Optional[BaseProvider] = None,
        affinity: Optional[AffinityStore] = None,
        analytics: Optional[Analytics] = None,
    ):
        config.validate(catalog)
        self.config = config
        self.catalog = catalog
        self.metrics = metrics if metrics is not None else MetricsRefresher(catalog=catalog)
        self.intent_resolver = intent_resolver if intent_resolver is not None else HeuristicIntentResolver(config.tasks)
        self.provider = provider if provider is not None else MockProvider(catalog, self.metrics)
        self.affinity = affinity if affinity is not None else AffinityStore(config.affinity_ttl_seconds)
        self.analytics = analytics if analytics is not None else Analytics()

    # ------------------------------------------------------------------ route
    def route(self, messages: Sequence[Message], affinity_id: Optional[str] = None) -> RoutingDecision:
        start = time.perf_counter()
        snap = self.metrics.get()
        notes: List[str] = []

        pin = self.affinity.get(affinity_id)
        if pin is not None:
            lat = snap.latency.get(pin.model)
            if lat is None or lat.usable:
                candidates = [pin.model] + [f for f in self.config.fallbacks if f != pin.model]
                return RoutingDecision(
                    task=pin.task,
                    policy=None,
                    candidates=candidates,
                    pool_size=1,
                    excluded=[],
                    fallback=False,
                    pinned=True,
                    intent=None,
                    decision_ms=(time.perf_counter() - start) * 1000.0,
                    classifier_overhead_ms=0.0,
                    snapshot_hour=snap.hour_of_day,
                    notes=[f"affinity hit: session pinned to {pin.model} ({pin.hits} hits)"],
                )
            self.affinity.release(affinity_id)
            notes.append(f"pin broken: {pin.model} is unavailable, re-routing")

        intent = self.intent_resolver.resolve(messages)
        if intent.task is not None:
            task = self.config.task(intent.task)
            ranking = rank_pool(task.models, task.policy, snap, self.catalog)
            pool = ranking.ordered_models()
            if not pool:
                notes.append("entire pool unavailable, using fallbacks")
            candidates = pool + [f for f in self.config.fallbacks if f not in pool]
            decision = RoutingDecision(
                task=task.name,
                policy=task.policy,
                candidates=candidates,
                pool_size=len(pool),
                excluded=ranking.excluded,
                fallback=False,
                pinned=False,
                intent=intent,
                decision_ms=(time.perf_counter() - start) * 1000.0,
                classifier_overhead_ms=self.config.classifier_overhead_ms,
                snapshot_hour=snap.hour_of_day,
                notes=notes,
            )
        else:
            ranking = rank_pool(self.config.fallbacks, Policy.MANUAL_RANKING, snap, self.catalog)
            notes.append("no task matched; using fallback list")
            decision = RoutingDecision(
                task=None,
                policy=Policy.MANUAL_RANKING,
                candidates=ranking.ordered_models(),
                pool_size=0,
                excluded=ranking.excluded,
                fallback=True,
                pinned=False,
                intent=intent,
                decision_ms=(time.perf_counter() - start) * 1000.0,
                classifier_overhead_ms=self.config.classifier_overhead_ms,
                snapshot_hour=snap.hour_of_day,
                notes=notes,
            )
        return decision

    # --------------------------------------------------------------- complete
    def complete(
        self,
        messages: Sequence[Message],
        affinity_id: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
    ) -> RoutedResponse:
        decision = self.route(messages, affinity_id)
        attempts: List[Attempt] = []
        result: Optional[CompletionResult] = None
        chosen_index = -1
        for i, model in enumerate(decision.candidates):
            try:
                result = self.provider.complete(model, messages, max_output_tokens)
            except ProviderError as exc:
                attempts.append(Attempt(model=model, ok=False, error=str(exc)))
                continue
            attempts.append(Attempt(model=model, ok=True))
            chosen_index = i
            break
        if result is None:
            self.analytics.record_failure()
            raise NoModelAvailable(
                f"all candidates failed: " + "; ".join(f"{a.model}: {a.error}" for a in attempts)
            )

        fallback_used = decision.fallback or chosen_index >= decision.pool_size
        if affinity_id:
            if not decision.pinned or result.model != decision.candidates[0]:
                self.affinity.pin(affinity_id, result.model, decision.task)
                if decision.pinned:
                    decision.notes.append(f"pinned model failed; session re-pinned to {result.model}")

        self.analytics.record(
            RequestRecord(
                task=decision.task,
                model=result.model,
                pinned=decision.pinned,
                fallback=fallback_used,
                cascade_steps=max(len(attempts) - 1, 0),
                input_tokens=result.input_tokens,
                cached_tokens=result.cached_tokens,
                output_tokens=result.output_tokens,
                cost_usd=result.cost_usd,
                decision_ms=decision.decision_ms + decision.classifier_overhead_ms,
                ttft_ms=result.ttft_ms,
            )
        )
        return RoutedResponse(
            decision=decision,
            result=result,
            attempts=attempts,
            affinity_id=affinity_id,
            router_name=self.config.name,
            fallback_used=fallback_used,
        )
