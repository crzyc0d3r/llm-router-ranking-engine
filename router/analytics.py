"""Request analytics: the numbers you look at once real traffic flows.

* **model match rate** – share of requests that resolved to a task. Low
  values mean the task descriptions are too vague or the traffic is not
  what the router was designed for.
* **fallback rate** – share of requests answered by the fallback list
  (no task matched *or* the whole pool failed). If it is high, the task
  descriptions probably need to be more specific.
* **pin hit rate** – share of requests that skipped routing because of a
  session pin.
* **cache hit ratio** – cached input tokens / all input tokens; the direct
  effect of session pinning on the bill.
"""

from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class RequestRecord:
    task: Optional[str]
    model: str
    pinned: bool
    fallback: bool
    cascade_steps: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    cost_usd: float
    decision_ms: float
    ttft_ms: float


class Analytics:
    def __init__(self):
        self._lock = threading.Lock()
        self.requests = 0
        self.matched = 0
        self.fallback = 0
        self.pinned = 0
        self.cascade_steps = 0
        self.failed = 0
        self.input_tokens = 0
        self.cached_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0
        self.decision_ms_total = 0.0
        self.ttft_ms_total = 0.0
        self.by_task: Counter = Counter()
        self.by_model: Counter = Counter()
        self.cost_by_model: Dict[str, float] = {}

    def record(self, rec: RequestRecord) -> None:
        with self._lock:
            self.requests += 1
            if rec.task is not None:
                self.matched += 1
            if rec.fallback:
                self.fallback += 1
            if rec.pinned:
                self.pinned += 1
            self.cascade_steps += rec.cascade_steps
            self.input_tokens += rec.input_tokens
            self.cached_tokens += rec.cached_tokens
            self.output_tokens += rec.output_tokens
            self.cost_usd += rec.cost_usd
            self.decision_ms_total += rec.decision_ms
            self.ttft_ms_total += rec.ttft_ms
            self.by_task[rec.task or "<fallback>"] += 1
            self.by_model[rec.model] += 1
            self.cost_by_model[rec.model] = self.cost_by_model.get(rec.model, 0.0) + rec.cost_usd

    def record_failure(self) -> None:
        with self._lock:
            self.requests += 1
            self.failed += 1

    def report(self) -> Dict:
        with self._lock:
            n = self.requests or 1
            served = self.requests - self.failed
            report = {
                "requests": self.requests,
                "served": served,
                "failed": self.failed,
                "model_match_rate": round(self.matched / n, 3),
                "fallback_rate": round(self.fallback / n, 3),
                "pin_hit_rate": round(self.pinned / n, 3),
                "cascade_retries": self.cascade_steps,
                "input_tokens": self.input_tokens,
                "cached_tokens": self.cached_tokens,
                "cache_hit_ratio": round(self.cached_tokens / self.input_tokens, 3) if self.input_tokens else 0.0,
                "output_tokens": self.output_tokens,
                "total_cost_usd": round(self.cost_usd, 6),
                "avg_decision_ms": round(self.decision_ms_total / served, 2) if served else 0.0,
                "avg_ttft_ms": round(self.ttft_ms_total / served, 1) if served else 0.0,
                "by_task": dict(self.by_task),
                "by_model": dict(self.by_model),
                "cost_by_model": {k: round(v, 6) for k, v in self.cost_by_model.items()},
            }
        report["hints"] = _hints(report)
        return report


def _hints(report: Dict) -> list:
    hints = []
    if report["requests"] >= 10 and report["fallback_rate"] > 0.2:
        hints.append("fallback rate above 20%: task descriptions probably need to be more specific")
    if report["requests"] >= 10 and report["model_match_rate"] < 0.7:
        hints.append("model match rate below 70%: traffic is not matching the configured tasks")
    if report["input_tokens"] >= 10_000 and report["cache_hit_ratio"] < 0.3 and report["pin_hit_rate"] < 0.3:
        hints.append("low cache hit ratio with few pinned requests: send X-Model-Affinity on multi-turn sessions")
    return hints
