"""Router evaluation: test a router definition against a dataset before shipping it.

    python evaluate.py --router routers/coding-router.json \
                       --dataset datasets/router_eval.jsonl \
                       --min-routing-accuracy 0.9 --max-fallback-rate 0.2

Each dataset row is a JSON object::

    {"id": "bug-01",
     "expected_task": "Bug Fixing",          # or null when the router should fall back
     "difficulty": 0.70,                      # 0..1, how capable the answering model must be
     "messages": [{"role": "user", "content": "..."}],
     "reference": "optional reference answer for the LLM judge"}

The harness routes every row and reports:

* **routing accuracy** – resolved task == expected task (null == fallback)
* **fallback rate**     – rows that ended on the fallback list
* **capability pass**   – the offline judge's proxy for answer quality: does
  the chosen model's catalog ``quality`` clear the row's ``difficulty``?
  With ``--judge llm`` (and a real provider) an LLM judge instead scores the
  actual response for completeness and correctness on a 1-5 scale.
* **cost / latency**    – projected spend per 1k requests and mean TTFT, next
  to an always-use-one-model baseline.

Exit status is non-zero when a threshold is missed, so this can gate a
config change in CI: edit a task description, run the evaluation, and see
whether prompts started falling through to fallbacks before users do.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional

from router import DEFAULT_CATALOG, InferenceRouter, NoModelAvailable, load_router
from router.intent import HeuristicIntentResolver, LLMIntentResolver
from router.providers import MockProvider, OpenAICompatibleProvider, price_request
from router.telemetry import MetricsRefresher, SimulatedClock


@dataclass
class RowResult:
    row_id: str
    expected_task: Optional[str]
    routed_task: Optional[str]
    model: str
    fallback: bool
    cost_usd: float
    ttft_ms: float
    routing_correct: bool
    capability_pass: Optional[bool]
    judge_completeness: Optional[float] = None
    judge_correctness: Optional[float] = None
    error: Optional[str] = None


def load_dataset(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"dataset {path} is empty")
    return rows


class OfflineJudge:
    """Capability proxy: pass if the chosen model's benchmark quality >= difficulty."""

    name = "offline"

    def __init__(self, catalog=DEFAULT_CATALOG):
        self.catalog = catalog

    def judge(self, row: Dict, model: str, content: str) -> Dict:
        quality = self.catalog.get(model).quality
        return {"capability_pass": quality >= float(row.get("difficulty", 0.0))}


class LLMJudge:
    """Scores the real response with an LLM over an OpenAI-compatible endpoint.

    Uses ``ROUTER_JUDGE_BASE_URL`` / ``ROUTER_JUDGE_API_KEY`` / ``ROUTER_JUDGE_MODEL``.
    """

    name = "llm"
    PROMPT = (
        "You grade answers from a coding assistant. Given the user request, an optional reference "
        "answer and the candidate answer, return JSON only: "
        '{"completeness": 1-5, "correctness": 1-5, "notes": "<one sentence>"}.'
    )

    def __init__(self, catalog=DEFAULT_CATALOG):
        self.catalog = catalog
        self.base_url = os.environ.get("ROUTER_JUDGE_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.api_key = os.environ.get("ROUTER_JUDGE_API_KEY", "")
        self.model = os.environ.get("ROUTER_JUDGE_MODEL", "gpt-4.1-mini")

    def judge(self, row: Dict, model: str, content: str) -> Dict:
        user_request = next((m["content"] for m in reversed(row["messages"]) if m["role"] == "user"), "")
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": self.PROMPT},
                {
                    "role": "user",
                    "content": f"REQUEST:\n{user_request}\n\nREFERENCE:\n{row.get('reference', '(none)')}\n\nCANDIDATE:\n{content}",
                },
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310
            payload = json.loads(resp.read().decode("utf-8"))
        text = payload["choices"][0]["message"]["content"]
        start, end = text.find("{"), text.rfind("}")
        verdict = json.loads(text[start : end + 1])
        return {
            "judge_completeness": float(verdict.get("completeness", 0)),
            "judge_correctness": float(verdict.get("correctness", 0)),
            "capability_pass": float(verdict.get("correctness", 0)) >= 4 and float(verdict.get("completeness", 0)) >= 4,
        }


def evaluate(router: InferenceRouter, rows: List[Dict], judge, baseline_model: str) -> Dict:
    results: List[RowResult] = []
    baseline_cost = 0.0
    for row in rows:
        expected = row.get("expected_task")
        try:
            resp = router.complete(row["messages"], affinity_id=f"eval-{row.get('id')}")
        except NoModelAvailable as exc:
            results.append(RowResult(row.get("id", "?"), expected, None, "-", True, 0.0, 0.0, False, None, error=str(exc)))
            continue
        verdict = judge.judge(row, resp.model, resp.result.content)
        results.append(
            RowResult(
                row_id=row.get("id", "?"),
                expected_task=expected,
                routed_task=resp.decision.task,
                model=resp.model,
                fallback=resp.fallback_used,
                cost_usd=resp.result.cost_usd,
                ttft_ms=resp.result.ttft_ms,
                routing_correct=(resp.decision.task == expected),
                capability_pass=verdict.get("capability_pass"),
                judge_completeness=verdict.get("judge_completeness"),
                judge_correctness=verdict.get("judge_correctness"),
            )
        )
        baseline_cost += price_request(
            router.catalog, baseline_model, resp.result.input_tokens, 0, resp.result.output_tokens
        )

    n = len(results)
    served = [r for r in results if r.error is None]
    routed_cost = sum(r.cost_usd for r in served)
    judged = [r for r in served if r.capability_pass is not None]
    summary = {
        "rows": n,
        "errors": n - len(served),
        "routing_accuracy": round(sum(r.routing_correct for r in results) / n, 3),
        "fallback_rate": round(sum(r.fallback for r in results) / n, 3),
        "capability_pass_rate": round(sum(bool(r.capability_pass) for r in judged) / len(judged), 3) if judged else None,
        "judge": judge.name,
        "mean_ttft_ms": round(sum(r.ttft_ms for r in served) / len(served), 1) if served else None,
        "routed_cost_per_1k": round(routed_cost / max(len(served), 1) * 1000, 4),
        "baseline_model": baseline_model,
        "baseline_cost_per_1k": round(baseline_cost / max(len(served), 1) * 1000, 4),
        "savings_vs_baseline": round(1 - routed_cost / baseline_cost, 3) if baseline_cost else None,
        "models": {},
        "misrouted": [
            {"id": r.row_id, "expected": r.expected_task, "got": r.routed_task}
            for r in results
            if not r.routing_correct
        ],
    }
    for r in served:
        summary["models"][r.model] = summary["models"].get(r.model, 0) + 1
    return {"summary": summary, "rows": [r.__dict__ for r in results]}


def print_report(report: Dict) -> None:
    print(f"{'id':18s} {'expected':28s} {'routed':28s} {'model':18s} {'fb':3s} {'cap':4s} {'ttft':>7s} {'cost':>10s}")
    for r in report["rows"]:
        cap = "-" if r["capability_pass"] is None else ("ok" if r["capability_pass"] else "LOW")
        flag = "" if r["routing_correct"] else "  <-- misrouted"
        print(
            f"{r['row_id']:18s} {str(r['expected_task']):28s} {str(r['routed_task']):28s} {r['model']:18s} "
            f"{'y' if r['fallback'] else 'n':3s} {cap:4s} {r['ttft_ms']:7.0f} {r['cost_usd']:10.6f}{flag}"
        )
    s = report["summary"]
    print()
    print(f"routing accuracy      {s['routing_accuracy']:.1%}")
    print(f"fallback rate         {s['fallback_rate']:.1%}")
    if s["capability_pass_rate"] is not None:
        print(f"capability pass rate  {s['capability_pass_rate']:.1%}  (judge: {s['judge']})")
    print(f"mean TTFT             {s['mean_ttft_ms']} ms")
    print(f"cost per 1k requests  ${s['routed_cost_per_1k']:.4f} routed vs ${s['baseline_cost_per_1k']:.4f} always-{s['baseline_model']}", end="")
    if s["savings_vs_baseline"] is not None:
        print(f"  ({s['savings_vs_baseline']:.1%} cheaper)")
    else:
        print()
    print(f"models used           {s['models']}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--router", default="routers/coding-router.json")
    parser.add_argument("--dataset", default="datasets/router_eval.jsonl")
    parser.add_argument("--hour", type=float, default=10.0, help="simulated hour of day for the telemetry snapshot")
    parser.add_argument("--provider", choices=["mock", "openai"], default="mock")
    parser.add_argument("--intent", choices=["heuristic", "llm"], default="heuristic")
    parser.add_argument("--judge", choices=["offline", "llm"], default="offline")
    parser.add_argument("--baseline-model", default="claude-opus-5")
    parser.add_argument("--min-routing-accuracy", type=float, default=0.9)
    parser.add_argument("--max-fallback-rate", type=float, default=0.25)
    parser.add_argument("--min-capability-pass", type=float, default=0.9)
    parser.add_argument("--report", help="write the full JSON report here")
    args = parser.parse_args(argv)

    config = load_router(args.router)
    metrics = MetricsRefresher(clock=SimulatedClock(args.hour))
    provider = MockProvider(metrics=metrics) if args.provider == "mock" else OpenAICompatibleProvider(metrics=metrics)
    resolver = HeuristicIntentResolver(config.tasks) if args.intent == "heuristic" else LLMIntentResolver(config.tasks)
    router = InferenceRouter(config, metrics=metrics, intent_resolver=resolver, provider=provider)
    judge = OfflineJudge(router.catalog) if args.judge == "offline" else LLMJudge(router.catalog)

    report = evaluate(router, load_dataset(args.dataset), judge, args.baseline_model)
    print_report(report)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"\nreport written to {args.report}")

    s = report["summary"]
    failures = []
    if s["routing_accuracy"] < args.min_routing_accuracy:
        failures.append(f"routing accuracy {s['routing_accuracy']:.1%} < {args.min_routing_accuracy:.0%}")
    if s["fallback_rate"] > args.max_fallback_rate:
        failures.append(f"fallback rate {s['fallback_rate']:.1%} > {args.max_fallback_rate:.0%}")
    if s["capability_pass_rate"] is not None and s["capability_pass_rate"] < args.min_capability_pass:
        failures.append(f"capability pass rate {s['capability_pass_rate']:.1%} < {args.min_capability_pass:.0%}")
    if failures:
        print("\nFAILED: " + "; ".join(failures))
        return 1
    print("\nPASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
