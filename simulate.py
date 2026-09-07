"""Three experiments that show when routing saves money and when it does not.

    python simulate.py                 # run all three
    python simulate.py blended-rate    # 1. per-request routing arithmetic
    python simulate.py latency-drift   # 2. the speed ranking flips through the day
    python simulate.py agent-loop      # 3. naive vs pinned routing over a 15-turn agent session

Everything runs offline against the mock provider and the simulated
telemetry feeds; all prices are the illustrative constants from
``router/catalog.py``.
"""

from __future__ import annotations

import sys
from typing import Dict, List

from router import DEFAULT_CATALOG, InferenceRouter, Policy, load_router, rank_pool
from router.providers import MockProvider, price_request
from router.telemetry import MetricsRefresher, SimulatedClock

ROUTER_PATH = "routers/coding-router.json"


# --------------------------------------------------------------------------- #
# 1. Blended rate
# --------------------------------------------------------------------------- #


def blended_rate() -> None:
    print("=" * 78)
    print("1. Per-request routing arithmetic")
    print("=" * 78)
    cheap, expensive = 0.10, 3.00
    for cheap_share in (0.5, 0.7, 0.9):
        blended = cheap_share * cheap + (1 - cheap_share) * expensive
        print(f"  {cheap_share:.0%} of requests at ${cheap:.2f}/M + {1 - cheap_share:.0%} at ${expensive:.2f}/M  ->  ${blended:.2f}/M blended")
    print()
    print("  The DIY tax: with a general-purpose model as the classifier, every request pays for")
    print("  two inference calls. For a 10,000-token conversation:")
    ctx = 10_000
    frontier_answer = ctx * expensive / 1e6
    cheap_answer = ctx * cheap / 1e6
    classifier_price = 0.40  # $/M for a general small model reading the whole conversation
    classify = ctx * classifier_price / 1e6
    print(f"    frontier answer   (${expensive:.2f}/M)          ${frontier_answer:.4f}")
    print(f"    cheap answer      (${cheap:.2f}/M)          ${cheap_answer:.4f}")
    print(f"    classification    (${classifier_price:.2f}/M general) ${classify:.4f}   <- {classify / cheap_answer:.0f}x the cheap answer itself")
    easy = 0.7
    no_routing = frontier_answer
    routed_in_proxy = easy * cheap_answer + (1 - easy) * frontier_answer
    routed_billed = classify + routed_in_proxy
    print(f"  Expected cost per request when {easy:.0%} of requests are easy:")
    print(f"    no routing (frontier only)             ${no_routing:.4f}")
    print(f"    routing, in-proxy classifier           ${routed_in_proxy:.4f}   ({1 - routed_in_proxy / no_routing:.0%} saved)")
    print(f"    routing, classifier billed separately  ${routed_billed:.4f}   ({1 - routed_billed / no_routing:.0%} saved)")
    breakeven = (no_routing - routed_in_proxy) / ctx * 1e6
    print(f"  Break-even: a billed classifier erases the savings once it costs more than ${breakeven:.2f}/M.")
    print("  A routing model that runs inside the proxy is not a billed call; it costs ~200 ms instead.")
    print()


# --------------------------------------------------------------------------- #
# 2. Latency drift
# --------------------------------------------------------------------------- #


def latency_drift() -> None:
    print("=" * 78)
    print("2. The speed ranking of one pool across a UTC day")
    print("=" * 78)
    config = load_router(ROUTER_PATH)
    task = config.task("Code Generation")
    clock = SimulatedClock(0)
    metrics = MetricsRefresher(clock=clock)
    print(f"  pool: {task.models}  policy: speed_optimization\n")
    print(f"  {'hour':>5s}  {'1st':>18s}  {'2nd':>18s}  {'3rd':>18s}   ttft ms (1st/2nd/3rd)")
    previous = None
    for hour in range(0, 24, 2):
        clock.set_hour(hour)
        snap = metrics.refresh_now()
        ranking = rank_pool(task.models, Policy.SPEED_OPTIMIZATION, snap)
        names = [c.model for c in ranking.candidates]
        ttfts = "/".join(f"{c.ttft_ms:.0f}" for c in ranking.candidates)
        flip = "  <- order changed" if previous and names != previous else ""
        print(f"  {hour:02d}:00  {names[0]:>18s}  {names[1]:>18s}  {names[2]:>18s}   {ttfts}{flip}")
        previous = names
    print()
    print("  The fastest model at 02:00 is not the fastest at 14:00. A fixed order would be wrong")
    print("  for part of every day; the ranking engine re-sorts from the refreshed snapshot instead.")
    print()


# --------------------------------------------------------------------------- #
# 3. Agent loop
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT = (
    "You are a coding agent working inside the acme-billing repository. You can call the tools "
    "read_file(path), write_file(path, content), run_tests(pattern), search_docs(query), git_diff(). "
    "Follow the repository conventions: type hints everywhere, Decimal for money, pytest for tests, "
    "black formatting, no print statements in library code. Before editing a file, read it. After "
    "editing, run the affected tests and report the result. Keep answers concise. "
) * 48  # ~5k tokens of system prompt + tool definitions, resent on every turn

TURNS: List[str] = [
    "pytest fails in tests/test_invoice.py::test_rounding with AssertionError: expected Decimal('10.00') got Decimal('9.99'). Traceback points at invoice.py line 88 in _round_half_even.",
    "fix this",
    "Now implement the missing validate_currency(code) function in currency.py with unit tests.",
    "Generating 5k invoices takes 12 seconds; profiling shows Decimal.quantize in a hot loop and an N+1 query for customers. Make it faster.",
    "What does the _round_half_even helper do? Write a docstring for it.",
    "Design a transactional outbox schema for publishing invoice events to Kafka, including the polling publisher and idempotency handling.",
    "Implement the outbox publisher polling loop as a script with tests.",
    "Tests fail with IntegrityError: duplicate key value violates unique constraint outbox_pkey. Traceback in publisher.py line 41.",
    "fix this",
    "The polling loop uses 100% CPU because it spins in a busy loop with no sleep. Make it faster and leaner.",
    "Explain the difference between at-least-once and exactly-once delivery in this design and document it.",
    "Write the README section documenting the outbox flow and the publisher usage.",
    "Add retries with exponential backoff to the publisher; implement it with tests.",
    "The retry test is flaky: AssertionError: expected 3 attempts got 2, traceback in tests/test_publisher.py.",
    "Summarize what changed in this session and explain the design decisions in a comment block.",
]


def _run_session(strategy: str, hour: float = 10.0) -> Dict:
    """Play the 15-turn session under one strategy and return the totals."""
    config = load_router(ROUTER_PATH)
    metrics = MetricsRefresher(clock=SimulatedClock(hour))
    provider = MockProvider(metrics=metrics, output_tokens=300)
    router = InferenceRouter(config, metrics=metrics, provider=provider)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    totals = {"strategy": strategy, "input": 0, "cached": 0, "output": 0, "cost": 0.0, "switches": 0, "models": [], "turns": []}
    last_model = None
    session_id = "sess-1"
    for turn in TURNS:
        messages.append({"role": "user", "content": turn})
        if strategy.startswith("single:"):
            result = provider.complete(strategy.split(":", 1)[1], messages, 300)
            model = result.model
        elif strategy == "naive-routing":
            resp = router.complete(messages)  # no affinity id: every turn routed on its own
            result, model = resp.result, resp.model
        elif strategy == "pinned-routing":
            resp = router.complete(messages, affinity_id=session_id)  # routed once, then pinned
            result, model = resp.result, resp.model
        else:
            raise ValueError(strategy)
        messages.append({"role": "assistant", "content": result.content})
        totals["input"] += result.input_tokens
        totals["cached"] += result.cached_tokens
        totals["output"] += result.output_tokens
        totals["cost"] += result.cost_usd
        totals["models"].append(model)
        totals["turns"].append((model, result.input_tokens, result.cached_tokens))
        if last_model is not None and model != last_model:
            totals["switches"] += 1
        last_model = model
    return totals


def price_input(model: str, input_tokens: int, cached_tokens: int) -> float:
    """Input-side cost only (no output tokens) - what prefix caching actually affects."""
    return price_request(DEFAULT_CATALOG, model, input_tokens, cached_tokens, 0)


def agent_loop(hour: float = 10.0) -> List[Dict]:
    print("=" * 78)
    print(f"3. A 15-turn coding-agent session ({len(SYSTEM_PROMPT) // 4:,}-token system prompt resent every turn)")
    print("=" * 78)
    strategies = [
        "single:claude-opus-5",
        "single:claude-sonnet-4.5",
        "single:gpt-5.1",
        "single:glm-5.2",
        "naive-routing",
        "pinned-routing",
    ]
    rows = [_run_session(s, hour) for s in strategies]
    print(f"  {'strategy':26s} {'input tok':>10s} {'cached':>8s} {'cache%':>7s} {'switches':>8s} {'cost $':>10s}   models used")
    for r in rows:
        used = sorted(set(r["models"]))
        print(
            f"  {r['strategy']:26s} {r['input']:>10,} {r['cached']:>8,} {100 * r['cached'] / r['input']:>6.0f}% "
            f"{r['switches']:>8d} {r['cost']:>10.4f}   {', '.join(used)}"
        )
    by = {r["strategy"]: r for r in rows}
    naive, pinned = by["naive-routing"], by["pinned-routing"]
    print()
    print(f"  naive routing vs pinned routing: pinned costs {100 * (1 - pinned['cost'] / naive['cost']):.0f}% less")
    naive_in = sum(price_input(m, i, c) for m, i, c in naive["turns"])
    pinned_in = sum(price_input(m, i, c) for m, i, c in pinned["turns"])
    print(f"  input-token spend alone: pinned ${pinned_in:.4f} vs naive ${naive_in:.4f} ({100 * (1 - pinned_in / naive_in):.0f}% less)")
    dearer = [s for s in ("single:glm-5.2", "single:gpt-5.1") if naive["cost"] > by[s]["cost"]]
    if dearer:
        print(f"  naive routing costs MORE than never routing at all on: {', '.join(x.split(':')[1] for x in dearer)}")
    print()
    print("  Every model switch throws away the prefix cache: the new model re-reads the whole")
    print("  conversation at full price. Pinning pays for one routing decision, then keeps the cache.")
    print()
    return rows


def main(argv: List[str]) -> None:
    which = set(argv) or {"blended-rate", "latency-drift", "agent-loop"}
    if "blended-rate" in which:
        blended_rate()
    if "latency-drift" in which:
        latency_drift()
    if "agent-loop" in which:
        agent_loop()


if __name__ == "__main__":
    main(sys.argv[1:])
