"""Drive a running server through a short multi-turn agent session.

    python server.py --router routers/coding-router.json &
    python client_demo.py --base-url http://127.0.0.1:8080

Sends the same four-turn coding session twice: once without an affinity
header (every turn is routed independently) and once with
``X-Model-Affinity`` (routed once, then pinned). Prints which model
answered, whether the request was pinned, and the cached-token count so
the effect of session pinning on prefix-cache reuse is visible.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
import uuid

SYSTEM_PROMPT = (
    "You are a coding agent working inside the acme-billing repository. Tools: read_file, "
    "write_file, run_tests, search_docs. Always run the tests after a change. " * 12
)

TURNS = [
    "pytest fails in tests/test_invoice.py::test_rounding with AssertionError: expected 10.00 got 9.99. Traceback points at invoice.py line 88.",
    "fix this",
    "Now the invoice generation loop takes 12 seconds for 5k invoices; profiling shows Decimal quantize in a hot loop. Make it faster.",
    "What does the _round_half_even helper do? Write a docstring for it.",
]


def chat(base_url: str, messages, affinity_id=None) -> dict:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps({"messages": messages}).encode("utf-8"),
        headers={"Content-Type": "application/json", **({"X-Model-Affinity": affinity_id} if affinity_id else {})},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def run_session(base_url: str, affinity_id=None) -> float:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    total = 0.0
    for turn in TURNS:
        messages.append({"role": "user", "content": turn})
        payload = chat(base_url, messages, affinity_id)
        routing = payload["routing"]
        usage = payload["usage"]
        cost = routing["estimated_cost_usd"]
        total += cost
        print(
            f"  {routing['task'] or '<fallback>':28s} -> {payload['model']:18s} "
            f"pinned={str(payload['pinned']):5s} cached={usage['prompt_tokens_details']['cached_tokens']:5d}"
            f"/{usage['prompt_tokens']:5d} tokens  ${cost:.6f}"
        )
        messages.append(payload["choices"][0]["message"])
    return total


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    args = parser.parse_args(argv)

    print("Session A - no affinity header (each turn routed independently)")
    a = run_session(args.base_url)
    print(f"  total ${a:.6f}\n")
    print("Session B - X-Model-Affinity set (route once, then pinned)")
    b = run_session(args.base_url, affinity_id=f"sess-{uuid.uuid4().hex[:8]}")
    print(f"  total ${b:.6f}\n")
    if a > 0:
        print(f"Pinned session cost {100 * (a - b) / a:.1f}% less than the independently routed one.")
    print("\nAnalytics:")
    with urllib.request.urlopen(f"{args.base_url.rstrip('/')}/analyze", timeout=10) as resp:  # noqa: S310
        report = json.loads(resp.read().decode("utf-8"))
    for key in ("requests", "model_match_rate", "fallback_rate", "pin_hit_rate", "cache_hit_ratio", "total_cost_usd"):
        print(f"  {key:18s} {report[key]}")
    for hint in report.get("hints", []):
        print(f"  hint: {hint}")


if __name__ == "__main__":
    main()
