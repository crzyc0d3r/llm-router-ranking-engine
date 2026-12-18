"""CLI entrypoint for executing the business use-case suite.

Examples:
    python -m use_cases
    python -m use_cases --json
    python -m use_cases --seed 42 --only enterprise_release_gate --json
    python -m use_cases --only customer_support_desk,global_sla_routing
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional, Sequence

from . import USE_CASE_MODULES, run_all

_HEADLINE_KEYS: Dict[str, Sequence[str]] = {
    "customer_support_desk": (
        "cost_savings_vs_naive_pct",
        "cost_savings_vs_frontier_pct",
        "pinned_cache_hit_ratio",
        "broken_pins_recovered",
    ),
    "global_sla_routing": (
        "dynamic_sla_compliance_pct",
        "static_sla_compliance_pct",
        "sla_breaches_avoided_vs_static",
        "diurnal_leader_switches",
    ),
    "finops_spend_governance": (
        "savings_vs_stale_pct",
        "savings_vs_frontier_pct",
        "price_shock_reorders",
        "dynamic_within_budget",
    ),
    "regulated_ops_failover": (
        "resilient_availability_pct",
        "single_primary_availability_pct",
        "midflight_cascade_retries",
        "audit_trail_completeness_pct",
    ),
    "enterprise_release_gate": (
        "candidate_routing_accuracy",
        "candidate_savings_vs_frontier_pct",
        "candidate_approved",
        "drift_blocked_by_gate",
    ),
}


def _parse_only_args(raw_values: Optional[Sequence[str]]) -> Optional[List[str]]:
    if not raw_values:
        return None
    slugs: List[str] = []
    for raw in raw_values:
        parts = raw.split(",")
        for part in parts:
            cleaned = part.strip()
            if not cleaned:
                raise ValueError(
                    f"empty use-case slug in --only argument {raw!r}; "
                    f"valid slugs: {', '.join(USE_CASE_MODULES)}"
                )
            slugs.append(cleaned)
    return slugs


def _format_value(key: str, value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if key.endswith("_pct"):
            return f"{value:.2f}%"
        if key.endswith("_usd"):
            return f"${value:.4f}"
        if key.endswith("_ms"):
            return f"{value:.1f}ms"
        if key.endswith("_rate") or key.endswith("_ratio") or key.endswith("_accuracy"):
            return f"{value:.3f}"
        return f"{value:.4g}"
    return str(value)


def _format_headline_kpis(entry: Dict[str, Any]) -> str:
    slug = str(entry.get("slug", ""))
    metrics = entry.get("metrics") or {}
    preferred = _HEADLINE_KEYS.get(slug)
    keys = [k for k in preferred if k in metrics] if preferred else list(metrics)[:4]
    if not keys:
        keys = list(metrics)[:4]
    return ", ".join(f"{k}={_format_value(k, metrics[k])}" for k in keys)


def _render_human_report(payload: Dict[str, Any], seed: int) -> str:
    entries = payload.get("use_cases", [])
    lines: List[str] = []
    lines.append(f"LLM Router Business Use Cases (seed={seed}, count={len(entries)})")
    lines.append("=" * 102)
    lines.append(f"{'Slug':26s} | {'Title':60s} | {'Status':8s}")
    lines.append("-" * 102)
    for entry in entries:
        slug = str(entry.get("slug", ""))
        title = str(entry.get("title", ""))
        title_cell = title if len(title) <= 60 else title[:57] + "..."
        lines.append(f"{slug:26s} | {title_cell:60s} | OK")
    lines.append("-" * 102)
    for idx, entry in enumerate(entries, start=1):
        lines.append(f"{idx}. {entry.get('title')} [{entry.get('slug')}]")
        lines.append(f"   Summary: {entry.get('summary')}")
        lines.append(f"   KPIs:    {_format_headline_kpis(entry)}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m use_cases",
        description="Run deterministic offline business use cases for the LLM inference router.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output only.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic integer seed (default: 42).",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=None,
        metavar="SLUG",
        help=(
            "Run only selected use-case slug(s); repeatable or comma-separated. "
            f"Valid: {', '.join(USE_CASE_MODULES)}."
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        only = _parse_only_args(args.only)
        payload = run_all(seed=args.seed, only=only)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(_render_human_report(payload, seed=args.seed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
