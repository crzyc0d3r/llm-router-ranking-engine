"""Offline wall-clock, memory, scaling, and domain-KPI benchmark harness.

Examples:
    python -B -m benchmarks.bench_use_cases
    python -B -m benchmarks.bench_use_cases --json
    python -B -m benchmarks.bench_use_cases --runs 15 --seed 42 --json
    python -B -m benchmarks.bench_use_cases --only customer_support_desk,global_sla_routing --runs 5
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import sys
import time
import tracemalloc
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parent.parent)
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from use_cases import USE_CASE_MODULES

_VALID_SLUGS = frozenset(USE_CASE_MODULES)

_QUALITY_METRIC_KEYS: Dict[str, Tuple[str, ...]] = {
    "customer_support_desk": (
        "tickets_processed",
        "total_turns",
        "cost_savings_vs_naive_pct",
        "cost_savings_vs_frontier_pct",
        "cost_savings_vs_midtier_pct",
        "pinned_cache_savings_pct",
        "pinned_vs_naive_cache_share_pct",
        "pinned_vs_naive_model_mix_share_pct",
        "pinned_cache_hit_ratio",
        "naive_cache_hit_ratio",
        "pinned_model_switches",
        "naive_model_switches",
        "pinned_min_quality_violations",
        "naive_min_quality_violations",
        "pin_hit_rate",
        "broken_pins_recovered",
        "tickets_failed",
    ),
    "global_sla_routing": (
        "total_requests",
        "dynamic_sla_compliance_pct",
        "static_sla_compliance_pct",
        "us_single_sla_compliance_pct",
        "asia_single_sla_compliance_pct",
        "sla_breaches_avoided_vs_static",
        "dynamic_mean_ttft_ms",
        "static_mean_ttft_ms",
        "dynamic_p95_ttft_ms",
        "static_p95_ttft_ms",
        "dynamic_sla_compliance_with_classifier_ms_pct",
        "static_sla_compliance_with_classifier_ms_pct",
        "dynamic_p95_ttft_with_classifier_ms",
        "diurnal_leader_switches",
    ),
    "finops_spend_governance": (
        "total_requests",
        "savings_vs_stale_pct",
        "savings_vs_frontier_pct",
        "price_shock_reorders",
        "dynamic_within_budget",
        "stale_within_budget",
        "projected_monthly_dynamic_usd",
        "projected_monthly_stale_usd",
        "model_match_rate",
    ),
    "regulated_ops_failover": (
        "total_requests",
        "resilient_availability_pct",
        "single_primary_availability_pct",
        "availability_gain_pct_pts",
        "midflight_cascade_retries",
        "router_fallback_activations",
        "broken_pins_recovered",
        "expired_pins_swept_on_recovery",
        "rate_limited_exclusions",
        "unavailable_exclusions",
        "audit_trail_completeness_pct",
    ),
    "enterprise_release_gate": (
        "dataset_rows",
        "candidate_routing_accuracy",
        "candidate_fallback_rate",
        "candidate_capability_pass_rate",
        "candidate_savings_vs_frontier_pct",
        "candidate_approved",
        "drifted_routing_accuracy",
        "drifted_fallback_rate",
        "drifted_capability_pass_rate",
        "drift_blocked_by_gate",
        "drifted_misrouted_count",
        "drifted_analytics_hints_count",
    ),
}

_HEADLINE_KPIS: Dict[str, Tuple[str, ...]] = {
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
        "drift_blocked_by_gate",
        "drifted_misrouted_count",
    ),
}

# Representative multi-scale workload definitions:
# (slug, parameter_name, work_unit_metric_key, unit_label, ((scale_name, param_value), ...))
SCALING_PROFILES: Tuple[Tuple[str, str, str, str, Tuple[Tuple[str, int], ...]], ...] = (
    (
        "customer_support_desk",
        "num_tickets",
        "total_turns",
        "turns",
        (("small", 2), ("standard", 6), ("large", 12)),
    ),
    (
        "global_sla_routing",
        "requests_per_hour",
        "total_requests",
        "requests",
        (("small", 2), ("standard", 6), ("large", 12)),
    ),
    (
        "finops_spend_governance",
        "requests_per_phase",
        "total_requests",
        "requests",
        (("small", 8), ("standard", 16), ("large", 32)),
    ),
    (
        "regulated_ops_failover",
        "requests_per_stage",
        "total_requests",
        "requests",
        (("small", 3), ("standard", 6), ("large", 12)),
    ),
)


def _validate_int(value: Any, name: str, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _parse_only_args(raw_values: Optional[Sequence[str]]) -> Optional[List[str]]:
    if not raw_values:
        return None
    slugs: List[str] = []
    for raw in raw_values:
        for part in raw.split(","):
            cleaned = part.strip()
            if not cleaned:
                raise ValueError(
                    f"empty use-case slug in --only argument {raw!r}; "
                    f"valid slugs: {', '.join(USE_CASE_MODULES)}"
                )
            slugs.append(cleaned)
    return slugs


def _resolve_selection(only: Optional[Sequence[str]]) -> List[str]:
    if only is None:
        return list(USE_CASE_MODULES)
    if isinstance(only, (str, bytes, bytearray)) or not isinstance(only, Sequence):
        raise ValueError("only must be a sequence of use-case slugs")
    if len(only) == 0:
        raise ValueError("only must contain at least one use-case slug")

    selected: List[str] = []
    seen = set()
    for slug in only:
        if not isinstance(slug, str) or slug not in _VALID_SLUGS:
            raise ValueError(
                f"unknown use-case slug {slug!r}; valid slugs: {', '.join(USE_CASE_MODULES)}"
            )
        if slug not in seen:
            seen.add(slug)
            selected.append(slug)
    return selected


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Linearly interpolated percentile over a non-empty sorted sequence."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return float(sorted_values[low])
    weight = rank - low
    return float(sorted_values[low] + weight * (sorted_values[high] - sorted_values[low]))


def _summarize_timings(samples_ms: Sequence[float]) -> Dict[str, float]:
    ordered = sorted(samples_ms)
    mean_raw = sum(ordered) / len(ordered)
    p50_raw = _percentile(ordered, 50.0)
    p95_raw = _percentile(ordered, 95.0)
    ops_per_sec = (1000.0 / mean_raw) if mean_raw > 0.0 else 0.0
    return {
        "mean_ms": round(mean_raw, 3),
        "p50_ms": round(p50_raw, 3),
        "p95_ms": round(p95_raw, 3),
        "min_ms": round(ordered[0], 3),
        "max_ms": round(ordered[-1], 3),
        "ops_per_sec": round(ops_per_sec, 2),
    }


def _extract_quality_metrics(slug: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    raw_metrics = payload.get("metrics") or {}
    preferred_keys = _QUALITY_METRIC_KEYS.get(slug)
    if preferred_keys:
        extracted = {k: raw_metrics[k] for k in preferred_keys if k in raw_metrics}
        if extracted:
            return extracted
    return {k: raw_metrics[k] for k in sorted(raw_metrics)}


def _measure_peak_memory_kb(fn, kwargs: Dict[str, Any]) -> float:
    """Measure peak Python heap allocation (KiB) during one clean invocation."""
    gc.collect()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
        current_before = 0
    else:
        tracemalloc.reset_peak()
        current_before, _ = tracemalloc.get_traced_memory()
    try:
        fn(**kwargs)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    return round(max(0, peak_bytes - current_before) / 1024.0, 2)


def benchmark_use_case(
    slug: str,
    runs: int = 15,
    seed: int = 42,
) -> Dict[str, Any]:
    """Benchmark one business use case with 1 warmup run, wall-clock stats, and peak memory."""
    runs = _validate_int(runs, "runs", minimum=1)
    seed = _validate_int(seed, "seed")
    if not isinstance(slug, str) or slug not in _VALID_SLUGS:
        raise ValueError(
            f"unknown use-case slug {slug!r}; valid slugs: {', '.join(USE_CASE_MODULES)}"
        )

    mod = importlib.import_module(f"use_cases.{slug}")
    call_kwargs = {"seed": seed}

    # 1-run warmup so module initialization and lazy caches do not skew timings.
    mod.run(**call_kwargs)

    samples_ms: List[float] = []
    last_payload: Dict[str, Any] = {}
    for _ in range(runs):
        t0 = time.perf_counter()
        last_payload = mod.run(**call_kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(elapsed_ms)

    timing_stats = _summarize_timings(samples_ms)
    peak_memory_kb = _measure_peak_memory_kb(mod.run, call_kwargs)
    quality_metrics = _extract_quality_metrics(slug, last_payload)

    return {
        "slug": slug,
        "runs": runs,
        "mean_ms": timing_stats["mean_ms"],
        "p50_ms": timing_stats["p50_ms"],
        "p95_ms": timing_stats["p95_ms"],
        "min_ms": timing_stats["min_ms"],
        "max_ms": timing_stats["max_ms"],
        "ops_per_sec": timing_stats["ops_per_sec"],
        "peak_memory_kb": peak_memory_kb,
        "quality_metrics": quality_metrics,
    }


def run_scaling_checks(
    selected_slugs: Sequence[str],
    runs: int = 5,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Measure workload scaling across small/standard/large sizes for representative use cases."""
    scaling_runs = _validate_int(runs, "runs", minimum=1)
    seed = _validate_int(seed, "seed")
    selected_set = set(selected_slugs)
    results: List[Dict[str, Any]] = []

    for slug, param_name, unit_key, unit_label, scale_points in SCALING_PROFILES:
        if slug not in selected_set:
            continue
        mod = importlib.import_module(f"use_cases.{slug}")
        points: List[Dict[str, Any]] = []

        for scale_name, param_value in scale_points:
            call_kwargs = {"seed": seed, param_name: param_value}
            # 1 warmup per scale point.
            mod.run(**call_kwargs)

            samples_ms: List[float] = []
            last_payload: Dict[str, Any] = {}
            for _ in range(scaling_runs):
                t0 = time.perf_counter()
                last_payload = mod.run(**call_kwargs)
                samples_ms.append((time.perf_counter() - t0) * 1000.0)

            stats = _summarize_timings(samples_ms)
            raw_mean = sum(samples_ms) / len(samples_ms)
            metrics = last_payload.get("metrics") or {}
            work_units = int(metrics.get(unit_key, param_value))
            ms_per_unit = round(raw_mean / work_units, 4) if work_units > 0 else 0.0

            points.append(
                {
                    "scale": scale_name,
                    "param_value": param_value,
                    "work_units": work_units,
                    "mean_ms": stats["mean_ms"],
                    "p50_ms": stats["p50_ms"],
                    "p95_ms": stats["p95_ms"],
                    "ms_per_unit": ms_per_unit,
                    "ops_per_sec": stats["ops_per_sec"],
                }
            )

        results.append(
            {
                "slug": slug,
                "parameter": param_name,
                "unit_label": unit_label,
                "runs": scaling_runs,
                "points": points,
            }
        )

    return results


def run_benchmarks(
    runs: int = 15,
    seed: int = 42,
    only: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run all (or selected) offline use-case benchmarks plus representative scaling checks."""
    validated_runs = _validate_int(runs, "runs", minimum=1)
    validated_seed = _validate_int(seed, "seed")
    selected = _resolve_selection(only)

    benchmarks = [
        benchmark_use_case(slug=slug, runs=validated_runs, seed=validated_seed)
        for slug in selected
    ]
    scaling_runs = min(validated_runs, 5)
    scaling = run_scaling_checks(selected, runs=scaling_runs, seed=validated_seed)

    return {
        "seed": validated_seed,
        "runs": validated_runs,
        "benchmarks": benchmarks,
        "scaling": scaling,
    }


def _format_kpi_value(key: str, value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if key.endswith("_pct"):
            return f"{value:.2f}%"
        if key.endswith("_usd"):
            return f"${value:.2f}"
        if key.endswith("_ms"):
            return f"{value:.1f}ms"
        if key.endswith("_rate") or key.endswith("_ratio") or key.endswith("_accuracy"):
            return f"{value:.3f}"
        return f"{value:.4g}"
    return str(value)


def _format_headline_kpis(entry: Dict[str, Any]) -> str:
    slug = str(entry.get("slug", ""))
    qm = entry.get("quality_metrics") or {}
    preferred = _HEADLINE_KPIS.get(slug)
    keys = [k for k in preferred if k in qm] if preferred else list(qm)[:4]
    return ", ".join(f"{k}={_format_kpi_value(k, qm[k])}" for k in keys)


def _render_human_report(payload: Dict[str, Any]) -> str:
    benchmarks = payload.get("benchmarks", [])
    scaling = payload.get("scaling", [])
    lines: List[str] = []

    lines.append(
        f"LLM Router Use-Case Benchmarks (seed={payload['seed']}, runs={payload['runs']}, count={len(benchmarks)})"
    )
    lines.append("=" * 112)
    lines.append(
        f"{'Slug':26s} | {'Runs':>4s} | {'Mean ms':>8s} | {'p50 ms':>8s} | {'p95 ms':>8s} | "
        f"{'Min/Max ms':>17s} | {'Ops/s':>8s} | {'Peak KB':>8s}"
    )
    lines.append("-" * 112)
    for row in benchmarks:
        min_max = f"{row['min_ms']:.2f}/{row['max_ms']:.2f}"
        lines.append(
            f"{row['slug']:26s} | {row['runs']:4d} | {row['mean_ms']:8.3f} | "
            f"{row['p50_ms']:8.3f} | {row['p95_ms']:8.3f} | {min_max:>17s} | "
            f"{row['ops_per_sec']:8.2f} | {row['peak_memory_kb']:8.2f}"
        )
    lines.append("-" * 112)
    lines.append("Headline Domain KPIs:")
    for row in benchmarks:
        lines.append(f"  - {row['slug']}: {_format_headline_kpis(row)}")

    if scaling:
        lines.append("")
        lines.append("Workload Scaling Summary:")
        lines.append("-" * 92)
        lines.append(
            f"{'Slug':26s} | {'Scale':9s} | {'Workload':18s} | {'Mean ms':>8s} | {'p95 ms':>8s} | {'ms/unit':>8s}"
        )
        lines.append("-" * 92)
        for group in scaling:
            unit_label = group["unit_label"]
            for pt in group["points"]:
                workload = f"{pt['work_units']} {unit_label}"
                lines.append(
                    f"{group['slug']:26s} | {pt['scale']:9s} | {workload:18s} | "
                    f"{pt['mean_ms']:8.3f} | {pt['p95_ms']:8.3f} | {pt['ms_per_unit']:8.4f}"
                )
        lines.append("-" * 92)

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.bench_use_cases",
        description="Run offline timing, memory, scaling, and KPI benchmarks for router use cases.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit valid machine-readable JSON only.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=15,
        help="Number of timed iterations per use case (must be >= 1; default: 15).",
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
            "Filter to selected use-case slug(s); repeatable or comma-separated. "
            f"Valid: {', '.join(USE_CASE_MODULES)}."
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        only = _parse_only_args(args.only)
        payload = run_benchmarks(runs=args.runs, seed=args.seed, only=only)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(_render_human_report(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
