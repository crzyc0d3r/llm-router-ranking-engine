"""Global follow-the-sun contact center SLA routing use case.

Sweeps UTC hours across APAC, EMEA, and Americas contact center peaks to compare
dynamic speed-optimized routing against a static manual-order router and fixed
single-region model baselines using real diurnal latency telemetry.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence as SequenceABC
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from router import (
    DEFAULT_CATALOG,
    InferenceRouter,
    Policy,
    RouterConfig,
    TaskConfig,
    load_router,
    rank_pool,
)
from router.affinity import AffinityStore
from router.analytics import Analytics, RequestRecord
from router.intent import HeuristicIntentResolver
from router.providers import CompletionResult, MockProvider
from router.telemetry import LatencyFeed, MetricsRefresher, PricingFeed, SimulatedClock

SLUG = "global_sla_routing"
TITLE = "Global Follow-the-Sun Contact Center SLA Routing"
SUMMARY = (
    "Evaluates 24-hour follow-the-sun contact center traffic under diurnal provider "
    "TTFT curves, proving dynamic speed-optimized routing flips between US and Asia "
    "model pools to protect live-chat SLA compliance and slash tail latency."
)
ROUTER_PRESET_PATH = Path(__file__).resolve().parent.parent / "routers" / "global-contact-router.json"

_SYSTEM_PROMPT = (
    "You are a live global contact center assistant supporting real-time customer "
    "chat across APAC, EMEA, and Americas hubs. Keep first-token responses brisk, "
    "cite order or reservation references accurately, and follow regional checkout, "
    "shipping, enterprise sales, and VIP concierge guidelines."
)

_REGION_ORDER: Tuple[str, ...] = ("APAC", "EMEA", "Americas")

_REGION_HUBS: Dict[str, Tuple[str, ...]] = {
    "APAC": ("Tokyo", "Singapore", "Sydney", "Seoul", "Melbourne", "Manila"),
    "EMEA": ("London", "Frankfurt", "Paris", "Amsterdam", "Zurich", "Dubai"),
    "Americas": ("New York", "Chicago", "Toronto", "Austin", "San Francisco", "Sao Paulo"),
}

_WORKFLOW_ORDER: Tuple[str, ...] = (
    "Live Sales Qualification",
    "Order & Shipping Status",
    "Checkout & Payment Help",
    "VIP Concierge Advisory",
)

_WORKFLOW_PROMPTS: Dict[str, Tuple[str, ...]] = {
    "Live Sales Qualification": (
        "Our {hub} procurement buyer needs enterprise pricing tiers and a 250-seat licensing quote plus a live product demo for trial upgrade {ref_id}.",
        "Can sales share a volume discount proposal comparing enterprise plan tiers and seat licensing upgrades for our {hub} team under inquiry {ref_id}?",
        "We want to qualify for an enterprise trial upgrade in {hub} and request custom sales quotes for 400 buyer seats on proposal {ref_id}.",
    ),
    "Order & Shipping Status": (
        "Please check courier tracking and shipment transit ETA for parcel {ref_id} dispatched from our {hub} warehouse with a customs clearance delay.",
        "Order {ref_id} is arriving late in {hub}; share the carrier shipping status, delivery window, and package warehouse dispatch update.",
        "Our damaged parcel replacement {ref_id} bound for {hub} needs updated courier tracking numbers and transit shipping confirmation.",
    ),
    "Checkout & Payment Help": (
        "Shopping cart checkout failed in {hub} on transaction {ref_id} after a declined credit card and 3DS payment authorization error.",
        "Customer in {hub} cannot apply promo coupon voucher {ref_id} during checkout and sees a VAT tax calculation and digital wallet payment error.",
        "ApplePay wallet authorization timed out at cart checkout in {hub} for order {ref_id} after a declined card 3DS verification prompt.",
    ),
    "VIP Concierge Advisory": (
        "Platinum loyalty member {ref_id} in {hub} requests bespoke white-glove concierge styling and private lounge reservations for this evening.",
        "Arrange a curated VIP concierge itinerary and dedicated host reservations in {hub} using platinum loyalty redemption {ref_id}.",
        "Exclusive VIP concierge request {ref_id} in {hub}: coordinate private lounge access, bespoke stylist appointment, and curated itinerary.",
    ),
}


@dataclass(frozen=True)
class _TrafficItem:
    request_index: int
    hour_utc: int
    region: str
    session_id: str
    expected_task: str
    prompt: str


def _region_for_hour(hour_utc: int) -> str:
    if 0 <= hour_utc <= 7:
        return "APAC"
    if 8 <= hour_utc <= 15:
        return "EMEA"
    return "Americas"


def _validate_int(value: Any, name: str, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _validate_positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return parsed


def _validate_hours(hours: Optional[Sequence[int]]) -> Tuple[int, ...]:
    if hours is None:
        return tuple(range(24))
    if isinstance(hours, (str, bytes, bytearray, memoryview)) or not isinstance(hours, SequenceABC):
        raise ValueError("hours must be a non-empty sequence of integer hours in [0, 24)")
    if len(hours) == 0:
        raise ValueError("hours must not be empty")
    validated: List[int] = []
    for item in hours:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"each hour must be an integer in [0, 24), got {item!r}")
        if item < 0 or item >= 24:
            raise ValueError(f"each hour must be in [0, 24), got {item}")
        validated.append(item)
    return tuple(validated)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] + weight * (ordered[high] - ordered[low]))


def _sorted_counts(mapping: Dict[str, Any]) -> Dict[str, Any]:
    return {k: mapping[k] for k in sorted(mapping)}


def _round_cost_map(mapping: Dict[str, float]) -> Dict[str, float]:
    return {k: round(mapping[k], 6) for k in sorted(mapping)}


def _build_static_manual_config(dynamic_config: RouterConfig) -> RouterConfig:
    static_tasks = [
        TaskConfig(
            name=task.name,
            description=task.description,
            models=list(task.models),
            policy=Policy.MANUAL_RANKING,
            keywords=list(task.keywords),
            min_quality=task.min_quality,
        )
        for task in dynamic_config.tasks
    ]
    static_cfg = RouterConfig(
        name=f"{dynamic_config.name}-static-manual",
        description=dynamic_config.description,
        tasks=static_tasks,
        fallbacks=list(dynamic_config.fallbacks),
        affinity_ttl_seconds=dynamic_config.affinity_ttl_seconds,
        classifier_overhead_ms=dynamic_config.classifier_overhead_ms,
    )
    static_cfg.validate(DEFAULT_CATALOG)
    return static_cfg


def _build_traffic_stream(
    seed: int,
    hour_schedule: Tuple[int, ...],
    requests_per_hour: int,
) -> List[Tuple[int, str, List[_TrafficItem]]]:
    rng = random.Random(seed)
    stream: List[Tuple[int, str, List[_TrafficItem]]] = []
    global_idx = 0
    for step_idx, hour_utc in enumerate(hour_schedule):
        region = _region_for_hour(hour_utc)
        hubs = _REGION_HUBS[region]
        items: List[_TrafficItem] = []
        for slot in range(requests_per_hour):
            workflow = _WORKFLOW_ORDER[global_idx % len(_WORKFLOW_ORDER)]
            templates = _WORKFLOW_PROMPTS[workflow]
            tmpl = templates[rng.randrange(len(templates))]
            hub = hubs[(step_idx + slot + rng.randrange(len(hubs))) % len(hubs)]
            ref_id = f"{region[:2].upper()}-{hour_utc:02d}{slot:02d}-{rng.randrange(1000, 9999)}"
            prompt = tmpl.format(hub=hub, ref_id=ref_id)
            session_id = f"chat-{seed}-s{step_idx:02d}-h{hour_utc:02d}-r{slot:02d}"
            items.append(
                _TrafficItem(
                    request_index=global_idx,
                    hour_utc=hour_utc,
                    region=region,
                    session_id=session_id,
                    expected_task=workflow,
                    prompt=prompt,
                )
            )
            global_idx += 1
        stream.append((hour_utc, region, items))
    return stream


def _summarize_latency_stats(ttfts: Sequence[float], sla_ttft_ms: float) -> Dict[str, Any]:
    total = len(ttfts)
    compliant = sum(1 for val in ttfts if val <= sla_ttft_ms)
    breaches = total - compliant
    return {
        "requests": total,
        "sla_compliant": compliant,
        "sla_breaches": breaches,
        "sla_compliance_pct": round((compliant / total) * 100.0, 2) if total else 0.0,
        "mean_ttft_ms": round(sum(ttfts) / total, 1) if total else 0.0,
        "p50_ttft_ms": round(_percentile(ttfts, 50.0), 1),
        "p95_ttft_ms": round(_percentile(ttfts, 95.0), 1),
        "min_ttft_ms": round(min(ttfts), 1) if total else 0.0,
        "max_ttft_ms": round(max(ttfts), 1) if total else 0.0,
    }


def _run_router_strategy(
    strategy_name: str,
    config: RouterConfig,
    stream: Sequence[Tuple[int, str, List[_TrafficItem]]],
    sla_ttft_ms: float,
    output_tokens: int,
) -> Dict[str, Any]:
    initial_hour = float(stream[0][0]) if stream else 0.0
    clock = SimulatedClock(initial_hour)
    pricing_feed = PricingFeed(DEFAULT_CATALOG)
    latency_feed = LatencyFeed(DEFAULT_CATALOG)
    metrics = MetricsRefresher(
        pricing=pricing_feed,
        latency=latency_feed,
        clock=clock,
        catalog=DEFAULT_CATALOG,
    )
    provider = MockProvider(catalog=DEFAULT_CATALOG, metrics=metrics, output_tokens=output_tokens)
    affinity = AffinityStore(ttl_seconds=config.affinity_ttl_seconds, clock=clock.now)
    analytics = Analytics()
    resolver = HeuristicIntentResolver(config.tasks)
    router = InferenceRouter(
        config=config,
        catalog=DEFAULT_CATALOG,
        metrics=metrics,
        intent_resolver=resolver,
        provider=provider,
        affinity=affinity,
        analytics=analytics,
    )

    ttfts: List[float] = []
    ttfts_with_classifier: List[float] = []
    region_ttfts: Dict[str, List[float]] = {r: [] for r in _REGION_ORDER}
    region_ttfts_with_classifier: Dict[str, List[float]] = {r: [] for r in _REGION_ORDER}
    classifier_overhead_total = 0.0
    routing_correct = 0
    models_used: List[str] = []

    for hour_utc, region, items in stream:
        clock.set_hour(float(hour_utc))
        metrics.refresh_now()
        affinity.sweep()
        for item in items:
            messages = [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": item.prompt},
            ]
            resp = router.complete(
                messages,
                affinity_id=item.session_id,
                max_output_tokens=output_tokens,
            )
            ttft = float(resp.result.ttft_ms)
            overhead = float(resp.decision.classifier_overhead_ms)
            end_to_end_ttft = ttft + overhead
            ttfts.append(ttft)
            ttfts_with_classifier.append(end_to_end_ttft)
            region_ttfts[region].append(ttft)
            region_ttfts_with_classifier[region].append(end_to_end_ttft)
            classifier_overhead_total += overhead
            models_used.append(resp.model)
            if resp.decision.task == item.expected_task:
                routing_correct += 1
            clock.advance(60.0)
        clock.advance(3600.0)

    rep = analytics.report()
    lat_stats = _summarize_latency_stats(ttfts, sla_ttft_ms)
    e2e_stats = _summarize_latency_stats(ttfts_with_classifier, sla_ttft_ms)
    total = len(ttfts)
    summary = {
        "strategy": strategy_name,
        **lat_stats,
        "classifier_overhead_ms_per_request": round(classifier_overhead_total / total, 1) if total else 0.0,
        "sla_compliant_with_classifier_ms": e2e_stats["sla_compliant"],
        "sla_breaches_with_classifier_ms": e2e_stats["sla_breaches"],
        "sla_compliance_with_classifier_ms_pct": e2e_stats["sla_compliance_pct"],
        "mean_ttft_with_classifier_ms": e2e_stats["mean_ttft_ms"],
        "p50_ttft_with_classifier_ms": e2e_stats["p50_ttft_ms"],
        "p95_ttft_with_classifier_ms": e2e_stats["p95_ttft_ms"],
        "total_cost_usd": rep["total_cost_usd"],
        "model_match_rate": rep["model_match_rate"],
        "fallback_rate": rep["fallback_rate"],
        "routing_accuracy_pct": round((routing_correct / total) * 100.0, 2) if total else 0.0,
        "models_used": sorted(set(models_used)),
        "by_task": _sorted_counts(rep["by_task"]),
        "by_model": _sorted_counts(rep["by_model"]),
        "cost_by_model": _round_cost_map(rep["cost_by_model"]),
    }
    return {
        "summary": summary,
        "region_ttfts": region_ttfts,
        "region_ttfts_with_classifier": region_ttfts_with_classifier,
    }


def _run_single_model_strategy(
    strategy_name: str,
    model_name: str,
    stream: Sequence[Tuple[int, str, List[_TrafficItem]]],
    sla_ttft_ms: float,
    output_tokens: int,
) -> Dict[str, Any]:
    initial_hour = float(stream[0][0]) if stream else 0.0
    clock = SimulatedClock(initial_hour)
    pricing_feed = PricingFeed(DEFAULT_CATALOG)
    latency_feed = LatencyFeed(DEFAULT_CATALOG)
    metrics = MetricsRefresher(
        pricing=pricing_feed,
        latency=latency_feed,
        clock=clock,
        catalog=DEFAULT_CATALOG,
    )
    provider = MockProvider(catalog=DEFAULT_CATALOG, metrics=metrics, output_tokens=output_tokens)
    analytics = Analytics()

    ttfts: List[float] = []
    region_ttfts: Dict[str, List[float]] = {r: [] for r in _REGION_ORDER}

    for hour_utc, region, items in stream:
        clock.set_hour(float(hour_utc))
        metrics.refresh_now()
        for item in items:
            messages = [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": item.prompt},
            ]
            comp: CompletionResult = provider.complete(
                model_name,
                messages,
                max_output_tokens=output_tokens,
            )
            ttft = float(comp.ttft_ms)
            ttfts.append(ttft)
            region_ttfts[region].append(ttft)
            analytics.record(
                RequestRecord(
                    task=item.expected_task,
                    model=comp.model,
                    pinned=False,
                    fallback=False,
                    cascade_steps=0,
                    input_tokens=comp.input_tokens,
                    cached_tokens=comp.cached_tokens,
                    output_tokens=comp.output_tokens,
                    cost_usd=comp.cost_usd,
                    decision_ms=0.0,
                    ttft_ms=comp.ttft_ms,
                )
            )
            clock.advance(60.0)
        clock.advance(3600.0)

    rep = analytics.report()
    lat_stats = _summarize_latency_stats(ttfts, sla_ttft_ms)
    summary = {
        "strategy": strategy_name,
        **lat_stats,
        "classifier_overhead_ms_per_request": 0.0,
        "sla_compliant_with_classifier_ms": lat_stats["sla_compliant"],
        "sla_breaches_with_classifier_ms": lat_stats["sla_breaches"],
        "sla_compliance_with_classifier_ms_pct": lat_stats["sla_compliance_pct"],
        "mean_ttft_with_classifier_ms": lat_stats["mean_ttft_ms"],
        "p50_ttft_with_classifier_ms": lat_stats["p50_ttft_ms"],
        "p95_ttft_with_classifier_ms": lat_stats["p95_ttft_ms"],
        "total_cost_usd": rep["total_cost_usd"],
        "models_used": [model_name],
        "by_task": _sorted_counts(rep["by_task"]),
        "by_model": _sorted_counts(rep["by_model"]),
        "cost_by_model": _round_cost_map(rep["cost_by_model"]),
    }
    return {"summary": summary, "region_ttfts": region_ttfts}


def _build_leader_timeline(
    config: RouterConfig,
    hour_schedule: Tuple[int, ...],
) -> Tuple[List[Dict[str, Any]], Dict[str, int], int]:
    clock = SimulatedClock(float(hour_schedule[0]))
    metrics = MetricsRefresher(
        pricing=PricingFeed(DEFAULT_CATALOG),
        latency=LatencyFeed(DEFAULT_CATALOG),
        clock=clock,
        catalog=DEFAULT_CATALOG,
    )
    pool_models = sorted({m for task in config.tasks for m in task.models})
    prev_leader: Dict[str, Optional[str]] = {task.name: None for task in config.tasks}
    switches_by_task: Dict[str, int] = {task.name: 0 for task in config.tasks}
    timeline: List[Dict[str, Any]] = []
    total_switches = 0

    for hour_utc in hour_schedule:
        clock.set_hour(float(hour_utc))
        snap = metrics.refresh_now()
        task_leaders: Dict[str, Dict[str, Any]] = {}
        flips_this_hour = 0
        for task in sorted(config.tasks, key=lambda t: t.name):
            ranking = rank_pool(task.models, task.policy, snap, DEFAULT_CATALOG)
            leader = ranking.best.model
            flipped = prev_leader[task.name] is not None and leader != prev_leader[task.name]
            if flipped:
                switches_by_task[task.name] += 1
                total_switches += 1
                flips_this_hour += 1
            task_leaders[task.name] = {
                "leader": leader,
                "ttft_ms": ranking.best.ttft_ms,
                "pool_order": ranking.ordered_models(),
                "flipped_from_prev": flipped,
            }
            prev_leader[task.name] = leader

        model_ttfts = {m: snap.ttft(m) for m in pool_models}
        timeline.append(
            {
                "hour_utc": hour_utc,
                "region": _region_for_hour(hour_utc),
                "model_ttft_ms": model_ttfts,
                "task_leaders": task_leaders,
                "flips_this_hour": flips_this_hour,
            }
        )

    return timeline, _sorted_counts(switches_by_task), total_switches


def run(
    seed: int = 42,
    requests_per_hour: int = 6,
    sla_ttft_ms: float = 1100.0,
    hours: Optional[Sequence[int]] = None,
    output_tokens: int = 120,
) -> Dict[str, Any]:
    """Run the global follow-the-sun contact center SLA routing benchmark."""
    seed = _validate_int(seed, "seed")
    requests_per_hour = _validate_int(requests_per_hour, "requests_per_hour", minimum=1)
    sla_ttft_ms = _validate_positive_float(sla_ttft_ms, "sla_ttft_ms")
    hour_schedule = _validate_hours(hours)
    output_tokens = _validate_int(output_tokens, "output_tokens", minimum=1)

    dynamic_config = load_router(ROUTER_PRESET_PATH, catalog=DEFAULT_CATALOG)
    static_config = _build_static_manual_config(dynamic_config)
    stream = _build_traffic_stream(
        seed=seed,
        hour_schedule=hour_schedule,
        requests_per_hour=requests_per_hour,
    )

    dynamic_run = _run_router_strategy(
        strategy_name="dynamic_speed_routing",
        config=dynamic_config,
        stream=stream,
        sla_ttft_ms=sla_ttft_ms,
        output_tokens=output_tokens,
    )
    static_run = _run_router_strategy(
        strategy_name="static_manual_order",
        config=static_config,
        stream=stream,
        sla_ttft_ms=sla_ttft_ms,
        output_tokens=output_tokens,
    )
    us_run = _run_single_model_strategy(
        strategy_name="single_provider_us",
        model_name="gpt-5.1",
        stream=stream,
        sla_ttft_ms=sla_ttft_ms,
        output_tokens=output_tokens,
    )
    asia_run = _run_single_model_strategy(
        strategy_name="single_provider_asia",
        model_name="glm-5.2",
        stream=stream,
        sla_ttft_ms=sla_ttft_ms,
        output_tokens=output_tokens,
    )

    timeline, switches_by_task, diurnal_leader_switches = _build_leader_timeline(
        dynamic_config,
        hour_schedule,
    )

    hours_by_region: Dict[str, List[int]] = {r: [] for r in _REGION_ORDER}
    for h in hour_schedule:
        hours_by_region[_region_for_hour(h)].append(h)

    by_region: Dict[str, Dict[str, Any]] = {}
    for region in _REGION_ORDER:
        dyn_vals = dynamic_run["region_ttfts"][region]
        if not dyn_vals:
            continue
        dyn_reg = _summarize_latency_stats(dyn_vals, sla_ttft_ms)
        dyn_e2e_reg = _summarize_latency_stats(dynamic_run["region_ttfts_with_classifier"][region], sla_ttft_ms)
        sta_reg = _summarize_latency_stats(static_run["region_ttfts"][region], sla_ttft_ms)
        sta_e2e_reg = _summarize_latency_stats(static_run["region_ttfts_with_classifier"][region], sla_ttft_ms)
        us_reg = _summarize_latency_stats(us_run["region_ttfts"][region], sla_ttft_ms)
        asia_reg = _summarize_latency_stats(asia_run["region_ttfts"][region], sla_ttft_ms)
        by_region[region] = {
            "hours_utc": hours_by_region[region],
            "requests": dyn_reg["requests"],
            "dynamic_sla_compliance_pct": dyn_reg["sla_compliance_pct"],
            "dynamic_sla_compliance_with_classifier_ms_pct": dyn_e2e_reg["sla_compliance_pct"],
            "static_sla_compliance_pct": sta_reg["sla_compliance_pct"],
            "static_sla_compliance_with_classifier_ms_pct": sta_e2e_reg["sla_compliance_pct"],
            "us_single_sla_compliance_pct": us_reg["sla_compliance_pct"],
            "asia_single_sla_compliance_pct": asia_reg["sla_compliance_pct"],
            "dynamic_mean_ttft_ms": dyn_reg["mean_ttft_ms"],
            "dynamic_mean_ttft_with_classifier_ms": dyn_e2e_reg["mean_ttft_ms"],
            "static_mean_ttft_ms": sta_reg["mean_ttft_ms"],
            "static_mean_ttft_with_classifier_ms": sta_e2e_reg["mean_ttft_ms"],
            "dynamic_p95_ttft_ms": dyn_reg["p95_ttft_ms"],
            "dynamic_p95_ttft_with_classifier_ms": dyn_e2e_reg["p95_ttft_ms"],
            "static_p95_ttft_ms": sta_reg["p95_ttft_ms"],
            "static_p95_ttft_with_classifier_ms": sta_e2e_reg["p95_ttft_ms"],
            "sla_breaches_avoided_vs_static": sta_reg["sla_breaches"] - dyn_reg["sla_breaches"],
        }

    dyn_sum = dynamic_run["summary"]
    sta_sum = static_run["summary"]
    us_sum = us_run["summary"]
    asia_sum = asia_run["summary"]

    total_requests = len(hour_schedule) * requests_per_hour
    breaches_avoided_vs_static = sta_sum["sla_breaches"] - dyn_sum["sla_breaches"]

    metrics_out = {
        "total_requests": total_requests,
        "hours_simulated": len(hour_schedule),
        "sla_ttft_ms": round(sla_ttft_ms, 1),
        "dynamic_sla_compliance_pct": dyn_sum["sla_compliance_pct"],
        "static_sla_compliance_pct": sta_sum["sla_compliance_pct"],
        "us_single_sla_compliance_pct": us_sum["sla_compliance_pct"],
        "asia_single_sla_compliance_pct": asia_sum["sla_compliance_pct"],
        "sla_breaches_avoided_vs_static": breaches_avoided_vs_static,
        "dynamic_mean_ttft_ms": dyn_sum["mean_ttft_ms"],
        "static_mean_ttft_ms": sta_sum["mean_ttft_ms"],
        "dynamic_p95_ttft_ms": dyn_sum["p95_ttft_ms"],
        "static_p95_ttft_ms": sta_sum["p95_ttft_ms"],
        "dynamic_sla_compliance_with_classifier_ms_pct": dyn_sum["sla_compliance_with_classifier_ms_pct"],
        "static_sla_compliance_with_classifier_ms_pct": sta_sum["sla_compliance_with_classifier_ms_pct"],
        "dynamic_mean_ttft_with_classifier_ms": dyn_sum["mean_ttft_with_classifier_ms"],
        "dynamic_p95_ttft_with_classifier_ms": dyn_sum["p95_ttft_with_classifier_ms"],
        "diurnal_leader_switches": diurnal_leader_switches,
        "dynamic_total_cost_usd": dyn_sum["total_cost_usd"],
    }

    result_out = {
        "configuration": {
            "router_name": dynamic_config.name,
            "sla_ttft_ms": round(sla_ttft_ms, 1),
            "requests_per_hour": requests_per_hour,
            "hours": list(hour_schedule),
            "output_tokens": output_tokens,
            "affinity_ttl_seconds": dynamic_config.affinity_ttl_seconds,
            "classifier_overhead_ms": dynamic_config.classifier_overhead_ms,
        },
        "strategies": {
            "dynamic_speed_routing": dyn_sum,
            "single_provider_asia": asia_sum,
            "single_provider_us": us_sum,
            "static_manual_order": sta_sum,
        },
        "by_region": by_region,
        "leader_switches_by_task": switches_by_task,
        "hourly_leader_timeline": timeline,
    }

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics_out,
        "result": result_out,
    }
