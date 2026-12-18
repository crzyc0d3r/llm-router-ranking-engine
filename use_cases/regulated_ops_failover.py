"""Regulated claims and compliance high-availability failover simulation.

Simulates a five-stage operational incident timeline across regulated insurance
and financial operations workflows (Claims Adjudication, AML & Sanctions
Screening, Underwriting Risk Memo, and Policyholder Notice Intake) using
``routers/regulated-ops-router.json``. Exercises live telemetry exclusions,
pinned review session failover and recovery, mid-flight HTTP 429 cascade
retries against a stale metrics snapshot, full-pool outage failover to
router-level fallbacks, and clean post-incident recovery, while verifying 100%
compliance auditability and comparing availability against a single-primary
no-failover baseline.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from router.affinity import AffinityStore
from router.analytics import Analytics
from router.catalog import DEFAULT_CATALOG
from router.config import RouterConfig, load_router
from router.engine import InferenceRouter, NoModelAvailable
from router.intent import HeuristicIntentResolver
from router.providers import (
    BaseProvider,
    CompletionResult,
    Message,
    MockProvider,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    price_request,
)
from router.ranking import Policy, rank_pool
from router.telemetry import LatencyFeed, MetricsRefresher, PricingFeed, SimulatedClock

SLUG = "regulated_ops_failover"
TITLE = "Regulated Claims & Compliance High-Availability Failover"
SUMMARY = (
    "Validates zero-downtime regulated operations across rate-limit storms, "
    "stale-snapshot mid-flight HTTP 429 cascades, broken session pins, and full-pool "
    "outages with 100% compliance audit trails versus a single-primary baseline."
)
ROUTER_PRESET_PATH = (
    Path(__file__).resolve().parent.parent / "routers" / "regulated-ops-router.json"
)

_WORKFLOW_TASKS: Tuple[str, ...] = (
    "AML & Sanctions Screening",
    "Claims Adjudication",
    "Underwriting Risk Memo",
    "Policyholder Notice Intake",
)

_PROMPT_BANK: Dict[str, Tuple[str, ...]] = {
    "AML & Sanctions Screening": (
        (
            "Screen cross-border wire alert {case_id} for AML and OFAC SDN sanctions risk. "
            "Beneficial ownership records show layered shell entities in a high-risk embargoed "
            "jurisdiction with structured transfers just below FinCEN SAR reporting thresholds "
            "and a fuzzy PEP watchlist match requiring enhanced KYC disposition."
        ),
        (
            "Conduct sanctions screening and AML escalation triage on correspondent wire {case_id}. "
            "Evaluate SDN watchlist hits, beneficial owner PEP links, rapid pass-through structuring "
            "patterns, and FinCEN SAR filing obligations before releasing the payment hold."
        ),
    ),
    "Claims Adjudication": (
        (
            "Adjudicate commercial property claim {case_id} from FNOL submission and field adjuster "
            "inspection findings. Verify policy coverage limits, applicable deductible schedules, "
            "water-damage endorsements, named policy exclusions, third-party subrogation recovery "
            "rights, and authorized settlement payout breakdown for the claimant."
        ),
        (
            "Review contested bodily-injury claim {case_id} for final adjudication sign-off. "
            "Cross-check adjuster medical valuation against policy coverage endorsements, deductible "
            "offsets, exclusion clauses, subrogation notice deadlines, and structured settlement payout."
        ),
    ),
    "Underwriting Risk Memo": (
        (
            "Prepare an actuarial underwriting risk memo for commercial portfolio binder {case_id}. "
            "Assess coastal windstorm hazard exposure, catastrophe reinsurance treaty retentions, "
            "five-year loss-ratio development, solvency capital margin impact, and recommended "
            "underwriting pricing tiers prior to treaty renewal."
        ),
        (
            "Draft the senior underwriter risk memo evaluating excess-casualty submission {case_id}. "
            "Analyze actuarial loss-ratio projections, hazard exposure concentration, reinsurance "
            "attachment retention layers, solvency ratios, and conditional binder pricing credits."
        ),
    ),
    "Policyholder Notice Intake": (
        (
            "Process routine policyholder notice intake item {case_id} received via the customer "
            "correspondence portal. Categorize the renewal billing statement inquiry, verify mailing "
            "address and beneficiary update details, issue a confirmation receipt, and dispatch the "
            "requested certificate of insurance."
        ),
        (
            "Classify and acknowledge policyholder intake correspondence {case_id}. Record the "
            "renewal notice confirmation, mailing address correction, beneficiary change receipt, "
            "and automated billing statement acknowledgment in the policyholder portal."
        ),
    ),
}

_FOLLOWUP_BANK: Dict[str, str] = {
    "AML & Sanctions Screening": (
        "Follow-up AML and OFAC sanctions review for {case_id}: incorporate updated KYC beneficial "
        "owner registry extracts, confirm PEP watchlist disposition, and finalize the FinCEN SAR "
        "escalation determination."
    ),
    "Claims Adjudication": (
        "Follow-up claims adjudication review for {case_id}: reconcile supplemental adjuster repair "
        "estimates against coverage endorsements, deductible caps, subrogation eligibility, and "
        "claimant settlement payout terms."
    ),
    "Underwriting Risk Memo": (
        "Follow-up underwriting risk memo review for {case_id}: update actuarial catastrophe "
        "exposure tables, reinsurance treaty retention sensitivity, loss-ratio stress tests, and "
        "final binder pricing authorization."
    ),
}

_STAGE_DEFINITIONS: Tuple[Tuple[str, str, str], ...] = (
    (
        "steady_state",
        "Steady State",
        "All providers healthy; compliance primaries serve traffic and pin active review cases.",
    ),
    (
        "rate_limit_storm",
        "Rate-Limit Storm",
        "Telemetry marks claude-opus-5 and claude-sonnet-4.5 rate-limited; ranker excludes them and breaks affected pins.",
    ),
    (
        "stale_snapshot_midflight_429",
        "Stale Snapshot Mid-Flight HTTP 429",
        "Metrics snapshot reports gpt-5.1 usable while upstream returns transient HTTP 429, triggering live cascade retries.",
    ),
    (
        "full_pool_outage_fallback",
        "Full-Pool Outage & Router Fallback",
        "All three AML pool models (claude-opus-5, claude-sonnet-4.5, gpt-5.1) unavailable/rate-limited; router-level fallback serves traffic.",
    ),
    (
        "recovery",
        "Post-Incident Recovery",
        "All provider faults cleared and expired incident pins swept; compliance primary routing resumes.",
    ),
)


class TransientFaultProvider(BaseProvider):
    """Thin ``BaseProvider`` wrapper around ``MockProvider`` injecting transient upstream faults.

    Models the window between an upstream provider starting to return HTTP 429
    or 503 and the next telemetry snapshot refresh, exercising live mid-flight
    cascade retries inside ``InferenceRouter.complete()``.
    """

    def __init__(self, inner: MockProvider):
        self._inner = inner
        self._transient_rate_limited: Set[str] = set()
        self._transient_unavailable: Set[str] = set()

    def set_transient_rate_limited(self, model: str, active: bool = True) -> None:
        self._inner.catalog.get(model)
        if active:
            self._transient_rate_limited.add(model)
        else:
            self._transient_rate_limited.discard(model)

    def set_transient_unavailable(self, model: str, active: bool = True) -> None:
        self._inner.catalog.get(model)
        if active:
            self._transient_unavailable.add(model)
        else:
            self._transient_unavailable.discard(model)

    def clear_transient_faults(self) -> None:
        self._transient_rate_limited.clear()
        self._transient_unavailable.clear()

    def complete(
        self,
        model: str,
        messages: Sequence[Message],
        max_output_tokens: Optional[int] = None,
    ) -> CompletionResult:
        if model in self._transient_unavailable:
            raise ProviderUnavailable(f"{model}: transient HTTP 503 (stale telemetry snapshot)")
        if model in self._transient_rate_limited:
            raise RateLimited(f"{model}: transient HTTP 429 (stale telemetry snapshot)")
        return self._inner.complete(model, messages, max_output_tokens)


def _validate_int(name: str, value: Any, *, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _validate_float(
    name: str,
    value: Any,
    *,
    min_inclusive: Optional[float] = None,
    max_exclusive: Optional[float] = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}")
    val = float(value)
    if math.isnan(val) or math.isinf(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_inclusive is not None and val < min_inclusive:
        raise ValueError(f"{name} must be >= {min_inclusive}, got {val}")
    if max_exclusive is not None and val >= max_exclusive:
        raise ValueError(f"{name} must be < {max_exclusive}, got {val}")
    if val == 0.0:
        val = 0.0
    return val


def _sanitize_analytics(report: Dict[str, Any]) -> Dict[str, Any]:
    """Return a deterministic analytics summary without wall-clock decision_ms."""
    return {
        "requests": int(report["requests"]),
        "served": int(report["served"]),
        "failed": int(report["failed"]),
        "model_match_rate": float(report["model_match_rate"]),
        "fallback_rate": float(report["fallback_rate"]),
        "pin_hit_rate": float(report["pin_hit_rate"]),
        "cascade_retries": int(report["cascade_retries"]),
        "input_tokens": int(report["input_tokens"]),
        "cached_tokens": int(report["cached_tokens"]),
        "cache_hit_ratio": float(report["cache_hit_ratio"]),
        "output_tokens": int(report["output_tokens"]),
        "total_cost_usd": float(report["total_cost_usd"]),
        "avg_ttft_ms": float(report["avg_ttft_ms"]),
        "by_task": {k: int(v) for k, v in sorted(report["by_task"].items())},
        "by_model": {k: int(v) for k, v in sorted(report["by_model"].items())},
        "cost_by_model": {k: float(v) for k, v in sorted(report["cost_by_model"].items())},
        "hints": list(report["hints"]),
    }


def _compute_healthy_primaries(config: RouterConfig, healthy_snapshot) -> Dict[str, str]:
    """Determine each task's #1 compliance primary under healthy conditions via ``rank_pool``."""
    primaries: Dict[str, str] = {}
    for task in config.tasks:
        ranking = rank_pool(task.models, task.policy, healthy_snapshot, DEFAULT_CATALOG)
        primaries[task.name] = ranking.best.model
    return primaries


def _build_stage_requests(
    stage_id: str,
    requests_per_stage: int,
    rng: random.Random,
    active_sessions: Set[str],
) -> List[Dict[str, Any]]:
    """Generate deterministic regulated operations requests tailored to each incident stage."""
    # Core per-stage patterns: (task_name, affinity_id_or_None, is_followup)
    if stage_id == "steady_state":
        patterns: List[Tuple[str, Optional[str], bool]] = [
            ("AML & Sanctions Screening", "case-aml-001", False),
            ("Claims Adjudication", "case-claim-001", False),
            ("Underwriting Risk Memo", "case-uw-001", False),
            ("Policyholder Notice Intake", None, False),
            ("AML & Sanctions Screening", "case-aml-001", True),
            ("Claims Adjudication", "case-claim-001", True),
        ]
    elif stage_id == "rate_limit_storm":
        patterns = [
            (
                "AML & Sanctions Screening",
                "case-aml-001" if "case-aml-001" in active_sessions else None,
                "case-aml-001" in active_sessions,
            ),
            (
                "Claims Adjudication",
                "case-claim-001" if "case-claim-001" in active_sessions else None,
                "case-claim-001" in active_sessions,
            ),
            ("AML & Sanctions Screening", None, False),
            ("Claims Adjudication", None, False),
            ("Underwriting Risk Memo", None, False),
            ("Policyholder Notice Intake", None, False),
        ]
    elif stage_id == "stale_snapshot_midflight_429":
        patterns = [
            ("Underwriting Risk Memo", None, False),
            (
                "Underwriting Risk Memo",
                "case-uw-001" if "case-uw-001" in active_sessions else None,
                "case-uw-001" in active_sessions,
            ),
            ("Underwriting Risk Memo", None, False),
            ("AML & Sanctions Screening", None, False),
            ("Claims Adjudication", None, False),
            ("Policyholder Notice Intake", None, False),
        ]
    elif stage_id == "full_pool_outage_fallback":
        patterns = [
            ("AML & Sanctions Screening", None, False),
            ("AML & Sanctions Screening", None, False),
            (
                "Claims Adjudication",
                "case-claim-001" if "case-claim-001" in active_sessions else None,
                "case-claim-001" in active_sessions,
            ),
            ("Claims Adjudication", None, False),
            ("Underwriting Risk Memo", None, False),
            ("Policyholder Notice Intake", None, False),
        ]
    else:  # recovery
        patterns = [
            ("AML & Sanctions Screening", None, False),
            ("Claims Adjudication", None, False),
            ("Underwriting Risk Memo", None, False),
            ("Policyholder Notice Intake", None, False),
            ("AML & Sanctions Screening", None, False),
            ("Claims Adjudication", None, False),
        ]

    requests: List[Dict[str, Any]] = []
    for idx in range(requests_per_stage):
        if idx < len(patterns):
            task_name, affinity_id, is_followup = patterns[idx]
        else:
            task_name = _WORKFLOW_TASKS[idx % len(_WORKFLOW_TASKS)]
            affinity_id = None
            is_followup = False

        req_id = f"{stage_id[:4].upper()}-{idx + 1:03d}"
        case_ref = affinity_id or f"OPS-{req_id}"
        if is_followup and task_name in _FOLLOWUP_BANK:
            content = _FOLLOWUP_BANK[task_name].format(case_id=case_ref)
        else:
            templates = _PROMPT_BANK[task_name]
            template = templates[rng.randrange(len(templates))]
            content = template.format(case_id=case_ref)

        requests.append(
            {
                "request_id": req_id,
                "stage": stage_id,
                "expected_task": task_name,
                "affinity_id": affinity_id,
                "messages": [{"role": "user", "content": content}],
            }
        )
    return requests


def _is_broken_pin_event(notes: Sequence[str]) -> bool:
    return any(
        ("pin broken" in note.lower()) or ("pinned model failed" in note.lower())
        for note in notes
    )


def run(
    seed: int = 42,
    requests_per_stage: int = 6,
    hour_of_day: float = 15.0,
    output_tokens: int = 160,
) -> Dict[str, Any]:
    """Execute the 5-stage regulated operations failover and compliance audit simulation."""
    seed = _validate_int("seed", seed)
    requests_per_stage = _validate_int("requests_per_stage", requests_per_stage, minimum=1)
    hour_of_day = _validate_float("hour_of_day", hour_of_day, min_inclusive=0.0, max_exclusive=24.0)
    output_tokens = _validate_int("output_tokens", output_tokens, minimum=1)

    rng = random.Random(seed)
    config = load_router(ROUTER_PRESET_PATH, DEFAULT_CATALOG)
    clock = SimulatedClock(hour_of_day)

    pricing_feed = PricingFeed(DEFAULT_CATALOG)
    latency_feed = LatencyFeed(DEFAULT_CATALOG)
    metrics_refresher = MetricsRefresher(
        pricing=pricing_feed,
        latency=latency_feed,
        clock=clock,
        catalog=DEFAULT_CATALOG,
    )
    healthy_snapshot = metrics_refresher.refresh_now()
    task_primaries = _compute_healthy_primaries(config, healthy_snapshot)

    # Resilient InferenceRouter backed by TransientFaultProvider(MockProvider).
    resilient_mock = MockProvider(
        catalog=DEFAULT_CATALOG,
        metrics=metrics_refresher,
        output_tokens=output_tokens,
    )
    resilient_provider = TransientFaultProvider(resilient_mock)
    affinity_store = AffinityStore(ttl_seconds=config.affinity_ttl_seconds, clock=clock.now)
    resilient_analytics = Analytics()
    resilient_router = InferenceRouter(
        config=config,
        catalog=DEFAULT_CATALOG,
        metrics=metrics_refresher,
        provider=resilient_provider,
        affinity=affinity_store,
        analytics=resilient_analytics,
    )

    # Single-primary no-failover baseline sharing the exact same fault profile.
    baseline_resolver = HeuristicIntentResolver(config.tasks)
    baseline_mock = MockProvider(
        catalog=DEFAULT_CATALOG,
        metrics=metrics_refresher,
        output_tokens=output_tokens,
    )
    baseline_provider = TransientFaultProvider(baseline_mock)

    active_sessions: Set[str] = set()
    all_audit_records: List[Dict[str, Any]] = []
    stage_summaries: List[Dict[str, Any]] = []

    resilient_served = 0
    resilient_failed = 0
    resilient_total_cost = 0.0

    single_primary_served = 0
    single_primary_failed = 0
    single_primary_cost = 0.0
    baseline_failure_reasons: Dict[str, int] = {}

    excluded_audit_events = 0
    rate_limited_exclusions = 0
    unavailable_exclusions = 0
    router_fallback_activations = 0
    broken_pins_recovered = 0
    expired_pins_swept = 0

    for stage_idx, (stage_id, stage_label, fault_profile) in enumerate(_STAGE_DEFINITIONS):
        # Configure stage faults deterministically.
        resilient_provider.clear_transient_faults()
        baseline_provider.clear_transient_faults()

        if stage_id == "steady_state":
            for m in ("claude-opus-5", "claude-sonnet-4.5", "gpt-5.1"):
                latency_feed.set_outage(m, False)
                latency_feed.set_rate_limited(m, False)
        elif stage_id == "rate_limit_storm":
            clock.advance(120.0)
            latency_feed.set_rate_limited("claude-opus-5", True)
            latency_feed.set_rate_limited("claude-sonnet-4.5", True)
        elif stage_id == "stale_snapshot_midflight_429":
            clock.advance(120.0)
            latency_feed.set_rate_limited("claude-opus-5", False)
            latency_feed.set_rate_limited("claude-sonnet-4.5", False)
            # Snapshot reports gpt-5.1 healthy, while upstream raises transient HTTP 429.
            resilient_provider.set_transient_rate_limited("gpt-5.1", True)
            baseline_provider.set_transient_rate_limited("gpt-5.1", True)
        elif stage_id == "full_pool_outage_fallback":
            clock.advance(120.0)
            latency_feed.set_outage("claude-opus-5", True)
            latency_feed.set_outage("claude-sonnet-4.5", True)
            latency_feed.set_rate_limited("gpt-5.1", True)
        elif stage_id == "recovery":
            clock.advance(float(config.affinity_ttl_seconds) + 60.0)
            expired_pins_swept = affinity_store.sweep()
            active_sessions.clear()
            for m in ("claude-opus-5", "claude-sonnet-4.5", "gpt-5.1"):
                latency_feed.set_outage(m, False)
                latency_feed.set_rate_limited(m, False)

        stage_snap = metrics_refresher.refresh_now()
        stage_requests = _build_stage_requests(
            stage_id=stage_id,
            requests_per_stage=requests_per_stage,
            rng=rng,
            active_sessions=active_sessions,
        )

        st_resilient_served = 0
        st_resilient_failed = 0
        st_baseline_served = 0
        st_baseline_failed = 0
        st_excluded = 0
        st_rate_limited = 0
        st_unavailable = 0
        st_cascade_retries = 0
        st_fallbacks = 0
        st_broken_pins = 0
        st_models_served: Dict[str, int] = {}

        for req in stage_requests:
            messages = req["messages"]
            affinity_id = req["affinity_id"]
            expected_task = req["expected_task"]
            primary_model = task_primaries[expected_task]

            # 1. Resilient InferenceRouter execution.
            try:
                resp = resilient_router.complete(
                    messages,
                    affinity_id=affinity_id,
                    max_output_tokens=output_tokens,
                )
            except NoModelAvailable as exc:
                resilient_failed += 1
                st_resilient_failed += 1
                all_audit_records.append(
                    {
                        "request_id": req["request_id"],
                        "stage": stage_id,
                        "task": expected_task,
                        "affinity_id": affinity_id,
                        "primary_model": primary_model,
                        "served_model": None,
                        "primary_used": False,
                        "pinned": False,
                        "fallback_used": True,
                        "excluded": [],
                        "attempts": [],
                        "notes": [str(exc)],
                        "auditable": False,
                    }
                )
            else:
                resilient_served += 1
                st_resilient_served += 1
                if affinity_id:
                    active_sessions.add(affinity_id)

                billed_cost = price_request(
                    DEFAULT_CATALOG,
                    resp.model,
                    resp.result.input_tokens,
                    resp.result.cached_tokens,
                    resp.result.output_tokens,
                    stage_snap.prices,
                )
                resilient_total_cost += billed_cost
                st_models_served[resp.model] = st_models_served.get(resp.model, 0) + 1

                excluded_pairs = [[m, reason] for m, reason in resp.decision.excluded]
                for _m, reason in resp.decision.excluded:
                    excluded_audit_events += 1
                    st_excluded += 1
                    if reason == "rate_limited":
                        rate_limited_exclusions += 1
                        st_rate_limited += 1
                    elif reason == "unavailable":
                        unavailable_exclusions += 1
                        st_unavailable += 1

                failed_attempts = [a for a in resp.attempts if not a.ok]
                st_cascade_retries += len(failed_attempts)

                if resp.fallback_used:
                    router_fallback_activations += 1
                    st_fallbacks += 1

                pin_broken = _is_broken_pin_event(resp.decision.notes)
                if pin_broken:
                    broken_pins_recovered += 1
                    st_broken_pins += 1

                resolved_task = resp.decision.task or expected_task
                resolved_primary = task_primaries.get(resolved_task, primary_model)
                primary_used = resp.model == resolved_primary
                auditable = primary_used or bool(excluded_pairs) or bool(failed_attempts) or pin_broken

                all_audit_records.append(
                    {
                        "request_id": req["request_id"],
                        "stage": stage_id,
                        "task": resolved_task,
                        "affinity_id": affinity_id,
                        "primary_model": resolved_primary,
                        "served_model": resp.model,
                        "primary_used": primary_used,
                        "pinned": resp.pinned,
                        "fallback_used": resp.fallback_used,
                        "excluded": excluded_pairs,
                        "attempts": [
                            {"model": a.model, "ok": a.ok, "error": a.error}
                            for a in resp.attempts
                        ],
                        "notes": list(resp.decision.notes),
                        "auditable": auditable,
                    }
                )

            # 2. Single-primary no-failover baseline execution.
            intent = baseline_resolver.resolve(messages)
            baseline_task = intent.task or expected_task
            baseline_model = task_primaries[baseline_task]
            try:
                base_res = baseline_provider.complete(
                    baseline_model,
                    messages,
                    max_output_tokens=output_tokens,
                )
            except ProviderError as exc:
                single_primary_failed += 1
                st_baseline_failed += 1
                err_kind = exc.__class__.__name__
                baseline_failure_reasons[err_kind] = baseline_failure_reasons.get(err_kind, 0) + 1
            else:
                single_primary_served += 1
                st_baseline_served += 1
                single_primary_cost += price_request(
                    DEFAULT_CATALOG,
                    base_res.model,
                    base_res.input_tokens,
                    base_res.cached_tokens,
                    base_res.output_tokens,
                    stage_snap.prices,
                )

        stage_summaries.append(
            {
                "stage_index": stage_idx + 1,
                "stage_id": stage_id,
                "label": stage_label,
                "fault_profile": fault_profile,
                "requests": len(stage_requests),
                "resilient_served": st_resilient_served,
                "resilient_failed": st_resilient_failed,
                "single_primary_served": st_baseline_served,
                "single_primary_failed": st_baseline_failed,
                "excluded_events": st_excluded,
                "rate_limited_exclusions": st_rate_limited,
                "unavailable_exclusions": st_unavailable,
                "cascade_retries": st_cascade_retries,
                "fallback_activations": st_fallbacks,
                "broken_pins_recovered": st_broken_pins,
                "models_served": {k: st_models_served[k] for k in sorted(st_models_served)},
            }
        )

    total_requests = len(_STAGE_DEFINITIONS) * requests_per_stage
    resilient_availability_pct = round(resilient_served / total_requests * 100.0, 2)
    single_primary_availability_pct = round(single_primary_served / total_requests * 100.0, 2)
    availability_gain_pct_pts = round(
        resilient_availability_pct - single_primary_availability_pct, 2
    )

    auditable_count = sum(1 for rec in all_audit_records if rec["auditable"])
    audit_trail_completeness_pct = round(auditable_count / len(all_audit_records) * 100.0, 2)

    analytics_summary = _sanitize_analytics(resilient_analytics.report())
    midflight_cascade_retries = analytics_summary["cascade_retries"]

    # Collect compact representative audit records covering all five stages (up to 3 per stage).
    sample_audit_records: List[Dict[str, Any]] = []
    for stage_id, _label, _desc in _STAGE_DEFINITIONS:
        stage_recs = [r for r in all_audit_records if r["stage"] == stage_id]
        sample_audit_records.extend(stage_recs[:3])

    metrics: Dict[str, Any] = {
        "total_requests": total_requests,
        "stages_simulated": len(_STAGE_DEFINITIONS),
        "resilient_served": resilient_served,
        "resilient_failed": resilient_failed,
        "resilient_availability_pct": resilient_availability_pct,
        "single_primary_served": single_primary_served,
        "single_primary_failed": single_primary_failed,
        "single_primary_availability_pct": single_primary_availability_pct,
        "availability_gain_pct_pts": availability_gain_pct_pts,
        "excluded_audit_events": excluded_audit_events,
        "rate_limited_exclusions": rate_limited_exclusions,
        "unavailable_exclusions": unavailable_exclusions,
        "midflight_cascade_retries": midflight_cascade_retries,
        "router_fallback_activations": router_fallback_activations,
        "broken_pins_recovered": broken_pins_recovered,
        "expired_pins_swept_on_recovery": expired_pins_swept,
        "audit_trail_completeness_pct": audit_trail_completeness_pct,
        "resilient_total_cost_usd": round(resilient_total_cost, 6),
    }

    result: Dict[str, Any] = {
        "router_preset": config.name,
        "parameters": {
            "seed": seed,
            "requests_per_stage": requests_per_stage,
            "hour_of_day": hour_of_day,
            "output_tokens": output_tokens,
        },
        "policies_exercised": sorted({t.policy.value for t in config.tasks}),
        "task_primaries": {k: task_primaries[k] for k in sorted(task_primaries)},
        "expired_pins_swept_on_recovery": expired_pins_swept,
        "stages": stage_summaries,
        "sample_audit_records": sample_audit_records,
        "baseline_comparison": {
            "resilient_router": {
                "served": resilient_served,
                "failed": resilient_failed,
                "availability_pct": resilient_availability_pct,
                "total_cost_usd": round(resilient_total_cost, 6),
            },
            "single_primary_no_failover": {
                "served": single_primary_served,
                "failed": single_primary_failed,
                "availability_pct": single_primary_availability_pct,
                "total_cost_usd": round(single_primary_cost, 6),
                "failure_reasons": {
                    k: baseline_failure_reasons[k] for k in sorted(baseline_failure_reasons)
                },
            },
        },
        "analytics_summary": analytics_summary,
    }

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": result,
    }
