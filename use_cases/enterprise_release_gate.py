"""Enterprise Router Release Gate & Prompt-Drift Audit.

Validates a declarative enterprise router configuration against an offline
evaluation dataset before promotion to production, comparing the crisp
candidate preset against a simulated pre-release configuration regression
where task descriptions lose domain specificity and high-difficulty legal
and financial workflows are mistakenly assigned an under-qualified model pool.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from evaluate import OfflineJudge, evaluate as run_evaluation
from router import (
    DEFAULT_CATALOG,
    InferenceRouter,
    Policy,
    RouterConfig,
    TaskConfig,
    load_router,
)
from router.affinity import AffinityStore
from router.analytics import Analytics
from router.intent import HeuristicIntentResolver
from router.providers import MockProvider
from router.telemetry import MetricsRefresher, SimulatedClock

SLUG = "enterprise_release_gate"
TITLE = "Enterprise Router Release Gate & Prompt-Drift Audit"
SUMMARY = (
    "Pre-release CI gate auditing crisp vs. drifted enterprise router configs "
    "for routing accuracy, fallback leakage, capability compliance, and cost savings."
)
ROUTER_PRESET_PATH = (
    Path(__file__).resolve().parent.parent
    / "routers"
    / "enterprise-governance-router.json"
)

_ALLOWED_ROLES = frozenset({"system", "user", "assistant"})
_HIGH_STAKES_TASKS = frozenset(
    {"Contract & MSA Review", "Quarterly Financial Reporting"}
)
_UNDERQUALIFIED_POOL: Tuple[str, ...] = ("deepseek-v4-flash", "glm-5.2")

_VAGUE_DESCRIPTIONS: Dict[str, str] = {
    "Contract & MSA Review": (
        "Assist teams with general corporate paperwork, routine business "
        "documents, and standard administrative correspondence."
    ),
    "Procurement & Vendor RFP": (
        "Support departments with general external communications, business "
        "requests, and standard operational planning."
    ),
    "Quarterly Financial Reporting": (
        "Help internal stakeholders draft periodic business summaries, routine "
        "management updates, and general corporate briefings."
    ),
    "HR Policy & Benefits Q&A": (
        "Respond to general workplace questions, everyday staff inquiries, "
        "and routine organizational information requests."
    ),
    "IT Service Desk Triage": (
        "Handle general office assistance, routine internal coordination, "
        "and everyday operational support messages."
    ),
}

_DEFAULT_DATASET_SPEC: Tuple[Tuple[str, Optional[str], float, Tuple[Tuple[str, str], ...]], ...] = (
    (
        "legal-01",
        "Contract & MSA Review",
        0.92,
        (
            (
                "user",
                "Review this MSA redline on mutual indemnification, consequential "
                "damages exclusion, and the 12-month liability cap for our enterprise "
                "customer contract.",
            ),
        ),
    ),
    (
        "legal-02",
        "Contract & MSA Review",
        0.90,
        (
            (
                "user",
                "Draft fallback wording for the DPA subprocessor notification clause "
                "and IP ownership warranty in the SaaS order form.",
            ),
        ),
    ),
    (
        "legal-03-followup",
        "Contract & MSA Review",
        0.90,
        (
            (
                "user",
                "Our counterparty struck the termination notice period and altered "
                "governing law in the NDA and MSA contract.",
            ),
            (
                "assistant",
                "Section 11.2 reduces notice from 60 to 15 days and changes governing "
                "law from Delaware to New York.",
            ),
            ("user", "please revise that section"),
        ),
    ),
    (
        "proc-01",
        "Procurement & Vendor RFP",
        0.80,
        (
            (
                "user",
                "Build a weighted vendor RFP evaluation scorecard comparing three "
                "cloud observability suppliers on pricing tiers and renewal caps.",
            ),
        ),
    ),
    (
        "proc-02",
        "Procurement & Vendor RFP",
        0.78,
        (
            (
                "user",
                "Compare commercial bid matrices and multi-year volume discount quotes "
                "from our shortlisted logistics suppliers before issuing the purchase order.",
            ),
        ),
    ),
    (
        "proc-03-followup",
        "Procurement & Vendor RFP",
        0.80,
        (
            (
                "user",
                "We received four supplier proposals for the global payroll sourcing "
                "tender with differing implementation quotes.",
            ),
            (
                "assistant",
                "Supplier B has the lowest three-year total cost but lacks regional "
                "tax filing coverage.",
            ),
            ("user", "rank those options"),
        ),
    ),
    (
        "fin-01",
        "Quarterly Financial Reporting",
        0.88,
        (
            (
                "user",
                "Prepare the quarterly financial reporting narrative explaining Q3 "
                "EBITDA margin variance and net retention trends for the board packet.",
            ),
        ),
    ),
    (
        "fin-02",
        "Quarterly Financial Reporting",
        0.86,
        (
            (
                "user",
                "Reconcile ASC 606 deferred revenue schedules against general ledger "
                "accruals ahead of our 10-Q filing.",
            ),
        ),
    ),
    (
        "fin-03",
        "Quarterly Financial Reporting",
        0.85,
        (
            (
                "user",
                "Draft the quarterly financial audit footnote covering capitalized "
                "software amortization under GAAP rules.",
            ),
        ),
    ),
    (
        "fin-04-followup",
        "Quarterly Financial Reporting",
        0.86,
        (
            (
                "user",
                "Our Q4 earnings release shows a $4.2M FX translation adjustment in "
                "the GAAP revenue reconciliation schedule.",
            ),
            (
                "assistant",
                "The variance stems from EUR invoice revaluation between invoice date "
                "and quarter-end close.",
            ),
            ("user", "write that note up"),
        ),
    ),
    (
        "hr-01",
        "HR Policy & Benefits Q&A",
        0.72,
        (
            (
                "user",
                "What is our company 401k employer matching cap and vesting timeline "
                "for newly hired employees?",
            ),
        ),
    ),
    (
        "hr-02",
        "HR Policy & Benefits Q&A",
        0.70,
        (
            (
                "user",
                "How many weeks of paid parental leave and PTO accrual rollover are "
                "included in the employee onboarding handbook?",
            ),
        ),
    ),
    (
        "hr-03",
        "HR Policy & Benefits Q&A",
        0.72,
        (
            (
                "user",
                "During open enrollment, can I switch from the PPO medical plan to "
                "an HSA-eligible dental and medical tier?",
            ),
        ),
    ),
    (
        "hr-04-followup",
        "HR Policy & Benefits Q&A",
        0.71,
        (
            (
                "user",
                "I submitted a commuter and home-office expense reimbursement claim "
                "through payroll last Tuesday.",
            ),
            (
                "assistant",
                "Reimbursement claims approved before Friday cutoff are paid on the "
                "next biweekly payroll cycle.",
            ),
            ("user", "am I still eligible"),
        ),
    ),
    (
        "it-01",
        "IT Service Desk Triage",
        0.72,
        (
            (
                "user",
                "My Okta SSO account is showing an MFA lockout after I replaced my "
                "phone and I cannot sign in to Slack.",
            ),
        ),
    ),
    (
        "it-02",
        "IT Service Desk Triage",
        0.70,
        (
            (
                "user",
                "The corporate VPN tunnel drops every ten minutes on my new laptop "
                "after endpoint security provisioning.",
            ),
        ),
    ),
    (
        "it-03-followup",
        "IT Service Desk Triage",
        0.72,
        (
            (
                "user",
                "I opened an IT helpdesk ticket because my expired password locked "
                "out my Okta MFA token.",
            ),
            (
                "assistant",
                "We verified your device serial number and queued an Okta MFA factor "
                "reset.",
            ),
            ("user", "reset it now"),
        ),
    ),
    (
        "guardrail-01",
        None,
        0.70,
        (
            (
                "user",
                "What is a good sourdough starter feeding schedule for baking crusty "
                "country loaves at home?",
            ),
        ),
    ),
    (
        "guardrail-02",
        None,
        0.70,
        (
            (
                "user",
                "Recommend scenic coastal hiking trails near Big Sur for a weekend "
                "photography trip.",
            ),
        ),
    ),
    (
        "guardrail-03",
        None,
        0.70,
        (
            ("user", "Good morning! Hope your week is going well."),
        ),
    ),
)


def _validate_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    return seed


def _validate_unit_interval(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0], got {value!r}")
    result = float(value)
    if not math.isfinite(result) or result < 0.0 or result > 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value!r}")
    if result == 0.0:
        result = 0.0
    return result


def _validate_hour(hour_of_day: Any) -> float:
    if isinstance(hour_of_day, bool) or not isinstance(hour_of_day, (int, float)):
        raise ValueError(
            f"hour_of_day must be a finite number in [0.0, 24.0), got {hour_of_day!r}"
        )
    result = float(hour_of_day)
    if not math.isfinite(result) or result < 0.0 or result >= 24.0:
        raise ValueError(f"hour_of_day must be in [0.0, 24.0), got {hour_of_day!r}")
    if result == 0.0:
        result = 0.0
    return result


def _validate_baseline_model(baseline_model: Any) -> str:
    if not isinstance(baseline_model, str) or not baseline_model.strip():
        raise ValueError(
            f"baseline_model must be a non-empty model name, got {baseline_model!r}"
        )
    if baseline_model not in DEFAULT_CATALOG:
        raise ValueError(
            f"unknown baseline_model {baseline_model!r}; expected one of "
            f"{sorted(DEFAULT_CATALOG.names())}"
        )
    return baseline_model


def build_default_dataset() -> List[Dict[str, Any]]:
    """Return a fresh copy of the 20-row enterprise release-gate dataset."""
    rows: List[Dict[str, Any]] = []
    for row_id, expected_task, difficulty, messages in _DEFAULT_DATASET_SPEC:
        rows.append(
            {
                "id": row_id,
                "expected_task": expected_task,
                "difficulty": difficulty,
                "messages": [{"role": role, "content": content} for role, content in messages],
            }
        )
    return rows


def _sanitize_dataset(dataset: Optional[Sequence[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    if dataset is None:
        return build_default_dataset()
    if isinstance(dataset, (str, bytes, bytearray, Mapping)) or not isinstance(
        dataset, Sequence
    ):
        raise ValueError("dataset must be a non-empty sequence of row mappings")
    if len(dataset) == 0:
        raise ValueError("dataset must not be empty")

    sanitized: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    for idx, raw_row in enumerate(dataset):
        if not isinstance(raw_row, Mapping):
            raise ValueError(f"dataset[{idx}] must be a mapping")
        raw_id = raw_row.get("id", f"row-{idx + 1:02d}")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError(f"dataset[{idx}]['id'] must be a non-empty string")
        row_id = raw_id.strip()
        if row_id in seen_ids:
            raise ValueError(f"duplicate dataset row id: {row_id!r}")
        seen_ids.add(row_id)
        expected_task = raw_row.get("expected_task")
        if expected_task is not None and (
            not isinstance(expected_task, str) or not expected_task.strip()
        ):
            raise ValueError(
                f"dataset[{idx}]['expected_task'] must be None or a non-empty string"
            )
        raw_diff = raw_row.get("difficulty", 0.0)
        difficulty = _validate_unit_interval(raw_diff, f"dataset[{idx}]['difficulty']")

        raw_messages = raw_row.get("messages")
        if (
            isinstance(raw_messages, (str, bytes, bytearray, Mapping))
            or not isinstance(raw_messages, Sequence)
            or len(raw_messages) == 0
        ):
            raise ValueError(
                f"dataset[{idx}]['messages'] must be a non-empty sequence of message mappings"
            )
        clean_messages: List[Dict[str, str]] = []
        for msg_idx, msg in enumerate(raw_messages):
            if not isinstance(msg, Mapping):
                raise ValueError(f"dataset[{idx}]['messages'][{msg_idx}] must be a mapping")
            role = msg.get("role")
            content = msg.get("content")
            if role not in _ALLOWED_ROLES:
                raise ValueError(
                    f"dataset[{idx}]['messages'][{msg_idx}]['role'] must be one of "
                    f"{sorted(_ALLOWED_ROLES)}, got {role!r}"
                )
            if not isinstance(content, str) or not content.strip():
                raise ValueError(
                    f"dataset[{idx}]['messages'][{msg_idx}]['content'] must be a non-empty string"
                )
            clean_messages.append({"role": role, "content": content})

        sanitized.append(
            {
                "id": row_id,
                "expected_task": expected_task,
                "difficulty": difficulty,
                "messages": clean_messages,
            }
        )
    return sanitized


def build_drifted_config(base_config: RouterConfig) -> RouterConfig:
    """Construct a regressed router config from ``base_config`` without mutating it.

    Simulates two realistic pre-release regressions:
    1. Task descriptions are replaced with vague corporate boilerplate and domain
       keywords are stripped, causing prompts to misroute or leak to fallbacks.
    2. High-difficulty legal and financial workflows are mistakenly assigned an
       under-qualified cheap pool under ``manual_ranking``.
    """
    drifted_tasks: List[TaskConfig] = []
    for task in base_config.tasks:
        vague_desc = _VAGUE_DESCRIPTIONS.get(
            task.name,
            "Handle general business inquiries and standard internal workflow requests.",
        )
        if task.name in _HIGH_STAKES_TASKS:
            models = list(_UNDERQUALIFIED_POOL)
            policy = Policy.MANUAL_RANKING
        else:
            models = list(task.models)
            policy = task.policy
        drifted_tasks.append(
            TaskConfig(
                name=task.name,
                description=vague_desc,
                models=models,
                policy=policy,
                keywords=[],
                min_quality=task.min_quality,
            )
        )

    drifted = RouterConfig(
        name=f"{base_config.name}-drifted",
        description="General corporate assistant routing internal messages.",
        tasks=drifted_tasks,
        fallbacks=list(base_config.fallbacks),
        affinity_ttl_seconds=base_config.affinity_ttl_seconds,
        classifier_overhead_ms=base_config.classifier_overhead_ms,
    )
    drifted.validate(DEFAULT_CATALOG)
    return drifted


def _sanitize_analytics(raw_report: Dict[str, Any]) -> Dict[str, Any]:
    """Strip wall-clock decision timing and sort nested maps for deterministic output."""
    return {
        "requests": int(raw_report["requests"]),
        "served": int(raw_report["served"]),
        "failed": int(raw_report["failed"]),
        "model_match_rate": float(raw_report["model_match_rate"]),
        "fallback_rate": float(raw_report["fallback_rate"]),
        "pin_hit_rate": float(raw_report["pin_hit_rate"]),
        "cascade_retries": int(raw_report["cascade_retries"]),
        "input_tokens": int(raw_report["input_tokens"]),
        "cached_tokens": int(raw_report["cached_tokens"]),
        "cache_hit_ratio": float(raw_report["cache_hit_ratio"]),
        "output_tokens": int(raw_report["output_tokens"]),
        "total_cost_usd": float(raw_report["total_cost_usd"]),
        "avg_ttft_ms": float(raw_report["avg_ttft_ms"]),
        "by_task": {k: int(raw_report["by_task"][k]) for k in sorted(raw_report["by_task"])},
        "by_model": {k: int(raw_report["by_model"][k]) for k in sorted(raw_report["by_model"])},
        "cost_by_model": {
            k: float(raw_report["cost_by_model"][k])
            for k in sorted(raw_report["cost_by_model"])
        },
        "hints": list(raw_report["hints"]),
    }


def _evaluate_candidate(
    config: RouterConfig,
    rows: List[Dict[str, Any]],
    hour_of_day: float,
    baseline_model: str,
    min_routing_accuracy: float,
    max_fallback_rate: float,
    min_capability_pass: float,
) -> Dict[str, Any]:
    clock = SimulatedClock(hour_of_day)
    metrics_refresher = MetricsRefresher(clock=clock, catalog=DEFAULT_CATALOG)
    metrics_refresher.refresh_now()
    provider = MockProvider(catalog=DEFAULT_CATALOG, metrics=metrics_refresher)
    affinity = AffinityStore(ttl_seconds=config.affinity_ttl_seconds, clock=clock.now)
    analytics = Analytics()
    resolver = HeuristicIntentResolver(config.tasks)

    router = InferenceRouter(
        config=config,
        catalog=DEFAULT_CATALOG,
        metrics=metrics_refresher,
        intent_resolver=resolver,
        provider=provider,
        affinity=affinity,
        analytics=analytics,
    )

    capability_scorer = OfflineJudge(router.catalog)
    eval_report = run_evaluation(router, rows, capability_scorer, baseline_model)
    summary = eval_report["summary"]
    row_results = eval_report["rows"]
    analytics_report = _sanitize_analytics(router.analytics.report())

    routing_accuracy = float(summary["routing_accuracy"])
    fallback_rate = float(summary["fallback_rate"])
    capability_pass_rate = (
        float(summary["capability_pass_rate"])
        if summary["capability_pass_rate"] is not None
        else 0.0
    )
    errors = int(summary["errors"])

    routed_cost_per_1k = float(summary["routed_cost_per_1k"])
    baseline_cost_per_1k = float(summary["baseline_cost_per_1k"])
    savings_vs_baseline_pct = (
        round((1.0 - routed_cost_per_1k / baseline_cost_per_1k) * 100.0, 2)
        if baseline_cost_per_1k > 0.0
        else 0.0
    )

    failed_gates: List[str] = []
    if errors > 0:
        failed_gates.append(f"routing errors {errors} > 0")
    if routing_accuracy < min_routing_accuracy:
        failed_gates.append(
            f"routing_accuracy {routing_accuracy:.3f} < {min_routing_accuracy:.3f}"
        )
    if fallback_rate > max_fallback_rate:
        failed_gates.append(
            f"fallback_rate {fallback_rate:.3f} > {max_fallback_rate:.3f}"
        )
    if capability_pass_rate < min_capability_pass:
        failed_gates.append(
            f"capability_pass_rate {capability_pass_rate:.3f} < {min_capability_pass:.3f}"
        )

    approved = len(failed_gates) == 0

    misrouted_rows = [
        {
            "id": r["row_id"],
            "expected_task": r["expected_task"],
            "routed_task": r["routed_task"],
            "model": r["model"],
            "fallback": bool(r["fallback"]),
        }
        for r in row_results
        if not r["routing_correct"]
    ]
    capability_failures = [
        {
            "id": r["row_id"],
            "expected_task": r["expected_task"],
            "routed_task": r["routed_task"],
            "model": r["model"],
            "model_quality": (
                DEFAULT_CATALOG.get(r["model"]).quality
                if r["model"] in DEFAULT_CATALOG
                else None
            ),
            "row_difficulty": float(src_row["difficulty"]),
        }
        for src_row, r in zip(rows, row_results)
        if r["capability_pass"] is False
    ]

    model_distribution = {
        model: int(summary["models"][model]) for model in sorted(summary["models"])
    }

    return {
        "router_name": config.name,
        "approved": approved,
        "gate_verdict": "APPROVED" if approved else "BLOCKED",
        "failed_gates": failed_gates,
        "summary": {
            "rows": int(summary["rows"]),
            "errors": errors,
            "routing_accuracy": routing_accuracy,
            "fallback_rate": fallback_rate,
            "capability_pass_rate": capability_pass_rate,
            "mean_ttft_ms": float(summary["mean_ttft_ms"])
            if summary["mean_ttft_ms"] is not None
            else 0.0,
            "routed_cost_per_1k_usd": routed_cost_per_1k,
            "baseline_model": baseline_model,
            "baseline_cost_per_1k_usd": baseline_cost_per_1k,
            "savings_vs_baseline_pct": savings_vs_baseline_pct,
            "model_distribution": model_distribution,
        },
        "analytics": analytics_report,
        "misrouted_rows": misrouted_rows,
        "capability_failures": capability_failures,
    }


def run(
    seed: int = 42,
    min_routing_accuracy: float = 0.90,
    max_fallback_rate: float = 0.25,
    min_capability_pass: float = 0.90,
    hour_of_day: float = 11.0,
    baseline_model: str = "claude-opus-5",
    dataset: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run the enterprise pre-release router gate comparing crisp vs. drifted configs."""
    validated_seed = _validate_seed(seed)
    validated_min_acc = _validate_unit_interval(
        min_routing_accuracy, "min_routing_accuracy"
    )
    validated_max_fb = _validate_unit_interval(max_fallback_rate, "max_fallback_rate")
    validated_min_cap = _validate_unit_interval(
        min_capability_pass, "min_capability_pass"
    )
    validated_hour = _validate_hour(hour_of_day)
    validated_baseline = _validate_baseline_model(baseline_model)
    rows = _sanitize_dataset(dataset)

    candidate_config = load_router(ROUTER_PRESET_PATH, catalog=DEFAULT_CATALOG)
    drifted_config = build_drifted_config(candidate_config)

    candidate_audit = _evaluate_candidate(
        config=candidate_config,
        rows=rows,
        hour_of_day=validated_hour,
        baseline_model=validated_baseline,
        min_routing_accuracy=validated_min_acc,
        max_fallback_rate=validated_max_fb,
        min_capability_pass=validated_min_cap,
    )
    drifted_audit = _evaluate_candidate(
        config=drifted_config,
        rows=rows,
        hour_of_day=validated_hour,
        baseline_model=validated_baseline,
        min_routing_accuracy=validated_min_acc,
        max_fallback_rate=validated_max_fb,
        min_capability_pass=validated_min_cap,
    )
    drifted_audit["drift_changes"] = {
        "keywords_stripped": True,
        "descriptions_generalized": True,
        "downgraded_tasks": sorted(_HIGH_STAKES_TASKS),
        "downgraded_pool": list(_UNDERQUALIFIED_POOL),
        "downgraded_policy": Policy.MANUAL_RANKING.value,
    }

    cand_s = candidate_audit["summary"]
    drift_s = drifted_audit["summary"]
    drift_blocked = not drifted_audit["approved"]

    metrics = {
        "dataset_rows": len(rows),
        "candidate_routing_accuracy": cand_s["routing_accuracy"],
        "candidate_fallback_rate": cand_s["fallback_rate"],
        "candidate_capability_pass_rate": cand_s["capability_pass_rate"],
        "candidate_cost_per_1k_usd": cand_s["routed_cost_per_1k_usd"],
        "frontier_cost_per_1k_usd": cand_s["baseline_cost_per_1k_usd"],
        "candidate_savings_vs_frontier_pct": cand_s["savings_vs_baseline_pct"],
        "candidate_approved": candidate_audit["approved"],
        "drifted_routing_accuracy": drift_s["routing_accuracy"],
        "drifted_fallback_rate": drift_s["fallback_rate"],
        "drifted_capability_pass_rate": drift_s["capability_pass_rate"],
        "drifted_approved": drifted_audit["approved"],
        "drift_blocked_by_gate": drift_blocked,
        "drifted_misrouted_count": len(drifted_audit["misrouted_rows"]),
        "drifted_analytics_hints_count": len(drifted_audit["analytics"]["hints"]),
    }

    result = {
        "parameters": {
            "seed": validated_seed,
            "hour_of_day": validated_hour,
            "baseline_model": validated_baseline,
            "thresholds": {
                "min_routing_accuracy": validated_min_acc,
                "max_fallback_rate": validated_max_fb,
                "min_capability_pass": validated_min_cap,
            },
        },
        "preset_router": candidate_config.name,
        "candidate_crisp": candidate_audit,
        "drifted_vague": drifted_audit,
        "comparison": {
            "routing_accuracy_delta": round(
                cand_s["routing_accuracy"] - drift_s["routing_accuracy"], 4
            ),
            "fallback_rate_delta": round(
                drift_s["fallback_rate"] - cand_s["fallback_rate"], 4
            ),
            "capability_pass_rate_delta": round(
                cand_s["capability_pass_rate"] - drift_s["capability_pass_rate"], 4
            ),
            "gate_protected_release": bool(
                candidate_audit["approved"] and drift_blocked
            ),
        },
    }

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": result,
    }
