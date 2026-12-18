"""Enterprise FinOps multi-department spend governance and dynamic price arbitrage.

Simulates a three-phase enterprise billing month across four departments
(Marketing, RevOps, Finance, and Legal) using ``routers/finops-enterprise-router.json``
under ``cost_efficiency`` pool ranking. When vendors change token pricing mid-month
or late-month, live ``PricingFeed`` refreshes trigger ``rank_pool`` reorders that
shift traffic to the cheapest quality-qualified model in each department's pool,
keeping projected monthly spend within budget compared against stale-pricing and
always-frontier baselines.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from router.affinity import AffinityStore
from router.analytics import Analytics
from router.catalog import DEFAULT_CATALOG
from router.config import RouterConfig, load_router
from router.engine import InferenceRouter
from router.providers import MockProvider, price_request
from router.ranking import Policy, rank_pool
from router.telemetry import LatencyFeed, MetricsRefresher, PricingFeed, SimulatedClock

SLUG = "finops_spend_governance"
TITLE = "FinOps Multi-Department Spend Governance & Price Arbitrage"
SUMMARY = (
    "Demonstrates live cost-efficiency pool re-ranking across Marketing, RevOps, "
    "Finance, and Legal workloads during mid-month vendor price hikes and promotional "
    "cuts, cutting projected monthly spend against stale-pricing and always-frontier baselines."
)
ROUTER_PRESET_PATH = (
    Path(__file__).resolve().parent.parent / "routers" / "finops-enterprise-router.json"
)

_FRONTIER_MODEL = "claude-opus-5"

# Ordered department catalog: (department_code, task_name, budget_share)
_DEPARTMENTS: Tuple[Tuple[str, str, float], ...] = (
    ("Marketing", "Marketing Copy & Campaigns", 0.10),
    ("RevOps", "RevOps CRM Enrichment", 0.15),
    ("Finance", "Finance Variance Analysis", 0.30),
    ("Legal", "Legal Clause Redlining", 0.45),
)

# Three-phase monthly vendor pricing timeline.
# Each price override dict maps model -> (input_price, output_price, cached_input_price).
_PHASE_SPECS: Tuple[Tuple[str, str, Dict[str, Tuple[float, float, float]]], ...] = (
    (
        "phase_1_baseline",
        "Baseline Pricing",
        {},
    ),
    (
        "phase_2_price_shock",
        "Mid-Month Price Shock",
        {
            "glm-5.2": (1.80, 7.20, 0.36),
            "claude-sonnet-4.5": (0.90, 4.50, 0.09),
            "qwen3-coder": (0.22, 0.88, 0.05),
        },
    ),
    (
        "phase_3_repricing",
        "Late-Month Repricing",
        {
            "deepseek-v4-flash": (0.50, 2.00, 0.12),
            "gpt-5.1": (0.65, 3.20, 0.07),
        },
    ),
)

_PROMPT_TEMPLATES: Dict[str, Tuple[str, ...]] = {
    "Marketing Copy & Campaigns": (
        (
            "Draft a multi-channel product launch marketing campaign brief and landing page copy "
            "for our Q3 cloud analytics platform release (batch {batch_id}). Include three punchy "
            "ad headlines, a concise brand tagline, primary and secondary CTA button text, a five-post "
            "social media launch thread, and a three-step audience nurture email sequence tailored to "
            "VP of Engineering and Data Platform personas. Emphasize measurable deployment velocity, "
            "predictable infrastructure economics, zero-downtime onboarding, and customer proof points "
            "from mid-market SaaS teams migrating off legacy reporting stacks. Keep every promotional "
            "section crisp, action-oriented, and aligned with our enterprise brand voice guidelines "
            "covering headline character limits, compliance disclaimers for savings claims, regional "
            "localization hooks for EMEA and North America audiences, and A/B test hypotheses for "
            "subject lines, hero subheadings, and conversion funnel drop-off recovery messaging across "
            "paid search, LinkedIn sponsored updates, partner webinars, and executive field events. "
            "Provide an editorial calendar table mapping each copywriting deliverable, target audience "
            "segment, conversion metric, and creative asset dependency so the demand-generation team "
            "can move directly into campaign QA and paid media trafficking without rework."
        ),
        (
            "Create promotional campaign messaging and conversion copywriting for our annual customer "
            "summit registration push (batch {batch_id}). Produce four high-contrast landing page "
            "headlines, an executive invitation email, retargeting ad variations, social proof callouts, "
            "and a post-webinar audience nurture sequence that converts attendees into pipeline meetings. "
            "Highlight keynote tracks on workflow orchestration, cost visibility, and live architecture "
            "workshops while maintaining clear CTA hierarchy, concise brand positioning, and scannable "
            "benefit bullets. Include tailored copy angles for technical evaluators, operations leads, "
            "and procurement sponsors so regional marketing managers can deploy localized promotional "
            "assets across email, paid social, and partner co-marketing channels. Add concrete copy "
            "testing variants for early-bird urgency banners, speaker spotlight cards, and referral "
            "incentive snippets with expected click-through benchmarks and brand tone guardrails so "
            "every channel asset stays cohesive from first impression through event check-in."
        ),
    ),
    "RevOps CRM Enrichment": (
        (
            "Run RevOps CRM enrichment and opportunity hygiene on inbound enterprise accounts synced "
            "between Salesforce and HubSpot (batch {batch_id}). Normalize firmographic fields including "
            "employee headcount bands, annual revenue tiers, primary industry codes, parent-child "
            "corporate hierarchy, and headquarters geography across 18 newly captured prospect records. "
            "Deduplicate overlapping lead and contact entries by corporate domain and CRM external ID, "
            "score each prospect against our B2B ICP criteria using technographic signals and hiring "
            "velocity, and map qualified accounts to regional sales territories with clean SDR round-robin "
            "assignment rules. Audit open pipeline deal stages for missing close-date justifications, "
            "stale next-step timestamps, and unlinked buying-committee roles so CRM forecasting reports "
            "accurately reflect stage conversion rates. Output a structured enrichment summary listing "
            "normalized Salesforce picklist values, confidence flags for manual RevOps review, merged "
            "duplicate survivor IDs, territory routing exceptions, and recommended HubSpot lifecycle "
            "workflow triggers to prevent lead-routing latency across North America and EMEA pods."
        ),
        (
            "Audit and enrich a quarterly Salesforce pipeline cohort for our RevOps territory planning "
            "cycle (batch {batch_id}). Reconcile HubSpot marketing-qualified lead attributes against "
            "active CRM opportunities, backfill missing firmographic industry classifications, flag "
            "duplicate account shells created by field reps, and recompute ICP fit scoring tiers for "
            "mid-market versus strategic enterprise prospects. Validate deal stage exit criteria across "
            "discovery, technical validation, security review, and procurement negotiation so forecast "
            "commit categories align with RevOps governance definitions. Identify orphaned leads without "
            "territory owners, summarize enrichment match rates by data source, and recommend automated "
            "CRM validation rules that keep opportunity hygiene, lead scoring, and territory routing "
            "consistent before the upcoming sales kickoff and quota reallocation deadline."
        ),
    ),
    "Finance Variance Analysis": (
        (
            "Prepare the monthly Finance FP&A variance analysis and executive flux commentary for "
            "consolidated Q3 results (batch {batch_id}). Compare actual general ledger balances against "
            "operating budget and rolling forecast across cloud hosting COGS, R&D payroll accruals, "
            "sales commission amortization, marketing program opex, and data-center capex commitments. "
            "Build an EBITDA margin bridge quantifying volume, rate, and timing drivers behind the "
            "favorable revenue variance and the unfavorable infrastructure spend overrun, reconciling "
            "prepaid software schedules and month-end accrual reversals. Highlight line items breaching "
            "our 5 percent materiality threshold, evaluate cash burn runway impact under base and "
            "downside scenarios, and draft concise audit-ready P&L variance notes for the CFO close "
            "package. Include department-level cost-center reconciliations, open purchase-order accrual "
            "risks, foreign-exchange translation adjustments, and recommended forecast re-baselining "
            "entries for the upcoming quarterly board review and external close walkthrough."
        ),
        (
            "Conduct a general ledger reconciliation and budget-versus-actual variance review for our "
            "enterprise operating units closing the quarter (batch {batch_id}). Break down gross margin "
            "compression across usage-based inference vendors, support staffing overtime, and deferred "
            "revenue recognition timing while isolating non-recurring capex depreciation shifts from "
            "run-rate opex growth. Quantify EBITDA sensitivity to unit-cost inflation, validate accrual "
            "completeness for unbilled vendor invoices, and produce structured FP&A flux explanations "
            "suitable for the audit committee memo. Detail each material variance by cost center, "
            "reconcile forecast-to-actual headcount phasing, verify intercompany elimination entries, "
            "and list corrective spend-control actions needed to protect full-year operating margin "
            "and quarterly free-cash-flow guidance without delaying committed product milestones."
        ),
    ),
    "Legal Clause Redlining": (
        (
            "Redline the counterparty commercial MSA and attached DPA submitted by an enterprise "
            "financial services customer (batch {batch_id}). Review the mutual indemnification clause "
            "for uncapped intellectual property infringement exposure, assess proposed super-cap carve-outs "
            "in the limitation of liability section for confidentiality breaches and data security "
            "incidents, and tighten warranty disclaimers covering third-party model outputs. Evaluate "
            "termination for convenience notice windows, post-termination data deletion timelines, "
            "subprocessor objection rights under the DPA, governing law and binding arbitration venue "
            "terms, and audit-frequency covenants. Draft balanced fallback redline language with brief "
            "commercial rationale notes for opposing counsel so our sales-legal desk can close the "
            "agreement while preserving our 12-month fee liability cap, standard IP ownership boundaries, "
            "restricted consequential-damages waivers, and commercially reasonable SLA credit remedies "
            "without triggering executive risk-committee escalation."
        ),
        (
            "Perform a clause-by-clause legal redlining review on a multi-year enterprise vendor MSA "
            "and data processing addendum (batch {batch_id}). Analyze proposed revisions to third-party "
            "indemnification triggers, aggregate limitation of liability multipliers, confidentiality "
            "survival periods, security breach notification windows, and subprocessor flow-down "
            "obligations. Flag non-standard covenant language creating unlimited liability for regulatory "
            "fines, broad IP assignment ambiguities around customer fine-tuning artifacts, or asymmetric "
            "termination rights tied to minor service credits. Supply precise redline markup options "
            "ranked from preferred posture to acceptable fallback, along with concise risk annotations "
            "for general counsel covering governing law conflicts, mandatory arbitration carve-outs, "
            "insurance certificate minimums, and data-residency warranties required before contract "
            "execution."
        ),
    ),
}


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
    min_exclusive: Optional[float] = None,
    max_exclusive: Optional[float] = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}")
    val = float(value)
    if math.isnan(val) or math.isinf(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_inclusive is not None and val < min_inclusive:
        raise ValueError(f"{name} must be >= {min_inclusive}, got {val}")
    if min_exclusive is not None and val <= min_exclusive:
        raise ValueError(f"{name} must be > {min_exclusive}, got {val}")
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


def _build_phase_requests(
    phase_index: int,
    requests_per_phase: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Build deterministic balanced department requests for one billing phase."""
    batch: List[Dict[str, Any]] = []
    for idx in range(requests_per_phase):
        dept_name, task_name, _share = _DEPARTMENTS[idx % len(_DEPARTMENTS)]
        templates = _PROMPT_TEMPLATES[task_name]
        template = templates[rng.randrange(len(templates))]
        batch_id = f"P{phase_index + 1}-{dept_name[:3].upper()}-{idx + 1:03d}"
        prompt = template.format(batch_id=batch_id)
        batch.append(
            {
                "request_id": batch_id,
                "department": dept_name,
                "expected_task": task_name,
                "messages": [{"role": "user", "content": prompt}],
            }
        )
    return batch


def _snapshot_rankings(
    config: RouterConfig,
    snapshot,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[str]]]:
    """Run ``rank_pool`` across all configured tasks for audit and transition tracking."""
    detailed: Dict[str, List[Dict[str, Any]]] = {}
    orders: Dict[str, List[str]] = {}
    for task in config.tasks:
        ranking = rank_pool(task.models, task.policy, snapshot, DEFAULT_CATALOG)
        orders[task.name] = ranking.ordered_models()
        detailed[task.name] = [
            {
                "model": c.model,
                "rank": c.rank,
                "blended_price": c.blended_price,
                "ttft_ms": c.ttft_ms,
                "reason": c.reason,
            }
            for c in ranking.candidates
        ]
    return detailed, orders


def run(
    seed: int = 42,
    requests_per_phase: int = 16,
    monthly_budget_usd: float = 250.0,
    monthly_scale_factor: int = 5000,
    hour_of_day: float = 12.0,
    output_tokens: int = 240,
) -> Dict[str, Any]:
    """Execute the 3-phase FinOps spend governance and vendor price arbitrage simulation."""
    seed = _validate_int("seed", seed)
    requests_per_phase = _validate_int("requests_per_phase", requests_per_phase, minimum=1)
    monthly_budget_usd = _validate_float("monthly_budget_usd", monthly_budget_usd, min_exclusive=0.0)
    monthly_scale_factor = _validate_int("monthly_scale_factor", monthly_scale_factor, minimum=1)
    hour_of_day = _validate_float("hour_of_day", hour_of_day, min_inclusive=0.0, max_exclusive=24.0)
    output_tokens = _validate_int("output_tokens", output_tokens, minimum=1)

    rng = random.Random(seed)
    config = load_router(ROUTER_PRESET_PATH, DEFAULT_CATALOG)
    clock = SimulatedClock(hour_of_day)

    # Strategy 1: Dynamic FinOps router with live PricingFeed refreshed every phase.
    live_pricing = PricingFeed(DEFAULT_CATALOG)
    live_latency = LatencyFeed(DEFAULT_CATALOG)
    live_metrics = MetricsRefresher(
        pricing=live_pricing,
        latency=live_latency,
        clock=clock,
        catalog=DEFAULT_CATALOG,
    )
    dynamic_provider = MockProvider(
        catalog=DEFAULT_CATALOG,
        metrics=live_metrics,
        output_tokens=output_tokens,
    )
    dynamic_analytics = Analytics()
    dynamic_router = InferenceRouter(
        config=config,
        catalog=DEFAULT_CATALOG,
        metrics=live_metrics,
        provider=dynamic_provider,
        affinity=AffinityStore(ttl_seconds=config.affinity_ttl_seconds, clock=clock.now),
        analytics=dynamic_analytics,
    )

    # Strategy 2: Stale-pricing router frozen at Phase 1 pricing snapshot.
    stale_pricing = PricingFeed(DEFAULT_CATALOG)
    stale_latency = LatencyFeed(DEFAULT_CATALOG)
    stale_metrics = MetricsRefresher(
        pricing=stale_pricing,
        latency=stale_latency,
        clock=clock,
        catalog=DEFAULT_CATALOG,
    )
    stale_metrics.refresh_now()
    stale_provider = MockProvider(
        catalog=DEFAULT_CATALOG,
        metrics=stale_metrics,
        output_tokens=output_tokens,
    )
    stale_analytics = Analytics()
    stale_router = InferenceRouter(
        config=config,
        catalog=DEFAULT_CATALOG,
        metrics=stale_metrics,
        provider=stale_provider,
        affinity=AffinityStore(ttl_seconds=config.affinity_ttl_seconds, clock=clock.now),
        analytics=stale_analytics,
    )

    # Strategy 3: Always-frontier baseline (hardcoded to claude-opus-5).
    frontier_provider = MockProvider(
        catalog=DEFAULT_CATALOG,
        metrics=live_metrics,
        output_tokens=output_tokens,
    )

    # Accumulators
    dynamic_total_cost = 0.0
    stale_total_cost = 0.0
    stale_perceived_total_cost = 0.0
    frontier_total_cost = 0.0

    dept_stats: Dict[str, Dict[str, Any]] = {}
    for dept_name, task_name, share in _DEPARTMENTS:
        dept_stats[dept_name] = {
            "department": dept_name,
            "task": task_name,
            "budget_share": share,
            "monthly_budget_usd": round(monthly_budget_usd * share, 2),
            "requests": 0,
            "dynamic_cost_usd": 0.0,
            "stale_cost_usd": 0.0,
            "frontier_cost_usd": 0.0,
            "models_used_dynamic": {},
            "models_used_stale": {},
        }

    model_stats: Dict[str, Dict[str, Dict[str, Any]]] = {
        "dynamic": {},
        "stale": {},
        "frontier": {},
    }

    def _record_model(strategy_key: str, model_name: str, cost_usd: float) -> None:
        entry = model_stats[strategy_key].setdefault(
            model_name, {"requests": 0, "cost_usd": 0.0}
        )
        entry["requests"] += 1
        entry["cost_usd"] += cost_usd

    phases_output: List[Dict[str, Any]] = []
    prev_orders: Optional[Dict[str, List[str]]] = None
    price_shock_reorders = 0
    full_pool_reorders = 0

    for phase_idx, (phase_id, phase_name, price_overrides) in enumerate(_PHASE_SPECS):
        if phase_idx > 0:
            clock.advance(86400.0 * 10.0)
        for model_name in sorted(price_overrides):
            in_p, out_p, cached_p = price_overrides[model_name]
            live_pricing.set_price(
                model_name,
                input_price=in_p,
                output_price=out_p,
                cached_input_price=cached_p,
            )
        live_snap = live_metrics.refresh_now()

        ranked_pools, curr_orders = _snapshot_rankings(config, live_snap)
        reorders_this_phase: List[Dict[str, Any]] = []
        if prev_orders is not None:
            for task in config.tasks:
                prev_list = prev_orders[task.name]
                curr_list = curr_orders[task.name]
                if curr_list != prev_list:
                    full_pool_reorders += 1
                if curr_list and prev_list and curr_list[0] != prev_list[0]:
                    price_shock_reorders += 1
                    reorders_this_phase.append(
                        {
                            "task": task.name,
                            "previous_leader": prev_list[0],
                            "new_leader": curr_list[0],
                            "previous_order": list(prev_list),
                            "new_order": list(curr_list),
                        }
                    )
        prev_orders = curr_orders

        phase_requests = _build_phase_requests(phase_idx, requests_per_phase, rng)
        phase_dynamic_cost = 0.0
        phase_stale_cost = 0.0
        phase_frontier_cost = 0.0

        for req in phase_requests:
            messages = req["messages"]
            dept_name = req["department"]
            dept = dept_stats[dept_name]
            dept["requests"] += 1

            # 1. Dynamic FinOps routing (live PricingFeed).
            dyn_resp = dynamic_router.complete(messages, max_output_tokens=output_tokens)
            dyn_cost = price_request(
                DEFAULT_CATALOG,
                dyn_resp.model,
                dyn_resp.result.input_tokens,
                dyn_resp.result.cached_tokens,
                dyn_resp.result.output_tokens,
                live_snap.prices,
            )

            # 2. Stale-pricing routing (frozen Phase 1 snapshot, billed at true live prices).
            stale_resp = stale_router.complete(messages, max_output_tokens=output_tokens)
            stale_true_cost = price_request(
                DEFAULT_CATALOG,
                stale_resp.model,
                stale_resp.result.input_tokens,
                stale_resp.result.cached_tokens,
                stale_resp.result.output_tokens,
                live_snap.prices,
            )

            # 3. Always-frontier baseline (billed at true live prices).
            frontier_res = frontier_provider.complete(
                _FRONTIER_MODEL, messages, max_output_tokens=output_tokens
            )
            frontier_cost = price_request(
                DEFAULT_CATALOG,
                _FRONTIER_MODEL,
                frontier_res.input_tokens,
                frontier_res.cached_tokens,
                frontier_res.output_tokens,
                live_snap.prices,
            )

            dynamic_total_cost += dyn_cost
            stale_total_cost += stale_true_cost
            stale_perceived_total_cost += stale_resp.result.cost_usd
            frontier_total_cost += frontier_cost

            phase_dynamic_cost += dyn_cost
            phase_stale_cost += stale_true_cost
            phase_frontier_cost += frontier_cost

            dept["dynamic_cost_usd"] += dyn_cost
            dept["stale_cost_usd"] += stale_true_cost
            dept["frontier_cost_usd"] += frontier_cost
            dept["models_used_dynamic"][dyn_resp.model] = (
                dept["models_used_dynamic"].get(dyn_resp.model, 0) + 1
            )
            dept["models_used_stale"][stale_resp.model] = (
                dept["models_used_stale"].get(stale_resp.model, 0) + 1
            )

            _record_model("dynamic", dyn_resp.model, dyn_cost)
            _record_model("stale", stale_resp.model, stale_true_cost)
            _record_model("frontier", _FRONTIER_MODEL, frontier_cost)

        phases_output.append(
            {
                "phase_id": phase_id,
                "name": phase_name,
                "requests": len(phase_requests),
                "price_changes": {
                    m: {
                        "input_price": price_overrides[m][0],
                        "output_price": price_overrides[m][1],
                        "cached_input_price": price_overrides[m][2],
                    }
                    for m in sorted(price_overrides)
                },
                "ranked_pools": {k: ranked_pools[k] for k in sorted(ranked_pools)},
                "leader_reorders_from_previous": reorders_this_phase,
                "phase_cost_usd": {
                    "dynamic": round(phase_dynamic_cost, 6),
                    "stale": round(phase_stale_cost, 6),
                    "frontier": round(phase_frontier_cost, 6),
                },
            }
        )

    total_requests = len(_PHASE_SPECS) * requests_per_phase
    projected_monthly_dynamic = dynamic_total_cost * monthly_scale_factor
    projected_monthly_stale = stale_total_cost * monthly_scale_factor
    projected_monthly_frontier = frontier_total_cost * monthly_scale_factor

    projected_monthly_dynamic_usd = round(projected_monthly_dynamic, 2)
    projected_monthly_stale_usd = round(projected_monthly_stale, 2)
    projected_monthly_frontier_usd = round(projected_monthly_frontier, 2)
    rounded_monthly_budget_usd = round(monthly_budget_usd, 2)

    savings_vs_stale_pct = (
        round((1.0 - dynamic_total_cost / stale_total_cost) * 100.0, 2)
        if stale_total_cost > 0.0
        else 0.0
    )
    savings_vs_frontier_pct = (
        round((1.0 - dynamic_total_cost / frontier_total_cost) * 100.0, 2)
        if frontier_total_cost > 0.0
        else 0.0
    )

    dynamic_analytics_summary = _sanitize_analytics(dynamic_analytics.report())
    stale_analytics_summary = _sanitize_analytics(stale_analytics.report())

    by_department_output: List[Dict[str, Any]] = []
    for dept_name, _task_name, _share in _DEPARTMENTS:
        d = dept_stats[dept_name]
        proj_dyn_usd = round(d["dynamic_cost_usd"] * monthly_scale_factor, 2)
        proj_stale_usd = round(d["stale_cost_usd"] * monthly_scale_factor, 2)
        proj_front_usd = round(d["frontier_cost_usd"] * monthly_scale_factor, 2)
        dept_budget_usd = round(d["monthly_budget_usd"], 2)
        dept_savings_vs_stale = (
            round((1.0 - d["dynamic_cost_usd"] / d["stale_cost_usd"]) * 100.0, 2)
            if d["stale_cost_usd"] > 0.0
            else 0.0
        )
        by_department_output.append(
            {
                "department": d["department"],
                "task": d["task"],
                "requests": d["requests"],
                "monthly_budget_usd": dept_budget_usd,
                "dynamic_cost_usd": round(d["dynamic_cost_usd"], 6),
                "stale_cost_usd": round(d["stale_cost_usd"], 6),
                "frontier_cost_usd": round(d["frontier_cost_usd"], 6),
                "projected_monthly_dynamic_usd": proj_dyn_usd,
                "projected_monthly_stale_usd": proj_stale_usd,
                "projected_monthly_frontier_usd": proj_front_usd,
                "dynamic_within_budget": proj_dyn_usd <= dept_budget_usd,
                "stale_within_budget": proj_stale_usd <= dept_budget_usd,
                "savings_vs_stale_pct": dept_savings_vs_stale,
                "models_used_dynamic": {
                    k: d["models_used_dynamic"][k] for k in sorted(d["models_used_dynamic"])
                },
                "models_used_stale": {
                    k: d["models_used_stale"][k] for k in sorted(d["models_used_stale"])
                },
            }
        )

    by_model_output: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for strategy_key in ("dynamic", "stale", "frontier"):
        by_model_output[strategy_key] = {
            model_name: {
                "requests": entry["requests"],
                "cost_usd": round(entry["cost_usd"], 6),
                "projected_monthly_usd": round(entry["cost_usd"] * monthly_scale_factor, 2),
            }
            for model_name, entry in sorted(model_stats[strategy_key].items())
        }

    metrics: Dict[str, Any] = {
        "total_requests": total_requests,
        "phases_simulated": len(_PHASE_SPECS),
        "price_shock_reorders": price_shock_reorders,
        "dynamic_total_cost_usd": round(dynamic_total_cost, 6),
        "stale_total_cost_usd": round(stale_total_cost, 6),
        "frontier_total_cost_usd": round(frontier_total_cost, 6),
        "projected_monthly_dynamic_usd": projected_monthly_dynamic_usd,
        "projected_monthly_stale_usd": projected_monthly_stale_usd,
        "projected_monthly_frontier_usd": projected_monthly_frontier_usd,
        "monthly_budget_usd": rounded_monthly_budget_usd,
        "dynamic_within_budget": projected_monthly_dynamic_usd <= rounded_monthly_budget_usd,
        "stale_within_budget": projected_monthly_stale_usd <= rounded_monthly_budget_usd,
        "savings_vs_stale_pct": savings_vs_stale_pct,
        "savings_vs_frontier_pct": savings_vs_frontier_pct,
        "model_match_rate": dynamic_analytics_summary["model_match_rate"],
    }

    result: Dict[str, Any] = {
        "router_preset": config.name,
        "policy": Policy.COST_EFFICIENCY.value,
        "parameters": {
            "seed": seed,
            "requests_per_phase": requests_per_phase,
            "monthly_budget_usd": round(monthly_budget_usd, 2),
            "monthly_scale_factor": monthly_scale_factor,
            "hour_of_day": hour_of_day,
            "output_tokens": output_tokens,
        },
        "full_pool_reorders": full_pool_reorders,
        "stale_invoice_surprise_usd": round(
            (stale_total_cost - stale_perceived_total_cost) * monthly_scale_factor, 2
        ),
        "phases": phases_output,
        "by_department": by_department_output,
        "by_model": by_model_output,
        "analytics_summary": {
            "dynamic_finops_routing": dynamic_analytics_summary,
            "stale_pricing_routing": stale_analytics_summary,
        },
    }

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": result,
    }
