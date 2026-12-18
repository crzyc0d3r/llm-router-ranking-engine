"""Omnichannel customer support and escalation desk routing use case.

Demonstrates multi-turn ticket routing with session affinity (`X-Model-Affinity`),
prefix-cache economics, terse follow-up intent resolution, and live mid-ticket
provider outage recovery using the real router engine and simulated telemetry.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from router import (
    DEFAULT_CATALOG,
    InferenceRouter,
    NoModelAvailable,
    Policy,
    RouterConfig,
    TaskConfig,
    load_router,
    rank_pool,
)
from router.affinity import AffinityStore
from router.analytics import Analytics, RequestRecord
from router.catalog import estimate_tokens
from router.intent import HeuristicIntentResolver
from router.providers import CompletionResult, MockProvider, price_request
from router.telemetry import LatencyFeed, MetricsRefresher, PricingFeed, SimulatedClock

SLUG = "customer_support_desk"
TITLE = "Omnichannel Customer Support & Escalation Desk"
SUMMARY = (
    "Compares session-pinned multi-turn support routing against naive per-turn "
    "routing and single-tier baselines across realistic customer tickets, measuring "
    "prefix cache efficiency, spend savings, terse follow-up intent resolution, and "
    "mid-ticket outage recovery."
)
ROUTER_PRESET_PATH = Path(__file__).resolve().parent.parent / "routers" / "support-desk-router.json"

_PLAYBOOK_BLOCK = (
    "Support Desk Operating Playbook and Tool Schema Reference. "
    "Tools available: lookup_account(account_id), inspect_invoices(account_id), "
    "issue_refund(invoice_id, amount_cents, reason), unlock_identity(user_id, mfa_reset), "
    "fetch_webhook_logs(tenant_id, window_minutes), open_incident_bridge(account_id, severity), "
    "retrieve_compliance_packet(framework). "
    "Always verify customer identity before modifying billing or authentication state, cite "
    "exact policy clause identifiers for retention or SLA credit responses, keep replies "
    "structured and actionable, and record ticket resolution codes on every turn. "
)


@dataclass(frozen=True)
class _TurnSpec:
    user_text: str
    expected_task: str
    is_short_followup: bool = False


@dataclass(frozen=True)
class _TicketTemplate:
    opening_task: str
    customer_tier: str
    channel: str
    crm_summary: str
    turns: Tuple[_TurnSpec, ...]


@dataclass(frozen=True)
class _TicketCase:
    ticket_id: str
    opening_task: str
    customer_tier: str
    channel: str
    crm_context: str
    turns: Tuple[_TurnSpec, ...]


_TICKET_TEMPLATES: Tuple[_TicketTemplate, ...] = (
    _TicketTemplate(
        opening_task="Billing & Refunds",
        customer_tier="Growth",
        channel="web-chat",
        crm_summary="Annual SaaS subscription account with automated card renewal and active finance export webhooks.",
        turns=(
            _TurnSpec(
                "We were charged twice on invoice {ref_id} for our annual subscription renewal and need a duplicate charge refund and updated receipt.",
                "Billing & Refunds",
            ),
            _TurnSpec("please go ahead and process it", "Billing & Refunds", is_short_followup=True),
            _TurnSpec(
                "Also our finance webhook connector started throwing 502 timeout errors with a broken invoice sync payload in SDK diagnostics.",
                "Product Troubleshooting",
            ),
            _TurnSpec(
                "Before closing, check the policy on GDPR data retention, SOC2 audit report access, and deletion rules for billing exports.",
                "Policy & Compliance Inquiry",
            ),
            _TurnSpec(
                "If this invoice sync outage persists we will escalate this as a Sev1 enterprise SLA breach requiring an executive incident bridge.",
                "Enterprise Escalation & SLA",
            ),
            _TurnSpec(
                "Please confirm the credit memo number, prorated billing adjustment, and refund receipt for invoice {ref_id}.",
                "Billing & Refunds",
            ),
        ),
    ),
    _TicketTemplate(
        opening_task="Account & Access Recovery",
        customer_tier="Business",
        channel="email-portal",
        crm_summary="Multi-workspace organization using SAML SSO with hardware authenticator MFA enforcement.",
        turns=(
            _TurnSpec(
                "My admin account {ref_id} is locked out after a password reset and my MFA authenticator verification code keeps failing SSO login.",
                "Account & Access Recovery",
            ),
            _TurnSpec("still cannot get in right now", "Account & Access Recovery", is_short_followup=True),
            _TurnSpec(
                "The recovery verification link expired and SSO sign-in access to account {ref_id} remains blocked after resetting the password.",
                "Account & Access Recovery",
            ),
            _TurnSpec(
                "Our security officer also asked for our privacy policy, SOC2 audit trail retention window, and GDPR identity verification compliance terms.",
                "Policy & Compliance Inquiry",
            ),
            _TurnSpec(
                "Once unlocked, our dashboard API connector is still returning 500 sync errors and crashing on webhook payload delivery.",
                "Product Troubleshooting",
            ),
            _TurnSpec(
                "Please confirm account unlock completion and issue fresh 2FA authenticator recovery codes for SSO access.",
                "Account & Access Recovery",
            ),
        ),
    ),
    _TicketTemplate(
        opening_task="Product Troubleshooting",
        customer_tier="Scale",
        channel="slack-connect",
        crm_summary="High-throughput API customer running bi-directional CRM webhook connectors and custom SDK pipelines.",
        turns=(
            _TurnSpec(
                "Our webhook integration {ref_id} is failing with 502 timeout errors and the SDK connector is crashing on sync payload diagnostics.",
                "Product Troubleshooting",
            ),
            _TurnSpec("it is still happening", "Product Troubleshooting", is_short_followup=True),
            _TurnSpec(
                "Legal needs to review HIPAA BAA coverage, GDPR data residency policy, and the DPA subprocessor list for retried webhook payloads.",
                "Policy & Compliance Inquiry",
            ),
            _TurnSpec(
                "Customer impact is critical now so we need an urgent executive escalation, Sev1 incident bridge, and SLA breach remediation plan.",
                "Enterprise Escalation & SLA",
            ),
            _TurnSpec(
                "Please also issue a prorated invoice credit memo for the duplicate overcharge on last month's subscription billing statement.",
                "Billing & Refunds",
            ),
            _TurnSpec(
                "Confirm the diagnostic fix stopped the 502 API timeout and webhook connector sync failures on {ref_id}.",
                "Product Troubleshooting",
            ),
        ),
    ),
    _TicketTemplate(
        opening_task="Enterprise Escalation & SLA",
        customer_tier="Enterprise",
        channel="dedicated-bridge",
        crm_summary="Strategic enterprise deployment with 99.99% contractual uptime SLA and executive sponsor coverage.",
        turns=(
            _TurnSpec(
                "We are experiencing a critical Sev1 production outage on enterprise cluster {ref_id} and require immediate executive escalation and an incident bridge for SLA breach remediation.",
                "Enterprise Escalation & SLA",
            ),
            _TurnSpec("please prioritize this right away", "Enterprise Escalation & SLA", is_short_followup=True),
            _TurnSpec(
                "Our regulatory counsel needs the GDPR incident privacy policy, SOC2 audit disclosure rules, and DPA legal notification window.",
                "Policy & Compliance Inquiry",
            ),
            _TurnSpec(
                "Provide the executive postmortem commitment, contractual SLA breach remediation timeline, and Sev1 outage status for {ref_id}.",
                "Enterprise Escalation & SLA",
            ),
            _TurnSpec(
                "Share the compliance retention schedule, subprocessor legal list, and regulatory audit policy sign-off package.",
                "Policy & Compliance Inquiry",
            ),
        ),
    ),
    _TicketTemplate(
        opening_task="Policy & Compliance Inquiry",
        customer_tier="Enterprise",
        channel="trust-portal",
        crm_summary="Regulated financial-services tenant conducting annual vendor security and privacy procurement review.",
        turns=(
            _TurnSpec(
                "For procurement review {ref_id}, share the latest SOC2 audit report, GDPR data residency policy, HIPAA BAA, and subprocessor DPA addendum.",
                "Policy & Compliance Inquiry",
            ),
            _TurnSpec("please send that over", "Policy & Compliance Inquiry", is_short_followup=True),
            _TurnSpec(
                "Our executive sponsor needs an urgent enterprise escalation bridge to clear contractual SLA breach terms before renewal cutover.",
                "Enterprise Escalation & SLA",
            ),
            _TurnSpec(
                "Confirm the regulatory data deletion retention policy, privacy compliance attestation, and legal audit cadence for {ref_id}.",
                "Policy & Compliance Inquiry",
            ),
            _TurnSpec(
                "Include executive escalation contacts, Sev1 incident bridge commitments, and postmortem SLA remediation guarantees.",
                "Enterprise Escalation & SLA",
            ),
        ),
    ),
    _TicketTemplate(
        opening_task="Billing & Refunds",
        customer_tier="Growth",
        channel="web-chat",
        crm_summary="Mid-market workspace that recently downgraded seat counts ahead of quarterly invoice generation.",
        turns=(
            _TurnSpec(
                "Invoice {ref_id} shows an overcharge after our seat downgrade; please process a prorated subscription refund and resend the billing receipt.",
                "Billing & Refunds",
            ),
            _TurnSpec("yes, go ahead with that", "Billing & Refunds", is_short_followup=True),
            _TurnSpec(
                "Our billing export API integration is also failing with timeout errors and broken webhook sync diagnostics.",
                "Product Troubleshooting",
            ),
            _TurnSpec(
                "Finance auditors requested our SOC2 compliance policy, GDPR invoice retention schedule, and regulatory deletion attestation.",
                "Policy & Compliance Inquiry",
            ),
            _TurnSpec(
                "Confirm the duplicate charge credit memo and finalized prorated refund receipt for invoice {ref_id}.",
                "Billing & Refunds",
            ),
        ),
    ),
)


def _validate_int(value: Any, name: str, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _validate_hour(value: Any, name: str = "hour_of_day") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0, 24), got {value!r}")
    hour = float(value)
    if not math.isfinite(hour) or hour < 0.0 or hour >= 24.0:
        raise ValueError(f"{name} must be in [0, 24), got {value!r}")
    if hour == 0.0:
        hour = 0.0
    return hour


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {value!r}")
    return value


def _build_shared_system_prompt(repeats: int) -> str:
    sections = [f"[Policy Section {idx:02d}] {_PLAYBOOK_BLOCK}" for idx in range(1, repeats + 1)]
    return "\n".join(sections)


def _build_tickets(seed: int, num_tickets: int) -> List[_TicketCase]:
    rng = random.Random(seed)
    tickets: List[_TicketCase] = []
    for idx in range(num_tickets):
        tmpl = _TICKET_TEMPLATES[idx % len(_TICKET_TEMPLATES)]
        cycle = idx // len(_TICKET_TEMPLATES)
        account_num = 10000 + rng.randrange(0, 89999)
        ref_id = f"CASE-{idx + 1:03d}-{rng.randrange(1000, 9999)}"
        ticket_id = f"tkt-{seed}-{idx + 1:03d}"
        crm_lines = [
            f"CRM Context Packet | Ticket: {ticket_id} | Cycle: {cycle + 1}",
            f"Account ID: ACCT-{account_num} | Tier: {tmpl.customer_tier} | Channel: {tmpl.channel}",
            f"Primary Case Reference: {ref_id}",
            f"Account Profile: {tmpl.crm_summary}",
            (
                "Recent Ledger & Telemetry Snapshot: "
                f"active_seats={25 + (idx * 15) % 120}, "
                f"mrr_usd={1200 + idx * 450}, "
                f"open_invoices={[f'INV-{account_num}-{k}' for k in range(1, 5)]}, "
                f"webhook_endpoints=3, "
                f"sso_enforced={'true' if tmpl.customer_tier != 'Growth' else 'false'}, "
                f"region={'us-east' if idx % 2 == 0 else 'eu-central'}, "
                f"compliance_frameworks=['SOC2-Type-II', 'GDPR', 'ISO-27001'], "
                f"prior_ticket_refs={[f'HIST-{account_num - k}' for k in range(1, 7)]}."
            ),
            (
                "Entitlements & Routing Guardrails: "
                "Verify invoice ledger entries before issuing refunds above $500; require SAML "
                "administrator verification prior to MFA resets; attach diagnostic trace IDs to "
                "all webhook engineering handoffs; engage executive bridge immediately for "
                "contractual SLA Sev1 escalations; cite approved trust-center document versions "
                "for regulatory, privacy, and subprocessor inquiries. "
            )
            * 6,
        ]
        turns = tuple(
            _TurnSpec(
                user_text=t.user_text.format(ref_id=ref_id),
                expected_task=t.expected_task,
                is_short_followup=t.is_short_followup,
            )
            for t in tmpl.turns
        )
        tickets.append(
            _TicketCase(
                ticket_id=ticket_id,
                opening_task=tmpl.opening_task,
                customer_tier=tmpl.customer_tier,
                channel=tmpl.channel,
                crm_context="\n".join(crm_lines),
                turns=turns,
            )
        )
    return tickets


def _sorted_counts(mapping: Dict[str, Any]) -> Dict[str, Any]:
    return {k: mapping[k] for k in sorted(mapping)}


def _round_cost_map(mapping: Dict[str, float]) -> Dict[str, float]:
    return {k: round(mapping[k], 6) for k in sorted(mapping)}


def _summarize_analytics(
    strategy: str,
    analytics: Analytics,
    switches: int,
    classifier_overhead_ms_total: float,
    models_used: Sequence[str],
    uncached_cost_usd: float,
    min_quality_violations: int,
) -> Dict[str, Any]:
    rep = analytics.report()
    cache_savings_usd = max(uncached_cost_usd - analytics.cost_usd, 0.0)
    cache_savings_pct = (
        round((cache_savings_usd / uncached_cost_usd) * 100.0, 2) if uncached_cost_usd > 0 else 0.0
    )
    return {
        "strategy": strategy,
        "requests": rep["requests"],
        "served": rep["served"],
        "failed": rep["failed"],
        "model_match_rate": rep["model_match_rate"],
        "fallback_rate": rep["fallback_rate"],
        "pin_hit_rate": rep["pin_hit_rate"],
        "cascade_retries": rep["cascade_retries"],
        "input_tokens": rep["input_tokens"],
        "cached_tokens": rep["cached_tokens"],
        "cache_hit_ratio": rep["cache_hit_ratio"],
        "output_tokens": rep["output_tokens"],
        "total_cost_usd": rep["total_cost_usd"],
        "uncached_cost_usd": round(uncached_cost_usd, 6),
        "cache_savings_usd": round(cache_savings_usd, 6),
        "cache_savings_pct": cache_savings_pct,
        "min_quality_violations": min_quality_violations,
        "avg_ttft_ms": rep["avg_ttft_ms"],
        "classifier_overhead_ms_total": round(classifier_overhead_ms_total, 1),
        "model_switches": switches,
        "models_used": sorted(set(models_used)),
        "by_task": _sorted_counts(rep["by_task"]),
        "by_model": _sorted_counts(rep["by_model"]),
        "cost_by_model": _round_cost_map(rep["cost_by_model"]),
    }


def _run_routed_strategy(
    strategy_name: str,
    config: RouterConfig,
    tickets: Sequence[_TicketCase],
    shared_system_prompt: str,
    hour_of_day: float,
    output_tokens: int,
    use_affinity: bool,
    outage_plan: Optional[Tuple[int, int, Optional[str]]] = None,
) -> Dict[str, Any]:
    clock = SimulatedClock(hour_of_day)
    pricing_feed = PricingFeed(DEFAULT_CATALOG)
    latency_feed = LatencyFeed(DEFAULT_CATALOG)
    metrics = MetricsRefresher(
        pricing=pricing_feed,
        latency=latency_feed,
        clock=clock,
        catalog=DEFAULT_CATALOG,
    )
    metrics.refresh_now()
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

    total_switches = 0
    classifier_overhead_total = 0.0
    uncached_cost_total = 0.0
    min_quality_violations = 0
    all_models: List[str] = []
    ticket_summaries: List[Dict[str, Any]] = []
    outage_log: List[Dict[str, Any]] = []
    broken_pins_recovered = 0
    short_followup_total = 0
    short_followup_resolved = 0
    tickets_failed = 0
    resolved_outage_model: Optional[str] = None

    for t_idx, ticket in enumerate(tickets):
        system_message = f"{ticket.crm_context}\n\n{shared_system_prompt}"
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_message},
        ]
        ticket_models: List[str] = []
        ticket_cost = 0.0
        ticket_uncached_cost = 0.0
        ticket_input = 0
        ticket_cached = 0
        ticket_switches = 0
        ticket_quality_violations = 0
        last_model: Optional[str] = None
        active_outage_model: Optional[str] = None
        outage_event: Optional[Dict[str, Any]] = None
        ticket_failed = False

        for turn_idx, turn in enumerate(ticket.turns):
            if outage_plan is not None and t_idx == outage_plan[0] and turn_idx == outage_plan[1]:
                target_model = outage_plan[2] if outage_plan[2] is not None else last_model
                if target_model is not None:
                    latency_feed.set_outage(target_model, True)
                    metrics.refresh_now()
                    active_outage_model = target_model
                    resolved_outage_model = target_model

            messages.append({"role": "user", "content": turn.user_text})
            aff_id = ticket.ticket_id if use_affinity else None
            try:
                resp = router.complete(
                    messages,
                    affinity_id=aff_id,
                    max_output_tokens=output_tokens,
                )
            except NoModelAvailable:
                ticket_failed = True
                tickets_failed += 1
                break

            messages.append({"role": "assistant", "content": resp.result.content})
            model = resp.model
            snap_prices = metrics.get().prices
            turn_uncached_cost = price_request(
                DEFAULT_CATALOG,
                model,
                resp.result.input_tokens,
                0,
                resp.result.output_tokens,
                snap_prices,
            )
            uncached_cost_total += turn_uncached_cost
            ticket_uncached_cost += turn_uncached_cost

            intended_task_cfg = config.task(turn.expected_task)
            if DEFAULT_CATALOG.get(model).quality < intended_task_cfg.min_quality:
                min_quality_violations += 1
                ticket_quality_violations += 1

            ticket_models.append(model)
            all_models.append(model)
            ticket_cost += resp.result.cost_usd
            ticket_input += resp.result.input_tokens
            ticket_cached += resp.result.cached_tokens
            classifier_overhead_total += resp.decision.classifier_overhead_ms

            if last_model is not None and model != last_model:
                ticket_switches += 1
                total_switches += 1

            if turn.is_short_followup:
                short_followup_total += 1
                if not use_affinity and resp.decision.task == turn.expected_task:
                    short_followup_resolved += 1

            if (
                use_affinity
                and active_outage_model is not None
                and outage_event is None
                and outage_plan is not None
                and t_idx == outage_plan[0]
                and turn_idx == outage_plan[1]
            ):
                pin_broken_note = next(
                    (n for n in resp.decision.notes if n.startswith("pin broken:")),
                    "",
                )
                if pin_broken_note and model != active_outage_model:
                    broken_pins_recovered += 1
                outage_event = {
                    "ticket_id": ticket.ticket_id,
                    "turn_index": turn_idx,
                    "failed_model": active_outage_model,
                    "replacement_model": model,
                    "re_routed_task": resp.decision.task,
                    "fallback_used": resp.fallback_used,
                    "pin_broken_note": pin_broken_note,
                    "subsequent_turn_pinned": False,
                    "provider_restored_after_ticket": False,
                }
            elif (
                use_affinity
                and outage_event is not None
                and outage_plan is not None
                and turn_idx == outage_plan[1] + 1
            ):
                outage_event["subsequent_turn_pinned"] = bool(
                    resp.pinned and model == outage_event["replacement_model"]
                )

            last_model = model
            clock.advance(45.0)

        if active_outage_model is not None:
            latency_feed.set_outage(active_outage_model, False)
            metrics.refresh_now()
            if outage_event is not None:
                outage_event["provider_restored_after_ticket"] = True
                outage_log.append(outage_event)

        clock.advance(120.0)
        ticket_summaries.append(
            {
                "ticket_id": ticket.ticket_id,
                "opening_task": ticket.opening_task,
                "customer_tier": ticket.customer_tier,
                "channel": ticket.channel,
                "turns": len(ticket.turns),
                "short_followups": sum(1 for t in ticket.turns if t.is_short_followup),
                "models_sequence": ticket_models,
                "switches": ticket_switches,
                "cost_usd": round(ticket_cost, 6),
                "uncached_cost_usd": round(ticket_uncached_cost, 6),
                "min_quality_violations": ticket_quality_violations,
                "input_tokens": ticket_input,
                "cached_tokens": ticket_cached,
                "cache_hit_ratio": round(ticket_cached / ticket_input, 4) if ticket_input else 0.0,
                "outage_injected": active_outage_model is not None,
                "failed": ticket_failed,
            }
        )

    return {
        "summary": _summarize_analytics(
            strategy_name,
            analytics,
            total_switches,
            classifier_overhead_total,
            all_models,
            uncached_cost_usd=uncached_cost_total,
            min_quality_violations=min_quality_violations,
        ),
        "raw_cost_usd": analytics.cost_usd,
        "raw_uncached_cost_usd": uncached_cost_total,
        "min_quality_violations": min_quality_violations,
        "tickets": ticket_summaries,
        "outage_log": outage_log,
        "broken_pins_recovered": broken_pins_recovered,
        "short_followup_total": short_followup_total,
        "short_followup_resolved": short_followup_resolved,
        "tickets_failed": tickets_failed,
        "resolved_outage_model": resolved_outage_model,
    }


def _run_fixed_model_strategy(
    strategy_name: str,
    model_name: str,
    config: RouterConfig,
    tickets: Sequence[_TicketCase],
    shared_system_prompt: str,
    hour_of_day: float,
    output_tokens: int,
    outage_plan: Optional[Tuple[int, int, Optional[str]]] = None,
) -> Dict[str, Any]:
    clock = SimulatedClock(hour_of_day)
    pricing_feed = PricingFeed(DEFAULT_CATALOG)
    latency_feed = LatencyFeed(DEFAULT_CATALOG)
    metrics = MetricsRefresher(
        pricing=pricing_feed,
        latency=latency_feed,
        clock=clock,
        catalog=DEFAULT_CATALOG,
    )
    metrics.refresh_now()
    provider = MockProvider(catalog=DEFAULT_CATALOG, metrics=metrics, output_tokens=output_tokens)
    analytics = Analytics()
    uncached_cost_total = 0.0
    min_quality_violations = 0
    model_quality = DEFAULT_CATALOG.get(model_name).quality

    for t_idx, ticket in enumerate(tickets):
        system_message = f"{ticket.crm_context}\n\n{shared_system_prompt}"
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_message},
        ]
        active_outage_model: Optional[str] = None
        for turn_idx, turn in enumerate(ticket.turns):
            if (
                outage_plan is not None
                and outage_plan[2] is not None
                and outage_plan[2] != model_name
                and t_idx == outage_plan[0]
                and turn_idx == outage_plan[1]
            ):
                latency_feed.set_outage(outage_plan[2], True)
                metrics.refresh_now()
                active_outage_model = outage_plan[2]

            messages.append({"role": "user", "content": turn.user_text})
            comp: CompletionResult = provider.complete(
                model_name,
                messages,
                max_output_tokens=output_tokens,
            )
            messages.append({"role": "assistant", "content": comp.content})
            uncached_cost_total += price_request(
                DEFAULT_CATALOG,
                comp.model,
                comp.input_tokens,
                0,
                comp.output_tokens,
                metrics.get().prices,
            )
            if model_quality < config.task(turn.expected_task).min_quality:
                min_quality_violations += 1
            analytics.record(
                RequestRecord(
                    task=turn.expected_task,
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
            clock.advance(45.0)

        if active_outage_model is not None:
            latency_feed.set_outage(active_outage_model, False)
            metrics.refresh_now()
        clock.advance(120.0)

    return _summarize_analytics(
        strategy_name,
        analytics,
        switches=0,
        classifier_overhead_ms_total=0.0,
        models_used=[model_name],
        uncached_cost_usd=uncached_cost_total,
        min_quality_violations=min_quality_violations,
    )


def _describe_task_rankings(config: RouterConfig, hour_of_day: float) -> List[Dict[str, Any]]:
    clock = SimulatedClock(hour_of_day)
    metrics = MetricsRefresher(
        pricing=PricingFeed(DEFAULT_CATALOG),
        latency=LatencyFeed(DEFAULT_CATALOG),
        clock=clock,
        catalog=DEFAULT_CATALOG,
    )
    snap = metrics.refresh_now()
    rows: List[Dict[str, Any]] = []
    for task in config.tasks:
        assert isinstance(task, TaskConfig)
        ranking = rank_pool(task.models, task.policy, snap, DEFAULT_CATALOG)
        rows.append(
            {
                "task": task.name,
                "policy": task.policy.value,
                "min_quality": task.min_quality,
                "configured_pool": list(task.models),
                "ranked_order": [
                    {
                        "rank": cand.rank,
                        "model": cand.model,
                        "ttft_ms": cand.ttft_ms,
                        "blended_price": cand.blended_price,
                        "reason": cand.reason,
                    }
                    for cand in ranking.candidates
                ],
            }
        )
    return rows


def run(
    seed: int = 42,
    num_tickets: int = 6,
    hour_of_day: float = 14.0,
    system_prompt_repeats: int = 24,
    output_tokens: int = 180,
    inject_pin_outage: bool = True,
) -> Dict[str, Any]:
    """Run the omnichannel customer support and escalation desk benchmark."""
    seed = _validate_int(seed, "seed")
    num_tickets = _validate_int(num_tickets, "num_tickets", minimum=1)
    hour_of_day = _validate_hour(hour_of_day, "hour_of_day")
    system_prompt_repeats = _validate_int(system_prompt_repeats, "system_prompt_repeats", minimum=1)
    output_tokens = _validate_int(output_tokens, "output_tokens", minimum=1)
    inject_pin_outage = _validate_bool(inject_pin_outage, "inject_pin_outage")

    config: RouterConfig = load_router(ROUTER_PRESET_PATH, catalog=DEFAULT_CATALOG)
    shared_system_prompt = _build_shared_system_prompt(system_prompt_repeats)
    shared_prompt_tokens = estimate_tokens(shared_system_prompt)
    tickets = _build_tickets(seed=seed, num_tickets=num_tickets)

    outage_ticket_idx = 1 if num_tickets >= 2 else 0
    outage_turn_idx = 2
    pinned_outage_plan: Optional[Tuple[int, int, Optional[str]]] = (
        (outage_ticket_idx, outage_turn_idx, None) if inject_pin_outage else None
    )

    pinned_run = _run_routed_strategy(
        strategy_name="pinned_support_routing",
        config=config,
        tickets=tickets,
        shared_system_prompt=shared_system_prompt,
        hour_of_day=hour_of_day,
        output_tokens=output_tokens,
        use_affinity=True,
        outage_plan=pinned_outage_plan,
    )

    matched_outage_plan: Optional[Tuple[int, int, Optional[str]]] = (
        (outage_ticket_idx, outage_turn_idx, pinned_run["resolved_outage_model"])
        if inject_pin_outage and pinned_run["resolved_outage_model"] is not None
        else None
    )

    naive_run = _run_routed_strategy(
        strategy_name="naive_per_turn_routing",
        config=config,
        tickets=tickets,
        shared_system_prompt=shared_system_prompt,
        hour_of_day=hour_of_day,
        output_tokens=output_tokens,
        use_affinity=False,
        outage_plan=matched_outage_plan,
    )

    frontier_summary = _run_fixed_model_strategy(
        strategy_name="always_frontier",
        model_name="claude-opus-5",
        config=config,
        tickets=tickets,
        shared_system_prompt=shared_system_prompt,
        hour_of_day=hour_of_day,
        output_tokens=output_tokens,
        outage_plan=matched_outage_plan,
    )

    midtier_summary = _run_fixed_model_strategy(
        strategy_name="always_midtier",
        model_name="gpt-5.1",
        config=config,
        tickets=tickets,
        shared_system_prompt=shared_system_prompt,
        hour_of_day=hour_of_day,
        output_tokens=output_tokens,
        outage_plan=matched_outage_plan,
    )

    pinned_summary = pinned_run["summary"]
    naive_summary = naive_run["summary"]
    total_turns = sum(len(t.turns) for t in tickets)

    pinned_cost = float(pinned_summary["total_cost_usd"])
    naive_cost = float(naive_summary["total_cost_usd"])
    frontier_cost = float(frontier_summary["total_cost_usd"])
    midtier_cost = float(midtier_summary["total_cost_usd"])

    savings_vs_naive_pct = round((1.0 - pinned_cost / naive_cost) * 100.0, 2) if naive_cost > 0 else 0.0
    savings_vs_frontier_pct = (
        round((1.0 - pinned_cost / frontier_cost) * 100.0, 2) if frontier_cost > 0 else 0.0
    )
    savings_vs_midtier_pct = (
        round((1.0 - pinned_cost / midtier_cost) * 100.0, 2) if midtier_cost > 0 else 0.0
    )

    pinned_raw_cost = float(pinned_run["raw_cost_usd"])
    pinned_raw_uncached = float(pinned_run["raw_uncached_cost_usd"])
    naive_raw_cost = float(naive_run["raw_cost_usd"])
    naive_raw_uncached = float(naive_run["raw_uncached_cost_usd"])

    pinned_cache_savings_raw = max(pinned_raw_uncached - pinned_raw_cost, 0.0)
    naive_cache_savings_raw = max(naive_raw_uncached - naive_raw_cost, 0.0)
    pinned_cache_savings_pct = (
        round((pinned_cache_savings_raw / pinned_raw_uncached) * 100.0, 2)
        if pinned_raw_uncached > 0
        else 0.0
    )

    dollar_gap = naive_raw_cost - pinned_raw_cost
    incremental_cache_savings_raw = pinned_cache_savings_raw - naive_cache_savings_raw
    model_mix_savings_raw = naive_raw_uncached - pinned_raw_uncached
    if abs(dollar_gap) > 1e-12:
        pinned_vs_naive_cache_share_pct = round((incremental_cache_savings_raw / dollar_gap) * 100.0, 2)
        pinned_vs_naive_model_mix_share_pct = round((model_mix_savings_raw / dollar_gap) * 100.0, 2)
    else:
        pinned_vs_naive_cache_share_pct = 0.0
        pinned_vs_naive_model_mix_share_pct = 0.0

    per_ticket_report: List[Dict[str, Any]] = []
    for p_tkt, n_tkt in zip(pinned_run["tickets"], naive_run["tickets"]):
        p_seq = p_tkt["models_sequence"]
        per_ticket_report.append(
            {
                "ticket_id": p_tkt["ticket_id"],
                "opening_task": p_tkt["opening_task"],
                "customer_tier": p_tkt["customer_tier"],
                "channel": p_tkt["channel"],
                "turns": p_tkt["turns"],
                "short_followups": p_tkt["short_followups"],
                "pinned_initial_model": p_seq[0] if p_seq else None,
                "pinned_final_model": p_seq[-1] if p_seq else None,
                "pinned_models_sequence": p_seq,
                "naive_models_sequence": n_tkt["models_sequence"],
                "pinned_switches": p_tkt["switches"],
                "naive_switches": n_tkt["switches"],
                "pinned_cost_usd": p_tkt["cost_usd"],
                "pinned_uncached_cost_usd": p_tkt["uncached_cost_usd"],
                "naive_cost_usd": n_tkt["cost_usd"],
                "naive_uncached_cost_usd": n_tkt["uncached_cost_usd"],
                "pinned_cache_hit_ratio": p_tkt["cache_hit_ratio"],
                "naive_cache_hit_ratio": n_tkt["cache_hit_ratio"],
                "pinned_min_quality_violations": p_tkt["min_quality_violations"],
                "naive_min_quality_violations": n_tkt["min_quality_violations"],
                "outage_injected": p_tkt["outage_injected"],
                "recovered_from_outage": bool(p_tkt["outage_injected"] and not p_tkt["failed"]),
            }
        )

    metrics_out = {
        "tickets_processed": num_tickets,
        "total_turns": total_turns,
        "pinned_total_cost_usd": pinned_cost,
        "naive_total_cost_usd": naive_cost,
        "frontier_total_cost_usd": frontier_cost,
        "midtier_total_cost_usd": midtier_cost,
        "cost_savings_vs_naive_pct": savings_vs_naive_pct,
        "cost_savings_vs_frontier_pct": savings_vs_frontier_pct,
        "cost_savings_vs_midtier_pct": savings_vs_midtier_pct,
        "pinned_uncached_cost_usd": round(pinned_raw_uncached, 6),
        "pinned_cache_savings_usd": round(pinned_cache_savings_raw, 6),
        "pinned_cache_savings_pct": pinned_cache_savings_pct,
        "pinned_vs_naive_cache_share_pct": pinned_vs_naive_cache_share_pct,
        "pinned_vs_naive_model_mix_share_pct": pinned_vs_naive_model_mix_share_pct,
        "pinned_cache_hit_ratio": pinned_summary["cache_hit_ratio"],
        "naive_cache_hit_ratio": naive_summary["cache_hit_ratio"],
        "pinned_model_switches": pinned_summary["model_switches"],
        "naive_model_switches": naive_summary["model_switches"],
        "pinned_min_quality_violations": pinned_run["min_quality_violations"],
        "naive_min_quality_violations": naive_run["min_quality_violations"],
        "pin_hit_rate": pinned_summary["pin_hit_rate"],
        "broken_pins_recovered": pinned_run["broken_pins_recovered"],
        "short_followup_resolved": naive_run["short_followup_resolved"],
        "short_followup_total": naive_run["short_followup_total"],
        "tickets_failed": pinned_run["tickets_failed"],
    }

    result_out = {
        "configuration": {
            "router_name": config.name,
            "hour_of_day": hour_of_day,
            "shared_system_prompt_tokens": shared_prompt_tokens,
            "output_tokens": output_tokens,
            "inject_pin_outage": inject_pin_outage,
            "affinity_ttl_seconds": config.affinity_ttl_seconds,
            "classifier_overhead_ms": config.classifier_overhead_ms,
            "policies_used": sorted({t.policy.value for t in config.tasks if isinstance(t.policy, Policy)}),
        },
        "strategies": {
            "always_frontier": frontier_summary,
            "always_midtier": midtier_summary,
            "naive_per_turn_routing": naive_summary,
            "pinned_support_routing": pinned_summary,
        },
        "cost_decomposition": {
            "pinned_actual_cost_usd": pinned_cost,
            "pinned_uncached_cost_usd": round(pinned_raw_uncached, 6),
            "pinned_cache_savings_usd": round(pinned_cache_savings_raw, 6),
            "pinned_cache_savings_pct": pinned_cache_savings_pct,
            "naive_actual_cost_usd": naive_cost,
            "naive_uncached_cost_usd": round(naive_raw_uncached, 6),
            "naive_cache_savings_usd": round(naive_cache_savings_raw, 6),
            "pinned_vs_naive_total_savings_usd": round(dollar_gap, 6),
            "incremental_prefix_cache_savings_usd": round(incremental_cache_savings_raw, 6),
            "model_tier_lockin_savings_usd": round(model_mix_savings_raw, 6),
            "pinned_vs_naive_cache_share_pct": pinned_vs_naive_cache_share_pct,
            "pinned_vs_naive_model_mix_share_pct": pinned_vs_naive_model_mix_share_pct,
        },
        "quality_tradeoff": {
            "total_turns": total_turns,
            "pinned_min_quality_violations": pinned_run["min_quality_violations"],
            "naive_min_quality_violations": naive_run["min_quality_violations"],
            "frontier_min_quality_violations": frontier_summary["min_quality_violations"],
            "midtier_min_quality_violations": midtier_summary["min_quality_violations"],
            "pinned_violation_rate_pct": round((pinned_run["min_quality_violations"] / total_turns) * 100.0, 2)
            if total_turns
            else 0.0,
            "naive_violation_rate_pct": round((naive_run["min_quality_violations"] / total_turns) * 100.0, 2)
            if total_turns
            else 0.0,
        },
        "tickets": per_ticket_report,
        "outage_recovery_log": pinned_run["outage_log"],
        "task_pool_rankings": _describe_task_rankings(config, hour_of_day),
    }

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics_out,
        "result": result_out,
    }
