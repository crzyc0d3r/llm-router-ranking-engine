"""Unit, integration, and CLI tests for business use cases and offline benchmarks."""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import tracemalloc
import unittest
from pathlib import Path
from typing import Any, Dict, List

import evaluate as eval_mod
import server as server_mod
from benchmarks.bench_use_cases import benchmark_use_case, run_benchmarks
from router import DEFAULT_CATALOG, InferenceRouter, load_router
from router.affinity import AffinityStore
from router.intent import HeuristicIntentResolver
from router.providers import MockProvider
from router.telemetry import MetricsRefresher, SimulatedClock
from use_cases import (
    USE_CASE_MODULES,
    customer_support_desk,
    enterprise_release_gate,
    finops_spend_governance,
    global_sla_routing,
    list_use_cases,
    regulated_ops_failover,
    run_all,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_SLUGS = (
    "customer_support_desk",
    "global_sla_routing",
    "finops_spend_governance",
    "regulated_ops_failover",
    "enterprise_release_gate",
)

_API_KEY_ENV_VARS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "ROUTER_UPSTREAM_API_KEY",
    "ROUTER_CLASSIFIER_API_KEY",
    "ROUTER_JUDGE_API_KEY",
)


def _offline_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key in _API_KEY_ENV_VARS:
        env.pop(key, None)
    return env


def _contains_key_recursive(obj: Any, target_key: str) -> bool:
    if isinstance(obj, dict):
        if target_key in obj:
            return True
        return any(_contains_key_recursive(v, target_key) for v in obj.values())
    if isinstance(obj, list):
        return any(_contains_key_recursive(item, target_key) for item in obj)
    return False


def _deep_mutate(obj: Any) -> None:
    """Mutate nested dicts and lists in-place to verify caller isolation."""
    if isinstance(obj, dict):
        for key, value in list(obj.items()):
            if isinstance(value, (dict, list)):
                _deep_mutate(value)
            elif isinstance(value, bool):
                obj[key] = not value
            elif isinstance(value, int):
                obj[key] = value + 9999
            elif isinstance(value, float):
                obj[key] = -123.456
            elif isinstance(value, str):
                obj[key] = value + "_mutated"
        obj["__injected__"] = "tampered"
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                _deep_mutate(item)
        obj.append("__tampered__")


class CustomerSupportDeskTests(unittest.TestCase):
    def test_preset_loads_and_validates(self):
        cfg = load_router(customer_support_desk.ROUTER_PRESET_PATH, catalog=DEFAULT_CATALOG)
        self.assertEqual(cfg.name, "support-desk-router")
        self.assertEqual(len(cfg.tasks), 5)
        self.assertGreaterEqual(len(cfg.fallbacks), 2)
        self.assertGreater(cfg.affinity_ttl_seconds, 0)

    def test_default_run_economics_pinning_and_outage_recovery(self):
        out = customer_support_desk.run(seed=42)
        self.assertEqual(out["slug"], "customer_support_desk")
        m = out["metrics"]
        res = out["result"]

        self.assertEqual(m["tickets_processed"], 6)
        self.assertEqual(m["total_turns"], 33)
        self.assertEqual(m["tickets_failed"], 0)

        # Core cost and caching invariants.
        self.assertLess(m["pinned_total_cost_usd"], m["naive_total_cost_usd"])
        self.assertLess(m["naive_total_cost_usd"], m["frontier_total_cost_usd"])
        self.assertLess(m["pinned_total_cost_usd"], m["midtier_total_cost_usd"])
        self.assertGreater(m["cost_savings_vs_naive_pct"], 0.0)
        self.assertGreater(m["cost_savings_vs_frontier_pct"], 0.0)
        self.assertGreater(m["cost_savings_vs_midtier_pct"], 0.0)
        self.assertGreater(m["pinned_cache_savings_pct"], 0.0)
        self.assertAlmostEqual(
            m["pinned_vs_naive_cache_share_pct"] + m["pinned_vs_naive_model_mix_share_pct"],
            100.0,
            delta=0.1,
        )
        self.assertGreater(m["pinned_min_quality_violations"], 0)
        self.assertEqual(m["naive_min_quality_violations"], 0)

        expected_vs_naive = round(
            (1.0 - m["pinned_total_cost_usd"] / m["naive_total_cost_usd"]) * 100.0, 2
        )
        self.assertEqual(m["cost_savings_vs_naive_pct"], expected_vs_naive)

        self.assertGreater(m["pinned_cache_hit_ratio"], m["naive_cache_hit_ratio"])
        self.assertLess(m["pinned_model_switches"], m["naive_model_switches"])
        self.assertGreater(m["pin_hit_rate"], 0.0)

        # Terse follow-up resolution and mid-ticket pin recovery.
        self.assertEqual(m["short_followup_total"], 6)
        self.assertEqual(m["short_followup_resolved"], m["short_followup_total"])
        self.assertGreaterEqual(m["broken_pins_recovered"], 1)

        outage_log = res["outage_recovery_log"]
        self.assertEqual(len(outage_log), 1)
        event = outage_log[0]
        self.assertNotEqual(event["failed_model"], event["replacement_model"])
        self.assertTrue(event["pin_broken_note"].startswith("pin broken:"))
        self.assertTrue(event["subsequent_turn_pinned"])
        self.assertTrue(event["provider_restored_after_ticket"])

    def test_short_followups_require_conversation_history(self):
        cfg = load_router(customer_support_desk.ROUTER_PRESET_PATH, catalog=DEFAULT_CATALOG)
        resolver = HeuristicIntentResolver(cfg.tasks)
        followup_texts = [
            turn.user_text
            for tmpl in customer_support_desk._TICKET_TEMPLATES
            for turn in tmpl.turns
            if turn.is_short_followup
        ]
        self.assertEqual(len(followup_texts), 6)
        for txt in followup_texts:
            with self.subTest(followup=txt):
                decision = resolver.resolve([{"role": "user", "content": txt}])
                self.assertIsNone(decision.task)
                self.assertEqual(decision.confidence, 0.0)

    def test_disable_pin_outage_yields_zero_broken_pins(self):
        out = customer_support_desk.run(seed=42, inject_pin_outage=False)
        m = out["metrics"]
        self.assertEqual(m["broken_pins_recovered"], 0)
        self.assertEqual(m["pinned_model_switches"], 0)
        self.assertEqual(m["tickets_failed"], 0)
        self.assertEqual(out["result"]["outage_recovery_log"], [])
        self.assertLess(m["pinned_total_cost_usd"], m["naive_total_cost_usd"])

    def test_ticket_and_turn_counts_scale_with_num_tickets(self):
        expectations = [(1, 6), (2, 12), (3, 18), (12, 66)]
        for num_tickets, expected_turns in expectations:
            with self.subTest(num_tickets=num_tickets):
                out = customer_support_desk.run(seed=42, num_tickets=num_tickets)
                m = out["metrics"]
                tickets = out["result"]["tickets"]
                self.assertEqual(m["tickets_processed"], num_tickets)
                self.assertEqual(m["total_turns"], expected_turns)
                self.assertEqual(len(tickets), num_tickets)
                self.assertEqual(sum(t["turns"] for t in tickets), expected_turns)
                self.assertEqual(m["short_followup_total"], num_tickets)
                self.assertEqual(m["short_followup_resolved"], num_tickets)
                self.assertEqual(m["tickets_failed"], 0)
                pinned_ticket_cost_sum = sum(t["pinned_cost_usd"] for t in tickets)
                naive_ticket_cost_sum = sum(t["naive_cost_usd"] for t in tickets)
                self.assertAlmostEqual(
                    pinned_ticket_cost_sum, m["pinned_total_cost_usd"], places=5
                )
                self.assertAlmostEqual(
                    naive_ticket_cost_sum, m["naive_total_cost_usd"], places=5
                )

    def test_invalid_inputs_raise_value_error(self):
        invalid_calls = [
            {"num_tickets": 0},
            {"num_tickets": -1},
            {"num_tickets": True},
            {"hour_of_day": -0.1},
            {"hour_of_day": 24.0},
            {"hour_of_day": float("nan")},
            {"hour_of_day": float("inf")},
            {"hour_of_day": True},
            {"system_prompt_repeats": 0},
            {"system_prompt_repeats": -3},
            {"system_prompt_repeats": False},
            {"output_tokens": 0},
            {"output_tokens": -5},
            {"output_tokens": True},
            {"seed": True},
            {"inject_pin_outage": "yes"},
        ]
        for kwargs in invalid_calls:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    customer_support_desk.run(**kwargs)


class GlobalSlaRoutingTests(unittest.TestCase):
    def test_preset_loads_and_validates(self):
        cfg = load_router(global_sla_routing.ROUTER_PRESET_PATH, catalog=DEFAULT_CATALOG)
        self.assertEqual(cfg.name, "global-contact-router")
        self.assertEqual(len(cfg.tasks), 4)
        for task in cfg.tasks:
            self.assertEqual(task.policy.value, "speed_optimization")

    def test_default_24h_diurnal_sla_invariants(self):
        out = global_sla_routing.run(seed=42)
        self.assertEqual(out["slug"], "global_sla_routing")
        m = out["metrics"]
        res = out["result"]

        self.assertEqual(m["hours_simulated"], 24)
        self.assertEqual(m["total_requests"], 144)

        self.assertGreater(m["dynamic_sla_compliance_pct"], m["static_sla_compliance_pct"])
        self.assertGreater(m["dynamic_sla_compliance_pct"], m["us_single_sla_compliance_pct"])
        self.assertGreater(m["dynamic_sla_compliance_pct"], m["asia_single_sla_compliance_pct"])
        self.assertGreater(m["sla_breaches_avoided_vs_static"], 0)
        self.assertLess(m["dynamic_mean_ttft_ms"], m["static_mean_ttft_ms"])
        self.assertLess(m["dynamic_p95_ttft_ms"], m["static_p95_ttft_ms"])
        self.assertGreater(
            m["dynamic_sla_compliance_with_classifier_ms_pct"],
            m["static_sla_compliance_with_classifier_ms_pct"],
        )
        self.assertGreater(
            m["dynamic_sla_compliance_with_classifier_ms_pct"],
            m["asia_single_sla_compliance_pct"],
        )
        self.assertGreater(
            m["dynamic_sla_compliance_with_classifier_ms_pct"],
            m["us_single_sla_compliance_pct"],
        )
        self.assertEqual(
            m["dynamic_mean_ttft_with_classifier_ms"],
            round(m["dynamic_mean_ttft_ms"] + 200.0, 1),
        )
        self.assertGreaterEqual(m["diurnal_leader_switches"], 2)

        by_region = res["by_region"]
        self.assertEqual(set(by_region.keys()), {"APAC", "EMEA", "Americas"})
        self.assertEqual(sum(r["requests"] for r in by_region.values()), m["total_requests"])
        self.assertEqual(
            sum(res["leader_switches_by_task"].values()), m["diurnal_leader_switches"]
        )

    def test_custom_hours_single_subset_and_caller_list_immutability(self):
        single = global_sla_routing.run(seed=42, requests_per_hour=4, hours=(15,))
        self.assertEqual(single["metrics"]["hours_simulated"], 1)
        self.assertEqual(single["metrics"]["total_requests"], 4)
        self.assertEqual(single["metrics"]["diurnal_leader_switches"], 0)
        self.assertEqual(len(single["result"]["hourly_leader_timeline"]), 1)
        self.assertEqual(set(single["result"]["by_region"].keys()), {"EMEA"})

        mutable_hours: List[int] = [3, 15]
        subset = global_sla_routing.run(seed=42, requests_per_hour=5, hours=mutable_hours)
        self.assertEqual(mutable_hours, [3, 15])
        self.assertEqual(subset["metrics"]["hours_simulated"], 2)
        self.assertEqual(subset["metrics"]["total_requests"], 10)
        self.assertEqual(len(subset["result"]["hourly_leader_timeline"]), 2)
        self.assertEqual(set(subset["result"]["by_region"].keys()), {"APAC", "EMEA"})
        self.assertGreaterEqual(subset["metrics"]["diurnal_leader_switches"], 1)

        # Mutating caller's list after the call must not affect returned config.
        mutable_hours.append(22)
        self.assertEqual(subset["result"]["configuration"]["hours"], [3, 15])

    def test_invalid_inputs_raise_value_error(self):
        invalid_calls = [
            {"requests_per_hour": 0},
            {"requests_per_hour": -2},
            {"requests_per_hour": True},
            {"sla_ttft_ms": 0},
            {"sla_ttft_ms": -5},
            {"sla_ttft_ms": float("inf")},
            {"sla_ttft_ms": float("nan")},
            {"sla_ttft_ms": True},
            {"hours": []},
            {"hours": [24]},
            {"hours": [-1]},
            {"hours": [True]},
            {"hours": "12"},
            {"hours": bytearray(b"\x01\x02")},
            {"hours": memoryview(b"\x01\x02")},
            {"output_tokens": 0},
            {"output_tokens": -1},
            {"output_tokens": False},
            {"seed": True},
        ]
        for kwargs in invalid_calls:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    global_sla_routing.run(**kwargs)


class FinopsSpendGovernanceTests(unittest.TestCase):
    def test_preset_loads_and_validates(self):
        cfg = load_router(finops_spend_governance.ROUTER_PRESET_PATH, catalog=DEFAULT_CATALOG)
        self.assertEqual(cfg.name, "finops-enterprise-router")
        self.assertEqual(len(cfg.tasks), 4)
        for task in cfg.tasks:
            self.assertEqual(task.policy.value, "cost_efficiency")

    def test_default_three_phase_arbitrage_and_spend_reconciliation(self):
        out = finops_spend_governance.run(seed=42)
        self.assertEqual(out["slug"], "finops_spend_governance")
        m = out["metrics"]
        res = out["result"]

        self.assertEqual(m["phases_simulated"], 3)
        self.assertEqual(m["total_requests"], 48)
        self.assertGreaterEqual(m["price_shock_reorders"], 3)

        self.assertLess(m["dynamic_total_cost_usd"], m["stale_total_cost_usd"])
        self.assertLess(m["stale_total_cost_usd"], m["frontier_total_cost_usd"])
        self.assertGreater(m["savings_vs_stale_pct"], 0.0)
        self.assertGreater(m["savings_vs_frontier_pct"], 0.0)

        self.assertLessEqual(m["projected_monthly_dynamic_usd"], m["monthly_budget_usd"])
        self.assertTrue(m["dynamic_within_budget"])
        self.assertFalse(m["stale_within_budget"])
        self.assertEqual(m["model_match_rate"], 1.0)

        # Department-level spend must reconcile against totals.
        depts = res["by_department"]
        self.assertEqual(len(depts), 4)
        self.assertEqual(sum(d["requests"] for d in depts), m["total_requests"])
        self.assertAlmostEqual(
            sum(d["dynamic_cost_usd"] for d in depts), m["dynamic_total_cost_usd"], places=5
        )
        self.assertAlmostEqual(
            sum(d["stale_cost_usd"] for d in depts), m["stale_total_cost_usd"], places=5
        )
        self.assertAlmostEqual(
            sum(d["frontier_cost_usd"] for d in depts), m["frontier_total_cost_usd"], places=5
        )

        # Phase-level costs and reorder counts must reconcile.
        phases = res["phases"]
        self.assertEqual(len(phases), 3)
        self.assertAlmostEqual(
            sum(p["phase_cost_usd"]["dynamic"] for p in phases),
            m["dynamic_total_cost_usd"],
            places=5,
        )
        reorders_counted = sum(len(p["leader_reorders_from_previous"]) for p in phases)
        self.assertEqual(reorders_counted, m["price_shock_reorders"])
        self.assertGreater(res["stale_invoice_surprise_usd"], 0.0)

    def test_budget_gating_flips_on_tight_budget_and_small_batch_succeeds(self):
        tight = finops_spend_governance.run(seed=42, monthly_budget_usd=50.0)
        self.assertFalse(tight["metrics"]["dynamic_within_budget"])
        self.assertFalse(tight["metrics"]["stale_within_budget"])

        generous = finops_spend_governance.run(seed=42, monthly_budget_usd=1000.0)
        self.assertTrue(generous["metrics"]["dynamic_within_budget"])
        self.assertTrue(generous["metrics"]["stale_within_budget"])

        # Exact-cent boundary aligns with rounded projected monthly spend ($178.73).
        exact_match = finops_spend_governance.run(seed=42, monthly_budget_usd=178.73)
        self.assertTrue(exact_match["metrics"]["dynamic_within_budget"])
        one_cent_short = finops_spend_governance.run(seed=42, monthly_budget_usd=178.72)
        self.assertFalse(one_cent_short["metrics"]["dynamic_within_budget"])

        small = finops_spend_governance.run(seed=42, requests_per_phase=3)
        self.assertEqual(small["metrics"]["total_requests"], 9)
        self.assertGreaterEqual(small["metrics"]["price_shock_reorders"], 3)
        self.assertLess(
            small["metrics"]["dynamic_total_cost_usd"],
            small["metrics"]["frontier_total_cost_usd"],
        )

    def test_invalid_inputs_raise_value_error(self):
        invalid_calls = [
            {"requests_per_phase": 0},
            {"requests_per_phase": -4},
            {"requests_per_phase": True},
            {"monthly_budget_usd": 0},
            {"monthly_budget_usd": -25.0},
            {"monthly_budget_usd": float("nan")},
            {"monthly_budget_usd": float("inf")},
            {"monthly_budget_usd": True},
            {"monthly_scale_factor": 0},
            {"monthly_scale_factor": -10},
            {"monthly_scale_factor": True},
            {"hour_of_day": -0.1},
            {"hour_of_day": 24.0},
            {"hour_of_day": 25},
            {"hour_of_day": float("nan")},
            {"output_tokens": 0},
            {"output_tokens": -1},
            {"output_tokens": False},
            {"seed": True},
        ]
        for kwargs in invalid_calls:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    finops_spend_governance.run(**kwargs)


class RegulatedOpsFailoverTests(unittest.TestCase):
    def test_preset_loads_and_validates(self):
        cfg = load_router(regulated_ops_failover.ROUTER_PRESET_PATH, catalog=DEFAULT_CATALOG)
        self.assertEqual(cfg.name, "regulated-ops-router")
        self.assertEqual(len(cfg.tasks), 4)
        self.assertEqual(len(cfg.fallbacks), 3)

    def test_five_stage_failover_availability_and_stage_invariants(self):
        out = regulated_ops_failover.run(seed=42)
        self.assertEqual(out["slug"], "regulated_ops_failover")
        m = out["metrics"]
        res = out["result"]

        self.assertEqual(m["stages_simulated"], 5)
        self.assertEqual(m["total_requests"], 30)
        self.assertEqual(m["resilient_availability_pct"], 100.0)
        self.assertEqual(m["resilient_failed"], 0)
        self.assertEqual(m["resilient_served"], m["total_requests"])
        self.assertGreater(m["single_primary_failed"], 0)
        self.assertGreater(
            m["resilient_availability_pct"], m["single_primary_availability_pct"]
        )
        self.assertEqual(
            m["availability_gain_pct_pts"],
            round(m["resilient_availability_pct"] - m["single_primary_availability_pct"], 2),
        )

        self.assertGreater(m["rate_limited_exclusions"], 0)
        self.assertGreater(m["unavailable_exclusions"], 0)
        self.assertGreaterEqual(
            m["excluded_audit_events"],
            m["rate_limited_exclusions"] + m["unavailable_exclusions"],
        )
        self.assertGreater(m["midflight_cascade_retries"], 0)
        self.assertGreater(m["router_fallback_activations"], 0)
        self.assertGreater(m["broken_pins_recovered"], 0)
        self.assertEqual(m["audit_trail_completeness_pct"], 100.0)

        stages_by_id = {st["stage_id"]: st for st in res["stages"]}
        self.assertEqual(
            list(stages_by_id.keys()),
            [
                "steady_state",
                "rate_limit_storm",
                "stale_snapshot_midflight_429",
                "full_pool_outage_fallback",
                "recovery",
            ],
        )
        self.assertEqual(stages_by_id["steady_state"]["single_primary_failed"], 0)
        self.assertGreater(stages_by_id["rate_limit_storm"]["rate_limited_exclusions"], 0)
        self.assertGreater(stages_by_id["rate_limit_storm"]["broken_pins_recovered"], 0)
        self.assertGreater(stages_by_id["stale_snapshot_midflight_429"]["cascade_retries"], 0)
        self.assertGreater(
            stages_by_id["full_pool_outage_fallback"]["fallback_activations"], 0
        )
        self.assertGreater(
            stages_by_id["full_pool_outage_fallback"]["unavailable_exclusions"], 0
        )
        self.assertEqual(stages_by_id["recovery"]["resilient_failed"], 0)
        self.assertEqual(stages_by_id["recovery"]["single_primary_failed"], 0)
        self.assertEqual(m["expired_pins_swept_on_recovery"], 3)
        self.assertEqual(res["expired_pins_swept_on_recovery"], 3)
        recovery_records = [
            rec for rec in res["sample_audit_records"] if rec["stage"] == "recovery"
        ]
        self.assertGreater(len(recovery_records), 0)
        for rec in recovery_records:
            self.assertTrue(rec["primary_used"])

        small = regulated_ops_failover.run(seed=42, requests_per_stage=2)
        self.assertGreaterEqual(small["metrics"]["expired_pins_swept_on_recovery"], 1)
        self.assertEqual(
            small["metrics"]["expired_pins_swept_on_recovery"],
            small["result"]["expired_pins_swept_on_recovery"],
        )

    def test_audit_records_carry_explicit_explanations_for_every_failover(self):
        out = regulated_ops_failover.run(seed=42)
        records = out["result"]["sample_audit_records"]
        self.assertGreaterEqual(len(records), 5)
        covered_stages = {rec["stage"] for rec in records}
        self.assertEqual(
            covered_stages,
            {
                "steady_state",
                "rate_limit_storm",
                "stale_snapshot_midflight_429",
                "full_pool_outage_fallback",
                "recovery",
            },
        )

        failover_records = []
        for rec in records:
            self.assertTrue(rec["auditable"])
            self.assertTrue(rec["served_model"])
            self.assertTrue(rec["attempts"])
            self.assertTrue(any(a["ok"] for a in rec["attempts"]))
            if not rec["primary_used"]:
                failover_records.append(rec)
                has_excluded = len(rec["excluded"]) > 0
                has_failed_attempt = any(
                    (not a["ok"]) and bool(a.get("error")) for a in rec["attempts"]
                )
                has_explanatory_note = any(bool(n.strip()) for n in rec["notes"])
                self.assertTrue(
                    has_excluded or has_failed_attempt or has_explanatory_note,
                    f"Failover audit record {rec['request_id']} lacks failover explanation",
                )

        self.assertGreater(len(failover_records), 0)

    def test_invalid_inputs_raise_value_error(self):
        invalid_calls = [
            {"requests_per_stage": 0},
            {"requests_per_stage": -1},
            {"requests_per_stage": True},
            {"hour_of_day": -1},
            {"hour_of_day": 24},
            {"hour_of_day": float("nan")},
            {"hour_of_day": float("inf")},
            {"hour_of_day": False},
            {"output_tokens": 0},
            {"output_tokens": -10},
            {"output_tokens": True},
            {"seed": True},
        ]
        for kwargs in invalid_calls:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    regulated_ops_failover.run(**kwargs)


class EnterpriseReleaseGateTests(unittest.TestCase):
    def test_preset_loads_and_validates(self):
        cfg = load_router(enterprise_release_gate.ROUTER_PRESET_PATH, catalog=DEFAULT_CATALOG)
        self.assertEqual(cfg.name, "enterprise-governance-router")
        self.assertEqual(len(cfg.tasks), 5)

    def test_default_gate_approves_crisp_candidate_and_blocks_drifted_config(self):
        out = enterprise_release_gate.run(seed=42)
        self.assertEqual(out["slug"], "enterprise_release_gate")
        m = out["metrics"]
        res = out["result"]

        self.assertEqual(m["dataset_rows"], 20)
        self.assertTrue(m["candidate_approved"])
        self.assertGreaterEqual(m["candidate_routing_accuracy"], 0.90)
        self.assertLessEqual(m["candidate_fallback_rate"], 0.25)
        self.assertGreaterEqual(m["candidate_capability_pass_rate"], 0.90)
        self.assertGreater(m["candidate_savings_vs_frontier_pct"], 0.0)

        self.assertFalse(m["drifted_approved"])
        self.assertTrue(m["drift_blocked_by_gate"])
        self.assertLess(m["drifted_routing_accuracy"], m["candidate_routing_accuracy"])
        self.assertGreater(m["drifted_fallback_rate"], m["candidate_fallback_rate"])
        self.assertLess(
            m["drifted_capability_pass_rate"], m["candidate_capability_pass_rate"]
        )
        self.assertGreater(m["drifted_misrouted_count"], 0)
        self.assertGreaterEqual(m["drifted_analytics_hints_count"], 1)

        self.assertEqual(res["candidate_crisp"]["gate_verdict"], "APPROVED")
        self.assertEqual(res["candidate_crisp"]["failed_gates"], [])
        self.assertEqual(res["drifted_vague"]["gate_verdict"], "BLOCKED")
        self.assertGreaterEqual(len(res["drifted_vague"]["failed_gates"]), 1)
        self.assertTrue(res["comparison"]["gate_protected_release"])

    def test_tight_thresholds_flip_candidate_approval(self):
        out = enterprise_release_gate.run(
            seed=42,
            min_routing_accuracy=1.0,
            max_fallback_rate=0.05,
        )
        m = out["metrics"]
        self.assertFalse(m["candidate_approved"])
        self.assertEqual(out["result"]["candidate_crisp"]["gate_verdict"], "BLOCKED")
        failed_gates = out["result"]["candidate_crisp"]["failed_gates"]
        self.assertTrue(any("fallback_rate" in msg for msg in failed_gates))

    def test_custom_dataset_and_base_config_immutability(self):
        custom_rows = enterprise_release_gate.build_default_dataset()[:6]
        snapshot = copy.deepcopy(custom_rows)

        out = enterprise_release_gate.run(seed=42, dataset=custom_rows)
        self.assertEqual(custom_rows, snapshot)
        self.assertEqual(out["metrics"]["dataset_rows"], 6)
        self.assertTrue(out["metrics"]["candidate_approved"])

        base_cfg = load_router(
            enterprise_release_gate.ROUTER_PRESET_PATH, catalog=DEFAULT_CATALOG
        )
        base_before = copy.deepcopy(base_cfg.to_dict())
        drifted_cfg = enterprise_release_gate.build_drifted_config(base_cfg)
        self.assertEqual(base_cfg.to_dict(), base_before)
        self.assertNotEqual(drifted_cfg.to_dict(), base_before)

    def test_invalid_inputs_raise_value_error(self):
        invalid_calls = [
            {"min_routing_accuracy": -0.1},
            {"min_routing_accuracy": 1.1},
            {"min_routing_accuracy": float("nan")},
            {"min_routing_accuracy": True},
            {"max_fallback_rate": 1.5},
            {"max_fallback_rate": -0.01},
            {"max_fallback_rate": False},
            {"min_capability_pass": -0.5},
            {"min_capability_pass": 1.2},
            {"min_capability_pass": float("inf")},
            {"baseline_model": "nonexistent"},
            {"baseline_model": ""},
            {"baseline_model": 123},
            {"dataset": []},
            {"dataset": "invalid"},
            {"dataset": [{}]},
            {"dataset": [{"id": "row-1", "messages": []}]},
            {
                "dataset": [
                    {"id": "row-1", "messages": [{"role": "invalid", "content": "hi"}]}
                ]
            },
            {"hour_of_day": -0.1},
            {"hour_of_day": 24},
            {"hour_of_day": float("nan")},
            {"seed": True},
        ]
        for kwargs in invalid_calls:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    enterprise_release_gate.run(**kwargs)

    def test_duplicate_dataset_row_ids_raise_value_error(self):
        msg = [{"role": "user", "content": "Review the MSA indemnification clause."}]
        duplicate_cases = [
            (
                "explicit_duplicate",
                [
                    {"id": "dup-01", "expected_task": "Contract & MSA Review", "difficulty": 0.8, "messages": msg},
                    {"id": "dup-01", "expected_task": "Contract & MSA Review", "difficulty": 0.8, "messages": msg},
                ],
            ),
            (
                "whitespace_padded_duplicate",
                [
                    {"id": "dup-01", "expected_task": "Contract & MSA Review", "difficulty": 0.8, "messages": msg},
                    {"id": " dup-01 ", "expected_task": "Contract & MSA Review", "difficulty": 0.8, "messages": msg},
                ],
            ),
            (
                "implicit_default_id_collision",
                [
                    {"id": "row-02", "expected_task": "Contract & MSA Review", "difficulty": 0.8, "messages": msg},
                    {"expected_task": "Contract & MSA Review", "difficulty": 0.8, "messages": msg},
                ],
            ),
            (
                "reverse_implicit_default_id_collision",
                [
                    {"expected_task": "Contract & MSA Review", "difficulty": 0.8, "messages": msg},
                    {"id": "row-01", "expected_task": "Contract & MSA Review", "difficulty": 0.8, "messages": msg},
                ],
            ),
        ]
        for label, bad_dataset in duplicate_cases:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    enterprise_release_gate.run(seed=42, dataset=bad_dataset)


class CrossCuttingIntegrationAndCliTests(unittest.TestCase):
    def test_run_all_determinism_mutation_isolation_and_no_decision_ms(self):
        first = run_all(seed=42)
        first_json = json.dumps(first, sort_keys=True)
        _deep_mutate(first)

        second = run_all(seed=42)
        second_json = json.dumps(second, sort_keys=True)

        self.assertEqual(first_json, second_json)
        self.assertEqual([u["slug"] for u in second["use_cases"]], list(EXPECTED_SLUGS))
        self.assertFalse(_contains_key_recursive(second, "decision_ms"))

    def test_registry_list_and_selection_validation(self):
        listed = list_use_cases()
        self.assertEqual([item["slug"] for item in listed], list(USE_CASE_MODULES))
        for item in listed:
            self.assertTrue(item["title"].strip())
            self.assertTrue(item["summary"].strip())
            self.assertTrue((REPO_ROOT / item["module"]).is_file())

        subset = run_all(seed=42, only=["customer_support_desk", "enterprise_release_gate"])
        self.assertEqual(
            [u["slug"] for u in subset["use_cases"]],
            ["customer_support_desk", "enterprise_release_gate"],
        )

        for bad_kwargs in (
            {"only": ["does_not_exist"]},
            {"only": []},
            {"only": "customer_support_desk"},
            {"seed": True},
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises(ValueError):
                    run_all(**bad_kwargs)

    def test_all_five_presets_work_with_server_build_router(self):
        preset_prompts = [
            (
                "support-desk-router.json",
                "We were charged twice on our subscription invoice and need a duplicate refund receipt.",
            ),
            (
                "global-contact-router.json",
                "Check courier tracking and shipment delivery status for parcel ORD-9012.",
            ),
            (
                "finops-enterprise-router.json",
                "Prepare quarterly FP&A EBITDA variance analysis and general ledger reconciliation.",
            ),
            (
                "regulated-ops-router.json",
                "Screen wire transfer alert for AML and OFAC SDN sanctions watchlist risk.",
            ),
            (
                "enterprise-governance-router.json",
                "Review the MSA redline on mutual indemnification and limitation of liability.",
            ),
        ]

        for filename, prompt in preset_prompts:
            with self.subTest(preset=filename):
                path = REPO_ROOT / "routers" / filename
                cfg = load_router(path, catalog=DEFAULT_CATALOG)
                self.assertTrue(cfg.name)

                router = server_mod.build_router(
                    str(path),
                    provider="mock",
                    intent="heuristic",
                    hour=10.0,
                )
                try:
                    resp = router.complete(
                        [{"role": "user", "content": prompt}],
                        affinity_id=f"test-{cfg.name}",
                    )
                    self.assertIn(resp.model, DEFAULT_CATALOG)
                    self.assertIsNotNone(resp.decision.task)
                    self.assertFalse(resp.fallback_used)
                    payload = resp.to_openai_dict()
                    self.assertEqual(payload["model"], resp.model)
                    self.assertTrue(payload["choices"])
                    self.assertIn("routing", payload)
                    self.assertIn("usage", payload)
                finally:
                    router.metrics.stop()

    def test_evaluate_harness_compatibility(self):
        cfg = load_router(
            enterprise_release_gate.ROUTER_PRESET_PATH, catalog=DEFAULT_CATALOG
        )
        clock = SimulatedClock(11.0)
        metrics = MetricsRefresher(clock=clock, catalog=DEFAULT_CATALOG)
        metrics.refresh_now()
        router = InferenceRouter(
            config=cfg,
            catalog=DEFAULT_CATALOG,
            metrics=metrics,
            intent_resolver=HeuristicIntentResolver(cfg.tasks),
            provider=MockProvider(catalog=DEFAULT_CATALOG, metrics=metrics),
        )
        rows = enterprise_release_gate.build_default_dataset()
        report = eval_mod.evaluate(
            router, rows, eval_mod.OfflineJudge(router.catalog), "claude-opus-5"
        )
        summary = report["summary"]
        self.assertEqual(summary["rows"], 20)
        self.assertEqual(summary["errors"], 0)
        self.assertEqual(summary["routing_accuracy"], 1.0)
        self.assertEqual(summary["capability_pass_rate"], 1.0)

    def test_cli_use_cases_subprocess(self):
        env = _offline_env()

        proc = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual([u["slug"] for u in payload["use_cases"]], list(EXPECTED_SLUGS))
        self.assertFalse(_contains_key_recursive(payload, "decision_ms"))

        proc_only = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "use_cases",
                "--only",
                "customer_support_desk,regulated_ops_failover",
                "--json",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_only.returncode, 0, proc_only.stderr)
        only_payload = json.loads(proc_only.stdout)
        self.assertEqual(
            [u["slug"] for u in only_payload["use_cases"]],
            ["customer_support_desk", "regulated_ops_failover"],
        )

        proc_human = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_human.returncode, 0, proc_human.stderr)
        for slug in EXPECTED_SLUGS:
            self.assertIn(slug, proc_human.stdout)

        proc_bad = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--only", "unknown_slug"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc_bad.returncode, 0)

    def test_cli_benchmarks_subprocess_and_error_handling(self):
        env = _offline_env()

        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "benchmarks.bench_use_cases",
                "--json",
                "--runs",
                "3",
                "--seed",
                "7",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["seed"], 7)
        self.assertEqual(payload["runs"], 3)

        benches = payload["benchmarks"]
        self.assertEqual([b["slug"] for b in benches], list(EXPECTED_SLUGS))
        for entry in benches:
            self.assertEqual(entry["runs"], 3)
            for field in (
                "mean_ms",
                "p50_ms",
                "p95_ms",
                "min_ms",
                "max_ms",
                "ops_per_sec",
                "peak_memory_kb",
            ):
                val = entry[field]
                self.assertIsInstance(val, (int, float))
                self.assertTrue(math.isfinite(val), f"{entry['slug']}.{field} not finite")
                self.assertGreater(val, 0.0, f"{entry['slug']}.{field} must be > 0")
            self.assertLessEqual(entry["min_ms"], entry["p50_ms"])
            self.assertLessEqual(entry["p50_ms"], entry["p95_ms"])
            self.assertLessEqual(entry["p95_ms"], entry["max_ms"])
            self.assertIsInstance(entry["quality_metrics"], dict)
            self.assertGreater(len(entry["quality_metrics"]), 0)

        scaling = payload["scaling"]
        self.assertEqual(len(scaling), 4)
        self.assertEqual(
            [g["slug"] for g in scaling],
            [
                "customer_support_desk",
                "global_sla_routing",
                "finops_spend_governance",
                "regulated_ops_failover",
            ],
        )
        for group in scaling:
            points = group["points"]
            self.assertGreaterEqual(len(points), 2)
            units = [pt["work_units"] for pt in points]
            self.assertEqual(units, sorted(units))
            self.assertGreater(units[-1], units[0])
            for pt in points:
                self.assertGreater(pt["mean_ms"], 0.0)
                self.assertGreaterEqual(pt["p95_ms"], pt["p50_ms"])
                self.assertGreater(pt["p50_ms"], 0.0)
                self.assertGreater(pt["ops_per_sec"], 0.0)

        proc_reg = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "benchmarks.bench_use_cases",
                "--only",
                "regulated_ops_failover",
                "--runs",
                "3",
                "--json",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_reg.returncode, 0, proc_reg.stderr)
        reg_payload = json.loads(proc_reg.stdout)
        self.assertEqual([b["slug"] for b in reg_payload["benchmarks"]], ["regulated_ops_failover"])
        self.assertEqual(len(reg_payload["scaling"]), 1)
        reg_scale = reg_payload["scaling"][0]
        self.assertEqual(reg_scale["slug"], "regulated_ops_failover")
        self.assertEqual([pt["param_value"] for pt in reg_scale["points"]], [3, 6, 12])
        self.assertEqual([pt["work_units"] for pt in reg_scale["points"]], [15, 30, 60])

        proc_human = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "benchmarks.bench_use_cases",
                "--runs",
                "2",
                "--only",
                "customer_support_desk",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_human.returncode, 0, proc_human.stderr)
        self.assertIn("customer_support_desk", proc_human.stdout)
        self.assertIn("Workload Scaling Summary", proc_human.stdout)

        for bad_args in (
            ["--only", "does_not_exist"],
            ["--runs", "0"],
            ["--runs", "-3"],
            ["--only", "customer_support_desk,"],
        ):
            with self.subTest(bad_args=bad_args):
                proc_err = subprocess.run(
                    [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", *bad_args],
                    cwd=str(REPO_ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(proc_err.returncode, 0)

    def test_benchmark_programmatic_validation(self):
        for bad_kwargs in (
            {"runs": 0},
            {"runs": -1},
            {"runs": True},
            {"seed": False},
            {"only": ["unknown_slug"]},
            {"only": []},
            {"only": "customer_support_desk"},
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises(ValueError):
                    run_benchmarks(**bad_kwargs)

        with self.assertRaises(ValueError):
            benchmark_use_case("unknown_slug", runs=2, seed=42)

    def test_empty_affinity_store_identity_and_simulated_clock_sweep(self):
        cfg = load_router(regulated_ops_failover.ROUTER_PRESET_PATH, catalog=DEFAULT_CATALOG)
        clock = SimulatedClock(10.0)
        metrics = MetricsRefresher(clock=clock, catalog=DEFAULT_CATALOG)
        metrics.refresh_now()
        store = AffinityStore(ttl_seconds=30.0, clock=clock.now)
        self.assertEqual(len(store), 0)

        router = InferenceRouter(
            config=cfg,
            catalog=DEFAULT_CATALOG,
            metrics=metrics,
            provider=MockProvider(catalog=DEFAULT_CATALOG, metrics=metrics),
            affinity=store,
        )
        self.assertIs(router.affinity, store)

        router.complete(
            [{"role": "user", "content": "Screen wire alert for AML OFAC sanctions risk."}],
            affinity_id="case-sweep-01",
        )
        self.assertEqual(len(store), 1)
        self.assertEqual(store.sweep(), 0)

        clock.advance(31.0)
        self.assertEqual(store.sweep(), 1)
        self.assertEqual(len(store), 0)

    def test_negative_zero_hour_of_day_canonicalizes_to_positive_zero(self):
        modules = (
            ("customer_support_desk", customer_support_desk),
            ("finops_spend_governance", finops_spend_governance),
            ("regulated_ops_failover", regulated_ops_failover),
            ("enterprise_release_gate", enterprise_release_gate),
        )
        for slug, mod in modules:
            with self.subTest(slug=slug):
                out_neg = mod.run(seed=42, hour_of_day=-0.0)
                out_pos = mod.run(seed=42, hour_of_day=0.0)
                neg_json = json.dumps(out_neg, sort_keys=True)
                pos_json = json.dumps(out_pos, sort_keys=True)
                self.assertNotIn("-0.0", neg_json)
                self.assertEqual(neg_json, pos_json)

    def test_benchmark_nested_active_tracemalloc_reports_incremental_peak(self):
        already_tracing = tracemalloc.is_tracing()
        if not already_tracing:
            tracemalloc.start()
        try:
            # Allocate a 2 MiB decoy buffer before benchmarking; incremental peak must exclude it.
            decoy = bytearray(2 * 1024 * 1024)
            self.assertEqual(len(decoy), 2 * 1024 * 1024)
            entry = benchmark_use_case("enterprise_release_gate", runs=2, seed=42)
            self.assertTrue(tracemalloc.is_tracing())
            self.assertGreater(entry["peak_memory_kb"], 0.0)
            self.assertLess(entry["peak_memory_kb"], 1024.0)
        finally:
            if not already_tracing:
                tracemalloc.stop()


if __name__ == "__main__":
    unittest.main()
