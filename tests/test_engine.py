import unittest

from router import NoModelAvailable
from router.affinity import AffinityStore
from router.intent import HeuristicIntentResolver, _parse_decision
from router.providers import MockProvider, RateLimited, price_request
from router import DEFAULT_CATALOG

from .helpers import assistant, make_router, user

BUG = "pytest fails with KeyError: 'user_id' in handlers.py line 42, traceback attached. Why does this fail?"
ARCH = "Design a transactional outbox pattern for PostgreSQL and Kafka including the schema and idempotency handling."
PERF = "This report query takes 40 seconds; it's an N+1 in the ORM loop. Make it faster."
DOCS = "What does the retry_with_backoff decorator in utils.py do? Write a docstring for it."
OFFTOPIC = "What's a good recipe for banana bread?"


class IntentTests(unittest.TestCase):
    def setUp(self):
        self.router, *_ = make_router()

    def test_single_turn_prompts_resolve_to_expected_tasks(self):
        cases = {
            BUG: "Bug Fixing",
            ARCH: "System Architecture & Design",
            PERF: "Performance Optimization",
            DOCS: "Code Explanation & Docs",
            "Implement a FastAPI endpoint POST /orders with unit tests.": "Code Generation",
        }
        for prompt, expected in cases.items():
            self.assertEqual(self.router.route([user(prompt)]).task, expected, prompt)

    def test_short_follow_up_uses_history(self):
        convo = [user(BUG), assistant("The dict is missing the key when the header is absent."), user("fix this")]
        self.assertEqual(self.router.route(convo).task, "Bug Fixing")
        convo = [user("Ingestion is slow and memory grows."), assistant("json.loads dominates the profile."), user("make it faster")]
        self.assertEqual(self.router.route(convo).task, "Performance Optimization")

    def test_off_topic_falls_back(self):
        decision = self.router.route([user(OFFTOPIC)])
        self.assertIsNone(decision.task)
        self.assertTrue(decision.fallback)
        self.assertEqual(decision.candidates, self.router.config.fallbacks)

    def test_parse_decision_tolerates_code_fences(self):
        self.assertEqual(_parse_decision('```json\n{"task": "Bug Fixing", "confidence": 0.9}\n```')["task"], "Bug Fixing")
        with self.assertRaises(ValueError):
            _parse_decision("no json here")

    def test_resolver_requires_tasks(self):
        with self.assertRaises(ValueError):
            HeuristicIntentResolver([])


class CascadeTests(unittest.TestCase):
    def test_outage_moves_to_next_candidate_in_pool(self):
        router, metrics, latency, _, _ = make_router()
        latency.set_outage("deepseek-v4-flash")
        metrics.refresh_now()
        resp = router.complete([user(BUG)])
        self.assertEqual(resp.model, "glm-5.2")
        self.assertFalse(resp.fallback_used)
        self.assertIn(("deepseek-v4-flash", "unavailable"), resp.decision.excluded)

    def test_pool_exhausted_uses_router_fallbacks(self):
        router, metrics, latency, _, _ = make_router()
        for m in ("deepseek-v4-flash", "glm-5.2", "gpt-5.1"):
            latency.set_outage(m)
        metrics.refresh_now()
        resp = router.complete([user(BUG)])
        self.assertEqual(resp.model, "claude-sonnet-4.5")
        self.assertTrue(resp.fallback_used)

    def test_provider_failure_after_snapshot_is_retried_on_next_candidate(self):
        # The snapshot said the model was fine, but the call itself fails: cascade anyway.
        router, *_ = make_router()
        decision = router.route([user(BUG)])
        self.assertEqual(decision.model, "deepseek-v4-flash")
        real_complete = router.provider.complete

        def flaky(model, messages, max_output_tokens=None):
            if model == "deepseek-v4-flash":
                raise RateLimited("deepseek-v4-flash returned 429")
            return real_complete(model, messages, max_output_tokens)

        router.provider.complete = flaky
        resp = router.complete([user(BUG)])
        self.assertEqual(resp.model, "glm-5.2")
        self.assertFalse(resp.attempts[0].ok)
        self.assertIn("429", resp.attempts[0].error)
        self.assertEqual(router.analytics.report()["cascade_retries"], 1)

    def test_everything_down_raises(self):
        router, metrics, latency, _, _ = make_router()
        for m in router.catalog.names():
            latency.set_outage(m)
        metrics.refresh_now()
        with self.assertRaises(NoModelAvailable):
            router.complete([user(BUG)])
        self.assertEqual(router.analytics.report()["failed"], 1)


class AffinityTests(unittest.TestCase):
    def test_second_request_is_pinned_and_skips_routing(self):
        router, *_ = make_router()
        first = router.complete([user(ARCH)], affinity_id="s1")
        self.assertFalse(first.pinned)
        self.assertEqual(first.model, "glm-5.2")
        convo = [user(ARCH), assistant(first.result.content), user(PERF)]
        second = router.complete(convo, affinity_id="s1")
        self.assertTrue(second.pinned)
        self.assertEqual(second.model, "glm-5.2")  # not re-routed to the perf pool
        self.assertIsNone(second.decision.intent)
        self.assertEqual(second.decision.classifier_overhead_ms, 0.0)
        payload = second.to_openai_dict()
        self.assertTrue(payload["pinned"])
        self.assertEqual(payload["model"], "glm-5.2")

    def test_pin_survives_when_naive_routing_would_switch(self):
        router, *_ = make_router()
        router.complete([user(BUG)], affinity_id="s2")
        pinned = router.complete([user(BUG), assistant("ok"), user(PERF)], affinity_id="s2")
        unpinned = router.complete([user(BUG), assistant("ok"), user(PERF)])
        self.assertEqual(pinned.model, "deepseek-v4-flash")
        self.assertEqual(unpinned.model, "claude-sonnet-4.5")

    def test_pinned_model_outage_breaks_pin_and_repins(self):
        router, metrics, latency, _, _ = make_router()
        router.complete([user(BUG)], affinity_id="s3")
        latency.set_outage("deepseek-v4-flash")
        metrics.refresh_now()
        resp = router.complete([user(BUG), assistant("ok"), user("fix this")], affinity_id="s3")
        self.assertFalse(resp.pinned)
        self.assertEqual(resp.model, "glm-5.2")
        self.assertTrue(any("pin broken" in n for n in resp.decision.notes))
        self.assertEqual(router.affinity.get("s3").model, "glm-5.2")

    def test_ttl_expiry_and_release(self):
        now = [1000.0]
        store = AffinityStore(ttl_seconds=10, clock=lambda: now[0])
        store.pin("a", "glm-5.2", "Bug Fixing")
        self.assertIsNotNone(store.get("a"))
        now[0] += 9  # sliding TTL: the read above extended the pin
        self.assertIsNotNone(store.get("a"))
        now[0] += 11
        self.assertIsNone(store.get("a"))
        store.pin("b", "gpt-5.1", None)
        self.assertTrue(store.release("b"))
        self.assertFalse(store.release("b"))
        self.assertIsNone(store.get(None))


class ProviderAndAnalyticsTests(unittest.TestCase):
    def test_prefix_cache_is_per_model(self):
        router, metrics, *_ = make_router()
        provider = router.provider
        convo = [{"role": "system", "content": "tools " * 500}, user(BUG)]
        first = provider.complete("glm-5.2", convo)
        self.assertEqual(first.cached_tokens, 0)
        convo2 = convo + [assistant(first.content), user("fix this")]
        second = provider.complete("glm-5.2", convo2)
        self.assertGreater(second.cached_tokens, 0)
        self.assertLess(second.cached_tokens, second.input_tokens)
        other = provider.complete("gpt-5.1", convo2)
        self.assertEqual(other.cached_tokens, 0)
        self.assertGreater(other.cost_usd, second.cost_usd)

    def test_price_request_arithmetic(self):
        cost = price_request(DEFAULT_CATALOG, "deepseek-v4-flash", 1_000_000, 500_000, 100_000)
        # 500k uncached @0.08 + 500k cached @0.02 + 100k output @0.32
        self.assertAlmostEqual(cost, 0.04 + 0.01 + 0.032)

    def test_analytics_rates(self):
        router, *_ = make_router()
        router.complete([user(BUG)], affinity_id="x")
        router.complete([user(BUG), assistant("a"), user("fix this")], affinity_id="x")
        router.complete([user(OFFTOPIC)])
        report = router.analytics.report()
        self.assertEqual(report["requests"], 3)
        self.assertAlmostEqual(report["model_match_rate"], 2 / 3, places=3)
        self.assertAlmostEqual(report["fallback_rate"], 1 / 3, places=3)
        self.assertAlmostEqual(report["pin_hit_rate"], 1 / 3, places=3)
        self.assertEqual(report["by_task"]["<fallback>"], 1)
        self.assertGreater(report["total_cost_usd"], 0)


if __name__ == "__main__":
    unittest.main()
