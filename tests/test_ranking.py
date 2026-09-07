import unittest

from router import DEFAULT_CATALOG, Policy, rank_pool
from router.config import RouterConfig, TaskConfig
from router.telemetry import LatencyFeed, MetricsRefresher, PricingFeed, SimulatedClock

POOL = ["glm-5.2", "qwen3-coder", "gpt-5.1"]


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.clock = SimulatedClock(10)
        self.latency = LatencyFeed()
        self.pricing = PricingFeed()
        self.metrics = MetricsRefresher(pricing=self.pricing, latency=self.latency, clock=self.clock)

    def test_cost_policy_orders_by_blended_price(self):
        snap = self.metrics.refresh_now()
        result = rank_pool(POOL, Policy.COST_EFFICIENCY, snap)
        prices = [c.blended_price for c in result.candidates]
        self.assertEqual(prices, sorted(prices))
        self.assertEqual(result.best.model, "glm-5.2")

    def test_speed_policy_orders_by_ttft_and_flips_through_the_day(self):
        self.clock.set_hour(2)
        night = rank_pool(POOL, Policy.SPEED_OPTIMIZATION, self.metrics.refresh_now()).ordered_models()
        self.clock.set_hour(14)
        afternoon = rank_pool(POOL, Policy.SPEED_OPTIMIZATION, self.metrics.refresh_now()).ordered_models()
        self.assertNotEqual(night, afternoon)
        for snap_hour in (2, 14):
            self.clock.set_hour(snap_hour)
            res = rank_pool(POOL, Policy.SPEED_OPTIMIZATION, self.metrics.refresh_now())
            ttfts = [c.ttft_ms for c in res.candidates]
            self.assertEqual(ttfts, sorted(ttfts))

    def test_manual_policy_keeps_configured_order(self):
        snap = self.metrics.refresh_now()
        result = rank_pool(POOL, Policy.MANUAL_RANKING, snap)
        self.assertEqual(result.ordered_models(), POOL)

    def test_optimal_policy_uses_benchmark_rank(self):
        snap = self.metrics.refresh_now()
        result = rank_pool(POOL, Policy.OPTIMAL, snap)
        ranks = [DEFAULT_CATALOG.get(m).benchmark_rank for m in result.ordered_models()]
        self.assertEqual(ranks, sorted(ranks))
        self.assertEqual(result.best.model, "gpt-5.1")

    def test_unavailable_and_rate_limited_models_are_excluded_with_reason(self):
        self.latency.set_outage("glm-5.2")
        self.latency.set_rate_limited("qwen3-coder")
        snap = self.metrics.refresh_now()
        result = rank_pool(POOL, Policy.COST_EFFICIENCY, snap)
        self.assertEqual(result.ordered_models(), ["gpt-5.1"])
        self.assertIn(("glm-5.2", "unavailable"), result.excluded)
        self.assertIn(("qwen3-coder", "rate_limited"), result.excluded)

    def test_price_change_reorders_cost_policy(self):
        self.pricing.set_price("glm-5.2", input_price=2.0, output_price=8.0)
        snap = self.metrics.refresh_now()
        result = rank_pool(POOL, Policy.COST_EFFICIENCY, snap)
        self.assertEqual(result.best.model, "qwen3-coder")

    def test_refresher_background_thread_updates_snapshot(self):
        refresher = MetricsRefresher(clock=self.clock, interval_s=0.05)
        refresher.start()
        try:
            import time

            time.sleep(0.3)
        finally:
            refresher.stop()
        self.assertGreaterEqual(refresher.refresh_count, 3)


class ConfigTests(unittest.TestCase):
    def test_pool_size_limit(self):
        task = TaskConfig("t", "desc", ["glm-5.2", "qwen3-coder", "gpt-5.1", "claude-opus-5"])
        with self.assertRaises(ValueError):
            task.validate(DEFAULT_CATALOG)

    def test_unknown_model_rejected(self):
        task = TaskConfig("t", "desc", ["no-such-model"])
        with self.assertRaises(ValueError):
            task.validate(DEFAULT_CATALOG)

    def test_duplicate_task_names_rejected(self):
        cfg = RouterConfig(
            name="r",
            description="d",
            tasks=[TaskConfig("t", "desc", ["glm-5.2"]), TaskConfig("t", "desc2", ["gpt-5.1"])],
            fallbacks=["gpt-5.1"],
        )
        with self.assertRaises(ValueError):
            cfg.validate(DEFAULT_CATALOG)

    def test_fallbacks_required(self):
        cfg = RouterConfig(name="r", description="d", tasks=[TaskConfig("t", "desc", ["glm-5.2"])], fallbacks=[])
        with self.assertRaises(ValueError):
            cfg.validate(DEFAULT_CATALOG)


if __name__ == "__main__":
    unittest.main()
