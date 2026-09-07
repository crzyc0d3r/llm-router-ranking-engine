"""Shared fixtures for the test-suite (plain unittest, no pytest required)."""

from __future__ import annotations

import os

from router import InferenceRouter, load_router
from router.providers import MockProvider
from router.telemetry import LatencyFeed, MetricsRefresher, PricingFeed, SimulatedClock

ROUTER_PATH = os.path.join(os.path.dirname(__file__), "..", "routers", "coding-router.json")


def make_router(hour: float = 10.0):
    """A router wired to simulated telemetry frozen at ``hour`` and a mock provider."""
    config = load_router(ROUTER_PATH)
    clock = SimulatedClock(hour)
    latency = LatencyFeed()
    pricing = PricingFeed()
    metrics = MetricsRefresher(pricing=pricing, latency=latency, clock=clock)
    provider = MockProvider(metrics=metrics)
    router = InferenceRouter(config, metrics=metrics, provider=provider)
    return router, metrics, latency, pricing, clock


def user(text: str):
    return {"role": "user", "content": text}


def assistant(text: str):
    return {"role": "assistant", "content": text}
