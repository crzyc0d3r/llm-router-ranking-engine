"""Metric feeds and the background refresher.

Two facts drive the ranking engine and both drift over time:

* **Price** – what each model bills per token. Comes from a pricing API.
* **Latency** – time-to-first-token per model. Comes from Prometheus.

Provider latency can vary by 2-3x over the course of a day: the fastest
model at 2 a.m. may be the slowest at 2 p.m. Rate limits and outages change
availability minute to minute. So the router must not bake a ranking into
its config; it reads a fresh snapshot.

Reading the feeds on every request would add latency, so a background
refresher polls the feeds every few seconds and stores the result in
memory. The router only reads the in-memory snapshot at request time.

This module ships *simulated* feeds (deterministic, no network) plus thin
HTTP adapters for a real pricing endpoint and a real Prometheus server.
"""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.request
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, Optional

from .catalog import Catalog, DEFAULT_CATALOG


@dataclass(frozen=True)
class PriceSample:
    model: str
    input_price: float
    output_price: float
    cached_input_price: float


@dataclass(frozen=True)
class LatencySample:
    model: str
    ttft_ms: float
    available: bool = True
    rate_limited: bool = False

    @property
    def usable(self) -> bool:
        return self.available and not self.rate_limited


@dataclass(frozen=True)
class MetricsSnapshot:
    prices: Dict[str, PriceSample]
    latency: Dict[str, LatencySample]
    hour_of_day: float
    taken_at: float

    def price(self, model: str) -> Optional[PriceSample]:
        return self.prices.get(model)

    def ttft(self, model: str) -> Optional[float]:
        s = self.latency.get(model)
        return s.ttft_ms if s else None


# --------------------------------------------------------------------------- #
# Clocks
# --------------------------------------------------------------------------- #


class Clock:
    """Wall clock (UTC). ``hour_of_day`` is fractional, e.g. 14.5 == 14:30."""

    def hour_of_day(self) -> float:
        now = datetime.now(timezone.utc)
        return now.hour + now.minute / 60.0 + now.second / 3600.0

    def now(self) -> float:
        return time.time()


class SimulatedClock(Clock):
    """A clock whose hour can be set explicitly - used by simulations and tests."""

    def __init__(self, hour_of_day: float = 12.0):
        self._hour = float(hour_of_day) % 24.0
        self._now = 0.0

    def hour_of_day(self) -> float:
        return self._hour

    def set_hour(self, hour_of_day: float) -> None:
        self._hour = float(hour_of_day) % 24.0

    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


# --------------------------------------------------------------------------- #
# Simulated feeds
# --------------------------------------------------------------------------- #


class PricingFeed:
    """Simulated pricing API. Starts from the catalog; prices can be changed at runtime."""

    def __init__(self, catalog: Catalog = DEFAULT_CATALOG):
        self._catalog = catalog
        self._overrides: Dict[str, Dict[str, float]] = {}
        self._lock = threading.Lock()

    def set_price(
        self,
        model: str,
        input_price: Optional[float] = None,
        output_price: Optional[float] = None,
        cached_input_price: Optional[float] = None,
    ) -> None:
        """Simulate a provider changing its price list."""
        self._catalog.get(model)  # validate
        with self._lock:
            entry = self._overrides.setdefault(model, {})
            if input_price is not None:
                entry["input_price"] = input_price
            if output_price is not None:
                entry["output_price"] = output_price
            if cached_input_price is not None:
                entry["cached_input_price"] = cached_input_price

    def fetch(self) -> Dict[str, PriceSample]:
        with self._lock:
            overrides = {k: dict(v) for k, v in self._overrides.items()}
        out: Dict[str, PriceSample] = {}
        for spec in self._catalog.all():
            o = overrides.get(spec.name, {})
            out[spec.name] = PriceSample(
                model=spec.name,
                input_price=o.get("input_price", spec.input_price),
                output_price=o.get("output_price", spec.output_price),
                cached_input_price=o.get("cached_input_price", spec.cached_input_price),
            )
        return out


@dataclass(frozen=True)
class DiurnalProfile:
    """How a provider's latency swings over a UTC day.

    ``peak_hour`` is when it is slowest; at the peak the TTFT multiplier is
    ``1 + amplitude`` (amplitude 2.0 == 3x slower than the quiet trough).
    """

    peak_hour: float
    amplitude: float

    def multiplier(self, hour_of_day: float) -> float:
        phase = 2.0 * math.pi * (hour_of_day - self.peak_hour) / 24.0
        return 1.0 + self.amplitude * (1.0 + math.cos(phase)) / 2.0


DEFAULT_PROFILES: Dict[str, DiurnalProfile] = {
    # US-centric providers are busiest in the US afternoon (UTC), Asia-centric
    # ones during the Asian workday. Illustrative, like everything else here.
    "anthropic": DiurnalProfile(peak_hour=15.0, amplitude=2.0),
    "openai": DiurnalProfile(peak_hour=16.0, amplitude=1.5),
    "deepseek": DiurnalProfile(peak_hour=3.0, amplitude=2.0),
    "zai": DiurnalProfile(peak_hour=5.0, amplitude=1.8),
    "alibaba": DiurnalProfile(peak_hour=4.0, amplitude=1.5),
}


def _jitter(model: str, hour_of_day: float, spread: float = 0.05) -> float:
    """Deterministic +/- ``spread`` noise keyed on (model, 10-minute bucket)."""
    bucket = int(hour_of_day * 6)
    h = zlib.crc32(f"{model}:{bucket}".encode("utf-8")) / 0xFFFFFFFF
    return 1.0 + spread * (2.0 * h - 1.0)


class LatencyFeed:
    """Simulated Prometheus: TTFT per model following a diurnal curve.

    Outages and rate limits can be injected to exercise the fallback path.
    """

    def __init__(
        self,
        catalog: Catalog = DEFAULT_CATALOG,
        profiles: Optional[Dict[str, DiurnalProfile]] = None,
    ):
        self._catalog = catalog
        self._profiles = dict(profiles or DEFAULT_PROFILES)
        self._down: set = set()
        self._rate_limited: set = set()
        self._lock = threading.Lock()

    def set_outage(self, model: str, down: bool = True) -> None:
        self._catalog.get(model)
        with self._lock:
            (self._down.add if down else self._down.discard)(model)

    def set_rate_limited(self, model: str, limited: bool = True) -> None:
        self._catalog.get(model)
        with self._lock:
            (self._rate_limited.add if limited else self._rate_limited.discard)(model)

    def fetch(self, hour_of_day: float) -> Dict[str, LatencySample]:
        with self._lock:
            down, limited = set(self._down), set(self._rate_limited)
        out: Dict[str, LatencySample] = {}
        for spec in self._catalog.all():
            profile = self._profiles.get(spec.provider, DiurnalProfile(12.0, 1.0))
            ttft = spec.base_ttft_ms * profile.multiplier(hour_of_day) * _jitter(spec.name, hour_of_day)
            out[spec.name] = LatencySample(
                model=spec.name,
                ttft_ms=round(ttft, 1),
                available=spec.name not in down,
                rate_limited=spec.name in limited,
            )
        return out


# --------------------------------------------------------------------------- #
# Real-world adapters (optional; only used if you point them at real services)
# --------------------------------------------------------------------------- #


class HttpPricingFeed(PricingFeed):
    """Pricing API adapter. Expects ``GET <url>`` to return JSON of the form
    ``{"<model>": {"input": 0.08, "output": 0.32, "cached_input": 0.02}, ...}``
    (USD per 1M tokens). Models missing from the payload keep catalog prices.
    """

    def __init__(self, url: str, catalog: Catalog = DEFAULT_CATALOG, timeout: float = 5.0):
        super().__init__(catalog)
        self.url = url
        self.timeout = timeout

    def fetch(self) -> Dict[str, PriceSample]:
        base = super().fetch()
        try:
            with urllib.request.urlopen(self.url, timeout=self.timeout) as resp:  # noqa: S310
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception:  # network problems fall back to the last known prices
            return base
        for model, entry in payload.items():
            if model in base:
                b = base[model]
                base[model] = PriceSample(
                    model=model,
                    input_price=float(entry.get("input", b.input_price)),
                    output_price=float(entry.get("output", b.output_price)),
                    cached_input_price=float(entry.get("cached_input", b.cached_input_price)),
                )
        return base


class PrometheusLatencyFeed(LatencyFeed):
    """Prometheus adapter. Runs an instant query such as
    ``histogram_quantile(0.5, sum(rate(llm_ttft_seconds_bucket[5m])) by (le, model))``
    and reads one sample per ``model`` label (seconds -> milliseconds).
    Models without a sample keep the simulated curve.
    """

    def __init__(
        self,
        base_url: str,
        query: str,
        catalog: Catalog = DEFAULT_CATALOG,
        model_label: str = "model",
        timeout: float = 5.0,
    ):
        super().__init__(catalog)
        self.base_url = base_url.rstrip("/")
        self.query = query
        self.model_label = model_label
        self.timeout = timeout

    def fetch(self, hour_of_day: float) -> Dict[str, LatencySample]:
        base = super().fetch(hour_of_day)
        url = f"{self.base_url}/api/v1/query?query={urllib.request.quote(self.query)}"
        try:
            with urllib.request.urlopen(url, timeout=self.timeout) as resp:  # noqa: S310
                payload = json.loads(resp.read().decode("utf-8"))
            results = payload.get("data", {}).get("result", [])
        except Exception:
            return base
        for item in results:
            model = item.get("metric", {}).get(self.model_label)
            if model in base and item.get("value"):
                seconds = float(item["value"][1])
                prev = base[model]
                base[model] = LatencySample(
                    model=model,
                    ttft_ms=round(seconds * 1000.0, 1),
                    available=prev.available,
                    rate_limited=prev.rate_limited,
                )
        return base


# --------------------------------------------------------------------------- #
# Background refresher
# --------------------------------------------------------------------------- #


class MetricsRefresher:
    """Polls the feeds on a timer and keeps the latest snapshot in memory.

    ``get()`` never touches the network: it returns whatever the last refresh
    produced. Call ``refresh_now()`` to force an update (simulations do this
    after moving the clock).
    """

    def __init__(
        self,
        pricing: Optional[PricingFeed] = None,
        latency: Optional[LatencyFeed] = None,
        clock: Optional[Clock] = None,
        interval_s: float = 15.0,
        catalog: Catalog = DEFAULT_CATALOG,
    ):
        self.pricing = pricing or PricingFeed(catalog)
        self.latency = latency or LatencyFeed(catalog)
        self.clock = clock or Clock()
        self.interval_s = interval_s
        self._snapshot: Optional[MetricsSnapshot] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.refresh_count = 0

    def refresh_now(self) -> MetricsSnapshot:
        hour = self.clock.hour_of_day()
        snap = MetricsSnapshot(
            prices=self.pricing.fetch(),
            latency=self.latency.fetch(hour),
            hour_of_day=hour,
            taken_at=self.clock.now(),
        )
        with self._lock:
            self._snapshot = snap
            self.refresh_count += 1
        return snap

    def get(self) -> MetricsSnapshot:
        with self._lock:
            snap = self._snapshot
        if snap is None:
            snap = self.refresh_now()
        return snap

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self.refresh_now()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="metrics-refresher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.interval_s + 1)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.refresh_now()
            except Exception:
                # Keep serving the previous snapshot if a feed hiccups.
                continue
