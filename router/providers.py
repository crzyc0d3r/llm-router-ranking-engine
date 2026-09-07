"""Upstream model calls.

:class:`MockProvider` is deterministic and needs no network. It models the
two things that matter for routing economics:

* **availability** – it raises :class:`ProviderUnavailable` / :class:`RateLimited`
  according to the latency feed, which is what drives the fallback cascade;
* **prefix caching** – it remembers, *per model*, every message prefix it has
  processed. A request whose leading messages were already seen by the same
  model is billed at the cached-input price for those tokens. A different
  model has never seen them, so it pays full price. This is exactly why
  switching models mid-session is expensive.

:class:`OpenAICompatibleProvider` talks to any real ``/v1/chat/completions``
endpoint and reads the cached-token count from the usage block.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set

from .catalog import Catalog, DEFAULT_CATALOG, estimate_tokens
from .telemetry import MetricsRefresher

Message = Dict[str, str]

MESSAGE_OVERHEAD_TOKENS = 4  # role markers / separators per message


class ProviderError(Exception):
    """Base class for upstream failures the cascade can recover from."""


class ProviderUnavailable(ProviderError):
    pass


class RateLimited(ProviderError):
    pass


@dataclass
class CompletionResult:
    model: str
    content: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    ttft_ms: float
    cost_usd: float

    @property
    def uncached_tokens(self) -> int:
        return self.input_tokens - self.cached_tokens

    def to_dict(self) -> Dict:
        return {
            "model": self.model,
            "input_tokens": self.input_tokens,
            "cached_tokens": self.cached_tokens,
            "output_tokens": self.output_tokens,
            "ttft_ms": round(self.ttft_ms, 1),
            "cost_usd": round(self.cost_usd, 6),
        }


def message_tokens(messages: Sequence[Message]) -> List[int]:
    return [estimate_tokens(m.get("content", "")) + MESSAGE_OVERHEAD_TOKENS for m in messages]


def prefix_digests(messages: Sequence[Message]) -> List[str]:
    """Digest of every message prefix ``messages[:k]`` for k = 1..n."""
    h = hashlib.sha1()
    out = []
    for m in messages:
        h.update(m.get("role", "").encode("utf-8"))
        h.update(b"\x00")
        h.update((m.get("content") or "").encode("utf-8"))
        h.update(b"\x01")
        out.append(h.hexdigest())
    return out


def price_request(
    catalog: Catalog,
    model: str,
    input_tokens: int,
    cached_tokens: int,
    output_tokens: int,
    prices: Optional[Dict] = None,
) -> float:
    spec = catalog.get(model)
    p = prices.get(model) if prices else None
    in_price = p.input_price if p else spec.input_price
    cached_price = p.cached_input_price if p else spec.cached_input_price
    out_price = p.output_price if p else spec.output_price
    uncached = max(input_tokens - cached_tokens, 0)
    return (uncached * in_price + cached_tokens * cached_price + output_tokens * out_price) / 1_000_000.0


class BaseProvider:
    def complete(self, model: str, messages: Sequence[Message], max_output_tokens: Optional[int] = None) -> CompletionResult:  # pragma: no cover
        raise NotImplementedError


class MockProvider(BaseProvider):
    """Deterministic provider with a per-model prefix cache."""

    def __init__(
        self,
        catalog: Catalog = DEFAULT_CATALOG,
        metrics: Optional[MetricsRefresher] = None,
        output_tokens: int = 120,
        min_cacheable_tokens: int = 0,
    ):
        self.catalog = catalog
        self.metrics = metrics
        self.output_tokens = output_tokens
        self.min_cacheable_tokens = min_cacheable_tokens
        self._cache: Dict[str, Set[str]] = {}
        self._lock = threading.Lock()
        self.calls = 0

    def reset_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def cached_prefix_tokens(self, model: str, messages: Sequence[Message]) -> int:
        """How many leading tokens of ``messages`` this model has cached."""
        digests = prefix_digests(messages)
        tokens = message_tokens(messages)
        with self._lock:
            seen = self._cache.get(model, set())
            best = 0
            running = 0
            for k, d in enumerate(digests):
                running += tokens[k]
                if d in seen:
                    best = running
        return best if best >= self.min_cacheable_tokens else 0

    def complete(self, model: str, messages: Sequence[Message], max_output_tokens: Optional[int] = None) -> CompletionResult:
        spec = self.catalog.get(model)
        snap = self.metrics.get() if self.metrics else None
        lat = snap.latency.get(model) if snap else None
        if lat is not None and not lat.available:
            raise ProviderUnavailable(f"{model} is down")
        if lat is not None and lat.rate_limited:
            raise RateLimited(f"{model} returned 429")

        tokens = message_tokens(messages)
        input_tokens = sum(tokens)
        cached = self.cached_prefix_tokens(model, messages)
        output_tokens = max_output_tokens or self.output_tokens

        last_user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
        content = f"[{model}] response to: {last_user.strip()[:60]}"
        reply = {"role": "assistant", "content": content}

        with self._lock:
            seen = self._cache.setdefault(model, set())
            seen.update(prefix_digests(list(messages) + [reply]))
            self.calls += 1

        cost = price_request(self.catalog, model, input_tokens, cached, output_tokens, snap.prices if snap else None)
        return CompletionResult(
            model=model,
            content=content,
            input_tokens=input_tokens,
            cached_tokens=cached,
            output_tokens=output_tokens,
            ttft_ms=lat.ttft_ms if lat else spec.base_ttft_ms,
            cost_usd=cost,
        )


class OpenAICompatibleProvider(BaseProvider):
    """Calls a real OpenAI-compatible endpoint.

    * ``ROUTER_UPSTREAM_BASE_URL`` – e.g. ``https://api.openai.com/v1`` or a
      gateway that fronts several providers; default OpenAI.
    * ``ROUTER_UPSTREAM_API_KEY``  – bearer token. Never hard-code it.
    * ``model_map`` – optional catalog-name -> upstream-name translation.

    TTFT is approximated by total request latency because the call is not
    streamed; wire a streaming client if you need the real first-byte time.
    """

    def __init__(
        self,
        catalog: Catalog = DEFAULT_CATALOG,
        base_url: Optional[str] = None,
        api_key_env: str = "ROUTER_UPSTREAM_API_KEY",
        model_map: Optional[Dict[str, str]] = None,
        timeout: float = 60.0,
        metrics: Optional[MetricsRefresher] = None,
    ):
        self.catalog = catalog
        self.base_url = (base_url or os.environ.get("ROUTER_UPSTREAM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = os.environ.get(api_key_env, "")
        self.model_map = model_map or {}
        self.timeout = timeout
        self.metrics = metrics

    def complete(self, model: str, messages: Sequence[Message], max_output_tokens: Optional[int] = None) -> CompletionResult:
        body: Dict = {"model": self.model_map.get(model, model), "messages": list(messages)}
        if max_output_tokens:
            body["max_tokens"] = max_output_tokens
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                raise RateLimited(f"{model}: HTTP 429") from exc
            raise ProviderUnavailable(f"{model}: HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise ProviderUnavailable(f"{model}: {exc}") from exc
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        usage = payload.get("usage", {}) or {}
        input_tokens = int(usage.get("prompt_tokens", sum(message_tokens(messages))))
        output_tokens = int(usage.get("completion_tokens", 0))
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        content = payload["choices"][0]["message"].get("content", "") if payload.get("choices") else ""
        snap = self.metrics.get() if self.metrics else None
        cost = price_request(self.catalog, model, input_tokens, cached, output_tokens, snap.prices if snap else None)
        return CompletionResult(
            model=model,
            content=content,
            input_tokens=input_tokens,
            cached_tokens=cached,
            output_tokens=output_tokens,
            ttft_ms=elapsed_ms,
            cost_usd=cost,
        )
