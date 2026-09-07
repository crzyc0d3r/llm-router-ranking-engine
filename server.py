"""OpenAI-compatible HTTP front end for the router.

    python server.py --router routers/coding-router.json --port 8080

Endpoints
---------
POST /v1/chat/completions   OpenAI chat format. Optional ``X-Model-Affinity``
                            header pins the session. The response is a normal
                            chat completion plus ``"pinned"`` and ``"routing"``.
GET  /analyze               Match rate, fallback rate, pin hit rate, cache hit
                            ratio, spend by model, hints.
GET  /router                The active router definition.
GET  /metrics               The in-memory telemetry snapshot the ranker is using.
GET  /healthz               Liveness.

Providers
---------
``--provider mock`` (default) answers locally with deterministic text and a
simulated prefix cache, so the whole thing runs with no API key.
``--provider openai`` forwards to any OpenAI-compatible endpoint configured
through ``ROUTER_UPSTREAM_BASE_URL`` / ``ROUTER_UPSTREAM_API_KEY``.
``--intent llm`` swaps the heuristic classifier for a small routing model
configured through ``ROUTER_CLASSIFIER_*`` environment variables.

Only the standard library is used.
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from router import InferenceRouter, NoModelAvailable, load_router
from router.intent import HeuristicIntentResolver, LLMIntentResolver
from router.providers import MockProvider, OpenAICompatibleProvider
from router.telemetry import Clock, MetricsRefresher, SimulatedClock


def build_router(
    router_path: str,
    provider: str = "mock",
    intent: str = "heuristic",
    hour: Optional[float] = None,
    refresh_interval: float = 15.0,
) -> InferenceRouter:
    config = load_router(router_path)
    clock = SimulatedClock(hour) if hour is not None else Clock()
    metrics = MetricsRefresher(clock=clock, interval_s=refresh_interval)
    metrics.start()
    if provider == "mock":
        upstream = MockProvider(metrics=metrics)
    elif provider == "openai":
        upstream = OpenAICompatibleProvider(metrics=metrics)
    else:
        raise SystemExit(f"unknown provider {provider!r}")
    if intent == "heuristic":
        resolver = HeuristicIntentResolver(config.tasks)
    elif intent == "llm":
        resolver = LLMIntentResolver(config.tasks)
    else:
        raise SystemExit(f"unknown intent resolver {intent!r}")
    return InferenceRouter(config, metrics=metrics, intent_resolver=resolver, provider=upstream)


def make_handler(router: InferenceRouter):
    class Handler(BaseHTTPRequestHandler):
        server_version = "llm-router-ranking-engine/0.1"

        # -- helpers -------------------------------------------------------
        def _send(self, status: int, payload: dict, extra_headers: Optional[dict] = None) -> None:
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            return json.loads(raw.decode("utf-8") or "{}")

        def log_message(self, fmt, *args):  # quieter default logging
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

        # -- routes --------------------------------------------------------
        def do_GET(self):  # noqa: N802
            if self.path == "/healthz":
                self._send(200, {"ok": True})
            elif self.path == "/analyze":
                self._send(200, router.analytics.report())
            elif self.path == "/router":
                self._send(200, router.config.to_dict())
            elif self.path == "/metrics":
                snap = router.metrics.get()
                self._send(
                    200,
                    {
                        "hour_of_day": round(snap.hour_of_day, 2),
                        "refreshes": router.metrics.refresh_count,
                        "prices": {k: v.__dict__ for k, v in snap.prices.items()},
                        "latency": {k: v.__dict__ for k, v in snap.latency.items()},
                    },
                )
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send(404, {"error": "not found"})
                return
            try:
                body = self._read_json()
            except ValueError as exc:
                self._send(400, {"error": f"invalid JSON: {exc}"})
                return
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send(400, {"error": "'messages' must be a non-empty list"})
                return
            affinity_id = self.headers.get("X-Model-Affinity") or None
            try:
                response = router.complete(messages, affinity_id=affinity_id, max_output_tokens=body.get("max_tokens"))
            except NoModelAvailable as exc:
                self._send(503, {"error": str(exc)})
                return
            headers = {"X-Routed-Model": response.model, "X-Routed-Task": response.decision.task or ""}
            if affinity_id:
                headers["X-Model-Affinity"] = affinity_id
            self._send(200, response.to_openai_dict(), headers)

    return Handler


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--router", default="routers/coding-router.json", help="router definition (JSON)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--provider", choices=["mock", "openai"], default="mock")
    parser.add_argument("--intent", choices=["heuristic", "llm"], default="heuristic")
    parser.add_argument("--hour", type=float, default=None, help="freeze the simulated hour of day (mock telemetry)")
    parser.add_argument("--refresh-interval", type=float, default=15.0, help="seconds between telemetry refreshes")
    args = parser.parse_args(argv)

    router = build_router(args.router, args.provider, args.intent, args.hour, args.refresh_interval)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(router))
    print(
        f"router {router.config.name!r} listening on http://{args.host}:{args.port} "
        f"(provider={args.provider}, intent={args.intent}, tasks={len(router.config.tasks)})"
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        router.metrics.stop()
        httpd.server_close()


if __name__ == "__main__":
    main()
