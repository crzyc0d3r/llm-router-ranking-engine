# llm-router-ranking-engine

A policy-driven inference router for LLM apps, built to show *when* routing
saves money and when it quietly costs more than not routing at all.

Routing is the obvious answer to a familiar bill: a coding agent that looks
up a docstring and a coding agent that refactors a distributed system both
run on the same hardcoded frontier model, so both are billed at the same
rate. Send the easy work to a cheaper model and the blended price drops
(70 % of traffic at $0.10/M plus 30 % at $3/M is $0.97/M instead of $3).

Inside an agent loop, though, a naive router can cost **more** than using
one model throughout the session, because providers cache the attention
state of repeated prompt prefixes *per model*. Every model switch forces
the new model to re-read the whole conversation at full price. This repo
implements the pieces a production router needs to avoid that trap:

| Piece | What it does |
|---|---|
| **Intent resolution** | Compares the whole conversation (not just "fix this") with plain-English task descriptions and returns a task, or none. |
| **Ranking engine** | Sorts each task's model pool (max three) by a policy — cost, speed, manual order or benchmarked order — using a metrics snapshot refreshed in the background from a pricing feed and a Prometheus-style latency feed. |
| **Fallback cascade** | Skips models that are down or rate-limited, tries the next candidate under the same policy, then the router-level fallback list. |
| **Session pinning** | `X-Model-Affinity` header: route once, then keep every later request of the session on the same model (`"pinned": true`) so the prefix cache keeps hitting. |
| **Analytics** | Model match rate, fallback rate, pin hit rate, cache hit ratio, spend by model, plus hints when task descriptions look too vague. |
| **Router evaluation** | Runs a router definition against a dataset, scores routing accuracy and (offline or LLM-judged) answer quality, and fails CI when a config change degrades either. |

Everything runs offline with the standard library only: a deterministic
mock provider with a per-model prefix cache and simulated telemetry with a
diurnal latency curve. Point the same code at real endpoints with three
environment variables when you want live traffic.

This is an independent, from-scratch lab. The two-phase design (a small
routing model resolving intent against route descriptions, then a ranked
pool) follows the open-source [Plano](https://github.com/katanemo/plano)
proxy and its routing models
([Arch-Router-1.5B](https://huggingface.co/katanemo/Arch-Router-1.5B),
paper [arXiv:2506.16655](https://arxiv.org/abs/2506.16655)); the hosted
Inference Router in DigitalOcean's Model Studio is built on the same proxy.
Nothing here is affiliated with either project.

## How a request is routed

```mermaid
flowchart LR
    C[Client / agent<br/>POST /v1/chat/completions<br/>X-Model-Affinity: sess-42] --> P{Pinned<br/>session?}
    P -- "yes: skip routing" --> CALL
    P -- no --> I[Phase 1 · intent.py<br/>conversation vs. task descriptions]
    I -- "task" --> R[Phase 2 · ranking.py<br/>sort pool by policy]
    I -- "no match" --> FB[fallback list]
    R --> CALL
    FB --> CALL

    subgraph Telemetry["telemetry.py (background thread)"]
        PF[(pricing feed)] --> S[in-memory<br/>metrics snapshot]
        LF[(latency feed<br/>TTFT, outages, 429s)] --> S
    end
    S -. read at request time .-> R

    CALL[engine.py · cascade<br/>try candidates in order] --> PROV[providers.py<br/>mock or OpenAI-compatible]
    PROV -- error / 429 --> CALL
    PROV -- ok --> PIN[affinity.py<br/>pin session → model]
    PIN --> A[analytics.py<br/>match rate · fallback rate<br/>cache hit ratio · spend]
    PIN --> RESP[response + pinned flag<br/>+ routing metadata]
```

**Phase 1 – resolving intent.** A request like "fix this" or "make it
faster" contains almost no signal by itself; the intent lives in the
history. The resolver therefore scores the whole conversation (latest turn
weight 1, each earlier user turn halved, assistant turns count less) against
each task description. Two implementations share one interface:
`HeuristicIntentResolver` (offline IDF-weighted cosine similarity, used by
default) and `LLMIntentResolver` (a small model over any OpenAI-compatible
endpoint that must answer with `{"task": ..., "confidence": ...}` JSON).
Because the classifier runs inside the proxy it is not a second billed
call; the config models its latency as `classifier_overhead_ms` (200 ms).

**Phase 2 – ranking the pool.** Provider latency can vary 2–3× over a day
(the fastest model at 02:00 is often the slowest at 14:00), prices change,
rate limits come and go. So the pool is re-sorted on every decision from a
snapshot that a background thread refreshes from the feeds:

| Policy | Sort key |
|---|---|
| `cost_efficiency` | blended token price (¾ input, ¼ output) from the pricing feed |
| `speed_optimization` | time-to-first-token from the latency feed |
| `manual_ranking` | the order written in the router definition |
| `optimal` | the catalog's benchmarked ordering |

Unavailable or rate-limited models are *excluded with a reason* rather than
ranked last, so "chosen because cheapest" and "chosen because everything
else was down" stay distinguishable in the response metadata.

**Model affinity.** The first request of a session is routed and its model
is pinned to the affinity id (sliding TTL). Later requests with the same
`X-Model-Affinity` skip both phases and come back with `"pinned": true`.
If the pinned model goes down, the pin is broken, the request is re-routed
and the session is re-pinned to whatever answered.

## Quick start

```bash
git clone <this repo> && cd llm-router-ranking-engine
python -m unittest discover -s tests -t .     # 27 tests, < 1 s, no network

python simulate.py                            # the three experiments below
python evaluate.py                            # router evaluation against datasets/router_eval.jsonl

python server.py --router routers/coding-router.json --port 8080 --hour 10 &
python client_demo.py --base-url http://127.0.0.1:8080
curl -s localhost:8080/analyze
```

Requires Python 3.9+. There are no third-party dependencies
(`requirements.txt` is empty on purpose).

### Talking to the server

```bash
curl -s localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Model-Affinity: sess-42' \
  -d '{"messages":[{"role":"user","content":"Design a transactional outbox for PostgreSQL and Kafka with idempotency handling"}]}'
```

The reply is an ordinary chat completion plus two extra fields:

```json
{
  "model": "glm-5.2",
  "choices": [...],
  "usage": {"prompt_tokens": 45, "completion_tokens": 120, "prompt_tokens_details": {"cached_tokens": 0}},
  "pinned": false,
  "routing": {
    "task": "System Architecture & Design",
    "policy": "cost_efficiency",
    "candidates": ["glm-5.2", "gpt-5.1", "claude-opus-5", "claude-sonnet-4.5"],
    "pool_size": 3,
    "excluded": [],
    "fallback": false,
    "intent": {"task": "System Architecture & Design", "confidence": 0.65, "resolver": "heuristic"},
    "attempts": [{"model": "glm-5.2", "ok": true, "error": null}],
    "estimated_cost_usd": 0.000156,
    "classifier_overhead_ms": 200
  }
}
```

Send the same header again and the second reply carries `"pinned": true`
with no intent block: one routing decision was paid for, the cache savings
are kept for the rest of the session.

## Defining a router

A router is a name, a description, a list of tasks and a fallback list
(`routers/coding-router.json`, `routers/general-router.json` are presets):

```json
{
  "name": "coding-router",
  "description": "Routes requests from coding agents ...",
  "tasks": [
    {
      "name": "Bug Fixing",
      "description": "Diagnose and fix a defect in existing code: a failing test, a stack trace ...",
      "keywords": ["bug", "traceback", "exception", "regression"],
      "models": ["deepseek-v4-flash", "glm-5.2", "gpt-5.1"],
      "policy": "cost_efficiency",
      "min_quality": 0.72
    }
  ],
  "fallbacks": ["gpt-5.1", "claude-sonnet-4.5"],
  "affinity_ttl_seconds": 1800,
  "classifier_overhead_ms": 200
}
```

The description text becomes part of the routing prompt, so wording
matters: concrete task names and nouns match better than broad phrases.
Each pool holds at most three models. Fallbacks handle requests that match
no task and requests whose whole pool failed. `keywords` and `min_quality`
are only used by the heuristic resolver and the offline judge.

The model catalog (`router/catalog.py`) lists illustrative prices,
quiet-hour TTFT, a quality score and a benchmark rank per model. **These are
made-up constants chosen to make the trade-offs visible, not vendor
prices.** Replace them, or feed live values through the adapters below.

## Telemetry feeds

`router/telemetry.py` ships simulated feeds and two adapters:

- `PricingFeed` starts from the catalog and accepts runtime price changes
  (`set_price`) — the cost policy re-orders immediately after the next
  refresh. `HttpPricingFeed(url)` reads `{"model": {"input": .., "output": .., "cached_input": ..}}`.
- `LatencyFeed` produces TTFT per model from a per-provider diurnal curve
  (`DiurnalProfile(peak_hour, amplitude)`; amplitude 2.0 means 3× slower at
  the peak) and lets you inject outages and 429s. `PrometheusLatencyFeed(base_url, query)`
  runs an instant query and reads one sample per `model` label.
- `MetricsRefresher` polls both on a timer (`interval_s`) and stores an
  atomic `MetricsSnapshot`; the router only reads memory at request time.
  `SimulatedClock` lets simulations and tests move the hour of day.

## What the simulation shows

`python simulate.py` runs three experiments against the mock provider.

**1. Per-request arithmetic.** 70/30 traffic at $0.10/M and $3/M blends to
$0.97/M. But a general-purpose model used as a *billed* classifier reads the
whole conversation on every call: for a 10k-token context it costs 4× the
cheap answer itself and, at $0.40/M, cuts the savings from 68 % to 54 %; at
$2.03/M it erases them. An in-proxy routing model is not a billed call.

**2. Latency drift.** The speed ranking of the Code Generation pool flips
four times across a simulated UTC day (gpt-5.1 fastest overnight,
qwen3-coder mid-day, glm-5.2 in the evening). A fixed order is wrong for
part of every day.

**3. A 15-turn coding-agent session** with a ~5.4k-token system prompt
resent every turn (mixed bug-fix, code-gen, performance, design and docs
turns, hour 10):

| strategy | cached tokens | switches | cost |
|---|---|---|---|
| single model: claude-opus-5 | 93 % | 0 | $0.1823 |
| single model: gpt-5.1 | 93 % | 0 | $0.0624 |
| single model: glm-5.2 | 93 % | 0 | $0.0120 |
| **naive routing** (every turn routed on its own) | 73 % | 8 | **$0.0381** |
| **pinned routing** (`X-Model-Affinity`) | 93 % | 0 | **$0.0035** |

Naive per-turn routing spends more than never routing at all on glm-5.2:
eight model switches, each a cold prefill of the growing conversation. With
session pinning the same session costs 91 % less than naive routing (92 %
less on input tokens alone). The trade-off is explicit: a pinned session
stays on the model chosen for its first turn, so scope affinity ids to a
task (start a new id when the agent moves on to something else) rather
than to a whole day of work.

## Router evaluation and analytics

`evaluate.py` is the pre-production check for a router definition. Each
dataset row has `messages`, an `expected_task` (or `null` for "should fall
back") and a `difficulty`. The harness reports routing accuracy, fallback
rate, per-model distribution, projected cost per 1k requests next to an
always-one-model baseline, and answer quality:

- `--judge offline` (default) passes a row when the chosen model's catalog
  quality clears the row's difficulty — a capability proxy, not a real
  quality score;
- `--judge llm` sends the actual response and an optional `reference` to an
  LLM judge (`ROUTER_JUDGE_*` variables) that scores completeness and
  correctness 1–5. Meaningful only with `--provider openai`.

Thresholds (`--min-routing-accuracy`, `--max-fallback-rate`,
`--min-capability-pass`) turn it into a CI gate: edit a task description,
run the evaluation, and see whether prompts started falling through to
fallbacks before users do. The shipped dataset passes with 100 % routing
accuracy and a 14 % fallback rate (two deliberately off-topic rows).

`GET /analyze` on the server exposes the same numbers for live traffic. A
fallback rate above 20 % means the task descriptions need to be more
specific; a low cache hit ratio with few pinned requests means clients are
not sending `X-Model-Affinity` on multi-turn sessions.

## Using real models

No key is stored anywhere in this repo; everything is read from the
environment at runtime.

| Variable | Used by |
|---|---|
| `ROUTER_UPSTREAM_BASE_URL`, `ROUTER_UPSTREAM_API_KEY` | `--provider openai` (any OpenAI-compatible endpoint; map catalog names to upstream names via `OpenAICompatibleProvider(model_map=...)`) |
| `ROUTER_CLASSIFIER_BASE_URL`, `ROUTER_CLASSIFIER_API_KEY`, `ROUTER_CLASSIFIER_MODEL` | `--intent llm` (a small routing model; a local Ollama server works) |
| `ROUTER_JUDGE_BASE_URL`, `ROUTER_JUDGE_API_KEY`, `ROUTER_JUDGE_MODEL` | `evaluate.py --judge llm` |

```bash
export ROUTER_UPSTREAM_BASE_URL=https://api.openai.com/v1
export ROUTER_UPSTREAM_API_KEY=...            # placeholder, never commit real keys
python server.py --provider openai --intent llm
```

The real provider reads `usage.prompt_tokens_details.cached_tokens` from
the upstream response, so the cache hit ratio in `/analyze` reflects what
the provider actually served from cache.

## Code map

```
llm-router-ranking-engine/
├── router/
│   ├── __init__.py      public API (InferenceRouter, load_router, Policy, rank_pool, ...)
│   ├── catalog.py       ModelSpec / Catalog: illustrative prices, TTFT, quality, benchmark rank
│   ├── config.py        RouterConfig / TaskConfig: JSON loading + validation (pool ≤ 3, known models)
│   ├── telemetry.py     PricingFeed, LatencyFeed (diurnal curve, outages, 429s), HTTP/Prometheus
│   │                    adapters, MetricsRefresher background thread, Clock / SimulatedClock
│   ├── intent.py        Phase 1: HeuristicIntentResolver (offline) and LLMIntentResolver (JSON decision)
│   ├── ranking.py       Phase 2: Policy enum and rank_pool() with exclusion reasons
│   ├── affinity.py      AffinityStore: X-Model-Affinity pins with sliding TTL
│   ├── providers.py     MockProvider (per-model prefix cache, failures from telemetry) and
│   │                    OpenAICompatibleProvider; price_request() cost arithmetic
│   ├── analytics.py     match / fallback / pin / cache-hit rates, spend by model, hints
│   └── engine.py        InferenceRouter.route() and .complete(): pin check → intent → rank →
│                        cascade → pin → record; RoutedResponse.to_openai_dict()
├── routers/
│   ├── coding-router.json    preset: Bug Fixing, Code Generation, Performance Optimization,
│   │                         System Architecture & Design, Code Explanation & Docs
│   └── general-router.json   preset: Summarization, Extraction, Translation, Classification, Long-Document Q&A
├── datasets/router_eval.jsonl  evaluation rows for the coding router (incl. follow-ups and off-topic)
├── server.py            stdlib HTTP server: /v1/chat/completions, /analyze, /router, /metrics, /healthz
├── client_demo.py       plays a 4-turn agent session with and without X-Model-Affinity
├── evaluate.py          router evaluation harness with CI thresholds and offline / LLM judge
├── simulate.py          blended-rate arithmetic, latency drift, 15-turn agent-loop cost comparison
├── tests/               unittest suite (ranking, config, intent, cascade, affinity, provider cache, analytics)
├── requirements.txt     intentionally empty — standard library only
└── .gitignore
```

How the pieces fit: `server.py` (or your own code) builds an
`InferenceRouter` from a `RouterConfig`, a `MetricsRefresher`, an intent
resolver, a provider and an `AffinityStore`. `route()` returns a
`RoutingDecision` (task, policy, ordered candidates, exclusions, pinned
flag); `complete()` runs the cascade over those candidates, pins the
session, records analytics and returns a `RoutedResponse` that serialises
to the OpenAI response shape. `simulate.py` and `evaluate.py` drive the same
engine programmatically.

## Limitations

- Token counts are a 4-characters-per-token estimate; the mock provider's
  cache has no TTL and no minimum cacheable length (both configurable in
  code) — real providers differ.
- The heuristic resolver is a bag-of-words model. It is good enough to
  route the shipped dataset and to make the mechanics testable, not a
  substitute for a routing model trained on ambiguous follow-ups and topic
  changes.
- Streaming is not implemented; with the real provider TTFT is approximated
  by total request latency.
