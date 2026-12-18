# LLM routing and model ranking

Route requests by task, model price and provider latency. The simulator compares the savings from cheaper models with the cost of switching away from a warm prompt cache.

[Run the project](#quick-start) · [Code map](#code-map)

Routing is the obvious answer to a familiar bill: a coding agent that looks
up a docstring and a coding agent that refactors a distributed system both
run on the same hardcoded frontier model, so both are billed at the same
rate. Send the easy work to a cheaper model and the blended price drops
(70 % of traffic at USD 0.10/M plus 30 % at USD 3/M is USD 0.97/M instead of USD 3).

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

![LLM routing and model ranking · Architecture and data flow](docs/architecture.svg)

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
python -m unittest discover -s tests -t .     # 61 tests, no network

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

**1. Per-request arithmetic.** 70/30 traffic at USD 0.10/M and USD 3/M blends to
USD 0.97/M. But a general-purpose model used as a *billed* classifier reads the
whole conversation on every call: for a 10k-token context it costs 4× the
cheap answer itself and, at USD 0.40/M, cuts the savings from 68 % to 54 %; at
USD 2.03/M it erases them. An in-proxy routing model is not a billed call.

**2. Latency drift.** The speed ranking of the Code Generation pool flips
four times across a simulated UTC day (gpt-5.1 fastest overnight,
qwen3-coder mid-day, glm-5.2 in the evening). A fixed order is wrong for
part of every day.

**3. A 15-turn coding-agent session** with a ~5.4k-token system prompt
resent every turn (mixed bug-fix, code-gen, performance, design and docs
turns, hour 10):

| strategy | cached tokens | switches | cost |
|---|---|---|---|
| single model: claude-opus-5 | 93 % | 0 | USD 0.1823 |
| single model: gpt-5.1 | 93 % | 0 | USD 0.0624 |
| single model: glm-5.2 | 93 % | 0 | USD 0.0120 |
| **naive routing** (every turn routed on its own) | 73 % | 8 | **USD 0.0381** |
| **pinned routing** (`X-Model-Affinity`) | 93 % | 0 | **USD 0.0035** |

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

## Practical Use Cases

Five deterministic, offline business scenarios live under `use_cases/`, each paired with a declarative router preset under `routers/`. Every scenario exercises the production `router/` engine (and `evaluate.py` for pre-release validation) with standard-library-only telemetry and compares routing policies against concrete operational baselines.

| Use case | Preset | Core modules exercised | Verified outcome (seed 42) |
|---|---|---|---|
| **Omnichannel Customer Support & Escalation Desk** (`use_cases/customer_support_desk.py`) | `routers/support-desk-router.json` | `router.engine`, `router.config`, `router.intent`, `router.ranking`, `router.affinity`, `router.providers`, `router.telemetry`, `router.analytics` | **61.42 %** savings vs naive (**71.69 %** vs frontier, **9.72 %** vs midtier); **59.47 %** prefix-cache savings vs uncached pinned (**26.29 %** cache / **73.71 %** tier lock-in gap split; **8/33** vs **0/33** `min_quality` violations); **0.788** vs **0.419** cache hit; **1** vs **21** switches; **6/6** zero-keyword follow-ups resolved; **1** outage recovered; **0** failed |
| **Global Follow-the-Sun Contact Center SLA Routing** (`use_cases/global_sla_routing.py`) | `routers/global-contact-router.json` | `router.engine`, `router.config`, `router.intent`, `router.ranking`, `router.affinity`, `router.providers`, `router.telemetry`, `router.analytics` | **100.0 %** upstream TTFT SLA compliance (<= 1,100 ms) vs **77.08 %** static manual (**33** breaches avoided), **45.83 %** US-single, **62.5 %** Asia-single; **84.72 %** end-to-end SLA compliance incl. 200 ms classifier overhead vs **53.47 %** static; p95 TTFT **997.5 ms** upstream (**1,197.5 ms** e2e); **9** diurnal switches |
| **FinOps Multi-Department Spend Governance & Price Arbitrage** (`use_cases/finops_spend_governance.py`) | `routers/finops-enterprise-router.json` | `router.engine`, `router.config`, `router.intent`, `router.ranking`, `router.telemetry`, `router.providers`, `router.analytics` | **46.45 %** savings vs stale pricing (**89.87 %** vs frontier); projected **USD 178.73/mo** (within **USD 250.00/mo** budget) vs **USD 333.75/mo** stale; **6** price-shock leader reorders; **100 %** model match rate |
| **Regulated Claims & Compliance High-Availability Failover** (`use_cases/regulated_ops_failover.py`) | `routers/regulated-ops-router.json` | `router.engine`, `router.config`, `router.intent`, `router.ranking`, `router.affinity`, `router.providers`, `router.telemetry`, `router.analytics` | **100.0 %** availability (**30/30**) vs **60.0 %** single-primary baseline (**+40.0** pct pts); **5** mid-flight HTTP 429 cascade retries; **3** router fallback activations; **4** broken pins recovered; **3** expired pins swept on recovery; **100.0 %** audit completeness |
| **Enterprise Router Release Gate & Prompt-Drift Audit** (`use_cases/enterprise_release_gate.py`) | `routers/enterprise-governance-router.json` | `evaluate.py`, `router.engine`, `router.config`, `router.intent`, `router.affinity`, `router.providers`, `router.telemetry`, `router.analytics` | Candidate approved at **100.0 %** routing accuracy, **15.0 %** fallback rate, **100.0 %** capability pass, **70.0 %** savings vs frontier; drifted config blocked at **40.0 %** accuracy, **60.0 %** fallback, **70.0 %** capability pass (**12** misrouted, **2** hints) |

### Scenario details

1. **Omnichannel Customer Support & Escalation Desk** — `use_cases/customer_support_desk.py` with `routers/support-desk-router.json`
   - **Core components:** `load_router`, `InferenceRouter`, `HeuristicIntentResolver`, `rank_pool`, `AffinityStore`, `MockProvider`, `LatencyFeed`, `PricingFeed`, `MetricsRefresher`, `SimulatedClock`, and `Analytics` across five support tasks (*Billing & Refunds*, *Account & Access Recovery*, *Product Troubleshooting*, *Enterprise Escalation & SLA*, *Policy & Compliance Inquiry*) mixing `cost_efficiency`, `speed_optimization`, `optimal`, and `manual_ranking` policies.
   - **Business outcome:** Across 6 multi-turn tickets (33 turns), session pinning (`X-Model-Affinity`) lifts prefix cache hit ratio from **0.419** to **0.788**, cuts model switches from **21** to **1**, and lowers total spend to **USD 0.0991** vs **USD 0.2570** for naive per-turn routing (**61.42 %** savings), **USD 0.3502** for always-frontier `claude-opus-5` (**71.69 %** savings), and **USD 0.1098** for always-midtier `gpt-5.1` (**9.72 %** savings), with **59.47 %** prefix-cache savings vs uncached pinned execution (**USD 0.2446**). The economic decomposition also makes the pinning trade-off explicit: **26.29 %** of the pinned-vs-naive dollar gap comes from incremental prefix-cache reuse while **73.71 %** comes from model-tier lock-in across later turns (**8/33** pinned turns fall below `task.min_quality` vs **0/33** for naive per-turn routing), illustrating why production deployments scope `X-Model-Affinity` per task or phase whenever quality tiers escalate mid-ticket. All **6/6** context-dependent zero-keyword follow-ups (`"please go ahead and process it"`, `"still cannot get in right now"`, `"it is still happening"`, `"please prioritize this right away"`, `"please send that over"`, `"yes, go ahead with that"`) return `task=None` standalone yet resolve via conversation-weighted history, and a live mid-ticket outage on `deepseek-v4-flash` transparently breaks the pin, fails over to `qwen3-coder`, and re-pins subsequent turns with **0** failed tickets.

2. **Global Follow-the-Sun Contact Center SLA Routing** — `use_cases/global_sla_routing.py` with `routers/global-contact-router.json`
   - **Core components:** `load_router`, `InferenceRouter`, `HeuristicIntentResolver`, `Policy.SPEED_OPTIMIZATION`, `rank_pool`, `AffinityStore`, `MockProvider`, `LatencyFeed` diurnal TTFT profiles, `PricingFeed`, `MetricsRefresher`, `SimulatedClock`, and `Analytics` across four live-chat workflows (*Live Sales Qualification*, *Order & Shipping Status*, *Checkout & Payment Help*, *VIP Concierge Advisory*).
   - **Business outcome:** Sweeping 24 UTC hours (144 requests across APAC, EMEA, and Americas hubs against a 1,100.0 ms TTFT SLA), dynamic speed-optimized routing reaches **100.0 %** **upstream model TTFT** SLA compliance (**701.6 ms** mean, **997.5 ms** p95) vs **77.08 %** for static manual ordering (**33** breaches avoided, **894.3 ms** mean, **1,569.6 ms** p95), **45.83 %** for a US-only single model (`gpt-5.1`), and **62.5 %** for an Asia-only single model (`glm-5.2`) across **9** diurnal leader switches. Including the **200 ms** proxy `classifier_overhead_ms` on unpinned routed calls, end-to-end SLA compliance still leads decisively at **84.72 %** (**901.6 ms** mean, **1,197.5 ms** p95) vs **53.47 %** for static manual ordering (+200 ms), **62.5 %** for Asia-single `glm-5.2` (0 ms classifier), and **45.83 %** for US-single `gpt-5.1` (0 ms classifier).

3. **FinOps Multi-Department Spend Governance & Price Arbitrage** — `use_cases/finops_spend_governance.py` with `routers/finops-enterprise-router.json`
   - **Core components:** `load_router`, `InferenceRouter`, `HeuristicIntentResolver`, `Policy.COST_EFFICIENCY`, `rank_pool`, live `PricingFeed` runtime `set_price()` updates, `LatencyFeed`, `MetricsRefresher`, `SimulatedClock`, `MockProvider`, `price_request`, and `Analytics` across four departments (*Marketing Copy & Campaigns*, *RevOps CRM Enrichment*, *Finance Variance Analysis*, *Legal Clause Redlining*).
   - **Business outcome:** Across 48 requests spanning three billing phases (baseline, mid-month vendor price hikes, and late-month promotional repricing), `HeuristicIntentResolver` classifies all 48 department requests at **100 %** model match rate (`1.0`) while live price refreshes trigger **6** leader reorders. Projected monthly spend stays at **USD 178.73/mo** (sample spend **USD 0.0357**, within the **USD 250.00/mo** enterprise budget and every department budget) compared with **USD 333.75/mo** under stale pricing (**46.45 %** savings) and **USD 1,764.00/mo** on an always-frontier model (**89.87 %** savings).

4. **Regulated Claims & Compliance High-Availability Failover** — `use_cases/regulated_ops_failover.py` with `routers/regulated-ops-router.json`
   - **Core components:** `load_router`, `InferenceRouter`, `HeuristicIntentResolver`, `Policy`, `rank_pool` structured exclusion metadata, `AffinityStore`, `BaseProvider`, `MockProvider`, `RateLimited`, `ProviderUnavailable`, `price_request`, `LatencyFeed`, `PricingFeed`, `MetricsRefresher`, `SimulatedClock`, and `Analytics` across four regulated workflows (*Claims Adjudication*, *AML & Sanctions Screening*, *Underwriting Risk Memo*, *Policyholder Notice Intake*).
   - **Business outcome:** Over 30 requests spanning 5 incident stages (steady state, telemetry rate-limit storm, stale-snapshot mid-flight HTTP 429 cascade, full-pool outage with router-level fallback, and recovery), resilient failover sustains **100.0 %** availability (**30/30** served, **USD 0.0536** total cost) vs **60.0 %** (**18/30**) for a single-primary no-failover baseline (**+40.0** percentage points). Every failover decision is logged with **20** exclusion audit events (**13** `rate_limited`, **7** `unavailable`), **5** mid-flight cascade retries, **3** router fallback activations, **4** recovered session pins, and **100.0 %** compliance audit trail completeness; during Stage 5 recovery, `AffinityStore.sweep()` under `SimulatedClock` genuinely evicts **3** expired incident pins (`expired_pins_swept_on_recovery = 3`) after TTL expiry (preserved by `InferenceRouter` keeping empty injected `AffinityStore` instances).

5. **Enterprise Router Release Gate & Prompt-Drift Audit** — `use_cases/enterprise_release_gate.py` with `routers/enterprise-governance-router.json`
   - **Core components:** `evaluate.py` (`evaluate`, `OfflineJudge`), `load_router`, `RouterConfig`, `TaskConfig`, `InferenceRouter`, `HeuristicIntentResolver`, `AffinityStore`, `MockProvider`, `MetricsRefresher`, `SimulatedClock`, and `Analytics` across five internal copilot workflows (*Contract & MSA Review*, *Procurement & Vendor RFP*, *Quarterly Financial Reporting*, *HR Policy & Benefits Q&A*, *IT Service Desk Triage*).
   - **Business outcome:** Against a 20-row governance suite (including multi-turn follow-ups and 3 off-topic guardrails), the crisp candidate preset passes all release gates (**100.0 %** routing accuracy, **15.0 %** fallback rate, **100.0 %** capability pass, **USD 0.9602** vs **USD 3.2012** per 1k requests = **70.0 %** savings vs `claude-opus-5`). A simulated prompt-drift and pool-downgrade regression is blocked by the CI gate (**40.0 %** routing accuracy, **60.0 %** fallback rate, **70.0 %** capability pass, **12** misrouted prompts, and **2** `Analytics` hints).

### Reproducing the use cases

```bash
python -m use_cases                                   # human-readable report for all 5 use cases
python -m use_cases --json                            # machine-readable JSON output
python -m use_cases --only customer_support_desk      # run one slug (or comma-separated list)
python -m use_cases --only enterprise_release_gate --seed 42 --json

# Serve any business preset locally with the OpenAI-compatible HTTP server
python server.py --router routers/support-desk-router.json --port 8080 --hour 10
python server.py --router routers/global-contact-router.json --port 8080 --hour 14
python server.py --router routers/finops-enterprise-router.json --port 8080 --hour 10
python server.py --router routers/regulated-ops-router.json --port 8080 --hour 10
python server.py --router routers/enterprise-governance-router.json --port 8080 --hour 10
```

## Benchmarks

`benchmarks/bench_use_cases.py` measures end-to-end wall-clock execution time, throughput, peak Python heap allocation, deterministic business KPIs, and workload scaling completely offline using the Python standard library.

```bash
python -m benchmarks.bench_use_cases
python -m benchmarks.bench_use_cases --json --runs 15 --seed 42
```

**Methodology & environment:** Measured locally on Windows 11 with Python 3.13.9 (standard library only, no network calls). Each use case runs 1 unmeasured warmup iteration followed by 15 timed iterations (`--runs 15 --seed 42`) using `time.perf_counter()`, plus a clean garbage-collected pass under `tracemalloc` to capture `peak_memory_kb`. Note that `mean_ms`, `ops_per_sec`, and `ms_per_unit` measure the **full multi-baseline comparison scenario** (including declarative preset loading and all 2–4 comparison strategy passes inside each `run()` call) normalized per primary scenario work unit, rather than isolated single-request router latency. Wall-clock timings depend on local CPU and system load; all quality and baseline comparison metrics are deterministic for a fixed seed.

### Use-case latency, memory, and baseline results (`--runs 15 --seed 42`)

| Use case | `mean_ms` | `p50_ms` | `p95_ms` | `ops_per_sec` | `peak_memory_kb` | Deterministic quality / baseline summary |
|---|---:|---:|---:|---:|---:|---|
| `customer_support_desk` | 9.126 | 8.964 | 9.678 | 109.58 | 158.75 | 61.42 % savings vs naive (71.69 % vs frontier, 9.72 % vs midtier); 59.47 % cache savings (26.29 % cache / 73.71 % tier lock-in); 8/33 vs 0/33 min-quality violations; 0 failed |
| `global_sla_routing` | 26.575 | 26.613 | 27.507 | 37.63 | 157.65 | 100.0 % vs 77.08 % upstream SLA (84.72 % vs 53.47 % with 200 ms classifier); p95 TTFT 997.5 ms upstream / 1,197.5 ms e2e; 9 diurnal switches |
| `finops_spend_governance` | 12.685 | 12.649 | 13.340 | 78.83 | 182.91 | 46.45 % savings vs stale (89.87 % vs frontier); USD 178.73/mo vs USD 333.75/mo; 6 price-shock reorders |
| `regulated_ops_failover` | 4.225 | 4.131 | 4.752 | 236.68 | 117.43 | 100.0 % vs 60.0 % availability (+40.0 pts); 5 mid-flight 429 retries; 3 fallbacks; 3 expired pins swept; 100.0 % auditability |
| `enterprise_release_gate` | 3.275 | 3.399 | 3.606 | 305.34 | 73.73 | 100.0 % vs 40.0 % routing accuracy; 70.0 % savings vs frontier; candidate approved, drift blocked (12 misrouted) |

### Workload scaling (5 timed runs + 1 warmup per scale point, `--seed 42`)

| Use case | Parameter | Scale | Work units | `mean_ms` | `p50_ms` | `p95_ms` | `ms_per_unit` | `ops_per_sec` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `customer_support_desk` | `num_tickets` | small (2) | 12 turns | 4.634 | 4.618 | 5.144 | 0.3861 | 215.81 |
| `customer_support_desk` | `num_tickets` | standard (6) | 33 turns | 9.631 | 9.755 | 9.812 | 0.2918 | 103.84 |
| `customer_support_desk` | `num_tickets` | large (12) | 66 turns | 17.750 | 17.613 | 18.235 | 0.2689 | 56.34 |
| `global_sla_routing` | `requests_per_hour` | small (2) | 48 requests | 12.171 | 12.195 | 12.473 | 0.2536 | 82.16 |
| `global_sla_routing` | `requests_per_hour` | standard (6) | 144 requests | 25.741 | 25.622 | 26.902 | 0.1788 | 38.85 |
| `global_sla_routing` | `requests_per_hour` | large (12) | 288 requests | 46.700 | 46.805 | 47.651 | 0.1622 | 21.41 |
| `finops_spend_governance` | `requests_per_phase` | small (8) | 24 requests | 6.538 | 6.546 | 7.094 | 0.2724 | 152.94 |
| `finops_spend_governance` | `requests_per_phase` | standard (16) | 48 requests | 11.565 | 11.761 | 12.170 | 0.2409 | 86.47 |
| `finops_spend_governance` | `requests_per_phase` | large (32) | 96 requests | 22.055 | 22.318 | 22.342 | 0.2297 | 45.34 |
| `regulated_ops_failover` | `requests_per_stage` | small (3) | 15 requests | 2.239 | 2.224 | 2.344 | 0.1493 | 446.61 |
| `regulated_ops_failover` | `requests_per_stage` | standard (6) | 30 requests | 4.002 | 3.909 | 4.374 | 0.1334 | 249.85 |
| `regulated_ops_failover` | `requests_per_stage` | large (12) | 60 requests | 7.031 | 7.011 | 7.398 | 0.1172 | 142.23 |

## Code map

```
llm-router-ranking-engine/
├── docs/
│   └── architecture.svg architecture and request-routing data-flow diagram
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
│   ├── general-router.json   preset: Summarization, Extraction, Translation, Classification, Long-Document Q&A
│   ├── support-desk-router.json          preset: omnichannel customer support & escalation desk (5 tasks)
│   ├── global-contact-router.json        preset: follow-the-sun global contact center SLA routing (4 tasks)
│   ├── finops-enterprise-router.json     preset: multi-department FinOps cost-efficiency governance (4 tasks)
│   ├── regulated-ops-router.json         preset: regulated claims, AML, underwriting & intake failover (4 tasks)
│   └── enterprise-governance-router.json preset: enterprise copilot governance & release-gate suite (5 tasks)
├── use_cases/
│   ├── __init__.py                registry and deterministic runner (USE_CASE_MODULES, list_use_cases, run_all)
│   ├── __main__.py                CLI entrypoint (python -m use_cases [--json] [--seed N] [--only SLUG])
│   ├── customer_support_desk.py   multi-turn ticket affinity, cache economics, terse follow-ups & outage recovery
│   ├── global_sla_routing.py      24-hour diurnal TTFT speed routing and follow-the-sun SLA compliance
│   ├── finops_spend_governance.py live PricingFeed price-shock arbitrage and multi-department spend governance
│   ├── regulated_ops_failover.py  five-stage incident failover, mid-flight 429 cascades, and audit trails
│   └── enterprise_release_gate.py pre-release CI gate comparing crisp vs. drifted enterprise router configs
├── benchmarks/
│   ├── __init__.py                benchmark package initializer
│   └── bench_use_cases.py         offline wall-clock, peak memory (tracemalloc), scaling & KPI harness
├── datasets/router_eval.jsonl  evaluation rows for the coding router (incl. follow-ups and off-topic)
├── server.py            stdlib HTTP server: /v1/chat/completions, /analyze, /router, /metrics, /healthz
├── client_demo.py       plays a 4-turn agent session with and without X-Model-Affinity
├── evaluate.py          router evaluation harness with CI thresholds and offline / LLM judge
├── simulate.py          blended-rate arithmetic, latency drift, 15-turn agent-loop cost comparison
├── tests/               unittest suite (ranking, config, intent, cascade, affinity, provider cache, analytics)
│   ├── helpers.py       shared router and simulated-telemetry test fixtures
│   ├── test_engine.py   intent, cascade, affinity, provider cache, and analytics tests
│   ├── test_ranking.py  ranking policies, exclusions, and config validation tests
│   └── test_use_cases.py regression suite for all 5 use cases, presets, CLI, and benchmark harness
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
