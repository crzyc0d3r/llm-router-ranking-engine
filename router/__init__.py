"""Policy-ranked inference router.

The package is split by responsibility:

- ``catalog``   – the model catalog (illustrative prices, latency, benchmark rank)
- ``config``    – declarative router definitions (tasks, model pools, policies, fallbacks)
- ``telemetry`` – simulated pricing API + Prometheus-style latency feed and the
                  background refresher that keeps an in-memory metrics snapshot
- ``intent``    – phase 1 of a routing decision: resolve the conversation to a task
- ``ranking``   – phase 2: order a task's model pool according to a policy
- ``affinity``  – session pinning (``X-Model-Affinity``)
- ``providers`` – the upstream model calls (deterministic mock or OpenAI-compatible)
- ``analytics`` – model match rate, fallback rate, cache hit ratio, spend
- ``engine``    – ties everything together: route, cascade through fallbacks, pin
"""

from .engine import InferenceRouter, RoutedResponse, RoutingDecision, NoModelAvailable
from .config import RouterConfig, TaskConfig, load_router
from .ranking import Policy, rank_pool
from .catalog import Catalog, ModelSpec, DEFAULT_CATALOG

__all__ = [
    "InferenceRouter",
    "RoutedResponse",
    "RoutingDecision",
    "NoModelAvailable",
    "RouterConfig",
    "TaskConfig",
    "load_router",
    "Policy",
    "rank_pool",
    "Catalog",
    "ModelSpec",
    "DEFAULT_CATALOG",
]
