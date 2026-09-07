"""Declarative router definitions.

A router is a name, a description, a list of *tasks* and a *fallback list*.
Each task pairs a plain-English routing description with the pool of models
allowed to handle it (at most three) and the policy used to rank that pool.

Example (``routers/coding-router.json``)::

    {
      "name": "coding-router",
      "description": "Routes requests from a coding agent ...",
      "tasks": [
        {
          "name": "Bug Fixing",
          "description": "Diagnose and fix a failing test, traceback, ...",
          "keywords": ["bug", "traceback", "failing"],
          "models": ["deepseek-v4-flash", "glm-5.2", "gpt-5.1"],
          "policy": "cost_efficiency"
        }
      ],
      "fallbacks": ["gpt-5.1", "claude-sonnet-4.5"],
      "affinity_ttl_seconds": 1800
    }

The description text matters: it becomes part of the routing prompt, so
vague wording produces vague matches. Concrete task names and nouns work
better than broad descriptions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

from .catalog import Catalog, DEFAULT_CATALOG
from .ranking import Policy

MAX_POOL_SIZE = 3


@dataclass
class TaskConfig:
    name: str
    description: str
    models: List[str]
    policy: Policy = Policy.COST_EFFICIENCY
    keywords: List[str] = field(default_factory=list)
    min_quality: float = 0.0  # used by the evaluation harness's offline judge

    def validate(self, catalog: Catalog) -> None:
        if not self.name.strip():
            raise ValueError("task name must not be empty")
        if not self.description.strip():
            raise ValueError(f"task {self.name!r}: description must not be empty")
        if not self.models:
            raise ValueError(f"task {self.name!r}: model pool must not be empty")
        if len(self.models) > MAX_POOL_SIZE:
            raise ValueError(
                f"task {self.name!r}: pool has {len(self.models)} models, max is {MAX_POOL_SIZE}"
            )
        for m in self.models:
            if m not in catalog:
                raise ValueError(f"task {self.name!r}: unknown model {m!r}")


@dataclass
class RouterConfig:
    name: str
    description: str
    tasks: List[TaskConfig]
    fallbacks: List[str]
    affinity_ttl_seconds: int = 1800
    classifier_overhead_ms: float = 200.0  # what a small routing model costs in latency

    def validate(self, catalog: Catalog) -> None:
        if not self.name.strip():
            raise ValueError("router name must not be empty")
        if not self.tasks:
            raise ValueError("router must define at least one task")
        seen = set()
        for t in self.tasks:
            if t.name in seen:
                raise ValueError(f"duplicate task name {t.name!r}")
            seen.add(t.name)
            t.validate(catalog)
        if not self.fallbacks:
            raise ValueError("router must define at least one fallback model")
        for m in self.fallbacks:
            if m not in catalog:
                raise ValueError(f"fallback: unknown model {m!r}")

    def task(self, name: str) -> TaskConfig:
        for t in self.tasks:
            if t.name == name:
                return t
        raise KeyError(name)

    def task_names(self) -> List[str]:
        return [t.name for t in self.tasks]

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "description": self.description,
            "tasks": [
                {
                    "name": t.name,
                    "description": t.description,
                    "keywords": t.keywords,
                    "models": t.models,
                    "policy": t.policy.value,
                    "min_quality": t.min_quality,
                }
                for t in self.tasks
            ],
            "fallbacks": self.fallbacks,
            "affinity_ttl_seconds": self.affinity_ttl_seconds,
            "classifier_overhead_ms": self.classifier_overhead_ms,
        }


def router_from_dict(data: Dict, catalog: Optional[Catalog] = None) -> RouterConfig:
    catalog = catalog or DEFAULT_CATALOG
    tasks = [
        TaskConfig(
            name=t["name"],
            description=t["description"],
            models=list(t["models"]),
            policy=Policy(t.get("policy", Policy.COST_EFFICIENCY.value)),
            keywords=list(t.get("keywords", [])),
            min_quality=float(t.get("min_quality", 0.0)),
        )
        for t in data.get("tasks", [])
    ]
    cfg = RouterConfig(
        name=data["name"],
        description=data.get("description", ""),
        tasks=tasks,
        fallbacks=list(data.get("fallbacks", [])),
        affinity_ttl_seconds=int(data.get("affinity_ttl_seconds", 1800)),
        classifier_overhead_ms=float(data.get("classifier_overhead_ms", 200.0)),
    )
    cfg.validate(catalog)
    return cfg


def load_router(path: Union[str, Path], catalog: Optional[Catalog] = None) -> RouterConfig:
    """Load and validate a router definition from a JSON file."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return router_from_dict(data, catalog)
