"""Phase 1 of a routing decision: resolve the conversation to a task.

A request such as "fix this" or "make it faster" carries almost no signal
on its own; the intent lives in the conversation history. Both resolvers
here therefore look at the *whole* conversation (recent turns weighted
more) and compare it against the task descriptions from the router
config, returning a structured decision::

    IntentResult(task="Bug Fixing", confidence=0.61, ...)

or ``task=None`` when nothing matches well enough (the router then uses
its fallback list).

Two implementations:

* :class:`HeuristicIntentResolver` – offline, deterministic. IDF-weighted
  cosine similarity between the recency-weighted conversation and each
  task description (plus optional keywords). Good enough to make the lab
  run without any API key and to unit-test the rest of the pipeline.
* :class:`LLMIntentResolver` – asks a small model over an OpenAI-compatible
  endpoint to emit the decision as JSON. This is the production shape: a
  model fine-tuned for the narrow job of comparing a conversation with
  route descriptions (the approach behind Arch-Router / Plano-Orchestrator,
  see https://github.com/katanemo/plano) beats prompting a general model
  and adds roughly 200 ms. Falls back to the heuristic on any error.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .config import TaskConfig

Message = Dict[str, str]

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_+#.\-]*")
_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are",
    "be", "it", "this", "that", "as", "by", "at", "from", "into", "can", "you", "i",
    "we", "my", "our", "your", "me", "please", "do", "does", "did", "how", "what",
    "why", "which", "when", "so", "if", "then", "than", "also", "any", "all", "one",
    "up", "out", "not", "no", "yes", "ok", "just", "some", "more", "about", "have",
    "has", "had", "will", "would", "should", "could", "there", "here", "they", "them",
    "its", "it's", "was", "were", "been", "being", "get", "make", "use", "using",
    "used", "need", "needs", "want", "like", "thing", "things", "request", "requests",
    "user", "users", "code", "software", "engineering", "task", "tasks", "help",
}


def tokenize(text: str) -> List[str]:
    return [t.strip(".") for t in _TOKEN_RE.findall(text.lower()) if t.strip(".") and t not in _STOPWORDS]


@dataclass
class IntentResult:
    task: Optional[str]
    confidence: float
    scores: Dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    reason: str = ""
    resolver: str = "heuristic"

    def to_dict(self) -> Dict:
        return {
            "task": self.task,
            "confidence": round(self.confidence, 3),
            "scores": {k: round(v, 3) for k, v in self.scores.items()},
            "latency_ms": round(self.latency_ms, 2),
            "reason": self.reason,
            "resolver": self.resolver,
        }


class BaseIntentResolver:
    name = "base"

    def resolve(self, messages: Sequence[Message]) -> IntentResult:  # pragma: no cover
        raise NotImplementedError


class HeuristicIntentResolver(BaseIntentResolver):
    """Deterministic, dependency-free intent resolution.

    Each task becomes a term vector built from its description (weight 1)
    and keywords (weight ``keyword_boost``), scaled by inverse document
    frequency across tasks so that words shared by every description
    ("code", "improve") do not dominate. The conversation becomes a
    recency-weighted term vector: the latest user turn has weight 1, each
    earlier user turn decays by ``history_decay``, assistant turns count
    for ``assistant_weight`` of a user turn. The task with the highest
    cosine similarity wins if it clears ``threshold``.
    """

    name = "heuristic"

    def __init__(
        self,
        tasks: Sequence[TaskConfig],
        threshold: float = 0.10,
        history_decay: float = 0.5,
        assistant_weight: float = 0.3,
        keyword_boost: float = 2.5,
    ):
        if not tasks:
            raise ValueError("at least one task is required")
        self.tasks = list(tasks)
        self.threshold = threshold
        self.history_decay = history_decay
        self.assistant_weight = assistant_weight
        self.keyword_boost = keyword_boost
        self._task_vectors = self._build_task_vectors()

    # -- construction -------------------------------------------------------
    def _build_task_vectors(self) -> Dict[str, Dict[str, float]]:
        raw: Dict[str, Dict[str, float]] = {}
        for t in self.tasks:
            vec: Dict[str, float] = {}
            for term in tokenize(t.name) + tokenize(t.description):
                vec[term] = vec.get(term, 0.0) + 1.0
            for kw in t.keywords:
                for term in tokenize(kw):
                    vec[term] = vec.get(term, 0.0) + self.keyword_boost
            raw[t.name] = vec
        n_tasks = len(raw)
        df: Dict[str, int] = {}
        for vec in raw.values():
            for term in vec:
                df[term] = df.get(term, 0) + 1
        self._idf = {term: math.log(1.0 + n_tasks / d) for term, d in df.items()}
        weighted: Dict[str, Dict[str, float]] = {}
        for name, vec in raw.items():
            w = {term: count * self._idf[term] for term, count in vec.items()}
            norm = math.sqrt(sum(v * v for v in w.values())) or 1.0
            weighted[name] = {term: v / norm for term, v in w.items()}
        return weighted

    # -- scoring ------------------------------------------------------------
    def conversation_vector(self, messages: Sequence[Message]) -> Dict[str, float]:
        vec: Dict[str, float] = {}
        turns = [m for m in messages if m.get("role") in ("user", "assistant")]
        user_seen = 0
        for m in reversed(turns):
            content = m.get("content") or ""
            if m["role"] == "user":
                weight = self.history_decay ** user_seen
                user_seen += 1
            else:
                weight = self.assistant_weight * (self.history_decay ** max(user_seen - 1, 0))
            for term in tokenize(content):
                vec[term] = vec.get(term, 0.0) + weight * self._idf.get(term, 0.0)
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {term: v / norm for term, v in vec.items()}

    def resolve(self, messages: Sequence[Message]) -> IntentResult:
        start = time.perf_counter()
        conv = self.conversation_vector(messages)
        scores: Dict[str, float] = {}
        for name, tvec in self._task_vectors.items():
            scores[name] = sum(conv.get(term, 0.0) * w for term, w in tvec.items())
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_name, best_score = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        latency_ms = (time.perf_counter() - start) * 1000.0
        if best_score < self.threshold:
            return IntentResult(
                task=None,
                confidence=best_score,
                scores=scores,
                latency_ms=latency_ms,
                reason=f"best score {best_score:.3f} below threshold {self.threshold}",
                resolver=self.name,
            )
        return IntentResult(
            task=best_name,
            confidence=best_score,
            scores=scores,
            latency_ms=latency_ms,
            reason=f"cosine {best_score:.3f} (margin {best_score - second:.3f})",
            resolver=self.name,
        )


_ROUTING_SYSTEM_PROMPT = """You are a routing model. You never answer the user.
Read the conversation and decide which ONE of the listed tasks the latest user
request belongs to, using the conversation history to disambiguate short
follow-ups such as "fix this" or "make it faster".

Tasks:
{tasks}

Respond with JSON only, no prose:
{{"task": "<exact task name or null if none fits>", "confidence": <0.0-1.0>}}"""


class LLMIntentResolver(BaseIntentResolver):
    """Intent resolution by a small model over an OpenAI-compatible endpoint.

    Configuration comes from the environment so no secret is ever written
    to disk:

    * ``ROUTER_CLASSIFIER_BASE_URL`` – e.g. ``https://api.openai.com/v1`` or a
      local server such as ``http://localhost:11434/v1`` (Ollama)
    * ``ROUTER_CLASSIFIER_API_KEY`` – bearer token (any string for local servers)
    * ``ROUTER_CLASSIFIER_MODEL``   – model name, defaults to ``gpt-4.1-mini``
    """

    name = "llm"

    def __init__(
        self,
        tasks: Sequence[TaskConfig],
        base_url: Optional[str] = None,
        api_key_env: str = "ROUTER_CLASSIFIER_API_KEY",
        model: Optional[str] = None,
        timeout: float = 15.0,
        fallback: Optional[BaseIntentResolver] = None,
    ):
        self.tasks = list(tasks)
        self.base_url = (base_url or os.environ.get("ROUTER_CLASSIFIER_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = os.environ.get(api_key_env, "")
        self.model = model or os.environ.get("ROUTER_CLASSIFIER_MODEL", "gpt-4.1-mini")
        self.timeout = timeout
        self.fallback = fallback or HeuristicIntentResolver(tasks)
        self._names = {t.name for t in tasks}

    def _prompt(self) -> str:
        lines = [f"- {t.name}: {t.description}" for t in self.tasks]
        return _ROUTING_SYSTEM_PROMPT.format(tasks="\n".join(lines))

    def resolve(self, messages: Sequence[Message]) -> IntentResult:
        start = time.perf_counter()
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": self._prompt()}]
            + [{"role": m["role"], "content": m.get("content", "")} for m in messages if m.get("role") != "system"],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                payload = json.loads(resp.read().decode("utf-8"))
            text = payload["choices"][0]["message"]["content"]
            decision = _parse_decision(text)
        except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as exc:
            result = self.fallback.resolve(messages)
            result.reason = f"llm resolver failed ({exc.__class__.__name__}); {result.reason}"
            return result
        latency_ms = (time.perf_counter() - start) * 1000.0
        task = decision.get("task")
        if task not in self._names:
            task = None
        confidence = float(decision.get("confidence", 0.0) or 0.0)
        return IntentResult(
            task=task,
            confidence=confidence,
            scores={task: confidence} if task else {},
            latency_ms=latency_ms,
            reason="routing model decision",
            resolver=self.name,
        )


def _parse_decision(text: str) -> Dict:
    """Extract the first JSON object from a model reply."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in routing reply")
    return json.loads(text[start : end + 1])
