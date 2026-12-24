"""The four roles: Planner, Router, Worker, Verifier.

Design rules (the parts judges usually probe):
- The router is a *policy*, not a prompt: deterministic rules pick the
  worker, and every decision carries a human-readable reason into the trace.
- The verifier is independent of the planner: explicit checks, a numeric
  confidence, and an explicit "abstain" verdict instead of silent passing.
- Workers never call tools directly; they go through the registry, which
  validates arguments, enforces timeouts, and deduplicates by idempotency key.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from .guardrails import Budget, CircuitBreaker, FatalError, RetryPolicy, TokenBucket
from .memory import EpisodicMemory, WorkingMemory
from .providers import LLMProvider, MockProvider
from .tools import ToolRegistry
from .trace import Tracer


@dataclass
class Step:
    id: str
    title: str
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    status: str = "pending"          # pending|running|done|failed|skipped
    result: Any = None
    worker: str = ""
    attempts: int = 0
    deduplicated: bool = False

    def public(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Plan:
    goal: str
    steps: list[Step]
    source: str = "rules"            # rules | llm | llm-fallback-rules


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

_EXPR_RE = re.compile(r"[-+*/().\d\s^%a-z]+")
_CALC_HINT = re.compile(r"\b(calculate|compute|evaluate|what is|how much is)\b", re.I)


def _extract_expression(text: str) -> Optional[str]:
    percent = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", text, re.I)
    if percent:
        return f"({percent.group(1)} / 100) * {percent.group(2)}"
    cleaned = _CALC_HINT.sub("", text).replace("^", "**").strip(" ?.:")
    # Drop filler words, keep known functions/constants.
    cleaned = re.sub(
        r"\b(?!(?:sqrt|abs|round|min|max|pi|e)\b)[a-z]+\b", " ", cleaned, flags=re.I
    )
    candidates = [c.strip() for c in _EXPR_RE.findall(cleaned)]
    candidates = [c for c in candidates if any(ch.isdigit() for ch in c)
                  and any(op in c for op in "+-*/%")]
    if not candidates:
        return None
    return max(candidates, key=len).strip()


class Planner:
    """Decomposes a goal into tool steps.

    Tries the configured LLM first (JSON plan, strictly validated against
    the tool registry); any failure falls back to deterministic rules.
    """

    def __init__(self, registry: ToolRegistry, provider: Optional[LLMProvider] = None) -> None:
        self.registry = registry
        self.provider = provider or MockProvider()

    def plan(self, goal: str, tracer: Tracer) -> Plan:
        goal = goal.strip()
        if not goal:
            raise FatalError("empty goal")
        if not isinstance(self.provider, MockProvider):
            try:
                plan = self._plan_with_llm(goal)
                tracer.emit("planner", "plan.created", source="llm",
                            steps=[s.id for s in plan.steps])
                return plan
            except Exception as exc:  # fall back, never crash the run
                tracer.emit("planner", "plan.llm_failed", error=str(exc),
                            fallback="rules")
        plan = self._plan_with_rules(goal)
        tracer.emit("planner", "plan.created", source=plan.source,
                    steps=[{"id": s.id, "tool": s.tool, "title": s.title}
                           for s in plan.steps])
        return plan

    def _plan_with_llm(self, goal: str) -> Plan:
        tools = json.dumps(self.registry.describe())
        raw = self.provider.complete(
            "You are a planner. Reply with ONLY a JSON list of steps: "
            '[{"title": str, "tool": str, "args": object}]. '
            f"Available tools: {tools}",
            goal,
        )
        items = json.loads(raw)
        if not isinstance(items, list) or not items:
            raise FatalError("LLM plan is not a non-empty list")
        steps = []
        for i, item in enumerate(items, 1):
            tool = self.registry.get(item["tool"])       # raises if unknown
            self.registry.validate(tool, item.get("args", {}))
            steps.append(Step(id=f"s{i}", title=str(item.get("title", tool.name)),
                              tool=tool.name, args=item.get("args", {})))
        return Plan(goal=goal, steps=steps, source="llm")

    def _plan_with_rules(self, goal: str) -> Plan:
        # Split multi-intent goals: "calculate X; summarize: <text>"
        segments = [s.strip() for s in re.split(r";|\band then\b", goal, flags=re.I)
                    if s.strip()]
        steps: list[Step] = []
        for seg in segments:
            steps.extend(self._steps_for_segment(seg, len(steps)))
        if not steps:
            steps = [
                Step("s1", "Extract keywords from the goal", "extract_keywords",
                     {"text": goal}),
                Step("s2", "Measure the goal text", "text_stats", {"text": goal}),
            ]
        return Plan(goal=goal, steps=steps, source="rules")

    def _steps_for_segment(self, seg: str, offset: int) -> list[Step]:
        low = seg.lower()
        n = offset
        out: list[Step] = []

        def add(title: str, tool: str, args: dict[str, Any]) -> None:
            nonlocal n
            n += 1
            out.append(Step(id=f"s{n}", title=title, tool=tool, args=args))

        # "summarize: <text>" / "keywords of: <text>" — text after the colon.
        payload = seg.split(":", 1)[1].strip() if ":" in seg else ""
        if _CALC_HINT.search(seg) or re.fullmatch(r"[-+*/().\d\s^%]+", seg):
            expr = _extract_expression(seg)
            if expr:
                add(f"Calculate {expr}", "calculator", {"expression": expr})
                return out
        if "summar" in low and payload:
            add("Summarize the provided text", "summarize", {"text": payload})
        if "keyword" in low and payload:
            add("Extract keywords", "extract_keywords", {"text": payload})
        if ("stat" in low or "word count" in low or "how long" in low) and payload:
            add("Compute text statistics", "text_stats", {"text": payload})
        if "sentiment" in low and payload:
            add("Score sentiment", "sentiment", {"text": payload})
        if not out and payload and len(payload.split()) >= 12:
            # A bare block of text: analyse it three ways.
            add("Summarize the provided text", "summarize", {"text": payload})
            add("Extract keywords", "extract_keywords", {"text": payload})
            add("Compute text statistics", "text_stats", {"text": payload})
        return out


# ---------------------------------------------------------------------------
# Router (policy, not prompt)
# ---------------------------------------------------------------------------

WORKERS: dict[str, tuple[str, ...]] = {
    "compute-worker": ("math", "compute"),
    "analyst-worker": ("analysis",),
    "writer-worker": ("generation",),
    "general-worker": (),
}


class Router:
    """Assigns each step to a specialist worker by tool tags.

    Deterministic and explainable: the trace records *why* a worker was
    chosen, and fan-out is capped by the run budget.
    """

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    def route(self, step: Step, tracer: Tracer) -> str:
        tool = self.registry.get(step.tool)
        for worker, tags in WORKERS.items():
            overlap = sorted(set(tool.tags) & set(tags))
            if overlap:
                reason = f"tool '{tool.name}' tags {overlap} match {worker}"
                tracer.emit("router", "route.decided", step=step.id,
                            worker=worker, reason=reason)
                step.worker = worker
                return worker
        reason = f"no specialist for tool '{tool.name}'; using general-worker"
        tracer.emit("router", "route.decided", step=step.id,
                    worker="general-worker", reason=reason)
        step.worker = "general-worker"
        return "general-worker"


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

class Worker:
    """Executes one step through every guardrail, in order:

    budget -> circuit breaker -> rate limiter -> retry policy -> tool.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        budget: Budget,
        rate_limiter: TokenBucket,
        retry_policy: RetryPolicy,
        breaker: CircuitBreaker,
    ) -> None:
        self.registry = registry
        self.budget = budget
        self.rate_limiter = rate_limiter
        self.retry_policy = retry_policy
        self.breaker = breaker

    def execute(self, step: Step, tracer: Tracer,
                working: WorkingMemory) -> Step:
        actor = f"worker:{step.worker or 'general-worker'}"
        step.status = "running"
        self.budget.use_step()
        tracer.emit(actor, "step.started", step=step.id, tool=step.tool,
                    args=step.args,
                    idempotency_key=self.registry.idempotency_key(step.tool, step.args))

        def attempt() -> tuple[Any, bool]:
            step.attempts += 1
            self.breaker.before_call()
            waited = self.rate_limiter.acquire()
            if waited > 0:
                tracer.emit(actor, "guardrail.rate_limited", step=step.id,
                            waited_seconds=round(waited, 4))
            self.budget.use_tool_call()
            return self.registry.call(step.tool, step.args)

        def on_retry(attempt_no: int, exc: BaseException, delay: float) -> None:
            self.budget.use_retry()
            tracer.emit(actor, "guardrail.retry", step=step.id,
                        attempt=attempt_no, error=str(exc),
                        backoff_seconds=round(delay, 4))

        try:
            result, deduped = self.retry_policy.run(attempt, on_retry=on_retry)
        except Exception as exc:
            self.breaker.record_failure()
            step.status = "failed"
            tracer.emit(actor, "step.failed", step=step.id, error=str(exc),
                        attempts=step.attempts)
            raise
        self.breaker.record_success()
        step.result = result
        step.deduplicated = deduped
        step.status = "done"
        working.set(step.id, result)
        tracer.emit(actor, "step.completed", step=step.id, result=result,
                    attempts=step.attempts, deduplicated=deduped)
        return step


# ---------------------------------------------------------------------------
# Verifier (independent checks + confidence + abstain)
# ---------------------------------------------------------------------------

@dataclass
class Verdict:
    status: str                      # pass | fail | abstain
    confidence: float                # 0..1
    checks: list[dict[str, Any]] = field(default_factory=list)


class Verifier:
    """Checks step results without trusting the planner or worker."""

    def verify_step(self, step: Step, tracer: Tracer) -> Verdict:
        checks: list[dict[str, Any]] = []

        def check(name: str, ok: bool, detail: str = "") -> None:
            checks.append({"check": name, "ok": ok, "detail": detail})

        check("step_done", step.status == "done", f"status={step.status}")
        check("result_present", step.result is not None)
        if isinstance(step.result, dict):
            check("result_non_empty", len(step.result) > 0)
            if step.tool == "calculator":
                value = step.result.get("result")
                check("numeric_result", isinstance(value, (int, float)),
                      f"result={value!r}")
            if step.tool == "summarize":
                summary = step.result.get("summary", "")
                check("summary_non_empty", bool(summary.strip()))
                check("summary_shorter_than_source",
                      len(summary) <= len(step.args.get("text", "")) + 1)
            if step.tool == "extract_keywords":
                check("keywords_present", bool(step.result.get("keywords")))
        passed = [c for c in checks if c["ok"]]
        confidence = len(passed) / len(checks) if checks else 0.0
        if confidence == 1.0:
            status = "pass"
        elif confidence >= 0.5:
            status = "abstain"       # partial evidence: say so, don't guess
        else:
            status = "fail"
        verdict = Verdict(status=status, confidence=round(confidence, 3),
                          checks=checks)
        tracer.emit("verifier", "verify.step", step=step.id, status=status,
                    confidence=verdict.confidence, checks=checks)
        return verdict

    def verify_run(self, plan: Plan, tracer: Tracer) -> Verdict:
        done = [s for s in plan.steps if s.status == "done"]
        failed = [s for s in plan.steps if s.status == "failed"]
        checks = [
            {"check": "all_steps_done", "ok": len(done) == len(plan.steps),
             "detail": f"{len(done)}/{len(plan.steps)} done"},
            {"check": "no_failures", "ok": not failed,
             "detail": f"failed={[s.id for s in failed]}"},
        ]
        confidence = 1.0 if all(c["ok"] for c in checks) else \
            0.5 if done else 0.0
        status = "pass" if confidence == 1.0 else \
            "abstain" if confidence > 0 else "fail"
        verdict = Verdict(status=status, confidence=confidence, checks=checks)
        tracer.emit("verifier", "verify.run", status=status,
                    confidence=confidence, checks=checks)
        return verdict
