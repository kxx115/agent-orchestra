"""Orchestrator: wires Planner -> Router -> Workers -> Verifier together.

State is snapshotted after every step (deep copy into the trace), memory
is recalled before planning and written after verification, and a failed
step triggers at most one bounded replan — never an open-ended loop.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .agents import Plan, Planner, Router, Verdict, Verifier, Worker
from .guardrails import Budget, CircuitBreaker, RetryPolicy, TokenBucket
from .memory import EpisodicMemory, WorkingMemory
from .providers import LLMProvider
from .tools import ToolRegistry, default_registry
from .trace import Tracer


@dataclass
class RunResult:
    run_id: str
    goal: str
    status: str                       # completed | partial | failed
    plan_source: str
    steps: list[dict[str, Any]]
    verdict: dict[str, Any]
    budget: dict[str, Any]
    trace_summary: dict[str, Any]
    trace: list[dict[str, Any]] = field(default_factory=list)
    recalled_memory: list[str] = field(default_factory=list)

    def to_dict(self, include_trace: bool = True) -> dict[str, Any]:
        data = {
            "run_id": self.run_id,
            "goal": self.goal,
            "status": self.status,
            "plan_source": self.plan_source,
            "steps": self.steps,
            "verdict": self.verdict,
            "budget": self.budget,
            "trace_summary": self.trace_summary,
            "recalled_memory": self.recalled_memory,
        }
        if include_trace:
            data["trace"] = self.trace
        return data

    def answer(self) -> str:
        """Human-readable synthesis of the step results."""
        lines = []
        for step in self.steps:
            if step["status"] != "done":
                lines.append(f"- {step['title']}: {step['status']}")
                continue
            result = step["result"] or {}
            if step["tool"] == "calculator":
                lines.append(f"- {result.get('expression')} = {result.get('result')}")
            elif step["tool"] == "summarize":
                lines.append(f"- Summary: {result.get('summary')}")
            elif step["tool"] == "extract_keywords":
                words = ", ".join(k["word"] for k in result.get("keywords", []))
                lines.append(f"- Keywords: {words}")
            elif step["tool"] == "text_stats":
                lines.append(
                    f"- Text: {result.get('words')} words, "
                    f"{result.get('sentences')} sentences, "
                    f"~{result.get('reading_time_seconds')}s reading time")
            elif step["tool"] == "sentiment":
                lines.append(f"- Sentiment: {result.get('label')}")
            else:
                lines.append(f"- {step['title']}: {result}")
        return "\n".join(lines)


class Orchestrator:
    def __init__(
        self,
        registry: Optional[ToolRegistry] = None,
        provider: Optional[LLMProvider] = None,
        memory: Optional[EpisodicMemory] = None,
        budget: Optional[Budget] = None,
        rate_limiter: Optional[TokenBucket] = None,
        retry_policy: Optional[RetryPolicy] = None,
        breaker: Optional[CircuitBreaker] = None,
        trace_path: Optional[str | Path] = None,
        max_replans: int = 1,
    ) -> None:
        self.registry = registry if registry is not None else default_registry()
        self.planner = Planner(self.registry, provider)
        self.router = Router(self.registry)
        self.verifier = Verifier()
        self.memory = memory if memory is not None else EpisodicMemory()
        self.budget = budget if budget is not None else Budget()
        self.rate_limiter = rate_limiter if rate_limiter is not None else TokenBucket()
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self.breaker = breaker if breaker is not None else CircuitBreaker()
        self.trace_path = trace_path
        self.max_replans = max_replans

    def run(self, goal: str) -> RunResult:
        tracer = Tracer(jsonl_path=self.trace_path)
        working = WorkingMemory()
        tracer.emit("system", "run.started", goal=goal)

        recalled = self.memory.search(goal)
        recalled_keys = [e.key for e in recalled]
        if recalled_keys:
            tracer.emit("system", "memory.recalled", keys=recalled_keys)
            working.set("recalled_memory", recalled_keys)

        plan = self.planner.plan(goal, tracer)
        verdict = self._execute(plan, tracer, working)

        replans = 0
        while verdict.status == "fail" and replans < self.max_replans:
            replans += 1
            tracer.emit("system", "run.replanning", attempt=replans,
                        reason="verifier failed the run")
            plan = self.planner.plan(goal, tracer)
            verdict = self._execute(plan, tracer, working)

        status = {"pass": "completed", "abstain": "partial",
                  "fail": "failed"}[verdict.status]
        tracer.emit("system", "run.finished", status=status,
                    budget=self.budget.snapshot())

        # Persist an episode so future runs can recall this one.
        self.memory.remember(
            key=f"run:{tracer.run_id}",
            value={"goal": goal, "status": status,
                   "tools": [s.tool for s in plan.steps]},
            tags=[s.tool for s in plan.steps],
            run_id=tracer.run_id,
        )
        tracer.emit("system", "memory.stored", key=f"run:{tracer.run_id}")

        return RunResult(
            run_id=tracer.run_id,
            goal=goal,
            status=status,
            plan_source=plan.source,
            steps=[s.public() for s in plan.steps],
            verdict={"status": verdict.status,
                     "confidence": verdict.confidence,
                     "checks": verdict.checks},
            budget=self.budget.snapshot(),
            trace_summary=tracer.summary(),
            trace=tracer.to_list(),
            recalled_memory=recalled_keys,
        )

    def _execute(self, plan: Plan, tracer: Tracer,
                 working: WorkingMemory) -> Verdict:
        worker = Worker(self.registry, self.budget, self.rate_limiter,
                        self.retry_policy, self.breaker)
        for step in plan.steps:
            unmet = [d for d in step.depends_on
                     if working.get(d) is None]
            if unmet:
                step.status = "skipped"
                tracer.emit("system", "step.skipped", step=step.id,
                            unmet_dependencies=unmet)
                continue
            self.router.route(step, tracer)
            try:
                worker.execute(step, tracer, working)
            except Exception:
                # Step already marked failed + traced; keep going so the
                # verifier sees the full picture instead of a crash.
                pass
            self.verifier.verify_step(step, tracer)
            # Immutable state snapshot per step: replay never lies.
            tracer.emit("system", "state.snapshot", step=step.id,
                        working_memory=copy.deepcopy(working.snapshot()),
                        budget=self.budget.snapshot())
        return self.verifier.verify_run(plan, tracer)
