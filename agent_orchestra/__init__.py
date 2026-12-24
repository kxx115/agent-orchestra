"""Agent Orchestra — a stdlib-only multi-agent task orchestration system.

Planner / Router / Worker / Verifier roles, validated tool calling,
working + episodic memory, retry & rate-limit guardrails, and a
structured JSONL trace. Runs fully offline; an LLM provider is optional.
"""
from .agents import Plan, Planner, Router, Step, Verdict, Verifier, Worker
from .guardrails import (
    Budget, BudgetExceeded, CircuitBreaker, CircuitOpen, FatalError,
    RateLimitExceeded, RetryPolicy, TokenBucket, TransientError,
)
from .memory import EpisodicMemory, WorkingMemory
from .orchestrator import Orchestrator, RunResult
from .providers import MockProvider, OpenAICompatibleProvider
from .tools import Tool, ToolRegistry, default_registry
from .trace import Tracer, load_jsonl

__version__ = "1.0.0"
__all__ = [
    "Budget", "BudgetExceeded", "CircuitBreaker", "CircuitOpen",
    "EpisodicMemory", "FatalError", "MockProvider", "OpenAICompatibleProvider",
    "Orchestrator", "Plan", "Planner", "RateLimitExceeded", "RetryPolicy",
    "Router", "RunResult", "Step", "TokenBucket", "Tool", "ToolRegistry",
    "Tracer", "TransientError", "Verdict", "Verifier", "Worker",
    "WorkingMemory", "default_registry", "load_jsonl",
]
