"""Tool registry with schema validation, timeouts, and idempotency.

Tools are plain Python callables registered with a small JSON-schema-like
spec. The registry validates arguments *before* execution, enforces a
per-call timeout, and deduplicates repeat calls via an idempotency key
(hash of tool + canonical args), so a retried step never double-applies
a side effect.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any, Callable

from .guardrails import FatalError, TransientError

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was",
    "were", "for", "on", "with", "as", "by", "at", "from", "that", "this",
    "it", "its", "be", "has", "have", "had", "not", "but", "they", "we",
    "you", "he", "she", "them", "their", "our", "your", "can", "will",
}


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    # arg name -> {"type": "string|number|integer|boolean", "required": bool}
    schema: dict[str, dict[str, Any]] = field(default_factory=dict)
    tags: tuple[str, ...] = ()
    timeout_seconds: float = 5.0
    side_effecting: bool = False


_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._idempotency_cache: dict[str, Any] = {}

    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise FatalError(f"unknown tool: {name}") from None

    def names(self) -> list[str]:
        return sorted(self._tools)

    def describe(self) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "tags": list(t.tags),
                "schema": t.schema,
                "side_effecting": t.side_effecting,
            }
            for t in sorted(self._tools.values(), key=lambda t: t.name)
        ]

    @staticmethod
    def idempotency_key(tool_name: str, args: dict[str, Any]) -> str:
        canonical = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(f"{tool_name}:{canonical}".encode()).hexdigest()[:16]

    def validate(self, tool: Tool, args: dict[str, Any]) -> None:
        for arg, spec in tool.schema.items():
            if spec.get("required") and arg not in args:
                raise FatalError(f"tool {tool.name}: missing required arg '{arg}'")
            if arg in args:
                check = _TYPE_CHECKS.get(spec.get("type", "string"))
                if check is not None and not check(args[arg]):
                    raise FatalError(
                        f"tool {tool.name}: arg '{arg}' must be {spec.get('type')}"
                    )
        unknown = set(args) - set(tool.schema)
        if unknown:
            raise FatalError(f"tool {tool.name}: unknown args {sorted(unknown)}")

    def call(self, name: str, args: dict[str, Any]) -> tuple[Any, bool]:
        """Execute a tool. Returns (result, was_deduplicated)."""
        tool = self.get(name)
        self.validate(tool, args)
        key = self.idempotency_key(name, args)
        if key in self._idempotency_cache:
            return self._idempotency_cache[key], True
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(tool.fn, **args)
            try:
                result = future.result(timeout=tool.timeout_seconds)
            except FutureTimeout:
                raise TransientError(
                    f"tool {name} timed out after {tool.timeout_seconds}s"
                ) from None
        self._idempotency_cache[key] = result
        return result, False


# --------------------------------------------------------------------------
# Built-in tools (all local, deterministic, no network, no API keys)
# --------------------------------------------------------------------------

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 64:
            raise FatalError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _FUNCS and not node.keywords:
        return float(_FUNCS[node.func.id](*[_eval_node(a) for a in node.args]))
    raise FatalError(f"disallowed expression element: {type(node).__name__}")


def calculator(expression: str) -> dict[str, Any]:
    """Safe arithmetic via AST whitelist — never eval()."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise FatalError(f"invalid expression: {exc.msg}") from None
    value = _eval_node(tree)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return {"expression": expression, "result": value}


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z'-]*", text.lower())


def text_stats(text: str) -> dict[str, Any]:
    words = _words(text)
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    return {
        "characters": len(text),
        "words": len(words),
        "sentences": len(sentences),
        "unique_words": len(set(words)),
        "avg_word_length": round(sum(len(w) for w in words) / len(words), 2) if words else 0,
        "reading_time_seconds": round(len(words) / 200 * 60, 1),
    }


def extract_keywords(text: str, top_n: int = 8) -> dict[str, Any]:
    counts = Counter(w for w in _words(text) if w not in STOPWORDS and len(w) > 2)
    return {"keywords": [{"word": w, "count": c} for w, c in counts.most_common(top_n)]}


def summarize(text: str, max_sentences: int = 2) -> dict[str, Any]:
    """Extractive summary: rank sentences by keyword density, keep order."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if not sentences:
        raise FatalError("nothing to summarize: empty text")
    freq = Counter(w for w in _words(text) if w not in STOPWORDS)
    scored = []
    for i, sent in enumerate(sentences):
        words = [w for w in _words(sent) if w not in STOPWORDS]
        score = sum(freq[w] for w in words) / max(len(words), 1)
        scored.append((score, i, sent))
    chosen = sorted(sorted(scored, reverse=True)[:max_sentences], key=lambda x: x[1])
    return {
        "summary": " ".join(s for _, _, s in chosen),
        "sentences_used": len(chosen),
        "sentences_total": len(sentences),
    }


def sentiment(text: str) -> dict[str, Any]:
    positive = {"good", "great", "excellent", "fast", "reliable", "love",
                "best", "easy", "powerful", "happy", "win", "success"}
    negative = {"bad", "slow", "broken", "fail", "failure", "hate", "worst",
                "hard", "error", "problem", "expensive", "risk"}
    words = set(_words(text))
    pos, neg = sorted(words & positive), sorted(words & negative)
    label = "positive" if len(pos) > len(neg) else "negative" if len(neg) > len(pos) else "neutral"
    return {"label": label, "positive_hits": pos, "negative_hits": neg}


def default_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(Tool(
        "calculator", "Evaluate a safe arithmetic expression.",
        calculator,
        {"expression": {"type": "string", "required": True}},
        tags=("math", "compute"),
    ))
    reg.register(Tool(
        "text_stats", "Word/sentence counts and reading time for a text.",
        text_stats,
        {"text": {"type": "string", "required": True}},
        tags=("text", "analysis"),
    ))
    reg.register(Tool(
        "extract_keywords", "Most frequent meaningful words in a text.",
        extract_keywords,
        {"text": {"type": "string", "required": True},
         "top_n": {"type": "integer", "required": False}},
        tags=("text", "analysis"),
    ))
    reg.register(Tool(
        "summarize", "Extractive summary of a text (keyword-density ranking).",
        summarize,
        {"text": {"type": "string", "required": True},
         "max_sentences": {"type": "integer", "required": False}},
        tags=("text", "generation"),
    ))
    reg.register(Tool(
        "sentiment", "Lexicon-based sentiment label for a text.",
        sentiment,
        {"text": {"type": "string", "required": True}},
        tags=("text", "analysis"),
    ))
    return reg
