"""Optional LLM provider abstraction.

The system runs fully offline with the deterministic MockProvider — no
API key, no paid service. If you *do* have an OpenAI-compatible endpoint
(local Ollama / LM Studio / vLLM, or any hosted API), set:

    AGENT_ORCHESTRA_BASE_URL=http://localhost:11434/v1
    AGENT_ORCHESTRA_MODEL=llama3.1
    AGENT_ORCHESTRA_API_KEY=...        # only if your endpoint needs one

and pass provider=OpenAICompatibleProvider.from_env() to the Orchestrator.
The planner then asks the model for a JSON plan and falls back to the
rule-based planner if the model output cannot be validated.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Optional, Protocol

from .guardrails import FatalError, TransientError


class LLMProvider(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str:
        ...


class MockProvider:
    """Deterministic offline provider. Returns no plan, so the planner
    uses its rule-based decomposition. This is the default everywhere."""

    name = "mock-offline"

    def complete(self, system: str, user: str) -> str:
        return ""


class OpenAICompatibleProvider:
    """Minimal OpenAI-compatible chat client over urllib (stdlib only)."""

    def __init__(self, base_url: str, model: str, api_key: str = "",
                 timeout_seconds: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self.timeout = timeout_seconds
        self.name = f"openai-compatible:{model}"

    @classmethod
    def from_env(cls) -> Optional["OpenAICompatibleProvider"]:
        base = os.environ.get("AGENT_ORCHESTRA_BASE_URL", "").strip()
        model = os.environ.get("AGENT_ORCHESTRA_MODEL", "").strip()
        if not base or not model:
            return None
        return cls(base, model, os.environ.get("AGENT_ORCHESTRA_API_KEY", ""))

    def complete(self, system: str, user: str) -> str:
        body = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}),
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload: dict[str, Any] = json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            if exc.code == 429 or exc.code >= 500:
                raise TransientError(f"LLM endpoint HTTP {exc.code}") from None
            raise FatalError(f"LLM endpoint HTTP {exc.code}") from None
        except (urllib.error.URLError, TimeoutError) as exc:
            raise TransientError(f"LLM endpoint unreachable: {exc}") from None
        try:
            return payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise FatalError("malformed LLM response") from None
