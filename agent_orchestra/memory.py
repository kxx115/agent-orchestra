"""Agent memory: working memory for one run + persistent episodic memory.

Episodic memory is a JSON file (atomic write via temp-file + rename).
Recall is keyword-overlap ranking — no embeddings, no external service,
fully deterministic and inspectable.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class MemoryEntry:
    key: str
    value: Any
    tags: list[str] = field(default_factory=list)
    ts: float = field(default_factory=time.time)
    run_id: str = ""


class WorkingMemory:
    """Per-run scratchpad shared between agents (step outputs live here)."""

    def __init__(self) -> None:
        self._data: dict[str, Any] = {}

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def snapshot(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._data, default=str))


class EpisodicMemory:
    """Persistent key/value memory with keyword recall."""

    def __init__(self, path: Optional[str | Path] = None) -> None:
        self._path = Path(path) if path else None
        self._entries: dict[str, MemoryEntry] = {}
        if self._path is not None and self._path.exists():
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            for item in raw:
                entry = MemoryEntry(**item)
                self._entries[entry.key] = entry

    def remember(self, key: str, value: Any, tags: Optional[list[str]] = None,
                 run_id: str = "") -> MemoryEntry:
        entry = MemoryEntry(key=key, value=value, tags=tags or [], run_id=run_id)
        self._entries[key] = entry
        self._persist()
        return entry

    def recall(self, key: str) -> Optional[MemoryEntry]:
        return self._entries.get(key)

    def search(self, query: str, limit: int = 5) -> list[MemoryEntry]:
        terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        if not terms:
            return []
        scored = []
        for entry in self._entries.values():
            haystack = f"{entry.key} {' '.join(entry.tags)} {json.dumps(entry.value, default=str)}".lower()
            score = sum(1 for t in terms if t in haystack)
            if score:
                scored.append((score, entry.ts, entry))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [e for _, _, e in scored[:limit]]

    def __len__(self) -> int:
        return len(self._entries)

    def _persist(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps([asdict(e) for e in self._entries.values()],
                             ensure_ascii=False, indent=2)
        fd, tmp = tempfile.mkstemp(dir=str(self._path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp, self._path)  # atomic on POSIX and Windows
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
