"""Structured, append-only trace.

Every decision the system makes (plan, route, tool call, retry, verdict)
is one JSON-serializable event with a run correlation id and a monotonic
sequence number, so a run can be replayed and audited after the fact.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional


@dataclass
class TraceEvent:
    seq: int
    run_id: str
    ts: float
    actor: str          # planner | router | worker:<name> | verifier | system
    event: str          # e.g. plan.created, route.decided, tool.called
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Tracer:
    """Collects events in memory and optionally appends them as JSONL."""

    def __init__(
        self,
        run_id: Optional[str] = None,
        jsonl_path: Optional[str | Path] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self._clock = clock
        self._seq = 0
        self._lock = threading.Lock()
        self.events: list[TraceEvent] = []
        self._path = Path(jsonl_path) if jsonl_path else None
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, actor: str, event: str, **payload: Any) -> TraceEvent:
        with self._lock:
            self._seq += 1
            ev = TraceEvent(
                seq=self._seq,
                run_id=self.run_id,
                ts=round(self._clock(), 4),
                actor=actor,
                event=event,
                payload=payload,
            )
            self.events.append(ev)
            if self._path is not None:
                with self._path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(ev.to_dict(), ensure_ascii=False) + "\n")
            return ev

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for ev in self.events:
            counts[ev.event] = counts.get(ev.event, 0) + 1
        return {"run_id": self.run_id, "events": len(self.events), "by_event": counts}

    def to_list(self) -> list[dict[str, Any]]:
        return [ev.to_dict() for ev in self.events]


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read back a JSONL trace file (for replay / audit)."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out
