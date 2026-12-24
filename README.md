# 🎼 Agent Orchestra

**A multi-agent task orchestration system in pure Python stdlib — no
dependencies, no API key, no paid services. It runs fully offline.**

Four specialised roles cooperate on a goal:

| Role | Responsibility |
|---|---|
| **Planner** | Decomposes a goal into tool steps (deterministic rules by default; optionally an LLM whose JSON plan is strictly validated, with automatic fallback to rules). |
| **Router** | A *policy*, not a prompt: deterministic rules assign each step to a specialist worker and record **why** in the trace. |
| **Workers** | `compute-worker`, `analyst-worker`, `writer-worker`, `general-worker` — execute tools only through a validating registry, under budget / rate-limit / retry / circuit-breaker guardrails. |
| **Verifier** | Independent of the planner: explicit checks per step and per run, a numeric confidence, and an honest **abstain** verdict instead of silently passing partial evidence. |

Every decision — plan, route, tool call, retry, verdict, state snapshot —
is emitted as a structured trace event with a run correlation ID, so any
run can be replayed and audited after the fact.

## Why this design

Most agent demos fail in predictable ways: runaway loops, retries that
double-apply side effects, free-text logs that can't answer "why did it
do that?", and a verifier that shares the planner's blind spots. Agent
Orchestra is built around the countermeasures:

- **Hard budgets** — max steps, tool calls, retries, and wall-clock per
  run. Exceeding any cap aborts with a typed `BudgetExceeded`, never a
  silent infinite loop. Replanning is bounded (default: at most once).
- **Idempotent tool calls** — each call is keyed by a hash of
  tool + canonical arguments; a retried step returns the cached result
  instead of re-applying a side effect.
- **Guardrails as middleware** — token-bucket rate limiter, exponential
  backoff with seeded jitter, per-error-class retry policy (transient
  errors retry; fatal errors never do), and a circuit breaker that
  fails fast and half-opens after a cooldown.
- **Validated tool registry** — argument schemas are checked *before*
  execution, each tool has a timeout, and the calculator is an AST
  whitelist (never `eval`), so `__import__('os')...` is rejected.
- **Structured trace** — append-only JSONL events
  (`plan.created`, `route.decided`, `guardrail.retry`, `verify.step`,
  `state.snapshot`, …) with sequence numbers and routing reasons.
- **Memory** — per-run working memory plus persistent episodic memory
  (atomic JSON writes, keyword recall). Past runs are recalled before
  planning and stored after verification.
- **Testable by construction** — clocks and sleepers are injectable and
  jitter is seeded, so the whole suite runs in ~2 s with no network and
  no real sleeping.

## Quick start

Requires Python 3.10+. Nothing to install.

```bash
git clone <this-repo> && cd agent-orchestra

# Built-in demo (calculation + summarisation, two workers)
python3 -m agent_orchestra demo

# Your own goal
python3 -m agent_orchestra run "calculate 15% of 240"
python3 -m agent_orchestra run "calculate (128*46)+sqrt(144); summarize: <paste text>"

# Machine-readable output + persistent trace and memory
python3 -m agent_orchestra run --json --trace trace.jsonl \
    --memory memory.json "keywords: agents plan, route, act and verify"

# List tools
python3 -m agent_orchestra tools

# Web UI (single file, embedded page, no external assets)
python3 web_ui.py --port 8765        # then open http://127.0.0.1:8765
# …or equivalently: python3 -m agent_orchestra serve --port 8765
```

### Demo output (real run)

```text
Run 56dc15e8f874  status=completed  plan=rules  verdict=pass (confidence 1.0)
Goal: calculate (128 * 46) + sqrt(144); summarize: Multi-agent systems divide …

Plan & execution:
  [   done] s1 Calculate (128 * 46) + sqrt(144) -> compute-worker via calculator (attempts=1)
  [   done] s2 Summarize the provided text -> writer-worker via summarize (attempts=1)

Answer:
- (128 * 46) + sqrt(144) = 5900
- Summary: A verifier checks every result independently before the answer
  is trusted. Structured traces make the whole run auditable.

Budget: steps 2/12, tool calls 2/24, retries 0/8, elapsed 0.0077s
Trace: 15 structured events {'run.started': 1, 'plan.created': 1, …}
```

## Web UI & API

`web_ui.py` is a single self-contained file (stdlib `http.server`,
embedded HTML/JS, works offline):

| Endpoint | Description |
|---|---|
| `GET /` | Interactive UI: enter a goal, see plan, workers, answer, budget, and the full trace. |
| `GET /api/health` | `{"status": "ok", "version": …, "tools": [...]}` |
| `GET /api/tools` | Registered tools with schemas and tags. |
| `POST /api/run` | `{"goal": "..."}` → full run result including trace. |

## Architecture

```mermaid
flowchart LR
    G[Goal] --> P[Planner<br/>rules or validated LLM plan]
    M[(Episodic memory)] -. recall .-> P
    P --> R[Router<br/>policy + reason]
    R --> W1[compute-worker]
    R --> W2[analyst-worker]
    R --> W3[writer-worker]
    W1 & W2 & W3 --> T[Tool registry<br/>schema · timeout · idempotency]
    T --> V[Verifier<br/>checks · confidence · abstain]
    V -->|pass| A[Answer + trace]
    V -->|fail, ≤1 replan| P
    P & R & T & V -.-> TR[(Structured JSONL trace)]
    V -. store episode .-> M
```

Guardrail order inside every worker call:
**budget → circuit breaker → rate limiter → retry policy → tool**.

## Built-in tools

All local and deterministic: `calculator` (safe AST arithmetic),
`summarize` (extractive, keyword-density ranking), `extract_keywords`,
`text_stats`, `sentiment` (lexicon-based).

### Adding a tool

```python
from agent_orchestra import Orchestrator, Tool, default_registry

registry = default_registry()
registry.register(Tool(
    name="shout",
    description="Uppercase a text.",
    fn=lambda text: {"text": text.upper()},
    schema={"text": {"type": "string", "required": True}},
    tags=("generation",),          # routed to writer-worker
))
result = Orchestrator(registry=registry).run("calculate 6*7")
print(result.answer(), result.verdict)
```

### Optional LLM planning (still no paid API required)

Point it at any OpenAI-compatible endpoint — including a local one
(Ollama, LM Studio, vLLM). The model's JSON plan is validated against
the tool registry; anything invalid falls back to the rule planner and
is recorded in the trace as `plan.llm_failed`.

```bash
export AGENT_ORCHESTRA_BASE_URL=http://localhost:11434/v1
export AGENT_ORCHESTRA_MODEL=llama3.1
# export AGENT_ORCHESTRA_API_KEY=...   # only if your endpoint needs one
python3 -m agent_orchestra run --llm "your goal here"
```

## Tests

```bash
python3 -m unittest discover -s tests -v
# Ran 30 tests in ~2s — OK
```

Coverage includes: planner decomposition (multi-intent, percent-of,
bare-text analysis, LLM plan validation + fallback), router policy and
reasons, calculator safety (code-injection attempts rejected), registry
validation, idempotency deduplication, tool timeouts, retry/backoff,
token bucket and circuit breaker under a fake clock, budget caps,
memory persistence/recall, JSONL trace round-trip, verifier
pass/abstain/fail, end-to-end runs (including a flaky tool recovering
via retry), and the web UI over real HTTP.

## Project layout

```text
agent-orchestra/
├── agent_orchestra/
│   ├── agents.py        # Planner, Router, Worker, Verifier, Step/Plan
│   ├── orchestrator.py  # wiring, bounded replan, state snapshots
│   ├── tools.py         # registry + built-in tools
│   ├── guardrails.py    # budget, rate limiter, retries, circuit breaker
│   ├── memory.py        # working + episodic memory
│   ├── trace.py         # structured events, JSONL persistence
│   ├── providers.py     # optional OpenAI-compatible LLM provider
│   └── cli.py           # demo / run / tools / serve
├── web_ui.py            # single-file web UI + JSON API
├── tests/test_orchestra.py
└── examples/goals.txt   # sample goals to try
```

## Honest limitations

- The default planner is rule-based and understands the goal shapes in
  `examples/goals.txt`; open-ended goals fall back to keyword/stat
  analysis unless an LLM endpoint is configured.
- Built-in tools are intentionally small and local; the value is the
  orchestration, guardrails, and audit trail around them.
- Steps run sequentially (dependencies are honoured via `depends_on`);
  parallel fan-out is a natural next step behind the same budget caps.
- Episodic recall is keyword overlap, not embeddings — deterministic
  and inspectable by design.

## Roadmap

- Parallel step execution with fan-out caps and per-worker rate limits.
- Trace replay viewer (step through a JSONL run in the web UI).
- More tools behind the same registry contract (files, HTTP with an
  allowlist, sandboxed code execution).
- Pluggable verifier checks per tool.

## License

MIT — see [LICENSE](LICENSE).
