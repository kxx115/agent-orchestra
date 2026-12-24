"""Command-line interface.

    python -m agent_orchestra demo
    python -m agent_orchestra run "calculate (128*46)+sqrt(144)"
    python -m agent_orchestra run --json --trace trace.jsonl "summarize: ..."
    python -m agent_orchestra tools
    python -m agent_orchestra serve --port 8765
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .memory import EpisodicMemory
from .orchestrator import Orchestrator
from .providers import OpenAICompatibleProvider
from .tools import default_registry

DEMO_GOAL = (
    "calculate (128 * 46) + sqrt(144); "
    "summarize: Multi-agent systems divide a hard problem among specialised "
    "agents. A planner decomposes the goal into steps. A router assigns each "
    "step to the right worker. Workers call tools under strict budgets and "
    "rate limits. A verifier checks every result independently before the "
    "answer is trusted. Structured traces make the whole run auditable."
)


def _build_orchestrator(args: argparse.Namespace) -> Orchestrator:
    provider = None
    if getattr(args, "llm", False):
        provider = OpenAICompatibleProvider.from_env()
        if provider is None:
            print("warning: --llm set but AGENT_ORCHESTRA_BASE_URL / "
                  "AGENT_ORCHESTRA_MODEL not configured; using offline rules",
                  file=sys.stderr)
    memory = EpisodicMemory(args.memory) if getattr(args, "memory", None) \
        else EpisodicMemory()
    return Orchestrator(provider=provider, memory=memory,
                        trace_path=getattr(args, "trace", None))


def _print_result(result, as_json: bool, show_trace: bool) -> None:
    if as_json:
        print(json.dumps(result.to_dict(include_trace=True),
                         indent=2, ensure_ascii=False))
        return
    print(f"Run {result.run_id}  status={result.status}  "
          f"plan={result.plan_source}  "
          f"verdict={result.verdict['status']} "
          f"(confidence {result.verdict['confidence']})")
    print(f"Goal: {result.goal}\n")
    print("Plan & execution:")
    for step in result.steps:
        print(f"  [{step['status']:>7}] {step['id']} {step['title']} "
              f"-> {step['worker']} via {step['tool']} "
              f"(attempts={step['attempts']})")
    print("\nAnswer:")
    print(result.answer())
    b = result.budget
    print(f"\nBudget: steps {b['steps_used']}/{b['max_steps']}, "
          f"tool calls {b['tool_calls_used']}/{b['max_tool_calls']}, "
          f"retries {b['retries_used']}/{b['max_retries']}, "
          f"elapsed {b['elapsed_seconds']}s")
    print(f"Trace: {result.trace_summary['events']} structured events "
          f"{result.trace_summary['by_event']}")
    if show_trace:
        print("\nTrace events:")
        for ev in result.trace:
            print(f"  #{ev['seq']:>2} {ev['actor']:<22} {ev['event']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent-orchestra",
        description="Stdlib-only multi-agent task orchestration "
                    "(planner/router/worker/verifier).")
    sub = parser.add_subparsers(dest="command", required=True)

    for name, help_text in [("demo", "run the built-in demo goal"),
                            ("run", "run a goal you provide")]:
        p = sub.add_parser(name, help=help_text)
        if name == "run":
            p.add_argument("goal", help="the goal, e.g. 'calculate 12*8'")
        p.add_argument("--json", action="store_true", help="JSON output")
        p.add_argument("--trace", metavar="PATH",
                       help="also append the structured trace to this JSONL file")
        p.add_argument("--show-trace", action="store_true",
                       help="print every trace event")
        p.add_argument("--memory", metavar="PATH",
                       help="persistent episodic memory JSON file")
        p.add_argument("--llm", action="store_true",
                       help="plan with the LLM endpoint from env vars "
                            "(falls back to offline rules)")

    sub.add_parser("tools", help="list registered tools")

    p_serve = sub.add_parser("serve", help="start the single-file web UI")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--host", default="127.0.0.1")

    args = parser.parse_args(argv)

    if args.command == "tools":
        for tool in default_registry().describe():
            print(f"{tool['name']:<18} tags={','.join(tool['tags']):<18} "
                  f"{tool['description']}")
        return 0
    if args.command == "serve":
        # Import here so `web_ui.py` stays a standalone single file.
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        import web_ui  # type: ignore[import-not-found]
        web_ui.serve(host=args.host, port=args.port)
        return 0

    goal = DEMO_GOAL if args.command == "demo" else args.goal
    result = _build_orchestrator(args).run(goal)
    _print_result(result, as_json=args.json, show_trace=args.show_trace)
    return 0 if result.status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
