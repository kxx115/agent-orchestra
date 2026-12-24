"""Test suite — stdlib unittest only, no network, no real sleeping.

Run:  python3 -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_orchestra import (  # noqa: E402
    Budget, BudgetExceeded, CircuitBreaker, CircuitOpen, EpisodicMemory,
    FatalError, Orchestrator, Planner, RateLimitExceeded, RetryPolicy,
    Router, Step, TokenBucket, Tool, ToolRegistry, Tracer, TransientError,
    Verifier, default_registry, load_jsonl,
)
from agent_orchestra.cli import DEMO_GOAL  # noqa: E402
from agent_orchestra.tools import calculator  # noqa: E402


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class TestPlanner(unittest.TestCase):
    def setUp(self):
        self.planner = Planner(default_registry())

    def test_calculation_goal(self):
        plan = self.planner.plan("calculate (128 * 46) + sqrt(144)", Tracer())
        self.assertEqual([s.tool for s in plan.steps], ["calculator"])
        self.assertIn("128", plan.steps[0].args["expression"])

    def test_percent_of_goal(self):
        result = Orchestrator().run("calculate 15% of 240")
        self.assertEqual(result.status, "completed")
        self.assertIn("= 36", result.answer())

    def test_multi_intent_goal(self):
        plan = self.planner.plan(
            "calculate 12*8; summarize: Agents plan. Agents act. Agents verify.",
            Tracer())
        self.assertEqual([s.tool for s in plan.steps],
                         ["calculator", "summarize"])

    def test_bare_text_block_is_analysed(self):
        text = " ".join(["Orchestration coordinates specialised agents well."] * 4)
        plan = self.planner.plan(f"notes: {text}", Tracer())
        self.assertEqual({s.tool for s in plan.steps},
                         {"summarize", "extract_keywords", "text_stats"})

    def test_unknown_goal_still_plans(self):
        plan = self.planner.plan("think about distributed systems", Tracer())
        self.assertTrue(plan.steps)

    def test_empty_goal_rejected(self):
        with self.assertRaises(FatalError):
            self.planner.plan("   ", Tracer())

    def test_llm_plan_validated_and_fallback(self):
        class BadProvider:
            name = "bad"
            def complete(self, system, user):
                return '[{"title":"x","tool":"no_such_tool","args":{}}]'

        planner = Planner(default_registry(), provider=BadProvider())
        tracer = Tracer()
        plan = planner.plan("calculate 2+2", tracer)
        self.assertEqual(plan.source, "rules")          # fell back
        self.assertIn("plan.llm_failed",
                      [e.event for e in tracer.events])

    def test_llm_plan_accepted_when_valid(self):
        class GoodProvider:
            name = "good"
            def complete(self, system, user):
                return json.dumps([{"title": "add", "tool": "calculator",
                                    "args": {"expression": "2+2"}}])

        planner = Planner(default_registry(), provider=GoodProvider())
        plan = planner.plan("add two and two", Tracer())
        self.assertEqual(plan.source, "llm")
        self.assertEqual(plan.steps[0].tool, "calculator")


class TestRouter(unittest.TestCase):
    def test_specialist_routing_with_reason(self):
        router = Router(default_registry())
        tracer = Tracer()
        step = Step("s1", "calc", "calculator", {"expression": "1+1"})
        self.assertEqual(router.route(step, tracer), "compute-worker")
        decided = [e for e in tracer.events if e.event == "route.decided"][0]
        self.assertIn("match", decided.payload["reason"])

    def test_writer_and_analyst(self):
        router = Router(default_registry())
        self.assertEqual(
            router.route(Step("s1", "s", "summarize", {"text": "x"}), Tracer()),
            "writer-worker")
        self.assertEqual(
            router.route(Step("s2", "k", "extract_keywords", {"text": "x"}),
                         Tracer()),
            "analyst-worker")


class TestTools(unittest.TestCase):
    def test_calculator(self):
        self.assertEqual(calculator("(128*46)+sqrt(144)")["result"], 5900)

    def test_calculator_rejects_code_execution(self):
        for expr in ["__import__('os').system('id')", "open('/etc/passwd')",
                     "[x for x in range(9)]", "1; 2"]:
            with self.assertRaises(FatalError, msg=expr):
                calculator(expr)

    def test_registry_validation(self):
        reg = default_registry()
        with self.assertRaises(FatalError):
            reg.call("calculator", {})                       # missing arg
        with self.assertRaises(FatalError):
            reg.call("calculator", {"expression": 42})       # wrong type
        with self.assertRaises(FatalError):
            reg.call("calculator", {"expression": "1+1", "evil": 1})
        with self.assertRaises(FatalError):
            reg.call("no_such_tool", {})

    def test_idempotency_deduplicates(self):
        calls = {"n": 0}

        def side_effect(x):
            calls["n"] += 1
            return {"x": x, "call": calls["n"]}

        reg = ToolRegistry()
        reg.register(Tool("counter", "side-effecting", side_effect,
                          {"x": {"type": "integer", "required": True}},
                          side_effecting=True))
        first, dedup1 = reg.call("counter", {"x": 7})
        second, dedup2 = reg.call("counter", {"x": 7})
        self.assertEqual((dedup1, dedup2), (False, True))
        self.assertEqual(first, second)
        self.assertEqual(calls["n"], 1)                      # ran once only

    def test_tool_timeout_is_transient(self):
        import time
        reg = ToolRegistry()
        reg.register(Tool("slow", "sleeps", lambda: time.sleep(1),
                          timeout_seconds=0.05))
        with self.assertRaises(TransientError):
            reg.call("slow", {})


class TestGuardrails(unittest.TestCase):
    def test_retry_succeeds_after_transient_failures(self):
        clock = FakeClock()
        policy = RetryPolicy(max_attempts=3, sleeper=clock.sleep)
        attempts = {"n": 0}

        def flaky():
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise TransientError("flaky")
            return "ok"

        self.assertEqual(policy.run(flaky), "ok")
        self.assertEqual(attempts["n"], 3)
        self.assertGreater(clock.now, 0)                     # backed off

    def test_fatal_errors_are_never_retried(self):
        policy = RetryPolicy(max_attempts=5, sleeper=lambda s: None)
        attempts = {"n": 0}

        def bad():
            attempts["n"] += 1
            raise FatalError("bad input")

        with self.assertRaises(FatalError):
            policy.run(bad)
        self.assertEqual(attempts["n"], 1)

    def test_backoff_is_bounded_and_jittered(self):
        policy = RetryPolicy(base_delay=0.1, max_delay=0.25, seed=1)
        delays = [policy.delay_for(i) for i in range(1, 8)]
        self.assertTrue(all(0 < d <= 0.25 for d in delays))

    def test_token_bucket_with_fake_clock(self):
        clock = FakeClock()
        bucket = TokenBucket(capacity=2, refill_per_second=1.0,
                             clock=clock, sleeper=clock.sleep)
        self.assertTrue(bucket.try_acquire())
        self.assertTrue(bucket.try_acquire())
        self.assertFalse(bucket.try_acquire())               # empty
        waited = bucket.acquire(max_wait=5)                  # waits 1s
        self.assertAlmostEqual(waited, 1.0, places=6)
        with self.assertRaises(RateLimitExceeded):
            bucket.acquire(max_wait=0.1)

    def test_circuit_breaker_opens_and_half_opens(self):
        clock = FakeClock()
        breaker = CircuitBreaker(failure_threshold=2, cooldown_seconds=10,
                                 clock=clock)
        breaker.record_failure()
        breaker.record_failure()
        self.assertEqual(breaker.state, "open")
        with self.assertRaises(CircuitOpen):
            breaker.before_call()
        clock.now += 11
        self.assertEqual(breaker.state, "half_open")
        breaker.before_call()                                # probe allowed
        breaker.record_success()
        self.assertEqual(breaker.state, "closed")

    def test_budget_caps(self):
        budget = Budget(max_steps=1, max_tool_calls=1, max_retries=0)
        budget.use_step()
        with self.assertRaises(BudgetExceeded):
            budget.use_step()
        with self.assertRaises(BudgetExceeded):
            budget.use_retry()


class TestMemoryAndTrace(unittest.TestCase):
    def test_episodic_memory_persistence_and_recall(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.json"
            mem = EpisodicMemory(path)
            mem.remember("run:abc", {"goal": "summarize agent systems"},
                         tags=["summarize"])
            reloaded = EpisodicMemory(path)
            self.assertEqual(len(reloaded), 1)
            hits = reloaded.search("agent summarize")
            self.assertEqual([h.key for h in hits], ["run:abc"])
            self.assertEqual(reloaded.search("unrelated zebra"), [])

    def test_trace_jsonl_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            tracer = Tracer(run_id="test-run", jsonl_path=path)
            tracer.emit("planner", "plan.created", steps=["s1"])
            tracer.emit("router", "route.decided", step="s1",
                        worker="compute-worker", reason="tags match")
            events = load_jsonl(path)
            self.assertEqual([e["seq"] for e in events], [1, 2])
            self.assertTrue(all(e["run_id"] == "test-run" for e in events))
            self.assertEqual(tracer.summary()["events"], 2)


class TestVerifier(unittest.TestCase):
    def test_pass_abstain_fail(self):
        verifier = Verifier()
        good = Step("s1", "calc", "calculator", {"expression": "1+1"},
                    status="done", result={"expression": "1+1", "result": 2})
        self.assertEqual(verifier.verify_step(good, Tracer()).status, "pass")

        partial = Step("s2", "kw", "extract_keywords", {"text": "x"},
                       status="done", result={"keywords": []})
        self.assertEqual(verifier.verify_step(partial, Tracer()).status,
                         "abstain")

        bad = Step("s3", "calc", "calculator", {"expression": "1/0"},
                   status="failed", result=None)
        self.assertEqual(verifier.verify_step(bad, Tracer()).status, "fail")


class TestEndToEnd(unittest.TestCase):
    def test_demo_goal_completes(self):
        result = Orchestrator().run(DEMO_GOAL)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.verdict["status"], "pass")
        self.assertIn("= 5900", result.answer())
        self.assertIn("Summary:", result.answer())
        events = [e["event"] for e in result.trace]
        for expected in ["run.started", "plan.created", "route.decided",
                         "step.completed", "verify.step", "verify.run",
                         "state.snapshot", "run.finished"]:
            self.assertIn(expected, events)

    def test_flaky_tool_recovers_via_retry(self):
        reg = default_registry()
        attempts = {"n": 0}

        def flaky(text):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise TransientError("temporary outage")
            return {"label": "positive", "positive_hits": [], "negative_hits": []}

        reg._tools["sentiment"].fn = flaky
        orch = Orchestrator(registry=reg,
                            retry_policy=RetryPolicy(sleeper=lambda s: None))
        result = orch.run("sentiment: a great and reliable system")
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.steps[0]["attempts"], 2)
        self.assertEqual(result.budget["retries_used"], 1)

    def test_failed_step_is_reported_not_hidden(self):
        result = Orchestrator(
            retry_policy=RetryPolicy(sleeper=lambda s: None),
        ).run("calculate 1/0")
        self.assertIn(result.status, ("partial", "failed"))
        self.assertEqual(result.steps[0]["status"], "failed")

    def test_memory_recall_across_runs(self):
        mem = EpisodicMemory()
        Orchestrator(memory=mem).run("calculate 6*7")
        second = Orchestrator(memory=mem).run("calculate 6*7 again please")
        self.assertTrue(second.recalled_memory)

    def test_result_is_json_serializable(self):
        result = Orchestrator().run("calculate 2+2")
        json.dumps(result.to_dict())                         # must not raise


class TestWebUI(unittest.TestCase):
    def test_http_endpoints(self):
        import web_ui
        from http.server import ThreadingHTTPServer

        server = ThreadingHTTPServer(("127.0.0.1", 0), web_ui.make_handler())
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/",
                                        timeout=5) as resp:
                self.assertIn("Agent Orchestra", resp.read().decode())
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health",
                                        timeout=5) as resp:
                self.assertEqual(json.loads(resp.read())["status"], "ok")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/run",
                data=json.dumps({"goal": "calculate 9*9"}).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read())
            self.assertEqual(data["status"], "completed")
            self.assertIn("= 81", data["answer"])
            self.assertTrue(data["trace"])
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
