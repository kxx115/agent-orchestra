#!/usr/bin/env python3
"""Agent Orchestra — single-file web UI (stdlib http.server only).

    python3 web_ui.py [--host 127.0.0.1] [--port 8765]

Serves an embedded HTML/JS page (no external assets, works offline) plus:
    GET  /            the UI
    GET  /api/health  {"status": "ok", ...}
    GET  /api/tools   registered tools
    POST /api/run     {"goal": "..."} -> full run result incl. trace
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_orchestra import Orchestrator, __version__  # noqa: E402
from agent_orchestra.cli import DEMO_GOAL  # noqa: E402
from agent_orchestra.tools import default_registry  # noqa: E402

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Agent Orchestra</title>
<style>
 body{font-family:system-ui,sans-serif;margin:2rem auto;max-width:880px;
      padding:0 1rem;background:#0f1117;color:#e6e9f0}
 h1{font-size:1.6rem} .sub{color:#9aa3b2;margin-top:-.6rem}
 textarea{width:100%;min-height:96px;background:#171b24;color:#e6e9f0;
      border:1px solid #2b3242;border-radius:8px;padding:.7rem;font-size:1rem}
 button{background:#4f7cff;color:#fff;border:0;border-radius:8px;
      padding:.6rem 1.2rem;font-size:1rem;cursor:pointer;margin:.6rem .4rem 0 0}
 button.secondary{background:#232a38}
 .card{background:#171b24;border:1px solid #2b3242;border-radius:10px;
      padding:1rem;margin-top:1rem}
 .badge{display:inline-block;padding:.1rem .55rem;border-radius:99px;
      font-size:.8rem;background:#232a38;margin-right:.4rem}
 .ok{background:#14532d}.bad{background:#7f1d1d}.warn{background:#713f12}
 table{width:100%;border-collapse:collapse;font-size:.92rem}
 td,th{padding:.35rem .5rem;border-bottom:1px solid #232a38;text-align:left}
 pre{white-space:pre-wrap;word-break:break-word;font-size:.85rem;color:#c4cbda}
 details{margin-top:.6rem} summary{cursor:pointer;color:#9aa3b2}
</style></head><body>
<h1>🎼 Agent Orchestra</h1>
<p class="sub">Planner → Router → Workers → Verifier. Stdlib-only, offline,
no API key. Every decision lands in a structured trace.</p>
<textarea id="goal"></textarea><br>
<button id="run">Run goal</button>
<button id="demo" class="secondary">Load demo goal</button>
<div id="out"></div>
<script>
const $=id=>document.getElementById(id);
const DEMO=__DEMO__;
$("demo").onclick=()=>{$("goal").value=DEMO;};
$("goal").value=DEMO;
function esc(s){return String(s).replace(/[&<>"]/g,c=>(
 {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));}
$("run").onclick=async()=>{
 $("out").innerHTML='<div class="card">Running…</div>';
 try{
  const r=await fetch("/api/run",{method:"POST",
    headers:{"Content-Type":"application/json"},
    body:JSON.stringify({goal:$("goal").value})});
  const d=await r.json();
  if(!r.ok) throw new Error(d.error||r.status);
  const cls=d.status==="completed"?"ok":d.status==="partial"?"warn":"bad";
  let h=`<div class="card"><span class="badge ${cls}">${esc(d.status)}</span>
   <span class="badge">verdict: ${esc(d.verdict.status)}
   (${d.verdict.confidence})</span>
   <span class="badge">plan: ${esc(d.plan_source)}</span>
   <span class="badge">run ${esc(d.run_id)}</span>
   <h3>Answer</h3><pre>${esc(d.answer)}</pre>
   <h3>Steps</h3><table><tr><th>Step</th><th>Tool</th><th>Worker</th>
   <th>Status</th><th>Attempts</th></tr>`;
  for(const s of d.steps) h+=`<tr><td>${esc(s.title)}</td><td>${esc(s.tool)}</td>
   <td>${esc(s.worker)}</td><td>${esc(s.status)}</td><td>${s.attempts}</td></tr>`;
  const b=d.budget;
  h+=`</table><p>Budget — steps ${b.steps_used}/${b.max_steps} ·
   tool calls ${b.tool_calls_used}/${b.max_tool_calls} ·
   retries ${b.retries_used}/${b.max_retries} · ${b.elapsed_seconds}s</p>
   <details><summary>Structured trace (${d.trace.length} events)</summary>
   <pre>${esc(d.trace.map(e=>"#"+e.seq+" "+e.actor+"  "+e.event+"  "+
     JSON.stringify(e.payload)).join("\\n"))}</pre></details></div>`;
  $("out").innerHTML=h;
 }catch(e){$("out").innerHTML='<div class="card">Error: '+esc(e.message)+"</div>";}
};
</script></body></html>"""


def make_handler(orchestrator_factory=Orchestrator):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"AgentOrchestra/{__version__}"

        def log_message(self, *args):  # keep console quiet
            pass

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, payload: dict) -> None:
            self._send(code, json.dumps(payload).encode(),
                       "application/json; charset=utf-8")

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                page = PAGE.replace("__DEMO__", json.dumps(DEMO_GOAL))
                self._send(200, page.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/health":
                self._json(200, {"status": "ok", "version": __version__,
                                 "tools": default_registry().names()})
            elif self.path == "/api/tools":
                self._json(200, {"tools": default_registry().describe()})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/api/run":
                self._json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length > 100_000:
                    raise ValueError("request body too large")
                payload = json.loads(self.rfile.read(length) or b"{}")
                goal = str(payload.get("goal", "")).strip()
                if not goal:
                    raise ValueError("goal is required")
            except (ValueError, json.JSONDecodeError) as exc:
                self._json(400, {"error": str(exc)})
                return
            result = orchestrator_factory().run(goal)
            data = result.to_dict(include_trace=True)
            data["answer"] = result.answer()
            self._json(200, data)

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = ThreadingHTTPServer((host, port), make_handler())
    print(f"Agent Orchestra web UI: http://{host}:{port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Agent Orchestra web UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    serve(host=args.host, port=args.port)
