#!/usr/bin/env python3
# A tool call the agent gives up on is withdrawn from its MCP server: on the tool timeout, and
# when the turn is canceled, the server receives notifications/cancelled for that request, and
# the result the model gets says the call may still be running. A canceled turn also ends at
# once rather than at the tool timeout. And a server that dies mid-call does not take the agent
# with it when the notice is written to its closed stdin.
#
# The model is scripted (the OpenAI-compatible server of acp_permission_smoke.py); the MCP server
# is tools/hanging_mcp_server.py, whose one tool never answers and which logs what it receives.
#
# Usage: python3 tools/mcp_cancel_smoke.py /path/to/mlx-agent
# Exit code = number of failed checks (0 = all good).

import json
import os
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer

sys.path.insert(0, "tools")
from acp_smoke import Agent, content_text
import acp_permission_smoke as scripted

PORT = 8397  # not the permission smoke's 8399, so the two can run side by side


def main():
    if len(sys.argv) < 2:
        print("usage: mcp_cancel_smoke.py /path/to/mlx-agent")
        sys.exit(2)
    agent_bin = sys.argv[1]
    work = tempfile.mkdtemp(prefix="mcp-cancel-")
    log_path = os.path.join(work, "received.jsonl")
    cfg_path = os.path.join(work, "mcp-config.json")
    with open(cfg_path, "w") as f:
        json.dump({"servers": [{"name": "hanging", "command": sys.executable,
                                "args": [os.path.abspath("tools/hanging_mcp_server.py"), log_path]}]}, f)

    server = ThreadingHTTPServer(("127.0.0.1", PORT), scripted.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")
        if not ok:
            fails += 1

    def cancels():
        """The notifications/cancelled the server received, as (requestId, reason)."""
        try:
            with open(log_path) as f:
                msgs = [json.loads(line) for line in f if line.strip()]
        except OSError:
            return [], {}
        calls = {m["id"]: m for m in msgs if m.get("method") == "tools/call"}
        out = [(m.get("params", {}).get("requestId"), m.get("params", {}).get("reason", ""))
               for m in msgs if m.get("method") == "notifications/cancelled"]
        return out, calls

    agent = Agent([agent_bin, "acp", "--backend", "openai",
                   "--base-url", f"http://127.0.0.1:{PORT}/v1",
                   "--mcp-config", cfg_path, "--tool-timeout", "2"])
    agent.await_response(agent.send("initialize", {"protocolVersion": 1}))
    sid = agent.await_response(agent.send("session/new", {"cwd": "/tmp"}))["result"]["sessionId"]

    # 1. The tool timeout.
    finished = []

    def on_update(msg):
        u = msg.get("params", {}).get("update", {})
        if u.get("sessionUpdate") == "tool_call_update" and u.get("status") in ("completed", "failed"):
            finished.append(u)

    scripted.script.clear()
    scripted.script.append(scripted.tool_call_response("wait", {}))
    start = time.time()
    resp = agent.await_response(agent.send("session/prompt", {
        "sessionId": sid, "prompt": [{"type": "text", "text": "wait"}]}), on_update=on_update, timeout=60)
    elapsed = time.time() - start
    out = content_text(finished[-1].get("content")) if finished else ""
    check("a call past the timeout fails, saying it may still be running",
          "timed out after 2 s; the call may still be running" in out, f"output={out!r}")
    check("  and the turn goes on to an answer", resp.get("result", {}).get("stopReason") == "end_turn",
          f"resp={resp}")
    time.sleep(0.5)
    got, calls = cancels()
    check("the server is told the call is withdrawn",
          len(got) == 1 and got[0][0] in calls and "timed out" in got[0][1],
          f"cancels={got} calls={list(calls)} elapsed={elapsed:.1f}s")

    agent.close()

    # 2. A canceled turn, with a timeout long enough that only the cancel can end the wait.
    agent = Agent([agent_bin, "acp", "--backend", "openai",
                   "--base-url", f"http://127.0.0.1:{PORT}/v1",
                   "--mcp-config", cfg_path, "--tool-timeout", "60"])
    agent.await_response(agent.send("initialize", {"protocolVersion": 1}))
    sid = agent.await_response(agent.send("session/new", {"cwd": "/tmp"}))["result"]["sessionId"]
    scripted.script.clear()
    scripted.script.append(scripted.tool_call_response("wait", {}))
    started = []
    finished.clear()

    def on_update2(msg):
        u = msg.get("params", {}).get("update", {})
        if u.get("sessionUpdate") == "tool_call_update" and u.get("status") == "in_progress":
            if not started:
                started.append(time.time())
                agent.send("session/cancel", {"sessionId": sid}, notify=True)
        on_update(msg)

    resp = agent.await_response(agent.send("session/prompt", {
        "sessionId": sid, "prompt": [{"type": "text", "text": "wait"}]}), on_update=on_update2, timeout=60)
    waited = time.time() - started[0] if started else -1
    check("a canceled turn ends at once, not at the tool timeout",
          resp.get("result", {}).get("stopReason") == "cancelled" and 0 <= waited < 10,
          f"resp={resp} waited={waited:.1f}s")
    time.sleep(0.5)
    got2, calls2 = cancels()
    new = got2[len(got):]
    check("  and the server is told the call is withdrawn",
          len(new) == 1 and new[0][0] in calls2 and "canceled" in new[0][1], f"cancels={new}")

    agent.close()

    # 3. A server that exits mid-call: the notice for the timed-out call goes to a closed pipe.
    dying_path = os.path.join(work, "dying-config.json")
    with open(dying_path, "w") as f:
        json.dump({"servers": [{"name": "dying", "command": sys.executable,
                                "args": [os.path.abspath("tools/hanging_mcp_server.py"),
                                         os.path.join(work, "dying.jsonl"), "--exit-on-call"]}]}, f)
    agent = Agent([agent_bin, "acp", "--backend", "openai",
                   "--base-url", f"http://127.0.0.1:{PORT}/v1",
                   "--mcp-config", dying_path, "--tool-timeout", "2"])
    agent.await_response(agent.send("initialize", {"protocolVersion": 1}))
    sid = agent.await_response(agent.send("session/new", {"cwd": "/tmp"}))["result"]["sessionId"]
    scripted.script.clear()
    scripted.script.append(scripted.tool_call_response("wait", {}))
    finished.clear()
    try:
        resp = agent.await_response(agent.send("session/prompt", {
            "sessionId": sid, "prompt": [{"type": "text", "text": "wait"}]}), on_update=on_update, timeout=30)
    except (TimeoutError, BrokenPipeError) as exc:
        resp = {"error": repr(exc)}
    time.sleep(0.5)
    check("a server that dies mid-call does not end the agent",
          resp.get("result", {}).get("stopReason") == "end_turn" and agent.p.poll() is None,
          f"resp={resp} exit={agent.p.poll()}")

    agent.close()

    # 4. A large answer is read whole and quickly, and the call completes.
    def server_config(tag, *mode):
        path = os.path.join(work, f"{tag}-config.json")
        with open(path, "w") as f:
            json.dump({"servers": [{"name": tag, "command": sys.executable,
                                    "args": [os.path.abspath("tools/hanging_mcp_server.py"),
                                             os.path.join(work, f"{tag}.jsonl"), *mode]}]}, f)
        return path

    def logged_agent(config, log, timeout):
        # stderr to a file, so the agent's own log lines can be checked.
        return Agent(["/bin/sh", "-c", 'log="$1"; shift; exec "$@" 2>>"$log"', "sh", log,
                      agent_bin, "acp", "--backend", "openai",
                      "--base-url", f"http://127.0.0.1:{PORT}/v1",
                      "--mcp-config", config, "--tool-timeout", str(timeout)])

    stderr_log = os.path.join(work, "agent-stderr.log")
    agent = logged_agent(server_config("big", "--answer-bytes", str(8 << 20)), stderr_log, 60)
    agent.await_response(agent.send("initialize", {"protocolVersion": 1}))
    sid = agent.await_response(agent.send("session/new", {"cwd": "/tmp"}))["result"]["sessionId"]
    scripted.script.clear()
    scripted.script.append(scripted.tool_call_response("wait", {}))
    finished.clear()
    start = time.time()
    resp = agent.await_response(agent.send("session/prompt", {
        "sessionId": sid, "prompt": [{"type": "text", "text": "wait"}]}), on_update=on_update, timeout=60)
    elapsed = time.time() - start
    status = finished[-1].get("status") if finished else None
    out = content_text(finished[-1].get("content")) if finished else ""
    check("an 8 MiB answer completes the call within seconds",
          status == "completed" and out.startswith("yyyy") and elapsed < 10,
          f"status={status} out={out[:40]!r} elapsed={elapsed:.1f}s")
    agent.close()

    # 5. A server that never ends its message is stopped at the cap, and the call fails at once.
    flood_log = os.path.join(work, "flood.jsonl")
    agent = logged_agent(server_config("flood", "--flood"), stderr_log, 60)
    agent.await_response(agent.send("initialize", {"protocolVersion": 1}))
    sid = agent.await_response(agent.send("session/new", {"cwd": "/tmp"}))["result"]["sessionId"]
    scripted.script.clear()
    scripted.script.append(scripted.tool_call_response("wait", {}))
    finished.clear()
    start = time.time()
    resp = agent.await_response(agent.send("session/prompt", {
        "sessionId": sid, "prompt": [{"type": "text", "text": "wait"}]}), on_update=on_update, timeout=60)
    elapsed = time.time() - start
    out = content_text(finished[-1].get("content")) if finished else ""
    time.sleep(0.5)
    with open(stderr_log) as f:
        logged = f.read()
    check("a message past 64 MiB stops the server, and says so",
          "flood: a message passed 64 MiB; stopping the server" in logged, logged[-300:])
    check("  the call fails long before the tool timeout, saying why, and the turn goes on",
          finished and finished[-1].get("status") == "failed" and elapsed < 30
          and "a message larger than 64 MiB" in out
          and resp.get("result", {}).get("stopReason") == "end_turn",
          f"out={out[:80]!r} elapsed={elapsed:.1f}s resp={str(resp)[:120]}")
    check("  and the agent is still running", agent.p.poll() is None, f"exit={agent.p.poll()}")
    agent.close()

    server.shutdown()
    print(f"\n{'ALL PASS' if fails == 0 else str(fails) + ' FAILED'}")
    sys.exit(fails)


if __name__ == "__main__":
    main()
