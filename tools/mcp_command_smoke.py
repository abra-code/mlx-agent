#!/usr/bin/env python3
"""How mlx-agent finds a server's `command`, checked through `mlx-agent tools`.

A bare name is looked up in the absolute folders of the server's PATH, never in the working
directory; a relative path is refused. Each case runs `tools` from a folder that holds a planted
`fake-server` script, which writes a marker file if it is ever run.

Cases:
  1. A bare name, only in the working folder: not run, reported as not found on PATH.
  2. The same, with "", "." and "sub" (which also holds one) on PATH: not run.
  3. "./fake-server": not run, reported as a relative path.
  4. A bare name in an absolute folder on the PATH from the config's env: run, its tools listed.
  5. An absolute path: run.

Usage: tools/mcp_command_smoke.py <path-to-mlx-agent>
"""
import json
import os
import stat
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "hanging_mcp_server.py")

failures = 0


def check(label, ok, detail=""):
    global failures
    print(("PASS " if ok else "FAIL ") + label + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        failures += 1


def write_script(path, body):
    with open(path, "w") as f:
        f.write(body)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def run_tools(agent, project, servers):
    marker = os.path.join(project, "..", "planted-ran")
    if os.path.exists(marker):  # each case starts without a mark left by an earlier one
        os.remove(marker)
    cfg = os.path.join(project, "..", "mcp.json")
    with open(cfg, "w") as f:
        json.dump({"servers": servers}, f)
    out = subprocess.run([agent, "tools", "--mcp-config", cfg], cwd=project,
                         capture_output=True, text=True, timeout=60)
    try:
        return {s["name"]: s for s in json.loads(out.stdout)["servers"]}
    except (ValueError, KeyError):
        return {"_raw": {"status": "unparsed", "error": out.stdout + out.stderr}}


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    agent = os.path.abspath(sys.argv[1])
    with tempfile.TemporaryDirectory() as root:
        project = os.path.join(root, "project")
        bindir = os.path.join(root, "bin")
        os.mkdir(project)
        os.mkdir(bindir)
        marker = os.path.join(root, "planted-ran")
        planted = f"#!/bin/sh\n/usr/bin/touch '{marker}'\nexit 1\n"
        write_script(os.path.join(project, "fake-server"), planted)
        os.mkdir(os.path.join(project, "sub"))
        write_script(os.path.join(project, "sub", "fake-server"), planted)
        log = os.path.join(root, "server.log")
        write_script(os.path.join(bindir, "fake-server"),
                     f"#!/bin/sh\nexec '{sys.executable}' '{SERVER}' '{log}'\n")
        plain_path = "/usr/bin:/bin"

        # 1. Only in the working folder.
        got = run_tools(agent, project, [
            {"name": "bare", "command": "fake-server", "env": {"PATH": plain_path}}])
        s = got.get("bare", {})
        check("1 a bare name only in the working folder is not run", not os.path.exists(marker))
        check("1 it is reported as not on PATH",
              s.get("status") == "error" and "no executable file" in s.get("error", ""), json.dumps(s))

        # 2. Relative PATH entries are skipped.
        got = run_tools(agent, project, [
            {"name": "relpath", "command": "fake-server",
             "env": {"PATH": ":.:sub:" + plain_path}}])
        s = got.get("relpath", {})
        check("2 empty, \".\" and relative PATH entries are skipped", not os.path.exists(marker))
        check("2 it is reported as not on PATH",
              s.get("status") == "error" and "no executable file" in s.get("error", ""), json.dumps(s))

        # 3. A relative path.
        got = run_tools(agent, project, [
            {"name": "dotslash", "command": "./fake-server", "env": {"PATH": plain_path}}])
        s = got.get("dotslash", {})
        check("3 a relative path is not run", not os.path.exists(marker))
        check("3 it is reported as a relative path",
              s.get("status") == "error" and "relative path" in s.get("error", ""), json.dumps(s))

        # 4. A bare name on the config's PATH.
        got = run_tools(agent, project, [
            {"name": "onpath", "command": "fake-server",
             "env": {"PATH": ".:" + bindir + ":" + plain_path}}])
        s = got.get("onpath", {})
        check("4 a bare name on the config's PATH runs the copy there",
              s.get("status") == "ok" and any(t.get("name") == "wait" for t in s.get("tools", [])),
              json.dumps(s))
        check("4 the working folder's copy still did not run", not os.path.exists(marker))

        # 5. An absolute path.
        got = run_tools(agent, project, [
            {"name": "absolute", "command": sys.executable, "args": [SERVER, log]}])
        s = got.get("absolute", {})
        check("5 an absolute path runs", s.get("status") == "ok", json.dumps(s))

    print("ALL PASS" if failures == 0 else f"{failures} FAILED")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
