#!/usr/bin/env python3
"""A minimal MCP server over stdio whose one tool, "wait", never answers.

Every message it receives is appended, one JSON object per line, to the file named by its first
argument, so a test can see whether the client withdrew the call (notifications/cancelled).
With --exit-on-call as its second argument it exits instead, as a server that dies mid-call.
Used by tools/mcp_cancel_smoke.py. Standard library only.
"""

import json
import sys


def main():
    log_path = sys.argv[1]
    exit_on_call = sys.argv[2:3] == ["--exit-on-call"]
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        with open(log_path, "a") as log:
            log.write(line + "\n")
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        method = msg.get("method")
        if "id" not in msg or method is None:
            continue  # a notification, or a response to us: nothing to answer
        if method == "initialize":
            result = {"protocolVersion": msg.get("params", {}).get("protocolVersion", "2025-06-18"),
                      "capabilities": {"tools": {}},
                      "serverInfo": {"name": "hanging", "version": "1"}}
        elif method == "tools/list":
            result = {"tools": [{"name": "wait", "description": "Waits.",
                                 "inputSchema": {"type": "object", "properties": {}}}]}
        elif method == "tools/call":
            if exit_on_call:
                sys.exit(0)
            continue  # never answered
        else:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"],
                                         "error": {"code": -32601, "message": "not found"}}) + "\n")
            sys.stdout.flush()
            continue
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
