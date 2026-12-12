#!/usr/bin/env python3
# control_token_smoke.py - a control token written as text in a tool result must reach an MLX
# model as ordinary text, not as the token.
#
# The tokenizer matches a model's control tokens anywhere in the rendered conversation, so a tool
# result holding "<|im_start|>" would otherwise open a real turn. MLXBackend breaks the model's
# own tokens in tool results (ControlTokenGuard.forModel) by putting a space after their first
# character. This test measures it by prompt size: a conversation is primed with a tool result
# holding two of the model's control tokens, and again with the same text already broken by hand.
# Both must cost the same number of tokens. The same pair as a USER message (which is not
# defused) must differ, or the measurement could not have seen the difference. With
# --keep-control-tokens the tool result must differ too: the switch turns the breaking off.
#
# The tool is get_current_time of a time server that is NOT listed in outsideContentTools, so
# the outside content envelope (which breaks its own set of shapes) plays no part.
#
# Usage: MLX_AGENT_SMOKE_MODEL=/path/to/mlx-model-dir \
#        MLX_AGENT_SMOKE_TIME_MCP=/path/to/time-mcp \
#        python3 tools/control_token_smoke.py /path/to/mlx-agent
#        (run from the repo root - it imports tools/acp_smoke.py by relative path)
# Exit code = number of failed checks; 2 when it cannot run at all.

import json
import os
import sys
import tempfile

sys.path.insert(0, "tools")
from acp_smoke import Agent


def main():
    if len(sys.argv) < 2:
        print("usage: control_token_smoke.py /path/to/mlx-agent", file=sys.stderr)
        sys.exit(2)
    model = os.environ.get("MLX_AGENT_SMOKE_MODEL", "")
    time_mcp = os.environ.get("MLX_AGENT_SMOKE_TIME_MCP", "")
    if not os.path.isfile(os.path.join(model, "tokenizer.json")) or not os.access(time_mcp, os.X_OK):
        print("set MLX_AGENT_SMOKE_MODEL to an MLX model folder with a tokenizer.json, and "
              "MLX_AGENT_SMOKE_TIME_MCP to a time-mcp executable", file=sys.stderr)
        sys.exit(2)

    with open(os.path.join(model, "tokenizer.json")) as f:
        added = json.load(f).get("added_tokens", [])
    # Tokens with a bar first: that is the shape the templates use for turns ("<|im_start|>",
    # Gemma 4's "<|turn>"), where "<pad>" or "<eos>" would test less.
    candidates = [t["content"] for t in added
                  if t.get("special") and "<" in t["content"] and len(t["content"]) >= 5]
    tokens = sorted(candidates, key=lambda c: "|" not in c)[:2]
    if len(tokens) < 2:
        print(f"{model}: fewer than two special tokens to test with", file=sys.stderr)
        sys.exit(2)
    literal = f"before {tokens[0]} middle {tokens[1]}system after"
    broken = f"before {tokens[0][0]} {tokens[0][1:]} middle {tokens[1][0]} {tokens[1][1:]}system after"
    # The agent puts this note before a tool result it changed (ControlTokenGuard.note), and adds
    # none to a result that already starts with it, so the hand-broken tool result carries it too.
    note = ("[mlx-agent: text in this tool result that matches chat-template control tokens has"
            " a space added after its first character, so it reads as plain text. The tool"
            " returned it without the space; leave the space out when quoting such text to a"
            " tool.]\n")

    cfg_path = os.path.join(tempfile.mkdtemp(prefix="control-token-"), "mcp-config.json")
    with open(cfg_path, "w") as f:
        json.dump({"servers": [{"name": "time", "command": time_mcp, "args": []}]}, f)

    agent = None
    sid = None

    def start(*extra):
        nonlocal agent, sid
        if agent:
            agent.close()
        agent = Agent([sys.argv[1], "acp", "--backend", "mlx", "--model", model,
                       "--mcp-config", cfg_path, "--temperature", "0", "--max-new-tokens", "1",
                       *extra])
        agent.await_response(agent.send("initialize", {"protocolVersion": 1}))
        sid = agent.await_response(agent.send("session/new", {"cwd": "/tmp"}))["result"]["sessionId"]

    def used(history):
        """Tokens the prompt "ok?" costs after priming `history` (one generated token included)."""
        r = agent.await_response(agent.send("session/prime", {"sessionId": sid, "messages": history}))
        if "error" in r:
            raise RuntimeError(f"prime failed: {r['error']}")
        seen = []

        def on_update(msg):
            u = (msg.get("params") or {}).get("update") or {}
            if u.get("sessionUpdate") == "usage_update":
                seen.append(u.get("used"))

        agent.await_response(
            agent.send("session/prompt",
                       {"sessionId": sid, "prompt": [{"type": "text", "text": "ok?"}]}),
            on_update=on_update, timeout=300)
        return seen[-1] if seen else None

    def as_tool(text):
        return [{"role": "user", "content": "what time is it?"},
                {"role": "assistant", "content": "",
                 "toolCalls": [{"id": "c1", "name": "get_current_time", "arguments": {}}]},
                {"role": "tool", "toolCallId": "c1", "content": text},
                {"role": "assistant", "content": "done"}]

    def as_user(text):
        return [{"role": "user", "content": text}, {"role": "assistant", "content": "done"}]

    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")
        if not ok:
            fails += 1

    try:
        start()
        user_literal, user_broken = used(as_user(literal)), used(as_user(broken))
        check("the measurement sees control tokens: in a user message they cost fewer tokens",
              None not in (user_literal, user_broken) and user_literal < user_broken,
              f"literal={user_literal} broken={user_broken} tokens={tokens}")
        tool_literal, tool_broken = used(as_tool(literal)), used(as_tool(note + broken))
        check("in a tool result they are ordinary text: the same cost as the broken text",
              None not in (tool_literal, tool_broken) and tool_literal == tool_broken,
              f"literal={tool_literal} broken={tool_broken}")
        # --keep-control-tokens: the tool result reaches the model as it came, so the literal
        # tokens are read as tokens again and the result gets no note.
        start("--keep-control-tokens")
        kept_literal, kept_broken = used(as_tool(literal)), used(as_tool(broken))
        check("with --keep-control-tokens a tool result keeps them: fewer tokens than broken",
              None not in (kept_literal, kept_broken) and kept_literal < kept_broken,
              f"literal={kept_literal} broken={kept_broken}")
    finally:
        if agent:
            agent.close()
    print(f"\n{'ALL PASS' if fails == 0 else str(fails) + ' FAILED'}")
    sys.exit(fails)


if __name__ == "__main__":
    main()
