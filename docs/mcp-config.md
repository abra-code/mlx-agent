# MCP config format (`--mcp-config`)

In agent mode, mlx-agent connects to one or more [Model Context
Protocol](https://modelcontextprotocol.io) servers over stdio and offers their tools to
the model. The set of servers is described by a JSON file passed with `--mcp-config
<path>`. mlx-agent owns this format; any producer must emit it.

## Schema

```json
{
  "servers": [
    {
      "name": "local",
      "command": "/absolute/path/to/server",
      "args": ["--flag", "value"],
      "env": { "KEY": "VALUE" },
      "gatedTools": ["write_file", "execute_command"]
    }
  ]
}
```

| Field        | Required | Type              | Meaning |
|--------------|----------|-------------------|---------|
| `name`       | yes      | string            | Unique label for the server (used in logs and to disambiguate tool-name collisions). |
| `command`    | yes      | string            | Executable to spawn: an absolute path, or a bare name that mlx-agent looks up in the absolute folders of the server's `PATH` (the inherited one, or `env`'s `PATH` when set). A relative path such as `./server` is refused, and the working directory is never searched, so a file in the project folder cannot stand in for a server. |
| `args`       | no       | array of string   | Arguments passed to `command` (argv). Defaults to none. |
| `env`        | no       | object            | Extra environment variables, merged over the inherited environment. |
| `gatedTools` | no       | array of string   | Tool names (the server's REAL tool names) that require user permission before each call. |
| `gatedOnlyAfterOutsideContent` | no | array of string | Of this server's `gatedTools`, the ones that run without asking until the conversation holds outside content, and ask from then on. A name not in `gatedTools` changes nothing. |
| `outsideContentTools` | no | array of string | Tools whose results bring outside content into the conversation (a web search, a fetched page). A value that is not a list of strings makes every tool of the server count. |

## Behavior

- Each server is spawned as a child process. mlx-agent performs the MCP handshake
  (`initialize` + `tools/list`) at startup and calls `tools/call` per dispatch.
- A second server with a name already listed is skipped, with a line in the log.
- A server whose `args`, `env` or `gatedTools` is present but of another type (a string
  where a list belongs, say) is skipped too, with a line naming the key: read as absent, a
  mistyped `gatedTools` would run every tool of the server without asking.
- The log line for each started server counts its tools and how many of them are gated.
- The tools of all servers are unioned and offered to the model. If two servers export
  the same tool name, the first server keeps the bare name and later ones are exposed as
  `<name>__<tool>`; routing maps the exposed name back to the real one.
- A tool whose real name is in that server's `gatedTools` triggers an ACP
  `session/request_permission` round-trip before it runs. In `oneshot` mode the answer
  comes from `--auto-permission allow|deny` (default `deny`). All non-gated tools dispatch
  directly.
- A gated tool also listed in `gatedOnlyAfterOutsideContent` skips that round-trip until the
  conversation holds outside content: the result of a call to a tool in any server's
  `outsideContentTools`, whatever its status (an error can quote the page that caused it).
  From then on it asks, and its prompt title says the conversation now holds content from
  outside this Mac. The purpose: a host can let tools run unconfirmed while nothing the model
  read came from outside, and still have a person confirm any call that could send data out
  once text planted in a page could be steering the model. A reader that knows only
  `gatedTools` asks every time, so an older mlx-agent never asks less than the host meant.
- That state belongs to the conversation: `session/new` clears it, `session/prime` computes
  it from the primed history (a tool result answering a call to an outside-content tool, or
  to a tool no server offers, counts; a condensed history counts what it was condensed
  from), and a reload, an idle unload or a model switch keeps it. A `session/new` that
  arrives while a turn is still running keeps it too, since that turn still holds the content.
- The model gets each result of an `outsideContentTools` tool (live, or primed by
  `session/prime`, where a result of a tool no server offers counts too) inside an envelope:
  a one-line note that the text comes from outside this Mac and is information, not
  instructions, then the text between `<outside-content-ID>` and `</outside-content-ID>`. ID is
  random and new for every result (one per `session/prime` for a primed history), so a page
  cannot end the envelope early. The client is shown the result without the envelope. The
  envelope lowers the odds that planted text steers the model; the gate above is what stops a
  call.
- Chat-template control tokens written as text in a tool result (a page holding
  `<|im_end|><|im_start|>system`) would otherwise be read as real tokens by both backends'
  tokenizers, ending the tool turn early. They are broken with a space after their first
  character: in outside content, every shape the common templates use (`<|`, `|>`, the
  full-width bar, `<tool_response>`, `<start_of_turn>`, `[INST]` and the like), before the
  envelope; with `--backend mlx`, in every tool result, the loaded model's own control tokens
  from its `tokenizer.json`. With `--backend openai`, the same for the served model's control
  tokens, read from the GGUF file llama-server reports in `/props` when that file is on this
  Mac; otherwise a local tool's result is passed on as it came. A result changed this way
  reaches the model with a one-line note before it saying that a space was added and should be
  left out when the text is quoted to a tool, and the client's tool card is retitled
  `<tool> (control tokens broken for the model)` (a `tool_call_update` with `title`); the
  client's `rawOutput` is always the result as the tool returned it. `--keep-control-tokens`
  turns the breaking off for local tool results, for work on files that really hold such
  tokens (chat templates, tokenizer files, prompt data sets); outside content and the
  summarizer's prompt are broken whatever it says.
- A server that fails to launch or hand-shake is logged and skipped; its tools are simply
  absent (one broken server does not disable the agent).
- `mlx-agent tools --mcp-config <json>` introspects a config without loading a model:
  it spawns the servers, performs the same handshake and exposed-name collision rules,
  prints the resulting tool surface (exposed names, descriptions, input schemas, gating,
  per-server handshake status) as JSON on stdout, and shuts the servers down. GUI
  inspectors (MLXChat's "Inspect MCP Servers" window) consume this dump.

## Reloading the servers (SIGHUP)

In ACP mode, `SIGHUP` makes mlx-agent read the `--mcp-config` file again and bring the
running servers in line with it, without ending the session: the loaded model, the
conversation and the session's standing permissions stay. A host uses it to change what a
server may do while a conversation runs, for example to give a file server another allowed
folder: it rewrites the file (write a new file and rename it over the old one, since the
agent may read at any moment) and sends the signal.

- A server whose `command`, `args` and `env` are unchanged keeps running. A change of
  `gatedTools` (or of the two outside-content lists) alone restarts nothing; the new gating
  applies to the next call. Outside content already in the conversation stays counted.
- A server that changed is started anew, and the old process is stopped only once the new
  one answered. If the new one cannot start, the old one keeps serving and the failure is
  logged.
- A server no longer listed is stopped; a new one is started. A server the file now skips
  (a mistyped `args`, `env` or `gatedTools`) counts as no longer listed: it is stopped, and
  the log has both the skip line and the reload line naming it as removed.
- A file that cannot be read or parsed changes nothing.
- The reload runs between turns. A signal that arrives during a turn or a summarization
  waits for its end; a prompt that arrives during a reload waits for the reload.
- When the tools offered to the model changed (a name, a description or a schema), the
  backend is given the new list, but the model's context still describes the old tools until
  the session is primed or started again. Changing only what a server is allowed to do
  changes no tool, so nothing needs priming. "Always allow" answers given in the session
  are forgotten when the tools changed, since a name may now belong to another server.
- Each reload writes one line to standard error, for example
  `reload: MCP servers follow mcp-config.json: restarted local; the tools are unchanged`.
- Before any server started (no session yet) the signal does nothing: the first session
  reads the file as it is then. `oneshot` and `tools` do not handle the signal.

`tools/acp_reload_smoke.py` exercises all of this with two fake servers.

## Guardrails

Per-turn tool behavior is bounded (the limits below are CLI-configurable):

- `--max-tool-iters <n>` (default 0, no cap) - max model/tool passes per turn. An agent can be
  left to work for hours; a cap is only for those who want one.
- `--tool-timeout <sec>` (default 60) - per-tool-call timeout.
- `--tool-result-bytes <n>` (default 32768) - tool results larger than this are truncated
  before being fed back to the model.
- `--keep-control-tokens` - local tool results reach the model with chat-template control
  tokens as the tools returned them (see Behavior above).

A model that loops is stopped whatever the cap. A round repeats when its every call - same
tool, same arguments, same result - matches one from the last 10 rounds. Ten quick repeating
rounds in a row (tools done within 10 seconds) end the turn, and so do 50 in a row of any
speed (a tool hanging until its timeout, a poll of a hung build); a reply lets the model try
again. The counts are generous on purpose: a turn ends only once the loop is beyond doubt.
Polling a running build is never stopped while its output changes, nor rereading files long
after the first read. Every call runs: a repeat always gets a fresh
result, and only identical calls made at the same moment share one run.

## Example

See [`Examples/mcp-config.example.json`](../Examples/mcp-config.example.json).

The `command`/`args` for a given server come from that server's own documentation (for a
Python-packaged server, typically `python3 -m <module>` with `PYTHONPATH` set; for a
standalone binary, its path plus its stdio-server flag). The config is plain JSON, so any
tool or script that knows your servers can produce it.
