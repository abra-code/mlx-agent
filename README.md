# mlx-agent

Native Swift local-LLM agent built on Apple's first-party
[`mlx-swift-lm`](https://github.com/ml-explore/mlx-swift-lm). It speaks
[ACP](https://agentclientprotocol.com) (Agent Client Protocol) over stdio to a UI and
[MCP](https://modelcontextprotocol.io) over stdio to tools: a UI drives it with
`session/prompt`, and in agent mode it runs a tool loop against MCP servers with a
permission gate before any mutating tool.

## Modes

```
mlx-agent acp       [--backend mlx|openai|foundation] [--model <dir> | --base-url <url>]
                    [--mcp-config <json>] [--mode chat|agent] [guardrails]
mlx-agent oneshot   [--backend mlx|openai|foundation] [--model <dir> | --base-url <url>]
                    --prompt <text> [--mcp-config <json>]
                    [--auto-permission allow|deny] [guardrails]
mlx-agent chat      [--model <dir>] --prompt <text>
mlx-agent map       [--backend mlx|openai] [--model <dir> | --base-url <url>]
                    --spool <dir> [--extra-eos-token <t>] [gen flags]
mlx-agent tools     --mcp-config <json>
mlx-agent digest    [--backend mlx|openai|foundation] [--model <dir> | --base-url <url>]
                    [--in <file>] [--out <file>] [--render]
                    [--keep-recent <n>] [--max-digest-tokens <n>]
mlx-agent gate      [--model <dir>]
mlx-agent bench     --model <dir> [--prompt-tokens <n>] [--gen-tokens <n>] [--runs <n>]
                    [--prefill-step <n>]
mlx-agent fm-check  [--test-prompt [<text>]]
mlx-agent --version
```

- **acp** - ACP server over stdio (chat + agentic tools). See below.
- **oneshot** - run one agent turn and print it; non-interactive, for scripts and tests.
  `--auto-permission` answers the permission gate (default `deny`).
- **chat** - load a model and stream a single completion.
- **map** - long-lived, spool-driven map over document chunks. See below.
- **tools** - launch the `--mcp-config` servers and dump their tool surface as JSON, no
  model load; for inspecting exactly what schemas the model would see.
- **digest** - summarize a saved transcript into a session digest, offline. Input is the same wire
  shape as `session/prime`'s `messages` (stdin or `--in`); output is the digest as JSON, or with
  `--render` the preamble text that would actually be primed. Here `--backend` names the
  SUMMARIZER, since no session is involved. Exit 0 condensed, 3 not condensed with a reason on
  stderr (a fallback, not a crash), 2 usage. See
  [`docs/session-digest.md`](docs/session-digest.md).
- **gate** - a self-contained tool-calling correctness check (a handful of fixed cases),
  useful to catch a regression in the underlying engine without the full ACP stack.
- **bench** - inference speed benchmark using the methodology of Apple's M5 MLX post
  (machinelearning.apple.com/research/exploring-llms-mlx-m5): a 4096-token prompt, 128
  generated tokens, warmup plus 3 timed runs; reports TTFT, prefill tok/s, generation
  tok/s, and peak GPU memory, plus a `RESULT_JSON:` line for machine comparison.
  `tools/bench_reference.sh` wraps it with the reference model (Qwen3-8B-4bit) for
  running across machines. Numbers are only comparable on AC power on a COOL machine:
  a fanless Air throttles the GPU by ~40% for minutes after a sustained CPU load
  (e.g. a build).

- **fm-check** - report whether Apple's on-device system model is usable on this machine:
  availability, context size and language support. Loads no MLX model and reads no config, so it
  is safe on a machine with nothing installed. Bare, it does NOT generate - that is the cheap
  answer (~0.05s), for gating a menu. `--test-prompt` adds one real generation, which is the only
  way to catch a model that reports ready and fails on first use; give it text, or leave it bare
  for the built-in probe. Exit 0 means usable, worth what the mode is worth. The `RESULT_JSON:`
  line carries a stable `reason` code to branch on and a `probe` field saying which question was
  answered. It is a cheap GATE either way and does not prove GUIDED generation works; a caller
  that wants that follows it with `mlx-agent digest --backend foundation`, which is the expensive
  half. See [`docs/foundation-models.md`](docs/foundation-models.md).

- **--version** - print `mlx-agent <version>` and exit 0 (`-version` and a bare `version`
  are accepted too). Loads no model and reads no config, so it doubles as a liveness probe
  on a deployed, codesigned binary. The version is one constant
  (`Sources/mlx-agent/Version.swift`) shared with the ACP `initialize` reply's
  `agentInfo.version` and the MCP client identity, so all three cannot drift.

Guardrails (`acp` and `oneshot`): `--max-tool-iters <n>` (0, no cap), `--tool-timeout <sec>`
(60), `--tool-result-bytes <n>` (32768), `--keep-control-tokens` (local tool results keep
chat-template control tokens unbroken; see [docs/mcp-config.md](docs/mcp-config.md)). A model
that loops - the same tool calls getting the same results, many rounds in a row - is stopped
whatever the cap.

### Backends (`--backend`, default `mlx`)

| | `mlx` | `openai` | `foundation` |
| --- | --- | --- | --- |
| What runs the model | in-process mlx-swift-lm | a separately-launched llama-server | macOS itself (Apple Foundation Models) |
| Selected by | `--model <dir>` (safetensors) | `--base-url <url>` | nothing - the model is the OS's |
| Weights resident | yes, ours | yes, llama-server's | none of ours |
| Context window | the model's, read from `config.json` | the server's, not visible from here | 4096 tokens |
| Tool calling | yes | yes | yes, but definitions come out of the 4096 tokens - a handful of tools, not a registry |
| Model switchable at runtime | yes (`session/set_config_option`) | no, restart the server to change models | no, there is one |
| Idle unload | yes, `--idle-unload-seconds` | llama-server does its own | nothing to unload |
| RAM gate | yes | skipped | skipped |
| Modes | `acp` `oneshot` `map` `digest` | `acp` `oneshot` `map` `digest` | `acp` `oneshot` `digest` |
| Requires | a downloaded model | a running server | macOS 26 + Apple Intelligence |

`mlx` is the default and the one everything else is measured against. `openai` exists for gguf
models and for keeping the weights in a process this one does not own (see the map section for the
tradeoffs - they apply to every mode). `foundation` needs no download, no server and no memory
budget, which makes it the answer to "this Mac has no model installed yet" and to short bounded
work - on the understanding that it is a ~3B model with a 4096-token window and no tools. Check a
machine with `mlx-agent fm-check`, and see
[`docs/foundation-models.md`](docs/foundation-models.md) for what it can and cannot do.

Idle unload (`acp` and `map`, MLX backend only): `--idle-unload-seconds <sec>` (default
600, `0` disables) unloads the resident weights after that much idle time and reloads them
on the next request, mirroring llama-server's `--sleep-idle-seconds`. Ignored on the
openai backend, where llama-server does its own idle sleep.

### System prompt and generation flags (`acp`, `oneshot`, `chat`)

`--system-prompt <text>` overrides the default helpful-assistant system prompt. An
explicitly empty value (`--system-prompt ""`) prepends **no** system message at all - the
mode a translator wants, where the whole instruction is composed into the user turn and a
stray system prefix would only pollute the request.

The generation flags overlay each mode's built-in defaults; a flag left unset keeps that
mode's long-standing value. The defaults differ by mode:

| flag | `acp` | `oneshot` | `chat` |
|---|---|---|---|
| `--temperature <f>` - sampling temperature; `0` = greedy/deterministic | `0.7` | `0` | `0` |
| `--max-new-tokens <n>` - cap on tokens generated per turn | `4096` | `4096` | `1024` |
| `--top-p <f>` - nucleus sampling cutoff, `0 < p <= 1` | `1.0` (off) | `1.0` (off) | `1.0` (off) |
| `--seed <n>` - RNG seed (inert at `temperature 0`, where argmax has no RNG) | unset | unset | unset |
| `--repetition-penalty <f>` - penalize repeats; `~1.1` curbs greedy loops | unset (off) | unset (off) | unset (off) |

For example, a deterministic translation server that carries its instruction in the user
turn runs as `mlx-agent acp --system-prompt "" --temperature 0 --max-new-tokens 2048`.

### Extra stop tokens (`--extra-eos-token`, all model-loading modes)

`--extra-eos-token <token>` (repeatable) unions a token into the model's generation stop
set at load time, without editing the downloaded model files. It exists because some
converted checkpoints ship a `generation_config.json` with a broken/omitted `eos_token_id`
- e.g. an instruction-tuned Gemma conversion that emits `<end_of_turn>` (id 106) to end a
turn but never lists it as EOS, so generation runs to `--max-new-tokens` every time.
Passing `--extra-eos-token "<end_of_turn>"` restores a clean stop. Harmless if the model's
stop set is already correct (a set union). Implemented by carrying the token through
`ModelConfiguration.extraEOSTokens`, which the engine converts to a token id and adds to
the stop set at generation time.

### Map server (`map`)

A long-lived, file-spool-driven **map over document chunks**: it loads the model once, then
applies one prompt independently to each chunk of a long input dropped into a spool
directory - `map(f, chunks)`, where `f` is a per-chunk LLM call. Each chunk generates with a
fresh cache (stateless, no cross-chunk context), so the operation is element-wise and
order-independent. Translation, proofreading, rewriting, redaction, normalization,
per-chunk classification/extraction, and the map phase of map-reduce summarization are all
just different **message templates** - the task lives in the job, not in the agent.

Unlike the other modes it **bypasses `ChatSession`** (whose message content must be a plain
`String`) and drives generation directly, so a job can carry **structured content** - e.g. a
translation template's `{type, source_lang_code, target_lang_code, text}` - and render it
against the model's own unmodified chat template.

```
mlx-agent map --backend mlx    --model <dir>    --spool <dir> [--extra-eos-token <t>] [gen flags]
mlx-agent map --backend openai --base-url <url> --spool <dir> [gen flags]
```

`--backend` (default `mlx`) picks the engine, and BOTH serve the identical spool protocol below -
a producer cannot tell which one answered except by speed. `mlx` (the default) loads a local
safetensors `--model` in-process (RAM-gated, with idle-unload). `openai` serves the spool from a
**separately-launched llama-server** addressed by `--base-url` (its OpenAI-compatible root, e.g.
`http://127.0.0.1:8188/v1`): no weights are loaded here, so there is no RAM gate and no idle-unload
(llama-server does its own idle sleep). The server owns templating - `messages` jobs post the array
to `/chat/completions` as-is (run llama-server with `--jinja`), and `prompt` jobs are tokenized via
`/tokenize` honoring `add_special_tokens` exactly, then generated via `/completion` from the token
ids. `--backend mlx` requires `--model`; `--backend openai` requires `--base-url`.

The job carries a template with a `{{chunk}}` placeholder - either chat **`messages`**
(rendered through the model's own chat template) or a raw completion **`prompt`** for models
that ship no chat template and are prompted as plain completions (e.g. MT models like
MiLMMT-46 or Seed-X). Per chunk the server substitutes the chunk text for `{{chunk}}` (for
`messages` at the parsed-object level, so no escaping is needed), tokenizes, and generates.
Two output modes:

- **stitch** (default) - reassemble the per-chunk outputs into one document, preserving the
  verbatim inter-chunk separators. For text->text transforms (translate, proofread, rewrite,
  redact, normalize) where the result is a new version of the same document.
- **collect** - emit one record per chunk instead of stitching. For text->data maps
  (classify, tag, extract) or when the caller does its own reduce/reassembly (e.g.
  map-reduce summarization).

A stitch job may also carry a **`reduce`** template (`{"messages": [...]}` or `{"prompt":
"..."}`, the same shapes as the job's own; a reduce `prompt` takes its own
`add_special_tokens`) to make it a map-reduce with ONE output, such as a summary of a document
of any length. When the text fits in one chunk, the reduce template runs on it directly.
Otherwise every chunk goes through the job's own (map) template ("summarize this part"), the
outputs are joined with blank lines, and the joined text goes round again:
through the reduce template once it fits in one chunk ("summarize these part summaries"),
through another map round while it does not (at most 4 rounds). `result.txt` is written once,
with the final output, and `chunk`/`total` in `status.json` count every generation, the final
reduce included.

Spool protocol (writes are atomic - temp file + rename - except the append-only jsonl):

- **in** `job.json` - `{"epoch": N, "text": "...", "budget_tokens": 1200, "output":
  "stitch"|"collect", "messages": [ <chat messages, with "{{chunk}}" somewhere> ]}` - or, in
  place of `messages`, `"prompt": "<completion prompt with {{chunk}}>"` plus an optional
  `"add_special_tokens": true|false` (default `true`; whether the tokenizer wraps the prompt
  in BOS/EOS, mirroring HF - exactly one of `messages`/`prompt` must be present).
  Producers write it via atomic rename; a new job is one with a higher `epoch`.
  `budget_tokens` (default 1200) caps the per-chunk source token count. In place of inline
  `text`, a job may set `"text_file": "<name>"` to read the source from that file in the spool
  dir (basename only) - handy for a shell producer avoiding JSON-encoding, and for large inputs.
  An optional `"reduce": {...}` (stitch only) makes the job a map-reduce, as described above.
- **in** `stop` - an empty flag file; requests cancellation of the current job. Checked
  between chunks and during generation (an in-flight chunk is canceled).
- **out** `status.json` - `{"state": loading|ready|mapping|done|cancelled|error, "epoch": N,
  "chunk": k, "total": N, "message": "..."}`, plus optional progress fields while mapping
  (`tok_per_sec`, `tokens_done`, `tokens_total`, `eta_sec`).
- **out** `result.txt` (stitch) - the accumulated stitched output so far (grows per chunk); with
  `reduce`, only the final output, written once at the end.
- **out** `results.jsonl` (collect) - one `{"index", "source", "output", "sep"}` object per
  line, appended as each chunk finishes. `concat(source + sep)` over the records reproduces
  the input, so a caller can reassemble or align outputs itself.

The source is chunked with the **real tokenizer** (token-accurate) on paragraph then
sentence boundaries, hard-splitting only pathological runs; inter-chunk separators are
preserved verbatim so paragraph structure at chunk boundaries survives exactly. The server
exits when the spool directory disappears (owner quit) or stdin hits EOF (parent death).

**Example - a deterministic translator** (the canonical stitch instantiation): write a
`job.json` with

```json
{"epoch": 1, "text": "...", "output": "stitch",
 "messages": [{"role": "user",
   "content": [{"type": "text", "source_lang_code": "de", "target_lang_code": "en",
                "text": "{{chunk}}"}]}]}
```

against `mlx-agent map --model <dir> --spool <dir> --extra-eos-token "<end_of_turn>"
--temperature 0 --max-new-tokens 2048`. A string-content instruct model instead takes e.g.
`"messages": [{"role": "user", "content": "Correct the grammar; output only the corrected
text:\n\n{{chunk}}"}]`. A completion-prompted MT model (no chat template) takes a raw
prompt, e.g. MiLMMT-46 per its model card:

```json
{"epoch": 1, "text": "...", "output": "stitch", "add_special_tokens": false,
 "prompt": "Translate this from German to English:\nGerman: {{chunk}}\nEnglish:"}
```

**Example - the openai backend** (a llama-server-served gguf): launch the server, then point the
broker at it. The same `job.json` shapes above work unchanged (`messages` -> `/chat/completions`,
`prompt` -> `/tokenize` + `/completion`):

```
llama-server --model <model.gguf> --host 127.0.0.1 --port 8188 --jinja &
mlx-agent map --backend openai --base-url http://127.0.0.1:8188/v1 --spool <dir> \
  --temperature 0 --max-new-tokens 2048
```

`tools/map_openai_smoke.py <mlx-agent> --base-url <url>` exercises this path (messages, prompt, and
mid-generation cancellation) against a running server.

### ACP server (`acp`)

Newline-delimited JSON-RPC 2.0 over stdin/stdout. Implements `initialize`, `session/new`
(`configOptions` is always empty - see below), `session/prompt` (streams
`agent_message_chunk` and, for thinking models, `agent_thought_chunk`, split out by
mlx-swift-lm or llama-server, or out of inline `<think></think>`), `session/cancel`,
`session/set_config_option` (switches the model),
and `session/prime` (replaces the session context with a supplied transcript for
resume/fresh flows - see [`docs/session-prime.md`](docs/session-prime.md)).
One backend per process; the MLX path's KV cache persists across prompts. All logging is on
stderr; stdout is JSON-RPC only.

**Nothing is advertised in `configOptions`, so no client renders a picker.** `model` and
`mode` both remain settable over the wire, and `--model` / `--mode` still work; only the
affordances are gone. Both decisions belong to the host: agentic-ness is fixed at spawn by
whether `--mcp-config` was passed, and the model is the host's to choose - it owns the
picker that knows about every engine, the tools choice that goes with a model, RAM
headroom, and the window's identity. An agent-side control for either could only disagree
with the host, and (for the model) switch it without the host ever knowing.

In agent mode a prompt runs the tool loop: it streams `tool_call` / `tool_call_update` /
`usage_update`, and sends `session/request_permission` before any gated tool. That request
offers ACP's standard four options (`allow_once`, `allow_always`, `reject_once`,
`reject_always`); an `always` choice is remembered for the rest of the SESSION and
short-circuits the round-trip, so no further request reaches the client for that tool. The
memory is per exposed tool name, is never persisted, and is cleared by `session/new`.

Smoke-test the chat path without a UI:

```
python3 tools/acp_smoke.py build/Build/Products/Debug/mlx-agent
```

`tools/acp_tool_leak.py` covers what `acp_smoke.py` structurally cannot: it drives a turn
that CALLS A TOOL and asserts no raw model markers (harmony `<|channel|>...`, `<think>`,
Gemma 4's `<|channel>` / `<channel|>`) reach the visible message. All three regressions it
guards only manifest across a tool call, so they are invisible to a chat-only run.

Run it BOTH ways. The two backends get reasoning split out by different code - llama-server
into `reasoning_content`, mlx-swift-lm into `Generation.reasoning` - and it used to hardcode
`--backend openai`, which is why a Gemma 4 leak on the native MLX path (the one the apps use
for safetensors models) once went unseen.

```
python3 tools/acp_tool_leak.py build/Build/Products/Debug/mlx-agent \
  --backend openai --base-url http://127.0.0.1:8080/v1 --mcp-config /path/to/mcp-config.json

python3 tools/acp_tool_leak.py build/Build/Products/Debug/mlx-agent \
  --backend mlx --model /path/to/gemma-4-12B-it-MLX-8bit --mcp-config /path/to/mcp-config.json \
  --no-expect-thought
```

`--no-expect-thought` is needed for Gemma 4 with thinking off: it emits an EMPTY thought
channel, so "some reasoning was captured" is not a fair check. The flag stays on by default
because for gpt-oss an empty thought means reasoning was swallowed into the message.

### Tools (agent mode)

Pass `--mcp-config <path>` to connect to one or more MCP stdio servers and expose their
tools to the model. The config format is documented in
[`docs/mcp-config.md`](docs/mcp-config.md) with an example in
[`Examples/mcp-config.example.json`](Examples/mcp-config.example.json). Tools listed in a
server's `gatedTools` require user permission before each call; all others dispatch
directly. "Each call" is the default: the user can answer `allow_always` / `reject_always`
to settle a tool for the rest of the session. The decision is keyed on the tool name and
never on paths - where a tool may act is the sandbox's question, not this gate's.

### Confining the engine (`--sandbox-profile`)

`--sandbox-profile <json>` applies a macOS sandbox profile to mlx-agent itself, before a model
or a prompt is read: the folders it may read or write, the programs it may start, the local
ports it may connect to, and the GPU. It covers the MCP servers it starts too. See
[`docs/sandbox.md`](docs/sandbox.md).

In ACP mode, `SIGHUP` reloads the MCP servers from the config file without ending the session
(see [`docs/mcp-config.md`](docs/mcp-config.md)).

## Building (Xcode project, generated by XcodeGen)

MLX's Metal shaders CANNOT be compiled by SwiftPM's command line. `swift build`
links a binary that aborts at runtime with "Failed to load the default metallib".
The build must go through `xcodebuild`, which compiles the shaders into
`mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib` next to the binary.

Since the build has to be xcodebuild anyway, **`project.yml` is the single source of
truth** - targets, dependencies, pins and settings. There is no `Package.swift`: a
package plus a project meant two dependency graphs and two `Package.resolved` files
that could silently drift apart. `mlx-agent.xcodeproj` is generated from `project.yml`
and **is committed** (it carries the shared schemes and the resolved pins).

One-time setup on Xcode 26 (the Metal compiler is a separate component):

```
xcodebuild -downloadComponent MetalToolchain     # ~688 MB, once per machine
brew install xcodegen                            # only to regenerate the project
```

After editing `project.yml`, regenerate and commit the result:

```
xcodegen generate
```

Build:

```
xcodebuild -project mlx-agent.xcodeproj -scheme mlx-agent \
  -destination 'platform=macOS,arch=arm64' -configuration Debug \
  -derivedDataPath build \
  -skipPackagePluginValidation -skipMacroValidation build
```

The `-skip...` flags trust the `CudaBuild` package plugin and the swift-syntax
macros (otherwise xcodebuild blocks on a validation prompt). The binary lands at
`build/Build/Products/Debug/mlx-agent` with the metallib bundle beside it.

Shipping builds are **Release** (`-O`, whole-module): swap `-configuration Release` into
the command above and the product lands in `build/Build/Products/Release` instead. That is
what Cadabra's `update-cadabra.sh` builds and embeds - Debug is for iterating
here, and is what the scheme's run/test actions still use.

Run:

```
cd build/Build/Products/Debug && ./mlx-agent gate
```

Tests (`Chunking` + `AgentText` - no MLX, no Metal, ~0.01s):

```
xcodebuild -project mlx-agent.xcodeproj -scheme UnitTests \
  -destination 'platform=macOS,arch=arm64' \
  -skipPackagePluginValidation -skipMacroValidation test
```

Both are Foundation-only libraries, deliberately kept OUT of the MLX-linking `mlx-agent`
target so their logic is testable without a Metal build. That is the bar for putting pure
logic in its own target: `ThinkSplitter` lived in `ACPServer.swift`, was therefore
untestable in seconds, and shipped a bug for it. Anything that does not need MLX belongs
in a library target with tests.

### Code coverage

Building with code coverage OFF. Details: [`docs/code-coverage.md`](docs/code-coverage.md).

## Dependency pins

The pin list and the rationale for each: [`docs/dependency-pins.md`](docs/dependency-pins.md).
