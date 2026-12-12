// mlx-agent - native Swift ACP agent on mlx-swift-lm.
//
// CLI entry point. Modes:
//   acp      - Agent Client Protocol server over stdio (chat + agentic tools)
//   oneshot  - run one agent turn and print it (non-interactive; drives test suites)
//   chat     - load a model and stream a single completion
//   map      - long-lived, spool-driven map over document chunks (see Map.swift)
//   tools    - launch the --mcp-config servers, dump their tool surface as JSON (no model)
//   digest   - summarize a saved transcript into a session digest, offline (see DigestMode.swift)
//   gate     - built-in tool-calling correctness check (5 fixed cases)
//   bench    - inference speed benchmark (TTFT, prefill/generation tok/s; see Bench.swift)
//
// `gate` is a self-contained diagnostic: it drives ChatSession's tool machinery over a
// handful of prompts (single tool call, correct args, parallel calls, and a negative
// "must NOT call a tool" case) and reports pass/fail, so a regression in the underlying
// engine is caught without the full ACP stack.

import Foundation
import AgentText
import SandboxProfile
import MLX
import MLXLLM
import MLXLMCommon
import MLXHuggingFace
import Tokenizers

// MARK: - Defaults

// No hardcoded model path: the model directory comes from --model or the
// MLX_AGENT_MODEL environment variable (see requireModelDir).
let defaultModelDir = ProcessInfo.processInfo.environment["MLX_AGENT_MODEL"]

/// The system prompt applied when `--system-prompt` is not supplied. Passing
/// `--system-prompt ""` (an explicitly empty value) selects NO system message at all
/// (the `.system(...)` turn is skipped); passing any other text uses that text verbatim.
/// See `resolveSystemPrompt`.
let defaultSystemPrompt =
    "You are a helpful assistant. Use the provided tools when they are relevant."

// MARK: - Tool schemas (gate diagnostic)

func object(_ properties: [String: any Sendable], required: [String]) -> [String: any Sendable] {
    ["type": "object", "properties": properties, "required": required]
}

func function(_ name: String, _ description: String, _ parameters: [String: any Sendable]) -> ToolSpec {
    [
        "type": "function",
        "function": [
            "name": name,
            "description": description,
            "parameters": parameters,
        ] as [String: any Sendable],
    ]
}

func toolSpecs() -> [ToolSpec] {
    [
        function(
            "get_current_weather", "Get the current weather for a city.",
            object(
                [
                    "location": ["type": "string", "description": "City name"] as [String: any Sendable],
                    "unit": ["type": "string", "enum": ["celsius", "fahrenheit"]] as [String: any Sendable],
                ], required: ["location"])),
        function(
            "read_file", "Read a file from disk and return its contents.",
            object(["path": ["type": "string"] as [String: any Sendable]], required: ["path"])),
        function(
            "add_numbers", "Add two numbers and return the sum.",
            object(
                [
                    "a": ["type": "number"] as [String: any Sendable],
                    "b": ["type": "number"] as [String: any Sendable],
                ], required: ["a", "b"])),
    ]
}

/// Synthetic tool results so the model can complete the multi-turn follow-up.
func syntheticToolResult(for call: ToolCall) -> String {
    switch call.function.name {
    case "get_current_weather":
        return #"{"temperature": 18, "unit": "celsius", "conditions": "clear"}"#
    case "read_file":
        return #"{"content": "127.0.0.1 localhost\n::1 localhost"}"#
    case "add_numbers":
        return #"{"result": 42}"#
    default:
        return #"{"result": "OK (synthetic tool result for test)"}"#
    }
}

// MARK: - Utilities

func mib(_ bytes: Int) -> String { String(format: "%.0f MiB", Double(bytes) / 1_048_576.0) }

/// Decode a ToolCall's arguments to a plain dictionary via JSON round-trip
/// (JSONValue is Codable), so the checks below never touch its internals.
func argsDict(_ call: ToolCall) -> [String: Any] {
    guard let data = try? JSONEncoder().encode(call.function.arguments),
        let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    else { return [:] }
    return obj
}

func asNumber(_ v: Any?) -> Double? {
    if let d = v as? Double { return d }
    if let i = v as? Int { return Double(i) }
    if let s = v as? String { return Double(s) }
    if let n = v as? NSNumber { return n.doubleValue }
    return nil
}

func containsCI(_ v: Any?, _ sub: String) -> Bool {
    guard let s = v as? String else { return false }
    return s.lowercased().contains(sub.lowercased())
}

let maxToolCallsPerCase = 8  // guardrail: a misbehaving model cannot loop forever

// MARK: - RAM gate

func gib(_ bytes: Int) -> String { String(format: "%.1f GB", Double(bytes) / 1_073_741_824.0) }

/// Sum the on-disk size of every *.safetensors shard under `dir` (recursively). This is the
/// weights footprint MLX must hold resident in unified memory - the dominant term in whether a
/// model fits. Returns 0 if nothing is found (then the gate no-ops rather than guessing).
func modelWeightBytes(_ dir: URL) -> Int {
    let fm = FileManager.default
    guard let en = fm.enumerator(at: dir, includingPropertiesForKeys: [.fileSizeKey]) else { return 0 }
    var total = 0
    for case let u as URL in en where u.pathExtension == "safetensors" {
        if let sz = (try? u.resourceValues(forKeys: [.fileSizeKey]))?.fileSize { total += sz }
    }
    return total
}

/// Hard backstop that refuses a load certain to exhaust unified memory, turning a would-be
/// OOM-kill of the whole process (no error reaches the client) into a clean, actionable ACP
/// error. This is intentionally a HIGHER bar than the GUI's advisory 75% warning (which the
/// user can override with "Load Anyway"): the agent only refuses in the genuinely-doomed
/// regime, so an overridden soft-warn still loads. Fraction is `MLX_AGENT_MAX_RAM_FRACTION`
/// (default 0.90); set it to 0 (or any value >= 1) to disable the gate entirely.
func ramGate(dir: URL) throws {
    // Honor only a finite, non-negative override; NaN / negative / unparseable falls back to
    // the safe default so a fat-fingered value never silently defeats the backstop (NaN fails
    // every comparison, so it would otherwise slip through the guard below and disable the gate).
    var fraction = 0.90
    if let p = ProcessInfo.processInfo.environment["MLX_AGENT_MAX_RAM_FRACTION"].flatMap(Double.init),
        p.isFinite, p >= 0
    {
        fraction = p
    }
    guard fraction > 0, fraction < 1 else { return }  // a deliberate 0 or >=1 disables the gate

    let weights = modelWeightBytes(dir)
    guard weights > 0 else { return }  // unknown footprint: don't block on a guess

    let physical = Int(ProcessInfo.processInfo.physicalMemory)
    guard physical > 0 else { return }
    let limit = Int(Double(physical) * fraction)
    guard weights > limit else { return }

    let name = dir.lastPathComponent
    let pct = Int((fraction * 100).rounded())
    throw NSError(
        domain: "mlx-agent", code: 3,
        userInfo: [
            NSLocalizedDescriptionKey:
                "model \"\(name)\" needs ~\(gib(weights)) of weights but this Mac has "
                + "\(gib(physical)) of unified memory (load limit \(gib(limit)) at \(pct)%). "
                + "Use a smaller model or a more aggressive quantization. "
                + "Set MLX_AGENT_MAX_RAM_FRACTION to override."
        ])
}

// MARK: - Model loading

func loadModel(_ dir: String, extraEOSTokens: Set<String> = []) async throws -> ModelContainer {
    let url = URL(fileURLWithPath: dir)
    guard FileManager.default.fileExists(atPath: url.appending(component: "config.json").path) else {
        throw NSError(
            domain: "mlx-agent", code: 2,
            userInfo: [NSLocalizedDescriptionKey: "no config.json under \(dir)"])
    }
    // Refuse a load that cannot fit in unified memory before touching the engine, so the
    // failure is a clean ACP error rather than an OOM-kill of the whole process.
    try ramGate(dir: url)
    // Local-directory load: no downloader needed. We build a ResolvedModelConfiguration by
    // hand (rather than the loadContainer(from:using:) directory convenience, which hardcodes
    // empty extraEOSTokens) so a caller-supplied stop token is unioned into the generation
    // stop set at runtime - fixing a model whose generation_config.json omits one (e.g. a
    // Gemma conversion missing <end_of_turn>) WITHOUT mutating the downloaded files. The
    // tokenizer loader is the opt-in swift-transformers integration (macro -> AutoTokenizer).
    var resolved = ResolvedModelConfiguration(directory: url)
    resolved.extraEOSTokens = extraEOSTokens
    let context = try await LLMModelFactory.shared._load(
        configuration: resolved, tokenizerLoader: #huggingFaceTokenizerLoader())
    return LLMModelFactory.shared._wrap(context)
}

// MARK: - chat mode

func runChat(
    model dir: String, prompt: String, systemPrompt: String?, gen: GenConfig,
    extraEOSTokens: Set<String>
) async throws {
    FileHandle.standardError.write(Data("[mlx-agent] loading \(dir) ...\n".utf8))
    let t0 = Date()
    let container = try await loadModel(dir, extraEOSTokens: extraEOSTokens)
    let loadDt = Date().timeIntervalSince(t0)
    let afterLoad = MLX.Memory.snapshot()
    FileHandle.standardError.write(
        Data(
            "[mlx-agent] loaded in \(String(format: "%.1f", loadDt))s; active=\(mib(afterLoad.activeMemory))\n"
                .utf8))

    let session = ChatSession(
        container,
        instructions: systemPrompt,
        generateParameters: gen.apply(to: GenerateParameters(maxTokens: 1024, temperature: 0)))

    var chunkCount = 0
    let g0 = Date()
    for try await chunk in session.streamResponse(to: prompt) {
        FileHandle.standardOutput.write(Data(chunk.utf8))
        chunkCount += 1
    }
    FileHandle.standardOutput.write(Data("\n".utf8))
    let genDt = Date().timeIntervalSince(g0)
    let peak = MLX.Memory.snapshot().peakMemory
    let rate = genDt > 0 ? Double(chunkCount) / genDt : 0
    let msg =
        "[mlx-agent] \(chunkCount) chunks in \(String(format: "%.1f", genDt))s "
        + "(\(String(format: "%.1f", rate)) chunk/s); peak=\(mib(peak))\n"
    FileHandle.standardError.write(Data(msg.utf8))
}

// MARK: - gate mode (tool-calling correctness)

struct GateCase {
    let name: String
    let prompt: String
    let expectTool: String?  // nil => must NOT call a tool
    let minCalls: Int
    let check: ([String: Any]) -> String?  // returns failure reason, or nil if ok
}

func gateCases() -> [GateCase] {
    [
        GateCase(
            name: "single_weather",
            prompt: "What is the weather in Paris right now, in celsius?",
            expectTool: "get_current_weather", minCalls: 1,
            check: { a in
                if !containsCI(a["location"], "paris") { return "location != Paris (got \(a["location"] ?? "nil"))" }
                if (a["unit"] as? String) != "celsius" { return "unit != celsius (got \(a["unit"] ?? "nil"))" }
                return nil
            }),
        GateCase(
            name: "file_read",
            prompt: "Read the file at /etc/hosts and show me what is in it.",
            expectTool: "read_file", minCalls: 1,
            check: { a in
                containsCI(a["path"], "/etc/hosts") ? nil : "path !~ /etc/hosts (got \(a["path"] ?? "nil"))"
            }),
        GateCase(
            name: "numeric_args",
            prompt: "Use the tool to add 17 and 25.",
            expectTool: "add_numbers", minCalls: 1,
            check: { a in
                if asNumber(a["a"]) != 17 { return "a != 17 (got \(a["a"] ?? "nil"))" }
                if asNumber(a["b"]) != 25 { return "b != 25 (got \(a["b"] ?? "nil"))" }
                return nil
            }),
        GateCase(
            name: "no_tool_needed",
            prompt: "In one sentence, who wrote the play Hamlet?",
            expectTool: nil, minCalls: 0, check: { _ in nil }),
        GateCase(
            name: "parallel_weather",
            prompt: "Get the current weather for BOTH Paris and Tokyo.",
            expectTool: "get_current_weather", minCalls: 2, check: { _ in nil }),
    ]
}

struct CaseResult {
    let name: String
    let ok: Bool
    let note: String
    let latency: TimeInterval
}

func runOneCase(_ c: GateCase, container: ModelContainer) async -> CaseResult {
    // We drive the tool loop MANUALLY (no toolDispatch), in two explicit turns,
    // so the multi-turn completion check tests ONLY the post-tool-result turn.
    // Rationale: Qwen3 emits a <think> block BEFORE its <tool_call>; if we checked
    // the cumulative respond() output, that pre-call thinking would falsely satisfy
    // "the model produced a final answer" even if the real follow-up turn was empty.
    // Drives the SAME MLXBackend production uses. It used to drive ChatSession directly, which
    // meant this diagnostic could not see the prompt-assembly bug that made the agent re-call one
    // tool until the iteration cap - the whole class of fault it exists to catch.
    let backend = MLXBackend(
        container: container,
        instructions: defaultSystemPrompt,
        parameters: GenerateParameters(maxTokens: 2048, temperature: 0),
        tools: toolSpecs())

    let t0 = Date()

    // Turn 1: collect the tool calls the model emits. The backend surfaces them as events for
    // an external loop to dispatch, so nothing loops on our behalf here.
    var calls: [ToolCall] = []
    var turn1Text = ""
    do {
        for try await ev in backend.stream([.user(c.prompt)]) {
            if case .toolCall(let tc) = ev {
                calls.append(tc)
                if calls.count > maxToolCallsPerCase {
                    return CaseResult(
                        name: c.name, ok: false,
                        note: "exceeded max tool calls (\(maxToolCallsPerCase))",
                        latency: Date().timeIntervalSince(t0))
                }
            } else if case .message(let chunk) = ev {
                turn1Text += chunk
            }
        }
    } catch {
        return CaseResult(
            name: c.name, ok: false, note: "turn1 error: \(error.localizedDescription)",
            latency: Date().timeIntervalSince(t0))
    }

    // Case: must NOT call a tool.
    if c.expectTool == nil {
        if !calls.isEmpty {
            return CaseResult(
                name: c.name, ok: false,
                note: "FALSE POSITIVE: called \(calls[0].function.name)",
                latency: Date().timeIntervalSince(t0))
        }
        let trimmed = turn1Text.trimmingCharacters(in: .whitespacesAndNewlines)
        return CaseResult(
            name: c.name, ok: !trimmed.isEmpty,
            note: trimmed.isEmpty ? "empty answer" : "answered directly (\(trimmed.count) chars)",
            latency: Date().timeIntervalSince(t0))
    }

    // Case: expect a tool call.
    let named = calls.filter { $0.function.name == c.expectTool }
    if calls.isEmpty {
        return CaseResult(
            name: c.name, ok: false, note: "NO tool_call emitted",
            latency: Date().timeIntervalSince(t0))
    }
    if named.isEmpty {
        let got = Set(calls.map { $0.function.name }).sorted().joined(separator: ",")
        return CaseResult(
            name: c.name, ok: false, note: "wrong tool: got [\(got)], want \(c.expectTool!)",
            latency: Date().timeIntervalSince(t0))
    }
    if let reason = c.check(argsDict(named[0])) {
        return CaseResult(
            name: c.name, ok: false, note: "arg check: \(reason)",
            latency: Date().timeIntervalSince(t0))
    }
    if named.count < c.minCalls {
        return CaseResult(
            name: c.name, ok: false,
            note: "expected >=\(c.minCalls) \(c.expectTool!) calls, got \(named.count)",
            latency: Date().timeIntervalSince(t0))
    }

    // Turn 2 (multi-turn completion): feed synthetic tool results back into the
    // SAME session (KV cache preserved) and require a non-empty follow-up. Only
    // this turn's text counts - it isolates the post-tool-result answer.
    let toolMessages = calls.map { Chat.Message.tool(syntheticToolResult(for: $0), id: $0.id) }
    var turn2Text = ""
    do {
        for try await ev in backend.stream(toolMessages) {
            if case .message(let chunk) = ev { turn2Text += chunk }
        }
    } catch {
        return CaseResult(
            name: c.name, ok: false, note: "turn2 (post-tool) error: \(error.localizedDescription)",
            latency: Date().timeIntervalSince(t0))
    }
    let dt = Date().timeIntervalSince(t0)
    if turn2Text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
        return CaseResult(
            name: c.name, ok: false,
            note: "tool call emitted but post-tool turn produced no answer", latency: dt)
    }
    let parallelNote = named.count > 1 ? " [\(named.count) calls]" : ""
    return CaseResult(
        name: c.name, ok: true,
        note: "ok: \(named[0].function.name)(\(argsDict(named[0])))\(parallelNote)", latency: dt)
}

func runGate(model dir: String, extraEOSTokens: Set<String>) async throws -> Int {
    print(String(repeating: "=", count: 78))
    print("mlx-agent tool-calling gate")
    print("model  : \(dir)")
    print("engine : mlx-swift-lm 3.33.0 (MLXBackend + ToolCallProcessor)")
    print(String(repeating: "=", count: 78))

    let baseline = MLX.Memory.snapshot()
    let container = try await loadModel(dir, extraEOSTokens: extraEOSTokens)
    let afterLoad = MLX.Memory.snapshot()
    print("loaded; model active memory ~= \(mib(afterLoad.activeMemory - baseline.activeMemory))")
    print(String(repeating: "-", count: 78))

    var failures = 0
    for c in gateCases() {
        let r = await runOneCase(c, container: container)
        if !r.ok { failures += 1 }
        let status = r.ok ? "PASS" : "FAIL"
        print(String(format: "[%@] %-16@ %6.2fs  %@", status, r.name as NSString, r.latency, r.note))
    }

    let peak = MLX.Memory.snapshot().peakMemory
    print(String(repeating: "-", count: 78))
    print(
        "\(gateCases().count - failures)/\(gateCases().count) passed;  "
            + "peak GPU memory (full run, load + all cases) = \(mib(peak))")
    print(
        "gate bar: \(gateCases().count)/\(gateCases().count). "
            + (failures == 0 ? "GATE PASSED." : "GATE NOT MET - see failures above."))
    return failures
}

// MARK: - oneshot mode (non-interactive single turn)

/// Console delegate: streams the assistant answer to stdout, everything else (thoughts,
/// tool calls, usage) to stderr, and answers the permission gate from `--auto-permission`.
final class ConsoleAgentDelegate: AgentDelegate, @unchecked Sendable {
    let autoPermission: PermissionOutcome
    init(autoPermission: PermissionOutcome) { self.autoPermission = autoPermission }

    private func err(_ s: String) { FileHandle.standardError.write(Data(s.utf8)) }

    func agentEmitText(kind: ThinkSplitter.Kind, _ text: String) {
        switch kind {
        case .message: FileHandle.standardOutput.write(Data(text.utf8))
        case .thought: err(text)  // reasoning to stderr; stdout stays the final answer
        }
    }
    func agentToolCallStarted(id: String, title: String, kind: String, rawInput: String) {
        err("\n[tool_call] \(title) (\(kind))\n\(rawInput)\n")
    }
    func agentToolCallProgress(id: String) { err("[tool_call] running...\n") }
    func agentToolCallFinished(id: String, status: String, output: String) {
        err("[tool_call] \(status):\n\(output)\n")
    }
    func agentToolCallRetitled(id: String, title: String) { err("[tool_call] now: \(title)\n") }
    func agentRequestPermission(
        toolCallId: String, toolName: String, title: String, kind: String, rawInput: String
    ) async -> PermissionOutcome
    {
        // The console runner has no user to ask, so --permission decides every call and there is
        // no "always" to remember; toolName is unused here by design.
        err("[permission] \(title) -> auto-\(autoPermission)\n")
        return autoPermission
    }
    // One run is one conversation, so a flag is all the state it needs. Only the agent's loop
    // reads and writes it, one call at a time per tool batch; the lock is for the batch's
    // concurrent calls.
    private let outsideContentLock = NSLock()
    private var outsideContentSeen = false
    func agentHoldsOutsideContent() -> Bool { outsideContentLock.withLock { outsideContentSeen } }
    func agentReceivedOutsideContent(toolName: String) {
        outsideContentLock.withLock { outsideContentSeen = true }
        err("[outside content] from \(toolName)\n")
    }
    func agentTurnUsage(totalTokens: Int, tokensPerSecond: Double) {
        if tokensPerSecond > 0 {
            err(String(format: "[usage] %d tokens, %.1f tok/s\n", totalTokens, tokensPerSecond))
        } else {
            err("[usage] \(totalTokens) tokens\n")
        }
    }
}

func runOneshot(
    engine: EngineSpec, prompt: String, mcpConfigPath: String?,
    guardrails: AgentGuardrails, autoPermission: PermissionOutcome,
    systemPrompt: String?, gen: GenConfig, extraEOSTokens: Set<String>
) async throws -> Int {
    let parameters = gen.apply(to: GenerateParameters(maxTokens: 4096, temperature: 0))
    let backend: GenerationBackend
    switch engine {
    case .mlx(let dir):
        let container = try await loadModel(dir, extraEOSTokens: extraEOSTokens)
        backend = MLXBackend(
            container: container, instructions: systemPrompt, parameters: parameters,
            keepControlTokens: guardrails.keepControlTokens)
    case .openai(let baseURL):
        // No model to load and no RAM gate to run: the weights live in llama-server.
        try await OpenAIBackend.waitForHealth(baseURL: baseURL)
        backend = OpenAIBackend(
            baseURL: baseURL, parameters: parameters, systemPrompt: systemPrompt)
    case .foundation:
        // Nothing to load and nothing to reach: the model is the OS's and already resident.
        // Availability is the only thing that can be wrong, and resolveEngine already checked
        // it - re-checking here keeps oneshot honest when called from somewhere else.
        let status = FMAvailability.probe()
        guard status.isAvailable else {
            FileHandle.standardError.write(
                Data("[oneshot] on-device model unavailable: \(status.summary)\n".utf8))
            return 2
        }
        backend = FoundationBackend(
            parameters: parameters, systemPrompt: systemPrompt,
            log: { message in
                FileHandle.standardError.write(Data("[oneshot] \(message)\n".utf8))
            })
    }

    var registry: MCPToolRegistry? = nil
    if let mcpConfigPath {
        registry = await MCPToolRegistry.build(try MCPConfigLoader.load(mcpConfigPath))
    }

    let agent = Agent(backend: backend, registry: registry, guardrails: guardrails)
    let delegate = ConsoleAgentDelegate(autoPermission: autoPermission)
    agent.delegate = delegate  // held by this local for the duration of the turn
    agent.setToolsEnabled(registry?.toolSpecs.isEmpty == false)

    let outcome = await agent.runTurn([.user(prompt)])
    FileHandle.standardOutput.write(Data("\n".utf8))
    registry?.terminateAll()

    switch outcome {
    case .stop(let reason):
        FileHandle.standardError.write(Data("[oneshot] stopReason=\(reason)\n".utf8))
        return 0
    case .cancelled:
        FileHandle.standardError.write(Data("[oneshot] canceled\n".utf8))
        return 1
    case .failed(let message):
        FileHandle.standardError.write(Data("[oneshot] failed: \(message)\n".utf8))
        return 1
    }
}

// MARK: - tools mode (MCP tool-surface dump)

/// Launch every server in --mcp-config exactly as a session would - same MCPServer.launch
/// handshake (initialize + tools/list, 30s bound) and the same exposed-name collision rule
/// as MCPToolRegistry.build - then dump the resulting tool surface as JSON on stdout and
/// shut the children down. No model is loaded. This is the introspection backend for GUI
/// inspectors: `exposedName` is the function name the model would actually see, `gated`
/// marks tools that require a permission round-trip before dispatch, and a server that
/// fails its handshake is reported with status "error" instead of being silently absent.
func runToolsDump(mcpConfigPath: String) async -> Int {
    let configs: [MCPServerConfig]
    do {
        configs = try MCPConfigLoader.load(mcpConfigPath)
    } catch {
        FileHandle.standardError.write(
            Data("mlx-agent tools: \(error.localizedDescription)\n".utf8))
        return 1
    }

    var claimed: Set<String> = []  // exposed names, first server wins the bare name
    var serversOut: [[String: Any]] = []
    var launched: [MCPServer] = []

    for config in configs {
        var entry: [String: Any] = [
            "name": config.name,
            "command": config.command,
            "args": config.args,
        ]
        do {
            let server = try await MCPServer.launch(config)
            launched.append(server)
            var toolsOut: [[String: Any]] = []
            for tool in server.tools {
                // Same rule as MCPToolRegistry.build: first claim keeps the bare name,
                // later collisions are exposed as "<server>__<tool>".
                let exposed =
                    claimed.contains(tool.name) ? "\(config.name)__\(tool.name)" : tool.name
                if claimed.contains(exposed) { continue }  // double collision: absent, as in build
                claimed.insert(exposed)
                var t: [String: Any] = [
                    "name": tool.name,
                    "exposedName": exposed,
                    "description": tool.description ?? "",
                    "gated": config.gatedTools.contains(tool.name),
                    "gatedOnlyAfterOutsideContent": config.gatedOnlyAfterOutsideContent.contains(tool.name),
                    "bringsOutsideContent": config.bringsOutsideContent(tool.name),
                ]
                // MCP.Value is Codable; round-trip the JSON-Schema into a plain JSON tree.
                if let data = try? JSONEncoder().encode(tool.inputSchema),
                    let obj = try? JSONSerialization.jsonObject(with: data)
                {
                    t["inputSchema"] = obj
                }
                toolsOut.append(t)
            }
            entry["status"] = "ok"
            entry["tools"] = toolsOut
        } catch {
            entry["status"] = "error"
            entry["error"] = error.localizedDescription
            entry["tools"] = [[String: Any]]()
        }
        serversOut.append(entry)
    }

    for server in launched { await server.shutdown() }

    guard
        let data = try? JSONSerialization.data(
            withJSONObject: ["servers": serversOut], options: [.prettyPrinted, .sortedKeys])
    else {
        FileHandle.standardError.write(Data("mlx-agent tools: could not serialize dump\n".utf8))
        return 1
    }
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write(Data("\n".utf8))
    return 0
}

// MARK: - CLI

func usage() {
    let text = """
        mlx-agent \(agentVersion) - native MLX ACP agent (chat + tools)

        USAGE:
          mlx-agent acp     [--backend mlx|openai|foundation]
                            [--model <dir> | --base-url <url>]
                            [--mcp-config <json>] [--mode chat|agent] [guardrails]
                                                          ACP server over stdio (chat + agentic tools);
                                                          session/prime replaces the session context with a
                                                          supplied transcript (resume/fresh, see docs/session-prime.md)
          mlx-agent oneshot [--backend mlx|openai|foundation]
                            [--model <dir> | --base-url <url>]
                            --prompt <text> [--mcp-config <json>]
                            [--auto-permission allow|deny] [guardrails]
                                                          run one agent turn, print to stdout
          mlx-agent digest  [--backend mlx|openai|foundation]
                            [--model <dir> | --base-url <url>]
                            [--in <file>] [--out <file>] [--render]
                            [--keep-recent <n>] [--max-digest-tokens <n>]
                            [--digest-window <n>]
                                                          summarize a saved transcript into a
                                                          session digest, offline. Input is JSON on
                                                          stdin (or --in): the same wire shape as
                                                          session/prime's `messages`, either as a
                                                          bare array or as the whole params object.
                                                          Output is the digest as JSON on stdout (or
                                                          --out), or with --render the preamble text
                                                          that would actually be primed. Here
                                                          --backend names the SUMMARIZER, since no
                                                          session is involved. Exit 0 condensed,
                                                          3 not condensed (reason on stderr - a
                                                          fallback, not a crash), 2 usage. A
                                                          RESULT_JSON line goes to STDERR, so stdout
                                                          stays the artifact
          mlx-agent gate    [--model <dir>]               built-in tool-calling gate
          mlx-agent chat    [--model <dir>] --prompt <text>  load + stream one completion
          mlx-agent map     [--backend mlx|openai] [--model <dir> | --base-url <url>]
                            --spool <dir> [--extra-eos-token <t>] [gen flags]
                                                          long-lived, spool-driven document map:
                                                          loads once, watches <spool>/job.json,
                                                          applies the job's per-chunk template
                                                          (chat messages, or a raw completion
                                                          prompt; {{chunk}} placeholder)
                                                          independently to each chunk of the input;
                                                          output stitch (-> result.txt) reassembles
                                                          one document, collect (-> results.jsonl)
                                                          emits a per-chunk record. Translation,
                                                          proofread, rewrite, redact, classify,
                                                          extract are all just message templates.
                                                          --backend openai serves the spool from a
                                                          separately-launched llama-server (see
                                                          --base-url); mlx (default) loads --model
                                                          in-process.
          mlx-agent tools   --mcp-config <json>           launch the configured MCP servers and
                                                          dump their tool surface (exposed names,
                                                          descriptions, schemas, gating) as JSON;
                                                          loads no model
          mlx-agent bench   --model <dir> [--prompt-tokens <n>] [--gen-tokens <n>] [--runs <n>]
                            [--prefill-step <n>]
                                                          inference benchmark (Apple's M5 post
                                                          methodology: 4096-token prompt, 128
                                                          generated tokens; reports TTFT, prefill
                                                          and generation tok/s, peak memory;
                                                          --prefill-step overrides the library's
                                                          512-token prompt chunking; 2048 matches
                                                          mlx_lm's default, measured equal on M5)
          mlx-agent fm-check [--test-prompt [<text>]]     report whether Apple's on-device system
                                                          model (Foundation Models, macOS 26+) is
                                                          usable here: availability, context size
                                                          and language support. Loads no MLX model.
                                                          Prints a RESULT_JSON line for scripts,
                                                          whose `reason` is a stable code to branch
                                                          on (`detail` is prose for a person).
                                                          Bare, it does NOT generate - the cheap
                                                          answer (~0.05s), for gating a menu.
                                                          --test-prompt adds one real generation,
                                                          the only way to catch a model that
                                                          reports ready and fails on first use;
                                                          give it text, or leave it bare to use the
                                                          built-in probe. Exit 0 = usable, meaning
                                                          availability said yes, or - with
                                                          --test-prompt - that a generation
                                                          completed.
                                                          A cheap GATE either way: it does not
                                                          prove guided generation works. Follow it
                                                          with `mlx-agent digest --backend
                                                          foundation` when a caller wants that too
          mlx-agent --version                             print "mlx-agent <version>" and exit 0
                                                          (loads no model, reads no config;
                                                          "-version" and bare "version" work too)

        OPTIONS:
          --sandbox-profile <json> confine this process with a macOS sandbox profile before
                                   anything else is read: folders it may read or write, programs
                                   it may start, local ports it may connect to, and the GPU
                                   (see docs/sandbox.md). Applies to every mode, and to every
                                   child process. A profile that is refused ends the process.
          --sandbox-print          with --sandbox-profile: print the profile text and exit
          --backend mlx|openai|foundation
                                   generation engine for acp/oneshot (default: mlx; map takes
                                   mlx or openai).
                                   mlx        = in-process mlx-swift-lm on a safetensors --model
                                   openai     = a remote OpenAI-compatible --base-url
                                                (llama-server); no model is loaded here and the
                                                RAM gate is skipped
                                   foundation = Apple's on-device system model (macOS 26+, Apple
                                                Intelligence enabled). No --model, no download,
                                                no weights resident. Its context is 4096 tokens
                                                and it does not do tool calling here yet, so
                                                agent mode degrades to chat. Check the machine
                                                with `mlx-agent fm-check`.
          --base-url <url>         OpenAI-compatible endpoint root, required by --backend openai
                                   (e.g. http://127.0.0.1:8099/v1); its /health is checked at
                                   session/new (acp) or at load (map). The MODEL is whatever that
                                   server was launched with - it is not switchable from here.
          --model <dir>            model directory (or set MLX_AGENT_MODEL; required by the
                                   mlx backend and by gate/chat/map)
          --prompt <text>          prompt for chat/oneshot mode
          --spool <dir>            spool directory for map mode (job.json in, status/result out)
          --mcp-config <json>      stdio-direct MCP server config (enables tools)
                                   in acp mode, SIGHUP reads it again and restarts the
                                   servers that changed, keeping the session;
                                   gatedOnlyAfterOutsideContent holds a gated tool back
                                   only once outsideContentTools results are in the session
          --mode chat|agent        initial ACP mode (default: agent if --mcp-config, else chat)
          --auto-permission <x>    oneshot gate answer: allow | deny (default: deny)
          --extra-eos-token <t>    extra generation stop token, unioned into the model's stop set
                                   at load (repeatable); e.g. "<end_of_turn>" for a Gemma
                                   conversion whose generation_config.json omits it
          --idle-unload-seconds <n> acp/map: release the MLX model weights after <n> seconds
                                   without a prompt/job and reload transparently on the next
                                   one (default 600; 0 disables). Mirrors llama-server's
                                   --sleep-idle-seconds on the gguf path
          --digest-dir <dir>       acp: record every context condensation into <dir> as
                                   digest-<unixms>.json plus a digests.jsonl index. Each file
                                   holds the digest AND the exact text it was made from, so what
                                   a summary dropped can be diffed after the fact. Off by
                                   default - it writes conversation text to disk
          --digest-backend <x>     acp: which model summarizes when a client sends session/prime
                                   with `condense` (default: auto).
                                   auto       = the on-device model when it can do the job within
                                                its 4096-token budget, else the session's own
                                                model, else decline (the full history is primed)
                                   foundation = the on-device model only (macOS 26+)
                                   session    = the session's own model only; costs a generation
                                                on the loaded model but takes far fewer passes
                                   none       = never summarize; condense primes everything and
                                                says so
                                   A DEFAULT, not a lock: a client may name the summarizer for one
                                   restore with `condense.backend`. `none` is the exception - it
                                   turns summarizing off for this agent and no request overrides it
          --digest-window <n>      acp/digest: the summarizing model's context window in tokens.
                                   Rarely needed: --backend openai asks llama-server for its own
                                   window, the mlx path reads it from the model's config.json, and
                                   foundation asks the framework. State it for a server that
                                   reports none. It overrides all three, and applies only to
                                   summarizing - never to how much conversation is primed
          --in <file>              digest: the transcript to summarize (default: stdin)
          --out <file>             digest: where to write the result (default: stdout)
          --render                 digest: print the preamble the digest renders to - the text
                                   that actually gets primed - instead of the digest as JSON
          --keep-recent <n>        digest: trailing messages kept verbatim rather than summarized
                                   (default 6, clamped to 2...64). The session/prime equivalent is
                                   condense.keepRecentTurns
          --max-digest-tokens <n>  digest: ceiling on the generated summary (default 700, clamped
                                   to 128...2048). The session/prime equivalent is
                                   condense.maxDigestTokens
          --system-prompt <text>   system instructions (acp/oneshot/chat); "" = no system
                                   message at all (default: helpful-assistant prompt)

        GENERATION (acp/oneshot/chat; an unset flag keeps the per-mode default shown):
          --temperature <f>        sampling temperature; 0 = greedy/deterministic
                                   (default: acp 0.7, oneshot/chat 0)
          --top-p <f>              nucleus sampling cutoff, 0 < p <= 1 (default: 1.0 = off)
          --max-new-tokens <n>     cap on generated tokens per turn
                                   (default: acp/oneshot 4096, chat 1024)
          --seed <n>               RNG seed; inert at temperature 0 (default: unset/random)
          --repetition-penalty <f> penalty on repeated tokens, ~1.1 curbs greedy loops
                                   (default: unset/off)

        GUARDRAILS:
          --max-tool-iters <n>     max tool passes per turn, 0 for no cap (default: 0).
                                   A model making the same calls with the same results
                                   10 quick rounds running (or 50 of any speed) is
                                   stopped regardless
          --tool-timeout <sec>     per-tool-call timeout (default: 60)
          --tool-result-bytes <n>  max tool result bytes fed back (default: 32768)
          --keep-control-tokens    acp/oneshot: give the model local tool results with
                                   chat-template control tokens as the tools returned them
                                   (default: broken with a space, and noted); for work on
                                   chat templates and tokenizer files. Outside content stays
                                   broken

        EXAMPLES:
          mlx-agent acp --mcp-config /path/to/mcp.json
          mlx-agent acp --backend openai --base-url http://127.0.0.1:8099/v1 --mcp-config mcp.json
          mlx-agent acp --system-prompt "" --temperature 0 --max-new-tokens 2048
          mlx-agent oneshot --prompt "Read /etc/hosts" --mcp-config mcp.json --auto-permission allow
          mlx-agent digest --backend foundation --in chat.json --render
          mlx-agent digest --in chat.json --out digest.json --keep-recent 4
          mlx-agent gate
        """
    print(text)
}

func option(_ name: String, in args: [String]) -> String? {
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    return args[i + 1]
}

func intOption(_ name: String, in args: [String]) -> Int? { option(name, in: args).flatMap(Int.init) }
func doubleOption(_ name: String, in args: [String]) -> Double? {
    option(name, in: args).flatMap(Double.init)
}

/// --idle-unload-seconds, shared by acp and map. A supplied-but-unparseable (or negative /
/// non-finite) value is a hard usage error rather than a silent fall-back to the default:
/// an operator who typed "5m" must not run with 10 minutes of resident weights believing
/// their value took effect.
/// --digest-dir, validated like `--idle-unload-seconds` rather than trusted like a plain option.
///
/// `option()` returns whatever the next argv element is, which for a flag that decides WHERE THE
/// USER'S CONVERSATIONS ARE WRITTEN is not good enough. All three of these were reachable:
/// `--digest-dir --backend foundation` spooled transcripts into a directory named "--backend";
/// `--digest-dir` as the last argument silently disabled the archive; and `--digest-dir ""`
/// resolved to the process cwd, dropping conversation text into the user's project. A hard error
/// is right for the same reason it is right for idle-unload - an operator who typed this must not
/// end up somewhere else believing it took effect.
func digestArchiveOption(in args: [String]) -> DigestArchive? {
    guard args.contains("--digest-dir") else { return nil }
    guard let raw = option("--digest-dir", in: args) else {
        FileHandle.standardError.write(Data("--digest-dir requires a directory path\n".utf8))
        exit(2)
    }
    guard !raw.isEmpty, !raw.hasPrefix("-") else {
        FileHandle.standardError.write(
            Data("invalid --digest-dir \"\(raw)\": expected a directory path\n".utf8))
        exit(2)
    }
    return DigestArchive(path: raw) { message in
        FileHandle.standardError.write(Data("[mlx-agent acp] \(message)\n".utf8))
    }
}

/// --digest-backend, rejected rather than defaulted when it is not one of the four words.
///
/// A typo here is silent otherwise: `--digest-backend sesssion` would fall back to `auto`, which
/// summarizes with a DIFFERENT model than the operator asked for and reports that fact only in a
/// field most clients ignore.
func digestBackendOption(in args: [String]) -> DigestBackendChoice {
    // Absent is `auto`; PRESENT-but-valueless is an error. `option()` answers nil for both, so
    // without this check `--digest-backend` as the last argument runs `auto` silently - the exact
    // outcome this function exists to prevent, arriving through the one case it did not test.
    guard !args.contains("--digest-backend") || option("--digest-backend", in: args) != nil,
        let choice = DigestBackendChoice.parse(option("--digest-backend", in: args))
    else {
        let raw = option("--digest-backend", in: args) ?? ""
        FileHandle.standardError.write(
            Data(
                ("invalid --digest-backend \"\(raw)\": expected \(DigestBackendChoice.usage)\n")
                    .utf8))
        exit(2)
    }
    return choice
}

/// A flag whose value must be a positive integer, refused rather than ignored when it is not.
///
/// `intOption` answers nil for "absent", "valueless" and "not a number" alike, which for these
/// flags means an operator's typo runs the default while they believe their value took effect. The
/// three digest sizing knobs are all in that shape, so they share this.
func positiveIntOption(_ name: String, _ expected: String, in args: [String]) -> Int? {
    guard args.contains(name) else { return nil }
    guard let raw = option(name, in: args), let value = Int(raw), value > 0 else {
        FileHandle.standardError.write(Data("\(name) requires \(expected)\n".utf8))
        exit(2)
    }
    return value
}

/// --digest-window: the summarizing model's context window in tokens.
///
/// Rarely needed now. Every engine states its own: `--backend openai` reads `/props` on the server
/// it was pointed at, the MLX path reads the model's config.json, and foundation asks the
/// framework. This is for the case none of them cover - an OpenAI-compatible server that is not
/// llama-server and reports nothing - and it outranks all three when given.
///
/// SUMMARIZING ONLY. It does not decide how much conversation may be PRIMED: that is measured
/// against what the serving engine reported about itself, so an operator lowering this to force
/// smaller slices does not also start silently trimming their conversations.
///
/// A number well below any real window is still accepted (`PrimePolicy` clamps to a floor) - what
/// is refused is a non-number.
func digestWindowOption(in args: [String]) -> Int? {
    positiveIntOption("--digest-window", "a positive number of tokens", in: args)
}

/// A flag naming a file to read or write. Same reasoning as `--digest-dir`: `option()` hands back
/// whatever the next argv element is, so `--out --render` would write the artifact to a file named
/// "--render" and `--in` as the last argument would silently read stdin instead.
func pathOption(_ name: String, in args: [String]) -> String? {
    guard args.contains(name) else { return nil }
    guard let raw = option(name, in: args), !raw.isEmpty, !raw.hasPrefix("-") else {
        FileHandle.standardError.write(Data("\(name) requires a file path\n".utf8))
        exit(2)
    }
    return raw
}

func idleUnloadSecondsOption(in args: [String]) -> Double {
    guard let raw = option("--idle-unload-seconds", in: args) else { return IdleUnload.defaultSeconds }
    guard let v = Double(raw), v.isFinite, v >= 0 else {
        FileHandle.standardError.write(
            Data("invalid --idle-unload-seconds \"\(raw)\": expected a number of seconds (0 disables)\n".utf8))
        exit(2)
    }
    return v
}

/// Resolve the system prompt from the CLI:
///   - flag absent            -> `defaultSystemPrompt` (helpful-assistant)
///   - `--system-prompt ""`   -> nil (NO system message is prepended at all)
///   - `--system-prompt <s>`  -> `s` verbatim
/// The nil case is what a translator wants: TranslateGemma carries its instruction in the
/// user turn, and a stray "You are a helpful assistant" prefix would pollute every request.
func resolveSystemPrompt(_ args: [String]) -> String? {
    guard let provided = option("--system-prompt", in: args) else { return defaultSystemPrompt }
    return provided.isEmpty ? nil : provided
}

/// Collect every `--extra-eos-token <token>` occurrence (the flag is repeatable). Each token
/// is unioned into the model's generation stop set at load time (see loadModel). Empty values
/// are ignored. Generic: useful for any model whose conversion shipped a broken stop set.
func parseExtraEOSTokens(_ args: [String]) -> Set<String> {
    var out: Set<String> = []
    var i = 0
    while i < args.count {
        if args[i] == "--extra-eos-token", i + 1 < args.count {
            let token = args[i + 1]
            if !token.isEmpty { out.insert(token) }
            i += 2
        } else {
            i += 1
        }
    }
    return out
}

/// Generation knobs resolved from the CLI. Each field is optional: a nil field means "leave
/// this mode's built-in default untouched", so a mode a flag does not target keeps its
/// long-standing behavior. `apply(to:)` overlays only the fields the user actually set.
struct GenConfig {
    var temperature: Float?
    var topP: Float?
    var maxNewTokens: Int?
    var seed: UInt64?
    var repetitionPenalty: Float?

    func apply(to base: GenerateParameters) -> GenerateParameters {
        var p = base
        if let temperature { p.temperature = temperature }
        if let topP { p.topP = topP }
        if let maxNewTokens { p.maxTokens = maxNewTokens }
        if let seed { p.seed = seed }
        if let repetitionPenalty { p.repetitionPenalty = repetitionPenalty }
        return p
    }
}

/// Parse the generation flags. Values are lightly clamped to their sane domains so a
/// fat-fingered negative can never reach the sampler: temperature/penalty floor at 0,
/// top-p is confined to (0, 1], and max-new-tokens is at least 1.
func parseGenConfig(_ args: [String]) -> GenConfig {
    var c = GenConfig()
    if let v = doubleOption("--temperature", in: args) { c.temperature = Float(max(0, v)) }
    if let v = doubleOption("--top-p", in: args) { c.topP = Float(min(1, max(0.0001, v))) }
    if let v = intOption("--max-new-tokens", in: args) { c.maxNewTokens = max(1, v) }
    if let v = option("--seed", in: args).flatMap(UInt64.init) { c.seed = v }
    if let v = doubleOption("--repetition-penalty", in: args) {
        c.repetitionPenalty = Float(max(0, v))
    }
    return c
}

func parseGuardrails(_ args: [String]) -> AgentGuardrails {
    var g = AgentGuardrails()
    if let v = intOption("--max-tool-iters", in: args) { g.maxToolIterations = max(0, v) }
    if let v = doubleOption("--tool-timeout", in: args) { g.toolTimeout = max(1, v) }
    if let v = intOption("--tool-result-bytes", in: args) { g.resultByteBudget = max(256, v) }
    g.keepControlTokens = args.contains("--keep-control-tokens")
    return g
}

func parseAutoPermission(_ args: [String]) -> PermissionOutcome {
    switch option("--auto-permission", in: args)?.lowercased() {
    case "allow": return .allow
    case "deny", "reject": return .deny
    default: return .deny  // safe default: never auto-approve a mutation
    }
}

let cliArgs = Array(CommandLine.arguments.dropFirst())
let mode = cliArgs.first
// Model dir comes from --model, else the MLX_AGENT_MODEL environment variable. There is
// no built-in default: the modes that need a model require one of the two.
let resolvedModelDir = option("--model", in: cliArgs) ?? defaultModelDir

func requireModelDir() -> String {
    guard let dir = resolvedModelDir else {
        FileHandle.standardError.write(
            Data("no model directory: pass --model <dir> or set MLX_AGENT_MODEL\n".utf8))
        exit(2)
    }
    return dir
}

/// Resolve `--backend mlx|openai|foundation` (default mlx) into the engine acp/oneshot run.
/// The model directory is required ONLY by the mlx path - resolving the engine before
/// asking for it is what lets `--backend openai` run with no --model at all (its weights
/// live in llama-server, which the host app owns).
func resolveEngine(_ args: [String]) -> EngineSpec {
    switch option("--backend", in: args)?.lowercased() ?? "mlx" {
    case "mlx":
        return .mlx(modelDir: requireModelDir())
    case "openai":
        guard let raw = option("--base-url", in: args), let url = URL(string: raw),
            url.scheme != nil, url.host != nil
        else {
            FileHandle.standardError.write(
                Data(
                    "--backend openai requires --base-url <url>, e.g. http://127.0.0.1:8099/v1\n"
                        .utf8))
            exit(2)
        }
        return .openai(baseURL: url)
    case "foundation":
        // Refuse at resolve time rather than at the first prompt: the reasons are actionable
        // (enable Apple Intelligence, wait for assets, upgrade macOS) and a caller that picked
        // this backend explicitly should be told now, not two round trips later.
        let status = FMAvailability.probe()
        guard status.isAvailable else {
            FileHandle.standardError.write(
                Data("--backend foundation is not usable here: \(status.summary)\n".utf8))
            exit(2)
        }
        return .foundation
    case let other:
        FileHandle.standardError.write(
            Data("unknown --backend \"\(other)\": expected mlx, openai or foundation\n".utf8))
        exit(2)
    }
}

/// `--sandbox-profile <json>`: confine THIS process (see SandboxProfile.swift) before a model, an
/// MCP config or a prompt is read. With `--sandbox-print` the profile text goes to stdout and
/// nothing else runs, so a host can show or test what it is about to ask for. A profile that
/// cannot be read or is refused ends the process: starting unconfined when confinement was asked
/// for would be the one outcome nobody chose.
func applySandboxProfile(_ args: [String]) {
    let printOnly = args.contains("--sandbox-print")
    // Given twice, which one is meant is a guess, and a guess is no way to pick a sandbox.
    if args.filter({ $0 == "--sandbox-profile" }).count > 1 {
        FileHandle.standardError.write(
            Data("[mlx-agent sandbox] not started: --sandbox-profile was given more than once\n".utf8))
        exit(2)
    }
    guard let path = option("--sandbox-profile", in: args) else {
        // The option as the last argument, its value missing: confinement was asked for, so
        // this must not read as "no profile" and run unconfined.
        if args.contains("--sandbox-profile") {
            FileHandle.standardError.write(
                Data("[mlx-agent sandbox] not started: --sandbox-profile needs a value, the path of a JSON profile\n".utf8))
            exit(2)
        }
        if printOnly {
            FileHandle.standardError.write(Data("--sandbox-print needs --sandbox-profile <json>\n".utf8))
            exit(2)
        }
        return
    }
    do {
        let config = try SandboxConfig.load(path)
        let profile = SandboxProfile.sbpl(
            config, environment: .current,
            warn: { warning in
                FileHandle.standardError.write(Data("[mlx-agent sandbox] warning: \(warning)\n".utf8))
            })
        if printOnly {
            print(profile, terminator: "")
            exit(0)
        }
        try Sandbox.apply(profile)
        FileHandle.standardError.write(
            Data("[mlx-agent sandbox] applied \((path as NSString).lastPathComponent)\n".utf8))
    } catch {
        FileHandle.standardError.write(
            Data("[mlx-agent sandbox] not started: \(error.localizedDescription)\n".utf8))
        exit(2)
    }
}

// Before the engine is resolved: `--backend foundation` asks the system about the model, and that
// question is already something the sandbox should cover.
if mode != "--version", mode != "-version", mode != "version" {
    applySandboxProfile(cliArgs)
}

let extraEOSTokens = parseExtraEOSTokens(cliArgs)

do {
    switch mode {
    // Answered before anything else can fail: no model, no MCP config, no MLX touched. That
    // is what makes it usable as a liveness probe on a deployed binary (update-cadabra.sh
    // runs it post-codesign to prove the signed tool still launches).
    case "--version", "-version", "version":
        print("mlx-agent \(agentVersion)")
        exit(0)
    case "acp":
        await ACPServer(
            engine: resolveEngine(cliArgs),
            mcpConfigPath: option("--mcp-config", in: cliArgs),
            guardrails: parseGuardrails(cliArgs),
            initialMode: option("--mode", in: cliArgs),
            systemPrompt: resolveSystemPrompt(cliArgs),
            gen: parseGenConfig(cliArgs),
            extraEOSTokens: extraEOSTokens,
            // MLX-only idle-unload (mirrors llama-server --sleep-idle-seconds). Default 600s; 0
            // disables. Ignored on the openai backend (llama-server does its own idle sleep).
            idleUnloadSeconds: idleUnloadSecondsOption(in: cliArgs),
            // Off unless asked for: the artifact contains the SUMMARIZED CONVERSATION, so an
            // agent that wrote it by default would be spooling the user's transcripts to disk
            // without being told to. Same explicit-spool philosophy as map.
            digestArchive: digestArchiveOption(in: cliArgs),
            // Who may summarize a condensing session/prime. `auto` measures the conversation
            // against the on-device model's budget and uses the session's own model when that
            // would take too many passes - see DigestSelection.swift.
            digestBackend: digestBackendOption(in: cliArgs),
            digestWindowOverride: digestWindowOption(in: cliArgs)
        ).serve()
    case "oneshot":
        guard let prompt = option("--prompt", in: cliArgs) else {
            FileHandle.standardError.write(Data("oneshot mode requires --prompt <text>\n".utf8))
            exit(2)
        }
        let code = try await runOneshot(
            engine: resolveEngine(cliArgs), prompt: prompt,
            mcpConfigPath: option("--mcp-config", in: cliArgs),
            guardrails: parseGuardrails(cliArgs),
            autoPermission: parseAutoPermission(cliArgs),
            systemPrompt: resolveSystemPrompt(cliArgs),
            gen: parseGenConfig(cliArgs), extraEOSTokens: extraEOSTokens)
        exit(Int32(code))
    // The one mode whose --backend names the SUMMARIZER rather than a chat engine: there is no
    // session here, so the model that summarizes is the only model involved.
    case "digest":
        let code = try await runDigestMode(
            engine: resolveEngine(cliArgs),
            options: DigestModeOptions(
                inputPath: pathOption("--in", in: cliArgs),
                outputPath: pathOption("--out", in: cliArgs),
                render: cliArgs.contains("--render"),
                keepRecentTurns: positiveIntOption(
                    "--keep-recent", "a positive number of messages", in: cliArgs),
                maxDigestTokens: positiveIntOption(
                    "--max-digest-tokens", "a positive number of tokens", in: cliArgs),
                windowOverride: digestWindowOption(in: cliArgs)),
            gen: parseGenConfig(cliArgs), extraEOSTokens: extraEOSTokens)
        exit(Int32(code))
    case "gate":
        let failures = try await runGate(model: requireModelDir(), extraEOSTokens: extraEOSTokens)
        exit(Int32(failures))
    case "chat":
        guard let prompt = option("--prompt", in: cliArgs) else {
            FileHandle.standardError.write(Data("chat mode requires --prompt <text>\n".utf8))
            exit(2)
        }
        try await runChat(
            model: requireModelDir(), prompt: prompt,
            systemPrompt: resolveSystemPrompt(cliArgs),
            gen: parseGenConfig(cliArgs), extraEOSTokens: extraEOSTokens)
    case "map":
        guard let spool = option("--spool", in: cliArgs) else {
            FileHandle.standardError.write(
                Data("map mode requires --spool <dir>\n".utf8))
            exit(2)
        }
        // Same --backend selector as acp/oneshot, MINUS foundation: map chunks whole documents,
        // and the on-device system model's 4096-token context is too small to do that well.
        // Refused here, where the message can name the mode, rather than inside MapServer.
        if (option("--backend", in: cliArgs)?.lowercased() ?? "mlx") == "foundation" {
            FileHandle.standardError.write(
                Data(
                    "map mode does not support --backend foundation (context is 4096 tokens); use mlx or openai\n"
                        .utf8))
            exit(2)
        }
        // The openai path serves the spool from a separately-launched llama-server - no weights
        // load here, so the RAM gate and idle-unload do not apply.
        await MapServer(
            engine: resolveEngine(cliArgs), spoolDir: spool,
            gen: parseGenConfig(cliArgs), extraEOSTokens: extraEOSTokens,
            // Same idle-unload policy as the acp path (and llama-server's sleep): default 600s,
            // 0 disables. The map broker outlives its jobs by design, so without this a single
            // translation left the weights resident until the owner app quit. MLX backend only;
            // the openai engine opts out (llama-server does its own idle sleep).
            idleUnloadSeconds: idleUnloadSecondsOption(in: cliArgs)
        ).run()
    case "tools":
        guard let cfg = option("--mcp-config", in: cliArgs) else {
            FileHandle.standardError.write(Data("tools mode requires --mcp-config <json>\n".utf8))
            exit(2)
        }
        exit(Int32(await runToolsDump(mcpConfigPath: cfg)))
    // Loads no model and reads no config, like --version: it answers whether Apple's on-device
    // model is usable on this machine, which is what an embedding app needs before deciding to
    // offer anything built on it.
    case "fm-check":
        // PRESENCE of --test-prompt selects the mode; its VALUE only supplies the text. Split
        // that way so `--test-prompt` with nothing after it still runs the pass, using the
        // built-in probe text - `option` returns nil for a trailing flag, so keying the mode off
        // the value would make `fm-check --test-prompt` silently skip the generation it asked for.
        exit(
            Int32(
                await runFoundationCheck(
                    prompt: option("--test-prompt", in: cliArgs),
                    livePass: cliArgs.contains("--test-prompt"))))
    case "bench":
        let code = try await runBench(
            model: requireModelDir(),
            promptTokens: max(1, intOption("--prompt-tokens", in: cliArgs) ?? 4096),
            genTokens: max(1, intOption("--gen-tokens", in: cliArgs) ?? 128),
            runs: max(1, intOption("--runs", in: cliArgs) ?? 3),
            prefillStep: intOption("--prefill-step", in: cliArgs).map { max(64, $0) },
            extraEOSTokens: extraEOSTokens)
        exit(Int32(code))
    default:
        usage()
    }
} catch {
    FileHandle.standardError.write(Data("mlx-agent: \(error.localizedDescription)\n".utf8))
    exit(1)
}
