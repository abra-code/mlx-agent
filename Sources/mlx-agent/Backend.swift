// Backend.swift - the generation seam the tool loop runs against.
//
// The tool loop (Agent.runTurn) is written against GenerationBackend, NOT against a
// concrete engine, so an alternative backend (e.g. a remote OpenAI-compatible endpoint)
// can slot in without touching the loop. The currency types are MLXLMCommon's
// (Chat.Message, Generation, ToolSpec, ToolCall) - plain Codable data that any backend
// can translate to/from its own wire format. Tool calls surface as `.toolCall` events for
// the external loop to dispatch, which is what lets us enforce the iteration cap /
// timeout / loop guardrails that mlx-swift-lm's own internal restart loop does not
// provide.
//
// Two backends live here, and they are deliberately symmetric: each owns its conversation
// as [Chat.Message], sends the whole of it every pass, and guards that state with a lock.
//   MLXBackend    - in-process mlx-swift-lm (safetensors), driving TokenIterator directly.
//   OpenAIBackend - a remote OpenAI-compatible /chat/completions endpoint (llama-server).

import Foundation
import AgentText
import MLX
import MLXLMCommon
import MLXLLM

/// What one model pass emits: MLXLMCommon's `Generation`, relabeled, plus the distinction
/// between text that still has to be classified and text that already has been.
///
/// Text arrives with two levels of certainty, and the difference has to survive the trip to
/// Agent:
///   .text      - raw model output. May carry inline <think> markers; Agent's ThinkSplitter
///                has to parse it to find out, and a marker may straddle chunk boundaries.
///                Yielded by OpenAIBackend (`delta.content`) and FoundationBackend.
///   .message / .reasoning - ALREADY classified, by llama-server (`reasoning_content`) or by
///                mlx-swift-lm (`Generation.chunk` / `Generation.reasoning`). Both bypass
///                ThinkSplitter: re-parsing text that is known to be reasoning would let a
///                literal "</think>" inside it close the block early and spill the remainder
///                into the visible answer, and re-parsing a known answer would let a literal
///                "<think>" in it hide the rest - the very bug class this all exists to prevent.
///
/// A backend that yields `.message` never yields `.text` in the same pass. Mixing them would
/// let a `.message` or `.reasoning` segment overtake raw text still sitting in the splitter's
/// hold-back and reorder the two on screen.
enum BackendEvent: Sendable {
    /// Raw model text, to be classified by ThinkSplitter.
    case text(String)
    /// Text the backend knows is answer; goes straight to message.
    case message(String)
    /// Text the backend knows is reasoning; goes straight to thought.
    case reasoning(String)
    case toolCall(ToolCall)
    /// Tool-call-shaped output the library refused to turn into a `ToolCall` (malformed,
    /// incomplete, over its parser budget, or with arguments it could not represent). Only the
    /// MLX backend yields it. Carries no executable call, so the loop reports it and moves on.
    case rejectedToolCall(RejectedToolCall)
    case info(GenerateCompletionInfo)
}

/// The generation seam the agent loop runs against.
protocol GenerationBackend: AnyObject, Sendable {
    /// Tool specifications the model should see. `nil` disables tool calling
    /// (chat mode). Setting it takes effect on the next `stream(_:)`.
    var tools: [ToolSpec]? { get set }

    /// Stream one model pass: append `messages` to the running context and generate
    /// until the model stops. Tool calls surface as `.toolCall` items - the CALLER
    /// (Agent.runTurn) dispatches them and feeds `.tool(...)` results back on the next
    /// call. The backend preserves conversational state (KV cache) across calls.
    func stream(_ messages: [Chat.Message]) -> AsyncThrowingStream<BackendEvent, Error>

    /// Reset conversational state, keeping configuration (instructions/tools).
    func clear() async

    /// The guard this backend applies to tool results when it renders or sends them, so the
    /// agent can tell the client which results the model saw altered.
    func controlTokenGuard() async -> ControlTokenGuard
}

extension GenerationBackend {
    /// A backend that breaks nothing in tool results (FoundationBackend: the OS renders the prompt).
    func controlTokenGuard() async -> ControlTokenGuard { .init(tokens: []) }
}

/// mlx-swift-lm backend. Owns the conversation and the KV cache, and renders the FULL
/// conversation through the model's chat template on every pass.
///
/// WHY NOT ChatSession - this is the fix for a tool-call loop, so do not "simplify" it back.
///
/// ChatSession is incremental: it keeps conversation state in the KV cache and applies the chat
/// template to only the messages appended since the previous pass. But it passes `tools` (and
/// re-prepends `instructions`) on EVERY application. Chat templates are written to render a
/// COMPLETE conversation, so applying one to a suffix re-emits whatever preamble it puts at the
/// top. For Qwen3 that top is `{%- if tools %}`, so every tool-result pass appended:
///
///     <|im_start|>system
///     {the whole system prompt}
///
///     # Tools
///     You may call one or more functions to assist with the user query.
///     ...<tools>{...}</tools>...
///     <|im_end|>
///     <|im_start|>user
///     <tool_response>
///     ...the result...
///     </tool_response><|im_end|>
///     <|im_start|>assistant
///
/// A fresh "you may call one or more functions" instruction landed immediately before every
/// assistant turn, so the model called the tool again, and again, until Agent's iteration cap
/// ended the turn with no answer. Measured in Cadabra 2026-07-27: eight identical `pdf_text`
/// calls on "summarize this PDF", thoughts empty from the third on. ChatSession's own internal
/// tool loop (`toolDispatch`) has the same defect, so using that instead would not help.
///
/// Rendering the whole conversation each pass is simply what the template contract asks for, and
/// it is template-agnostic - no per-model special-casing, which is what every narrower workaround
/// would have needed (this codebase has already been bitten once by a model-specific template
/// quirk). Conversation ownership mirrors OpenAIBackend, which already works exactly this way.
///
/// The KV cache is still reused: the freshly rendered token sequence is matched against the
/// tokens the cache already holds, the cache is trimmed back to the common prefix, and only the
/// genuinely new tokens are prefilled. In steady state that is the new tool result plus a
/// re-render of the last assistant turn - everything before it is reused. If the cache cannot be
/// trimmed, it is rebuilt instead: slower, never wrong.
///
/// Two costs this design pays that the old incremental one did not, both logged rather than hidden:
///
/// - **Sliding-window models re-prefill everything.** `RotatingKVCache.isTrimmable` goes false once
///   the conversation passes the window, and a trim is always needed (the re-rendered assistant turn
///   never matches the raw generated tokens), so Gemma 3/4/3n, GPT-OSS, Exaone4, Mistral3 and
///   friends rebuild every pass. Append-only never had to trim, so it never hit this.
/// - **The whole conversation is re-rendered and re-tokenized every pass**, even to feed a hundred
///   new tokens. Cheap next to prefill, but it scales with conversation length times tool
///   iterations.
///
/// `@unchecked Sendable`: `toolSpecs` is lock-guarded and everything else is reachable only from
/// inside `PassGate`, which serializes entire passes. Do NOT go back to relying on "one prompt at a
/// time" - the ACP cancel window breaks that assumption, and the crash it caused is described on
/// PassGate.
final class MLXBackend: GenerationBackend, @unchecked Sendable {

    /// Carries the non-Sendable model pieces out of `ModelContainer.perform`; the library's own
    /// `SendableBox` is `package`-scoped. Using the model outside the lock is the same contract
    /// ChatSession relies on: the weights are not mutated, and each backend owns a private
    /// KVCache, which is the part that genuinely cannot be shared.
    private final class Box<T>: @unchecked Sendable {
        let value: T
        init(_ value: T) { self.value = value }
    }

    /// Serializes a whole pass - append, render, prefill, generate, record - against this backend.
    ///
    /// The type and the rationale now live in PassGate.swift, because a second backend needed
    /// exactly the same guarantee. What it protects HERE: without it, two overlapping passes
    /// interleave and the abandoned one's `cachedTokens`/`messages` writes land while the new
    /// pass trims the same cache. Measured as a hard `[broadcast_shapes]` SIGTRAP that kills the
    /// process, at round 6-11 of a cancel/prompt loop. It replaces protection ChatSession used
    /// to provide and that dropping it silently removed (`streamMap` wrapped its whole
    /// generation in `cache.update { }` on a SerialAccessContainer).
    private let gate = PassGate()

    /// Runs `body` as the only pass in flight against this backend.
    private func withPass<T>(_ body: () async throws -> T) async rethrows -> T {
        try await mlx_agent.withPass(gate, body)
    }

    private let container: ModelContainer
    private let instructions: String?
    private let parameters: GenerateParameters

    /// Guards `toolSpecs` only. Everything else is reachable exclusively from inside `gate`.
    private let lock = NSLock()
    private var toolSpecs: [ToolSpec]?

    /// The authoritative conversation, system message included. Gate-owned.
    private var messages: [Chat.Message]
    /// Whether the last recorded assistant message carried tool calls that have not been answered.
    /// Tracked here because `Chat.Message.Tool.storage` is fileprivate to the library - a recorded
    /// message cannot be inspected for tool calls after the fact. Gate-owned.
    private var lastAssistantHasUnansweredCalls = false

    /// Classifies raw `<think>` text for models whose reasoning mlx-swift-lm does NOT classify
    /// itself. Gate-owned.
    ///
    /// Since 3.33, mlx-swift-lm splits reasoning out of the stream for every model that declares
    /// a reasoning protocol (`ModelConfiguration.reasoningConfig`: Qwen3 and its relatives,
    /// DeepSeek-R1 and its distills, Gemma 4's labeled channels, ...): `.chunk` is then answer
    /// only and `.reasoning` arrives on its own, delimiters removed. For those models this
    /// splitter is never fed. A model that declares nothing still streams `<think>` inline in
    /// `.chunk`, and this splitter is what keeps that out of the answer and out of the history.
    ///
    /// The history half matters as much as the display half. OpenAIBackend's `text` accumulates
    /// `delta.content` and never `reasoning_content`, so its history has always been
    /// reasoning-free; the MLX path has to record only the answer for the same reason, or raw
    /// markers go straight back into the next prompt, which no `<think>` family's template
    /// expects.
    ///
    /// The backend yields the result as `.message` / `.reasoning`, never as raw `.text`, so Agent
    /// does no second classification and one splitter decides both what is shown and what is
    /// recorded. Per-turn lifetime, flushed at the end of every pass; see `reconcileHistory`.
    private var fallbackSplitter = ThinkSplitter()

    /// The KV cache, and the prompt tokens it is known to hold. The cache also holds whatever the
    /// model generated after that prompt, whose token ids we never see; the surplus is trimmed on
    /// the next pass, which is also how a canceled or failed pass self-heals. Gate-owned.
    private var cache: [KVCache] = []
    private var cachedTokens: [Int] = []

    /// Tool results reach the model as the tools returned them (--keep-control-tokens).
    private let keepControlTokens: Bool

    init(
        container: ModelContainer, instructions: String?, history: [Chat.Message] = [],
        parameters: GenerateParameters, tools: [ToolSpec]? = nil, keepControlTokens: Bool = false
    ) {
        self.keepControlTokens = keepControlTokens
        self.container = container
        self.instructions = instructions
        self.parameters = parameters
        self.toolSpecs = tools
        self.messages = (instructions.map { [Chat.Message.system($0)] } ?? []) + history
    }

    var tools: [ToolSpec]? {
        get { lock.withLock { toolSpecs } }
        set { lock.withLock { toolSpecs = newValue } }
    }

    /// The library's `Generation` values, relabeled as `BackendEvent`. Text always leaves as
    /// `.message` / `.reasoning`, never as raw `.text`: mlx-swift-lm has classified it, or
    /// `fallbackSplitter` has.
    ///
    /// `new` is appended INSIDE the gate rather than here, so that a pass abandoned by a cancel
    /// finishes recording its own turn before the next prompt's turn lands. Appending here would
    /// make the ordering a race - the hazard OpenAIBackend documents on `flushAbandonedTextLocked`.
    func stream(_ new: [Chat.Message]) -> AsyncThrowingStream<BackendEvent, Error> {
        // Boxed because Chat.Message is not Sendable and a Task closure is `sending`. Ownership
        // really is transferred - the caller builds this array for us and does not keep it.
        let input = Box(new)
        return AsyncThrowingStream { continuation in
            // weak: an idle-unload drops the backend to release the model, and a pass Task holding
            // self strongly would pin the weights it is trying to free.
            let task = Task { [weak self] in
                guard let self else { return continuation.finish() }
                do {
                    try await self.withPass {
                        try await self.runPass(appending: input.value, yielding: continuation)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    func clear() async {
        await withPass {
            messages = instructions.map { [Chat.Message.system($0)] } ?? []
            lastAssistantHasUnansweredCalls = false
            fallbackSplitter = ThinkSplitter()
            cache = []
            cachedTokens = []
        }
    }

    private func log(_ s: String) {
        FileHandle.standardError.write(Data("[mlx-agent mlx] \(s)\n".utf8))
    }

    /// Keeps the conversation renderable before the new turn lands.
    ///
    /// Both hazards are the price of rendering the whole history every pass, and OpenAIBackend
    /// already pays it (`stripUnansweredToolCalls`, `mergeAdjacentUserTurns`) for the same reason:
    /// a strict template `raise_exception`s on a malformed history, and because every later pass
    /// re-renders the same messages, that failure would repeat for the rest of the session rather
    /// than spoiling one turn.
    ///
    /// - An assistant turn announcing tool calls that were never answered - the iteration cap fires
    ///   between announcement and dispatch, a permission is canceled, or a cancel lands mid-
    ///   dispatch. Reachable today with `--max-tool-iters 1`.
    /// - Two user turns in a row, when a pass throws and records no assistant reply.
    private func reconcileHistory(before new: [Chat.Message]) {
        // A user turn starts a new reasoning scope, so the fallback splitter restarts with it -
        // the same per-turn lifetime Agent gives its own splitter. WITHIN a turn the state must
        // survive, because a reasoning block may span a tool call and the pass after it has to
        // know it is still inside one.
        if new.first?.role == .user { fallbackSplitter = ThinkSplitter() }

        if lastAssistantHasUnansweredCalls, new.first?.role != .tool, let last = messages.indices.last {
            log("dropping unanswered tool-call announcement from the rendered history")
            messages[last] = .assistant(messages[last].content)
        }
        lastAssistantHasUnansweredCalls = false

        guard let first = new.first, first.role == .user,
            let last = messages.indices.last, messages[last].role == .user
        else {
            messages.append(contentsOf: new)
            return
        }
        messages[last] = .user(messages[last].content + "\n\n" + first.content)
        messages.append(contentsOf: new.dropFirst())
    }

    /// This model's tokens from its tokenizer.json, or none with --keep-control-tokens.
    func controlTokenGuard() async -> ControlTokenGuard {
        if keepControlTokens { return .init(tokens: []) }
        return ControlTokenGuard.forModel(
            tokenizerDirectory: (try? await container.tokenizerDirectory) ?? URL(fileURLWithPath: "/"))
    }

    private func runPass(
        appending new: [Chat.Message],
        yielding continuation: AsyncThrowingStream<BackendEvent, Error>.Continuation
    ) async throws {
        reconcileHistory(before: new)
        let toolSpecs = self.tools
        let pieces = await container.perform { context in
            Box(
                (
                    model: context.model, processor: context.processor,
                    tokenizer: context.tokenizer, configuration: context.configuration
                ))
        }
        let (model, processor, tokenizer, configuration) = pieces.value

        // Tool results are rendered with this model's control tokens broken (ControlTokenGuard).
        // Here rather than on `messages`, so the conversation keeps what the tools returned.
        let controlTokens = await controlTokenGuard()
        let input = try await processor.prepare(
            input: UserInput(chat: messages.map(controlTokens.defusingToolResult), tools: toolSpecs))

        // Images/videos/audio opt out of token-level reuse: the processor builds media payloads
        // alongside the token array, and slicing the tokens would desync them. Text-only is the
        // only case this agent actually produces, but degrading safely beats assuming.
        let hasMedia = messages.contains {
            !$0.images.isEmpty || !$0.videos.isEmpty || !$0.audios.isEmpty
        }

        let fullTokens = input.text.tokens.asArray(Int32.self).map(Int.init)
        var reused = 0

        // Reuse requires a cache that can be trimmed AND that reports where it is. Both checks are
        // out here rather than inside the `surplus > 0` branch below, because the failure they
        // catch is precisely one where `surplus` computes to 0 and the branch never runs:
        //
        //   - `BaseKVCache.offset` is a plain stored property that ArraysCache / MambaCache /
        //     CacheList never write, so `offset` reads 0 forever on recurrent and hybrid models
        //     (Mamba2, FalconH1, BaichuanM1, and - depending on which layer lands first -
        //     Qwen3-Next, Qwen3.5, LFM2, Jamba, NemotronH). Trusting it would feed the full prompt
        //     into a cache that already holds the conversation: no crash, just silently doubled
        //     context. `isTrimmable` is false for exactly those, so this catches them.
        //   - RotatingKVCache reports `isTrimmable` false once the conversation passes its sliding
        //     window, so those families (Gemma 3/4/3n, GPT-OSS, Exaone4, Mistral3, ...) rebuild and
        //     re-prefill every pass. That is a real cost this design pays and ChatSession did not,
        //     because append-only never needed to trim. Logged rather than hidden.
        let offsets = cache.map(\.offset)
        let uniformOffsets = offsets.allSatisfy { $0 == offsets.first }
        if hasMedia || cache.isEmpty || !canTrimPromptCache(cache) || !uniformOffsets {
            if !cache.isEmpty && !hasMedia {
                log("cache not reusable (trimmable=\(canTrimPromptCache(cache)) uniform=\(uniformOffsets)); rebuilding and re-prefilling \(fullTokens.count) tokens")
            }
            cache = try makePromptCache(model: model, parameters: parameters)
        } else {
            // Never reuse the entire prompt: there has to be at least one token left to decode
            // the next logits from.
            let matched = min(
                Self.commonPrefixLength(fullTokens, cachedTokens),
                max(fullTokens.count - 1, 0))
            reused = min(matched, offsets[0])
            let surplus = offsets[0] - reused
            if surplus > 0, trimPromptCache(cache, numTokens: surplus) != surplus {
                log("cache trim came up short; rebuilding")
                cache = try makePromptCache(model: model, parameters: parameters)
                reused = 0
            }
        }

        // Recorded BEFORE the prefill, not after: the cache now holds exactly fullTokens[0..<reused],
        // so the invariant "the cache is a prefix of cachedTokens, plus an untracked generated tail"
        // is true at every instant from here on. Recording it after the iterator instead would leave
        // a throw out of prefill with the cache half-filled and cachedTokens naming the OLD prompt -
        // a later pass could then match a prefix against slots holding different tokens.
        cachedTokens = fullTokens

        // With media the processor's own LMInput has to go through whole; otherwise feed only the
        // tokens the cache does not already cover.
        let passInput: LMInput =
            hasMedia ? input : LMInput(tokens: MLXArray(fullTokens[reused...].map(Int32.init)))

        let iterator = try TokenIterator(
            input: passInput, model: model, cache: cache, parameters: parameters)
        let (generations, genTask) = MLXLMCommon.generateTask(
            promptTokenCount: passInput.text.tokens.size,
            modelConfiguration: configuration,
            tokenizer: tokenizer,
            iterator: iterator,
            tools: toolSpecs,
            reasoningPrimedInside: Self.promptPrimesReasoning(
                fullTokens, configuration: configuration, tokenizer: tokenizer))
        let libraryClassifies = Self.libraryClassifiesReasoning(configuration)

        // The ANSWER, for the history: reasoning is streamed to the client but never recorded.
        var answer = ""
        var calls: [ToolCall] = []
        func yieldClassified(_ segments: [(ThinkSplitter.Kind, String)]) {
            for (kind, seg) in segments {
                switch kind {
                case .message:
                    answer += seg
                    continuation.yield(.message(seg))
                case .thought:
                    continuation.yield(.reasoning(seg))
                }
            }
        }
        for await generation in generations {
            if Task.isCancelled { break }
            switch generation {
            case .chunk(let chunk):
                if libraryClassifies {
                    answer += chunk
                    continuation.yield(.message(chunk))
                } else {
                    yieldClassified(fallbackSplitter.feed(chunk))
                }
            case .reasoning(let text):
                // Not expected while the fallback splitter is in use (a model the library does
                // not classify gets no `.reasoning`), but if it ever comes, release the
                // splitter's held-back tail first so this thought cannot overtake it. The library
                // has already ended that text, so no marker can straddle this boundary.
                if !libraryClassifies { yieldClassified(fallbackSplitter.flush()) }
                continuation.yield(.reasoning(text))
            case .toolCall(let call):
                calls.append(call)
                continuation.yield(.toolCall(call))
            case .rejectedToolCall(let rejection):
                // mlx-swift-lm 3.32 stopped passing unusable tool-call output through as text,
                // and it now refuses a call to an undeclared tool itself. That second case used to
                // reach Agent.dispatch as an ordinary call and come back to the model as "unknown
                // tool", which is how a model that guessed a name recovers - so it is turned back
                // into that call. The arguments are gone, but an unknown tool never reads them.
                // Only while tools are declared: with none (ask mode, a digest pass) the gpt-oss
                // router rejects EVERY call as undeclared, real registry tools included, and the
                // converted call would then run that tool with no arguments.
                // Never log `rawTextPreview`: the library warns it can hold argument values.
                if rejection.reason == .undeclaredTool, let name = rejection.toolName,
                    toolSpecs?.isEmpty == false
                {
                    let call = ToolCall(
                        function: .init(name: name, arguments: [String: JSONValue]()),
                        id: rejection.callID)
                    calls.append(call)
                    continuation.yield(.toolCall(call))
                } else {
                    log("rejected tool call: \(rejection.reason.rawValue)"
                        + (rejection.toolName.map { " (\(loggable($0, limit: 80)))" } ?? "")
                        + (rejection.detail.map { ": \(loggable($0))" } ?? ""))
                    continuation.yield(.rejectedToolCall(rejection))
                }
            case .info(let info):
                continuation.yield(.info(info))
            case .steering:
                // ChatSession's mid-turn steering reports; a bare generateTask never yields one.
                break
            @unknown default:
                break
            }
        }
        // Explicit rather than relying on the stream iterator's deinit to fire onTermination: the
        // generate task keeps writing to the KVCache until it stops, and the next pass must not
        // begin against a moving cache. (The gate would hold it off anyway; this makes the stop
        // independent of iterator-lifetime timing.)
        genTask.cancel()
        await genTask.value

        // This pass's stream is over, so no further chunk can complete a marker that straddled a
        // chunk boundary: whatever the splitter still holds is final text. Same contract, and the
        // same reason, as Agent's end-of-pass flush. A no-op when the library classifies.
        yieldClassified(fallbackSplitter.flush())

        // Recorded even on cancellation, deliberately: the partial answer is what the reader
        // already saw, so leaving it out would make the history disagree with the screen. A pass
        // that produced ONLY reasoning and no tool call now records nothing, which is correct and
        // is what OpenAIBackend already did - `reconcileHistory` handles the resulting two user
        // turns in a row.
        if !answer.isEmpty || !calls.isEmpty {
            messages.append(.assistant(answer, toolCalls: calls.isEmpty ? nil : calls))
            lastAssistantHasUnansweredCalls = !calls.isEmpty
        } else {
            // Logged rather than silent because of one shape this can leave behind: a pass that
            // ANSWERED tool results but produced only reasoning (a long think cut off by
            // maxTokens) records nothing, so the history goes ... assistant(calls), tool(result),
            // user(next) - a tool -> user adjacency with no assistant turn between. That is
            // exactly what OpenAIBackend has always handed llama-server, so it is the parity this
            // change buys rather than a defect; but Gemma-family templates have historically
            // raise_exception'd on role-alternation violations, and if a strict one ever trips,
            // this line is what points at it. The fix would then be to record `assistant("")`
            // here when the pass consumed tool results.
            log("pass recorded no assistant turn (no answer, no tool calls)"
                + (new.first?.role == .tool ? "; this pass answered tool results" : ""))
        }
    }

    private static func commonPrefixLength(_ a: [Int], _ b: [Int]) -> Int {
        var i = 0
        let limit = min(a.count, b.count)
        while i < limit, a[i] == b[i] { i += 1 }
        return i
    }

    /// Whether mlx-swift-lm splits this model's reasoning out of `Generation.chunk` itself: the
    /// model declares a reasoning protocol, or speaks a framed token protocol (GPT-OSS's Harmony,
    /// Muse-Glimmer's Atem) that carries its own reasoning channel. Either way `.chunk` is then
    /// answer only. Read from the configuration the factory resolved at load, which is where
    /// both are inferred.
    static func libraryClassifiesReasoning(_ configuration: ModelConfiguration) -> Bool {
        if configuration.reasoningConfig != nil { return true }
        switch configuration.toolCallFormat {
        case .gptOSS?, .atem?: return true
        default: return false
        }
    }

    /// Whether the rendered prompt ends inside an open reasoning block, for
    /// `generateTask(reasoningPrimedInside:)`. Some templates prefill the opening delimiter
    /// (DeepSeek-R1's trailing `<think>`), so the model's first token is already reasoning and
    /// no opener ever reaches the stream; left `false`, the whole thought would arrive as answer.
    ///
    /// `generateTask` does not work this out itself (the library's `generate()` entry points
    /// do, from the input they are given), so a caller that drives TokenIterator directly has
    /// to. Pass the WHOLE rendered prompt, not what is left to prefill: with a reused KV cache
    /// that is only a suffix.
    static func promptPrimesReasoning(
        _ promptTokens: [Int], configuration: ModelConfiguration, tokenizer: any Tokenizer
    ) -> Bool {
        guard let config = configuration.reasoningConfig, !promptTokens.isEmpty else {
            return false
        }
        return ReasoningEventEmitter.promptEndsInsideReasoning(
            promptTokens: promptTokens, config: config, tokenizer: tokenizer)
    }
}

// MARK: - OpenAI-compatible backend (llama-server)

/// Cancellation handle for the in-flight URLSession task. The stream's `onTermination`
/// can fire BEFORE `bytes(for:)` has returned its task (cancel arriving between request
/// send and first byte), so a cancel that lands early is latched and applied to the task
/// the moment it is handed over - otherwise llama-server would keep generating into a
/// dropped connection.
final class URLTaskHandle: @unchecked Sendable {
    private let lock = NSLock()
    private var task: URLSessionTask?
    private var cancelled = false

    func adopt(_ task: URLSessionTask) {
        let cancelNow = lock.withLock { () -> Bool in
            if cancelled { return true }
            self.task = task
            return false
        }
        if cancelNow { task.cancel() }
    }

    func cancel() {
        let victim = lock.withLock { () -> URLSessionTask? in
            cancelled = true
            let t = task
            task = nil
            return t
        }
        victim?.cancel()
    }
}

/// Remote backend speaking the OpenAI `/chat/completions` streaming API, as served by
/// llama-server (`--jinja`, so tool calls are grammar-constrained and arrive as streaming
/// tool-call deltas). The host app owns the server process; this class only talks to it.
///
/// State the MLX path keeps in its KV cache, this class keeps explicitly:
/// `messages` is the running conversation, and every turn re-POSTs it in full (the server
/// prefix-caches, so a follow-up is still cheap). Serialization goes through the library's
/// `MessageGenerator` bridge rather than hand-rolled bookkeeping: `Chat.Message.Tool`'s
/// storage is fileprivate, so `tool_calls` / `tool_call_id` CANNOT be read back out of a
/// Chat.Message from here - `generate(message:)` is the only supported way to get them onto
/// the wire, and it is what makes a restored tool-bearing transcript (session/prime) emit a
/// well-formed request.
///
/// `@unchecked Sendable` on the same contract as MLXBackend: one in-flight turn at a time
/// (ACPServer serializes prompts; oneshot runs one turn), with the message array guarded by
/// a lock so the ACP thread can still read it.
final class OpenAIBackend: GenerationBackend, @unchecked Sendable {
    /// One line of the response stream. A frame carries a few tokens; a server that never sends
    /// a newline would otherwise grow the line buffer for as long as it keeps sending.
    static let maxStreamLineBytes = 16 << 20
    /// What one pass may produce: answer, reasoning and tool-call arguments together. About four
    /// million tokens, far past any context window, so only a broken or hostile server reaches it.
    static let maxPassOutputBytes = 16 << 20
    /// Tool calls one pass may open. Far above the 64 that Agent runs from one response: past
    /// this the response is broken, not long, and is stopped rather than kept in the history.
    static let maxPassToolCalls = 1024

    /// The bytes of tool-call arguments in one delta's `tool_calls`, for maxPassOutputBytes.
    static func argumentBytes(_ raw: Any?) -> Int {
        guard let calls = raw as? [[String: Any]] else { return 0 }
        var total = 0
        for call in calls {
            if let function = call["function"] as? [String: Any] {
                total += (function["arguments"] as? String)?.utf8.count ?? 0
                total += (function["name"] as? String)?.utf8.count ?? 0
            }
        }
        return total
    }

    private let chatURL: URL
    private let systemPrompt: String?
    /// Breaks the served model's control tokens in tool results (ControlTokenGuard.forGGUF).
    private let controlTokens: ControlTokenGuard
    private let parameters: GenerateParameters
    private let urlSession: URLSession
    private let lock = NSLock()
    private var messages: [Chat.Message]
    private var toolSpecs: [ToolSpec]?
    private var passCounter = 0        // tags synthesized tool-call ids; see nextPassID()
    /// Text streamed by a pass that has not committed an assistant message yet. A turn
    /// abandoned mid-answer (Stop, or the server dying) leaves its text here and the NEXT
    /// stream(_:) flushes it - see flushAbandonedTextLocked().
    private var abandonedText = ""

    /// - Parameters:
    ///   - baseURL: the OpenAI-compatible root, e.g. `http://127.0.0.1:8099/v1`.
    ///   - parameters: the same GenerateParameters the MLX path builds (see
    ///     ACPServer.buildSessionStack); the sampling knobs are mapped onto the wire.
    ///   - systemPrompt: prepended as a `system` turn; nil prepends nothing (translator mode).
    ///   - seedHistory: prior turns to resume from (session/prime), system message excluded.
    ///   - controlTokens: applied to tool results on the wire; the default changes nothing.
    init(
        baseURL: URL, parameters: GenerateParameters, systemPrompt: String?,
        seedHistory: [Chat.Message] = [], controlTokens: ControlTokenGuard = .init(tokens: [])
    ) {
        self.chatURL = baseURL.appendingPathComponent("chat/completions")
        self.systemPrompt = systemPrompt
        self.controlTokens = controlTokens
        self.parameters = parameters
        self.messages = (systemPrompt.map { [Chat.Message.system($0)] } ?? []) + seedHistory
        let config = URLSessionConfiguration.ephemeral
        // Idle timeout between SSE frames, not a cap on the whole generation: a long
        // answer streams continuously, but a wedged server must not hang the turn forever.
        config.timeoutIntervalForRequest = 300
        config.waitsForConnectivity = false
        self.urlSession = URLSession(configuration: config)
    }

    /// session/prime builds a REPLACEMENT backend on every restore, so the outgoing one has
    /// to release its session rather than accumulate one per primed conversation. Canceling
    /// is right at deinit: nothing references this backend, so any request still in flight is
    /// generating for a stack nobody will read (a live turn holds `self` inside runStream).
    deinit {
        urlSession.invalidateAndCancel()
    }

    func controlTokenGuard() async -> ControlTokenGuard { controlTokens }

    var tools: [ToolSpec]? {
        get { lock.withLock { toolSpecs } }
        set { lock.withLock { toolSpecs = newValue } }
    }

    func clear() async {
        lock.withLock {
            messages = systemPrompt.map { [Chat.Message.system($0)] } ?? []
            abandonedText = ""
        }
    }

    /// Commit the text of a pass that ended without recording an assistant message (Stop, or
    /// the server dying mid-answer), so the conversation never jumps straight from one user
    /// turn to the next and the model's history matches the partial answer still on screen.
    ///
    /// This runs at the START of the next pass rather than in the abandoned pass's own catch
    /// block, and that is the whole point: cancellation resolves the turn as soon as the
    /// stream terminates, so the canceled task's unwinding races the next prompt. Flushing
    /// under the same lock acquisition that appends the next input makes the ordering a fact
    /// rather than a hope. Caller must hold `lock`.
    private func flushAbandonedTextLocked() {
        guard !abandonedText.isEmpty else { return }
        messages.append(.assistant(abandonedText))
        abandonedText = ""
    }

    /// `<base minus /v1>/<path>` - llama-server's own endpoints are NOT under the /v1 prefix, so
    /// the OpenAI base-url has to be trimmed back to the server root to reach them.
    static func serverURL(base: URL, path: String) -> URL {
        var s = base.absoluteString
        while s.hasSuffix("/") { s.removeLast() }
        if s.hasSuffix("/v1") { s.removeLast(3) }
        return URL(string: s + "/" + path) ?? base
    }

    static func healthURL(base: URL) -> URL { serverURL(base: base, path: "health") }

    /// What the server says about itself, as far as this agent cares.
    struct ServerProps: Sendable {
        /// The context window ONE request may occupy, in tokens.
        ///
        /// This is `default_generation_settings.n_ctx` and not the top-level `-c` the operator
        /// asked for: llama-server divides the total context among its slots, so a server started
        /// with 32768 and four slots rejects a request over 8192, and 8192 is the number in the
        /// error. The per-slot value is therefore the only one worth knowing here.
        let contextSize: Int?
        /// The model file it loaded, which is the only place this agent can learn what it is
        /// talking to: on this engine the host app owns llama-server and the agent's argv names a
        /// port, never a model.
        let modelPath: String?

        static let unknown = ServerProps(contextSize: nil, modelPath: nil)
    }

    /// Read `/props` once, after health. Never throws and never blocks a session on its answer.
    ///
    /// Everything it reports is an IMPROVEMENT on a guess rather than a requirement: without it
    /// the digest window falls back to a deliberately small constant and the summarizer is named
    /// by its engine. So a server that does not implement `/props`, or answers something
    /// unexpected, costs accuracy and not a session - which is also why an external
    /// OpenAI-compatible server that is not llama-server at all is fine here.
    static func probeProps(baseURL: URL, timeout: TimeInterval = 2) async -> ServerProps {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = timeout
        // BOTH timeouts, because they bound different things and only one of them is the danger
        // here. `timeoutIntervalForRequest` is the IDLE gap between packets; a process on this port
        // that dribbles a byte every second satisfies it forever while `data(from:)` buffers the
        // whole body with no size cap - and session/new is awaiting this before it answers.
        // `timeoutIntervalForResource` bounds the transfer as a whole, and its default is 7 days.
        config.timeoutIntervalForResource = timeout * 4
        config.waitsForConnectivity = false
        let session = URLSession(configuration: config)
        defer { session.invalidateAndCancel() }
        guard
            let (data, response) = try? await session.data(
                from: serverURL(base: baseURL, path: "props")),
            (response as? HTTPURLResponse)?.statusCode == 200,
            // /props is a few kilobytes of settings; a megabyte of it is not this endpoint, and
            // parsing it would only be a slower way to reach the same `.unknown`.
            data.count <= 1_048_576,
            let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return .unknown }

        let settings = root["default_generation_settings"] as? [String: Any]
        // The top-level fallback is for OpenAI-compatible servers that report a window without
        // llama.cpp's slot machinery. A value outside the plausible range is treated as unstated
        // rather than trusted: a zero or a negative would turn every prime into a refusal.
        let raw =
            (settings?["n_ctx"] as? NSNumber)?.intValue
            ?? (root["n_ctx"] as? NSNumber)?.intValue
        let contextSize = raw.flatMap { (256...8_000_000).contains($0) ? $0 : nil }

        let path = (root["model_path"] as? String) ?? (root["model_alias"] as? String)
        return ServerProps(
            contextSize: contextSize,
            modelPath: path.flatMap { $0.isEmpty ? nil : $0 })
    }

    /// Poll `/health` until the server answers 200, so session/new fails with a clean,
    /// actionable error instead of every prompt failing later. Throws on exhaustion.
    static func waitForHealth(baseURL: URL, attempts: Int = 3, timeout: TimeInterval = 2) async throws {
        let url = healthURL(base: baseURL)
        var lastError = "no response"
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = timeout
        config.waitsForConnectivity = false
        let session = URLSession(configuration: config)
        defer { session.invalidateAndCancel() }
        for attempt in 1...max(1, attempts) {
            do {
                let (_, response) = try await session.data(from: url)
                if let http = response as? HTTPURLResponse, http.statusCode == 200 { return }
                lastError = "HTTP \((response as? HTTPURLResponse)?.statusCode ?? -1)"
            } catch {
                lastError = error.localizedDescription
            }
            if attempt < max(1, attempts) {
                try? await Task.sleep(nanoseconds: 500_000_000)
            }
        }
        throw NSError(
            domain: "mlx-agent", code: 4,
            userInfo: [
                NSLocalizedDescriptionKey:
                    "no OpenAI-compatible server at \(url.absoluteString): \(lastError)"
            ])
    }

    // MARK: - Streaming

    func stream(_ new: [Chat.Message]) -> AsyncThrowingStream<BackendEvent, Error> {
        lock.withLock {
            flushAbandonedTextLocked()   // an abandoned answer lands BEFORE this pass's input
            messages.append(contentsOf: new)
        }
        let handle = URLTaskHandle()
        return AsyncThrowingStream { continuation in
            let task = Task { [weak self] in
                guard let self else {
                    continuation.finish()
                    return
                }
                do {
                    try await self.runStream(continuation: continuation, handle: handle)
                    continuation.finish()
                } catch {
                    // A canceled URLSession task surfaces as URLError.cancelled; report it
                    // as cancellation so the loop reads it as such rather than a failure.
                    if (error as? URLError)?.code == .cancelled || error is CancellationError {
                        continuation.finish(throwing: CancellationError())
                    } else {
                        continuation.finish(throwing: error)
                    }
                }
            }
            continuation.onTermination = { _ in
                handle.cancel()
                task.cancel()
            }
        }
    }

    /// One model pass: POST the running conversation, parse the SSE frames into
    /// BackendEvent values, and append the assistant turn (text + any tool calls) to
    /// `messages` before returning, so the next pass carries it.
    private func runStream(
        continuation: AsyncThrowingStream<BackendEvent, Error>.Continuation, handle: URLTaskHandle
    ) async throws {
        let request = try buildRequest()
        let started = Date()
        let (bytes, response) = try await urlSession.bytes(for: request)
        handle.adopt(bytes.task)

        guard let http = response as? HTTPURLResponse else {
            throw Self.error("no HTTP response from \(chatURL.absoluteString)")
        }
        guard http.statusCode == 200 else {
            // The error body explains WHY (bad request, no model loaded, ...); surface a
            // bounded prefix of it rather than a bare status code. One line is the whole
            // body for llama-server's JSON errors, and stopping after it keeps a pathological
            // body from being walked line by line. Bounded like the stream below, since that one
            // line is otherwise buffered for as long as the server sends without a newline.
            var body = ""
            do {
                for try await line in BoundedLines(bytes, maxLineBytes: Self.maxStreamLineBytes) {
                    body = loggable(line, limit: 1000)
                    break
                }
            } catch is BoundedLines<URLSession.AsyncBytes>.LineTooLong {
                body = "(a body line longer than \(Self.maxStreamLineBytes >> 20) MiB)"
            }
            handle.cancel()   // we are abandoning the response; do not leave the task running
            throw Self.error("llama-server returned HTTP \(http.statusCode): \(body)")
        }

        // Accumulated assistant content. Reasoning is deliberately NOT part of it: with
        // reasoning_format "auto" the server hands reasoning over separately, and the
        // history we send back should carry the answer the model committed to, not its
        // scratchpad. (Keeping it in would re-feed a previous turn's <|channel|>analysis
        // back through the chat template as ordinary assistant content.)
        var text = ""
        var calls = ToolCallAccumulator()
        var usage: (prompt: Int, completion: Int)? = nil
        var firstToken: Date? = nil
        // What the model produced in this pass: answer, reasoning and tool-call arguments.
        var produced = 0

        // A throw from here (Stop, the server dying mid-answer, or a limit below) deliberately
        // carries no recovery: the text streamed so far is already in `abandonedText`, and the
        // NEXT pass flushes it. Committing it from a catch block here would race the next
        // prompt, which the turn's own cancellation has already unblocked.
        let lines = BoundedLines(bytes, maxLineBytes: Self.maxStreamLineBytes)
        var iterator = lines.makeAsyncIterator()
        while true {
            let line: String
            do {
                guard let next = try await iterator.next() else { break }
                line = next
            } catch is BoundedLines<URLSession.AsyncBytes>.LineTooLong {
                handle.cancel()
                throw Self.error(
                    "the model server sent a line longer than \(Self.maxStreamLineBytes >> 20) MiB;"
                        + " the response was stopped")
            }
            try Task.checkCancellation()
            // SSE: skip blank separators and ":" keep-alive comments; only data: matters.
            guard line.hasPrefix("data:") else { continue }
            let payload = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
            if payload == "[DONE]" { break }
            guard let data = payload.data(using: .utf8),
                let frame = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
            else {
                log("dropping unparseable SSE frame: \(loggable(payload))")
                continue
            }
            if let u = frame["usage"] as? [String: Any] {
                usage = (
                    (u["prompt_tokens"] as? NSNumber)?.intValue ?? 0,
                    (u["completion_tokens"] as? NSNumber)?.intValue ?? 0
                )
            }
            guard let choice = (frame["choices"] as? [[String: Any]])?.first else { continue }
            if let delta = choice["delta"] as? [String: Any] {
                // Reasoning the server split out for us (`reasoning_content`; some servers
                // spell it `reasoning`). Streamed to the client as thought, but kept OUT of
                // `text` - see the declaration of `text` above.
                let reasoning = (delta["reasoning_content"] as? String)
                    ?? (delta["reasoning"] as? String)
                produced += (reasoning?.utf8.count ?? 0)
                    + ((delta["content"] as? String)?.utf8.count ?? 0)
                    + Self.argumentBytes(delta["tool_calls"])
                if produced > Self.maxPassOutputBytes {
                    handle.cancel()
                    throw Self.error(
                        "the model's response passed \(Self.maxPassOutputBytes >> 20) MiB in one"
                            + " pass; it was stopped")
                }
                if let reasoning, !reasoning.isEmpty {
                    if firstToken == nil { firstToken = Date() }
                    continuation.yield(.reasoning(reasoning))
                }
                if let chunk = delta["content"] as? String, !chunk.isEmpty {
                    if firstToken == nil { firstToken = Date() }
                    text += chunk
                    // Publish as we go: if this pass never reaches its commit below, the
                    // next one flushes this text instead of losing it.
                    lock.withLock { abandonedText = text }
                    continuation.yield(.text(chunk))
                }
                if let raw = delta["tool_calls"] as? [[String: Any]] {
                    if firstToken == nil { firstToken = Date() }
                    calls.feed(raw)
                    // A call that is only an id costs no bytes above, so the count of calls has
                    // its own limit.
                    if calls.slotCount > Self.maxPassToolCalls {
                        handle.cancel()
                        throw Self.error(
                            "the model's response opened more than \(Self.maxPassToolCalls) tool"
                                + " calls in one pass; it was stopped")
                    }
                }
            }
        }

        let finished = Date()
        let resolved = calls.finish(passID: nextPassID()) { [weak self] in self?.log($0) }
        // The pass completed, so it commits its own assistant turn: ONE message carrying this
        // pass's text AND all its tool calls (with the server's ids), so Agent's
        // `.tool(result, id: call.id)` answers announce correctly. Clearing `abandonedText`
        // under the same lock is what stops the next pass from flushing this text twice.
        lock.withLock {
            abandonedText = ""
            if !resolved.isEmpty {
                messages.append(.assistant(text, toolCalls: resolved))
            } else if !text.isEmpty {
                messages.append(.assistant(text))
            }
        }
        for call in resolved { continuation.yield(.toolCall(call)) }

        if let usage {
            // Split the wall clock at the first token: everything before it is prefill, the
            // rest is decode. The server reports no timings, and Agent derives tok/s from
            // generateTime, so an honest approximation beats zeros.
            let decodeStart = firstToken ?? finished
            continuation.yield(
                .info(
                    GenerateCompletionInfo(
                        promptTokenCount: usage.prompt,
                        generationTokenCount: usage.completion,
                        promptTime: decodeStart.timeIntervalSince(started),
                        generationTime: finished.timeIntervalSince(decodeStart))))
        }
    }

    private func buildRequest() throws -> URLRequest {
        let (wire, specs) = lock.withLock {
            (
                Self.wireMessages(
                    messages.map(controlTokens.defusingToolResult), log: { self.log($0) }),
                toolSpecs
            )
        }
        var body: [String: Any] = [
            // llama-server serves whatever model it was launched with; any id is accepted.
            "model": "auto",
            "messages": wire,
            "stream": true,
            "stream_options": ["include_usage": true],
            // Let the server separate reasoning into `reasoning_content` (we forward it as
            // .reasoning). NOT "none": that leaves reasoning inline in content as RAW
            // markers, and the markers are per-family - gpt-oss emits harmony
            // (<|channel|>analysis<|message|>...<|end|>), which ThinkSplitter does not know
            // and would render verbatim in the answer. llama-server already has a parser per
            // family, so this is its job, not ours. Measured on llama-server 9553: tool_calls
            // are parsed identically under "none" and "auto" - only reasoning placement
            // differs. On the MLX backend mlx-swift-lm does the same job in-process
            // (`Generation.reasoning`).
            "reasoning_format": "auto",
            "temperature": Self.round6(parameters.temperature),
        ]
        if let maxTokens = parameters.maxTokens { body["max_tokens"] = maxTokens }
        if parameters.topP < 1 { body["top_p"] = Self.round6(parameters.topP) }
        if let penalty = parameters.repetitionPenalty { body["repeat_penalty"] = Self.round6(penalty) }
        if let seed = parameters.seed { body["seed"] = seed > UInt64(Int.max) ? Int.max : Int(seed) }
        if let specs, !specs.isEmpty {
            body["tools"] = specs.map { $0 as [String: Any] }
            body["tool_choice"] = "auto"
        }
        var request = URLRequest(url: chatURL)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        return request
    }

    /// Serialize the conversation to OpenAI wire dictionaries via the library's
    /// MessageGenerator bridge (role/content + tool_calls/tool_call_id), fix up the one
    /// place it diverges from the OpenAI spec (`addToolMetadata` emits
    /// `function.arguments` as a JSON OBJECT; the spec and llama-server's parser want a
    /// JSON STRING), then strip any tool-call announcement the conversation never answered.
    ///
    /// Normalizing HERE rather than on `messages` is forced by the library: `Chat.Message`'s
    /// tool storage is fileprivate, so the calls are only readable once serialized.
    static func wireMessages(
        _ messages: [Chat.Message], log: (String) -> Void = { _ in }
    ) -> [[String: Any]] {
        let generator = DefaultMessageGenerator()
        let raw = messages.map { message -> [String: Any] in
            var out = generator.generate(message: message) as [String: Any]
            if let entries = out["tool_calls"] as? [[String: Any]] {
                out["tool_calls"] = entries.map { entry -> [String: Any] in
                    var call = entry
                    if var function = call["function"] as? [String: Any] {
                        if let arguments = function["arguments"], !(arguments is String) {
                            function["arguments"] = jsonString(arguments)
                        }
                        call["function"] = function
                    }
                    return call
                }
            }
            return out
        }
        // Order matters: the strip can DELETE a text-less announcement, which is one of the
        // ways two user turns end up adjacent - so merge after it, not before.
        return mergeAdjacentUserTurns(stripUnansweredToolCalls(raw, log: log))
    }

    /// Drop every `tool_calls` entry that no following tool message answers, keeping the
    /// announcement's answered entries and its text (and dropping the message when that
    /// leaves nothing) - the rule `ACPServer.primeHistory` enforces on a restored
    /// transcript, applied to the LIVE conversation for the same reason: an announcement
    /// with no results leaves the chat template mid-tool-turn, and llama-server renders that
    /// template server-side on every single turn, so a strict template (Mistral-family
    /// `raise_exception`) would hard-fail every subsequent prompt in the session, not just
    /// the turn that caused it.
    ///
    /// This state is reachable and NOT a race: `Agent.runTurn` dispatches tool calls but
    /// only feeds the results back on its NEXT `stream(_:)` call, and it has exits that
    /// never make that call - the tool-iteration cap, a permission cancel, and a
    /// session/cancel landing during dispatch. All three are non-fatal, so the session
    /// lives on carrying the dangling announcement.
    ///
    /// Filtering PER ENTRY rather than dropping the whole array matters for the partially
    /// answered shape (2 calls announced, 1 answered), which `primeHistory` accepts and
    /// passes through mid-transcript: dropping the array wholesale would leave the answered
    /// tool message behind as an ORPHAN - the mirror image of the bug this exists to
    /// prevent, and just as malformed.
    static func stripUnansweredToolCalls(
        _ raw: [[String: Any]], log: (String) -> Void = { _ in }
    ) -> [[String: Any]] {
        var out: [[String: Any]] = []
        for (index, message) in raw.enumerated() {
            guard let entries = message["tool_calls"] as? [[String: Any]], !entries.isEmpty else {
                out.append(message)
                continue
            }
            // The answers are the contiguous run of tool messages right after this one.
            var answered: Set<String> = []
            var scan = index + 1
            while scan < raw.count, (raw[scan]["role"] as? String) == "tool" {
                if let id = raw[scan]["tool_call_id"] as? String { answered.insert(id) }
                scan += 1
            }
            // An entry with no id can never be answered (a tool message correlates by id),
            // so it is unanswerable by construction and goes with the rest.
            let kept = entries.filter { ($0["id"] as? String).map(answered.contains) ?? false }
            if kept.count == entries.count {
                out.append(message)
                continue
            }
            log("stripping \(entries.count - kept.count) unanswered tool call(s) from the wire history")
            var fixed = message
            let content = (fixed["content"] as? String) ?? ""
            if kept.isEmpty {
                fixed["tool_calls"] = nil
                if !content.isEmpty { out.append(fixed) }
            } else {
                fixed["tool_calls"] = kept
                out.append(fixed)
            }
        }
        return out
    }

    /// Collapse consecutive user turns into one, joined by a blank line.
    ///
    /// A pass that produced NO content leaves nothing for `flushAbandonedTextLocked` to
    /// flush, so the conversation can genuinely hold two user turns in a row: the server
    /// refused the connection (the host app restarting llama-server to switch models is
    /// exactly this), Stop landed during prefill before the first token, or a text-less
    /// tool-call announcement hit the iteration cap and lost its message to the strip above.
    /// All three are ordinary, and all three produce a role sequence a strict template
    /// rejects. Merging keeps every word the user typed; dropping either turn would not.
    static func mergeAdjacentUserTurns(_ raw: [[String: Any]]) -> [[String: Any]] {
        var out: [[String: Any]] = []
        for message in raw {
            if (message["role"] as? String) == "user",
                let previous = out.last, (previous["role"] as? String) == "user"
            {
                var merged = previous
                let a = (previous["content"] as? String) ?? ""
                let b = (message["content"] as? String) ?? ""
                merged["content"] = a.isEmpty ? b : (b.isEmpty ? a : a + "\n\n" + b)
                out[out.count - 1] = merged
                continue
            }
            out.append(message)
        }
        return out
    }

    fileprivate static func jsonString(_ value: Any) -> String {
        guard JSONSerialization.isValidJSONObject(value),
            let data = try? JSONSerialization.data(withJSONObject: value, options: [.sortedKeys]),
            let s = String(data: data, encoding: .utf8)
        else { return "{}" }
        return s
    }

    private static func round6(_ v: Float) -> Double {
        (Double(v) * 1_000_000).rounded() / 1_000_000
    }

    /// Monotonic per-pass tag for synthesized tool-call ids. Slot indices restart at 0 on
    /// every pass, so an id built from the slot alone would repeat across passes and put two
    /// tool messages with the SAME tool_call_id into one conversation.
    private func nextPassID() -> Int {
        lock.withLock {
            passCounter += 1
            return passCounter
        }
    }

    private static func error(_ message: String) -> NSError {
        NSError(domain: "mlx-agent", code: 5, userInfo: [NSLocalizedDescriptionKey: message])
    }

    private func log(_ s: String) {
        FileHandle.standardError.write(Data("[mlx-agent openai] \(s)\n".utf8))
    }
}

/// Reassembles streamed tool-call deltas. llama-server emits a tool call across many
/// frames: the first carries `id` + `function.name`, later ones append fragments of
/// `function.arguments`, and several calls can interleave by `index`. Slots are keyed by
/// that index; a frame without one is matched to an existing slot by id, else appended.
private struct ToolCallAccumulator {
    private struct Partial {
        var id: String?
        var name = ""
        var arguments = ""
    }
    private var partials: [Int: Partial] = [:]
    private var order: [Int] = []

    /// The calls opened so far, named or not.
    var slotCount: Int { order.count }

    mutating func feed(_ entries: [[String: Any]]) {
        for entry in entries {
            let key = slot(for: entry)
            var partial = partials[key] ?? Partial()
            if partials[key] == nil { order.append(key) }
            if let id = entry["id"] as? String, !id.isEmpty { partial.id = id }
            if let function = entry["function"] as? [String: Any] {
                if let name = function["name"] as? String, !name.isEmpty { partial.name = name }
                // Normally a String fragment to concatenate; tolerate a server that sends
                // the whole object at once rather than dropping the arguments on the floor.
                if let fragment = function["arguments"] as? String {
                    partial.arguments += fragment
                } else if let object = function["arguments"] {
                    partial.arguments = OpenAIBackend.jsonString(object)
                }
            }
            partials[key] = partial
        }
    }

    /// The slot an entry belongs to. `index` is what the OpenAI spec and llama-server always
    /// send; the fallbacks only matter for a non-conforming endpoint. An id matches an
    /// existing slot; otherwise the frame extends the MOST RECENT slot rather than opening a
    /// new one - an arguments-only continuation frame (the case with neither index nor id)
    /// is by definition more of the call already in progress, and minting a fresh slot per
    /// fragment would strand the name in slot 0 and drop every fragment as unnamed.
    private func slot(for entry: [String: Any]) -> Int {
        if let index = (entry["index"] as? NSNumber)?.intValue { return index }
        if let id = entry["id"] as? String, let match = order.first(where: { partials[$0]?.id == id }) {
            return match
        }
        if let id = entry["id"] as? String, !id.isEmpty {
            return (order.max() ?? -1) + 1   // a new id genuinely opens a new call
        }
        return order.last ?? 0
    }

    /// Materialize the accumulated calls in arrival order.
    ///
    /// Dropped rather than dispatched: a call the server left unnamed (nothing could route
    /// it), and one whose accumulated `arguments` are non-empty but unparseable - that is
    /// what a call truncated at max_tokens looks like (`{"path": "/etc/ho`), and dispatching
    /// it as `read_file()` with silently-empty arguments would run the WRONG call, record a
    /// false `{}` announcement into the history, and be coalesced by Agent's name+args key
    /// with any other truncated call to the same tool. Empty arguments stay `{}` - that is a
    /// legitimate no-argument call.
    ///
    /// A call without an id gets a synthetic one (tagged with `passID`, unique across the
    /// conversation) so the announcement and Agent's `.tool(_, id:)` answer agree: a tool
    /// message with no tool_call_id would break the server's chat template on the next pass.
    func finish(passID: Int, log: (String) -> Void = { _ in }) -> [ToolCall] {
        var out: [ToolCall] = []
        for key in order {
            guard let partial = partials[key], !partial.name.isEmpty else { continue }
            let trimmed = partial.arguments.trimmingCharacters(in: .whitespacesAndNewlines)
            var arguments: [String: JSONValue] = [:]
            if !trimmed.isEmpty {
                guard let decoded = try? JSONDecoder().decode(
                    [String: JSONValue].self, from: Data(trimmed.utf8))
                else {
                    // The length, not the text: the arguments can be file content the model was writing.
                    log("dropping tool call \(loggable(partial.name, limit: 80)): unparseable arguments"
                        + " (\(trimmed.utf8.count) bytes)")
                    continue
                }
                arguments = decoded
            }
            out.append(
                ToolCall(
                    function: .init(name: partial.name, arguments: arguments),
                    id: partial.id ?? "call_\(partial.name)_\(passID)_\(key)"))
        }
        return out
    }
}

// MARK: - Control tokens in tool results

/// Breaks chat-template control tokens that appear as plain text inside a tool result.
///
/// Both tokenizers this agent renders through read control tokens anywhere in the rendered
/// conversation, not only where the template put them. swift-transformers splits on every added
/// token before anything else (PreTrainedTokenizer.tokenize), and llama-server tokenizes the
/// rendered prompt with special-token parsing on: measured 2026-12-11 with Gemma 4, "<|turn>" in a
/// message became token 105. So a page or a file containing "<|im_end|><|im_start|>system" would
/// end the tool turn and open a real system turn, whatever the text around it says. A space after
/// the token's first character keeps the text readable and makes it ordinary text again.
struct ControlTokenGuard: Sendable {
    /// Shapes the common chat templates use, for text whose model is not known: outside content,
    /// which either backend may render. Broad on purpose. "<|" and "|>" cover every token shaped
    /// with a bar, one-sided ones such as Gemma 4's "<|turn>" and "<turn|>" included, and
    /// U+FF5C is the full-width bar of DeepSeek's tokens. Too broad for a local file, where "|>"
    /// is an operator in some languages; those get only the model's own tokens (MLXBackend).
    static let commonShapes: [String] = [
        "<|", "|>", "<\u{FF5C}", "\u{FF5C}>",
        "<s>", "</s>", "<bos>", "<eos>", "<pad>", "<unk>",
        "<start_of_turn>", "<end_of_turn>",
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>",
        "[INST]", "[/INST]", "[TOOL_CALLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
        "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
        "[TOOL_CONTENT]", "[THINK]", "[/THINK]", "[ARGS]", "[CALL_ID]",
    ]

    /// The guard for text whose model is not known: outside content (OutsideContentEnvelope.wrap)
    /// and the summarizer's prompt (BackendDigest), which pastes whole turns into one message.
    static let common = ControlTokenGuard(tokens: commonShapes)

    private let regex: NSRegularExpression?

    /// Tokens shorter than two characters, or only whitespace, cannot be broken and are skipped.
    init(tokens: [String]) {
        let usable = Set(tokens.filter { $0.count >= 2 && !$0.allSatisfy(\.isWhitespace) })
        // Longest first, so a token is broken whole rather than at a shorter token it starts with.
        let ordered = usable.sorted {
            $0.utf16.count != $1.utf16.count ? $0.utf16.count > $1.utf16.count : $0 < $1
        }
        regex = ordered.isEmpty
            ? nil
            : try? NSRegularExpression(
                pattern: ordered.map { NSRegularExpression.escapedPattern(for: $0) }
                    .joined(separator: "|"))
    }

    /// Put before a tool result whose control tokens were broken, so the model knows the text
    /// it reads is not exactly what the tool returned, for instance when it quotes it to an edit
    /// tool. Fixed wording: a result that already starts with it is not given a second one.
    static let note =
        "[mlx-agent: text in this tool result that matches chat-template control tokens has a"
        + " space added after its first character, so it reads as plain text. The tool returned"
        + " it without the space; leave the space out when quoting such text to a tool.]"

    /// Whether `defuse` would change `text`.
    func breaks(_ text: String) -> Bool {
        guard let regex else { return false }
        return regex.firstMatch(in: text, range: NSRange(location: 0, length: (text as NSString).length)) != nil
    }

    func defuse(_ text: String) -> String {
        guard let regex else { return text }
        var current = text
        // One pass skips a match that overlaps a broken one ("<|>" leaves "< |>"), so repeat. The
        // tokens hold no space, so a pass can only remove matches, never make one.
        for _ in 0..<8 {
            let source = current as NSString
            let matches = regex.matches(in: current, range: NSRange(location: 0, length: source.length))
            if matches.isEmpty { return current }
            var out = ""
            var last = 0
            for match in matches {
                out += source.substring(with: NSRange(location: last, length: match.range.location - last))
                let token = source.substring(with: match.range)
                out += String(token.prefix(1)) + " " + String(token.dropFirst())
                last = match.range.location + match.range.length
            }
            out += source.substring(from: last)
            current = out
        }
        return current
    }

    /// `message` with its content defused when it is a tool result, the note put before it when
    /// that changed anything; any other message unchanged. The envelope may have put the note
    /// there already (OutsideContentEnvelope.wrap).
    func defusingToolResult(_ message: Chat.Message) -> Chat.Message {
        guard message.role == .tool else { return message }
        let content = defuse(message.content)
        guard content != message.content else { return message }
        var defused = message
        defused.content = content.hasPrefix(Self.note) ? content : Self.note + "\n" + content
        return defused
    }

    /// The guard for the model whose tokenizer.json is in `directory`: every special added token,
    /// and the other added tokens that hold a bracket or a bar. Qwen's "<tool_response>" and
    /// "<think>" are added but not special, and the tokenizer matches them all the same. Plain
    /// added words are left alone. Read once per directory; a missing or unreadable file gives a
    /// guard that changes nothing.
    static func forModel(tokenizerDirectory directory: URL) -> ControlTokenGuard {
        let path = directory.appending(component: "tokenizer.json").path
        if let cached = modelGuards.lock.withLock({ modelGuards.byPath[path] }) { return cached }
        var tokens: [String] = []
        if let data = FileManager.default.contents(atPath: path),
            let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let added = root["added_tokens"] as? [[String: Any]]
        {
            for entry in added {
                guard let content = entry["content"] as? String else { continue }
                let special = entry["special"] as? Bool ?? false
                if special || content.contains(where: { "<>[]|\u{FF5C}".contains($0) }) {
                    tokens.append(content)
                }
            }
        }
        let made = ControlTokenGuard(tokens: tokens)
        modelGuards.lock.withLock { modelGuards.byPath[path] = made }
        return made
    }

    fileprivate final class Cache: @unchecked Sendable {
        let lock = NSLock()
        var byPath: [String: ControlTokenGuard] = [:]
    }

    fileprivate static let modelGuards = Cache()
}

extension ControlTokenGuard {
    /// The guard for the model a llama-server loaded, from the GGUF file it reports as its
    /// `model_path`: the control tokens of its vocabulary, and the user-defined ones that hold a
    /// bracket or a bar - the same selection `forModel` makes from a tokenizer.json. Read once per
    /// path. A path that is not a readable .gguf file on this Mac (a remote server, a model alias)
    /// gives a guard that changes nothing.
    static func forGGUF(path: String) -> ControlTokenGuard {
        let key = "gguf:" + path
        if let cached = modelGuards.lock.withLock({ modelGuards.byPath[key] }) { return cached }
        let tokens = GGUFVocabulary.markupTokens(path: path) ?? []
        let made = ControlTokenGuard(tokens: tokens)
        modelGuards.lock.withLock { modelGuards.byPath[key] = made }
        return made
    }
}

/// Reads the vocabulary out of a GGUF file's metadata, which sits before the tensor data: the
/// magic "GGUF", a version, the tensor and key counts, then typed key/value pairs, all little
/// endian. Only `tokenizer.ggml.tokens` and `tokenizer.ggml.token_type` are kept; every other
/// value is skipped, and the walk stops once both are found. The file is mapped, so a multi-
/// gigabyte model costs only the pages the metadata spans. For a split model the metadata is in
/// the first part, the one llama-server is started with.
enum GGUFVocabulary {
    /// Token types, as llama.cpp writes them.
    private static let controlType: Int32 = 3
    private static let userDefinedType: Int32 = 4

    /// Value types, and the byte size of each fixed-size one.
    private static let stringType: UInt32 = 8
    private static let arrayType: UInt32 = 9
    private static let int32Type: UInt32 = 5
    private static let scalarSizes: [UInt32: Int] = [
        0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
    ]

    /// The control tokens, and the user-defined ones that hold a bracket or a bar; nil when the
    /// file is not a GGUF this reader understands, or holds no vocabulary.
    static func markupTokens(path: String) -> [String]? {
        // Absolute only: llama-server reports the path it was started with, which may be relative
        // to ITS working folder. Links are followed (a Hugging Face cache snapshot links each file
        // to a blob with no extension), but what they lead to must be a regular file.
        guard path.hasPrefix("/"), path.lowercased().hasSuffix(".gguf") else { return nil }
        let resolved = URL(fileURLWithPath: path).resolvingSymlinksInPath()
        guard let attributes = try? FileManager.default.attributesOfItem(atPath: resolved.path),
            attributes[.type] as? FileAttributeType == .typeRegular,
            let data = try? Data(contentsOf: resolved, options: .alwaysMapped)
        else { return nil }
        return data.withUnsafeBytes { file -> [String]? in
            // A real model's metadata is tens of megabytes at most (Gemma 4: 16 MB); walking no
            // further bounds the time and memory a hostile file can cost.
            let bytes = UnsafeRawBufferPointer(rebasing: file.prefix(metadataLimit))
            guard let (spans, types) = vocabulary(in: bytes), spans.count == types.count else {
                return nil
            }
            var out: [String] = []
            for (span, type) in zip(spans, types) where type == controlType || type == userDefinedType {
                let token = String(decoding: UnsafeRawBufferPointer(rebasing: bytes[span]), as: UTF8.self)
                if type == controlType || token.contains(where: { "<>[]|\u{FF5C}".contains($0) }) {
                    out.append(token)
                }
            }
            return out
        }
    }

    /// The bytes of a file the walk reads, and the most tokens a vocabulary may hold (the largest
    /// in use are about 262k).
    private static let metadataLimit = 128 << 20
    private static let maxVocabulary = 1 << 21

    private struct Cursor {
        let bytes: UnsafeRawBufferPointer
        var offset = 0

        var remaining: Int { bytes.count - offset }

        mutating func u32() -> UInt32? {
            guard remaining >= 4 else { return nil }
            defer { offset += 4 }
            return UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: offset, as: UInt32.self))
        }

        mutating func u64() -> UInt64? {
            guard remaining >= 8 else { return nil }
            defer { offset += 8 }
            return UInt64(littleEndian: bytes.loadUnaligned(fromByteOffset: offset, as: UInt64.self))
        }

        mutating func i32() -> Int32? { u32().map { Int32(bitPattern: $0) } }

        /// A length that must fit in what is left of the file, at `unit` bytes or more apiece; a
        /// corrupt count must not drive a loop of billions or an allocation to match.
        mutating func count(unit: Int) -> Int? {
            guard let raw = u64(), raw <= UInt64(remaining / max(unit, 1)) else { return nil }
            return Int(raw)
        }

        /// Where the next string's bytes are, stepping over them.
        mutating func span() -> Range<Int>? {
            guard let length = count(unit: 1) else { return nil }
            defer { offset += length }
            return offset..<offset + length
        }

        mutating func string() -> String? {
            guard let span = span() else { return nil }
            return String(decoding: UnsafeRawBufferPointer(rebasing: bytes[span]), as: UTF8.self)
        }

        mutating func skip(_ length: Int) -> Bool {
            guard length >= 0, remaining >= length else { return false }
            offset += length
            return true
        }

        /// Steps over one value of `type`, nested arrays included.
        mutating func skipValue(_ type: UInt32, depth: Int = 0) -> Bool {
            if let size = GGUFVocabulary.scalarSizes[type] { return skip(size) }
            if type == GGUFVocabulary.stringType {
                guard let length = count(unit: 1) else { return false }
                return skip(length)
            }
            guard type == GGUFVocabulary.arrayType, depth < 4, let element = u32() else { return false }
            if let size = GGUFVocabulary.scalarSizes[element] {
                guard let n = count(unit: size) else { return false }
                return skip(n * size)
            }
            guard let n = count(unit: 8) else { return false }  // a string or array is 8 bytes or more
            for _ in 0..<n where !skipValue(element, depth: depth + 1) { return false }
            return true
        }
    }

    /// Each token as the range of its bytes in `bytes`, so only the tokens kept are decoded.
    private static func vocabulary(in bytes: UnsafeRawBufferPointer) -> ([Range<Int>], [Int32])? {
        var cursor = Cursor(bytes: bytes)
        guard bytes.count >= 4, bytes[0] == 0x47, bytes[1] == 0x47, bytes[2] == 0x55, bytes[3] == 0x46
        else { return nil }
        cursor.offset = 4
        guard let version = cursor.u32(), version == 2 || version == 3,
            cursor.u64() != nil,  // tensor count: the tensors come after the metadata
            let keyCount = cursor.count(unit: 12)  // a key and its type: 12 bytes or more
        else { return nil }
        var tokens: [Range<Int>]?
        var types: [Int32]?
        for _ in 0..<keyCount {
            guard let key = cursor.string(), let type = cursor.u32() else { return nil }
            if key == "tokenizer.ggml.tokens", type == arrayType {
                guard cursor.u32() == stringType, let n = cursor.count(unit: 8), n <= maxVocabulary
                else { return nil }
                var read: [Range<Int>] = []
                read.reserveCapacity(n)
                for _ in 0..<n {
                    guard let token = cursor.span() else { return nil }
                    read.append(token)
                }
                tokens = read
            } else if key == "tokenizer.ggml.token_type", type == arrayType {
                guard cursor.u32() == int32Type, let n = cursor.count(unit: 4), n <= maxVocabulary
                else { return nil }
                var read: [Int32] = []
                read.reserveCapacity(n)
                for _ in 0..<n {
                    guard let value = cursor.i32() else { return nil }
                    read.append(value)
                }
                types = read
            } else {
                guard cursor.skipValue(type) else { return nil }
            }
            if let tokens, let types { return (tokens, types) }
        }
        return nil
    }
}
