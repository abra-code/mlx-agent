// ThinkSplitter.swift - raw model text -> thought / message segments.
//
// Pure string logic with no MLX dependency, in its own target for the same reason
// Chunking is: it can then be unit-tested WITHOUT compiling MLX or the Metal toolchain
// (see the UnitTests scheme). It used to live in ACPServer.swift, which links MLX, and
// so went untested - and shipped the carry-over bug the tests here now pin down.
//
// This is the ONE place that decides thought vs message for text the model emitted
// inline. Text that is ALREADY classified must NOT come through here - see BackendEvent's
// `.message` / `.reasoning`:
//
//   - llama-server splits reasoning into `reasoning_content` for every family it has a
//     parser for (harmony, Gemma 4's channels, <think>, ...).
//   - mlx-swift-lm (3.33+) splits it into `Generation.reasoning` for every model that
//     declares a reasoning protocol (Qwen3 and relatives, DeepSeek-R1 and its distills,
//     Gemma 4's labeled channels) or speaks a framed one (GPT-OSS's harmony).
//
// What is left for this splitter is the de-facto standard vocabulary, inline:
//
//   <think>...</think>
//
// on raw `delta.content` from an OpenAI-compatible server that does not split reasoning
// out, and on the MLX path for a model that declares no reasoning protocol (MLXBackend's
// fallback). It used to understand Gemma 4's `<|channel>LABEL\n...<channel|>` as well,
// because mlx-swift-lm passed that through as text; that went once the library learned
// the channel protocol itself.

import Foundation

/// Splits a raw model stream into thought and message segments, tolerating markers that
/// straddle chunk boundaries.
///
/// Lifetime: one splitter per model pass is NOT required - the state is deliberately
/// carried across passes so a reasoning block may span a tool call - but `flush()` MUST be
/// called at the end of every pass. See the note on `flush()`.
public final class ThinkSplitter {
    public enum Kind: Sendable { case thought, message }

    private var buffer = ""
    /// Inside `<think>...</think>`. Carried across passes; see `flush()`.
    private var inThink = false

    private let thinkOpen = "<think>"
    private let thinkClose = "</think>"

    /// How much of the tail to hold back: the longest marker minus one, i.e. the longest
    /// possible incomplete marker prefix. Anything shorter than a full marker could still
    /// be completed by the next chunk, so it cannot be emitted yet.
    private var keep: Int { max(thinkOpen.count, thinkClose.count) - 1 }

    public init() {}

    /// Feed one chunk of raw model text. Returns the segments that can be classified with
    /// certainty; a trailing `keep` characters may be withheld pending the next chunk.
    public func feed(_ s: String) -> [(Kind, String)] {
        buffer += s
        var out: [(Kind, String)] = []

        while true {
            let marker = inThink ? thinkClose : thinkOpen
            let kind: Kind = inThink ? .thought : .message
            guard let r = buffer.range(of: marker) else {
                holdBack(as: kind, into: &out)
                break
            }
            take(upTo: r, as: kind, into: &out)
            inThink.toggle()
        }

        return out
    }

    /// Emit whatever is still held back. MUST be called at the end of EVERY model pass,
    /// not just at the end of a turn: once a pass's stream ends no further chunk can
    /// complete a straddling marker, so the withheld tail is final text. Skipping this
    /// (as the tool-call path used to) strands up to `keep` characters in the buffer,
    /// where they silently become the PREFIX of the next pass's first segment - e.g. a
    /// model emitting "<|channel|>" right before a tool call had "<|ch" emitted and
    /// "annel|>" reappear glued to the front of its post-tool answer.
    ///
    /// The state is intentionally NOT reset: a reasoning block may legitimately span a
    /// tool call, and the text after it is still thought.
    public func flush() -> [(Kind, String)] {
        guard !buffer.isEmpty else { return [] }
        let seg: (Kind, String) = (inThink ? .thought : .message, buffer)
        buffer = ""
        return [seg]
    }

    // MARK: - Buffer mechanics

    /// Emit everything before `marker` as `kind`, then drop the marker itself.
    private func take(
        upTo marker: Range<String.Index>, as kind: Kind, into out: inout [(Kind, String)]
    ) {
        let before = String(buffer[buffer.startIndex ..< marker.lowerBound])
        if !before.isEmpty { out.append((kind, before)) }
        buffer.removeSubrange(buffer.startIndex ..< marker.upperBound)
    }

    /// No marker in sight: emit all but the tail that could still become one.
    private func holdBack(as kind: Kind, into out: inout [(Kind, String)]) {
        guard buffer.count > keep else { return }
        let end = buffer.index(buffer.endIndex, offsetBy: -keep)
        let emit = String(buffer[buffer.startIndex ..< end])
        if !emit.isEmpty { out.append((kind, emit)) }
        buffer = String(buffer[end...])
    }
}
