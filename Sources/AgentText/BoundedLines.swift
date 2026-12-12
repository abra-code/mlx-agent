// BoundedLines.swift - the lines of a byte stream, with a cap on one line.
//
// Foundation's `AsyncLineSequence` (`bytes.lines`) buffers a line until its newline arrives, with
// no cap, so a peer that never sends one grows that buffer for as long as it keeps sending. This
// is the same reading with a limit: a line that passes `maxLineBytes` throws `LineTooLong`, and
// the caller decides what that means (the OpenAI backend ends the pass).
//
// Lines end at "\n"; a "\r" just before it is dropped, so "\r\n" works too. A last line with no
// "\n" is still returned. Bytes that are not valid UTF-8 are repaired, as `String(decoding:)`
// does, rather than dropping the line.
//
// Pure and in the MLX-free target, so it is unit tested without compiling MLX.

import Foundation

public struct BoundedLines<Base: AsyncSequence>: AsyncSequence where Base.Element == UInt8 {
    public typealias Element = String

    /// A line passed the limit. `limit` is the cap in bytes.
    public struct LineTooLong: Error, LocalizedError, Equatable {
        public let limit: Int
        public var errorDescription: String? { "a line passed \(limit) bytes" }
    }

    let base: Base
    let maxLineBytes: Int

    public init(_ base: Base, maxLineBytes: Int) {
        self.base = base
        self.maxLineBytes = Swift.max(1, maxLineBytes)
    }

    public func makeAsyncIterator() -> AsyncIterator {
        AsyncIterator(base: base.makeAsyncIterator(), maxLineBytes: maxLineBytes)
    }

    public struct AsyncIterator: AsyncIteratorProtocol {
        var base: Base.AsyncIterator
        let maxLineBytes: Int
        var finished = false

        public mutating func next() async throws -> String? {
            if finished { return nil }
            var line: [UInt8] = []
            while let byte = try await base.next() {
                if byte == 0x0A { return Self.text(line) }
                // A full line may still take the "\r" of its "\r\n" ending, which is dropped;
                // past that, any byte but "\n" is over the cap.
                if line.count >= maxLineBytes && !(line.count == maxLineBytes && byte == 0x0D) {
                    finished = true
                    throw LineTooLong(limit: maxLineBytes)
                }
                line.append(byte)
            }
            finished = true
            return line.isEmpty ? nil : Self.text(line)
        }

        static func text(_ bytes: [UInt8]) -> String {
            var bytes = bytes
            if bytes.last == 0x0D { bytes.removeLast() }
            return String(decoding: bytes, as: UTF8.self)
        }
    }
}
