// MCPLineTransport.swift - the stdio transport to an MCP server, with a cap on one message.
//
// Used instead of the library's StdioTransport, for three reasons found reading it (swift-sdk
// 0.12.1):
//   - It rescans everything received since the last newline on every 4 KiB read, so one long
//     message costs time quadratic in its length: measured through this engine (Debug), a single
//     1 MiB tool result took 1.1 s, 4 MiB 16.8 s and 8 MiB 67 s. This reader scans each byte once.
//   - It has no cap on one message. Here a message past `maxMessageBytes` ends the connection,
//     and the caller stops the server.
//   - When the server's output ends it finishes its stream normally, and the client's receive
//     loop then asks for the finished stream again without end. Here the stream ends with an
//     error, which ends that loop.
// It also closes its descriptors, which StdioTransport leaves open.
//
// Reading is a DispatchSource on a serial queue, so no thread blocks on the pipe and nothing
// polls. Writing is non-blocking with a short retry, like the library's, so a server that stops
// reading its stdin cannot hold an actor thread.

import Foundation
import Logging
import MCP

/// Why the connection to a server ended.
enum MCPTransportEnd: Sendable, Equatable {
    /// The server closed its output (it exited, or closed stdout).
    case endOfOutput
    /// One message passed the cap; the bytes read so far are dropped.
    case messageTooLarge(limit: Int)
    /// Reading failed with this errno.
    case readFailed(Int32)
    /// disconnect() was called.
    case disconnected
}

struct MCPTransportEnded: Error, LocalizedError {
    let end: MCPTransportEnd
    var errorDescription: String? {
        switch end {
        case .endOfOutput: return "the MCP server closed its output"
        case .messageTooLarge(let limit):
            return "the MCP server sent a message larger than \(limit >> 20) MiB"
        case .readFailed(let code): return "reading from the MCP server failed (errno \(code))"
        case .disconnected: return "disconnected from the MCP server"
        }
    }
}

actor MCPLineTransport: Transport {
    nonisolated let logger = Logger(label: "mlx-agent.mcp.transport", factory: { _ in SwiftLogNoOpLogHandler() })

    private let outputFD: Int32
    private var outputOpen = true
    private var connected = false
    /// A send is writing; the sends waiting for it to finish, in order.
    private var writing = false
    private var writers: [CheckedContinuation<Void, Never>] = []
    private let reader: Reader
    private let stream: AsyncThrowingStream<Data, Error>

    /// `inputFD` and `outputFD` become the transport's: it closes both. `onEnd` is called once,
    /// on the reader's queue, when the connection ends for any reason but disconnect().
    init(
        inputFD: Int32, outputFD: Int32, maxMessageBytes: Int,
        onEnd: @escaping @Sendable (MCPTransportEnd) -> Void
    ) {
        self.outputFD = outputFD
        var continuation: AsyncThrowingStream<Data, Error>.Continuation!
        self.stream = AsyncThrowingStream { continuation = $0 }
        self.reader = Reader(
            fd: inputFD, maxMessageBytes: maxMessageBytes, continuation: continuation, onEnd: onEnd)
    }

    deinit {
        if outputOpen { close(outputFD) }
        reader.stop(.disconnected)
    }

    func connect() async throws {
        guard !connected else { return }
        let flags = fcntl(outputFD, F_GETFL)
        if flags >= 0 { _ = fcntl(outputFD, F_SETFL, flags | O_NONBLOCK) }
        connected = true
        reader.start()
    }

    func disconnect() async {
        connected = false
        if outputOpen {
            outputOpen = false
            close(outputFD)
        }
        reader.stop(.disconnected)
    }

    func send(_ message: Data) async throws {
        // One message at a time: a send waiting out a full pipe suspends the actor, and another
        // send started meanwhile would put its bytes in the middle of this message's line.
        if writing {
            await withCheckedContinuation { writers.append($0) }  // handed the turn by the writer
        } else {
            writing = true
        }
        defer {
            if writers.isEmpty { writing = false } else { writers.removeFirst().resume() }
        }
        var bytes = message
        bytes.append(0x0A)
        var offset = 0
        while offset < bytes.count {
            // Checked again after every wait: disconnect() may have closed the descriptor, and its
            // number may already belong to something else.
            guard connected, outputOpen else { throw MCPError.connectionClosed }
            let written = bytes.withUnsafeBytes { buffer in
                write(outputFD, buffer.baseAddress! + offset, buffer.count - offset)
            }
            if written > 0 {
                offset += written
                continue
            }
            let code = errno
            if written < 0 && (code == EAGAIN || code == EINTR) {
                try await Task.sleep(for: .milliseconds(10))
                continue
            }
            throw MCPError.transportError(
                NSError(domain: NSPOSIXErrorDomain, code: Int(written < 0 ? code : EIO)))
        }
    }

    nonisolated func receive() -> AsyncThrowingStream<Data, Error> { stream }

    /// The read side: queue-confined state, so the actor is not entered per chunk.
    private final class Reader: @unchecked Sendable {
        private let fd: Int32
        private let maxMessageBytes: Int
        private let continuation: AsyncThrowingStream<Data, Error>.Continuation
        private let onEnd: @Sendable (MCPTransportEnd) -> Void
        private let queue = DispatchQueue(label: "mlx-agent.mcp.read")
        // Touched only on `queue`.
        private var source: DispatchSourceRead?
        private var pending: [UInt8] = []
        private var scanned = 0     // bytes of `pending` already known to hold no newline
        private var ended = false
        private var buffer = [UInt8](repeating: 0, count: 1 << 16)

        init(
            fd: Int32, maxMessageBytes: Int,
            continuation: AsyncThrowingStream<Data, Error>.Continuation,
            onEnd: @escaping @Sendable (MCPTransportEnd) -> Void
        ) {
            self.fd = fd
            self.maxMessageBytes = maxMessageBytes
            self.continuation = continuation
            self.onEnd = onEnd
        }

        func start() {
            queue.async { [self] in
                guard !ended, source == nil else { return }
                let flags = fcntl(fd, F_GETFL)
                if flags >= 0 { _ = fcntl(fd, F_SETFL, flags | O_NONBLOCK) }
                let source = DispatchSource.makeReadSource(fileDescriptor: fd, queue: queue)
                let fd = self.fd
                source.setEventHandler { [self] in readAvailable() }
                // The descriptor is closed only once the source can no longer use it. The source
                // is kept in `self.source` until then, so the handler is sure to run.
                source.setCancelHandler { close(fd) }
                self.source = source
                source.resume()
            }
        }

        /// Ends reading. Safe from any thread, more than once.
        func stop(_ end: MCPTransportEnd) {
            queue.async { [self] in finish(end) }
        }

        /// At most 16 reads per wake-up: the source fires again while data is left, and a stop
        /// queued behind a steady flood then runs between wake-ups instead of after the flood.
        private func readAvailable() {
            var reads = 0
            while !ended && reads < 16 {
                reads += 1
                let count = buffer.withUnsafeMutableBytes { read(fd, $0.baseAddress!, $0.count) }
                if count > 0 {
                    feed(count)
                    continue
                }
                if count == 0 {
                    finish(.endOfOutput)
                    return
                }
                let code = errno
                if code == EINTR { continue }
                if code == EAGAIN { return }
                finish(.readFailed(code))
                return
            }
        }

        private func feed(_ count: Int) {
            pending.append(contentsOf: buffer[0..<count])
            var start = 0
            while scanned < pending.count {
                let found: Int? = pending.withUnsafeBytes { raw in
                    guard let hit = memchr(raw.baseAddress! + scanned, 0x0A, raw.count - scanned)
                    else { return nil }
                    return raw.baseAddress!.distance(to: UnsafeRawPointer(hit))
                }
                guard let newline = found else {
                    scanned = pending.count
                    break
                }
                if newline - start > maxMessageBytes {
                    finish(.messageTooLarge(limit: maxMessageBytes))
                    return
                }
                if newline > start {
                    continuation.yield(Data(pending[start..<newline]))
                }
                start = newline + 1
                scanned = start
            }
            if start > 0 {
                pending.removeFirst(start)
                scanned -= start
            }
            if pending.count > maxMessageBytes {
                finish(.messageTooLarge(limit: maxMessageBytes))
            }
        }

        private func finish(_ end: MCPTransportEnd) {
            guard !ended else { return }
            ended = true
            pending = []
            if let source {
                source.cancel()
            } else {
                close(fd)   // never started: no source owns the descriptor
            }
            continuation.finish(throwing: MCPTransportEnded(end: end))
            if end != .disconnected { onEnd(end) }
        }
    }
}
