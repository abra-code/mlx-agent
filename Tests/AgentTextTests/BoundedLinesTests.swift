import XCTest
@testable import AgentText

final class BoundedLinesTests: XCTestCase {
    /// The bytes of `text` as an async sequence, as a response body would arrive.
    private func bytes(_ text: String) -> AsyncStream<UInt8> {
        let all = Array(text.utf8)
        return AsyncStream { continuation in
            for byte in all { continuation.yield(byte) }
            continuation.finish()
        }
    }

    private func lines(_ text: String, max: Int) async throws -> [String] {
        var out: [String] = []
        for try await line in BoundedLines(bytes(text), maxLineBytes: max) { out.append(line) }
        return out
    }

    func testSplitsOnNewlineAndDropsCarriageReturn() async throws {
        let got = try await lines("data: a\r\n\r\ndata: b\nlast", max: 100)
        XCTAssertEqual(got, ["data: a", "", "data: b", "last"])
    }

    func testEmptyInputHasNoLines() async throws {
        let got = try await lines("", max: 10)
        XCTAssertEqual(got, [])
    }

    func testTrailingNewlineAddsNoEmptyLine() async throws {
        let got = try await lines("one\ntwo\n", max: 10)
        XCTAssertEqual(got, ["one", "two"])
    }

    func testLineAtTheCapPasses() async throws {
        let got = try await lines("12345\n12345\r\n12345", max: 5)
        XCTAssertEqual(got, ["12345", "12345", "12345"])
    }

    func testLineOverTheCapThrows() async throws {
        var seen: [String] = []
        do {
            for try await line in BoundedLines(bytes("ok\n123456\nnever\n"), maxLineBytes: 5) {
                seen.append(line)
            }
            XCTFail("expected LineTooLong")
        } catch let error as BoundedLines<AsyncStream<UInt8>>.LineTooLong {
            XCTAssertEqual(error.limit, 5)
        }
        XCTAssertEqual(seen, ["ok"])
    }

    func testCarriageReturnNotFollowedByNewlineIsOverTheCap() async throws {
        do {
            _ = try await lines("12345\rx\n", max: 5)
            XCTFail("expected LineTooLong")
        } catch is BoundedLines<AsyncStream<UInt8>>.LineTooLong {}
    }

    func testUnterminatedLongLineThrows() async throws {
        do {
            _ = try await lines(String(repeating: "x", count: 50), max: 10)
            XCTFail("expected LineTooLong")
        } catch is BoundedLines<AsyncStream<UInt8>>.LineTooLong {}
    }

    func testInvalidUTF8IsRepaired() async throws {
        let raw: [UInt8] = [0x61, 0xFF, 0x62, 0x0A]
        let stream = AsyncStream<UInt8> { continuation in
            for byte in raw { continuation.yield(byte) }
            continuation.finish()
        }
        var out: [String] = []
        for try await line in BoundedLines(stream, maxLineBytes: 10) { out.append(line) }
        XCTAssertEqual(out, ["a\u{FFFD}b"])
    }
}
