// ArgumentSummaryTests.swift - the one-line form of a tool call's arguments that a permission
// question carries: readable, in a fixed order, and impossible to dress up with planted
// characters or to hide a long tail behind.

import Foundation
import Testing

@testable import AgentText

@Suite("argumentSummary")
struct ArgumentSummaryTests {

    @Test func aStringIsQuotedAndKeysAreSorted() {
        let line = argumentSummary(#"{"timeout": 30, "command": "ls -la /tmp"}"#)
        #expect(line == #"command: "ls -la /tmp", timeout: 30"#)
    }

    @Test func otherValuesAreCompactJSON() {
        let line = argumentSummary(#"{"paths": ["/a", "/b"], "recursive": true, "opts": {"z": 1, "a": null}}"#)
        #expect(line == #"opts: {"a":null,"z":1}, paths: ["/a","/b"], recursive: true"#)
    }

    @Test func quotesInsideAStringAreEscaped() {
        #expect(argumentSummary(#"{"q": "say \"hi\""}"#) == #"q: "say \"hi\"""#)
    }

    @Test func newlinesAndRunsOfWhitespaceBecomeOneSpace() {
        let line = argumentSummary(#"{"command": "cd /tmp\n\n   rm -rf build\tdone"}"#)
        #expect(line == #"command: "cd /tmp rm -rf build done""#)
    }

    @Test func controlAndFormatCharactersAreRemoved() {
        // An escape sequence, a right-to-left override and a zero-width space, written as JSON
        // escapes (a raw control character inside a JSON string is not valid JSON).
        let planted = #"{"command": "echo ok\u001b[2J\u202efdsa\u200bx"}"#
        let line = argumentSummary(planted)
        #expect(!line.unicodeScalars.contains { $0.value == 0x1B || $0.value == 0x202E || $0.value == 0x200B })
        #expect(line.hasPrefix(#"command: "echo ok"#))
    }

    @Test func blankAndInvisibleScalarsAreFolded() {
        // Hangul fillers, a variation selector, a tag character and the blank braille cell draw
        // nothing or a blank, so a run of them could pad the line like spaces.
        // Written as JSON escapes: U+3164 twice, U+115F, U+FE0F, U+2800, then U+E0041 as a
        // surrogate pair.
        let planted = #"{"command": "ls\u3164\u3164\u115f\ufe0f\u2800x\udb40\udc41y"}"#
        #expect(argumentSummary(planted) == #"command: "ls x y""#)
    }

    @Test func aKeyThatIsNotAPlainNameIsQuoted() {
        // Unquoted, this key would read as a pair `command: "ls"` ahead of the real one.
        let planted = #"{"a\": \"ls\", command": "x", "command": "rm -rf ~"}"#
        #expect(argumentSummary(planted) == #""a\": \"ls\", command": "x", command: "rm -rf ~""#)
        #expect(argumentSummary(#"{"file_path": "/a", "max-depth": 2}"#) == #"file_path: "/a", max-depth: 2"#)
    }

    @Test func aLongLineSaysHowMuchWasCut() {
        let command = String(repeating: "a", count: 500)
        let line = argumentSummary("{\"command\": \"\(command)\"}", limit: 50)
        // "command: \"" (10) + 500 letters + "\"" (1) = 511 scalars; 50 kept.
        #expect(line.hasSuffix(" ... (461 more characters)"))
        #expect(line.hasPrefix(#"command: "aaa"#))
        #expect(line.unicodeScalars.count == 50 + " ... (461 more characters)".unicodeScalars.count)
    }

    @Test func combiningMarksCountAsScalars() {
        let piled = "e" + String(repeating: "\u{0301}", count: 1000)
        let line = argumentSummary("{\"x\": \"\(piled)\"}", limit: 20)
        #expect(line.contains("more characters"))
    }

    @Test func noArgumentsGiveAnEmptyLine() {
        #expect(argumentSummary("{}") == "")
        #expect(argumentSummary("") == "")
    }

    @Test func textThatIsNotAnObjectIsShownCleaned() {
        #expect(argumentSummary("not json\nat all") == "not json at all")
    }
}
