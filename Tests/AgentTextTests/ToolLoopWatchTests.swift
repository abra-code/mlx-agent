// ToolLoopWatchTests.swift - a model working through a task is left alone, for as long as it
// works; a model spinning on the same calls and answers is stopped, once that is beyond doubt.
//
// The work cases come from a real session: building Python with Qwen4 hit the old fixed cap of
// 10 rounds again and again, and the model watched the build by polling it with the same
// command. Polling is work while the answer changes, and while the poll waits.

import Foundation
import Testing

@testable import AgentText

@Suite("ToolLoopWatch")
struct ToolLoopWatchTests {

    /// A key the way Agent makes one: call, then result.
    private func call(_ name: String, _ args: String = "{}", _ result: String = "ok") -> String {
        name + "\u{1}" + args + "\u{1}" + result
    }

    /// Rounds recorded until the watch says stop, or nil if it never does within `limit`.
    private func roundsUntilStop(
        _ watch: inout ToolLoopWatch, limit: Int = 500, _ round: (Int) -> ([String], Bool)
    ) -> Int? {
        for n in 0..<limit {
            let (calls, quick) = round(n)
            if watch.record(round: calls, quick: quick) { return n + 1 }
        }
        return nil
    }

    @Test("the defaults are generous: 10 quick repeats, 50 of any speed, a window of 10")
    func defaults() {
        let watch = ToolLoopWatch()
        #expect(watch.maxQuickRepeats == 10)
        #expect(watch.maxRepeats == 50)
        #expect(watch.window == 10)
    }

    @Test("a long build with edits and rebuilds is never stopped")
    func buildIsNeverStopped() {
        var watch = ToolLoopWatch()
        // Alternating rounds: a new edit, then the same build command with the same error.
        let stop = roundsUntilStop(&watch, limit: 1000) { n in
            n % 2 == 0
                ? ([call("edit", "{\"file\":\"f\(n)\"}")], true)
                : ([call("shell", "make", "error 1")], true)
        }
        #expect(stop == nil)
    }

    @Test("polling with the same command is not stopped while its output changes")
    func pollingWithChangingOutput() {
        var watch = ToolLoopWatch()
        let stop = roundsUntilStop(&watch) { n in ([call("shell", "tail build.log", "compiling \(n)")], true) }
        #expect(stop == nil)
    }

    @Test("the same call and answer, quickly, stops on the tenth repeat")
    func quickSpinningStops() {
        var watch = ToolLoopWatch()
        let read = call("read", "{\"path\":\"a\"}", "contents")
        // The first round is new; repeats 1...10 follow, and the tenth stops.
        #expect(roundsUntilStop(&watch) { _ in ([read], true) } == 11)
        #expect(watch.repeatedRounds == 10)
    }

    @Test("a slow poll that never changes stops on the fiftieth repeat")
    func slowRepeatStops() {
        var watch = ToolLoopWatch()
        let poll = call("shell", "sleep 60; tail build.log", "linking")
        #expect(roundsUntilStop(&watch) { _ in ([poll], false) } == 51)
    }

    @Test("a slow round resets the quick count but not the slow one")
    func slowRoundResetsQuickOnly() {
        var watch = ToolLoopWatch(maxQuickRepeats: 3, maxRepeats: 6)
        let a = call("status")
        _ = watch.record(round: [a], quick: true)            // new
        _ = watch.record(round: [a], quick: true)            // repeat 1, quick 1
        _ = watch.record(round: [a], quick: true)            // repeat 2, quick 2
        #expect(watch.record(round: [a], quick: false) == false)  // repeat 3, quick 0
        #expect(watch.record(round: [a], quick: true) == false)   // repeat 4, quick 1
        #expect(watch.record(round: [a], quick: true) == false)   // repeat 5, quick 2
        #expect(watch.record(round: [a], quick: false) == true)   // repeat 6: the slow count
    }

    @Test("two calls alternating with the same answers is a loop too")
    func alternatingStops() {
        var watch = ToolLoopWatch(maxQuickRepeats: 3)
        let a = call("list"), b = call("read", "{\"path\":\"x\"}")
        #expect(roundsUntilStop(&watch) { n in ([n % 2 == 0 ? a : b], true) } == 5)
    }

    @Test("a new call in a round resets both counts, even beside repeated ones")
    func newCallResets() {
        var watch = ToolLoopWatch(maxQuickRepeats: 3)
        let a = call("list")
        _ = watch.record(round: [a], quick: true)
        _ = watch.record(round: [a], quick: true)
        _ = watch.record(round: [a], quick: true)
        #expect(watch.repeatedRounds == 2)
        #expect(watch.record(round: [a, call("read", "{\"path\":\"new\"}")], quick: true) == false)
        #expect(watch.repeatedRounds == 0)
    }

    @Test("rereading files long after the first read is not a repeat")
    func outsideTheWindow() {
        var watch = ToolLoopWatch(maxQuickRepeats: 3, window: 10)
        let files = (0..<3).map { call("read", "{\"path\":\"\($0)\"}", "text \($0)") }
        for f in files { _ = watch.record(round: [f], quick: true) }
        // Ten rounds of other work push the first reads out of the window...
        for n in 0..<10 { _ = watch.record(round: [call("shell", "step \(n)")], quick: true) }
        // ...so reading them again, as after a condensed context, is new.
        for f in files { #expect(watch.record(round: [f], quick: true) == false) }
        #expect(watch.repeatedRounds == 0)
    }

    @Test("a round with no calls changes nothing")
    func emptyRoundIgnored() {
        var watch = ToolLoopWatch()
        let a = call("list")
        _ = watch.record(round: [a], quick: true)
        _ = watch.record(round: [a], quick: true)
        #expect(watch.record(round: [], quick: true) == false)
        #expect(watch.repeatedRounds == 1)
    }

    @Test("limits are held sane: at least 1, and the slow count never below the quick one")
    func limitFloor() {
        var watch = ToolLoopWatch(maxQuickRepeats: 0, maxRepeats: 0, window: 0)
        #expect(watch.maxQuickRepeats == 1)
        #expect(watch.maxRepeats == 1)
        #expect(watch.window == 1)
        #expect(watch.record(round: ["a"], quick: true) == false)
        #expect(watch.record(round: ["a"], quick: true) == true)
        #expect(ToolLoopWatch(maxQuickRepeats: 20, maxRepeats: 5).maxRepeats == 20)
    }
}
