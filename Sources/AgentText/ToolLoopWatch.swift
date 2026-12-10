// ToolLoopWatch.swift - tell a model that is stuck calling the same tools from one that is working.
//
// Pure logic with no MLX dependency, in this target so it can be unit-tested without compiling
// MLX or the Metal toolchain (see the TurnErrorText header for why that matters).
//
// WHY. The agent loop used to end every turn after 10 model/tool rounds, to stop a model that
// loops forever. That fired on good models doing real work - building a project takes dozens of
// rounds, and an agent left to work overnight takes thousands - and each time the user had to
// type "continue". What the cap was for is a model or harness that has stopped making progress,
// which in practice looks like a quick succession of the same calls getting the same answers.
// That is what this watches for, so a turn needs no round cap at all.
//
// THE RULE. A round is the tool calls one model pass asked for, each with the result it got. A
// round REPEATS when every call in it - tool name, arguments AND result - matches one from the
// last `window` rounds. Repeating rounds in a row end the turn at one of two counts:
//
//   - `maxQuickRepeats` (10) when each of them was quick - its tools finished in a moment. That
//     is a model or harness spinning, the failure actually seen.
//   - `maxRepeats` (50) whatever their speed: a tool that hangs until its timeout and returns
//     the same error every round, or a poll of a build that hung and never prints again.
//
// Both counts are generous on purpose. Detecting "no progress" from the outside cannot be exact,
// and stopping a model that was working costs the user more than letting a loop run a little
// longer, so a turn ends only once the repetition is beyond doubt. Any round that is not a repeat
// resets both counts; a slow repeat resets only the quick one. So none of these is stopped:
//
//   - a rebuild after an edit (the edit is new);
//   - polling a running build with the same command, while its output changes (a new result);
//   - polling that waits, a "sleep 60; tail build.log", unless nothing changes for 50 polls;
//   - rereading files long after the first read, as a model does after its context is condensed
//     (outside the window).

import Foundation

public struct ToolLoopWatch: Sendable {

    /// Quick repeating rounds in a row that end the turn, at least 1.
    public let maxQuickRepeats: Int
    /// Repeating rounds in a row, quick or not, that end the turn; at least `maxQuickRepeats`.
    public let maxRepeats: Int
    /// How many recent rounds a call is compared against, at least 1. A loop longer than this
    /// (cycling through more distinct calls than the window holds) is not caught, which is the
    /// price of never stopping a model that comes back to old ground much later.
    public let window: Int

    /// The recent rounds, oldest first, each as the hashes of its calls. Hashes rather than the
    /// keys themselves: a key holds a call's arguments and result, which can be a whole file, and
    /// a turn can run all night. Hash values are stable within the process, which is all this
    /// needs; a collision could only make one new round look like a repeat.
    private var recent: [Set<Int>] = []
    private var quickRun = 0
    private var run = 0

    public init(maxQuickRepeats: Int = 10, maxRepeats: Int = 50, window: Int = 10) {
        self.maxQuickRepeats = max(1, maxQuickRepeats)
        self.maxRepeats = max(self.maxQuickRepeats, maxRepeats)
        self.window = max(1, window)
    }

    /// Repeating rounds in a row so far, quick or not.
    public var repeatedRounds: Int { run }

    /// Record one round. `calls` holds one key per tool call, made from its name, its arguments
    /// and its result. `quick` says its tools all finished in a moment. Returns true when the
    /// turn should stop. A round with no calls ends the turn on its own, so it changes nothing
    /// here.
    public mutating func record(round calls: [String], quick: Bool) -> Bool {
        guard !calls.isEmpty else { return false }
        let keys = Set(calls.map { $0.hashValue })
        let seen = recent.reduce(into: Set<Int>()) { $0.formUnion($1) }
        let repeats = keys.isSubset(of: seen)
        recent.append(keys)
        if recent.count > window { recent.removeFirst(recent.count - window) }
        run = repeats ? run + 1 : 0
        quickRun = repeats && quick ? quickRun + 1 : 0
        return quickRun >= maxQuickRepeats || run >= maxRepeats
    }
}
