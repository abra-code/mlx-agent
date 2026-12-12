// MCPClients.swift - MCP stdio tool layer.
//
// Spawns one child process per configured MCP server, speaks MCP over its stdio
// (initialize + tools/list at start, tools/call per dispatch), and exposes:
//   - `toolSpecs`: the union of every server's tools, as model-facing ToolSpecs.
//   - `route(name)`: exposed-tool-name -> owning server + real tool name + gated flag.
//
// SECURITY: tool arguments are passed to the server as structured MCP JSON
// (`[String: MCP.Value]`), never interpolated into a shell string. The gate that stops
// a mutating tool is the permission round-trip in Agent.dispatch, keyed off `gated`.
//
// ── Config format (`--mcp-config <path>`) ─────────────────────────────────────
// A JSON object with a single "servers" array. mlx-agent OWNS this contract; any
// producer must emit it. See docs/mcp-config.md and Examples/mcp-config.example.json.
//
//     {
//       "servers": [
//         {
//           "name":       "local",              // required: unique label for the server
//           "command":    "/abs/path/to/exe",   // required: absolute path, or a bare name on PATH
//           "args":       ["--flag", "value"],  // optional: argv passed to command
//           "env":        { "KEY": "VALUE" },   // optional: added to the inherited environment
//           "gatedTools": ["write_file", ...],  // optional: tools requiring permission first
//           "gatedOnlyAfterOutsideContent": [...],  // optional: of gatedTools, those that run
//                                               // without asking until outside content arrives
//           "outsideContentTools": [...]        // optional: tools whose results bring outside
//                                               // content into the conversation
//         }
//       ]
//     }
//
// Each server is spawned and its tools are offered to the model. A tool whose REAL
// name is listed in that server's `gatedTools` triggers a permission round-trip
// before it is dispatched; all other tools dispatch directly. A gated tool that is also
// in `gatedOnlyAfterOutsideContent` runs without asking until the conversation holds
// outside content: the result of a call to any server's `outsideContentTools` (a web
// search, a fetched page). From then on it asks, so text planted in that content cannot
// make the model send the conversation's files out unseen. The two lists are separate
// from `gatedTools` so that a reader that knows only `gatedTools` asks every time,
// never less. If two servers export
// the same tool name, the first keeps the bare name and later ones are exposed as
// "<server>__<tool>" (routing maps the exposed name back to the real one).

import Foundation
import MCP
import MLXLMCommon

#if canImport(Darwin)
    import Darwin
#elseif canImport(Glibc)
    import Glibc
#endif

/// Handshake (connect + tools/list) must complete within this window or the server is
/// considered dead - otherwise a spawned process that never answers `initialize` would
/// hang session/new forever.
private let mcpHandshakeTimeout: TimeInterval = 30
/// One message from a server. A tool result reaches the model cut to the agent's byte budget
/// anyway; a server sending more than this in one message is stopped (MCPLineTransport).
let mcpMaxMessageBytes = 64 << 20

/// The client of a server whose transport is created first, for the transport's end handler,
/// and why the connection ended, for the calls it fails.
private final class ClientSlot: @unchecked Sendable {
    private let lock = NSLock()
    private var client: Client?
    private var end: MCPTransportEnd?
    func set(_ client: Client) { lock.withLock { self.client = client } }
    func get() -> Client? { lock.withLock { client } }
    func ended(_ end: MCPTransportEnd) { lock.withLock { if self.end == nil { self.end = end } } }
    var endReason: MCPTransportEnd? { lock.withLock { end } }
}

// MARK: - Config

struct MCPServerConfig: Sendable {
    let name: String
    let command: String
    let args: [String]
    let env: [String: String]
    let gatedTools: Set<String>
    /// Of `gatedTools`, the tools that ask only once the conversation holds outside content.
    /// A name here that is not in `gatedTools` changes nothing: this list can only take a
    /// prompt away until then, never add one.
    var gatedOnlyAfterOutsideContent: Set<String> = []
    /// Tools whose results bring outside content into the conversation.
    var outsideContentTools: Set<String> = []
    /// Set when the config's `outsideContentTools` could not be read: then every tool counts.
    var everyToolBringsOutsideContent = false

    func bringsOutsideContent(_ tool: String) -> Bool {
        everyToolBringsOutsideContent || outsideContentTools.contains(tool)
    }
}

/// Why a server's `command` names no program that may be run.
enum MCPCommandError: LocalizedError {
    case relativePath(String)
    case notOnPath(String)

    var errorDescription: String? {
        switch self {
        case .relativePath(let c):
            return "command \"\(c)\" is a relative path; give an absolute path or a bare name to look up on PATH"
        case .notOnPath(let c):
            return "no executable file named \"\(c)\" in any absolute folder on the server's PATH"
        }
    }
}

/// The program a server's `command` names: an absolute path as given, or a bare name looked up
/// in the PATH of the server's own environment, skipping empty and relative entries.
///
/// NEVER THE WORKING DIRECTORY. Given a bare name, Process runs a file of that name in the
/// working directory, which is usually the project folder, so a cloned repository could plant a
/// server there; and it never searches PATH. A relative path, `./server` or `bin/server`, would
/// be read against the same folder, so it is refused rather than resolved.
func resolveServerCommand(_ command: String, environment: [String: String]) throws -> String {
    if command.hasPrefix("/") { return command }
    if command.contains("/") { throw MCPCommandError.relativePath(command) }
    let fm = FileManager.default
    for dir in (environment["PATH"] ?? "").split(separator: ":", omittingEmptySubsequences: true)
    where dir.hasPrefix("/") {
        let candidate = (dir.hasSuffix("/") ? String(dir) : dir + "/") + command
        var isDirectory: ObjCBool = false
        if fm.fileExists(atPath: candidate, isDirectory: &isDirectory), !isDirectory.boolValue,
            fm.isExecutableFile(atPath: candidate)
        {
            return candidate
        }
    }
    throw MCPCommandError.notOnPath(command)
}

enum MCPConfigError: LocalizedError {
    case unreadable(String)
    case malformed(String)

    var errorDescription: String? {
        switch self {
        case .unreadable(let p): return "cannot read MCP config at \(p)"
        case .malformed(let m): return "malformed MCP config: \(m)"
        }
    }
}

enum MCPConfigLoader {
    /// Parse the stdio-direct config file into server configs. A server missing
    /// `name` or `command`, or with an `args`, `env` or `gatedTools` of the wrong type, is
    /// skipped with a warning rather than failing the whole load.
    ///
    /// WRONG TYPES SKIP THE SERVER. They used to be read as absent, which for `gatedTools` meant
    /// a typo (a string instead of a list, say) ran every tool of the server without asking, and
    /// for `args` or `env` started a server other than the one the host described. Not starting
    /// it is loud; running it differently is silent.
    static func load(_ path: String) throws -> [MCPServerConfig] {
        guard let data = FileManager.default.contents(atPath: path) else {
            throw MCPConfigError.unreadable(path)
        }
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let servers = root["servers"] as? [[String: Any]]
        else {
            throw MCPConfigError.malformed("expected top-level { \"servers\": [ ... ] }")
        }
        var out: [MCPServerConfig] = []
        for entry in servers {
            guard let name = entry["name"] as? String,
                let command = entry["command"] as? String, !command.isEmpty
            else {
                FileHandle.standardError.write(
                    Data("[mlx-agent mcp] skipping server without name/command\n".utf8))
                continue
            }
            let shownName = loggable(name, limit: 80)
            func skip(_ key: String, _ shape: String) {
                FileHandle.standardError.write(
                    Data("[mlx-agent mcp] skipping server \(shownName): \(key) is not \(shape)\n".utf8))
            }
            let args: [String]
            if let raw = entry["args"] {
                guard let list = raw as? [String] else { skip("args", "a list of strings"); continue }
                args = list
            } else {
                args = []
            }
            let env: [String: String]
            if let raw = entry["env"] {
                guard let map = raw as? [String: String] else { skip("env", "an object of strings"); continue }
                env = map
            } else {
                env = [:]
            }
            let gated: Set<String>
            if let raw = entry["gatedTools"] {
                guard let list = raw as? [String] else { skip("gatedTools", "a list of tool names"); continue }
                gated = Set(list)
            } else {
                gated = []
            }
            // A list that is present but not an array of strings is read as empty. For
            // gatedOnlyAfterOutsideContent that keeps every gated tool asking; for
            // outsideContentTools it would let content arrive unnoticed, so a malformed one
            // instead marks every tool of the server as a source.
            let askLater = Set((entry["gatedOnlyAfterOutsideContent"] as? [String]) ?? [])
            var sources = Set<String>()
            var everyToolIsSource = false
            if let raw = entry["outsideContentTools"] {
                if let names = raw as? [String] {
                    sources = Set(names)
                } else {
                    everyToolIsSource = true
                    FileHandle.standardError.write(
                        Data("[mlx-agent mcp] \(name): outsideContentTools is not a list of names; every tool of the server counts\n".utf8))
                }
            }
            var config = MCPServerConfig(
                name: name, command: command, args: args, env: env, gatedTools: gated)
            config.gatedOnlyAfterOutsideContent = askLater.intersection(gated)
            config.outsideContentTools = sources
            config.everyToolBringsOutsideContent = everyToolIsSource
            out.append(config)
        }
        return out
    }
}

// MARK: - A spawned server + connected client

/// One MCP server: the child process, the connected MCP client, and the tools it
/// advertised. Retains the pipes so their file descriptors stay open for the client's
/// lifetime (a released Pipe FileHandle would close the fd out from under the transport).
final class MCPServer: @unchecked Sendable {
    let config: MCPServerConfig
    let client: Client
    let tools: [MCP.Tool]
    private let process: Process
    private let inPipe: Pipe
    private let outPipe: Pipe
    private let slot: ClientSlot

    private init(
        config: MCPServerConfig, client: Client, tools: [MCP.Tool],
        process: Process, inPipe: Pipe, outPipe: Pipe, slot: ClientSlot
    ) {
        self.config = config
        self.client = client
        self.tools = tools
        self.process = process
        self.inPipe = inPipe
        self.outPipe = outPipe
        self.slot = slot
    }

    /// Spawn the server command and complete the MCP handshake (connect auto-initializes),
    /// then fetch its tool list. Throws if the process can't launch or the handshake fails.
    static func launch(_ config: MCPServerConfig) async throws -> MCPServer {
        var environment = ProcessInfo.processInfo.environment
        for (k, v) in config.env { environment[k] = v }
        let executable = try resolveServerCommand(config.command, environment: environment)
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = config.args
        process.environment = environment

        // inPipe: we write -> child stdin.  outPipe: child stdout -> we read.
        let inPipe = Pipe()
        let outPipe = Pipe()
        process.standardInput = inPipe
        process.standardOutput = outPipe
        process.standardError = FileHandle.standardError  // child logs interleave into ours

        try process.run()

        // Give the transport its OWN dup'd fds so neither it nor the retained Pipe
        // double-closes the same descriptor on teardown, then close the parent's copies
        // of the child-owned ends so (a) our reader sees EOF when the child dies and
        // (b) we hold no spurious writer on the child's stdin.
        let readFD = dup(outPipe.fileHandleForReading.fileDescriptor)
        let writeFD = dup(inPipe.fileHandleForWriting.fileDescriptor)
        try? inPipe.fileHandleForReading.close()
        try? inPipe.fileHandleForWriting.close()
        try? outPipe.fileHandleForReading.close()
        try? outPipe.fileHandleForWriting.close()
        guard readFD >= 0, writeFD >= 0 else {
            if readFD >= 0 { close(readFD) }
            if writeFD >= 0 { close(writeFD) }
            process.terminate()
            throw MCPConfigError.malformed("could not dup pipe descriptors for \(config.name)")
        }
        // A write to the stdin of a server that has exited fails with EPIPE instead of raising
        // SIGPIPE, which would end this process: a request, or the cancel notice for a call
        // given up on, can be sent after the server died mid-call.
        _ = fcntl(writeFD, F_SETNOSIGPIPE, 1)

        // Any failure after the process is running must terminate the child, or it
        // orphans to launchd. Bound the handshake so a silent server cannot hang us.
        // When the connection ends - the server exited, closed its output or sent a message over
        // the cap - the client is disconnected, which fails every call still waiting at once
        // rather than at its timeout. A server that sent too much is also stopped.
        let slot = ClientSlot()
        let name = config.name
        let transport = MCPLineTransport(
            inputFD: readFD, outputFD: writeFD, maxMessageBytes: mcpMaxMessageBytes
        ) { end in
            slot.ended(end)
            switch end {
            case .messageTooLarge(let limit):
                FileHandle.standardError.write(
                    Data(
                        "[mlx-agent mcp] \(name): a message passed \(limit >> 20) MiB; stopping the server\n"
                            .utf8))
                if process.isRunning { process.terminate() }
            case .readFailed(let code):
                FileHandle.standardError.write(
                    Data("[mlx-agent mcp] \(name): reading from the server failed (errno \(code))\n".utf8))
            case .endOfOutput, .disconnected:
                break
            }
            if let client = slot.get() {
                Task { await client.disconnect() }
            }
        }
        do {
            let client = Client(name: "mlx-agent", version: agentVersion)
            slot.set(client)
            try await withTimeout(mcpHandshakeTimeout) {
                _ = try await client.connect(transport: transport)  // connect() calls initialize()
            }
            let tools = try await withTimeout(mcpHandshakeTimeout) {
                try await client.listTools()
            }.tools

            let gatedCount = tools.filter { config.gatedTools.contains($0.name) }.count
            let names = tools.map { loggable($0.name, limit: 80) }.joined(separator: ", ")
            FileHandle.standardError.write(
                Data(
                    "[mlx-agent mcp] \(config.name): \(tools.count) tools, \(gatedCount) gated (\(names))\n"
                        .utf8))

            return MCPServer(
                config: config, client: client, tools: tools,
                process: process, inPipe: inPipe, outPipe: outPipe, slot: slot)
        } catch {
            process.terminate()
            // Also close the connection: a server that ignores SIGTERM, or a child of it that
            // holds its output, would keep the reader, the descriptors and the client alive.
            await slot.get()?.disconnect()
            // The connection ended under the handshake: say why, not "Client disconnected".
            if error is MCPError, let end = slot.endReason { throw MCPTransportEnded(end: end) }
            throw error
        }
    }

    /// Call a tool, giving up after `timeout` seconds (`TimeoutError`) or when the calling task
    /// is canceled (`CancellationError`). Either way the request is withdrawn with the MCP cancel
    /// notice rather than left running unannounced, which also releases the SDK's pending entry
    /// for it; and a cancel ends the wait at once, not at the timeout. The notice is advisory:
    /// the server may finish the work anyway.
    func callTool(_ name: String, arguments: [String: Value]?, timeout: TimeInterval) async throws
        -> (content: [MCP.Tool.Content], isError: Bool?)
    {
        // A turn already canceled does not start the call. A cancel that lands before the SDK has
        // registered the request (it does so in a task of its own) finds nothing to withdraw,
        // and the wait would run to the timeout.
        try Task.checkCancellation()
        // A server whose connection already ended: say why rather than "not connected".
        if let end = slot.endReason { throw MCPTransportEnded(end: end) }
        let client = self.client
        let request: RequestContext<CallTool.Result> = try await client.callTool(
            name: name, arguments: arguments)
        let id = request.requestID
        // Not awaited: the notice goes down the server's stdin, and a server that has stopped
        // reading it can fill the pipe, where the write would wait with no bound.
        let withdraw: @Sendable (String) -> Void = { reason in
            Task { try? await client.cancelRequest(id, reason: reason) }
        }
        do {
            let result = try await withTaskCancellationHandler {
                try await withTimeout(timeout) { try await request.value }
            } onCancel: {
                withdraw("the turn was canceled")
            }
            return (result.content, result.isError)
        } catch let error as MCPError {
            // The connection ended under the call: say why, not the library's "Client
            // disconnected".
            if let end = slot.endReason { throw MCPTransportEnded(end: end) }
            throw error
        } catch is TimeoutError {
            withdraw("timed out after \(Int(timeout)) s")
            throw TimeoutError()
        }
    }

    func shutdown() async {
        await client.disconnect()
        if process.isRunning { process.terminate() }
    }

    /// Synchronous SIGTERM to the child, for teardown paths that cannot await
    /// (process exit / stdin EOF) - stops the server orphaning to launchd.
    func terminateProcess() {
        if process.isRunning { process.terminate() }
    }
}

// MARK: - Registry

extension MCPServerConfig {
    /// True when starting a server from `other` would start the same process as from this one:
    /// the command, its arguments and its extra environment. `gatedTools` is not part of it: that
    /// is a rule this process applies, and the running server is the same either way.
    func startsSameProcess(as other: MCPServerConfig) -> Bool {
        command == other.command && args == other.args && env == other.env
    }
}

/// The routing table: the union of all servers' tools as ToolSpecs, plus a lookup from the
/// exposed (possibly namespaced) tool name back to its server, real tool name, and gated flag.
/// Built at session start, and replaced as a whole by `reload` when the config file changed
/// (SIGHUP, see ACPServer.requestRegistryReload); readers take one consistent snapshot.
final class MCPToolRegistry: @unchecked Sendable {
    struct Route {
        let server: MCPServer
        let toolName: String  // the server's real tool name
        let gated: Bool
        /// Gated, but asks only once the conversation holds outside content.
        let gatedOnlyAfterOutsideContent: Bool
        /// Its result brings outside content into the conversation.
        let bringsOutsideContent: Bool

        /// Whether a call must be confirmed, given whether the conversation holds outside content.
        func asks(outsideContentSeen: Bool) -> Bool {
            gated && (!gatedOnlyAfterOutsideContent || outsideContentSeen)
        }
    }

    /// A running server with the config that currently applies to it. After a reload that only
    /// changed `gatedTools`, that is newer than the config the process was started from.
    private struct Entry {
        let server: MCPServer
        let config: MCPServerConfig
    }

    /// What a reload did, by server name, for the log.
    struct ReloadReport {
        var restarted: [String] = []
        var added: [String] = []
        var removed: [String] = []
        var kept: [String] = []
        /// Servers whose new process did not start. One that was running keeps running as before.
        var failed: [String] = []
        /// True when the tools offered to the model changed: a name, a description or a schema.
        var toolsChanged = false

        var summary: String {
            var parts: [String] = []
            if !restarted.isEmpty { parts.append("restarted \(restarted.joined(separator: ", "))") }
            if !added.isEmpty { parts.append("added \(added.joined(separator: ", "))") }
            if !removed.isEmpty { parts.append("removed \(removed.joined(separator: ", "))") }
            if !failed.isEmpty { parts.append("failed to start \(failed.joined(separator: ", "))") }
            if parts.isEmpty { parts.append("nothing to restart") }
            return parts.joined(separator: "; ") + (toolsChanged ? "; the tools changed" : "; the tools are unchanged")
        }
    }

    private let stateLock = NSLock()
    private var specs: [ToolSpec]
    private var routes: [String: Route]  // exposed name -> route
    private var entries: [Entry]
    private var signature: [String]
    /// Servers a reload in flight has started but not yet put in `entries`. `terminateAll` has to
    /// reach them too, or an exit during a reload leaves them running.
    private var staged: [MCPServer] = []
    /// Set by `terminateAll`: the process is going away, and a reload must start nothing more.
    private var closed = false

    private init(entries: [Entry]) {
        let table = Self.assemble(entries)
        self.entries = entries
        self.specs = table.specs
        self.routes = table.routes
        self.signature = table.signature
    }

    var toolSpecs: [ToolSpec] { stateLock.withLock { specs } }

    func route(_ exposedName: String) -> Route? { stateLock.withLock { routes[exposedName] } }

    func shutdownAll() async {
        let servers = stateLock.withLock { entries.map(\.server) }
        for s in servers { await s.shutdown() }
    }

    /// Synchronous teardown for exit paths (SIGTERM every child immediately).
    func terminateAll() {
        let servers = stateLock.withLock { () -> [MCPServer] in
            closed = true
            return entries.map(\.server) + staged
        }
        for s in servers { s.terminateProcess() }
    }

    /// Launch every configured server and assemble the registry. A server that fails to
    /// launch is logged and skipped (its tools are simply absent) rather than aborting -
    /// one broken server should not disable the whole agent.
    static func build(_ configs: [MCPServerConfig]) async -> MCPToolRegistry {
        var entries: [Entry] = []
        var seen = Set<String>()
        for config in configs {
            // The first server of a name wins, here as in `reload`: the name is what a reload
            // matches a running server by.
            guard seen.insert(config.name).inserted else {
                FileHandle.standardError.write(
                    Data("[mlx-agent mcp] skipping a second server named \(config.name)\n".utf8))
                continue
            }
            if let server = await launchLogged(config) {
                entries.append(Entry(server: server, config: config))
            }
        }
        return MCPToolRegistry(entries: entries)
    }

    /// Bring the running servers in line with `configs`, the config file read again.
    ///
    /// A server whose command, arguments and environment are unchanged keeps running (its gated
    /// tools follow the new config). One that changed is started anew, and only when the new
    /// process answered is the old one retired, so a config that cannot start leaves the tools
    /// working as they were. A server no longer listed is retired; a new one is started. The new
    /// table replaces the old one in a single step, then the retired servers are shut down.
    ///
    /// The caller makes sure no turn is running: a tool call in flight on a retired server would
    /// lose its answer.
    func reload(_ configs: [MCPServerConfig]) async -> ReloadReport {
        var report = ReloadReport()
        // After terminateAll nothing may start: the servers are gone and the process is leaving.
        let (current, closedAtStart) = stateLock.withLock { (entries, closed) }
        if closedAtStart { return report }
        var next: [Entry] = []
        var retired: [MCPServer] = []
        var seen = Set<String>()
        for config in configs {
            // The first server of a name wins, as a second one would be unreachable by name here.
            guard seen.insert(config.name).inserted else { continue }
            let old = current.first { $0.config.name == config.name }
            if let old, old.config.startsSameProcess(as: config) {
                next.append(Entry(server: old.server, config: config))
                report.kept.append(config.name)
                continue
            }
            if let server = await Self.launchLogged(config) {
                stateLock.withLock { staged.append(server) }
                next.append(Entry(server: server, config: config))
                if let old {
                    retired.append(old.server)
                    report.restarted.append(config.name)
                } else {
                    report.added.append(config.name)
                }
            } else {
                report.failed.append(config.name)
                if let old { next.append(old) }
            }
        }
        // Every running server that is not carried over is retired, whatever its name: `build`
        // starts a second server of a name the file lists twice, and matching by name alone
        // would drop that one from the table and leave its process running.
        for old in current where !next.contains(where: { $0.server === old.server })
            && !retired.contains(where: { $0 === old.server })
        {
            retired.append(old.server)
            if !report.removed.contains(old.config.name) { report.removed.append(old.config.name) }
        }
        let table = Self.assemble(next)
        let swapped: Bool? = stateLock.withLock {
            let started = staged
            staged = []
            // terminateAll ran while the new servers were starting. It stopped the ones it could
            // see; stop the rest here rather than publish a table nobody will use.
            if closed {
                for server in started { server.terminateProcess() }
                return nil
            }
            let changed = table.signature != signature
            entries = next
            specs = table.specs
            routes = table.routes
            signature = table.signature
            return changed
        }
        guard let swapped else { return ReloadReport() }
        report.toolsChanged = swapped
        for server in retired { await server.shutdown() }
        return report
    }

    private static func launchLogged(_ config: MCPServerConfig) async -> MCPServer? {
        do {
            return try await MCPServer.launch(config)
        } catch {
            FileHandle.standardError.write(
                Data(
                    "[mlx-agent mcp] server \(config.name) failed to launch: \(loggable(error.localizedDescription, limit: 400))\n"
                        .utf8))
            return nil
        }
    }

    /// The table for a set of servers: the specs, the routes, and a signature of what the model
    /// is offered (each tool's exposed name, description and schema), to tell whether a reload
    /// changed it.
    private static func assemble(_ entries: [Entry]) -> (specs: [ToolSpec], routes: [String: Route], signature: [String]) {
        var routes: [String: Route] = [:]
        var specs: [ToolSpec] = []
        var signature: [String] = []
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        for entry in entries {
            for tool in entry.server.tools {
                // Namespace collision: first server wins the bare name; later servers
                // get "<server>__<tool>" so both remain reachable and distinct.
                let exposed = routes[tool.name] == nil ? tool.name : "\(entry.config.name)__\(tool.name)"
                if routes[exposed] != nil { continue }  // extremely unlikely double collision
                let gated = entry.config.gatedTools.contains(tool.name)
                routes[exposed] = Route(
                    server: entry.server, toolName: tool.name, gated: gated,
                    gatedOnlyAfterOutsideContent: entry.config.gatedOnlyAfterOutsideContent.contains(tool.name),
                    bringsOutsideContent: entry.config.bringsOutsideContent(tool.name))
                specs.append(makeToolSpec(tool, exposedName: exposed))
                let schema = (try? encoder.encode(tool.inputSchema)).flatMap { String(data: $0, encoding: .utf8) } ?? ""
                signature.append("\(exposed)\u{0}\(tool.description ?? "")\u{0}\(schema)")
            }
        }
        return (specs, routes, signature)
    }
}

// MARK: - Conversions (MCP <-> mlx-swift-lm)

/// MCP `Tool` -> model-facing ToolSpec. The tool's JSON-Schema `inputSchema` becomes the
/// function `parameters`. A non-object schema falls back to an empty object schema.
func makeToolSpec(_ tool: MCP.Tool, exposedName: String) -> ToolSpec {
    let parameters: [String: any Sendable]
    if case .object = tool.inputSchema,
        let obj = sendableFromMCPValue(tool.inputSchema) as? [String: any Sendable]
    {
        parameters = obj
    } else {
        parameters = ["type": "object", "properties": [String: any Sendable](), "required": [String]()]
    }
    return [
        "type": "function",
        "function": [
            "name": exposedName,
            "description": tool.description ?? "",
            "parameters": parameters,
        ] as [String: any Sendable],
    ]
}

/// Recursively lower an `MCP.Value` into a Sendable JSON tree usable inside a ToolSpec.
///
/// swift-jinja's `Value(any:)` (via swift-transformers' chat-template rendering) converts
/// arrays through a `[Any?]` cast that a heterogeneous `[any Sendable]` array fails - so
/// arrays are emitted with a CONCRETE homogeneous element type when possible ([String],
/// [Int], ...), matching the hand-built ToolSpecs that render correctly. JSON null is
/// dropped to an empty string rather than NSNull (which swift-jinja also cannot convert).
func sendableFromMCPValue(_ value: MCP.Value) -> any Sendable {
    switch value {
    case .null: return ""
    case .bool(let b): return b
    case .int(let i): return i
    case .double(let d): return d
    case .string(let s): return s
    case .data(_, let d): return d.base64EncodedString()
    case .array(let a):
        let elements = a.map { sendableFromMCPValue($0) }
        if let strings = elements as? [String] { return strings }
        if let ints = elements as? [Int] { return ints }
        if let doubles = elements as? [Double] { return doubles }
        if let bools = elements as? [Bool] { return bools }
        if let objects = elements as? [[String: any Sendable]] { return objects }
        return elements
    case .object(let o):
        return o.mapValues { sendableFromMCPValue($0) } as [String: any Sendable]
    }
}

/// ToolCall arguments -> `[String: MCP.Value]` for `callTool`, via a Codable round-trip
/// (both `JSONValue` and `MCP.Value` are Codable). Never builds a shell string.
func mcpArguments(_ call: ToolCall) -> [String: MCP.Value] {
    guard let data = try? JSONEncoder().encode(call.function.arguments),
        let dict = try? JSONDecoder().decode([String: MCP.Value].self, from: data)
    else { return [:] }
    return dict
}

/// Join a tool result's content blocks into a single string. Text passes through;
/// non-text blocks are noted so their presence is not silently dropped.
func joinToolContent(_ content: [MCP.Tool.Content]) -> String {
    content.compactMap { block -> String? in
        switch block {
        case .text(let text, _, _): return text
        case .image(_, let mimeType, _, _): return "[image \(mimeType)]"
        case .audio(_, let mimeType, _, _): return "[audio \(mimeType)]"
        case .resource: return "[resource]"
        case .resourceLink: return "[resource_link]"
        }
    }.joined(separator: "\n")
}
