# Dependency pins

Version ranges live in `project.yml` (`packages:`); the exact resolved versions live in `mlx-agent.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved`, which is committed - that file is what makes a build reproducible, so review it in diffs. Keep this list, `project.yml`, and `Package.resolved` in step.

Cadabra's update script builds against these committed pins and, by default, checks for newer allowed versions and says so loudly when they are out; Interpreter's update script re-resolves the graph before it builds, so its agent is built from versions newer than the committed ones whenever newer ones are out. Either way a shipped agent is never frozen years behind the ranges above without anyone noticing. See [Updating](#updating) - including how to turn each off.

- `mlx-swift-lm` 3.33.0 (MLXLLM, MLXLMCommon, MLXHuggingFace). 3.33 is the first release that classifies reasoning on the streaming API (`Generation.reasoning`, Gemma 4's labeled channels), which MLXBackend relies on; do not go below it.
- `mlx-swift` 0.33.0 (MLX; `minorVersion: 0.33.0`, i.e. up-to-next-minor, to match mlx-swift-lm 3.33.0, which itself asks for `.upToNextMinor(from: "0.33.0")`). These two move TOGETHER: an mlx-swift-lm minor release that needs a newer mlx-swift minor cannot resolve until the `minorVersion` here is raised, so a re-resolve alone silently stays on the old mlx-swift-lm.
- `swift-transformers` 1.4.x (Tokenizers) - mlx-swift-lm 3.x decoupled the tokenizer integration into an OPT-IN dependency the consumer must supply; the `#huggingFaceTokenizerLoader()` macro expands to `Tokenizers.AutoTokenizer`. `swift-huggingface` (1.0.1 at present) comes in transitively (the `HuggingFace`/Hub client).
- `swift-sdk` (MCP) 0.9.0+ - MCP stdio tool clients (one per configured server).
- `swift-jinja` 3.2.1 (`majorVersion`, so 3.x) - transitive via swift-transformers (which allows `2.4.2..<4.0.0`), pinned explicitly for two reasons. Agentic MLX turns need the 2.4.2 string-filter coercion fix (undefined/null coerce like Jinja2's `soft_str`; gemma-family tool templates do `value['type'] | upper` on optional MCP params). And 3.x is the Jinja2-conformance line (whitespace control in the lexer, the single trailing newline dropped, booleans and none printed as Python's `str()` does, filters binding tighter than binary operators, ...), so a chat template renders here the way the Python reference renders it. Its API break (lexer, parser and interpreter made internal) does not reach us: nothing in this repo imports Jinja, and swift-transformers 1.4 builds against it.

The graph resolves cleanly against mlx-swift-lm's `swift-syntax 602..<604` constraint (resolves 603.0.2 with prebuilt macro binaries).

Two transitive packages stay behind their newest release because an upstream manifest caps them, not because of anything here: `swift-syntax` (604.x is out; mlx-swift-lm allows `..<604`) and `swift-crypto` (5.x is out; swift-transformers allows `3.0.0..<5.0.0`). `yyjson` is still an exact pin in swift-transformers, but its `Package@swift-6.1.swift` manifest pins 0.13.0, the newest, and that is the one our toolchain reads.

## Updating

Run:

```
tools/resolve_latest_packages.sh
```

It re-resolves the graph to the newest versions the ranges allow, prints the resulting pins, and then compares each DIRECT dependency in `project.yml` with the newest release tag upstream, flagging any that a version range still holds back (`--no-upstream-check` skips that query, e.g. offline). Both app update scripts run it before every agent build they perform (so: not under `--skip-build`). Interpreter's `update_interpreter.sh` runs it as above, re-resolving before the build; `--skip-agent-package-update` opts out. Cadabra's `update-cadabra.sh` runs it with `--check`, which resolves the same way, prints one `NEWER: <package> <old> -> <new>` line per pin that would move, puts the previous pins back and exits 3 (0 when nothing moved), so the build uses the committed pins and the update script repeats the NEWER lines in its final summary; `--update-agent-packages` re-resolves and builds with the new versions instead, and `--skip-agent-package-check` (old name `--skip-agent-package-update`) skips the check. Building against the committed pins refuses to run if `Package.resolved` is missing, since the build would then upgrade regardless.

The result is a diff in this repo, not a silent change: **review the `Package.resolved` diff and commit it** (and update the versions listed above when a pin moves).

What the script does, and why each step is there - every one dodges a way the build stays green on old versions without a word:

- **It deletes `Package.resolved` first.** There is no `xcodebuild -updatePackages`, and `-resolvePackageDependencies` on its own honors the existing file. `swift package update` is not an option here - no `Package.swift`. The previous file is copied to a temp dir and restored if resolution fails, and by a signal handler if the run is interrupted (Ctrl-C, or a closed terminal) while it is gone.
- **It deletes `build/SourcePackages/checkouts` and `workspace-state.json` too**, or the "upgrade" can go backwards. With no `Package.resolved`, SwiftPM still prefers whatever is already checked out whenever that satisfies the ranges, even though it fetches every repository first. Measured 2026-10-15: a `build/` last resolved in August re-resolved swift-jinja 2.5.1 -> 2.4.2, swift-huggingface 0.11.0 -> 0.9.0 and eight more packages DOWNWARD, while the log said "Updating from" for each. The fetched clones under `repositories/` stay, so this costs a local re-checkout (the whole run took 42 s on a warm cache), not a re-download. Any pin that still goes down is printed as a warning.
- **It checks upstream tags**, because a range can block a release and no resolver output says so. mlx-swift-lm 3.32 needed mlx-swift 0.32, which `minorVersion: 0.31.4` could not reach, so the resolve "succeeded" on 3.31.4. Raise a range in `project.yml` (then `xcodegen generate`) when it is ours; when another package's manifest caps it (swift-syntax and swift-crypto above), it waits for that package.
