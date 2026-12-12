// AgentText - a tool call's arguments as one bounded line, for a permission question.
//
// A question that names only the tool ("Allow execute_command?") can be approved without seeing
// what the call does: the arguments sit in a tool card that many clients show folded. The
// question carries this line instead, `command: "ls -la /tmp"`, so the action is in front of the
// person who approves it.
//
// The arguments come from the model, which may have read planted text, so the line is made safe to
// show: control and format characters (escape sequences, bidirectional overrides that reorder what
// is displayed, zero-width characters), scalars that draw nothing or a blank (Hangul fillers,
// variation selectors, tag characters, the blank braille cell) and every run of whitespace,
// newlines included, become one space. A key that is not a plain name is quoted like a string
// value, so a key cannot forge another `key: "value"` pair. The line is cut at a limit in Unicode
// scalars, not Characters (one base letter with thousands of combining marks is one Character),
// and says how much was cut, so a long command cannot hide its tail behind an innocent start
// without the reader being told.

import Foundation

/// `arguments`, a JSON object as text, as one line: `key: value` pairs in key order, joined with
/// ", ". A string value is quoted, and so is a key that is not a plain ASCII name; any other value
/// is compact JSON. At most `limit` scalars are kept, then " ... (N more characters)". Text that
/// is not a JSON object is shown as it is, cleaned and cut the same way. Empty for no arguments.
public func argumentSummary(_ arguments: String, limit: Int = 200) -> String {
    let full: String
    if let data = arguments.data(using: .utf8),
        let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    {
        full = object.keys.sorted().map { key in
            "\(summaryKey(key)): \(summaryValue(object[key] as Any))"
        }.joined(separator: ", ")
    } else {
        full = arguments
    }
    return boundedLine(full, limit: limit)
}

/// A key as it is when it is a plain name (ASCII letters, digits, "_", "-", "."), otherwise quoted
/// and escaped like a string value: a key such as `a": "ls", command` would otherwise read as
/// pairs.
private func summaryKey(_ key: String) -> String {
    let plain = !key.isEmpty && key.unicodeScalars.allSatisfy { scalar in
        ("a"..."z").contains(scalar) || ("A"..."Z").contains(scalar) || ("0"..."9").contains(scalar)
            || scalar == "_" || scalar == "-" || scalar == "."
    }
    return plain ? key : summaryValue(key)
}

private func summaryValue(_ value: Any) -> String {
    if let text = value as? String {
        let escaped = text.replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
        return "\"\(escaped)\""
    }
    if let data = try? JSONSerialization.data(
        withJSONObject: value, options: [.fragmentsAllowed, .sortedKeys, .withoutEscapingSlashes]),
        let text = String(data: data, encoding: .utf8)
    {
        return text
    }
    return String(describing: value)
}

/// `text` with control, format, invisible and whitespace runs folded to one space, trimmed, and
/// cut at `limit` scalars with the number of scalars left out.
func boundedLine(_ text: String, limit: Int) -> String {
    let fold = CharacterSet.whitespacesAndNewlines.union(.controlCharacters)
    var kept = String.UnicodeScalarView()
    var keptCount = 0
    var total = 0
    var gap = false
    for scalar in text.unicodeScalars {
        // Default-ignorable scalars (Hangul fillers U+115F/U+3164, variation selectors, tag
        // characters) and the blank braille cell U+2800 show nothing or a blank, so they could
        // pad or disguise the line just as spaces would.
        if fold.contains(scalar)
            || (!scalar.isASCII
                && (scalar.properties.isDefaultIgnorableCodePoint || scalar.value == 0x2800))
        {
            gap = total > 0
            continue
        }
        if gap {
            total += 1
            if keptCount < limit {
                kept.append(" ")
                keptCount += 1
            }
            gap = false
        }
        total += 1
        if keptCount < limit {
            kept.append(scalar)
            keptCount += 1
        }
    }
    let left = total - keptCount
    guard left > 0 else { return String(kept) }
    return String(kept) + " ... (\(left) more characters)"
}
