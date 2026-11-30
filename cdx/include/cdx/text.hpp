// =============================================================================
// cdx/text.hpp -- quoting a character of user-typed source in an error message.
//
// Sources are UTF-8 (pybind11 hands Python str over as UTF-8). Quoting the
// single BYTE at a position, as the parsers' "unexpected character '...'"
// once did, cuts a multibyte character in half: the message is then not
// valid UTF-8, and pybind11 raises UnicodeDecodeError from the error path
// instead of the ValueError it was building ("é" or "∞x" typed as a target).
//
// And classifying it: the grammars are ASCII, so their character classes are
// too. <cctype>'s isalpha/isalnum depend on the C locale, which Python sets
// from the environment -- in a Latin-1 or UTF-8 locale bytes >= 0x80 count
// as letters, so "é" was scanned as (half of) an identifier.
// =============================================================================
#pragma once

#include <cstddef>
#include <cstdio>
#include <string>

namespace cdx {

inline bool ascii_digit(char c) { return c >= '0' && c <= '9'; }
inline bool ascii_alpha(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
inline bool ascii_alnum(char c) { return ascii_alpha(c) || ascii_digit(c); }
inline bool ascii_space(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
inline char ascii_lower(char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c; }

// The whole character starting at byte i of s: one UTF-8 sequence when the
// bytes there form a valid one, else that byte as \xNN (never invalid UTF-8).
inline std::string char_at(const std::string& s, std::size_t i) {
    if (i >= s.size()) return {};
    const auto b = static_cast<unsigned char>(s[i]);
    const std::size_t len = b < 0x80 ? 1 : (b >> 5) == 0x6 ? 2 : (b >> 4) == 0xE ? 3 : (b >> 3) == 0x1E ? 4 : 0;
    bool ok = len > 0 && i + len <= s.size();
    for (std::size_t k = 1; ok && k < len; ++k)
        ok = (static_cast<unsigned char>(s[i + k]) & 0xC0) == 0x80;
    if (ok) return s.substr(i, len);
    char buf[8];
    std::snprintf(buf, sizeof buf, "\\x%02X", b);
    return buf;
}

}  // namespace cdx
