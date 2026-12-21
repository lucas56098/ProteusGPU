#pragma once

// A config file in the subset of TOML that src/config/config_options.py reads too: [section] headers, also dotted,
// key = value with bare keys, and as values true and false, numbers, "strings" with the escapes \" and \\, and
// one-line arrays of these. Anything else is an error, so that every config file stays valid TOML.

#include <map>
#include <string>
#include <vector>

namespace config::toml {

    struct Value {
        enum class Kind { boolean, integer, floating, string, array };

        Kind               kind = Kind::boolean;
        std::string        text; // as written for true, false and numbers; the contents of a string
        bool               boolean = false;
        double             number  = 0.0; // of an integer or a floating
        std::vector<Value> items; // of an array
        int                line = 0;

        bool is_number() const { return kind == Kind::integer || kind == Kind::floating; }
    };

    using Section  = std::map<std::string, Value>;
    using Document = std::map<std::string, Section>;

    // the sections of text into document; returns "" for a config file, otherwise "line <n>: <what is wrong>"
    std::string parse(const std::string& text, Document& document);

    // the compile-time sections: [build] and [options], and those whose names start with "build." or "options."
    bool is_compile_time(const std::string& section);

    // the compile-time options of one table, "build" or "options" (with its dotted sections), as config_options.py
    // turns them into macros, sorted, apart by spaces: a key in capitals if true, KEY=number for a number, nothing if
    // false
    std::string compile_time_options(const Document& document, const std::string& table);

} // namespace config::toml
