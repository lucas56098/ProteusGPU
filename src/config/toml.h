#pragma once

//  Config module: reader of config files (subset of TOML, same as config_options.py)
//      - [section] headers (also dotted), key = value with bare keys
//      - values: true/false, numbers, "strings" (escapes \" and \\), one-line arrays of these
//      - anything else is an error (so every config file stays valid TOML)

#include <map>
#include <string>
#include <vector>

namespace config::toml {

    // stores a value of the config file
    struct Value {

        // kind of value
        enum class Kind { boolean, integer, floating, string, array };

        Kind               kind = Kind::boolean;
        std::string        text; // as written (for a string: its contents)
        bool               boolean = false;
        double             number  = 0.0; // value of a number
        std::vector<Value> items; // items of an array
        int                line = 0; // line in the file

        // check if value is a number
        bool is_number() const { return kind == Kind::integer || kind == Kind::floating; }
    };

    // keys of a section, sections of a file
    using Section  = std::map<std::string, Value>;
    using Document = std::map<std::string, Section>;

    // parse text into document (returns "" or "line <n>: <error>")
    std::string parse(const std::string& text, Document& document);

    // check if a section is compile-time ([build], [options] and their dotted sections)
    bool is_compile_time(const std::string& section);

    // get compile-time options of a table as macros, like config_options.py (sorted: KEY if true, KEY=number)
    std::string compile_time_options(const Document& document, const std::string& table);

} // namespace config::toml
