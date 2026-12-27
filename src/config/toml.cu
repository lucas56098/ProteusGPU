//  Config module: implementation of toml.h

#include "config/toml.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <sstream>

namespace config::toml {

    /* ---- helpers ---- */

    namespace {

        // stores a line and the read position in it
        struct Cursor {
            const std::string& line;
            size_t             at = 0;

            // get char at the position ('\0' at the end)
            char peek() const { return at < line.size() ? line[at] : '\0'; }

            // check if at the end
            bool done() const { return at >= line.size(); }

            // skip spaces and tabs
            void skip_spaces() {
                while (peek() == ' ' || peek() == '\t')
                    at++;
            }
        };

        // stores a parse error
        struct Error {
            std::string what;
        };

        // check if c may be in a name (letter, digit or _)
        bool is_name_char(char c) {
            return std::isalnum((unsigned char)c) || c == '_';
        }

        // check if a value ends here (end of line, space, comma, ] or comment)
        bool ends_value(const Cursor& cursor) {
            const char c = cursor.peek();
            return cursor.done() || c == ' ' || c == '\t' || c == ',' || c == ']' || c == '#';
        }

        // remove spaces at both ends
        std::string trimmed(const std::string& text) {

            const size_t first = text.find_first_not_of(" \t\r");
            if (first == std::string::npos) return "";
            return text.substr(first, text.find_last_not_of(" \t\r") - first + 1);
        }

        // stop if anything but a comment follows
        void expect_end_of_line(Cursor& cursor) {
            const std::string rest = trimmed(cursor.line.substr(std::min(cursor.at, cursor.line.size())));
            if (!rest.empty() && rest[0] != '#') throw Error{"\"" + rest + "\" after the value"};
        }

        // parse a value (defined below)
        Value parse_value(Cursor& cursor);

        // parse a "string"
        Value parse_string(Cursor& cursor) {

            // skip opening quote
            Value value;
            value.kind = Value::Kind::string;
            cursor.at++;

            // read until the closing quote (only \" and \\ are escapes)
            while (!cursor.done()) {
                const char c = cursor.peek();
                if (c == '"') {
                    cursor.at++;
                    return value;
                }
                if (c == '\\') {
                    cursor.at++;
                    const char escaped = cursor.peek();
                    if (escaped != '"' && escaped != '\\') throw Error{"in a string, only \\\" and \\\\ are escapes"};
                }
                value.text += cursor.peek();
                cursor.at++;
            }
            throw Error{"a string without its closing quote"};
        }

        // parse a one-line [array]
        Value parse_array(Cursor& cursor) {

            // skip [
            Value array;
            array.kind = Value::Kind::array;
            cursor.at++;
            cursor.skip_spaces();

            // read values apart by commas until ]
            while (true) {
                if (cursor.peek() == ']') {
                    cursor.at++;
                    return array;
                }
                if (cursor.peek() == '[') throw Error{"no arrays in arrays"};
                if (cursor.done() || cursor.peek() == '#') throw Error{"an array must close on its line"};
                array.items.push_back(parse_value(cursor));
                cursor.skip_spaces();
                if (cursor.done() || cursor.peek() == '#') throw Error{"an array must close on its line"};
                if (cursor.peek() == ',') {
                    cursor.at++;
                    cursor.skip_spaces();
                } else if (cursor.peek() != ']') {
                    throw Error{"the values of an array go apart by commas"};
                }
            }
        }

        // parse a number (returns false if there is none)
        bool parse_number(Cursor& cursor, Value& value) {

            // format: [+-]?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?, also a valid TOML number
            const std::string& line = cursor.line;
            size_t             at   = cursor.at;
            auto digit              = [&](size_t i) { return i < line.size() && std::isdigit((unsigned char)line[i]); };

            // sign and whole part
            if (at < line.size() && (line[at] == '+' || line[at] == '-')) at++;
            if (!digit(at)) return false;
            if (line[at] == '0') {
                at++;
            } else {
                while (digit(at))
                    at++;
            }

            // fraction
            bool floating = false;
            if (at < line.size() && line[at] == '.' && digit(at + 1)) {
                floating = true;
                at++;
                while (digit(at))
                    at++;
            }

            // exponent
            if (at < line.size() && (line[at] == 'e' || line[at] == 'E')) {
                size_t exponent = at + 1;
                if (exponent < line.size() && (line[exponent] == '+' || line[exponent] == '-')) exponent++;
                if (digit(exponent)) {
                    floating = true;
                    at       = exponent;
                    while (digit(at))
                        at++;
                }
            }

            // number must end here, then store it
            Cursor end{line, at};
            if (!ends_value(end)) return false;
            value.kind   = floating ? Value::Kind::floating : Value::Kind::integer;
            value.text   = line.substr(cursor.at, at - cursor.at);
            value.number = std::strtod(value.text.c_str(), nullptr);
            cursor.at    = at;
            return true;
        }

        // parse a value (string, array, true/false or number)
        Value parse_value(Cursor& cursor) {

            // string or array
            const char c = cursor.peek();
            if (c == '"') return parse_string(cursor);
            if (c == '\'') throw Error{"strings go in \"double quotes\""};
            if (c == '[') return parse_array(cursor);

            // true or false
            for (const bool flag : {true, false}) {
                const std::string word = flag ? "true" : "false";
                Cursor            end{cursor.line, cursor.at + word.size()};
                if (cursor.line.compare(cursor.at, word.size(), word) == 0 && ends_value(end)) {
                    Value value;
                    value.kind    = Value::Kind::boolean;
                    value.boolean = flag;
                    value.text    = word;
                    cursor.at     = end.at;
                    return value;
                }
            }

            // number
            Value value;
            if (parse_number(cursor, value)) return value;
            throw Error{"not a value: true, false, a number, a \"string\" or a [list] on one line"};
        }

        // parse a [section] header (returns its name)
        std::string parse_section(const std::string& line) {

            // find name
            if (line.compare(0, 2, "[[") == 0) throw Error{"no arrays of tables, only [section]"};
            const size_t close = line.find(']');
            if (close == std::string::npos) throw Error{"a [section] without its ]"};
            const std::string name = trimmed(line.substr(1, close - 1));

            // check name (letters, digits and _, parts apart by dots)
            bool valid = !name.empty() && name.front() != '.' && name.back() != '.';
            for (size_t i = 0; i < name.size(); i++) {
                const bool dot = name[i] == '.';
                if (!(is_name_char(name[i]) || (dot && name[i + 1] != '.'))) valid = false;
            }
            if (!valid) throw Error{"[" + name + "] is not a section name: letters, digits and _, parts apart by dots"};

            // only a comment may follow
            Cursor cursor{line, close + 1};
            expect_end_of_line(cursor);
            return name;
        }

    } // namespace

    /* ---- parse config file ---- */

    // parse text into document (returns "" or "line <n>: <error>")
    std::string parse(const std::string& text, Document& document) {

        std::istringstream stream(text);
        std::string        raw;
        Section*           section = nullptr;
        for (int number = 1; std::getline(stream, raw); number++) {
            try {
                // skip empty lines and comments
                const std::string line = trimmed(raw);
                if (line.empty() || line[0] == '#') continue;

                // section header
                if (line[0] == '[') {
                    const std::string name = parse_section(line);
                    if (document.count(name)) throw Error{"[" + name + "] is there twice"};
                    section = &document[name];
                    continue;
                }

                // key = value
                if (section == nullptr) throw Error{"a key before the first [section]"};
                Cursor cursor{line};
                while (is_name_char(cursor.peek()))
                    cursor.at++;
                const std::string key = line.substr(0, cursor.at);
                cursor.skip_spaces();
                if (key.empty() || cursor.peek() != '=') {
                    throw Error{"not \"key = value\" with a bare key (letters, digits and _)"};
                }
                cursor.at++;
                cursor.skip_spaces();
                Value value = parse_value(cursor);
                expect_end_of_line(cursor);

                // store value (once per section)
                value.line = number;
                if (!section->emplace(key, value).second) throw Error{key + " is set twice in its section"};
            } catch (const Error& error) { return "line " + std::to_string(number) + ": " + error.what; }
        }
        return "";
    }

    // check if a section is compile-time ([build], [options] and their dotted sections)
    bool is_compile_time(const std::string& section) {

        for (const std::string name : {"build", "options"}) {
            if (section == name || section.compare(0, name.size() + 1, name + ".") == 0) return true;
        }
        return false;
    }

    // get compile-time options of a table as macros, like config_options.py (sorted: KEY if true, KEY=number)
    std::string compile_time_options(const Document& document, const std::string& table) {

        // options of all sections of the table, as macros
        std::vector<std::string> options;
        for (const auto& [name, section] : document) {
            if (name != table && name.compare(0, table.size() + 1, table + ".") != 0) continue;
            for (const auto& [key, value] : section) {
                std::string macro = key;
                for (char& c : macro)
                    c = (char)std::toupper((unsigned char)c);
                if (value.kind == Value::Kind::boolean) {
                    if (value.boolean) options.push_back(macro);
                } else if (value.is_number()) {
                    options.push_back(macro + "=" + value.text);
                } else {
                    options.push_back(macro + "=?"); // not an option; config_options.py stops the build on it
                }
            }
        }

        // sort and join
        std::sort(options.begin(), options.end());
        std::string joined;
        for (const std::string& option : options)
            joined += (joined.empty() ? "" : " ") + option;
        return joined;
    }

} // namespace config::toml
