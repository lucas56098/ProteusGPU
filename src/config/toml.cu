// implements the reading of a config file in a subset of TOML (toml.h)

#include "config/toml.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <sstream>

namespace config::toml {

    namespace {

        // a line, and where in it the reading is
        struct Cursor {
            const std::string& line;
            size_t             at = 0;

            char peek() const { return at < line.size() ? line[at] : '\0'; }
            bool done() const { return at >= line.size(); }
            void skip_spaces() {
                while (peek() == ' ' || peek() == '\t')
                    at++;
            }
        };

        struct Error {
            std::string what;
        };

        bool is_name_char(char c) {
            return std::isalnum((unsigned char)c) || c == '_';
        }

        // a value ends at the end of the line, a space, a comma, the end of an array or a comment
        bool ends_value(const Cursor& cursor) {
            const char c = cursor.peek();
            return cursor.done() || c == ' ' || c == '\t' || c == ',' || c == ']' || c == '#';
        }

        std::string trimmed(const std::string& text) {
            const size_t first = text.find_first_not_of(" \t\r");
            if (first == std::string::npos) return "";
            return text.substr(first, text.find_last_not_of(" \t\r") - first + 1);
        }

        // only a comment may follow a value or a section
        void expect_end_of_line(Cursor& cursor) {
            const std::string rest = trimmed(cursor.line.substr(std::min(cursor.at, cursor.line.size())));
            if (!rest.empty() && rest[0] != '#') throw Error{"\"" + rest + "\" after the value"};
        }

        Value parse_value(Cursor& cursor);

        Value parse_string(Cursor& cursor) {
            Value value;
            value.kind = Value::Kind::string;
            cursor.at++;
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

        Value parse_array(Cursor& cursor) {
            Value array;
            array.kind = Value::Kind::array;
            cursor.at++;
            cursor.skip_spaces();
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

        // [+-]?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?, which is also a number of TOML
        bool parse_number(Cursor& cursor, Value& value) {
            const std::string& line = cursor.line;
            size_t             at   = cursor.at;
            auto digit              = [&](size_t i) { return i < line.size() && std::isdigit((unsigned char)line[i]); };

            if (at < line.size() && (line[at] == '+' || line[at] == '-')) at++;
            if (!digit(at)) return false;
            if (line[at] == '0') {
                at++;
            } else {
                while (digit(at))
                    at++;
            }
            bool floating = false;
            if (at < line.size() && line[at] == '.' && digit(at + 1)) {
                floating = true;
                at++;
                while (digit(at))
                    at++;
            }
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

            Cursor end{line, at};
            if (!ends_value(end)) return false;
            value.kind   = floating ? Value::Kind::floating : Value::Kind::integer;
            value.text   = line.substr(cursor.at, at - cursor.at);
            value.number = std::strtod(value.text.c_str(), nullptr);
            cursor.at    = at;
            return true;
        }

        Value parse_value(Cursor& cursor) {
            const char c = cursor.peek();
            if (c == '"') return parse_string(cursor);
            if (c == '\'') throw Error{"strings go in \"double quotes\""};
            if (c == '[') return parse_array(cursor);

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
            Value value;
            if (parse_number(cursor, value)) return value;
            throw Error{"not a value: true, false, a number, a \"string\" or a [list] on one line"};
        }

        std::string parse_section(const std::string& line) {
            if (line.compare(0, 2, "[[") == 0) throw Error{"no arrays of tables, only [section]"};
            const size_t close = line.find(']');
            if (close == std::string::npos) throw Error{"a [section] without its ]"};
            const std::string name = trimmed(line.substr(1, close - 1));

            bool valid = !name.empty() && name.front() != '.' && name.back() != '.';
            for (size_t i = 0; i < name.size(); i++) {
                const bool dot = name[i] == '.';
                if (!(is_name_char(name[i]) || (dot && name[i + 1] != '.'))) valid = false;
            }
            if (!valid) throw Error{"[" + name + "] is not a section name: letters, digits and _, parts apart by dots"};

            Cursor cursor{line, close + 1};
            expect_end_of_line(cursor);
            return name;
        }

    } // namespace

    std::string parse(const std::string& text, Document& document) {
        std::istringstream stream(text);
        std::string        raw;
        Section*           section = nullptr;
        for (int number = 1; std::getline(stream, raw); number++) {
            try {
                const std::string line = trimmed(raw);
                if (line.empty() || line[0] == '#') continue;
                if (line[0] == '[') {
                    const std::string name = parse_section(line);
                    if (document.count(name)) throw Error{"[" + name + "] is there twice"};
                    section = &document[name];
                    continue;
                }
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

                value.line = number;
                if (!section->emplace(key, value).second) throw Error{key + " is set twice in its section"};
            } catch (const Error& error) { return "line " + std::to_string(number) + ": " + error.what; }
        }
        return "";
    }

    bool is_compile_time(const std::string& section) {
        for (const std::string name : {"build", "options"}) {
            if (section == name || section.compare(0, name.size() + 1, name + ".") == 0) return true;
        }
        return false;
    }

    std::string compile_time_options(const Document& document, const std::string& table) {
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
        std::sort(options.begin(), options.end());
        std::string joined;
        for (const std::string& option : options)
            joined += (joined.empty() ? "" : " ") + option;
        return joined;
    }

} // namespace config::toml
