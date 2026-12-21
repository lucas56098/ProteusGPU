#!/usr/bin/env python3
"""The compile-time options of a config file, from the [build] and [options] sections.

    config_options.py <config file> <build dir>
        checks the options against config_template.toml, writes <build dir>/config_options.h if it changed, and
        prints the options for the Makefile, e.g. "DIM=2 MOVING_MESH USE_OPENMP"
    config_options.py --tables <key or key=value> ...
        prints the tables [build] and [options] with these options, each in its table of the template; a key alone
        is set to true
    config_options.py --check
        checks config_template.toml against the code: its options against the switches config.h and the Makefile
        test, its parameters against the keys params.cu reads. Also runs the parser on a few cases

Each option becomes a macro, with its name in capitals. true defines it, false leaves it out. A number defines it to
the number as written in the file. The header changes only when options do, so no rebuild for run-time param changes.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "config_template.toml"
COMPILE_TIME = ("build", "options")
REQUIRED_MARK = "(required)"


class ConfigError(Exception):
    pass


# ==========================================================
# the subset of TOML
# ==========================================================

SECTION_NAME = re.compile(r"[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$")
KEY_LINE = re.compile(r"([A-Za-z0-9_]+)[ \t]*=[ \t]*")
NUMBER = re.compile(r"[+-]?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?")
END_OF_VALUE = " \t,]#"


class Entry:
    """One key = value of a section: kind is boolean, integer, float, string or array; text is the value as written."""

    def __init__(self, section, key, kind, value, text, line, comment=""):
        self.section, self.key, self.kind, self.value, self.text = (
            section,
            key,
            kind,
            value,
            text,
        )
        self.line, self.comment = line, comment


def parse(text):
    """The entries of a config file, in their order; raises ConfigError with the line of the first error."""
    entries, sections, section = [], set(), None
    for number, line in enumerate(text.splitlines(), start=1):
        try:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("["):
                section = parse_section(line)
                if section in sections:
                    raise ConfigError(f"[{section}] is there twice")
                sections.add(section)
                continue
            if section is None:
                raise ConfigError("a key before the first [section]")
            entry = parse_key_line(line, section, number)
            if any(e.section == section and e.key == entry.key for e in entries):
                raise ConfigError(f"{entry.key} is set twice in [{section}]")
            entries.append(entry)
        except ConfigError as error:
            raise ConfigError(f"line {number}: {error}")
    return entries


def parse_section(line):
    if line.startswith("[["):
        raise ConfigError("no arrays of tables, only [section]")
    close = line.find("]")
    if close < 0:
        raise ConfigError("a [section] without its ]")
    name = line[1:close].strip()
    if not SECTION_NAME.match(name):
        raise ConfigError(
            f"[{name}] is not a section name: letters, digits and _, parts apart by dots"
        )
    rest_of_line(line, close + 1)
    return name


def parse_key_line(line, section, number):
    match = KEY_LINE.match(line)
    if not match:
        raise ConfigError('not "key = value" with a bare key (letters, digits and _)')
    kind, value, text, end = parse_value(line, match.end())
    comment = rest_of_line(line, end)
    return Entry(section, match.group(1), kind, value, text, number, comment)


def rest_of_line(line, at):
    """The comment behind a value or a section; nothing else may follow."""
    rest = line[at:].strip()
    if rest and not rest.startswith("#"):
        raise ConfigError(f'"{rest}" after the value')
    return rest[1:].strip()


def parse_value(line, at):
    """The value at line[at]: (kind, value, text as written, the index behind it)."""
    c = line[at : at + 1]
    if c == '"':
        return parse_string(line, at)
    if c == "'":
        raise ConfigError('strings go in "double quotes"')
    if c == "[":
        return parse_array(line, at)
    for word, flag in (("true", True), ("false", False)):
        if line.startswith(word, at) and ends_value(line, at + len(word)):
            return "boolean", flag, word, at + len(word)
    match = NUMBER.match(line, at)
    if match and ends_value(line, match.end()):
        text = match.group(0)
        if match.group(2) or match.group(3):
            return "float", float(text), text, match.end()
        return "integer", int(text), text, match.end()
    raise ConfigError(
        'not a value: true, false, a number, a "string" or a [list] on one line'
    )


def ends_value(line, at):
    return at == len(line) or line[at] in END_OF_VALUE


def parse_string(line, at):
    chars, i = [], at + 1
    while i < len(line):
        c = line[i]
        if c == '"':
            return "string", "".join(chars), "".join(chars), i + 1
        if c == "\\":
            escaped = line[i + 1 : i + 2]
            if escaped not in ('"', "\\"):
                raise ConfigError('in a string, only \\" and \\\\ are escapes')
            chars.append(escaped)
            i += 2
            continue
        chars.append(c)
        i += 1
    raise ConfigError("a string without its closing quote")


def parse_array(line, at):
    items, i = [], skip_spaces(line, at + 1)
    while True:
        if line[i : i + 1] == "]":
            return "array", items, line[at : i + 1], i + 1
        if line[i : i + 1] == "[":
            raise ConfigError("no arrays in arrays")
        if i == len(line) or line[i] == "#":
            raise ConfigError("an array must close on its line")
        kind, value, _, i = parse_value(line, i)
        items.append((kind, value))
        i = skip_spaces(line, i)
        if i == len(line) or line[i] == "#":
            raise ConfigError("an array must close on its line")
        if line[i : i + 1] == ",":
            i = skip_spaces(line, i + 1)
        elif line[i : i + 1] != "]":
            raise ConfigError("the values of an array go apart by commas")


def skip_spaces(line, i):
    while i < len(line) and line[i] in " \t":
        i += 1
    return i


def is_compile_time(section):
    return any(
        section == name or section.startswith(name + ".") for name in COMPILE_TIME
    )


# ==========================================================
# the template
# ==========================================================


def read_template():
    """Every entry of config_template.toml: its lines "key = value  # meaning", set or with a # before the key."""
    lines = []
    for line in TEMPLATE.read_text().splitlines():
        stripped = line.strip()
        # "#key = ..." is an entry left out; "# text", "####" or "#!..." a comment
        entry_line = stripped.startswith("#") and (
            stripped[1:2].isalnum() or stripped[1:2] == "_"
        )
        lines.append(
            stripped[1:]
            if entry_line
            else ("" if stripped.startswith("#") else stripped)
        )
    try:
        return parse("\n".join(lines))
    except ConfigError as error:
        raise ConfigError(f"{TEMPLATE}: {error}")


def compile_time_options(template):
    return {e.key: e for e in template if is_compile_time(e.section)}


# ==========================================================
# a config file into the header
# ==========================================================


def macros(entries, options):
    """The macros of the compile-time entries, in their order, each with its table (build or options); checks them
    against the options of the template."""
    result = []
    for entry in entries:
        if not is_compile_time(entry.section):
            continue
        where = f"line {entry.line}: [{entry.section}] {entry.key}"
        known = options.get(entry.key)
        if known is None:
            raise ConfigError(f"{where} is not an option of config_template.toml")
        if known.section != entry.section:
            raise ConfigError(f"{where} belongs in [{known.section}]")
        if known.kind == "boolean" and entry.kind != "boolean":
            raise ConfigError(f"{where} must be true or false")
        if known.kind == "integer" and entry.kind != "integer":
            raise ConfigError(f"{where} must be a whole number")
        if known.kind == "float" and entry.kind not in ("integer", "float"):
            raise ConfigError(f"{where} must be a number")
        table = entry.section.split(".")[0]
        if entry.kind == "boolean":
            if entry.value:
                result.append((table, entry.key.upper()))
        else:
            result.append((table, f"{entry.key.upper()}={entry.text}"))

    given = {e.key for e in entries if is_compile_time(e.section)}
    for key, known in options.items():
        if REQUIRED_MARK in known.comment and key not in given:
            raise ConfigError(f"[{known.section}] {key} is required")
    return result


def header(switches):
    """The header of the (table, macro) pairs: every macro, and the macros of each table, sorted."""

    def built(table):
        return " ".join(sorted(macro for t, macro in switches if t == table))

    lines = [
        "// Generated by src/config/config_options.py from the [build] and [options] of the config file.",
        "#pragma once",
        "",
    ]
    lines += [f"#define {macro.replace('=', ' ', 1)}" for _, macro in switches]
    lines += [
        "",
        "// those of each table, sorted: a run stops if the [options] of its config file differ, and warns if its",
        "// [build] does (the machine options do not change the physics)",
        f'#define CONFIG_BUILD_BUILT "{built("build")}"',
        f'#define CONFIG_OPTIONS_BUILT "{built("options")}"',
    ]
    return "\n".join(lines) + "\n"


def write_header(config, build_dir):
    try:
        entries = parse(Path(config).read_text())
        switches = macros(entries, compile_time_options(read_template()))
    except OSError as error:
        raise ConfigError(str(error))
    except ConfigError as error:
        raise ConfigError(f"{config}: {error}")

    path = Path(build_dir) / "config_options.h"
    text = header(switches)
    switches = [macro for _, macro in switches]
    if not path.is_file() or path.read_text() != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    print(" ".join(switches))


def print_tables(items):
    """The tables [build] and [options] of key or key=value items, in the order of the template."""
    options = compile_time_options(read_template())
    lines_of = {}
    for item in items:
        key, _, value = item.partition("=")
        if key not in options:
            raise ConfigError(f"{key} is not an option of config_template.toml")
        lines_of.setdefault(options[key].section, []).append(
            f"{key} = {value or 'true'}"
        )
    for section in dict.fromkeys(e.section for e in options.values()):
        if section in lines_of:
            print(f"[{section}]")
            print("\n".join(lines_of[section]))
            print()


# ==========================================================
# the check of the template against the code
# ==========================================================

SWITCH_IN_CONFIG_H = re.compile(
    r"(?:#\s*ifn?def\s+|defined\s*\(\s*)([A-Za-z_][A-Za-z0-9_]*)"
)
SWITCH_IN_MAKEFILE = re.compile(r"is_on,([A-Za-z_][A-Za-z0-9_]*)")
PARAMETER_IN_PARAMS = re.compile(
    r"\.(?:number|whole_number|text|vector|flag|has)\(\s*\"([A-Za-z0-9_]+)\""
)
SECTION_IN_PARAMS = re.compile(r"section\(\s*\"([A-Za-z0-9_.]+)\"")

# (line, the error it must give, or None if it is fine)
PARSER_CASES = [
    (
        '[a]\nx = 1\ny = -2.5e-3\nz = true\ns = "a \\"b\\" c" # comment\nv = [0, -0.05]',
        None,
    ),
    ("[a.b]\nx = [ ]\ny = [1, 2,]", None),
    ("x = 1", "before the first [section]"),
    ("[a]\n[a]", "is there twice"),
    ("[a]\nx = 1\nx = 2", "set twice"),
    ("[[a]]", "no arrays of tables"),
    ("[a]\nx = ics/IC.hdf5", "not a value"),
    ("[a]\nx = 'single'", "double quotes"),
    ("[a]\nx = 01", "not a value"),
    ("[a]\nx = .5", "not a value"),
    ("[a]\nx = 1.", "not a value"),
    ("[a]\nx = inf", "not a value"),
    ("[a]\nx = [[1], [2]]", "no arrays in arrays"),
    ("[a]\nx = [1, 2", "must close on its line"),
    ("[a]\nx = {y = 1}", "not a value"),
    ("[a]\nx.y = 1", "bare key"),
    ('[a]\n"x" = 1', "bare key"),
    ('[a]\nx = "open', "closing quote"),
    ('[a]\nx = "\\n"', "escapes"),
    ("[a]\nx = 1 2", "after the value"),
]


def check():
    """The problems of the template against the code, and of the parser against PARSER_CASES."""
    problems = []
    for text, expected in PARSER_CASES:
        try:
            parse(text)
            error = None
        except ConfigError as e:
            error = str(e)
        if (expected is None) != (error is None) or (
            expected and expected not in error
        ):
            problems.append(f"parser: {text!r} gives {error!r}, expected {expected!r}")

    template = read_template()
    options = compile_time_options(template)
    switches = set(
        SWITCH_IN_CONFIG_H.findall((ROOT / "src/config/config.h").read_text())
    )
    switches |= set(SWITCH_IN_MAKEFILE.findall((ROOT / "Makefile").read_text()))
    switches = {s for s in switches if not s.startswith("__")}
    for name in sorted(switches - {k.upper() for k in options}):
        problems.append(
            f"{name} is a switch of config.h or the Makefile, but not an option of the template"
        )
    for key in sorted(k for k in options if k.upper() not in switches):
        problems.append(
            f"{key} is an option of the template, but config.h and the Makefile never test {key.upper()}"
        )

    params = (ROOT / "src/params/params.cu").read_text()
    run_time = [e for e in template if not is_compile_time(e.section)]
    for key in sorted(
        set(PARAMETER_IN_PARAMS.findall(params)) - {e.key for e in run_time}
    ):
        problems.append(
            f"params.cu reads {key}, but it is not a parameter of the template"
        )
    for key in sorted(
        {e.key for e in run_time} - set(PARAMETER_IN_PARAMS.findall(params))
    ):
        problems.append(
            f"{key} is a parameter of the template, but params.cu never reads it"
        )
    for section in sorted(
        set(SECTION_IN_PARAMS.findall(params)) ^ {e.section for e in run_time}
    ):
        problems.append(
            f"[{section}] is a section of only one of the template and params.cu"
        )
    return problems, len(options), len(run_time)


def main():
    args = sys.argv[1:]
    try:
        if args[:1] == ["--check"] and len(args) == 1:
            problems, n_options, n_parameters = check()
            for problem in problems:
                print(problem)
            if problems:
                sys.exit(1)
            print(
                f"config template: {n_options} options and {n_parameters} parameters match the code"
            )
        elif args[:1] == ["--tables"]:
            print_tables(args[1:])
        elif len(args) == 2:
            write_header(args[0], args[1])
        else:
            sys.exit(__doc__)
    except ConfigError as error:
        print(f"CONFIG: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
