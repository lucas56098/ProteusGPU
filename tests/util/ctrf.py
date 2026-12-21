#!/usr/bin/env python3
"""CTRF reports (ctrf.io, JSON) of the test suites, for a summary on a pull request.

The suites record each result through tests/util/lib.sh, which calls `add` when TEST_RESULTS names a file: one CTRF test
per line of it. `report` makes one report of such files.

    tests/util/ctrf.py add <file> <suite> <group> <name> <status> <message> <start> <stop> [<details>]
        appends a test: <status> is ok, FAIL or skip, <start> and <stop> milliseconds since the epoch, and <details>
        a file whose last lines become the trace of a failure, or the output of a pass
    tests/util/ctrf.py broken <file> <suite> <exit status> <log>
        appends a failed test for a suite that failed without recording a failure, e.g. one that crashed, with the end
        of its log as the trace; does nothing for exit status 0
    tests/util/ctrf.py report <report> <file> ...
        the CTRF report of all the tests in the files
"""

import json
import sys
import time

STATUS = {"ok": "passed", "FAIL": "failed", "skip": "skipped"}
COUNTS = ("passed", "failed", "pending", "skipped", "other")
DETAIL_LINES = 50


def tail(path, n=DETAIL_LINES):
    try:
        with open(path, errors="replace") as f:
            return [line.rstrip("\n") for line in f.readlines()[-n:]]
    except (FileNotFoundError, IsADirectoryError):
        return []


def append(path, test):
    with open(path, "a") as f:
        f.write(json.dumps(test) + "\n")


def add(path, suite, group, name, status, message, start, stop, details=""):
    test = {
        "name": f"{suite}: {group}/{name}" if group else f"{suite}: {name}",
        "status": STATUS[status],
        "duration": int(stop) - int(start) if status != "skip" else 0,
        "start": int(start),
        "stop": int(stop),
        "suite": [suite] + ([group] if group else []),
    }
    if message:
        test["message"] = message
    lines = tail(details) if details else []
    if lines and test["status"] == "failed":
        test["trace"] = "\n".join(lines)
    elif lines:
        test["stdout"] = lines
    append(path, test)


def read(paths):
    tests = []
    for path in paths:
        try:
            with open(path) as f:
                tests += [json.loads(line) for line in f if line.strip()]
        except FileNotFoundError:
            pass
    return tests


def broken(path, suite, exit_status, log):
    if int(exit_status) == 0:
        return
    if any(t["status"] == "failed" and t["suite"][0] == suite for t in read([path])):
        return
    now = int(time.time() * 1000)
    test = {"name": f"{suite}: the suite", "status": "failed", "duration": 0, "start": now, "stop": now,
            "suite": [suite], "message": f"exit status {exit_status} without a failed test"}
    lines = tail(log)
    if lines:
        test["trace"] = "\n".join(lines)
    append(path, test)


def report(out, paths):
    tests = read(paths)
    now = int(time.time() * 1000)
    start = min((t["start"] for t in tests), default=now)
    stop = max((t["stop"] for t in tests), default=now)
    summary = {"tests": len(tests)}
    summary.update({s: sum(t["status"] == s for t in tests) for s in COUNTS})
    summary.update({"start": start, "stop": stop})
    ctrf = {"reportFormat": "CTRF", "specVersion": "0.3.0",
            "results": {"tool": {"name": "Proteus tests"}, "summary": summary, "tests": tests}}
    with open(out, "w") as f:
        json.dump(ctrf, f, indent=1)
    print(f"{out}: {len(tests)} tests, " + ", ".join(f"{summary[k]} {k}" for k in COUNTS if summary[k]))


def main():
    command, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if command == "add" and len(args) in (8, 9) and args[4] in STATUS:
        add(*args)
    elif command == "broken" and len(args) == 4:
        broken(*args)
    elif command == "report" and len(args) >= 1:
        report(args[0], args[1:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
