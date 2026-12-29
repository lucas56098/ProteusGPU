# Shared by the test suites tests/run_*.sh, which source it: one way to report a result.
#
#   result_suite NAME                         the suite of the results that follow
#   result STATUS GROUP NAME MESSAGE [FILE]   one result: STATUS is ok, FAIL or skip, GROUP the case (or empty), and
#                                             FILE details, of which the last 30 lines are shown
#   result_summary                            the counts and the failures; returns 1 if a test failed
#   work_dir NAME                             makes a work folder for the suite and prints its path
#   has_gpu                                   succeeds if nvidia-smi lists a GPU on this machine
#
# A result is a line on the terminal, and with TEST_RESULTS set also a test of a CTRF report, one per line of that
# file: tests/util/ctrf.py makes the report of them. A test lasts from the result before it (or result_suite) to its
# own.
# A suite records what it leaves out (no GPU, no MPI, ...) as skipped: a skip is never a pass.
#
# The work folder lies under TEST_WORK if set, else TMPDIR or /tmp. A suite keeps it when a test fails, so that the
# logs can be looked at, or uploaded by CI.

RESULT_LIB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULT_SUITE=""
RESULT_T0=0
RESULT_PASSED=0
RESULT_FAILED=0
RESULT_SKIPPED=0
RESULT_FAILURES=()

# milliseconds since the epoch
_result_ms() {
    if [ -n "${EPOCHREALTIME:-}" ]; then
        local t="${EPOCHREALTIME/[.,]/}"
        echo $((t / 1000))
    else
        echo $(($(date +%s) * 1000))
    fi
}

has_gpu() {
    command -v nvidia-smi > /dev/null 2>&1 && nvidia-smi -L 2> /dev/null | grep -q '^GPU '
}

result_suite() {
    RESULT_SUITE="$1"
    RESULT_T0="$(_result_ms)"
}

result() {
    local status="$1" group="$2" name="$3" message="$4" file="${5:-}"
    local start="$RESULT_T0" stop label color seconds
    stop="$(_result_ms)"
    RESULT_T0="$stop"
    label="${group}${group:+/}${name}"

    case "$status" in
        ok) color=32; RESULT_PASSED=$((RESULT_PASSED + 1)) ;;
        FAIL) color=31; RESULT_FAILED=$((RESULT_FAILED + 1)); RESULT_FAILURES+=("$label: $message") ;;
        skip) color=33; RESULT_SKIPPED=$((RESULT_SKIPPED + 1)) ;;
        *) echo "result: unknown status $status" >&2; return 2 ;;
    esac
    seconds="$(((stop - start + 500) / 1000))s"
    [ "$status" = skip ] && seconds=""
    if [ -t 1 ]; then
        printf '\033[%sm%-4s\033[0m  %-30s %5s  %s\n' "$color" "$status" "$label" "$seconds" "$message"
    else
        printf '%-4s  %-30s %5s  %s\n' "$status" "$label" "$seconds" "$message"
    fi
    [ -n "$file" ] && [ -f "$file" ] && tail -n 30 "$file" | sed 's/^/        /'

    if [ -n "${TEST_RESULTS:-}" ]; then
        python3 "$RESULT_LIB/ctrf.py" add "$TEST_RESULTS" "$RESULT_SUITE" "$group" "$name" "$status" "$message" \
            "$start" "$stop" "$file"
    fi
    return 0
}

result_summary() {
    echo "$RESULT_SUITE: $RESULT_PASSED passed, $RESULT_FAILED failed, $RESULT_SKIPPED skipped"
    [ "$RESULT_SKIPPED" -gt 0 ] && echo "  the skipped ones are NOT tested: a skip is not a pass"
    if [ "$RESULT_FAILED" -gt 0 ]; then
        echo "failed:"
        printf '  %s\n' "${RESULT_FAILURES[@]}"
        return 1
    fi
    return 0
}

work_dir() {
    local base="${TEST_WORK:-${TMPDIR:-/tmp}}"
    mkdir -p "$base" && mktemp -d "$base/proteus-$1.XXXXXX"
}
