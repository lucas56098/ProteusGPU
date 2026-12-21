#!/usr/bin/env bash
# Builds Proteus and runs its unit tests once for every line of tests/builds/configs.txt, each in its own build
# folder, from a config file with the options of the line.
#
#   tests/run_builds.sh          every line
#   tests/run_builds.sh --cpu    only the lines without CUDA, for machines without a GPU
#
# A configuration fails if the build or a test fails, or if any warning shows up. Exits with 1 if one fails, and then
# keeps the logs. The results go through tests/util/lib.sh, which also records them for a CTRF report.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$ROOT/tests/util/lib.sh"
result_suite builds
CONFIGS="$ROOT/tests/builds/configs.txt"
WORK="$(work_dir builds)" || exit 1
trap 'rm -rf "$WORK"' EXIT

cpu_only=0
[ "${1:-}" = "--cpu" ] && cpu_only=1

while read -r name options; do
    case "$name" in '' | '#'*) continue ;; esac

    if [ $cpu_only = 1 ] && [[ " $options " == *" cuda "* ]]; then
        result skip "" "$name" "needs CUDA, left out with --cpu"
        continue
    fi

    # the options of this line as a config file of its own
    log="$WORK/$name.log"
    # shellcheck disable=SC2086
    python3 "$ROOT/src/config/config_options.py" --tables $options > "$WORK/$name.toml" 2> "$log" &&
        make -C "$ROOT" -s all test CONFIG="$WORK/$name.toml" BUILD_DIR="$WORK/build_$name" \
            EXEC="$WORK/proteus_$name" < /dev/null >> "$log" 2>&1
    status=$?

    if [ $status != 0 ]; then
        result FAIL "" "$name" "the build or a test, see $log" "$log"
        trap 'echo "kept in $WORK"' EXIT
    elif grep -qi "warning" "$log"; then
        result FAIL "" "$name" "a warning, see $log" "$log"
        trap 'echo "kept in $WORK"' EXIT
    else
        result ok "" "$name" "$options"
    fi
done < "$CONFIGS"

result_summary
