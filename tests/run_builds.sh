#!/usr/bin/env bash
# Builds Proteus and runs its unit tests once for every line of tests/builds/configs.txt, each in its own build
# folder, from a config file with the options of the line.
#
#   tests/run_builds.sh          every line
#   tests/run_builds.sh --cpu    only the lines without CUDA, for machines without a GPU
#
# A configuration fails if the build or a test fails, or if any warning shows up. Exits with 1 if one fails.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIGS="$ROOT/tests/builds/configs.txt"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

cpu_only=0
[ "${1:-}" = "--cpu" ] && cpu_only=1

passed=0
failed=0
skipped=0
while read -r name options; do
    case "$name" in '' | '#'*) continue ;; esac

    if [ $cpu_only = 1 ] && [[ " $options " == *" cuda "* ]]; then
        echo "skip  $name"
        skipped=$((skipped + 1))
        continue
    fi

    # the options of this line as a config file of its own
    log="$WORK/$name.log"
    # shellcheck disable=SC2086
    python3 "$ROOT/src/config/config_options.py" --tables $options > "$WORK/$name.toml" 2> "$log" &&
        make -C "$ROOT" -s all test CONFIG="$WORK/$name.toml" BUILD_DIR="$WORK/build_$name" \
            EXEC="$WORK/proteus_$name" < /dev/null >> "$log" 2>&1
    status=$?

    if [ $status = 0 ] && ! grep -qi "warning" "$log"; then
        echo "ok    $name"
        passed=$((passed + 1))
    else
        echo "FAIL  $name"
        tail -n 30 "$log"
        failed=$((failed + 1))
    fi
done < "$CONFIGS"

echo "build matrix: $passed passed, $failed failed, $skipped skipped"
[ $failed = 0 ]
