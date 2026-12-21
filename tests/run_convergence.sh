#!/usr/bin/env bash
# Runs every case of tests/convergence/ at its resolutions, on the CPU and on the GPU, and lets its check.py measure
# the order at which the error falls with the resolution. Every build has a moving mesh and individual timesteps.
#
#   tests/run_convergence.sh               every case, on CPU and GPU
#   tests/run_convergence.sh --cpu         only on the CPU, for machines without a GPU
#   tests/run_convergence.sh --only sod    one case
#   tests/run_convergence.sh --keep        keeps the builds, initial conditions and snapshots, and says where
#   tests/run_convergence.sh --switch enable_profiling   every build also with this option (key or key=value)
#
# A case is a folder with case.sh, which sets CASE_DESC, CASE_DIM, CASE_RESOLUTIONS, CASE_TIME_END, CASE_IC and
# CASE_MIN_ORDER, and check.py, which reads the list of runs and fails if an order is below CASE_MIN_ORDER.
# Exits with 1 if a case fails. The results go through tests/util/lib.sh, which also records them for a CTRF report; the
# GPU left out with --cpu is recorded as skipped.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CASES="$ROOT/tests/convergence"
. "$ROOT/tests/util/lib.sh"
result_suite convergence
WORK="$(work_dir convergence)" || exit 1

# the adiabatic index of the builds: the default, without adiabatic_index
GAMMA=1.6666666666666667

cpu_only=0
only=""
keep=0
switches=""
while [ $# -gt 0 ]; do
    case "$1" in
        --cpu) cpu_only=1 ;;
        --switch) switches="$switches ${2:-}"; shift ;;
        --only) only="${2:-}"; shift ;;
        --keep) keep=1 ;;
        *) echo "unknown option $1"; exit 2 ;;
    esac
    shift
done
if [ $keep = 1 ]; then trap 'echo "kept in $WORK"' EXIT; else trap 'rm -rf "$WORK"' EXIT; fi

devices="cpu gpu"

# the executable for a dimension and a device, built once into its own folder from the config file
# $WORK/<dim>d_<device>.toml, which holds its options; prints its path. The snapshots hold the mesh, as the checks
# weigh the error of every cell with its volume
executable() {
    local name="${1}d_$2"
    if [ ! -x "$WORK/build_$name/Proteus" ]; then
        local options="dim=$1 use_openmp moving_mesh individual_timesteps output_debug $switches"
        [ "$2" = gpu ] && options="$options cuda"
        # shellcheck disable=SC2086
        python3 "$ROOT/src/config/config_options.py" --tables $options > "$WORK/$name.toml" \
            2> "$WORK/build_$name.log" || return 1
        make -C "$ROOT" -s CONFIG="$WORK/$name.toml" BUILD_DIR="$WORK/build_$name" EXEC="$WORK/build_$name/Proteus" \
            < /dev/null >> "$WORK/build_$name.log" 2>&1 || return 1
    fi
    echo "$WORK/build_$name/Proteus"
}

for case_folder in "$CASES"/*/; do
    case_name="$(basename "$case_folder")"
    [ -f "$case_folder/case.sh" ] || continue
    [ -n "$only" ] && [ "$case_name" != "$only" ] && continue
    . "$case_folder/case.sh"
    echo "$case_name: $CASE_DESC"

    for device in $devices; do
        if [ $cpu_only = 1 ] && [ $device = gpu ]; then
            result skip "$case_name" "$device" "left out with --cpu"
            continue
        fi
        problem=""
        details=""
        runs=""
        if ! exe="$(executable "$CASE_DIM" "$device")"; then
            problem="the build, see $WORK/build_${CASE_DIM}d_$device.log"
            details="$WORK/build_${CASE_DIM}d_$device.log"
        fi

        for n in $CASE_RESOLUTIONS; do
            [ -n "$problem" ] && break
            ic="$WORK/$case_name/ic_$n.hdf5"
            out="$WORK/$case_name/$device/n$n"
            mkdir -p "$out"

            # the initial conditions once per resolution, for every device
            if [ ! -f "$ic" ] && ! python3 "$ROOT"/$CASE_IC --n "$n" --filename "$ic" --config /dev/null > "$out/ic.log" 2>&1; then
                problem="the initial conditions at n = $n, see $out/ic.log"
                details="$out/ic.log"
                break
            fi

            # the config file of the run: the options of its build, then one snapshot at the start, one at the end
            {
                cat "$WORK/${CASE_DIM}d_$device.toml"
                printf '[run]\nic_file = "%s"\noutput_directory = "%s/"\ntime_end = %s\noutput_dt = %s\n' \
                    "$ic" "$out" "$CASE_TIME_END" "$CASE_TIME_END"
                printf 'memory_limit_in_gb = 4\n\n[hydro]\nCFL_frac = 0.3\n'
            } > "$out/config.toml"
            if ! "$exe" "$out/config.toml" > "$out/run.log" 2>&1; then
                problem="the run at n = $n, see $out/run.log"
                details="$out/run.log"
                break
            fi
            runs="$runs{\"n\": $n, \"outdir\": \"$out\"},"
        done

        check_log="$WORK/$case_name/$device/check.log"
        if [ -z "$problem" ]; then
            manifest="$WORK/$case_name/$device/manifest.json"
            printf '{"case": "%s", "variant": "%s", "gamma": %s, "min_order": %s, "runs": [%s]}\n' \
                "$case_name" "$device" "$GAMMA" "$CASE_MIN_ORDER" "${runs%,}" > "$manifest"
            python3 "$case_folder/check.py" "$manifest" > "$check_log" 2>&1 || problem="the order"
            details="$check_log"
        fi

        # a failure keeps everything, to be looked at; the check shows the orders either way
        if [ -z "$problem" ]; then
            result ok "$case_name" "$device" "order at least $CASE_MIN_ORDER" "$details"
        else
            result FAIL "$case_name" "$device" "$problem" "$details"
            trap 'echo "kept in $WORK"' EXIT
        fi
    done
done

result_summary
