# Shared by tests/run_convergence.sh and tests/run_accuracy.sh, which source it: builds, runs and checks the cases of
# one folder, on the CPU and on the GPU. Every build has a moving mesh and individual timesteps.
#
#   run_cases SUITE ARGS...      every case of tests/SUITE/; ARGS are those of the runner:
#     --cpu                      only on the CPU; the default on a machine without a GPU
#     --only NAME                one case
#     --keep                     keeps the builds, initial conditions and snapshots, and says where
#     --switch OPTION            every build also with this option (key or key=value)
#
# A case is a folder with case.sh and check.py, or one file NAME.py, whose CASE dict and check function stand for both
# (see tests/util/cases.py); the runner reads its case with NAME.py --case and checks with NAME.py MANIFEST. case.sh
# sets CASE_DESC, CASE_DIM, CASE_RESOLUTIONS, CASE_TIME_END and CASE_IC, and may set CASE_OPTIONS, more compile-time
# options for its builds (key or key=value), CASE_PARAMETERS, more sections of the config file of its runs, and
# CASE_OUTPUT_DT. Each run writes a snapshot at the start and every CASE_OUTPUT_DT, by default only at CASE_TIME_END.
# The check reads the manifest, the list of runs, and fails with exit code 1.
#
# convergence: folders; case.sh also sets CASE_MIN_ORDER, and check.py fails if the error falls slower than that order
#              from one resolution to the next. A pass reads "order at least CASE_MIN_ORDER".
# accuracy:    files; one resolution or more, each checked on its own against an analytic solution, a reference or an
#              exact value. A pass reads the last line the check prints.
#
# Exits with 1 if a case fails. The results go through tests/util/lib.sh, which also records them for a CTRF report; the
# GPU left out, with --cpu or for want of one, is recorded as skipped. A failure keeps the work folder.

# the adiabatic index of the builds: the default, without adiabatic_index
GAMMA=1.6666666666666667

# the name of the build for a dimension and a device, with the options of the case
build_name() {
    local tag
    tag="$(echo $CASE_OPTIONS | tr ' =.' '___')"
    echo "${1}d_$2${tag:+_$tag}"
}

# the executable for a dimension and a device, built once into its own folder from the config file
# $WORK/<build name>.toml, which holds its options; prints its path. The snapshots hold the mesh, as the checks
# weigh the error of every cell with its volume
executable() {
    local name
    name="$(build_name "$1" "$2")"
    if [ ! -x "$WORK/build_$name/Proteus" ]; then
        local options="dim=$1 use_openmp moving_mesh individual_timesteps output_debug $switches $CASE_OPTIONS"
        [ "$2" = gpu ] && options="$options cuda"
        # shellcheck disable=SC2086
        python3 "$ROOT/src/config/config_options.py" --tables $options > "$WORK/$name.toml" \
            2> "$WORK/build_$name.log" || return 1
        make -C "$ROOT" -s CONFIG="$WORK/$name.toml" BUILD_DIR="$WORK/build_$name" EXEC="$WORK/build_$name/Proteus" \
            < /dev/null >> "$WORK/build_$name.log" 2>&1 || return 1
    fi
    echo "$WORK/build_$name/Proteus"
}

run_cases() {
    local suite="$1"
    shift
    local cases="$ROOT/tests/$suite"
    result_suite "$suite"
    WORK="$(work_dir "$suite")" || return 1

    local cpu_only=0 only="" keep=0
    switches=""
    while [ $# -gt 0 ]; do
        case "$1" in
            --cpu) cpu_only=1 ;;
            --switch) switches="$switches ${2:-}"; shift ;;
            --only) only="${2:-}"; shift ;;
            --keep) keep=1 ;;
            *) echo "unknown option $1"; return 2 ;;
        esac
        shift
    done
    local no_gpu=""
    [ $cpu_only = 0 ] && ! has_gpu && no_gpu="no GPU on this machine"
    if [ $keep = 1 ]; then trap 'echo "kept in $WORK"' EXIT; else trap 'rm -rf "$WORK"' EXIT; fi

    local entry case_name check description device problem details runs build exe n ic out check_log manifest passes
    for entry in "$cases"/*; do
        if [ -f "$entry/case.sh" ]; then
            case_name="$(basename "$entry")"
            check="$entry/check.py"
        elif [ "${entry%.py}" != "$entry" ]; then
            case_name="$(basename "$entry" .py)"
            check="$entry"
        else
            continue
        fi
        [ -n "$only" ] && [ "$case_name" != "$only" ] && continue
        CASE_OPTIONS=""
        CASE_PARAMETERS=""
        CASE_MIN_ORDER=0
        CASE_OUTPUT_DT=""
        if [ "$check" = "$entry" ]; then
            if ! description="$(python3 "$entry" --case 2>&1)" || ! eval "$description"; then
                result FAIL "$case_name" cpu "the case of $entry does not read"
                trap 'echo "kept in $WORK"' EXIT
                continue
            fi
        else
            . "$entry/case.sh"
        fi
        echo "$case_name: $CASE_DESC"

        for device in cpu gpu; do
            if [ $cpu_only = 1 ] && [ $device = gpu ]; then
                result skip "$case_name" "$device" "left out with --cpu"
                continue
            fi
            if [ -n "$no_gpu" ] && [ $device = gpu ]; then
                result skip "$case_name" "$device" "$no_gpu"
                continue
            fi
            problem=""
            details=""
            runs=""
            build="$(build_name "$CASE_DIM" "$device")"
            if ! exe="$(executable "$CASE_DIM" "$device")"; then
                problem="the build, see $WORK/build_$build.log"
                details="$WORK/build_$build.log"
            fi

            for n in $CASE_RESOLUTIONS; do
                [ -n "$problem" ] && break
                ic="$WORK/$case_name/ic_$n.hdf5"
                out="$WORK/$case_name/$device/n$n"
                mkdir -p "$out"

                # the initial conditions once per resolution, for every device
                if [ ! -f "$ic" ] && ! python3 "$ROOT"/$CASE_IC --n "$n" --filename "$ic" --config /dev/null \
                    > "$out/ic.log" 2>&1; then
                    problem="the initial conditions at n = $n, see $out/ic.log"
                    details="$out/ic.log"
                    break
                fi

                # the config file of the run: the options of its build, then one snapshot at the start, one at the end
                {
                    cat "$WORK/$build.toml"
                    printf '[run]\nic_file = "%s"\noutput_directory = "%s/"\ntime_end = %s\noutput_dt = %s\n' \
                        "$ic" "$out" "$CASE_TIME_END" "${CASE_OUTPUT_DT:-$CASE_TIME_END}"
                    printf 'memory_limit_in_gb = 4\n\n[hydro]\nCFL_frac = 0.3\n'
                    [ -n "$CASE_PARAMETERS" ] && printf '\n%s\n' "$CASE_PARAMETERS"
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
                printf '{"case": "%s", "variant": "%s", "dim": %s, "gamma": %s, "min_order": %s, "runs": [%s]}\n' \
                    "$case_name" "$device" "$CASE_DIM" "$GAMMA" "$CASE_MIN_ORDER" "${runs%,}" > "$manifest"
                python3 "$check" "$manifest" > "$check_log" 2>&1 || problem="the check, see $check_log"
                details="$check_log"
            fi

            # a failure keeps everything, to be looked at; the check shows its measures either way
            if [ -z "$problem" ]; then
                if [ "$suite" = convergence ]; then
                    passes="order at least $CASE_MIN_ORDER"
                else
                    passes="$(tail -n 1 "$check_log" | sed 's/^ *//')"
                fi
                result ok "$case_name" "$device" "$passes" "$details"
            else
                result FAIL "$case_name" "$device" "$problem" "$details"
                trap 'echo "kept in $WORK"' EXIT
            fi
        done
    done

    result_summary
}
