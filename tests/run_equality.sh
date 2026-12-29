#!/usr/bin/env bash
# Runs every case of tests/equality/ in several ways that must give the same snapshots, bit for bit: on the CPU with
# one thread (the reference), with many threads, the same again, on the GPU with one and with many CPU threads, and
# with MPI on 1, 2, 4 and 7 ranks, on the CPU and on the GPU (the ranks share the GPU). The restarts go on from the
# snapshot halfway of the reference, on the CPU and with MPI on 3 ranks. Every build has a moving mesh and individual
# timesteps.
#
#   tests/run_equality.sh               every case
#   tests/run_equality.sh --cpu         without the GPU runs, for machines without a GPU
#   tests/run_equality.sh --no-mpi      without the MPI runs, for machines without MPI and parallel HDF5
#   tests/run_equality.sh --only sod2d  one case
#   tests/run_equality.sh --keep        keeps the builds, initial conditions and snapshots, and says where
#   tests/run_equality.sh --switch enable_profiling   every build also with this option (key or key=value)
#
# A case is a folder with case.sh, which sets CASE_DESC, CASE_DIM, CASE_N, CASE_TIME_END and CASE_IC, and may set
# CASE_OPTIONS, more compile-time options for its builds (key or key=value), and CASE_PARAMETERS, more sections of
# the config file of its runs. compare.py
# compares every dataset and attribute of every snapshot with those of the reference, the cells matched by their id.
# Exits with 1 if a run fails or differs. The results go through tests/util/lib.sh, which also records them for a CTRF
# report; the runs left out (--cpu, --no-mpi) are recorded as skipped.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CASES="$ROOT/tests/equality"
. "$ROOT/tests/util/lib.sh"
result_suite equality
WORK="$(work_dir equality)" || exit 1

cpu_only=0
with_mpi=1
only=""
keep=0
switches=""
while [ $# -gt 0 ]; do
    case "$1" in
        --cpu) cpu_only=1 ;;
        --no-mpi) with_mpi=0 ;;
        --switch) switches="$switches ${2:-}"; shift ;;
        --only) only="${2:-}"; shift ;;
        --keep) keep=1 ;;
        *) echo "unknown option $1"; exit 2 ;;
    esac
    shift
done
if [ $keep = 1 ]; then trap 'echo "kept in $WORK"' EXIT; else trap 'rm -rf "$WORK"' EXIT; fi

# the runs, as name:build:ranks:threads; the first one is the reference. A build is cpu or gpu, or mpi_cpu or mpi_gpu
# with USE_MPI, whose runs go through mpirun with 2 threads per rank; ranks 0 is a run without mpirun
threads=$(nproc)
[ "$threads" -gt 8 ] && threads=8
runs="cpu_t1:cpu:0:1 cpu_t$threads:cpu:0:$threads cpu_again:cpu:0:$threads restart_cpu:cpu:0:$threads"
runs="$runs gpu_t1:gpu:0:1 gpu_t$threads:gpu:0:$threads"
for n_ranks in 1 2 4 7; do
    runs="$runs mpi_cpu_$n_ranks:mpi_cpu:$n_ranks:2 mpi_gpu_$n_ranks:mpi_gpu:$n_ranks:2"
done
runs="$runs restart_mpi_cpu_3:mpi_cpu:3:2"

# why a run is left out, or nothing
left_out() {
    [ $cpu_only = 1 ] && [[ "$1" == *gpu ]] && echo "left out with --cpu" && return
    [ $with_mpi = 0 ] && [[ "$1" == mpi_* ]] && echo "left out with --no-mpi"
}

# the name of the build for a dimension and a build of the runs, with the options of the case
build_name() {
    local tag
    tag="$(echo $CASE_OPTIONS | tr ' =.' '___')"
    echo "${1}d_$2${tag:+_$tag}"
}

# the executable for a dimension and a build, made once into its own folder from the config file
# $WORK/<build name>.toml, which holds its options; prints its path. The snapshots hold the mesh, so that its volumes
# and faces are compared too
executable() {
    local name
    name="$(build_name "$1" "$2")"
    if [ ! -x "$WORK/build_$name/Proteus" ]; then
        local options="dim=$1 use_openmp moving_mesh individual_timesteps output_debug $switches $CASE_OPTIONS"
        [[ "$2" == *gpu ]] && options="$options cuda"
        [[ "$2" == mpi_* ]] && options="$options use_mpi"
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
    CASE_OPTIONS=""
    CASE_PARAMETERS=""
    . "$case_folder/case.sh"
    echo "$case_name: $CASE_DESC"

    ic="$WORK/$case_name/ic.hdf5"
    mkdir -p "$WORK/$case_name"
    if ! python3 "$ROOT"/$CASE_IC --n "$CASE_N" --filename "$ic" --config /dev/null > "$WORK/$case_name/ic.log" 2>&1; then
        result FAIL "$case_name" "initial conditions" "see $WORK/$case_name/ic.log" "$WORK/$case_name/ic.log"
        trap 'echo "kept in $WORK"' EXIT
        continue
    fi

    reference=""
    no_reference=0
    for run in $runs; do
        IFS=: read -r name build n_ranks n_threads <<< "$run"
        why="$(left_out "$build")"
        [ -z "$why" ] && [ $no_reference = 1 ] && why="the reference failed"
        if [ -n "$why" ]; then
            result skip "$case_name" "$name" "$why"
            continue
        fi
        out="$WORK/$case_name/$name"
        mkdir -p "$out"
        problem=""
        details=""
        result=""

        # three snapshots: at the start, halfway and at the end
        half_time=$(awk -v t="$CASE_TIME_END" 'BEGIN { printf "%.17g", t / 2 }')

        # a restart starts in a folder with the snapshots of the reference up to the one halfway, and goes on from it
        if [[ "$name" == restart_* ]]; then
            cp "$reference/snapshot_0.hdf5" "$reference/snapshot_1.hdf5" "$out/"
        fi

        launch=()
        # the ranks and their threads may be more than the cores (7 ranks of 2 threads on 4 cores): a rank or thread
        # that waits gives up its core instead of spinning on it, else the runs take 100x longer (e.g. on github runner)
        [ "$n_ranks" -gt 0 ] && launch=(env OMP_WAIT_POLICY=passive mpirun --oversubscribe --mca mpi_yield_when_idle 1
            -x OMP_NUM_THREADS -x OMP_WAIT_POLICY -np "$n_ranks")
        if ! exe="$(executable "$CASE_DIM" "$build")"; then
            problem="the build, see the build logs in $WORK"
            details="$WORK/build_$(build_name "$CASE_DIM" "$build").log"
        # the config file of the run: the options of its build, then its parameters
        elif ! {
            cat "$WORK/$(build_name "$CASE_DIM" "$build").toml"
            printf '[run]\nic_file = "%s"\noutput_directory = "%s/"\ntime_end = %s\noutput_dt = %s\n' \
                "$ic" "$out" "$CASE_TIME_END" "$half_time"
            printf 'memory_limit_in_gb = 1\n\n[hydro]\nCFL_frac = 0.3\n'
            [ -n "$CASE_PARAMETERS" ] && printf '\n%s\n' "$CASE_PARAMETERS"
            true
        } > "$out/config.toml"; then
            problem="the config file of the run"
        elif ! OMP_NUM_THREADS=$n_threads ${launch[@]+"${launch[@]}"} "$exe" "$out/config.toml" \
            > "$out/run.log" 2>&1; then
            problem="the run, see $out/run.log"
            details="$out/run.log"
        elif [ -z "$reference" ]; then
            reference="$out"
            result="the reference"
        elif ! result="$(python3 "$CASES/compare.py" "$reference" "$out" 2>&1)"; then
            problem="$result"
        fi

        # a failure keeps everything, to be looked at
        if [ -z "$problem" ]; then
            result ok "$case_name" "$name" "$result"
        else
            result FAIL "$case_name" "$name" "$problem" "$details"
            trap 'echo "kept in $WORK"' EXIT
            [ -z "$reference" ] && no_reference=1
        fi
    done
done

result_summary
