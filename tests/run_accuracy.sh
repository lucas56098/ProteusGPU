#!/usr/bin/env bash
# Runs every case of tests/accuracy/, on the CPU and on the GPU, and lets its check.py compare each run on its own
# against an analytic solution, a reference solution or an exact value, within a tolerance. Every build has a moving
# mesh and individual timesteps.
#
#   tests/run_accuracy.sh                  every case, on CPU and GPU
#   tests/run_accuracy.sh --cpu            only on the CPU; the default without a GPU
#   tests/run_accuracy.sh --only sod       one case
#   tests/run_accuracy.sh --keep           keeps the builds, initial conditions and snapshots, and says where
#   tests/run_accuracy.sh --switch enable_profiling   every build also with this option (key or key=value)
#
# A case is one file, NAME.py: a CASE dict with desc, dim, resolutions (usually one), time_end and ic, and maybe options
# and parameters; and a check function, which reads the list of runs, fails if one is off by more than its tolerance,
# and prints what a pass means as its last line (see tests/util/cases.py). tests/util/cases.sh runs them, as for
# tests/run_convergence.sh.
# Exits with 1 if a case fails. The results go through tests/util/lib.sh, which also records them for a CTRF report; the
# GPU left out, with --cpu or for want of one, is recorded
# as skipped.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$ROOT/tests/util/lib.sh"
. "$ROOT/tests/util/cases.sh"
run_cases accuracy "$@"
