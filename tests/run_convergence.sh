#!/usr/bin/env bash
# Runs every case of tests/convergence/ at its resolutions, on the CPU and on the GPU, and lets its check.py measure
# the order at which the error falls with the resolution. Every build has a moving mesh and individual timesteps.
#
#   tests/run_convergence.sh               every case, on CPU and GPU
#   tests/run_convergence.sh --cpu         only on the CPU; the default without a GPU
#   tests/run_convergence.sh --only sod    one case
#   tests/run_convergence.sh --keep        keeps the builds, initial conditions and snapshots, and says where
#   tests/run_convergence.sh --switch enable_profiling   every build also with this option (key or key=value)
#
# A case is a folder with case.sh, which sets CASE_DESC, CASE_DIM, CASE_RESOLUTIONS, CASE_TIME_END, CASE_IC and
# CASE_MIN_ORDER, and may set CASE_OPTIONS and CASE_PARAMETERS; and check.py, which reads the list of runs and fails if
# an order is below CASE_MIN_ORDER. tests/util/cases.sh runs them, as for tests/run_accuracy.sh.
# Exits with 1 if a case fails. The results go through tests/util/lib.sh, which also records them for a CTRF report; the
# GPU left out, with --cpu or for want of one, is recorded
# as skipped.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$ROOT/tests/util/lib.sh"
. "$ROOT/tests/util/cases.sh"
run_cases convergence "$@"
