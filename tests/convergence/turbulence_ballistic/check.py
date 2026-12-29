"""Ballistic response to strong turbulence driving: L1 of velocity and density against the paths of the cold gas.

Without pressure, each element of the gas starting at x_0 follows
    x'' = a(x, t) - <a>(t),   x(0) = x_0,   x'(0) = 0,
with a the field of the pattern of t (tests/convergence/turbulence/driving.py) and <a> its mean over the gas, here
the mean over a lattice of elements of equal mass, the cells at the start. The paths are integrated with RK4 in steps
much shorter than the patterns, which start exactly on a step. The path through a cell at x is found by the fixed
point x_0 <- x - (X(x_0) - x_0); its velocity is the exact velocity there, and rho_0 / det(dX / dx_0) the exact
density, the Jacobian by central differences.

The velocity converges at about second order. The density converges at about first order: its error falls with the
length of the steps, not with the cells (at n = 64: 2.8e-2 at CFL_frac 0.3, 1.4e-2 at 0.15, 7.2e-3 at 0.075, and a
CFL-independent 4.2e-3 with global timesteps): with individual timesteps, in this cold and strongly driven gas, the
density is first order in time. The check holds both orders at least where they are, VELOCITY_ORDER and DENSITY_ORDER.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "util"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "turbulence"))
import cases  # noqa: E402
from driving import Driving  # noqa: E402

# must match the case
RHO_0 = 1.0
VELOCITY, ALPHA_CORR, SOL_WEIGHT, SEED, STEPS_PER_TURNOVER = 1.0, 2.0, 0.5, 42, 5
SUBSTEPS = 100   # RK4 steps per pattern
VELOCITY_ORDER, DENSITY_ORDER = 1.4, 0.6


def patterns(dim, time):
    """the driving of each pattern up to time, with its start and end"""
    driving = Driving(dim, VELOCITY, ALPHA_CORR, SOL_WEIGHT, SEED, steps_per_turnover=STEPS_PER_TURNOVER)
    result = []
    while driving.time_of_step(driving.step) < time:
        start = driving.time_of_step(driving.step)
        end = min(driving.time_of_step(driving.step + 1), time)
        result.append((start, end, driving.ou.copy()))
        driving.advance()
    return driving, result


def mean_history(driving, pattern_list, lattice):
    """<a>(t) at every RK4 stage, from the paths of the lattice: {(pattern, substep, stage): mean}"""
    means = {}
    x, v = lattice.copy(), np.zeros_like(lattice)
    for p, (start, end, ou) in enumerate(pattern_list):
        driving.ou = ou
        h = (end - start) / SUBSTEPS
        for s in range(SUBSTEPS):
            def accel(at, stage):
                a = driving.field(at % 1.0)
                mean = a.mean(axis=0)
                means[(p, s, stage)] = mean
                return a - mean
            x, v = rk4(x, v, h, accel)
    return means


def rk4(x, v, h, accel):
    a1 = accel(x, 0)
    a2 = accel(x + 0.5 * h * v, 1)
    a3 = accel(x + 0.5 * h * v + 0.25 * h * h * a1, 2)
    a4 = accel(x + h * v + 0.5 * h * h * a2, 3)
    x_new = x + h * v + h * h / 6.0 * (a1 + a2 + a3)
    v_new = v + h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
    return x_new, v_new


def paths(driving, pattern_list, means, start_positions):
    """X(x_0, t) and V(x_0, t) at the end, with the mean of the lattice"""
    x, v = start_positions.copy(), np.zeros_like(start_positions)
    for p, (start, end, ou) in enumerate(pattern_list):
        driving.ou = ou
        h = (end - start) / SUBSTEPS
        for s in range(SUBSTEPS):
            x, v = rk4(x, v, h, lambda at, stage: driving.field(at % 1.0) - means[(p, s, stage)])
    return x, v


def main():
    manifest = cases.load_manifest()
    dim = int(manifest.get("dim", 2))
    velocity_errors, density_errors = {}, {}
    for run in manifest["runs"]:
        d = cases.load(run["outdir"])
        n = run["n"]
        driving, pattern_list = patterns(dim, d["time"])
        grid = (np.arange(n) + 0.5) / n
        lattice = np.array(np.meshgrid(*[grid] * dim, indexing="ij")).reshape(dim, -1).T
        means = mean_history(driving, pattern_list, lattice)

        cell = d["pos"]
        origin = cell.copy()
        for _ in range(8):
            x, _ = paths(driving, pattern_list, means, origin)
            shift = (x - origin + 0.5) % 1.0 - 0.5
            origin = (cell - shift) % 1.0
        x, v_exact = paths(driving, pattern_list, means, origin)
        missed = np.abs((x - cell + 0.5) % 1.0 - 0.5).max()
        h = 1e-5
        jacobian = np.zeros((len(cell), dim, dim))
        for j in range(dim):
            step = np.zeros(dim)
            step[j] = h
            ahead, _ = paths(driving, pattern_list, means, origin + step)
            behind, _ = paths(driving, pattern_list, means, origin - step)
            jacobian[:, :, j] = (ahead - behind) / (2.0 * h)
        rho_exact = RHO_0 / np.linalg.det(jacobian)

        scale_v = cases.l1(np.linalg.norm(v_exact, axis=1), 0.0, d["volume"])
        scale_rho = cases.l1(rho_exact, RHO_0, d["volume"])
        velocity_errors[n] = cases.l1(np.linalg.norm(d["vel"] - v_exact, axis=1), 0.0, d["volume"]) / scale_v
        density_errors[n] = cases.l1(d["rho"], rho_exact, d["volume"]) / scale_rho
        print(f"        n = {n}: paths through the cells to {missed:.1e}, |v| up to {np.abs(v_exact).max():.3f}, "
              f"rho from {rho_exact.min():.3f} to {rho_exact.max():.3f}")

    ok = cases.report(velocity_errors, VELOCITY_ORDER, "L1(v) / L1 of v")
    ok = cases.report(density_errors, DENSITY_ORDER, "L1(rho) / L1 of drho") and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
