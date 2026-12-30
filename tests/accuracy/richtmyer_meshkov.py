"""Richtmyer-Meshkov instability: velocity and early growth rate of a shocked interface against theory.

A shock runs into a denser gas across an interface with a small sinusoidal perturbation. It sets the interface moving
at the velocity du of the planar Riemann problem, which is exact, and the amplitude then grows at the constant rate
da/dt = k a+ A+ du (Richtmyer 1960), which holds to first order in the amplitude. Both are fitted to the snapshots
between FIT_START, when the shock has moved away from the interface, and the end, before the rarefaction arrives.
The check fails if one is off by more than its tolerance.
"""

import argparse
import glob
import os
import sys

import h5py
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tests", "util"))
sys.path.insert(0, os.path.join(ROOT, "ics"))
import cases                                             # noqa: E402
from create_richtmyer_meshkov import growth_prediction   # noqa: E402

SETUP = {"dimension": 2, "gamma": 5.0 / 3.0, "mach": 1.21, "atwood": 0.605, "modes": 4, "amplitude": 0.05}

CASE = {
    "desc": "growth rate of the Richtmyer-Meshkov instability",
    "dim": 2,
    "resolutions": [128],
    "time_end": 0.375,
    "ic": "ics/create_richtmyer_meshkov.py " + " ".join(f"--{k} {v!r}" for k, v in SETUP.items()),
    "output_dt": 0.025,
}

FIT_START = 0.15
X_RANGE = (0.4, 0.95)      # holds the interface, and neither the contact at the periodic edge nor the transmitted shock
RHO_LIGHT, RHO_HEAVY = 2.0, 4.0   # all the light gas is below the first, all the heavy gas above the second

# the largest relative errors at n = 128 that pass; those of the code are about 0.002 and 0.01 to 0.02, depending on
# the jitter of the mesh. At n = 64 the growth rate is 0.05 to 0.08 too low
TOLERANCE = {"du": 0.01, "da/dt": 0.05}


def interface(outdir):
    """time, mean position and amplitude of the interface in each snapshot, across ranks"""
    rows = {}
    for path in glob.glob(os.path.join(outdir, "snapshot_*.hdf5")):
        number = int(os.path.basename(path).split("_")[1].split(".")[0])
        with h5py.File(path, "r") as f:
            row = rows.setdefault(number, [float(f["header"].attrs["time"]), X_RANGE[1], 0.0])
            x, y = f["mesh/pos"][:, 0], f["mesh/pos"][:, 1]
            heavy = np.clip((f["hydro/rho"][...] - RHO_LIGHT) / (RHO_HEAVY - RHO_LIGHT), 0.0, 1.0)
            volume = heavy * f["mesh/volume"][...] * ((x > X_RANGE[0]) & (x < X_RANGE[1]))
        # heavy gas from x_i(y) = x_mean + a cos(k y) to the end of the range
        row[1] -= np.sum(volume)
        row[2] -= 2.0 * np.sum(volume * np.cos(2.0 * np.pi * SETUP["modes"] * y))
    return np.array([rows[n] for n in sorted(rows)])


def check(manifest):
    du, rate, _, t_rarefaction = growth_prediction(argparse.Namespace(**SETUP))
    if CASE["time_end"] > t_rarefaction:
        print(f"        the rarefaction arrives at t = {t_rarefaction:.3f}; lower time_end")
        return False

    ok = True
    print(f"        {'n':>6}  {'':>6}  {'measured':>9}  {'theory':>9}  {'error':>8}  {'tolerance':>9}")
    for run in manifest["runs"]:
        t, position, amplitude = interface(run["outdir"]).T
        fit = t > FIT_START - 1e-6
        for name, values, theory in (("du", position, du), ("da/dt", amplitude, rate)):
            measured = np.polyfit(t[fit], values[fit], 1)[0]
            error = measured / theory - 1.0
            below = abs(error) <= TOLERANCE[name]
            ok = ok and below
            print(f"        {run['n']:6d}  {name:>6}  {measured:9.5f}  {theory:9.5f}  {error:+8.4f}  "
                  f"{TOLERANCE[name]:9.4f}{'' if below else '   above'}")

    print("interface velocity and growth rate within tolerance" if ok
          else "interface velocity or growth rate above tolerance")
    return ok


if __name__ == "__main__":
    sys.exit(cases.main(CASE, check))
