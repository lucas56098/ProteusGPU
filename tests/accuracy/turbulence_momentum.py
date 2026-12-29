"""Momentum of driven turbulence: the bulk velocity of the box against zero.

3D, compressive driving at about Mach 1, so with strong density contrasts, with individual timesteps and the thermal
balance. The field less its mass-weighted mean at the start of each pattern leaves the box a small momentum while the
density changes in the pattern; the boost at the end of every top step takes it off. The hydro conserves momentum,
so at every snapshot, the end of a top step, the bulk velocity sum(m v) / M has to be zero to rounding: the check
fails if it exceeds TOLERANCE of the velocity dispersion. Without the boost it is about 1e-3 to 1e-2.
"""

import glob
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "util"))
import cases  # noqa: E402

CASE = {
    "desc": "momentum of the turbulence driving",
    "dim": 3,
    "resolutions": [16],
    "time_end": 1.0,   # two turnover times, T = 1 / (k_driv V) = 0.5
    "ic": "ics/create_turbulence.py --dimension 3",
    "options": ["turbulence", "turbulence_thermal_balance"],
    "parameters": {"turbulence": {"velocity": 1.0, "alpha_corr": 12.0, "sol_weight": 0.0, "random_seed": 7}},
    "output_dt": 0.125,
}

# rounding: the boost is the bulk velocity of whole-number sums 34 bits below their largest value
TOLERANCE = 1e-9


def bulk_and_dispersion(outdir):
    """time, |bulk velocity| and velocity dispersion of each snapshot, across ranks"""
    rows = {}
    for path in glob.glob(os.path.join(outdir, "snapshot_*.hdf5")):
        number = int(os.path.basename(path).split("_")[1].split(".")[0])
        with h5py.File(path, "r") as f:
            entry = rows.setdefault(number, {"M": 0.0, "P": 0.0, "Mv2": 0.0})
            entry["time"] = float(f["header"].attrs["time"])
            m = f["hydro/rho"][...] * f["mesh/volume"][...]
            v = f["hydro/vel"][...]
            entry["M"] += float(np.sum(m))
            entry["P"] = entry["P"] + np.sum(m[:, None] * v, axis=0)
            entry["Mv2"] += float(np.sum(m * np.sum(v * v, axis=1)))
    result = []
    for n in sorted(rows):
        r = rows[n]
        bulk = r["P"] / r["M"]
        result.append((r["time"], float(np.linalg.norm(bulk)), np.sqrt(max(r["Mv2"] / r["M"] - bulk @ bulk, 0.0))))
    return result


def check(manifest):
    ok = True
    print(f"        {'n':>6}  {'t':>7}  {'v_rms':>9}  {'|bulk|':>10}  {'|bulk| / v_rms':>14}")
    for run in manifest["runs"]:
        for time, bulk, dispersion in bulk_and_dispersion(run["outdir"])[1:]:
            share = bulk / dispersion
            below = share <= TOLERANCE
            ok = ok and below
            print(f"        {run['n']:6d}  {time:7.3f}  {dispersion:9.4f}  {bulk:10.3e}  {share:14.3e}"
                  f"{'' if below else '   above'}")
    print(f"bulk velocity below {TOLERANCE:g} of v_rms" if ok else f"bulk velocity above {TOLERANCE:g} of v_rms")
    return ok


if __name__ == "__main__":
    sys.exit(cases.main(CASE, check))
