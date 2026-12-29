"""Energy budget of driven turbulence: the total energy of the gas against the work and heat the driving counted.

3D at Mach 1 after two turnover times, with the thermal balance, so with shocks and with both the work of the kicks
and the heat of the balance. The fluxes conserve the total energy, and the driving is the only source, so at every
snapshot
    E(t) - E(0) = work + heat,
with work and heat the counts of the driving in the header. The check is of the counting, the kicks and the thermal
balance at once, through shocks and with individual timesteps, at any amplitude; it passes if the budget holds to
TOLERANCE of the energy given at every resolution. It holds as long as no cell nears zero pressure; there the hydro
floors the thermal energy.
"""

import glob
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "util"))
import cases  # noqa: E402

CASE = {
    "desc": "energy budget of the turbulence driving",
    "dim": 3,
    "resolutions": [16, 24],
    "time_end": 1.0,   # two turnover times, T = 1 / (k_driv V) = 0.5
    "ic": "ics/create_turbulence.py --dimension 3",
    "options": ["turbulence", "turbulence_thermal_balance"],
    "parameters": {"turbulence": {"velocity": 1.0, "alpha_corr": 3.5, "sol_weight": 0.5, "random_seed": 42}},
}

# the budget may miss by this share of the energy given: well above rounding, well below a missing kick
TOLERANCE = 1e-9


def totals(outdir):
    """time, total energy, work, heat, Mach number of each snapshot of the run, across ranks"""
    rows = {}
    for path in glob.glob(os.path.join(outdir, "snapshot_*.hdf5")):
        number = int(os.path.basename(path).split("_")[1].split(".")[0])
        with h5py.File(path, "r") as f:
            header = f["header"].attrs
            entry = rows.setdefault(number, {"E": 0.0, "Mv2": 0.0, "Mc2": 0.0})
            entry["time"] = float(header["time"])
            entry["work"] = float(header["turbulence_work"])
            entry["heat"] = float(header["turbulence_heat"])
            volume = f["mesh/volume"][...]
            rho = f["hydro/rho"][...]
            v2 = np.sum(f["hydro/vel"][...] ** 2, axis=1)
            entry["E"] += float(np.sum(f["hydro/energy"][...] * volume))
            entry["Mv2"] += float(np.sum(rho * volume * v2))
            entry["Mc2"] += float(np.sum(f["hydro/pressure"][...] * volume))
    return [rows[n] for n in sorted(rows)]


def check(manifest):
    gamma = manifest["gamma"]
    ok = True
    print(f"        {'n':>6}  {'t':>7}  {'Mach':>6}  {'work':>11}  {'heat':>11}  {'E - E0 - work - heat':>21}  share")
    for run in manifest["runs"]:
        snapshots = totals(run["outdir"])
        first = snapshots[0]
        for s in snapshots[1:]:
            given = s["work"] + s["heat"]
            missing = s["E"] - first["E"] - given
            scale = abs(s["work"]) + abs(s["heat"])
            share = abs(missing) / scale if scale > 0 else abs(missing)
            mach = np.sqrt(s["Mv2"] / (gamma * s["Mc2"]))
            below = share <= TOLERANCE
            ok = ok and below and s["work"] > 0.0
            print(f"        {run['n']:6d}  {s['time']:7.3f}  {mach:6.3f}  {s['work']:11.4e}  {s['heat']:11.4e}  "
                  f"{missing:21.4e}  {share:.1e}{'' if below else '   above ' + str(TOLERANCE)}")
    print(f"energy budget to {TOLERANCE:g}" if ok else f"energy budget off by more than {TOLERANCE:g}")
    return ok


if __name__ == "__main__":
    sys.exit(cases.main(CASE, check))
