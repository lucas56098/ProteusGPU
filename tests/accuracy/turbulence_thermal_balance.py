"""Thermal balance of driven turbulence with radiative cooling: the total thermal energy against the value it holds.

The cooling box of Biba & Nelson (2026), gthmM0.5 at 16^3: 1 kpc, 10^5.5 K, Mach 0.5, Schure et al. (2009) cooling
with a floor at 10^4 K, individual timesteps. The cooling takes off about the thermal energy in a cooling time, and
the shocks of the driving add to it, so the other sources change the thermal energy fast and unevenly. With
individual timesteps the balance heats over each top step at a rate from the change the other sources made in the top
step before, plus what was left at its end, so at the end of a top step the thermal energy is off its value only by
the change of that rate from one top step to the next. Each pattern ends a top step, so here the top steps alternate
long and short (1.7e-4 and 0.6e-4 of a pattern of 2.3e-4), the rate of the other sources differs between the two by
a few per cent once cold gas forms, and the thermal energy swings by about 2e-3 from one top step to the next, without
growing. The check fails if, at any snapshot (the end of a top step), it is off by more than TOLERANCE, or if the
balance gave no heat.
"""

import os
import sys

import h5py
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tests", "util"))
import cases  # noqa: E402

TURNOVER = 1.0 / (2.0 * 43.77)   # T = L / (k_driv V), in kpc / (km / s)

CASE = {
    "desc": "thermal balance of the turbulence driving, with cooling",
    "dim": 3,
    "resolutions": [16],
    "time_end": 3.0 * TURNOVER,
    "output_dt": TURNOVER / 4.0,
    "ic": "ics/create_turbulence.py --dimension 3 --units astro --density 1.8e4 --temperature 3.16e5",
    "options": ["astro_physics", "cooling", "turbulence", "turbulence_thermal_balance"],
    "parameters": {
        "turbulence": {"velocity": 43.77, "alpha_corr": 3.2, "sol_weight": 0.324, "random_seed": 42},
        "astro": {"UnitLength_in_cm": 3.0856775810e21, "UnitMass_in_g": 1.989e33, "UnitVelocity_in_cm_per_s": 1.0e5,
                  "cooling_table": os.path.join(ROOT, "data", "cooling_schure09.txt"), "T_floor": 1.0e4},
    },
}

# the 64^3 run of this box over 40 T stayed within 3.5e-3 at the ends of its top steps, 1.4e-4 on average
TOLERANCE = 1e-2


def thermal_energies(outdir, gamma):
    """time, total thermal energy, the value the balance holds, and its heat of each snapshot, across ranks"""
    rows = {}
    for name in os.listdir(outdir):
        if not (name.startswith("snapshot_") and name.endswith(".hdf5")):
            continue
        number = int(name.split("_")[1].split(".")[0])
        with h5py.File(os.path.join(outdir, name), "r") as f:
            header = f["header"].attrs
            entry = rows.setdefault(number, {"E": 0.0})
            entry["time"] = float(header["time"])
            entry["target"] = float(header["turbulence_thermal_energy"])
            entry["heat"] = float(header["turbulence_heat"])
            entry["E"] += float(np.sum(f["hydro/pressure"][...] * f["mesh/volume"][...])) / (gamma - 1.0)
    return [rows[n] for n in sorted(rows)]


def check(manifest):
    gamma = manifest["gamma"]
    ok = True
    print(f"        {'n':>6}  {'t / T':>6}  {'thermal energy':>14}  {'held at':>12}  {'off by':>9}  {'heat':>11}")
    for run in manifest["runs"]:
        snapshots = thermal_energies(run["outdir"], gamma)
        for s in snapshots:
            off = (s["E"] - s["target"]) / s["target"]
            below = abs(off) <= TOLERANCE
            ok = ok and below
            print(f"        {run['n']:6d}  {s['time'] / TURNOVER:6.2f}  {s['E']:14.6e}  {s['target']:12.6e}  {off:9.2e}"
                  f"  {s['heat']:11.4e}{'' if below else '   above'}")
        ok = ok and snapshots[-1]["heat"] > 0.0
    print(f"thermal energy within {TOLERANCE:g} of its value" if ok else
          f"thermal energy off its value by more than {TOLERANCE:g}, or no heat")
    return ok


if __name__ == "__main__":
    sys.exit(cases.main(CASE, check))
