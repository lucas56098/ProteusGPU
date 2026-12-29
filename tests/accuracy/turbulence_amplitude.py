"""Auto amplitude of driven turbulence: the velocity dispersion of the gas against the V the driving aims at.

3D at Mach 1, the driving started at about a ninth of the field it needs (alpha_corr 1 where about 4.3 holds V), so
without the controller the velocity dispersion would stay near V / 3. The controller (TURBULENCE_AUTO_AMPLITUDE)
starts after one turnover time; it measures, per component, the volume-weighted mean square of the velocity about
the mass-weighted mean, and raises or lowers the amplitude of that component until sqrt(D) times its dispersion is V.

The check takes the same measure at the last snapshot, after six turnover times: the total dispersion
sqrt(sum over the components) has to be within TOLERANCE of V, each component within COMPONENT_TOLERANCE of V / sqrt(D),
and the amplitude of every component, which starts at 1 and has to make up for a field about nine times too weak, at
least SMALLEST_GROWTH.
"""

import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "util"))
import cases  # noqa: E402

CASE = {
    "desc": "auto amplitude of the turbulence driving",
    "dim": 3,
    "resolutions": [16],
    "time_end": 3.0,   # six turnover times, T = 1 / (k_driv V) = 0.5
    "ic": "ics/create_turbulence.py --dimension 3",
    "options": ["turbulence", "turbulence_thermal_balance", "turbulence_auto_amplitude"],
    "parameters": {"turbulence": {"velocity": 1.0, "alpha_corr": 1.0, "sol_weight": 0.5, "random_seed": 42}},
}

VELOCITY = CASE["parameters"]["turbulence"]["velocity"]
# a single snapshot of the stationary state scatters by about 10% about V; a stuck controller is off by about half
TOLERANCE = 0.2
COMPONENT_TOLERANCE = 0.3
SMALLEST_GROWTH = 2.0


def amplitudes(outdir, dimension):
    """the amplitude of each component, from the header of the last snapshot"""
    path = cases._snapshot_files(outdir)[0]
    with h5py.File(path, "r") as f:
        header = f["header"].attrs
        return np.array([float(header[f"turbulence_amplitude_{'xyz'[d]}"]) for d in range(dimension)])


def check(manifest):
    dimension = manifest["dim"]
    ok = True
    print(f"        {'n':>6}  {'t':>6}  {'dispersion / V':>14}  {'components * sqrt(D) / V':>26}  amplitudes")
    for run in manifest["runs"]:
        d = cases.load(run["outdir"])
        volume, mass, velocity = d["volume"], d["rho"] * d["volume"], d["vel"]
        bulk = (mass[:, None] * velocity).sum(axis=0) / mass.sum()
        components = np.sqrt((volume[:, None] * (velocity - bulk) ** 2).sum(axis=0) / volume.sum())
        total = np.sqrt(np.sum(components**2)) / VELOCITY
        scaled = components * np.sqrt(dimension) / VELOCITY
        growth = amplitudes(run["outdir"], dimension)
        good = (abs(total - 1.0) <= TOLERANCE and np.all(np.abs(scaled - 1.0) <= COMPONENT_TOLERANCE)
                and np.all(growth >= SMALLEST_GROWTH))
        ok = ok and good
        print(f"        {run['n']:6d}  {d['time']:6.3f}  {total:14.3f}  {' '.join(f'{c:7.3f}' for c in scaled):>26}  "
              f"{' '.join(f'{g:6.3f}' for g in growth)}{'' if good else '   FAIL'}")
    if ok:
        print(f"velocity dispersion within {TOLERANCE:g} of V")
    else:
        print("velocity dispersion or amplitudes outside their tolerances")
    return ok


if __name__ == "__main__":
    sys.exit(cases.main(CASE, check))
