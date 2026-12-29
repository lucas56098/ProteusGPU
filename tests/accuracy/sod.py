"""Sod shock tube at one resolution: L1 of density and velocity against the exact Riemann solution.

A rarefaction, a contact and a shock from a single jump at X0. The box is periodic, so the jump at the edge runs a fan
of its own in from each side; the check leaves out the cells it could have reached, and compares the rest with the
exact solution of the jump at X0. It fails if an L1 error exceeds its tolerance. The tolerances sit about a quarter
above the errors the code makes, so a limiter that smears the shock or the contact more, or a wrong wave speed, fails
here even where the order of tests/convergence/sod still passes.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "util"))
import cases     # noqa: E402
import riemann   # noqa: E402

CASE = {
    "desc": "Sod shock tube against the exact solution",
    "dim": 2,
    "resolutions": [64],
    "time_end": 0.1,   # short enough that the two fans stay clear of the box centre
    "ic": "ics/create_sod.py --dimension 2 --perturbation 0",
}

# must match ics/create_sod.py: (density, velocity, pressure) left and right of the jump at X0
LEFT, RIGHT, X0 = (1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.5
SAFETY = 1.05   # widen the excluded edges slightly

# the largest L1 errors at n = 64 that pass, about a quarter above those of the code (9.6e-3 and 2.0e-2)
TOLERANCE = {"rho": 0.012, "u": 0.025}


def check(manifest):
    g = manifest["gamma"]
    speed = riemann.max_wave_speed(LEFT, RIGHT, g)

    ok = True
    print(f"        {'n':>6}  {'L1(rho)':>11}  {'tolerance':>11}  {'L1(u)':>11}  {'tolerance':>11}")
    for run in manifest["runs"]:
        d = cases.load(run["outdir"])
        x, t = d["pos"][:, 0], d["time"]

        pad = SAFETY * speed * t
        clean = (x > pad) & (x < 1.0 - pad)
        if clean.mean() < 0.4:
            print(f"        only {clean.mean() * 100:.0f}% of the box is clear of the edge fans at t={t:.3f}; "
                  f"lower time_end")
            return False

        rho, u, _ = riemann.sample((x[clean] - X0) / t, LEFT, RIGHT, g)
        volume = d["volume"][clean]
        errors = {"rho": cases.l1(d["rho"][clean], rho, volume), "u": cases.l1(d["vel"][clean, 0], u, volume)}
        below = all(errors[k] <= TOLERANCE[k] for k in errors)
        ok = ok and below
        print(f"        {run['n']:6d}  {errors['rho']:11.4e}  {TOLERANCE['rho']:11.4e}  {errors['u']:11.4e}  "
              f"{TOLERANCE['u']:11.4e}{'' if below else '   above'}")

    print("L1 of density and velocity within tolerance" if ok else "L1 of density or velocity above tolerance")
    return ok


if __name__ == "__main__":
    sys.exit(cases.main(CASE, check))
