"""Linear response to the turbulence driving: L1 of velocity and density against the exact solution.

A uniform gas at rest, driven so weakly that it stays linear. Each mode m of the field, Re(c_m exp(i k_m . x)),
constant over each OU step, drives per mode
    the part of the velocity across k:   dV/dt = c (it only adds up),
    the part along k and the density:    du/dt = -i |k| c_s^2 D + f,   dD/dt = -i |k| u,
a sound wave of frequency c_s |k| about the steady state D = f / (i |k| c_s^2), u = 0. The mass-weighted mean of the
field, taken off by the code, is zero to second order here. The steps of each pattern are integrated exactly, so the
error is that of the scheme alone.

With the gas in uniform motion u_0 (tests/convergence/turbulence_moving), the gas sees the field of each mode as
c exp(i phi t), phi = k . u_0, in its own frame: the part across k adds up
c (exp(i phi t_2) - exp(i phi t_1)) / (i phi), the part along k is the sound wave about the particular solution
u = -i f phi / (phi^2 - omega^2), D = i |k| f / (phi^2 - omega^2) (the steady state at phi = 0), and both are
exp(-i phi t) in the box.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "util"))
import cases  # noqa: E402
from driving import Driving  # noqa: E402

# must match the case: ics/create_turbulence.py at its default density and sound speed, and [turbulence]
RHO_0, C_S = 1.0, 1.0
VELOCITY, ALPHA_CORR, SOL_WEIGHT, SEED = 0.5, 1.0e-3, 0.5, 42


def linear_response(driving, time, bulk=None):
    """V [modes, dim] and D [modes] of v - u_0 = sum Re(V exp(i k . x)), rho / rho_0 - 1 = sum Re(D exp(i k . x))"""
    k = 2.0 * np.pi * driving.wave
    k_length = np.linalg.norm(k, axis=1)
    along = k / k_length[:, None]
    omega = C_S * k_length
    phi = k @ (np.zeros(driving.dim) if bulk is None else np.asarray(bulk, dtype=float))
    across = np.zeros((len(k), driving.dim), dtype=complex)
    u = np.zeros(len(k), dtype=complex)
    D = np.zeros(len(k), dtype=complex)
    while driving.time_of_step(driving.step + 1) < time:
        driving.advance()
        t_1 = driving.time_of_step(driving.step)
        t_2 = min(driving.time_of_step(driving.step + 1), time)
        c = driving.coefficients()
        f = np.sum(c * along, axis=1)
        moving = np.abs(phi) > 1e-12
        safe = np.where(moving, phi, 1.0)
        seen = np.where(moving, (np.exp(1j * phi * t_2) - np.exp(1j * phi * t_1)) / (1j * safe), t_2 - t_1)
        across += (c - f[:, None] * along) * seen[:, None]
        # the particular solution of the sound wave, per unit forcing, at a time
        u_unit = -1j * phi / (phi**2 - omega**2)
        D_unit = 1j * k_length / (phi**2 - omega**2)
        u_rest = u - f * u_unit * np.exp(1j * phi * t_1)
        D_rest = D - f * D_unit * np.exp(1j * phi * t_1)
        cos, sin = np.cos(omega * (t_2 - t_1)), np.sin(omega * (t_2 - t_1))
        u_rest, D_rest = u_rest * cos - 1j * C_S * D_rest * sin, D_rest * cos - 1j * (u_rest / C_S) * sin
        u = u_rest + f * u_unit * np.exp(1j * phi * t_2)
        D = D_rest + f * D_unit * np.exp(1j * phi * t_2)
    in_box = np.exp(-1j * phi * time)
    return (across + u[:, None] * along) * in_box[:, None], D * in_box


def main(bulk=None):
    """the check of the case, for gas at rest or in the uniform motion bulk"""
    manifest = cases.load_manifest()
    dim = int(manifest.get("dim", 2))
    gamma = manifest["gamma"]
    assert abs(np.sqrt(gamma * (RHO_0 * C_S**2 / gamma) / RHO_0) - C_S) < 1e-12

    velocity_errors, density_errors = {}, {}
    for run in manifest["runs"]:
        d = cases.load(run["outdir"])
        driving = Driving(dim, VELOCITY, ALPHA_CORR, SOL_WEIGHT, SEED)
        V, D = linear_response(driving, d["time"], bulk)
        phase = np.exp(1j * 2.0 * np.pi * d["pos"] @ driving.wave.T)  # cells, modes
        v_exact = np.real(phase @ V) + (0.0 if bulk is None else np.asarray(bulk, dtype=float))
        rho_exact = RHO_0 * (1.0 + np.real(phase @ D))
        scale_v = cases.l1(np.linalg.norm(np.real(phase @ V), axis=1), 0.0, d["volume"])
        scale_rho = cases.l1(rho_exact, RHO_0, d["volume"])
        velocity_errors[run["n"]] = cases.l1(
            np.linalg.norm(d["vel"] - v_exact, axis=1), 0.0, d["volume"]) / scale_v
        density_errors[run["n"]] = cases.l1(d["rho"], rho_exact, d["volume"]) / scale_rho

    ok = cases.report(velocity_errors, manifest["min_order"], "L1(v) / L1 of v")
    ok = cases.report(density_errors, manifest["min_order"], "L1(rho) / L1 of drho") and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
