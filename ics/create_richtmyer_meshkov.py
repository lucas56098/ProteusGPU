"""
Creates Richtmyer-Meshkov instability Initial Conditions (IC) HDF5 file.

A planar shock runs along +x from a light gas (rho = p = 1, at rest) into a heavy one, across an interface
with a sinusoidal perturbation. By default the shock has Mach number 1.21 and the Atwood number is 0.605, as in
the air / SF6 shock tube of Collins & Jacobs (2002). In contrast, both gases have the same adiabatic index here.

Along x, the periodic unit box holds
  0 to SHOCK_X          light gas behind the shock (Rankine-Hugoniot), moving along +x
  SHOCK_X to INTERFACE  light gas ahead of the shock, at rest
  INTERFACE to 1        heavy gas at rest, in pressure equilibrium with the light gas

Analytic expectation (Richtmyer 1960), while the perturbation is small:
  da/dt = k a+ A+ du
with the velocity jump du of the interface, and the amplitude a+ and Atwood number A+ just after the shock. The
growth is linear in time, not exponential.

Due to the periodic boundaries (instead of inflow/outflow), once the rarefaction reaches the interface the results
are no longer comparable to the expected growth rate, and the behavior becomes interesting for vis only.
--amplitude 0 gives the planar test: the interface should stay flat, up to the noise of the mesh.

Runs in either mode:
  python create_richtmyer_meshkov.py --n 512
  mpirun -np 4 python create_richtmyer_meshkov.py --n 1024
"""

import numpy as np

from common import (
    build_arg_parser,
    resolve_filename,
    seed_positions_slice,
    write_config,
    write_ic,
)

SHOCK_X = 0.55
INTERFACE_X = 0.6


def shocked_state(mach, gamma):
    """(rho, u, p) behind a shock of this Mach number running into gas at rest with rho = p = 1."""
    m2 = mach**2
    rho = (gamma + 1.0) * m2 / ((gamma - 1.0) * m2 + 2.0)
    p = 1.0 + 2.0 * gamma / (gamma + 1.0) * (m2 - 1.0)
    u = mach * np.sqrt(gamma) * (1.0 - 1.0 / rho)
    return rho, u, p


def shock_jump(p, rho0, p0, gamma):
    """Density behind a shock from (rho0, p0) to pressure p, and the velocity jump across it."""
    mu = (gamma - 1.0) / (gamma + 1.0)
    rho = rho0 * (p / p0 + mu) / (mu * p / p0 + 1.0)
    return rho, (p - p0) * np.sqrt(2.0 / ((gamma + 1.0) * rho0 * (p + mu * p0)))


def growth_prediction(args):
    """Interface velocity, growth rate da/dt, time the shock hits, and time the rarefaction arrives there."""
    gamma, rho_heavy = args.gamma, heavy_density(args)
    rho2, u2, p2 = shocked_state(args.mach, gamma)

    # planar shock on the interface: a transmitted and, for light to heavy, a reflected shock
    lo, hi = p2, 10.0 * p2
    for _ in range(100):
        p = 0.5 * (lo + hi)
        rho_l, du_l = shock_jump(p, rho2, p2, gamma)
        rho_r, du = shock_jump(p, rho_heavy, 1.0, gamma)
        if u2 - du_l > du:
            lo = p
        else:
            hi = p

    v_shock = args.mach * np.sqrt(gamma)
    t_hit = (INTERFACE_X - SHOCK_X) / v_shock
    k = 2.0 * np.pi * args.modes * np.sqrt(args.dimension - 1.0)
    a_post = args.amplitude / args.modes * (1.0 - du / v_shock)
    rate = k * a_post * (rho_r - rho_l) / (rho_r + rho_l) * du

    # the head of the rarefaction meets the reflected shock, then crosses the gas behind that to the interface
    v_head = u2 + np.sqrt(gamma * p2 / rho2)
    v_reflected = u2 - (p - p2) / (rho2 * du_l)
    t_meet = (INTERFACE_X - v_reflected * t_hit) / (v_head - v_reflected)
    gap = INTERFACE_X + du * (t_meet - t_hit) - v_head * t_meet
    t_end = t_meet + gap / np.sqrt(gamma * p / rho_l)
    return du, rate, t_hit, t_end


def heavy_density(args):
    return (1.0 + args.atwood) / (1.0 - args.atwood)


def fill_richtmyer_meshkov(row_lo, n_local, args):
    """Compute (pos, vel, rho, energy) for global rows [row_lo, row_lo + n_local)."""
    pos = seed_positions_slice(
        row_lo,
        n_local,
        args.n**args.dimension,
        dimension=args.dimension,
        extent=1.0,
        rng_seed=args.rng_seed,
        mesh_mode=args.mesh_mode,
        perturbation=args.perturbation,
    )
    x = pos[:, 0]

    interface = np.full(n_local, args.amplitude / args.modes)
    for d in range(1, args.dimension):
        interface *= np.cos(2.0 * np.pi * args.modes * pos[:, d])
    interface += INTERFACE_X

    # cells cut by the interface get the mean density, otherwise its staircase on the mesh seeds small modes
    heavy = np.clip((x - interface) * args.n + 0.5, 0.0, 1.0)
    # the heavy gas ends at the periodic edge
    rho = 1.0 + (heavy_density(args) - 1.0) * heavy
    pressure = np.ones(n_local, dtype=np.float64)
    vel = np.zeros((n_local, args.dimension), dtype=np.float64)

    shocked = x < SHOCK_X
    rho[shocked], vel[shocked, 0], pressure[shocked] = shocked_state(args.mach, args.gamma)

    energy = pressure / (args.gamma - 1.0) + 0.5 * rho * np.sum(vel**2, axis=1)
    return pos, vel, rho, energy


if __name__ == "__main__":
    parser = build_arg_parser(
        "richtmyer_meshkov",
        default_n=256,
        default_dim=2,
        default_mesh_mode="cartesian",
        default_gamma=1.4,
        fixed={"extent": 1.0},
        config=True,
    )
    parser.add_argument("--mach", type=float, default=1.21, help="Mach number of the shock")
    parser.add_argument(
        "--atwood", type=float, default=0.605, help="(rho_heavy - rho_light) / (rho_heavy + rho_light) before the shock"
    )
    parser.add_argument("--modes", type=int, default=4, help="wavelengths across the box")
    parser.add_argument(
        "--amplitude", type=float, default=0.05, help="amplitude of the interface in wavelengths, 0 for a flat one"
    )
    args = parser.parse_args()
    if args.mach <= 1.0:
        parser.error("--mach must be above 1")
    if not 0.0 < args.atwood < 1.0:
        parser.error("--atwood must be in (0, 1)")
    if args.modes < 1:
        parser.error("--modes must be at least 1")
    if not 0.0 <= args.amplitude / args.modes < INTERFACE_X - SHOCK_X:
        parser.error(
            "the shock must start ahead of the interface: --amplitude / --modes must be in "
            f"[0, {INTERFACE_X - SHOCK_X:.2g})"
        )

    filename = resolve_filename(args, "richtmyer_meshkov")
    write_ic(
        filename=filename,
        n_global=args.n**args.dimension,
        dimension=args.dimension,
        fill_fn=fill_richtmyer_meshkov,
        args=args,
    )

    # well beyond the arrival of the rarefaction, into the roll-up of the inverted perturbation
    write_config(args, filename, time_end=3.0, snapshots=60)

    du, rate, t_hit, t_end = growth_prediction(args)
    print(
        f"IC: interface velocity {du = :.4f}; linear growth rate da/dt = {rate:.4f}, "
        f"from t = {t_hit:.3f} (shock) to {t_end:.3f} (rarefaction)"
    )
