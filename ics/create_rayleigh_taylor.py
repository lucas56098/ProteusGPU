"""
Creates Rayleigh-Taylor instability Initial Conditions (IC) HDF5 file.

A heavy fluid (rho = 2) lies on a light one (rho = 1) at y = 1/2, in a constant gravitational
field aligned along -y. One mode of the instability is excited, and repeats `modes` times across the box.

The gravity comes from gravity_static, but since our box is the periodic unit square, we need to
handle the periodicity. We make the field uniform in the core, and then turn it around in a buffer
towards the periodic edge, so that the center is in hydrostatic equilibrium and the interface of the
two fluids (occurs at y=0=1) is stable. In the core the densities are uniform, while each buffer layer is isentropic.

Analytic expectations (code units, defaults):
  linear growth rate  sigma = sqrt(A k g) = 0.971, A = 1/3, k = 2 pi modes
  bubble / spike terminal speeds (Goncharov 2002, 2D) ~ 0.036 / 0.052, the same in both units
  --w0 0 gives the hydrostatic test: the gas should stay at rest.

Needs the options gravity_static and gravity_static_axis, and adiabatic_index = --gamma (default 1.4); all of
these are in the config file it writes (--config).

Runs in either mode:
  python create_rayleigh_taylor.py
  mpirun -np 4 python create_rayleight_taylor.py --n 576
"""

import numpy as np

from common import (
    build_arg_parser,
    resolve_filename,
    seed_positions_slice,
    write_config,
    write_ic,
)


def acceleration_integral(h, g, core):
    """Integral of the gravity_static_axis profile along y from 0 to h, for the signed field g."""
    EXTRA_PULL_AT_THE_EDGE = 1.0  # must match src/gravity_static/gravity_static.h
    SHARE_OF_THE_TURN = 0.5

    d = np.abs(h)
    if core >= 0.5:
        return g * h
    E, P = EXTRA_PULL_AT_THE_EDGE, SHARE_OF_THE_TURN
    width = 0.5 - core
    turn = (2.0 / P) * (P * (1.0 + 0.5 * E) + (1.0 - P) * (1.0 + E) + core / width)
    s = np.clip((d - core) / width, 0.0, 1.0)
    u = np.minimum(s / P, 1.0)
    smooth_integral = (
        2.5 * u**4 - 3.0 * u**5 + u**6
    )  # of u^3 (10 - 15 u + 6 u^2), 1/2 at u = 1
    bump_integral = (
        5.0 * u**3 - 7.5 * u**4 + 3.0 * u**5
    )  # of 15 u^2 (1 - u)^2, 1/2 at u = 1
    # in s, over the turn (d s = P d u), then the plateau at 1 + E
    over_turn = P * (u + E * smooth_integral - turn * bump_integral)
    over_plateau = (1.0 + E) * np.maximum(s - P, 0.0)
    inside = g * np.minimum(d, core)
    buffer = np.where(d > core, g * width * (over_turn + over_plateau), 0.0)
    return np.sign(h) * (inside + buffer)


def layer_state(h, rho0, side, args, buffer_density_factor=1.0):
    """Pressure and density of one layer at h (wrapped into [-1/2, 1/2)).

    side = +1 for the heavy layer (h > 0), -1 for the light one. Within the core the density is
    rho0, as in Arepo. In the buffer it is isentropic, i.e. neutrally stable (at uniform density
    the strong reversed field there would be convectively unstable), starting from
    rho0 * buffer_density_factor at the edge of the core.
    """
    g, core, gamma = -args.g, args.core, args.gamma
    h_core = side * core
    in_core = (np.sign(h) == side) & (np.abs(h) <= core)
    p_core = args.p0 + rho0 * acceleration_integral(h, g, core)
    p_edge = args.p0 + rho0 * acceleration_integral(np.asarray(h_core), g, core)
    K = p_edge / (rho0 * buffer_density_factor) ** gamma
    q = p_edge ** ((gamma - 1) / gamma) + (gamma - 1) / gamma * K ** (-1 / gamma) * (
        acceleration_integral(h, g, core)
        - acceleration_integral(np.asarray(h_core), g, core)
    )
    p_buffer = q ** (gamma / (gamma - 1))
    p = np.where(in_core, p_core, p_buffer)
    rho = np.where(in_core, rho0, (p_buffer / K) ** (1 / gamma))
    return p, rho


def heavy_buffer_factor(args):
    """Density of the heavy layer's buffer relative to its core, so that both layers meet the periodic edge at the
    same pressure.

    With isentropic buffers of the core densities the heavy layer ends ~1e-4 P higher. A slightly lighter buffer
    above the heavy core removes that; lighter above heavier, in a field along -y, is a stable step.
    """
    if args.core >= 0.5:
        return 1.0
    edge = np.asarray(0.5 - 1e-15)
    p_light = layer_state(np.asarray(-0.5), args.rho_light, -1, args)[0]

    def mismatch(factor):
        return float(layer_state(edge, args.rho_heavy, +1, args, factor)[0] - p_light)

    lo, hi = 0.5, 1.0
    if mismatch(hi) < 0:
        raise ValueError(
            "the heavy buffer would have to be denser than its core: an unstable step"
        )
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mismatch(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def fill_rayleigh_taylor(row_lo, n_local, args):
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
    h = pos[:, 1] - 0.5

    # heavy above the centre, light below; they meet again at the periodic edge, on a cell face
    h = np.where(h >= 0.5, h - 1.0, h)
    heavy = h > 0.0
    p_heavy, rho_heavy = layer_state(
        h, args.rho_heavy, +1, args, heavy_buffer_factor(args)
    )
    p_light, rho_light = layer_state(h, args.rho_light, -1, args)
    rho = np.where(heavy, rho_heavy, rho_light)
    pressure = np.where(heavy, p_heavy, p_light)

    vel = np.zeros((n_local, args.dimension), dtype=np.float64)
    # perturbation, [1 - cos(4 pi x_A)] [1 - cos(4 pi y_A / 3)], with x_A = x / s and y_A = 0.75 + h / s
    scale = 2.0 / args.modes
    vel[:, 1] = (
        args.w0
        * (1.0 - np.cos(4.0 * np.pi * x / scale))
        * (1.0 + np.cos(4.0 * np.pi * h / (3.0 * scale)))
    )

    energy = pressure / (args.gamma - 1.0) + 0.5 * rho * np.sum(vel**2, axis=1)
    return pos, vel, rho, energy


if __name__ == "__main__":
    parser = build_arg_parser(
        "rayleigh_taylor",
        default_n=144,
        default_dim=2,
        default_mesh_mode="cartesian",
        default_perturbation=0.0,
        default_gamma=1.4,
        fixed={"extent": 1.0},
        config=True,
    )
    parser.add_argument(
        "--modes",
        type=int,
        default=3,
        help="wavelengths across the box; lengths and times are 2 / modes those of single-wave case",
    )
    parser.add_argument(
        "--g",
        type=float,
        default=None,
        help="magnitude of the field, along -y (default: 0.1 re-scaled, 0.05 modes)",
    )
    parser.add_argument(
        "--core",
        type=float,
        default=0.35,
        help="half width of the uniform part of the field ([gravity_static] core)",
    )
    parser.add_argument(
        "--w0",
        type=float,
        default=0.0025,
        help="amplitude of the perturbation, 0 for none",
    )
    parser.add_argument("--rho_heavy", type=float, default=2.0)
    parser.add_argument("--rho_light", type=float, default=1.0)
    parser.add_argument(
        "--p0", type=float, default=2.5, help="pressure at the interface"
    )
    args = parser.parse_args()
    if not 0.0 < args.core <= 0.5:
        parser.error("--core must be in (0, 0.5]")
    if args.modes < 1:
        parser.error("--modes must be at least 1")
    if args.g is None:
        args.g = 0.1 / (2.0 / args.modes)

    filename = resolve_filename(args, "rayleigh_taylor")
    write_ic(
        filename=filename,
        n_global=args.n**args.dimension,
        dimension=args.dimension,
        fill_fn=fill_rayleigh_taylor,
        args=args,
    )

    sigma = np.sqrt(
        (args.rho_heavy - args.rho_light)
        / (args.rho_heavy + args.rho_light)
        * 2
        * np.pi
        * args.modes
        * args.g
    )
    # ten linear growth times: the perturbation grows into the non-linear phase of bubbles and spikes
    accel = ", ".join(["0", f"{-args.g:g}"] + ["0"] * (args.dimension - 2))
    write_config(
        args,
        filename,
        time_end=round(10.0 / sigma, 1),
        snapshots=20,
        options="gravity_static = true\ngravity_static_axis = true",
        parameters=f"[gravity_static]\nacceleration = [{accel}]\ncore = {args.core:g}",
    )
    print(
        f"IC: t_code = {2.0 / args.modes:g} t_single_wave; linear growth rate {sigma = :.4f}"
    )
