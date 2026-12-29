"""
Driven turbulence box setup: uniform gas, at rest or in uniform motion (--bulk_velocity).

Driving acts to achieve a velocity dispersion target (set by --velocity) or a mach number target (set by --mach),
in which case the velocity dispersion is mach * c_s.

Can be run in internal code units (--units code, the default). In this case, pressure P = rho * c_s^2 / gamma,
where c_s is set by --sound_speed.

Alternatively, can be run with astrophysical units (--units astro), where the box is --box_kpc kpc. The code units
are set to that length, with velocity units 1 km/s. The mass units are 1 Msun * box_kpc^3, so that density is always
in [Msun / kpc^3]. The temperature in K is set with --temperature, and the velocity in km/s is set with --velocity.
In this case, the config turns on astro_physics with these [astro] units. Cooling can be (optionally) turned on with
--cooling, which reads a cooling table and sets a temperature floor with --T_floor.

The run lasts --turnover_times turnover times T = L / (k_driv V), with the driving wave number --k_driv in units of
2 pi / L (default 2, so T = L / (2 V)). The driven modes are those with --k_min <= |k| L / 2 pi <= --k_max
(default 1 and 3), and k_driv has to lie strictly between them.

  python create_turbulence.py --n 64 --mach 0.5 --sol_weight 0.5
  python create_turbulence.py --n 128 --gamma 1.01 --density 1000 --sound_speed 75.6 --velocity 37.8 \
      --sol_weight 1 --thermal_balance --auto_amplitude                     (Biba & Nelson iso0.5-sol)
  python create_turbulence.py --n 128 --units astro --density 1.8e4 --temperature 3.16e5 --velocity 43.77 \
      --sol_weight 0.324 --cooling --thermal_balance --auto_amplitude       (Biba & Nelson gthmM0.5)
  mpirun -np 4 python create_turbulence.py --n 128
"""

import numpy as np

from common import (
    CGS,
    GAS,
    build_arg_parser,
    resolve_filename,
    seed_positions_slice,
    write_config,
    write_ic,
)


def initial_pressure(args):
    """Pressure of the initial gas, in code units."""
    if args.units == "code":
        return args.density * args.sound_speed**2 / args.gamma
    # k T / (mu m_p) is P / rho, in (km/s)^2
    mean_particle_mass = GAS.MEAN_MOLECULAR_WEIGHT * CGS.PROTON_MASS
    p_over_rho = CGS.BOLTZMANN_CONSTANT * args.temperature / mean_particle_mass / CGS.KM_IN_CM**2
    return args.density * p_over_rho


def sound_speed(args):
    return np.sqrt(args.gamma * initial_pressure(args) / args.density)


def bulk_velocity(args):
    """The uniform velocity of the initial gas, one value per dimension (or one for all), in code units."""
    values = [float(v) for v in args.bulk_velocity.split(",")]
    if len(values) == 1:
        values = values * args.dimension
    if len(values) != args.dimension:
        raise ValueError(f"--bulk_velocity needs 1 or {args.dimension} components")
    return np.array(values)


def fill_turbulence(row_lo, n_local, args):
    """Compute (pos, vel, rho, energy) for global rows [row_lo, row_lo + n_local)."""
    pos = seed_positions_slice(
        row_lo,
        n_local,
        args.n**args.dimension,
        dimension=args.dimension,
        extent=args.extent,
        rng_seed=args.rng_seed,
        mesh_mode=args.mesh_mode,
        perturbation=args.perturbation,
    )
    rho = np.full(n_local, args.density, dtype=np.float64)
    vel = np.zeros((n_local, args.dimension), dtype=np.float64)
    vel[:] = bulk_velocity(args)
    kinetic = 0.5 * args.density * np.sum(vel**2, axis=1)
    energy = initial_pressure(args) / (args.gamma - 1.0) + kinetic
    return pos, vel, rho, energy


def turbulence_options(args):
    lines = ["turbulence = true"]
    if args.thermal_balance:
        lines.append("turbulence_thermal_balance = true")
    if args.auto_amplitude:
        lines.append("turbulence_auto_amplitude = true")
    if args.units == "astro":
        lines.append("astro_physics = true")
        if args.cooling:
            lines.append("cooling = true")
    return "\n".join(lines)


def turbulence_parameters(args, velocity):
    text = (
        "[turbulence]\n"
        f"velocity = {velocity:.8g}\n"
        f"alpha_corr = {args.alpha_corr:.6g}\n"
        f"sol_weight = {args.sol_weight:.6g}\n"
        f"k_min = {args.k_min:.6g}\n"
        f"k_max = {args.k_max:.6g}\n"
        f"k_driv = {args.k_driv:.6g}\n"
        f"random_seed = {args.random_seed}\n"
    )
    if args.units == "astro":
        length = args.box_kpc * CGS.KPC_IN_CM
        text += (
            "\n[astro]\n"
            f"UnitLength_in_cm = {length:.10e}\n"
            f"UnitMass_in_g = {CGS.SOLAR_MASS_IN_G * args.box_kpc**3:.10e}\n"
            f"UnitVelocity_in_cm_per_s = {CGS.KM_IN_CM:.10e}\n"
        )
        if args.cooling:
            text += f'cooling_table = "{args.cooling_table}"\nT_floor = {args.T_floor:.6g}\n'
    return text


if __name__ == "__main__":
    parser = build_arg_parser("turbulence", default_n=64, default_dim=3, config=True)
    parser.add_argument(
        "--units",
        choices=["code", "astro"],
        default="code",
        help="code units, or kpc, km/s and Msun with astro_physics",
    )
    parser.add_argument(
        "--density",
        type=float,
        default=1.0,
        help="of the initial gas, in code units (Msun / kpc^3 with astro units)",
    )
    parser.add_argument("--sound_speed", type=float, default=1.0, help="of the initial gas, code units only")
    parser.add_argument(
        "--bulk_velocity",
        type=str,
        default="0",
        help="the uniform velocity of the initial gas, comma-separated components, code units",
    )
    parser.add_argument("--temperature", type=float, default=10**5.5, help="of the initial gas in K, astro units only")
    parser.add_argument("--box_kpc", type=float, default=1.0, help="the side of the box in kpc, astro units only")
    parser.add_argument(
        "--velocity",
        type=float,
        default=None,
        help="the velocity dispersion the driving aims at (km/s with astro units); else mach c_s",
    )
    parser.add_argument("--mach", type=float, default=0.5, help="the velocity dispersion the driving aims at, in c_s")
    parser.add_argument("--sol_weight", type=float, default=0.5, help="1 solenoidal, 0 compressive")
    parser.add_argument("--alpha_corr", type=float, default=2.5, help="the amplitude coefficient")
    parser.add_argument("--k_min", type=float, default=1.0, help="the smallest driven wave number, in 2 pi / L")
    parser.add_argument("--k_max", type=float, default=3.0, help="the largest driven wave number, in 2 pi / L")
    parser.add_argument(
        "--k_driv",
        type=float,
        default=2.0,
        help="the driving wave number, in 2 pi / L, strictly between k_min and k_max",
    )
    parser.add_argument("--random_seed", type=int, default=42, help="of the driving sequence")
    parser.add_argument("--turnover_times", type=float, default=10.0, help="the run time, in turnover times")
    parser.add_argument("--snapshots", type=int, default=None, help="over the run (default 4 per turnover time)")
    parser.add_argument("--thermal_balance", action="store_true", help="turbulence_thermal_balance")
    parser.add_argument("--auto_amplitude", action="store_true", help="turbulence_auto_amplitude")
    parser.add_argument("--static_mesh", action="store_true", help="without the moving mesh")
    parser.add_argument("--cooling", action="store_true", help="radiative cooling, astro units only")
    parser.add_argument("--cooling_table", type=str, default="data/cooling_schure09.txt")
    parser.add_argument("--T_floor", type=float, default=1.0e4, help="the lowest temperature in K, with --cooling")
    args = parser.parse_args()
    if args.units == "code" and args.cooling:
        parser.error("--cooling needs --units astro")
    if not 0.0 < args.k_min < args.k_driv < args.k_max <= 32.0:
        parser.error("the wave numbers need 0 < k_min < k_driv < k_max <= 32")

    filename = resolve_filename(args, "turbulence")
    write_ic(
        filename=filename,
        n_global=args.n**args.dimension,
        dimension=args.dimension,
        fill_fn=fill_turbulence,
        args=args,
    )

    c_s = sound_speed(args)
    velocity = args.velocity if args.velocity is not None else args.mach * c_s
    turnover = 1.0 / (args.k_driv * velocity)
    if args.units == "astro":
        time_in_myr = args.box_kpc * CGS.KPC_IN_CM / CGS.KM_IN_CM / (1e6 * CGS.YEAR_IN_S)
        print(
            f"c_s = {c_s:.4g} km/s, V = {velocity:.4g} km/s (Mach {velocity / c_s:.3g}), "
            f"T = {turnover * time_in_myr:.4g} Myr"
        )
    else:
        print(f"c_s = {c_s:.4g}, V = {velocity:.4g} (Mach {velocity / c_s:.3g}), T = {turnover:.4g}")
    snapshots = args.snapshots if args.snapshots is not None else int(round(4 * args.turnover_times))
    write_config(
        args,
        filename,
        time_end=args.turnover_times * turnover,
        snapshots=snapshots,
        options=turbulence_options(args),
        parameters=turbulence_parameters(args, velocity),
        moving_mesh=not args.static_mesh,
    )
