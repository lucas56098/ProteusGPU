"""
Common helper utilities for IC generation.

The framework supports two modes:

  - Serial (default): one Python process writes the whole IC file.
  - Parallel: under `mpirun -np N python create_X.py ...`, each rank generates
    its own slice of [row_lo, row_lo + n_local) particles and writes its slice
    via parallel HDF5. The Python script is the same — `write_ic()` auto-detects
    MPI at runtime and dispatches.

Every IC script defines a fill function over a row range and hands it to
`write_ic()`, so both modes produce the same file.
"""

import argparse
import os
import re
import sys
from pathlib import Path

import h5py
import numpy as np


class CGS:
    """Physical constants and unit conversions in cgs, the names and values of src/astro/units.h."""

    SOLAR_MASS_IN_G = 1.989e33
    KPC_IN_CM = 3.085677581e21
    MPC_IN_CM = 3.085677581e24
    KM_IN_CM = 1.0e5
    YEAR_IN_S = 3.15576e7
    KEV_IN_ERG = 1.602176634e-9
    BOLTZMANN_CONSTANT = 1.380649e-16
    PROTON_MASS = 1.67262192e-24
    SPEED_OF_LIGHT_IN_CM_PER_S = 2.99792458e10
    GRAVITATIONAL_CONSTANT = 6.67430e-8


class GAS:
    """The fully ionised primordial gas of the code, masses in proton masses, as in src/astro/units.h."""

    HYDROGEN_MASS_FRACTION = 0.76
    MEAN_MOLECULAR_WEIGHT = 0.6
    MASS_PER_ELECTRON = 2.0 / (1.0 + HYDROGEN_MASS_FRACTION)


_ALL_MESH_MODES = ("random", "cartesian", "stretched", "polar_ring")
_SHARED_FLAGS = ("filename", "n", "dimension", "mesh_mode", "perturbation",
                 "rng_seed", "extent", "gamma")


# ============================================================
# CLI helpers
# ============================================================

def build_arg_parser(
    name,
    *,
    description=None,
    default_n=64,
    default_dim=3,
    default_mesh_mode="cartesian",
    default_perturbation=0.05,
    default_rng_seed=424242,
    default_extent=1.0,
    default_gamma=5.0 / 3.0,
    fixed=None,
    config=False,
):
    """Return an ArgumentParser with the shared IC-creation flags.

    `fixed` names shared flags this IC cannot vary, e.g. fixed={"dimension": 2}. They are
    not offered on the command line, but their values still land on the parsed namespace.
    With `config`, the IC also writes its config file (see write_config): --config names it,
    and --build turns on machine options of its [build] table.
    """
    fixed = dict(fixed or {})
    unknown = sorted(set(fixed) - set(_SHARED_FLAGS))
    if unknown:
        raise ValueError(f"build_arg_parser: unknown fixed flag(s) {unknown}")

    parser = argparse.ArgumentParser(description=description or f"Create {name} IC.")

    def add(flag, **kwargs):
        if flag not in fixed:
            parser.add_argument(f"--{flag}", **kwargs)

    add("filename", type=str, default=None,
        help=f"output hdf5 path (default: IC_{name}_<D>D_N<n>.hdf5)")
    add("n", type=int, default=default_n,
        help="cells per dimension (total seeds = n^dimension)")
    add("dimension", type=int, default=default_dim, choices=[2, 3])
    add("mesh_mode", type=str, default=default_mesh_mode, choices=list(_ALL_MESH_MODES))
    add("perturbation", type=float, default=default_perturbation,
        help="cartesian-grid jitter as fraction of cell size; for stretched, the stretch p < 1")
    add("rng_seed", type=int, default=default_rng_seed)
    add("extent", type=float, default=default_extent)
    add("gamma", type=float, default=default_gamma)

    if config:
        parser.add_argument("--config", type=str, default=f"config_{name}.toml",
                            help="the config filename for the ICs/setup "
                                 "(default: %(default)s)")
        parser.add_argument("--build", nargs="*", default=[], choices=build_options(),
                            metavar="OPTION",
                            help="machine options to turn on in [build] of the config file, e.g. "
                                 "--build cuda use_mpi; one of: %(choices)s")

    parser.set_defaults(**fixed)
    return parser


def resolve_filename(args, name):
    """Pick args.filename if given, otherwise IC_<name>_<D>D_N<n>.hdf5."""
    if args.filename:
        return args.filename
    return f"IC_{name}_{args.dimension}D_N{args.n}.hdf5"


# ============================================================
# config file
# ============================================================

_TEMPLATE = Path(__file__).resolve().parent.parent / "config_template.toml"
_ENTRY = re.compile(r"^(#?)([A-Za-z0-9_]+) = ")


def _template_build_lines():
    """The lines of the [build] table of config_template.toml, up to the next banner or table."""
    lines = _TEMPLATE.read_text().splitlines()
    block = []
    for line in lines[lines.index("[build]") + 1:]:
        if line.startswith("[") or line.startswith("#####"):
            break
        block.append(line)
    while block and not block[-1].strip():
        block.pop()
    return block


def build_options():
    """The machine options of config_template.toml: the keys of its [build] table."""
    return [m.group(2) for m in map(_ENTRY.match, _template_build_lines()) if m]


def build_section(enabled):
    """The [build] table of config_template.toml, with the options in `enabled` on and the rest commented out."""
    out = ["[build]"]
    for line in _template_build_lines():
        m = _ENTRY.match(line)
        if m and m.group(1) and m.group(2) in enabled:
            line = line[1:].replace(" #", "  #", 1)  # on, the comment stays in its column
        elif m and not m.group(1) and m.group(2) not in enabled:
            line = "#" + line.replace("  #", " #", 1)  # off
        out.append(line)
    return "\n".join(out) + "\n"


def write_config(args, ic_file, time_end, snapshots=10, options="", parameters="",
                 memory_limit_in_gb=8, moving_mesh=True):
    """Write args.config, the config file of the IC, on the first rank only.

    It holds a header, [build] with args.build on, then
      [options]  dim, moving_mesh (unless not), adiabatic_index unless args.gamma is 5/3, and `options` (lines)
      [run]      ic_file, and time_end with output_dt = time_end / snapshots
      [hydro]    CFL_frac
    and `parameters`, more sections the IC needs. time_end is for the default box and setup.
    """
    if mpi_runtime()[1] != 0:
        return
    lines = [f"dim = {args.dimension}"] + (["moving_mesh = true"] if moving_mesh else [])
    if args.gamma != 5.0 / 3.0:  # the default of the code; another index must match the build
        lines.append(f"adiabatic_index = {args.gamma!r}")
    lines += [line for line in options.strip().splitlines()]
    body = ("[options]\n" + "\n".join(lines) + "\n\n"
            "[run]\n"
            f'ic_file = "{ic_file}"\n'
            'output_directory = "./output/"\n'
            f"time_end = {time_end:.6g}\n"
            f"output_dt = {time_end / snapshots:.6g}\n"
            f"memory_limit_in_gb = {memory_limit_in_gb}\n\n"
            "[hydro]\n"
            "CFL_frac = 0.3\n")
    if parameters.strip():
        body += "\n" + parameters.strip() + "\n"

    script = os.path.basename(sys.argv[0])
    header = f"# generated by {script}\n"
    with open(args.config, "w") as f:
        f.write(header + "\n" + build_section(args.build) + "\n" + body)
    print(f"Wrote {args.config}")


# ============================================================
# MPI runtime
# ============================================================

_LAUNCHER_VARS = ("OMPI_COMM_WORLD_SIZE", "MPI_LOCALNRANKS", "PMI_SIZE", "PMIX_RANK", "SLURM_PROCID")


def mpi_runtime():
    """Return (comm, rank, nranks). (None, 0, 1) unless launched under MPI."""
    if not any(os.environ.get(v) for v in _LAUNCHER_VARS):
        return None, 0, 1
    try:
        from mpi4py import MPI
    except ImportError:
        return None, 0, 1
    comm = MPI.COMM_WORLD
    return comm, comm.Get_rank(), comm.Get_size()


def even_split(N, P, i):
    """Same per-rank row range as mpi::decomp_even_split. (row_lo, row_hi)."""
    base, rem = divmod(N, P)
    lo = i * base + min(i, rem)
    hi = lo + base + (1 if i < rem else 0)
    return lo, hi


# ============================================================
# Stateless per-particle RNG (SplitMix64 → [0, 1))
# ============================================================

# Bit-deterministic and identical across launchers / nranks: given a fixed
# rng_seed, particle k's perturbation along axis d is the same value regardless
# of which rank materialised it. This replaces the stateful default_rng path
# the old serial scripts used.
def per_particle_uniform(rng_seed, particle_ids, axis):
    """Stateless uniform [0, 1) per (rng_seed, particle_id, axis)."""
    u64 = np.uint64
    pid = np.asarray(particle_ids, dtype=u64)

    # The multiplies wrap mod 2^64 by design (that's the whole point of the hash).
    # numpy 2.x warns on uint64 scalar overflow even when it's intentional, so
    # silence over/invalid for this block.
    with np.errstate(over="ignore", invalid="ignore"):
        state = (
            pid
            + u64(rng_seed & 0xFFFFFFFFFFFFFFFF) * u64(0x9E3779B97F4A7C15)
            + u64(axis & 0xFFFFFFFF) * u64(0xC2B2AE3D27D4EB4F)
        )

        # SplitMix64 finalizer
        state ^= state >> u64(30)
        state *= u64(0xBF58476D1CE4E5B9)
        state ^= state >> u64(27)
        state *= u64(0x94D049BB133111EB)
        state ^= state >> u64(31)

    return (state >> u64(11)).astype(np.float64) * (1.0 / (1 << 53))


def per_particle_signed(rng_seed, particle_ids, axis):
    """Stateless uniform [-1, 1) per (rng_seed, particle_id, axis). Convenience wrapper."""
    return 2.0 * per_particle_uniform(rng_seed, particle_ids, axis) - 1.0


_NORMAL_AXIS_OFFSET = 64

def per_particle_normal(rng_seed, particle_ids, axis):
    """Stateless standard normal per (rng_seed, particle_id, axis)."""
    # u1 is clamped off zero at the smallest value the hash can return.
    u1 = np.maximum(per_particle_uniform(rng_seed, particle_ids, axis + _NORMAL_AXIS_OFFSET), 2.0 ** -53)
    u2 = per_particle_uniform(rng_seed, particle_ids, axis + 2 * _NORMAL_AXIS_OFFSET)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


# ============================================================
# Mesh construction
# ============================================================

_MESH_BLOCK = 1 << 20

class Mesh:

    def __init__(self, n_candidates, candidate_fn, accept_fn=None):
        self._n_candidates = int(n_candidates)
        self._candidate_fn = candidate_fn
        self._accept_fn    = accept_fn
        self._n_blocks     = max(1, -(-self._n_candidates // _MESH_BLOCK))

        if accept_fn is None:
            self._cum     = None
            self.n_global = self._n_candidates
        else:
            counts = [int(np.count_nonzero(self._block(j)[1])) for j in range(self._n_blocks)]
            self._cum     = np.concatenate(([0], np.cumsum(counts)))
            self.n_global = int(self._cum[-1])

    def _block(self, j):
        lo  = j * _MESH_BLOCK
        ids = np.arange(lo, min(lo + _MESH_BLOCK, self._n_candidates), dtype=np.int64)
        pos = self._candidate_fn(ids)
        return pos, self._accept_fn(ids, pos)

    def positions(self, row_lo, n_local):
        """Positions for global cell rows [row_lo, row_lo + n_local)."""
        if row_lo < 0 or row_lo + n_local > self.n_global:
            raise ValueError(f"rows [{row_lo}, {row_lo + n_local}) outside mesh of {self.n_global}")
        if self._cum is None:
            return self._candidate_fn(np.arange(row_lo, row_lo + n_local, dtype=np.int64))
        if n_local == 0:
            return self._candidate_fn(np.empty(0, dtype=np.int64))

        j     = int(np.searchsorted(self._cum, row_lo, side="right")) - 1
        skip  = row_lo - int(self._cum[j])
        parts = []
        need  = n_local
        while need > 0:
            pos, keep = self._block(j)
            sel  = pos[keep][skip:]
            skip = 0
            parts.append(sel[:need])
            need -= len(parts[-1])
            j    += 1
        return parts[0] if len(parts) == 1 else np.concatenate(parts)


def _grid_candidates(total_num_seeds, dimension, extent, rng_seed, mesh_mode, perturbation):
    if mesh_mode == "random":
        def candidate(ids):
            pos = np.empty((len(ids), dimension), dtype=np.float64)
            for d in range(dimension):
                pos[:, d] = per_particle_uniform(rng_seed, ids, axis=d) * extent
            return pos
        return candidate

    n = int(round(total_num_seeds ** (1.0 / dimension)))
    if n ** dimension != total_num_seeds:
        raise ValueError(f"For a cartesian {dimension}D mesh, total_num_seeds must be a perfect "
                         f"{'square' if dimension == 2 else 'cube'}.")
    dx = extent / n

    def candidate(ids):
        if dimension == 2:
            cols = (ids % n, ids // n)
        else:
            cols = ((ids // n) % n, ids // (n * n), ids % n)
        pos = np.column_stack([(c.astype(np.float64) + 0.5) * dx for c in cols])
        if mesh_mode == "stretched":
            # each coordinate s mapped to s - p sin(2 pi s) / (2 pi), periodic and monotonic for p < 1: the cells are
            # 1 - p of dx wide at s = 0 and 1 + p at s = 1/2
            if not 0.0 <= perturbation < 1.0:
                raise ValueError("a stretched mesh needs 0 <= perturbation < 1")
            s = pos / extent
            pos = (s - perturbation * np.sin(2.0 * np.pi * s) / (2.0 * np.pi)) * extent
            return pos % extent
        if perturbation != 0.0:
            for d in range(dimension):
                pos[:, d] += per_particle_signed(rng_seed, ids, axis=d) * (perturbation * dx)
        pos %= extent
        return pos

    return candidate


def _polar_ring_mesh(num_seeds, extent, rng_seed):
    
    n_rings  = int(round(np.sqrt(num_seeds)))
    d_ring   = extent / n_rings
    per_ring = np.maximum(1, np.round(2.0 * np.pi * np.arange(n_rings))).astype(np.int64)
    offsets  = np.concatenate(([0], np.cumsum(per_ring)))

    def candidate(ids):
        r      = np.searchsorted(offsets, ids, side="right") - 1
        i      = ids - offsets[r]
        phi    = per_particle_uniform(rng_seed, r, axis=0) * (2.0 * np.pi) + i * (2.0 * np.pi / per_ring[r])
        radius = d_ring * r
        return np.column_stack((radius * np.sin(phi) + 0.5 * extent,
                                radius * np.cos(phi) + 0.5 * extent))

    def accept(ids, pos):
        return ((pos[:, 0] >= 0.0) & (pos[:, 0] < extent) &
                (pos[:, 1] >= 0.0) & (pos[:, 1] < extent))

    return Mesh(int(offsets[-1]), candidate, accept)


def build_mesh(total_num_seeds, dimension, extent=1.0, rng_seed=424242,
               mesh_mode="cartesian", perturbation=0.05):

    if mesh_mode not in _ALL_MESH_MODES:
        raise ValueError(f"Unknown mesh_mode '{mesh_mode}'")

    if mesh_mode == "polar_ring":
        if dimension != 2:
            raise ValueError("polar_ring mode is 2D only")
        mesh = _polar_ring_mesh(total_num_seeds, extent, rng_seed)
        if mesh.n_global < total_num_seeds:
            raise ValueError(f"polar_ring fits only {mesh.n_global} cells in the box, "
                             f"{total_num_seeds} requested")
        return mesh

    return Mesh(total_num_seeds,
                _grid_candidates(total_num_seeds, dimension, extent, rng_seed, mesh_mode, perturbation))


def seed_positions_slice(
    row_lo,
    n_local,
    total_num_seeds,
    dimension,
    extent=1.0,
    rng_seed=424242,
    mesh_mode="cartesian",
    perturbation=0.05,
):

    mesh = build_mesh(total_num_seeds, dimension, extent, rng_seed, mesh_mode, perturbation)
    return mesh.positions(row_lo, n_local)


# ============================================================
# HDF5 writer dispatch
# ============================================================

# Match the C++ reader's expected layout: header.dimension attr; mesh/pos
# (N×D doubles); hydro/{rho, vel, energy} (N or N×D doubles). Global IDs are
# assigned by the C++ side as row index in this file — no global_id dataset.
def write_ic(filename, n_global, dimension, fill_fn, args):
    """Serial-or-parallel IC writer.

    fill_fn(row_lo, n_local, args) must return (pos, vel, rho, energy) as
    numpy float64 arrays of shapes (n_local, D), (n_local, D), (n_local,), (n_local,).
    Per-particle state must only depend on the global row index for slice/serial
    agreement.
    """
    comm, rank, nranks = mpi_runtime()
    if nranks > 1:
        _check_parallel_h5py(comm)
        _write_parallel(filename, n_global, dimension, fill_fn, args, comm, rank, nranks)
    else:
        _write_serial(filename, n_global, dimension, fill_fn, args)


def _check_parallel_h5py(comm):
    if not h5py.get_config().mpi:
        msg = (
            "ICGEN: h5py was not built with MPI support. To generate ICs in parallel,\n"
            "       install a parallel-HDF5 + h5py build (HPC modules typically provide\n"
            "       these as `hdf5-mpi` + `h5py-parallel`, e.g.\n"
            "         brew install hdf5-mpi && pip install --no-binary h5py h5py\n"
            "       with CC=mpicc HDF5_MPI=ON). For small ICs that fit one process,\n"
            "       run without mpirun and the serial path will be used."
        )
        if comm is None or comm.Get_rank() == 0:
            print(msg)
        raise RuntimeError("h5py without MPI support; cannot write IC collectively.")


def _write_serial(filename, n_global, dimension, fill_fn, args):
    pos, vel, rho, energy = fill_fn(0, n_global, args)
    _validate_slice_shapes(pos, vel, rho, energy, n_global, dimension)
    with h5py.File(filename, "w") as f:
        _create_header(f, dimension)
        _create_datasets(f, n_global, dimension)
        f["mesh/pos"][...] = pos
        f["hydro/rho"][...] = rho
        f["hydro/vel"][...] = vel
        f["hydro/energy"][...] = energy
    print(f"ICGEN: wrote {filename}  ({n_global} cells, serial)")


def _write_parallel(filename, n_global, dimension, fill_fn, args, comm, rank, nranks):
    from mpi4py import MPI

    row_lo, row_hi = even_split(n_global, nranks, rank)
    n_local = row_hi - row_lo

    pos, vel, rho, energy = fill_fn(row_lo, n_local, args)
    _validate_slice_shapes(pos, vel, rho, energy, n_local, dimension)

    if rank == 0:
        print(f"ICGEN: writing {filename}  ({n_global} cells, parallel, {nranks} ranks)")

    with h5py.File(filename, "w", driver="mpio", comm=comm) as f:
        _create_header(f, dimension)
        _create_datasets(f, n_global, dimension)
        # Collective writes — each rank writes its own contiguous row range.
        with f["mesh/pos"].collective:
            f["mesh/pos"][row_lo:row_hi, :] = pos
        with f["hydro/rho"].collective:
            f["hydro/rho"][row_lo:row_hi] = rho
        with f["hydro/vel"].collective:
            f["hydro/vel"][row_lo:row_hi, :] = vel
        with f["hydro/energy"].collective:
            f["hydro/energy"][row_lo:row_hi] = energy

    comm.Barrier()
    if rank == 0:
        print(f"ICGEN: done writing {filename}")


def _validate_slice_shapes(pos, vel, rho, energy, n_expected, dimension):
    if pos.shape != (n_expected, dimension):
        raise ValueError(f"pos shape {pos.shape} != ({n_expected}, {dimension})")
    if vel.shape != (n_expected, dimension):
        raise ValueError(f"vel shape {vel.shape} != ({n_expected}, {dimension})")
    if rho.shape != (n_expected,):
        raise ValueError(f"rho shape {rho.shape} != ({n_expected},)")
    if energy.shape != (n_expected,):
        raise ValueError(f"energy shape {energy.shape} != ({n_expected},)")


def _create_header(f, dimension):
    hdr = f.create_group("header")
    hdr.attrs["dimension"] = dimension


def _create_datasets(f, n_global, dimension):
    f.create_group("mesh")
    f.create_group("hydro")

    # Chunk row count chosen so each chunk is ~1-2 MB; HDF5-parallel writes
    # scale much better with chunked layout than contiguous.
    target_chunk_bytes = 1 << 20  # 1 MB
    pos_row_bytes = dimension * 8
    chunk_rows = max(1, min(n_global, target_chunk_bytes // pos_row_bytes))

    f.create_dataset(
        "mesh/pos", shape=(n_global, dimension), dtype="f8",
        chunks=(chunk_rows, dimension),
    )
    f.create_dataset(
        "hydro/rho", shape=(n_global,), dtype="f8",
        chunks=(chunk_rows,),
    )
    f.create_dataset(
        "hydro/vel", shape=(n_global, dimension), dtype="f8",
        chunks=(chunk_rows, dimension),
    )
    f.create_dataset(
        "hydro/energy", shape=(n_global,), dtype="f8",
        chunks=(chunk_rows,),
    )


def collective_sum_int(comm, x):
    """Sum a single int across ranks via mpi4py. Falls back to local value in serial."""
    if comm is None:
        return int(x)
    from mpi4py import MPI
    return int(comm.allreduce(int(x), op=MPI.SUM))
