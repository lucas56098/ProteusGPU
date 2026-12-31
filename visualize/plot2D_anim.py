#!/usr/bin/env python3
"""
Fast 2D Voronoi-like animation using nearest-neighbor rasterization.
Each frame loads one snapshot_*.hdf5 file (single-rank) or one set of
snapshot_*.<r>.hdf5 files (multi-rank, with --n-ranks) from an input
directory.
"""

import argparse
import re
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.spatial import cKDTree


def compute_quantity(quantity, rho, vel, energy):
    if quantity == 'rho':
        values = rho
        label = 'Density'
    elif quantity == 'vel_mag':
        values = np.sqrt(vel[:, 0] ** 2 + vel[:, 1] ** 2)
        label = 'Velocity'
    elif quantity == 'vel_x':
        values = vel[:, 0]
        label = 'Velocity x'
    elif quantity == 'vel_y':
        values = vel[:, 1]
        label = 'Velocity y'
    elif quantity == 'energy':
        values = energy
        label = 'Energy'
    elif quantity == 'pressure':
        gamma = 5.0 / 3.0
        # Energy is the *total* energy density (internal + kinetic), so
        # pressure = (γ-1) * (E - 0.5 ρ |v|²); without the kinetic term we'd
        # just be plotting a scaled E.
        kinetic = 0.5 * rho * (vel[:, 0] ** 2 + vel[:, 1] ** 2)
        values = (gamma - 1.0) * (energy - kinetic)
        label = 'Pressure'
    else:
        raise ValueError(f'Unknown quantity: {quantity}')

    return values, label


def _rank_path(rank0_path, rank):
    """Given a path to a `*.rank_0.hdf5` or `*.0.hdf5` anchor file, return the sibling for `rank`."""
    name = rank0_path.name
    if '.rank_0.hdf5' in name:
        return rank0_path.with_name(name.replace('.rank_0.hdf5', f'.rank_{rank}.hdf5'))
    if name.endswith('.0.hdf5'):
        # snapshot_<N>.<rank>.hdf5 layout
        return rank0_path.with_name(name[:-len('.0.hdf5')] + f'.{rank}.hdf5')
    raise ValueError(f'Expected a `.rank_0.hdf5` or `.0.hdf5` anchor file, got: {name}')


def discover_snapshots(input_dir, pattern, n_ranks=None):
    input_path = Path(input_dir)
    if not input_path.is_dir():
        raise FileNotFoundError(f'Input path is not a directory: {input_dir}')

    # In rank-aware mode, enumerate frames via their rank-0 files unless the
    # user overrode --pattern themselves. Try both naming conventions in order.
    if n_ranks is not None and pattern == 'snapshot_*.hdf5':
        for trial in ('snapshot_*.rank_0.hdf5', 'snapshot_*.0.hdf5'):
            if list(input_path.glob(trial)):
                pattern = trial
                break
        else:
            pattern = 'snapshot_*.rank_0.hdf5'  # fall through to the error below

    files = list(input_path.glob(pattern))
    if not files:
        raise FileNotFoundError(
            f'No files found in {input_dir} matching pattern "{pattern}"'
        )

    # Numeric sort by snapshot index. Matches both `snapshot_32.hdf5` and
    # `snapshot_32.0.hdf5`-style names.
    num_re = re.compile(r'.*?(\d+)(?:\.\d+)?\.hdf5$')

    def snapshot_key(path):
        m = num_re.match(path.name)
        if m:
            return int(m.group(1))
        return float('inf')

    files.sort(key=lambda p: (snapshot_key(p), p.name))
    return files


def read_snapshot(snapshot_path, quantity, n_ranks=None, log=False):
    if n_ranks is None:
        files = [snapshot_path]
    else:
        files = [_rank_path(snapshot_path, r) for r in range(n_ranks)]

    seeds_parts, rho_parts, vel_parts, energy_parts = [], [], [], []
    counts = []
    extent = 1.0  # domain is hardcoded to [0,1]^D in the code

    for fp in files:
        with h5py.File(fp, 'r') as f:
            dimension = int(f['header'].attrs['dimension'])
            if dimension != 2:
                raise ValueError(
                    f'{Path(fp).name}: expected 2D data, got {dimension}D'
                )
            s = f['mesh/pos'][:]
            seeds_parts.append(s)
            counts.append(len(s))
            rho_parts.append(f['hydro/rho'][:])
            vel_parts.append(f['hydro/vel'][:])
            energy_parts.append(f['hydro/energy'][:])

    seeds = np.concatenate(seeds_parts, axis=0)
    rho = np.concatenate(rho_parts, axis=0)
    vel = np.concatenate(vel_parts, axis=0)
    energy = np.concatenate(energy_parts, axis=0)

    rank_ids = None
    if n_ranks is not None:
        rank_ids = np.repeat(np.arange(n_ranks, dtype=np.int32), counts)

    values, label = compute_quantity(quantity, rho, vel, energy)
    if log:
        if values.min() <= 0.0:
            raise ValueError(f'--log needs values above zero, but {quantity} goes down to {values.min():g}')
        values = np.log10(values)
        label = r'log$_{10}$ ' + label
    return seeds, values, label, extent, rank_ids


def build_frame_image(seeds, values, extent, resolution):
    tree = cKDTree(seeds[:, :2])

    pixel_size = extent / resolution
    x_centers = np.linspace(pixel_size / 2, extent - pixel_size / 2, resolution)
    y_centers = np.linspace(pixel_size / 2, extent - pixel_size / 2, resolution)
    xv, yv = np.meshgrid(x_centers, y_centers)
    grid_points = np.column_stack([xv.ravel(), yv.ravel()])

    _, indices = tree.query(grid_points, workers=-1)
    image = values[indices].reshape(resolution, resolution)
    return image


def full_frame_image(snapshot_path, quantity, size, n_ranks=None, log=False):
    """Values on the pixels of a (width, height) frame, which spans the box in x and its central strip in y; and the time."""
    seeds, values, label, extent, _ = read_snapshot(snapshot_path, quantity, n_ranks=n_ranks, log=log)
    first = snapshot_path if n_ranks is None else _rank_path(snapshot_path, 0)
    with h5py.File(first, 'r') as f:
        sim_time = float(f['header'].attrs['time'])

    width, height = size
    pixel_size = extent / width
    y_low = 0.5 * (extent - height * pixel_size)
    x = (np.arange(width) + 0.5) * pixel_size
    y = y_low + (np.arange(height) + 0.5) * pixel_size

    # the cells of the strip, with a margin for those centred outside it
    margin = 0.05 * extent
    near = (seeds[:, 1] > y[0] - margin) & (seeds[:, 1] < y[-1] + margin)
    pixels = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    _, indices = cKDTree(seeds[near, :2]).query(pixels)
    return values[near][indices].reshape(height, width).astype(np.float32), sim_time, label


def animate_full_frame(
    input_dir,
    output_file,
    size,
    quantity='rho',
    pattern='snapshot_*.hdf5',
    vmin=None,
    vmax=None,
    cmap_name='viridis',
    fps=10,
    n_ranks=None,
    workers=1,
    cbar_labels_inside=False,
    log=False,
):
    """Movie of size = (width, height) pixels filled by the gas, without axes, with the time and a small colorbar."""
    t_start = time.perf_counter()
    width, height = size
    if height > width:
        raise ValueError('--size needs width >= height')
    if width % 2 or height % 2:
        raise ValueError('--size needs even numbers of pixels')
    if Path(output_file).suffix.lower() != '.mp4':
        raise ValueError('--size needs an .mp4 output file')

    snapshots = discover_snapshots(input_dir, pattern, n_ranks=n_ranks)
    print(f'Found {len(snapshots)} snapshots, {width}x{height} at {fps} fps, {workers} workers')

    # without both limits, those of a tenth of the snapshots
    if vmin is None or vmax is None:
        sample = [read_snapshot(s, quantity, n_ranks=n_ranks, log=log)[1]
                  for s in snapshots[::max(1, len(snapshots) // 10)]]
        vmin = min(float(v.min()) for v in sample) if vmin is None else vmin
        vmax = max(float(v.max()) for v in sample) if vmax is None else vmax
    print(f'Color range      : [{vmin:.4e}, {vmax:.4e}]')

    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    im = ax.imshow(np.full((height, width), vmin), origin='lower', cmap=plt.get_cmap(cmap_name, 4096),
                   vmin=vmin, vmax=vmax, interpolation='nearest', aspect='auto')

    font = height / 1080 * 20
    time_label = ax.text(0.015, 0.97, '', transform=ax.transAxes, color='white', fontsize=font, va='top')
    cax = fig.add_axes((0.37, 0.04, 0.18, 0.03) if cbar_labels_inside else (0.37, 0.055, 0.18, 0.016))
    cbar = fig.colorbar(im, cax=cax, orientation='horizontal')
    cbar.outline.set_edgecolor('white')

    # five values, at the ends of the bar and every quarter of it
    fractions = np.linspace(0.0, 1.0, 5)
    ticks = vmin + fractions * (vmax - vmin)
    # one decimal, more only if the values are less than 0.1 apart
    decimals = max(1, int(np.ceil(-np.log10(ticks[1] - ticks[0])))) if vmax > vmin else 1
    tick_labels = [f'{tick:.{decimals}f}' for tick in ticks]
    if cbar_labels_inside:
        # without tick marks, dark on the bright colors and white on the dark ones; those at the ends stay in the bar
        cbar.set_ticks([])
        for fraction, tick_label in zip(fractions, tick_labels, strict=True):
            brightness = np.dot(im.cmap(fraction)[:3], (0.299, 0.587, 0.114))
            align = {0.0: 'left', 1.0: 'right'}.get(fraction, 'center')
            inset = {'left': 0.02, 'center': 0.0, 'right': -0.02}[align]
            cax.text(fraction + inset, 0.47, tick_label, transform=cax.transAxes, ha=align, va='center',
                     fontsize=0.7 * font, color='black' if brightness > 0.5 else 'white')
    else:
        cbar.set_ticks(ticks, labels=tick_labels)
        cax.tick_params(colors='white', labelsize=0.7 * font)
    cbar.minorticks_off()

    writer = animation.FFMpegWriter(fps=fps, codec='h264', extra_args=['-crf', '17', '-pix_fmt', 'yuv420p'])
    with ProcessPoolExecutor(workers) as pool, writer.saving(fig, output_file, dpi):
        pending = deque()
        remaining = iter(snapshots)
        for frame_idx in range(len(snapshots)):
            # a few frames ahead, so that finished images do not pile up in memory
            while len(pending) < 2 * workers and (snap := next(remaining, None)) is not None:
                pending.append(pool.submit(full_frame_image, snap, quantity, size, n_ranks, log))
            image, sim_time, label = pending.popleft().result()
            im.set_data(image)
            time_label.set_text(f't = {sim_time:.2f}')
            cbar.set_label(label, color='white', fontsize=0.8 * font, labelpad=0.5 * font)
            cax.xaxis.set_label_position('top')
            writer.grab_frame()
            if (frame_idx + 1) % 50 == 0:
                print(f'Frame {frame_idx + 1}/{len(snapshots)}, {time.perf_counter() - t_start:.0f}s', flush=True)

    plt.close(fig)
    print(f'Saved animation: {output_file}')
    print(f'Total time: {time.perf_counter() - t_start:.3f}s')
    return True


def animate_2d_fast(
    input_dir,
    output_file,
    quantity='rho',
    pattern='snapshot_*.hdf5',
    vmin=None,
    vmax=None,
    resolution=1024,
    cmap_name='viridis',
    dpi=120,
    fps=10,
    show_seeds=True,
    n_ranks=None,
    rank_colors=False,
    size=None,
    workers=1,
    cbar_labels_inside=False,
    log=False,
):
    if size is not None:
        return animate_full_frame(
            input_dir, output_file, size, quantity=quantity, pattern=pattern, vmin=vmin, vmax=vmax,
            cmap_name=cmap_name, fps=fps, n_ranks=n_ranks, workers=workers,
            cbar_labels_inside=cbar_labels_inside, log=log,
        )

    t_start = time.perf_counter()

    snapshots = discover_snapshots(input_dir, pattern, n_ranks=n_ranks)
    print(f'Found {len(snapshots)} snapshots')
    print(f'First: {snapshots[0].name}')
    print(f'Last : {snapshots[-1].name}')
    if n_ranks is not None:
        print(f'Multi-rank mode: concatenating {n_ranks} files per frame')

    # First pass: gather min/max, labels, and extents for stable color mapping.
    mins = []
    maxs = []
    extents = []
    for snap in snapshots:
        seeds, values, label, extent, _ = read_snapshot(snap, quantity, n_ranks=n_ranks, log=log)
        mins.append(values.min())
        maxs.append(values.max())
        extents.append(extent)

    if len(set(np.round(extents, 12))) != 1:
        raise ValueError('Snapshots have inconsistent domain extents.')

    extent = extents[0]

    if vmin is None:
        vmin = float(np.min(mins))
    if vmax is None:
        vmax = float(np.max(maxs))

    print(f'Plotting: {label}')
    print(f'Global value range: [{np.min(mins):.4e}, {np.max(maxs):.4e}]')
    print(f'Color range      : [{vmin:.4e}, {vmax:.4e}]')
    print(f'Resolution       : {resolution}x{resolution}')
    print(f'FPS              : {fps}')

    # Use a high-resolution colormap for a smoother colorbar gradient.
    cmap = plt.get_cmap(cmap_name, 4096)
    norm = Normalize(vmin=vmin, vmax=vmax)

    fig, ax = plt.subplots(figsize=(10, 9))
    initial = np.full((resolution, resolution), vmin, dtype=float)
    im = ax.imshow(
        initial,
        origin='lower',
        extent=[0, extent, 0, extent],
        cmap=cmap,
        norm=norm,
        interpolation='nearest',
        aspect='equal',
    )

    seed_scatter = None
    use_rank_colors = show_seeds and rank_colors and n_ranks is not None
    if show_seeds:
        if use_rank_colors:
            seed_cmap = plt.get_cmap('tab10' if n_ranks <= 10 else 'tab20')
            # Initialize with one dummy point so the cmap+norm machinery is wired up;
            # set_offsets/set_array will overwrite it on the first frame.
            seed_scatter = ax.scatter(
                [0.0], [0.0], c=[0], s=4.0, cmap=seed_cmap,
                vmin=0, vmax=max(n_ranks - 1, 1),
                edgecolors='none', alpha=1.0, zorder=5,
            )
        else:
            seed_scatter = ax.scatter(
                [], [], s=2.0, c='white', edgecolors='none', alpha=0.6, zorder=5
            )

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_xlim(0, extent)
    ax.set_ylim(0, extent)
    cbar_mappable = ScalarMappable(norm=norm, cmap=cmap)
    cbar_mappable.set_array([])
    cbar = plt.colorbar(cbar_mappable, ax=ax, label=label)

    def update(frame_idx):
        snap = snapshots[frame_idx]
        t0 = time.perf_counter()
        seeds, values, _, _, rank_ids = read_snapshot(snap, quantity, n_ranks=n_ranks, log=log)
        image = build_frame_image(seeds, values, extent, resolution)
        im.set_data(image)

        if seed_scatter is not None:
            seed_scatter.set_offsets(seeds[:, :2])
            if use_rank_colors:
                seed_scatter.set_array(rank_ids)

        ax.set_title(
            f'{label} | {snap.name} ({frame_idx + 1}/{len(snapshots)})'
        )
        dt = time.perf_counter() - t0
        print(f'Frame {frame_idx + 1:4d}/{len(snapshots)} in {dt:.3f}s')

        artists = [im]
        if seed_scatter is not None:
            artists.append(seed_scatter)
        return artists

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=len(snapshots),
        interval=1000 / max(1, fps),
        blit=False,
        repeat=False,
    )

    output_path = Path(output_file)
    suffix = output_path.suffix.lower()

    plt.tight_layout()
    if suffix == '.gif':
        print('Note: GIF is palette-limited (256 colors); MP4 gives smoother gradients.')
        writer = animation.PillowWriter(fps=fps)
        ani.save(output_file, writer=writer, dpi=dpi)
    elif suffix == '.mp4':
        writer = animation.FFMpegWriter(fps=fps)
        ani.save(output_file, writer=writer, dpi=dpi)
    else:
        raise ValueError('Output file must end with .gif or .mp4')

    plt.close(fig)

    t_total = time.perf_counter() - t_start
    print(f'Saved animation: {output_file}')
    print(f'Total time: {t_total:.3f}s')
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=(
            'Fast 2D Voronoi-like animation via nearest-neighbor rasterization '
            'for snapshot_*.hdf5 files.'
        )
    )
    parser.add_argument(
        '-i',
        '--input',
        type=str,
        default='../output',
        help='Input folder containing snapshot files (default: ../output)',
    )
    parser.add_argument(
        '-o',
        '--output',
        type=str,
        default='animation.mp4',
        help='Output animation file (.gif or .mp4)',
    )
    parser.add_argument(
        '--pattern',
        type=str,
        default='snapshot_*.hdf5',
        help='Glob pattern for snapshot files (default: snapshot_*.hdf5; '
             'auto-switched to snapshot_*.0.hdf5 when --n-ranks is set)',
    )
    parser.add_argument(
        '-q',
        '--quantity',
        type=str,
        default='rho',
        choices=['rho', 'vel_mag', 'vel_x', 'vel_y', 'energy', 'pressure'],
        help='Quantity to plot (default: rho)',
    )
    parser.add_argument(
        '-r',
        '--resolution',
        type=int,
        default=1024,
        help='Pixel resolution per axis (default: 1024)',
    )
    parser.add_argument('--vmin', type=float, default=None, help='Colorbar min')
    parser.add_argument('--vmax', type=float, default=None, help='Colorbar max')
    parser.add_argument('--log', action='store_true', 
                        help='Plot log10 of the quantity; --vmin and --vmax are then log10 values too')
    parser.add_argument(
        '--cmap',
        type=str,
        default='viridis',
        help='Colormap name (default: viridis)',
    )
    parser.add_argument(
        '--dpi',
        type=int,
        default=120,
        help='Output DPI (default: 120)',
    )
    parser.add_argument(
        '--fps',
        type=int,
        default=10,
        help='Animation frames per second (default: 10)',
    )
    parser.add_argument(
        '--no-seeds',
        action='store_true',
        help='Disable seed point overlay',
    )
    parser.add_argument(
        '-n',
        '--n-ranks',
        type=int,
        default=None,
        help=(
            'Load and concatenate this many per-rank files per frame. '
            'Frames are enumerated from the matching `*.0.hdf5` files; '
            'sibling rank files are derived by swapping `0` -> `<r>`. '
            'Omit for single-file mode.'
        ),
    )
    parser.add_argument(
        '--rank-colors',
        action='store_true',
        help=(
            'Color the seed overlay by owning rank using a categorical '
            'colormap. Requires --n-ranks; ignored if seeds are disabled.'
        ),
    )

    parser.add_argument(
        '--size',
        type=int,
        nargs=2,
        default=None,
        metavar=('WIDTH', 'HEIGHT'),
        help=(
            'Full-frame movie of this many pixels, e.g. 1920 1080: the box across its width and '
            'the central strip in y, without axes and seeds. Overrides --resolution and --dpi.'
        ),
    )
    parser.add_argument(
        '--cbar-labels-inside',
        action='store_true',
        help='Write the values inside the colorbar, without tick marks, only with --size',
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=1,
        help='Processes building the frames in parallel, only with --size (default: 1)',
    )

    args = parser.parse_args()

    animate_2d_fast(
        input_dir=args.input,
        output_file=args.output,
        quantity=args.quantity,
        pattern=args.pattern,
        vmin=args.vmin,
        vmax=args.vmax,
        resolution=args.resolution,
        cmap_name=args.cmap,
        dpi=args.dpi,
        fps=args.fps,
        show_seeds=not args.no_seeds,
        n_ranks=args.n_ranks,
        rank_colors=args.rank_colors,
        size=args.size,
        workers=args.workers,
        cbar_labels_inside=args.cbar_labels_inside,
        log=args.log,
    )
