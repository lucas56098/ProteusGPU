# Proteus

[![Build](https://github.com/lucas56098/ProteusGPU/actions/workflows/build.yml/badge.svg)](https://github.com/lucas56098/ProteusGPU/actions/workflows/build.yml) [![Version 0.8](https://img.shields.io/badge/version-0.8-blue)](https://github.com/lucas56098/ProteusGPU/releases)

![Banner](./docs/figures/banner_v6.webp)

PROTEUS is a GPU-native moving mesh compressible (inviscid) hydrodynamics code for multi-node, distributed memory parallel simulations.

It supports 2D or 3D, static or moving mesh, on CPU or GPU (both unified and discrete memory). It is parallelized using an OpenMP + MPI hybrid (GPU-aware). It is optimized for unified memory architectures including NVIDIA (Grace Hopper) and GB200 (Grace Blackwell), targeting exascale astrophysical applications.

In addition to the hydrodynamics, PROTEUS currently includes some minimal astrophysics: static gravitational potentials, radiative cooling, a stellar feedback subgrid model, and a supermassive black hole accretion and (thermal plus kinetic mode) feedback.

> [!NOTE]
> The code is under active development, so expect rapid and breaking changes.

The lead developer of PROTEUS is [Lucas Schleuss](https://github.com/lucas56098), and the project started during a master's thesis supervised by [Dylan Nelson](https://nelson.tng-project.org/), at the Institute of Theoretical Astrophysics, Heidelberg University.


## Getting Started

Dependencies: HDF5, CUDA (for GPU mode)

1. After cloning the repo select your system in `Makefile.systype` (or add your own to the `Makefile`)
2. Set up a run with a configuration file: both compile-time options and run-time parameters.
 Each IC script in `ics/` writes the initial conditions and a matching config file, with the options and parameters of its setup. `--build` turns on machine options in its `[build]` section:
```bash
python3 ics/create_sod.py --n 64 --build cuda use_mpi    # writes IC_sod_3D_N64.hdf5 and config_sod.toml
```
 `config_template.toml` lists every option and parameter, so you can also copy and then modify it, pointing `ic_file` in `[run]` at your IC.
3. Build with the config file
```bash
make CONFIG=config_sod.toml
```
4. Run the simulation with the same config file
```bash
./Proteus config_sod.toml
```
or using MPI with e.g. `mpirun ./Proteus config_sod.toml` or `srun ./Proteus config_sod.toml` with SLURM.


## Documentation

Coming soon...


---

## Contents

- [Examples](#examples)
    - [Convergence](#convergence)
    - [Performance](#performance)
    - [Multi-node scaling](#multi-node-scaling)
- [Getting started](#getting-started)
- [Roadmap](#roadmap)

## Examples 

A $50^2$ Kelvin-Helmholtz instability on static and moving meshes.<br>
<img src="./docs/figures/kh.png" alt="Image" width="100%">

2D Riemann problem as in [[Kurganov and Tadmor, 2002]](https://www.semanticscholar.org/paper/Solution-of-two%E2%80%90dimensional-Riemann-problems-for-Kurganov-Tadmor/a44da75f9a36ab879fb9073f2571801eb7bc74a3)<br>
<img src="./docs/figures/quadshock.png" alt="Image" width="100%">

Volume rendering of AGN-feedback in an idealized Perseus-like cool-core cluster. Shown is the velocity magnitude with cool gas ($T < 5\times10^4 K$) overlaid in blue.<br>
<img src="./docs/figures/jet_double_1024_s53.png" alt="Image" width="100%">

### Convergence

Acoustic wave test showing second order convergence:<br>
<img src="./docs/figures/wave.png" alt="Image" width="100%">

Sod shock tube test showing error relative to AREPO:<br>
<img src="./docs/figures/sod_convergence.png" alt="Image" width="100%">

Gresho vortex test:<br>
<img src="./docs/figures/gresho_convergence.png" alt="Image" width="100%">

### Performance

Per step time for a $454^3$ acoustic wave test on two GH200 chips:<br>
<img src="./docs/figures/perf_twonode_arepo.png" alt="Image" width="100%">

Breakdown of where the per step time is spent:<br>
<img src="./docs/figures/perf_step_breakdown.png" alt="Image" width="100%">

Roofline plot for the major Kernels. Fast and slow-tier are part of the two-tier mesh generation.<br>
<img src="./docs/figures/perf_kernel_roofline.png" alt="Image" width="100%">

### Multi-node scaling

Weak scaling on JUPITER booster for an acoustic wave test with up to $3600^3$ and $1000$ GH200 GPUs retains 75\% efficiency.<br>
<img src="./docs/figures/weak_scaling_jupiter.png" alt="Image" width="100%">

---

## Roadmap

* <span style = 'color:green'>v0.1 - kNN and Voronoi mesh construction (2D and 3D, CPU)</span>
* <span style = 'color:green'>v0.2 - first order FV hydro (static mesh, 2D and 3D, CPU)</span>
* <span style = 'color:green'>v0.3 - second order FV hydro (static mesh, 2D and 3D, CPU)</span>
* <span style = 'color:green'>v0.4 - moving mesh hydro (2D, CPU)</span>
* <span style = 'color:green'>v0.5 - moving mesh hydro (3D, CPU)</span>
* <span style = 'color:green'>v0.6 - GPU initial port (moving mesh hydro)</span>
* <span style = 'color:green'>v0.7 - single GPU optimization</span>
* <span style = 'color:green'>v0.8 - multi-GPU (distributed memory, MPI)</span>
* <span style = 'color:green'>v0.9 - multi-GPU optimization</span>
* <span style = 'color:green'>v1.0 - support for inhomogenous particle distributions</span>
* v1.1 - tbd

