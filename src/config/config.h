#pragma once

// The compile-time options of the config file, [build] and [options], as constexpr flags. config_options.py turns
// each option into a macro of its name in capitals, in config_options.h, which the Makefile includes ahead of every
// file: true defines it, a number defines it to that number.

#if !defined(DIM) || (DIM != 2 && DIM != 3)
#error "CONFIG: [options] dim must be 2 or 3"
#endif

#if defined(GPU_AWARE_MPI) && !(defined(CUDA) && defined(USE_MPI))
#error "CONFIG: gpu_aware_mpi needs cuda and use_mpi"
#endif

#if (defined(REGULARIZE_MESH_DISTANCE) || defined(REGULARIZE_MESH_FACE_ANGLE) || defined(REGULARIZE_MESH_VOLUME)) &&   \
    !defined(MOVING_MESH)
#error "CONFIG: regularize_mesh_distance, regularize_mesh_face_angle and regularize_mesh_volume need moving_mesh"
#endif

#if defined(CUDA_PROFILING) && !(defined(ENABLE_PROFILING) && defined(CUDA))
#error "CONFIG: cuda_profiling needs enable_profiling and cuda"
#endif

#if !defined(ASTRO_PHYSICS) &&                                                                                         \
    (defined(COOLING) || defined(SF_FEEDBACK) || defined(AGN_THERMAL) || defined(AGN_KINETIC) || defined(LIMITERS))
#error "CONFIG: cooling, sf_feedback, agn_thermal, agn_kinetic and limiters need astro_physics"
#endif

#if defined(GRAVITY_STATIC) != (defined(GRAVITY_STATIC_AXIS) || defined(GRAVITY_STATIC_NFW) ||                         \
                                defined(GRAVITY_STATIC_HERNQUIST) || defined(GRAVITY_STATIC_SMBH))
#error "CONFIG: gravity_static needs at least one of gravity_static_axis, _nfw, _hernquist, _smbh, and they need it"
#endif

#if !defined(ASTRO_PHYSICS) &&                                                                                         \
    (defined(GRAVITY_STATIC_NFW) || defined(GRAVITY_STATIC_HERNQUIST) || defined(GRAVITY_STATIC_SMBH))
#error "CONFIG: gravity_static_nfw, _hernquist and _smbh need astro_physics, for the units of their parameters"
#endif

// HD marks a function that can be called on the CPU and GPU
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

namespace config {

    constexpr int dim = DIM;

#ifdef CUDA
    constexpr bool use_gpu = true;
#else
    constexpr bool use_gpu = false;
#endif

#ifdef __CUDA_ARCH__ // tells HD functions if compiled on GPU
    constexpr bool compiling_for_gpu = true;
#else
    constexpr bool compiling_for_gpu = false;
#endif

#ifdef USE_MPI
    constexpr bool use_mpi = true;
#else
    constexpr bool use_mpi = false;
#endif

#ifdef USE_OPENMP
    constexpr bool use_openmp = true;
#else
    constexpr bool use_openmp = false;
#endif

#ifdef MOVING_MESH
    constexpr bool moving_mesh = true;
#else
    constexpr bool moving_mesh = false;
#endif

#ifdef INDIVIDUAL_TIMESTEPS
    constexpr bool individual_timesteps = true;
#else
    constexpr bool individual_timesteps = false;
#endif

#ifdef OUTPUT_DEBUG
    constexpr bool output_debug = true;
#else
    constexpr bool output_debug = false;
#endif

#ifdef ACOUSTIC_TEST
    constexpr bool acoustic_test = true;
#else
    constexpr bool acoustic_test = false;
#endif

// static external gravity (gravity_static) and its fields
#ifdef GRAVITY_STATIC
    constexpr bool gravity_static = true;
#else
    constexpr bool gravity_static = false;
#endif
#ifdef GRAVITY_STATIC_AXIS
    constexpr bool gravity_static_axis = true;
#else
    constexpr bool gravity_static_axis = false;
#endif
#ifdef GRAVITY_STATIC_NFW
    constexpr bool gravity_static_nfw = true;
#else
    constexpr bool gravity_static_nfw = false;
#endif
#ifdef GRAVITY_STATIC_HERNQUIST
    constexpr bool gravity_static_hernquist = true;
#else
    constexpr bool gravity_static_hernquist = false;
#endif
#ifdef GRAVITY_STATIC_SMBH
    constexpr bool gravity_static_smbh = true;
#else
    constexpr bool gravity_static_smbh = false;
#endif
    constexpr bool gravity_static_radial = gravity_static_nfw || gravity_static_hernquist || gravity_static_smbh;

#ifdef ENABLE_PROFILING
    constexpr bool profiling = true;
#else
    constexpr bool profiling = false;
#endif
#ifdef CUDA_PROFILING
    constexpr bool cuda_profiling = true;
#else
    constexpr bool cuda_profiling = false;
#endif
#ifdef SINGLE_STEP
    constexpr bool single_step = true;
#else
    constexpr bool single_step = false;
#endif

// astrophysical sources: cooling, feedback, limiters
#ifdef ASTRO_PHYSICS
    constexpr bool astro_physics = true;
#else
    constexpr bool astro_physics = false;
#endif
#ifdef COOLING
    constexpr bool cooling = true;
#else
    constexpr bool cooling = false;
#endif
#ifdef SF_FEEDBACK
    constexpr bool star_feedback = true;
#else
    constexpr bool star_feedback = false;
#endif
#ifdef AGN_THERMAL
    constexpr bool agn_thermal = true;
#else
    constexpr bool agn_thermal = false;
#endif
#ifdef AGN_KINETIC
    constexpr bool agn_kinetic = true;
#else
    constexpr bool agn_kinetic = false;
#endif
#ifdef LIMITERS
    constexpr bool limiters = true;
#else
    constexpr bool limiters = false;
#endif
    constexpr bool agn = agn_thermal || agn_kinetic;

    // source terms around the hydro, which share the source clocks of the cells
    constexpr bool has_sources = astro_physics || gravity_static;

// moving mesh regularization (keeping the cells "round")
#ifdef REGULARIZE_MESH_DISTANCE
    constexpr double regularization_speed_by_distance = REGULARIZE_MESH_DISTANCE;
#else
    constexpr double regularization_speed_by_distance = 0.7;
#endif
#ifdef REGULARIZE_MESH_FACE_ANGLE
    constexpr double regularization_speed_by_face_angle = REGULARIZE_MESH_FACE_ANGLE;
#else
    constexpr double regularization_speed_by_face_angle = 0.0;
#endif
#ifdef REGULARIZE_MESH_VOLUME
    constexpr double regularization_speed_by_volume = REGULARIZE_MESH_VOLUME;
#else
    constexpr double regularization_speed_by_volume = 0.0;
#endif

// mesh building
#ifdef TREE_LEAF_POINTS
    constexpr int tree_leaf_points = TREE_LEAF_POINTS;
#else
    constexpr int tree_leaf_points = 8;
#endif
#ifdef MESH_MIN_CELLS_ON_GPU
    constexpr int mesh_min_cells_on_gpu = MESH_MIN_CELLS_ON_GPU;
#else
    constexpr int mesh_min_cells_on_gpu = 1000;
#endif

#ifdef ADIABATIC_INDEX
    constexpr double adiabatic_index = ADIABATIC_INDEX;
#else
    constexpr double adiabatic_index = 5.0 / 3.0; // monoatomic gas
#endif

    constexpr double inverse_of_gamma_minus_one(double gamma) {
        const double computed = 1.0 / (gamma - 1.0);
        const double nearest  = (double)(long long)(2.0 * computed + 0.5) / 2.0;
        const double off      = (computed > nearest) ? computed - nearest : nearest - computed;
        return (off < 1e-12 * nearest) ? nearest : computed;
    }
    constexpr double gamma_minus_one_inv = inverse_of_gamma_minus_one(adiabatic_index);
    static_assert(adiabatic_index != 5.0 / 3.0 || gamma_minus_one_inv == 1.5, "CONFIG: monoatomic gas needs 1.5");
    static_assert(adiabatic_index != 7.0 / 5.0 || gamma_minus_one_inv == 2.5, "CONFIG: diatomic gas needs 2.5");

} // namespace config
