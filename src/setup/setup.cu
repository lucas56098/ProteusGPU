//  Setup module: implementation of setup.h

#include "setup/setup.h"

#include "config/config.h"
#include "device/device.h"
#include "io/io.h"
#include "logging/logging.h"
#include "mpi/mpi.h"
#include "profile/profile.h"
#include "timers/timers.h"

#include <chrono>
#include <string>

namespace setup {

    /* ---- constants and helpers ---- */

    namespace {

        constexpr double START_TIME = 0.0;   // start time of a new run

        // state that a run starts from
        struct Start {
            double                time;
            int                   step;
            simulation::Snapshots snapshots;
            bool                  from_snapshot;
            turbulence::State     turbulence;
        };

        // helpers (defined at end of file)
        void print_hello();
        bool time_remains(const params::RunParameters& parameters, int last);
        Start read_cells(const params::RunParameters& parameters, int last, cells::Cells& cells);
        double reference_radius_of(const params::RunParameters& parameters, const cells::Cells& cells);
        void print_turbulence_in_astro_units(const params::RunParameters& parameters);

    } // namespace

    /* ---- start and finish ---- */

    // start a run (returns false if the last snapshot is already at time_end)
    bool init(int argc, char* argv[], simulation::Simulation& sim) {

        // hello and parameters
        sim.start_of_run = std::chrono::steady_clock::now();
        print_hello();
        sim.parameters                          = params::read_parameters(argc, argv);
        const params::RunParameters& parameters = sim.parameters;

        // stop if no time remains after the last snapshot
        const int last = io::last_snapshot_number(parameters.output_directory);
        if (!time_remains(parameters, last)) return false;

        // init device
        device::init(mpi::node_rank(), mpi::node_size(), parameters.memory_limit_in_gb);

        // read cells (initial conditions or last snapshot)
        const Start start = read_cells(parameters, last, sim.cells);

        // set up gravity (static potentials in code units) and sources
        {
            gravity_static::Parameters gravity = parameters.gravity_static;
            if constexpr (config::astro_physics) {
                astro::static_potentials_in_code_units(
                    parameters.astro, astro::code_units_of(parameters.astro.units), gravity);
            }
            sim.gravity_static.set_up(gravity);
            sim.sources.set_gravity(sim.gravity_static.field());
        }
        sim.sources.set_up(parameters.astro);
        logging::print("HYDRO: Initialized hydro for %lld particles",
                       mpi::sum_over_ranks((long long)sim.cells.n_cells));

        // cut domain and move cells to their ranks
        {
            const timers::Scope timer("CUTS");
            sim.domain.cut_by_number_of_cells(sim.cells.position.data(), sim.cells.n_cells);
        }
        {
            const timers::Scope timer("MIGRATE");
            cells::move_to_owners(sim.cells, sim.domain);
        }
        if (mpi::nranks() > 1) {
            logging::print_labelled("DECOMP",
                                    "Distributed cells onto %d ranks. Imbalance %.2f",
                                    mpi::nranks(),
                                    domain::imbalance(sim.cells.n_cells));
        }

        // sort cells along the curve
        {
            const timers::Scope timer("ORDER");
            cells::sort_along_curve(sim.cells);
        }

        // build first mesh
        {
            const timers::Scope timer("BUILD");
            sim.mesh.build(sim.cells.position.data(), sim.cells.n_cells, sim.domain, sim.ghosts);
            cells::make_room_for(sim.cells, sim.cells.n_cells, sim.mesh.pointers().n_ghost_cells);
        }
        sim.mesh.print_builds(sim.ghosts);
        if constexpr (config::regularization_speed_by_volume > 0.0) {
            sim.mesh.set_reference_radius(reference_radius_of(parameters, sim.cells));
        }

        // log start
        if (start.from_snapshot) {
            logging::print("HYDRO: restarted from t = %g (snap_num = %d, step = %d, nranks = %d, n_global = %lld)",
                           start.time,
                           start.snapshots.number,
                           start.step,
                           mpi::nranks(),
                           mpi::sum_over_ranks((long long)sim.cells.n_cells));
        } else {
            logging::print("HYDRO: started from IC");
        }
        if constexpr (config::turbulence) {
            sim.turbulence.set_up(parameters.turbulence,
                                  start.time,
                                  start.from_snapshot,
                                  start.turbulence,
                                  sim.cells.position.data(),
                                  cells::primitive_of(sim.cells),
                                  sim.mesh.pointers());
            if constexpr (config::astro_physics) print_turbulence_in_astro_units(parameters);
        }
        device::print_max_memory_usage();

        // first sync, and snapshot 0 for a new run
        sim.sync = timesteps::first_sync(start.time);
        if (!start.from_snapshot) {
            const timers::Scope timer("IO_SNAPSHOT");
            io::prepare_output_directory(parameters.output_directory);
            if (parameters.write_snapshots)
                if constexpr (!config::single_step)
                    io::write_snapshot(parameters.output_directory,
                                       0,
                                       start.time,
                                       0,
                                       parameters.astro.units,
                                       sim.turbulence.kept(),
                                       sim.cells,
                                       sim.mesh.pointers(),
                                       sim.ghosts.pointers(),
                                       sim.top.pointers(sim.sync, sim.cells.steps));
        }

        // store start
        sim.snapshots  = start.snapshots;
        sim.step       = start.step;
        sim.start_time = start.time;
        sim.profile    = start.from_snapshot ? "profile_" + std::to_string(start.step) + ".hdf5" : "profile.hdf5";
        return true;
    }

    // finish a run
    void finish(const simulation::Simulation& sim) {

        // log end
        logging::print("\nHYDRO: Finished after %d steps at t = %g", sim.step, sim.sync.time);

        // write profile, print timer summary and memory
        if constexpr (config::profiling)
            io::write_profile(sim.parameters.output_directory, sim.profile, profile::profile_of_run());
        profile::print_summary();
        device::print_max_memory_usage();

        // log total runtime
        logging::print("MAIN: Done. (Total runtime = %g s)",
                       std::chrono::duration<double>(std::chrono::steady_clock::now() - sim.start_of_run).count());
    }

    /* ---- helpers ---- */

    namespace {

        // print hello message (logo, version, and what this run runs on)
        void print_hello() {

            // logo
            const char* const LINE = "==========================================================================";
            logging::print("%s", LINE);
            logging::print("%s", R"(
                  _____           _
                 |  __ \         | |
                 | |__) | __ ___ | |_ ___ _   _ ___
                 |  ___/ '__/ _ \| __/ _ \ | | / __|
                 | |   | | | (_) | ||  __/ |_| \__ \
                 |_|   |_|  \___/ \__\___|\__,_|___/
)");
            logging::print("       GPU-accelerated moving mesh hydrodynamics for astrophysics");
            logging::print("%s", LINE);

            // version, build date, authors
#ifdef GIT_DIFFSTAT
            logging::print("Version: %s (commit %s, %s)", VERSION, GIT_COMMIT, GIT_DIFFSTAT);
#else
            logging::print("Version: %s (commit %s)", VERSION, GIT_COMMIT);
#endif
            logging::print("Build date: %s %s", __DATE__, __TIME__);
            logging::print("Authors: Lucas Schleuss (MPA Garching), Dylan Nelson (ITA Heidelberg)");
            logging::print("%s", LINE);

            // dimension, CPU or GPU, MPI ranks, OpenMP threads
            logging::print("\nBEGRUN: Running %dD mode on %s", config::dim, config::use_gpu ? "GPU" : "CPU");
            if constexpr (config::use_mpi) {
                logging::print("BEGRUN: MPI ranks = %d (%d per node)", mpi::nranks(), mpi::node_size());
                for (const std::string& line : mpi::about_library())
                    logging::print("BEGRUN: %s", line.c_str());
            }
            if constexpr (config::use_openmp) {
                logging::print("BEGRUN: OpenMP threads = %d (per rank)", device::n_threads());
            }
        }

        // check if time remains after the last snapshot (last = -1: no snapshot)
        bool time_remains(const params::RunParameters& parameters, int last) {

            // no snapshot: new run
            if (last < 0) return true;

            // last snapshot before time_end
            const double last_time = io::snapshot_time(parameters.output_directory, last);
            if (last_time < parameters.time_end) return true;

            // else warn
            logging::warn("RESTART: snapshot_%d in %s is at t = %g, at or after time_end = %g; no time remains to run "
                          "(raise time_end to go on)",
                          last,
                          parameters.output_directory.c_str(),
                          last_time,
                          parameters.time_end);
            return false;
        }

        // read cells from last snapshot or initial conditions (next snapshot is due output_dt later)
        Start read_cells(const params::RunParameters& parameters, int last, cells::Cells& cells) {

            const timers::Scope timer("READ");

            // new run: initial conditions (or acoustic wave test)
            if (last < 0) {
                if constexpr (config::acoustic_test) {
                    io::make_acoustic_wave(
                        parameters.acoustic_cells_per_wave, parameters.acoustic_waves_per_side, cells);
                } else {
                    io::read_initial_conditions(parameters.ic_file.c_str(), cells);
                }
                return Start{START_TIME,
                             0,
                             simulation::Snapshots{1, START_TIME + parameters.output_dt},
                             false,
                             turbulence::State{}};
            }

            // restart: last snapshot
            const io::SnapshotHeader header = io::read_snapshot(parameters.output_directory, last, cells);
            return Start{header.time,
                         header.step,
                         simulation::Snapshots{last + 1, header.time + parameters.output_dt},
                         true,
                         header.turbulence};
        }

        // radius of a cell of vol_ref_cell_size, without it of the mean cell of the box; collective
        // the box, V and T of the driving in the units of [astro]: kpc, km/s and Myr
        void print_turbulence_in_astro_units(const params::RunParameters& parameters) {
            const astro::CodeUnits        code     = astro::code_units_of(parameters.astro.units);
            const turbulence::Parameters& driving  = parameters.turbulence;
            const double                  turnover = 1.0 / (driving.k_driv * driving.velocity);
            logging::print("TURBULENCE: box %g kpc, V = %g km/s, T = %g Myr",
                           code.base.length_in_cm / astro::KPC_IN_CM,
                           driving.velocity * code.base.velocity_in_cm_per_s / astro::KM_IN_CM,
                           turnover * code.time_in_s / (1.0e6 * astro::YEAR_IN_S));
        }
        
        // calc reference radius for regularization by volume (from vol_ref_cell_size, else of the mean cell)
        double reference_radius_of(const params::RunParameters& parameters, const cells::Cells& cells) {

            const double size = parameters.reference_cell_size;
            if (size > 0.0) return radius_of_ball((config::dim == 2) ? size * size : size * size * size);
            return radius_of_ball(1.0 / (double)mpi::sum_over_ranks((long long)cells.n_cells));
        }

    } // namespace

} // namespace setup
