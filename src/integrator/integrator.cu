//  Integrator module: implementation of integrator.h

#include "integrator/integrator.h"

#include "astro/astro.h"
#include "cells/cells.h"
#include "device/device.h"
#include "domain/domain.h"
#include "ghosts/ghosts.h"
#include "hydro/hydro.h"
#include "io/io.h"
#include "logging/logging.h"
#include "mesh/mesh.h"
#include "mesh_motion/mesh_motion.h"
#include "mpi/mpi.h"
#include "profile/profile.h"
#include "signals/signals.h"
#include "simulation/simulation.h"
#include "timers/timers.h"
#include "timesteps/timesteps.h"

#include <algorithm>
#include <chrono>

namespace integrator {

    /* ---- constants and helpers ---- */

    namespace {

        // stores cells a sync works on
        struct CellsOfSync {
            mesh::CellList active;
            mesh::CellList with_faces; // cells with fluxes at the sync
        };

        // helpers (defined at end of file)
        void begin_steps(simulation::Simulation& sim, const CellsOfSync& of_sync);

        void find_cfl_steps(const params::RunParameters&  parameters,
                            const mesh::CellList&         list,
                            const mesh::Mesh&             mesh,
                            const astro::Sources&         sources,
                            const turbulence::Turbulence& turbulence,
                            double                        longest_step_that_matters,
                            const domain::Domain&         domain,
                            double                        drift_margin,
                            signals::Signals&             signals,
                            cells::Cells&                 cells);
        double seconds_left(const simulation::Simulation& sim);

        mesh::CellList go_to_next_sync(simulation::Simulation& sim, const CellsOfSync& of_sync);
        void end_steps_longer_than_their_cfl_step(const params::RunParameters&  parameters,
                                                  const mesh::Mesh&             mesh,
                                                  ghosts::Ghosts&               ghosts,
                                                  const domain::Domain&         domain,
                                                  const astro::Sources&         sources,
                                                  const turbulence::Turbulence& turbulence,
                                                  signals::Signals&             signals,
                                                  const timesteps::Sync&        sync,
                                                  timesteps::TopStep&           top,
                                                  cells::Cells&                 cells);

        void move_mesh(simulation::Simulation& sim, mesh::CellList& active, device::Array<Vec>& seeds);
        double cut_again_if_unbalanced(domain::Domain& domain,
                                       cells::Cells&   cells,
                                       long long       most_cells,
                                       bool&           bound); // out: most_cells_per_rank bound the cuts
        double imbalance_of_ranks(const cells::Cells& cells);
        mesh::CellList build_around_active_cells(const timesteps::Sync& sync,
                                                 timesteps::TopStep&    top,
                                                 const domain::Domain&  domain,
                                                 ghosts::Ghosts&        ghosts,
                                                 mesh::Mesh&            mesh,
                                                 const mesh::CellList&  ending,
                                                 device::Array<Vec>&    seeds,
                                                 cells::Cells&          cells);
        void build_cells_of_list(const mesh::CellList&     list,
                                 const timesteps::Sync&    sync,
                                 const timesteps::TopStep& top,
                                 double                    drift_margin,
                                 const domain::Domain&     domain,
                                 ghosts::Ghosts&           ghosts,
                                 mesh::Mesh&               mesh,
                                 device::Array<Vec>&       seeds,
                                 cells::Cells&             cells);
        void find_seeds_at_sync(const timesteps::Sync&    sync,
                                const timesteps::TopStep& top,
                                const mesh::Mesh&         mesh,
                                device::Array<Vec>&       seeds,
                                cells::Cells&             cells);

        void end_steps(simulation::Simulation& sim, CellsOfSync& of_sync);

        void apply_limited_fluxes(simulation::Simulation& sim, timesteps::Half half, const mesh::CellList& with_faces);
        long long try_fluxes(simulation::Simulation& sim, timesteps::Half half, const mesh::CellList& with_faces);
        void redo_fluxes_with_limiter(simulation::Simulation& sim,
                                      timesteps::Half         half,
                                      const mesh::CellList&   with_faces);
        hydro::FluxCount fluxes_of_half(simulation::Simulation& sim,
                                        timesteps::Half         half,
                                        const mesh::CellList&   with_faces,
                                        const double*           limit_by,       // mass loss (nullptr: no limiter)
                                        double*                 mass_loss_out); // out: mass loss (or nullptr)

        void print_limited_fluxes(simulation::Simulation& sim);
        void write_snapshot_if_due(simulation::Simulation& sim);

    } // namespace

    /* ---- run ---- */

    // run simulation from the state setup::init left up to time_end
    void run(simulation::Simulation& sim) {

        // every cell is active at the first sync
        CellsOfSync        of_sync{mesh::every_cell(sim.mesh.pointers()), mesh::every_cell(sim.mesh.pointers())};
        device::Array<Vec> seeds("integrator: seeds at the sync", 0);
        logging::align_labelled_text();

        // loop over the syncs
        {
            const timers::Scope timer("LOOP");
            while (sim.sync.time < sim.parameters.time_end) {

                // START: begin steps of active cells
                begin_steps(sim, of_sync);
                sim.top.print_begin_of_steps(
                    sim.sync, sim.step, seconds_left(sim), sim.mesh.pointers(), of_sync.active, sim.cells.steps);

                // TIME: go to next sync, get cells whose step ends there
                of_sync.active = go_to_next_sync(sim, of_sync);
                sim.top.print_sync(sim.sync, of_sync.active, sim.cells.steps);

                // MESH: move seeds and build mesh
                move_mesh(sim, of_sync.active, seeds);
                if constexpr (config::moving_mesh) sim.mesh.print_builds(sim.ghosts);

                // FINISH: end steps of active cells
                end_steps(sim, of_sync);
                sim.top.print_end_of_steps();

                // end of top step
                if (sim.sync.ends_top_step) {

                    // count top step and print logs
                    sim.step++;
                    if constexpr (config::profiling) timers::record_top_step(sim.step, sim.sync.time);
                    sim.top.print_syncs_and_steps(sim.cells.n_cells);
                    print_limited_fluxes(sim);

                    // OUTPUT: write snapshot if due
                    write_snapshot_if_due(sim);
                }

                // stop after a few top steps (SINGLE_STEP)
                if constexpr (config::single_step)
                    if (sim.step > 2) break;
            }
        }

        // print last line between top steps
        if constexpr (config::individual_timesteps) logging::print("\n%s", timesteps::LINE_BETWEEN_TOP_STEPS);
    }

    /* ---- helpers for START ---- */

    namespace {

        // START: choose bins of active cells, then 1st half of sources, gradients and fluxes
        void begin_steps(simulation::Simulation& sim, const CellsOfSync& of_sync) {

            // mesh and cells
            const mesh::MeshPointers          on_mesh   = sim.mesh.pointers();
            const gas::PrimitivePointers      state     = cells::primitive_of(sim.cells);
            const gas::ConservedPointers      conserved = cells::conserved_of(sim.cells);
            const gradients::GradientPointers gradients = cells::gradients_of(sim.cells);
            const mesh::CellList&             active    = of_sync.active;

            const timers::Scope timer("START");

            // steps end at the next snapshot or at time_end
            // a top step also ends where the turbulence driving takes a new pattern
            const double stop_time = std::min(
                {sim.snapshots.next_time, sim.parameters.time_end, sim.turbulence.end_of_pattern(sim.sync.time)});

            // find cold gas near the centre for the AGN
            {
                const timers::Scope timer("AGN_PREPARE");
                sim.sources.prepare(sim.sync, sim.cells.position.data(), state, on_mesh);
            }
            // update turbulence driving pattern
            if constexpr (config::turbulence) {
                const timers::Scope timer("TURBULENCE");
                sim.turbulence.update(sim.sync.time, sim.cells.position.data(), state, on_mesh);
            }
            // CFL steps
            find_cfl_steps(sim.parameters,
                           active,
                           sim.mesh,
                           sim.sources,
                           sim.turbulence,
                           sim.top.longest_step_that_matters(sim.sync, stop_time),
                           sim.domain,
                           sim.top.drift_margin(sim.sync),
                           sim.signals,
                           sim.cells);

            // choose bins (step of each active cell)
            {
                const timers::Scope timer("BINS");
                sim.top.begin_steps(
                    active, sim.cells.cfl_step.data(), stop_time, on_mesh, sim.ghosts, sim.sync, sim.cells.steps);
            }
            if (sim.sync.ends_top_step) sim.turbulence.begin_top_step(sim.top.length_of_this_top_step());
            const timesteps::StepPointers at_sync = sim.top.pointers(sim.sync, sim.cells.steps);

            // 1st half of sources
            {
                const timers::Scope          timer("SOURCES");
                const timesteps::SourceTimes time = sim.top.times_of_sources(
                    timesteps::Half::first, active, sim.cells.steps, sim.cells.source_clock.data());
                sim.turbulence.apply_half(time,
                                          active,
                                          sim.cells.position.data(),
                                          on_mesh.volume,
                                          state,
                                          sim.sources.lowest_specific_energy());
                sim.gravity_static.apply_half(time, active, sim.cells.position.data(), state);
                sim.sources.apply_first_half(time, active, sim.cells.position.data(), state);
            }

            // copy primvars to ghost cells (needed by gradients)
            {
                const timers::Scope timer("GHOST_CELLS");
                cells::copy_primitive_variables_to_ghost_cells(sim.cells, sim.ghosts, active);
            }

            // gradients
            {
                const timers::Scope timer("GRAD");
                gradients::compute_gradients(
                    active, on_mesh, state, sim.cells.mesh_velocity.data(), at_sync, gradients);
            }

            // mesh velocities (moving mesh)
            if constexpr (config::moving_mesh) {
                const timers::Scope timer("MESH_VELOCITY");
                mesh_motion::mesh_velocities(active, on_mesh, state, gradients.density, sim.cells.mesh_velocity.data());
                if constexpr (config::individual_timesteps) {
                    sim.top.remember_fastest_mesh_speed(active, sim.cells.mesh_velocity.data());
                }
            }

            // masses at start of step (for flux limiter)
            hydro::masses_at_start_of_step(active, on_mesh, state, sim.cells.step_mass.data());

            // copy gradients, mesh velocities and masses to ghost cells (needed by fluxes)
            {
                const timers::Scope timer("GHOST_CELLS");
                cells::copy_gradients_to_ghost_cells(sim.cells, sim.ghosts, active);
            }

            // convert primvars into conserved vars
            {
                const timers::Scope timer("PRIM_TO_CONS");
                hydro::conserved_from_primitive(active, on_mesh, state, conserved);
            }

            // 1st half of fluxes without limiter (TIME redoes them with limiter if needed)
            {
                const timers::Scope timer("FLUX");
                sim.first_half_too_much = try_fluxes(sim, timesteps::Half::first, of_sync.with_faces);
            }
        }

        // calc CFL steps of cells in list (shortened near AGN and by signals)
        void find_cfl_steps(const params::RunParameters&  parameters,
                            const mesh::CellList&         list,
                            const mesh::Mesh&             mesh,
                            const astro::Sources&         sources,
                            const turbulence::Turbulence& turbulence,
                            double                        longest_step_that_matters,
                            const domain::Domain&         domain,
                            double                        drift_margin,
                            signals::Signals&             signals,
                            cells::Cells&                 cells) {

            const mesh::MeshPointers     on_mesh = mesh.pointers();
            const gas::PrimitivePointers state   = cells::primitive_of(cells);

            // CFL steps, shortened near the AGN
            {
                const timers::Scope timer("CFL");
                hydro::cfl_steps(
                    list, on_mesh, state, cells.mesh_velocity.data(), parameters.cfl_fraction, cells.cfl_step.data());
                sources.shorten_cfl_steps_near_the_agn(list,
                                                       cells.position.data(),
                                                       state,
                                                       cells.mesh_velocity.data(),
                                                       on_mesh,
                                                       parameters.cfl_fraction,
                                                       cells.cfl_step.data());
                turbulence.shorten_cfl_steps(
                    list, cells.position.data(), on_mesh, parameters.cfl_fraction, cells.cfl_step.data());
            }

            // shorten by signals from other cells (individual timesteps)
            if constexpr (config::individual_timesteps) {
                const timers::Scope timer("SIGNALS");
                signals.shorten_cfl_steps(list,
                                          mesh,
                                          state,
                                          parameters.cfl_fraction,
                                          longest_step_that_matters,
                                          domain,
                                          drift_margin,
                                          cells.cfl_step.data());
            }
        }

        // estimate seconds left of the run (0 if no time passed yet)
        double seconds_left(const simulation::Simulation& sim) {

            // wall time since start of run
            const double elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - sim.start_of_run).count();

            // scale by simulation time left
            return (sim.sync.time > sim.start_time)
                       ? elapsed * (sim.parameters.time_end - sim.sync.time) / (sim.sync.time - sim.start_time)
                       : 0.0;
        }

    } // namespace

    /* ---- helpers for TIME ---- */

    namespace {

        // TIME: go to next sync and get its active cells
        mesh::CellList go_to_next_sync(simulation::Simulation& sim, const CellsOfSync& of_sync) {

            const timers::Scope timer("TIME");

            // one max over ranks: fastest mesh speed, earliest end of a step (negative), limiter needed in 1st half
            double over_ranks[3] = {sim.top.fastest_mesh_speed_here(),
                                    -(double)sim.top.earliest_end_here(sim.cells.steps, sim.cells.n_cells),
                                    (double)sim.first_half_too_much};
            mpi::max_over_ranks(over_ranks, 3);
            sim.top.take_fastest_mesh_speed(over_ranks[0]);

            // redo 1st half of fluxes with limiter if a cell loses too much (still at the sync of START)
            if (over_ranks[2] > 0.0) redo_fluxes_with_limiter(sim, timesteps::Half::first, of_sync.with_faces);

            // go to next sync
            sim.sync = sim.top.sync_at((int)-over_ranks[1]);

            // AGN switched on: end steps that are longer than their new CFL step at this sync
            if (sim.sources.agn_switched_on() && !sim.sync.ends_top_step) {
                end_steps_longer_than_their_cfl_step(sim.parameters,
                                                     sim.mesh,
                                                     sim.ghosts,
                                                     sim.domain,
                                                     sim.sources,
                                                     sim.turbulence,
                                                     sim.signals,
                                                     sim.sync,
                                                     sim.top,
                                                     sim.cells);
            }

            // return cells whose step ends at this sync
            return sim.top.active_cells(sim.sync, sim.mesh.pointers(), sim.cells.steps);
        }

        // end steps longer than their CFL step at this sync
        void end_steps_longer_than_their_cfl_step(const params::RunParameters&  parameters,
                                                  const mesh::Mesh&             mesh,
                                                  ghosts::Ghosts&               ghosts,
                                                  const domain::Domain&         domain,
                                                  const astro::Sources&         sources,
                                                  const turbulence::Turbulence& turbulence,
                                                  signals::Signals&             signals,
                                                  const timesteps::Sync&        sync,
                                                  timesteps::TopStep&           top,
                                                  cells::Cells&                 cells) {

            // CFL steps of all cells
            const mesh::MeshPointers on_mesh = mesh.pointers();
            find_cfl_steps(parameters,
                           mesh::every_cell(on_mesh),
                           mesh,
                           sources,
                           turbulence,
                           top.longest_step_that_matters(sync, parameters.time_end),
                           domain,
                           top.drift_margin(sync),
                           signals,
                           cells);

            // end steps longer than that
            top.end_steps_longer_than(cells.cfl_step.data(), sync, on_mesh, ghosts, cells.steps);
        }

    } // namespace

    /* ---- helpers for MESH ---- */

    namespace {

        // MESH: move seeds, build around active cells (or whole mesh at end of top step)
        void move_mesh(simulation::Simulation& sim, mesh::CellList& active, device::Array<Vec>& seeds) {

            // return for static mesh
            if constexpr (!config::moving_mesh) return;
            const timers::Scope timer("MESH");

            // inside a top step (individual timesteps): build around active cells only
            if (config::individual_timesteps && !sim.sync.ends_top_step) {
                active = build_around_active_cells(
                    sim.sync, sim.top, sim.domain, sim.ghosts, sim.mesh, active, seeds, sim.cells);
                return;
            }

            // move seeds of active cells
            cells::move_seeds(sim.cells, active, sim.top.pointers(sim.sync, sim.cells.steps));

            // return if not end of top step
            if (!sim.sync.ends_top_step) return;

            // cut domain again if ranks are unbalanced
            double imbalance_before = 0.0;
            bool   bound            = false;
            {
                const timers::Scope timer("CUTS");
                imbalance_before =
                    cut_again_if_unbalanced(sim.domain, sim.cells, sim.parameters.most_cells_per_rank, bound);
            }

            // move cells to their owners
            {
                const timers::Scope timer("MIGRATE");
                cells::move_to_owners(sim.cells, sim.domain);
            }

            // print imbalance before and after new cuts
            if (imbalance_before > 0.0) {
                logging::print_labelled("DECOMP",
                                        "Rebalanced at t = %g. Imbalance %.2f -> %.2f, cells %.2f times the mean%s",
                                        sim.sync.time,
                                        imbalance_before,
                                        imbalance_of_ranks(sim.cells),
                                        domain::imbalance(sim.cells.n_cells),
                                        bound ? " (most_cells_per_rank bound)" : "");
            }

            // sort cells along the curve
            {
                const timers::Scope timer("ORDER");
                cells::sort_along_curve(sim.cells);
            }

            // build whole mesh
            {
                const timers::Scope timer("BUILD");
                sim.mesh.build(sim.cells.position.data(), sim.cells.n_cells, sim.domain, sim.ghosts);
            }

            // make room for ghost cells, all cells are active
            const mesh::MeshPointers on_mesh = sim.mesh.pointers();
            cells::make_room_for(sim.cells, sim.cells.n_cells, on_mesh.n_ghost_cells);
            active = mesh::every_cell(on_mesh);

            // copy all fields to ghost cells
            {
                const timers::Scope timer("GHOST_CELLS");
                cells::copy_everything_to_ghost_cells(sim.cells, sim.ghosts);
            }
        }

        // cut domain again if ranks are unbalanced (returns imbalance before, 0 if no new cuts)
        double cut_again_if_unbalanced(domain::Domain& domain, cells::Cells& cells, long long most_cells, bool& bound) {

            if constexpr (config::individual_timesteps) { // balance work of cells in the top step
                device::Array<long> work("integrator: work of the cells in the top step", cells.n_cells);
                timesteps::work_of_cells(cells.steps, cells.n_cells, work.data());
                if (!domain::is_unbalanced_by_work(work.data(), cells.n_cells)) return 0.0;
                const double before = domain::imbalance_by_work(work.data(), cells.n_cells);
                bound               = domain.cut_by_work(cells.position.data(), work.data(), cells.n_cells, most_cells);
                return before;
            } else { // balance number of cells
                if (!domain::is_unbalanced(cells.n_cells)) return 0.0;
                const double before = domain::imbalance(cells.n_cells);
                domain.cut_by_number_of_cells(cells.position.data(), cells.n_cells);
                return before;
            }
        }

        // calc imbalance of ranks (same measure as cut_again_if_unbalanced)
        double imbalance_of_ranks(const cells::Cells& cells) {

            if constexpr (config::individual_timesteps) { // by work of cells in the top step
                device::Array<long> work("integrator: work of the cells in the top step", cells.n_cells);
                timesteps::work_of_cells(cells.steps, cells.n_cells, work.data());
                return domain::imbalance_by_work(work.data(), cells.n_cells);
            } else { // by number of cells
                return domain::imbalance(cells.n_cells);
            }
        }

        // build ending cells and their neighbours (so all faces that open or close are in the mesh)
        mesh::CellList build_around_active_cells(const timesteps::Sync& sync,
                                                 timesteps::TopStep&    top,
                                                 const domain::Domain&  domain,
                                                 ghosts::Ghosts&        ghosts,
                                                 mesh::Mesh&            mesh,
                                                 const mesh::CellList&  ending,
                                                 device::Array<Vec>&    seeds,
                                                 cells::Cells&          cells) {

            // forget faces, find seeds at sync
            const timers::Scope timer("BUILD_AROUND_ACTIVE");
            const double        drift_margin = top.drift_margin(sync);
            mesh.forget_faces();
            find_seeds_at_sync(sync, top, mesh, seeds, cells);

            // build ending cells
            build_cells_of_list(ending, sync, top, drift_margin, domain, ghosts, mesh, seeds, cells);

            // build their neighbours not built yet
            mesh::CellList neighbours;
            {
                const timers::Scope timer("NEIGHBOURS");
                neighbours = mesh.neighbours_not_built(ending, ghosts);
            }
            build_cells_of_list(neighbours, sync, top, drift_margin, domain, ghosts, mesh, seeds, cells);

            // move seeds of ending cells
            cells::move_seeds(cells, ending, top.pointers(sync, cells.steps));
            return ending;
        }

        // build cells of list (new ghost cells get their values and seeds)
        void build_cells_of_list(const mesh::CellList&     list,
                                 const timesteps::Sync&    sync,
                                 const timesteps::TopStep& top,
                                 double                    drift_margin,
                                 const domain::Domain&     domain,
                                 ghosts::Ghosts&           ghosts,
                                 mesh::Mesh&               mesh,
                                 device::Array<Vec>&       seeds,
                                 cells::Cells&             cells) {

            // build cells
            const int ghost_cells_before = mesh.pointers().n_ghost_cells;
            {
                const timers::Scope timer("BUILD_LIST");
                mesh.build_list(seeds.data(), cells.n_cells, list, domain, drift_margin, ghosts);
            }
            const int n_ghost_cells = mesh.pointers().n_ghost_cells;

            // make room for new ghost cells and copy all fields to them
            const timers::Scope timer("GHOST_CELLS");
            cells::make_room_for(cells, cells.n_cells, n_ghost_cells);
            cells::copy_everything_to_new_ghost_cells(cells, ghosts);

            // find seeds again if there are new ghost cells
            if (n_ghost_cells > ghost_cells_before) find_seeds_at_sync(sync, top, mesh, seeds, cells);
        }

        // find seeds of cells and ghost cells at sync
        void find_seeds_at_sync(const timesteps::Sync&    sync,
                                const timesteps::TopStep& top,
                                const mesh::Mesh&         mesh,
                                device::Array<Vec>&       seeds,
                                cells::Cells&             cells) {

            const int n_ghost_cells = mesh.pointers().n_ghost_cells;
            seeds.grow_to_at_least(cells.n_cells + n_ghost_cells);
            cells::seeds_at_sync(cells, n_ghost_cells, top.pointers(sync, cells.steps), seeds.data());
        }

    } // namespace

    /* ---- helpers for FINISH ---- */

    namespace {

        // FINISH: 2nd half of fluxes, then new primvars and 2nd half of sources of active cells
        void end_steps(simulation::Simulation& sim, CellsOfSync& of_sync) {

            // find cells with fluxes at sync
            const timers::Scope      timer("FINISH");
            const mesh::MeshPointers on_mesh = sim.mesh.pointers();
            {
                const timers::Scope timer("FACES_AT_SYNC");
                of_sync.with_faces =
                    sim.top.cells_with_faces_at_sync(sim.sync, of_sync.active, on_mesh, sim.cells.steps);
            }

            // primvars and conserved vars
            const gas::PrimitivePointers state     = cells::primitive_of(sim.cells);
            const gas::ConservedPointers conserved = cells::conserved_of(sim.cells);

            // 2nd half of fluxes (cells in the middle of their step only change conserved vars)
            {
                const timers::Scope timer("FLUX");
                apply_limited_fluxes(sim, timesteps::Half::second, of_sync.with_faces);
            }

            // convert conserved vars of active cells into primvars, count thermal floor
            {
                const timers::Scope            timer("CONS_TO_PRIM");
                const hydro::ThermalFloorCount floored = hydro::primitive_from_conserved(
                    of_sync.active, on_mesh, conserved, sim.sources.lowest_specific_energy(), state);
                sim.floored_cells += floored.cells;
                sim.floor_energy += floored.energy;
            }

            // 2nd half of sources
            {
                const timers::Scope          timer("SOURCES");
                const timesteps::SourceTimes time = sim.top.times_of_sources(
                    timesteps::Half::second, of_sync.active, sim.cells.steps, sim.cells.source_clock.data());
                sim.gravity_static.apply_half(time, of_sync.active, sim.cells.position.data(), state);
                sim.sources.apply_second_half(time, of_sync.active, sim.cells.position.data(), state);
                sim.turbulence.apply_half(time,
                                          of_sync.active,
                                          sim.cells.position.data(),
                                          on_mesh.volume,
                                          state,
                                          sim.sources.lowest_specific_energy());
            }
            if constexpr (config::turbulence) {
                if (sim.sync.ends_top_step) {
                    const timers::Scope timer("TURBULENCE");
                    sim.turbulence.end_top_step(
                        sim.top.length_of_this_top_step(), state, on_mesh, sim.sources.lowest_specific_energy());
                }
            }

            // stop run if a cell is unphysical
            {
                const timers::Scope timer("UNPHYS_CHECK");
                hydro::stop_if_unphysical(of_sync.active, state, conserved);
            }
        }

    } // namespace

    /* ---- helpers for fluxes with limiter ---- */

    namespace {

        // apply fluxes, redo them with limiter if a cell on any rank loses too much (1st half decides at TIME)
        void apply_limited_fluxes(simulation::Simulation& sim, timesteps::Half half, const mesh::CellList& with_faces) {

            if (mpi::sum_over_ranks(try_fluxes(sim, half, with_faces)) > 0)
                redo_fluxes_with_limiter(sim, half, with_faces);
        }

        // apply fluxes without limiter after a backup (returns cells that lose too much)
        long long try_fluxes(simulation::Simulation& sim, timesteps::Half half, const mesh::CellList& with_faces) {

            // backup conserved vars
            sim.cells.conserved_backup.grow_to_at_least(with_faces.n);
            hydro::save_conserved(with_faces, cells::conserved_of(sim.cells), sim.cells.conserved_backup.data());

            // fluxes without limiter (gives mass losses)
            const hydro::FluxCount count = fluxes_of_half(sim, half, with_faces, nullptr, sim.cells.mass_loss.data());

            // count faces and passes
            sim.fluxes += count.faces;
            sim.flux_passes++;

            // return cells that lose too much
            return hydro::count_too_much_mass_loss(with_faces, sim.cells.step_mass.data(), sim.cells.mass_loss.data());
        }

        // redo fluxes from the backup with limiter (faces were counted by the try)
        void redo_fluxes_with_limiter(simulation::Simulation& sim,
                                      timesteps::Half         half,
                                      const mesh::CellList&   with_faces) {

            // restore conserved vars, copy mass losses to ghost cells
            hydro::restore_conserved(with_faces, sim.cells.conserved_backup.data(), cells::conserved_of(sim.cells));
            cells::copy_mass_loss_to_ghost_cells(sim.cells, sim.ghosts);

            // fluxes with limiter
            const hydro::FluxCount count = fluxes_of_half(sim, half, with_faces, sim.cells.mass_loss.data(), nullptr);

            // count limited fluxes and passes
            sim.limited_fluxes += count.limited;
            sim.redone_passes++;
        }

        // apply fluxes of a half step
        hydro::FluxCount fluxes_of_half(simulation::Simulation& sim,
                                        timesteps::Half         half,
                                        const mesh::CellList&   with_faces,
                                        const double*           limit_by,
                                        double*                 mass_loss_out) {

            return hydro::apply_fluxes(with_faces,
                                       sim.mesh.pointers(),
                                       cells::primitive_of(sim.cells),
                                       cells::gradients_of(sim.cells),
                                       sim.cells.mesh_velocity.data(),
                                       sim.top.pointers(sim.sync, sim.cells.steps),
                                       half,
                                       sim.sources.lowest_specific_energy(),
                                       sim.cells.step_mass.data(),
                                       limit_by,
                                       mass_loss_out,
                                       cells::conserved_of(sim.cells));
        }

    } // namespace

    /* ---- helpers for end of top step ---- */

    namespace {

        // print fluxes and thermal floors of the top step (as Arepo's FLUX line)
        void print_limited_fluxes(simulation::Simulation& sim) {

            // sum over ranks
            long long number[3] = {sim.fluxes, sim.limited_fluxes, sim.floored_cells};
            mpi::sum_over_ranks(number, 3);
            const double added = mpi::sum_over_ranks(sim.floor_energy);

            // print
            logging::print("HYDRO: %lld fluxes over faces, %lld of them limited (fraction %g; %d of %d halves done "
                           "again); %lld cells with negative thermal energy set to zero, adding %g",
                           number[0],
                           number[1],
                           (double)number[1] / ((double)number[0] + 1e-30),
                           sim.redone_passes,
                           sim.flux_passes,
                           number[2],
                           added);

            // reset counters
            sim.flux_passes    = 0;
            sim.redone_passes  = 0;
            sim.fluxes         = 0;
            sim.limited_fluxes = 0;
            sim.floored_cells  = 0;
            sim.floor_energy   = 0.0;
        }

        // OUTPUT: write snapshot at end of top step if due (or at time_end)
        void write_snapshot_if_due(simulation::Simulation& sim) {

            // return if not end of top step or not due
            const params::RunParameters& parameters = sim.parameters;
            const bool reached = sim.sync.time >= sim.snapshots.next_time || sim.sync.time >= parameters.time_end;
            if (!sim.sync.ends_top_step || !reached) return;

            // write profile (PROFILING)
            const timers::Scope timer("IO_SNAPSHOT");
            if constexpr (config::profiling) {
                io::write_profile(parameters.output_directory, sim.profile, profile::profile_of_run());
            }

            // write snapshot
            if (parameters.write_snapshots)
                io::write_snapshot(parameters.output_directory,
                                   sim.snapshots.number,
                                   sim.sync.time,
                                   sim.step,
                                   parameters.astro.units,
                                   sim.turbulence.kept(),
                                   sim.cells,
                                   sim.mesh.pointers(),
                                   sim.ghosts.pointers(),
                                   sim.top.pointers(sim.sync, sim.cells.steps));

            // next snapshot
            sim.snapshots.number++;
            sim.snapshots.next_time += parameters.output_dt;
        }

    } // namespace

} // namespace integrator
