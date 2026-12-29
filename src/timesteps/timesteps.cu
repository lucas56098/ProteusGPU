//  Timesteps module: implementation of timesteps.h

#include "timesteps/timesteps.h"

#include "logging/logging.h"
#include "mpi/mpi.h"
#include "timers/timers.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace timesteps {

    /* ---- constants and helpers ---- */

    namespace {

        constexpr int    TOP_STEP_CANDIDATES = 17;        // lengths tried for a top step (least work per time wins)
        constexpr double ROUNDING_OF_A_MOVE  = 0x1p-50;   // max change of a seed distance by rounding one move

        // stores the lengths a top step may take
        struct TopStepCandidates {
            double length[TOP_STEP_CANDIDATES];
        };

        // stores the work of each length (in half cell steps, a whole number)
        struct WorkOfCandidates {
            long long half_cell_steps[TOP_STEP_CANDIDATES];
        };

        // helpers (defined at end of file)
        double length_of_top_step(const mesh::CellList& cells, const double* cfl_step);
        TopStepCandidates candidates_up_to(double longest, double smallest_cfl_step);
        WorkOfCandidates work_of_candidates(const mesh::CellList&    cells,
                                            const double*            cfl_step,
                                            const TopStepCandidates& candidates);
        HD int bin_for_step(double top_length, double step);
        void needs_from_cfl_steps(const mesh::CellList& active,
                                  const double*         cfl_step,
                                  double                top_length,
                                  CellSteps&            steps);
        void limit_needs_by_face_neighbours(const mesh::CellList&     active,
                                            const mesh::MeshPointers& mesh,
                                            ghosts::Ghosts&           ghosts,
                                            device::Array<int>&       next_need,
                                            CellSteps&                steps);
        void steps_from_needs(const mesh::CellList& active, int tick, CellSteps& steps);
        void print_top_step(const TopStep&   top,
                            const Sync&      sync,
                            int              step,
                            double           seconds_left,
                            const CellSteps& steps,
                            int              n_cells);
        BinRange bins_of(const mesh::CellList& list, const CellSteps& steps);
        void print_fluxes(Half half, const BinRange& bins);
        std::string text_of_bins(const BinRange& bins);

        // get ticks of a step of bin
        HD int ticks_of_bin(int bin) {
            return TICKS_PER_TOP_STEP >> bin;
        }

    } // namespace

    /* ---- syncs and steps ---- */

    // get first sync (all cells begin their first step)
    Sync first_sync(double start_time) {
        return Sync{0, start_time, true};
    }

    /* ---- top step ---- */

    // START: begin a new top step if needed, then the steps of the active cells
    void TopStep::begin_steps(const mesh::CellList&     active,
                              const double*             cfl_step,
                              double                    stop_time,
                              const mesh::MeshPointers& mesh,
                              ghosts::Ghosts&           ghosts,
                              Sync&                     sync,
                              CellSteps&                steps) {

        // begin a new top step (cut at stop_time)
        if (sync.ends_top_step) {
            const double length = length_of_top_step(active, cfl_step);
            // a top step that would end within round-off before stop_time ends there, not one tiny step short of it
            const bool cut     = sync.time + length > stop_time - 1e-12 * length;
            start_time         = sync.time;
            this->length       = cut ? stop_time - sync.time : length;
            end_time           = cut ? stop_time : sync.time + length;
            tick_length        = std::ldexp(this->length, -FINEST_BIN);
            n_syncs            = 0;
            n_cell_steps       = 0;
            fastest_mesh_speed = 0.0;
            sync.tick          = 0;
        }
        n_cell_steps += active.n;

        // steps of the active cells (from CFL steps, limited by neighbours)
        if constexpr (config::individual_timesteps) {
            if (!active.is_every_cell()) ghosts.find_active_cells(steps.end.data(), sync.tick);
            needs_from_cfl_steps(active, cfl_step, this->length, steps);
            limit_needs_by_face_neighbours(active, mesh, ghosts, next_need, steps);
            steps_from_needs(active, sync.tick, steps);
            ghosts.copy_active_to_ghost_cells(
                active.is_every_cell(), mesh.n_cells, [&](auto function) { for_each_field(steps, function); });
        }
    }

    // get longest CFL step that matters (longer ones give the same steps)
    double TopStep::longest_step_that_matters(const Sync& sync, double stop_time) const {
        return 4.0 * (sync.ends_top_step ? stop_time - sync.time : length);
    }

    // TIME: get earliest step end on this rank
    int TopStep::earliest_end_here(const CellSteps& steps, int n_cells) const {

        if constexpr (!config::individual_timesteps) {
            return TICKS_PER_TOP_STEP;
        } else {
            const int* end = steps.end.data();
            return (n_cells > 0) ? device::min(n_cells, [=] HD(long cell) { return end[cell]; }) : TICKS_PER_TOP_STEP;
        }
    }

    // get sync at a tick
    Sync TopStep::sync_at(int tick) const {

        const bool   ends_top_step = (tick == TICKS_PER_TOP_STEP);
        const double time          = ends_top_step ? end_time : start_time + (double)tick * tick_length;
        return Sync{tick, time, ends_top_step};
    }

    // get active cells (cells whose step ends now)
    mesh::CellList TopStep::active_cells(const Sync& sync, const mesh::MeshPointers& mesh, const CellSteps& steps) {

        // top step end: all cells
        n_syncs++;
        if (sync.ends_top_step) return mesh::every_cell(mesh);

        // else cells whose step ends now
        active.grow_to_at_least(mesh.n_cells);
        int*       list     = active.data();
        const int* end      = steps.end.data();
        const int  tick     = sync.tick;
        const int  n_active = device::indices_where(mesh.n_cells, [=] HD(int cell) { return end[cell] == tick; }, list);
        return mesh::CellList{n_active, list};
    }

    // end steps that are too long now (after a source switched on)
    void TopStep::end_steps_longer_than(const double*             cfl_step,
                                        const Sync&               sync,
                                        const mesh::MeshPointers& mesh,
                                        ghosts::Ghosts&           ghosts,
                                        CellSteps&                steps) {

        if constexpr (!config::individual_timesteps) return;

        // end steps that are too long (planned end stays, as the faces opened with it)
        active.grow_to_at_least(mesh.n_cells);
        int*         ended       = active.data();
        int*         end         = steps.end.data();
        const int*   start       = steps.start.data();
        const int    tick        = sync.tick;
        const double tick_length = this->tick_length;
        const auto   too_long    = [=] HD(int cell) {
            return end[cell] > tick && (double)(end[cell] - start[cell]) * tick_length > cfl_step[cell] * (1.0 + 1e-12);
        };
        const int n_ended = device::indices_where(mesh.n_cells, too_long, ended);
        device::parallel_for(n_ended, [=] HD(long i) { end[ended[i]] = tick; });

        // copy ends to ghost cells and log
        const long long all = mpi::sum_over_ranks((long long)n_ended);
        if (all == 0) return;
        ghosts.copy_to_ghost_cells(mesh.n_cells, [&](auto function) { function(steps.end); });
        logging::print("TIMESTEPS: a source switched on at t = %.10g, %lld cells end their step now", sync.time, all);
    }

    // get cells with fluxes at this sync (active cells and their neighbours)
    mesh::CellList TopStep::cells_with_faces_at_sync(const Sync&               sync,
                                                     const mesh::CellList&     active,
                                                     const mesh::MeshPointers& mesh,
                                                     const CellSteps&          steps) {

        // all cells active: return all cells
        if (active.n == mesh.n_cells) return mesh::every_cell(mesh);

        // mark active cells and their face neighbours
        has_faces.grow_to_at_least(mesh.n_cells);
        with_faces.grow_to_at_least(mesh.n_cells);
        has_faces.fill(false);

        bool*      marked = has_faces.data();
        const int* end    = steps.end.data();
        const int  tick   = sync.tick;
        device::parallel_for(active.n, [=] HD(long i) {
            const int cell = active[(int)i];
            marked[cell]   = true;
            for (int face = mesh.first_face[cell]; face < mesh.first_face[cell] + mesh.n_faces[cell]; face++) {
                if (mesh.neighbour[face] < mesh.n_cells) marked[mesh.neighbour[face]] = true;
            }
        });

        // mark cells next to active ghost cells
        if constexpr (config::moving_mesh) { // only cells built at this sync have faces, so few are looked at
            device::parallel_for(mesh.n_cells, [=] HD(long cell) {
                for (int face = mesh.first_face[cell]; face < mesh.first_face[cell] + mesh.n_faces[cell]; face++) {
                    if (mesh.neighbour[face] >= mesh.n_cells && end[mesh.neighbour[face]] == tick) marked[cell] = true;
                }
            });
        } else {
            device::parallel_for(mesh.n_ghost_cells, [=] HD(long ghost_cell) {
                if (end[mesh.n_cells + ghost_cell] != tick) return;
                for (int i = mesh.first_cell_next_to_ghost_cell[ghost_cell];
                     i < mesh.first_cell_next_to_ghost_cell[ghost_cell + 1];
                     i++)
                    marked[mesh.cell_next_to_ghost_cell[i]] = true;
            });
        }

        // return marked cells
        const int n_marked =
            device::indices_where(mesh.n_cells, [=] HD(int cell) { return marked[cell]; }, with_faces.data());
        return mesh::CellList{n_marked, with_faces.data()};
    }

    // remember fastest mesh speed of active cells (this rank)
    void TopStep::remember_fastest_mesh_speed(const mesh::CellList& active, const Vec* mesh_velocity) {
        fastest_here =
            (active.n > 0)
                ? device::max(active.n, [=] HD(long i) { return sqrt(norm2(mesh_velocity[active[(int)i]])); })
                : 0.0;
    }

    // take fastest mesh speed over all ranks
    void TopStep::take_fastest_mesh_speed(double over_ranks) {
        fastest_mesh_speed = std::max(fastest_mesh_speed, over_ranks);
    }

    // get max distance a seed moved in this top step (+ rounding, a seed moves at most once per sync)
    double TopStep::drift_margin(const Sync& sync) const {

        const double since_start_of_top_step = (double)sync.tick * tick_length;
        return fastest_mesh_speed * since_start_of_top_step * (1.0 + 1e-12) + (double)n_syncs * ROUNDING_OF_A_MOVE;
    }

    // get source times of active cells for this half
    SourceTimes TopStep::times_of_sources(Half                  half,
                                          const mesh::CellList& active,
                                          const CellSteps&      steps,
                                          double*               source_clock) {

        if constexpr (!config::has_sources || !config::individual_timesteps) { // half of the top step for all
            return SourceTimes{nullptr, 0.5 * length};
        } else { // per cell: from the source clock to the middle / end of its step
            const int* start       = steps.start.data();
            const int* planned_end = steps.planned_end.data();
            const int* end         = steps.end.data();
            source_time.grow_to_at_least(steps.end.size());
            double*      clock       = source_clock;
            double*      time        = source_time.data();
            const double tick_length = this->tick_length;
            const bool   first       = (half == Half::first);
            device::parallel_for(active.n, [=] HD(long i) {
                const int cell = active[(int)i];

                if (first && start[cell] == 0) clock[cell] = 0.0;
                const double target =
                    first ? start[cell] + 0.5 * (double)(planned_end[cell] - start[cell]) : (double)end[cell];
                const bool moves = target > clock[cell];
                time[cell]       = moves ? (target - clock[cell]) * tick_length : 0.0;
                clock[cell]      = moves ? target : clock[cell];
            });
            return SourceTimes{time, 0.0};
        }
    }

    // get pointers for GPU kernels
    StepPointers TopStep::pointers(const Sync& sync, const CellSteps& steps) const {
        return StepPointers{sync.tick, tick_length, steps.start.data(), steps.planned_end.data(), steps.end.data()};
    }

    // START in log: top step, then 1st halves of fluxes
    void TopStep::print_begin_of_steps(const Sync&               sync,
                                       int                       step,
                                       double                    seconds_left,
                                       const mesh::MeshPointers& mesh,
                                       const mesh::CellList&     active,
                                       const CellSteps&          steps) {

        const timers::Scope timer("LOG");
        if (sync.ends_top_step) {
            print_top_step(*this, sync, step, seconds_left, steps, mesh.n_cells);
        } else {
            logging::print("%s", "");
        }
        bins_that_begin = bins_of(active, steps);
        print_fluxes(Half::first, bins_that_begin);
    }

    // TIME in log: sync and its active cells
    void TopStep::print_sync(const Sync& sync, const mesh::CellList& active, const CellSteps& steps) {
        if constexpr (!config::individual_timesteps) return;

        const timers::Scope timer("LOG");
        bins_that_end    = bins_of(active, steps);
        const int finest = bins_that_begin.finest;
        logging::print_labelled("SIM",
                                "Sync %d/%d  t = %g (active: bin %s, %lld cells)",
                                sync.tick >> (FINEST_BIN - finest),
                                1 << finest,
                                sync.time,
                                text_of_bins(bins_that_end).c_str(),
                                mpi::sum_over_ranks((long long)active.n));
    }

    // FINISH in log: 2nd halves of fluxes
    void TopStep::print_end_of_steps() const {
        const timers::Scope timer("LOG");
        print_fluxes(Half::second, bins_that_end);
    }

    // print cells per bin (all ranks)
    void TopStep::print_cells_per_bin(const CellSteps& steps, int n_cells) const {

        if constexpr (!config::individual_timesteps) return;

        // count bin after bin up to the finest used (so no atomics are needed)
        const int* bin    = steps.bin.data();
        const int  finest = mpi::max_over_ranks(device::max(n_cells, [=] HD(long cell) { return bin[cell]; }));
        long long  counts[FINEST_BIN + 1] = {};
        for (int b = 0; b <= finest; b++)
            counts[b] = device::sum(n_cells, [=] HD(long cell) { return (long long)(bin[cell] == b); });
        mpi::sum_over_ranks(counts, finest + 1);

        // print counts
        char per_bin[32 * (FINEST_BIN + 1)] = "";
        int  written                        = 0;
        for (int b = 0; b <= finest; b++)
            written += snprintf(
                per_bin + written, sizeof(per_bin) - written, " %d: %lld%s", b, counts[b], (b < finest) ? " " : "");
        logging::print("TIMESTEPS: cells per bin%s\n", per_bin);
    }

    // print syncs and mean steps per cell (all ranks)
    void TopStep::print_syncs_and_steps(int n_cells) const {

        if constexpr (!config::individual_timesteps) return;

        const timers::Scope timer("LOG");
        const long long     steps_of_cells = mpi::sum_over_ranks(n_cell_steps);
        const long long     all_cells      = mpi::sum_over_ranks((long long)n_cells);
        logging::print(
            "\nTIMESTEPS: %d syncs, %.4g steps per cell", n_syncs, (double)steps_of_cells / (double)all_cells);
    }

    /* ---- work ---- */

    // get work of each cell in this top step (for load balancing)
    void work_of_cells(const CellSteps& steps, int n_cells, long* work) {

        const int* bin = steps.bin.data();
        device::parallel_for(n_cells, [=] HD(long cell) { work[cell] = 2 * (1l << bin[cell]) + 1; });
    }

    /* ---- helpers ---- */

    namespace {

        // choose length of the top step
        double length_of_top_step(const mesh::CellList& cells, const double* cfl_step) {

            // smallest CFL step over all ranks
            const auto   cfl_step_of = [=] HD(long i) { return cfl_step[cells[(int)i]]; };
            const double smallest    = mpi::min_over_ranks(device::min(cells.n, cfl_step_of));
            if constexpr (!config::individual_timesteps) { // one bin: smallest CFL step
                return smallest;
            } else { // individual timesteps: try candidates
                const double            largest = mpi::max_over_ranks(device::max(cells.n, cfl_step_of));
                const double            longest = std::min(largest, std::ldexp(smallest, FINEST_BIN - BINS_KEPT_FREE));
                const TopStepCandidates candidates = candidates_up_to(longest, smallest);
                WorkOfCandidates        work       = work_of_candidates(cells, cfl_step, candidates);
                mpi::sum_over_ranks(work.half_cell_steps, TOP_STEP_CANDIDATES);

                // find candidate with least work per time
                int best = 0;
                for (int c = 1; c < TOP_STEP_CANDIDATES; c++) {
                    const double per_time      = (double)work.half_cell_steps[c] / candidates.length[c];
                    const double best_per_time = (double)work.half_cell_steps[best] / candidates.length[best];
                    if (per_time < best_per_time) best = c;
                }
                return candidates.length[best];
            }
        }

        // get candidate lengths (from longest down to half of it)
        TopStepCandidates candidates_up_to(double longest, double smallest_cfl_step) {

            // evenly in the logarithm
            TopStepCandidates candidates;
            for (int c = 0; c < TOP_STEP_CANDIDATES - 1; c++)
                candidates.length[c] = longest * std::exp2(-(double)c / (TOP_STEP_CANDIDATES - 1));

            // last one fits the smallest CFL step exactly
            const int doublings = std::max(0, (int)std::floor(std::log2(longest / smallest_cfl_step)));
            candidates.length[TOP_STEP_CANDIDATES - 1] = std::ldexp(smallest_cfl_step, doublings);
            return candidates;
        }

        // get work of each candidate (in half cell steps)
        WorkOfCandidates work_of_candidates(const mesh::CellList&    cells,
                                            const double*            cfl_step,
                                            const TopStepCandidates& candidates) {
            return device::reduce(
                cells.n,
                WorkOfCandidates{},
                [=] HD(long i) {
                    WorkOfCandidates work;
                    for (int c = 0; c < TOP_STEP_CANDIDATES; c++) {
                        const int bin           = bin_for_step(candidates.length[c], cfl_step[cells[(int)i]]);
                        work.half_cell_steps[c] = 2 * (1ll << bin) + 1;
                    }
                    return work;
                },
                [] HD(const WorkOfCandidates& a, const WorkOfCandidates& b) {
                    WorkOfCandidates sum;
                    for (int c = 0; c < TOP_STEP_CANDIDATES; c++)
                        sum.half_cell_steps[c] = a.half_cell_steps[c] + b.half_cell_steps[c];
                    return sum;
                });
        }

        // get coarsest bin whose step fits (FINEST_BIN + 1 for none)
        HD int bin_for_step(double top_length, double step) {

            int bin = 0;
            while (bin <= FINEST_BIN && !(ldexp(top_length, -bin) <= step))
                bin++;
            return bin;
        }

        // get largest needed bin of the face neighbours (skip tiny faces)
        HD int largest_need_of_face_neighbours(const mesh::MeshPointers& mesh, const int* needed_bin, int cell) {

            const double negligible = mesh::negligible_area_of(mesh, cell);
            int          largest    = 0;
            for (int face = mesh.first_face[cell]; face < mesh.first_face[cell] + mesh.n_faces[cell]; face++) {
                if (mesh.area[face] <= negligible) continue;
                const int need = needed_bin[mesh.neighbour[face]];
                largest        = (need > largest) ? need : largest;
            }
            return largest;
        }

        // get bin of a step starting at tick (finer than needed if the tick does not fit)
        HD int bin_starting_at(int tick, int needed_bin) {

            int bin = needed_bin;
            while (tick % ticks_of_bin(bin) != 0)
                bin++;
            return bin;
        }

        // set needed bins from CFL steps (stops run if a step is too short)
        void needs_from_cfl_steps(const mesh::CellList& active,
                                  const double*         cfl_step,
                                  double                top_length,
                                  CellSteps&            steps) {

            // bin of each CFL step
            int* needed_bin = steps.needed_bin.data();
            device::parallel_for(active.n, [=] HD(long i) {
                const int cell = active[(int)i];

                needed_bin[cell] = bin_for_step(top_length, cfl_step[cell]);
            });

            // stop run if a step is too short
            const long long too_fine =
                device::sum(active.n, [=] HD(long i) { return (long long)(needed_bin[active[(int)i]] > FINEST_BIN); });
            if (too_fine > 0) {
                logging::stop_run("TIMESTEPS: %lld cells of this rank have a CFL step below the top step of %g / 2^%d, "
                                  "or one that is "
                                  "not a number; the run stops",
                                  too_fine,
                                  top_length,
                                  FINEST_BIN);
            }
        }

        // limit needed bins by neighbours (at most one bin coarser than any neighbour)
        void limit_needs_by_face_neighbours(const mesh::CellList&     active,
                                            const mesh::MeshPointers& mesh,
                                            ghosts::Ghosts&           ghosts,
                                            device::Array<int>&       next_need,
                                            CellSteps&                steps) {
            next_need.grow_to_at_least(active.n);
            int* next       = next_need.data();
            int* needed_bin = steps.needed_bin.data();

            // one sweep: need >= largest neighbour need - 1 (returns number of changes)
            const auto sweep = [&]() {
                ghosts.copy_active_to_ghost_cells(
                    active.is_every_cell(), mesh.n_cells, [&](auto function) { function(steps.needed_bin); });
                device::parallel_for(active.n, [=] HD(long i) {
                    const int cell    = active[(int)i];
                    const int limited = largest_need_of_face_neighbours(mesh, needed_bin, cell) - 1;
                    next[i]           = (limited > needed_bin[cell]) ? limited : needed_bin[cell];
                });
                const long long changed = device::sum(
                    active.n, [=] HD(long i) { return (long long)(next[i] != needed_bin[active[(int)i]]); });
                device::parallel_for(active.n, [=] HD(long i) { needed_bin[active[(int)i]] = next[i]; });
                return changed;
            };

            // sweep until nothing changes (check all ranks every 2nd sweep)
            long long n_changed = 1;
            while (n_changed > 0) {
                sweep();
                n_changed = mpi::sum_over_ranks(sweep());
            }
        }

        // set steps of active cells from their needed bins
        void steps_from_needs(const mesh::CellList& active, int tick, CellSteps& steps) {

            int*       bin         = steps.bin.data();
            int*       start       = steps.start.data();
            int*       planned_end = steps.planned_end.data();
            int*       end         = steps.end.data();
            const int* needed_bin  = steps.needed_bin.data();
            device::parallel_for(active.n, [=] HD(long i) {
                const int cell = active[(int)i];

                bin[cell]         = bin_starting_at(tick, needed_bin[cell]);
                start[cell]       = tick;
                planned_end[cell] = tick + ticks_of_bin(bin[cell]);
                end[cell]         = planned_end[cell];
            });
        }

        // print top step line
        void print_top_step(const TopStep&   top,
                            const Sync&      sync,
                            int              step,
                            double           seconds_left,
                            const CellSteps& steps,
                            int              n_cells) {
            const std::string eta = logging::hours_minutes_seconds(seconds_left);
            if constexpr (config::individual_timesteps) {
                logging::print("\n%s\n", LINE_BETWEEN_TOP_STEPS);
                logging::print("SIM: Top-Step %d  t = %g  dt = %g  ETA = %s",
                               step,
                               sync.time,
                               top.length_of_this_top_step(),
                               eta.c_str());
                top.print_cells_per_bin(steps, n_cells);
            } else {
                logging::print("\nSIM: Step %d  t = %g  dt = %g  ETA = %s",
                               step,
                               sync.time,
                               top.length_of_this_top_step(),
                               eta.c_str());
            }
        }

        // get coarsest and finest bin of the cells in list (all ranks)
        BinRange bins_of(const mesh::CellList& list, const CellSteps& steps) {

            if constexpr (!config::individual_timesteps) return BinRange{0, 0};

            // one reduction (coarsest as largest negative)
            const int* bin       = steps.bin.data();
            double     bounds[2] = {-(double)device::min(list.n, [=] HD(long i) { return bin[list[(int)i]]; }),
                                    (double)device::max(list.n, [=] HD(long i) { return bin[list[(int)i]]; })};
            mpi::max_over_ranks(bounds, 2);
            return BinRange{(int)-bounds[0], (int)bounds[1]};
        }

        // print flux line of a half
        void print_fluxes(Half half, const BinRange& bins) {

            const char* label = (half == Half::first) ? "START" : "FINISH";
            if constexpr (config::individual_timesteps) {
                logging::print_labelled(label, "Computed fluxes (bin %s)", text_of_bins(bins).c_str());
            } else {
                logging::print_labelled(label, "Computed fluxes");
            }
        }

        // write bins as text ("2" for one bin, "0-2" for several)
        std::string text_of_bins(const BinRange& bins) {

            if (bins.coarsest == bins.finest) return std::to_string(bins.finest);
            return std::to_string(bins.coarsest) + "-" + std::to_string(bins.finest);
        }

    } // namespace

} // namespace timesteps
