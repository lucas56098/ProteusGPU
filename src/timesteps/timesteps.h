#pragma once

//  Timesteps module:
//      - chooses the top step and the step of each cell
//      - finds the next sync (tick where steps end) and its active cells
//      - calculates the flux times of the faces and the times of the sources

#include "config/config.h"
#include "device/device.h"
#include "ghosts/ghosts.h"
#include "mesh/mesh.h"

namespace timesteps {

    constexpr int FINEST_BIN         = 29;   // top step has 2^FINEST_BIN ticks, bin b has steps of 2^-b top steps
    constexpr int TICKS_PER_TOP_STEP = 1 << FINEST_BIN;
    constexpr int BINS_KEPT_FREE     = 3;    // finer bins kept free (so CFL steps can still shrink)

    // line in the log between two top steps
    constexpr const char* LINE_BETWEEN_TOP_STEPS =
        "==========================================================================";

    struct StepPointers;

    /* ---- syncs and steps ---- */

    // stores a sync (tick where at least one step ends)
    struct Sync {
        int    tick; // tick in the current top step
        double time;
        bool   ends_top_step; // all steps end here
    };

    // half of a face flux (1st: when the face opens, 2nd: when it closes)
    enum class Half { first, second };

    // stores source time of each cell for one half of its step
    struct SourceTimes {
        const double* of_cell; // per cell (individual timesteps)
        double        every;   // for all cells (else)

        // get source time of a cell
        HD double operator[](int cell) const { return of_cell ? of_cell[cell] : every; }
    };

    // stores times of a face at this sync
    struct FaceTimes {
        double dt;                  // flux time (0: no flux at this sync)
        double since_start_of_cell; // time since step start (for prediction)
        double since_start_of_neighbour;
    };

    // stores the step of each cell and ghost cell (empty with one bin)
    struct CellSteps {
        device::Array<int> bin{"cells: bins of the steps", 0}; // step is 2^-bin top steps
        device::Array<int> start{"cells: starts of the steps", 0}; // tick it started at
        device::Array<int> planned_end{"cells: planned ends of the steps", 0}; // faces opened with this end
        device::Array<int> end{"cells: ends of the steps", 0}; // planned end, or earlier if a source ended it
        device::Array<int> needed_bin{"cells: needed bins", 0}; // bin needed by CFL step and neighbours
    };

    // call function on each array of the steps (none with one bin)
    template <typename Function> void for_each_field(CellSteps& steps, Function function) {

        if constexpr (config::individual_timesteps) {
            function(steps.bin);
            function(steps.start);
            function(steps.planned_end);
            function(steps.end);
            function(steps.needed_bin);
        }
    }

    // stores coarsest and finest bin of some cells
    struct BinRange {
        int coarsest;
        int finest;
    };

    // get first sync (all cells begin their first step)
    Sync first_sync(double start_time);

    /* ---- top step ---- */

    // stores the current top step
    class TopStep {
      public:
        // START: begin a new top step if needed, then the steps of the active cells
        void begin_steps(const mesh::CellList&     active,
                         const double*             cfl_step,
                         double                    stop_time,
                         const mesh::MeshPointers& mesh,
                         ghosts::Ghosts&           ghosts,
                         Sync&                     sync,
                         CellSteps&                steps);

        // get longest CFL step that matters (longer ones give the same steps)
        double longest_step_that_matters(const Sync& sync, double stop_time) const;

        // get length of this top step
        double length_of_this_top_step() const { return length; }

        // TIME: get earliest step end on this rank / sync at a tick
        int earliest_end_here(const CellSteps& steps, int n_cells) const;
        Sync sync_at(int tick) const;

        // get active cells (cells whose step ends now)
        mesh::CellList active_cells(const Sync& sync, const mesh::MeshPointers& mesh, const CellSteps& steps);

        // end steps that are too long now (after a source switched on)
        void end_steps_longer_than(const double*             cfl_step,
                                   const Sync&               sync,
                                   const mesh::MeshPointers& mesh,
                                   ghosts::Ghosts&           ghosts,
                                   CellSteps&                steps);

        // get cells with fluxes at this sync (active cells and their neighbours)
        mesh::CellList cells_with_faces_at_sync(const Sync&               sync,
                                                const mesh::CellList&     active,
                                                const mesh::MeshPointers& mesh,
                                                const CellSteps&          steps);

        // remember / get / take fastest mesh speed (integrator takes the max over ranks)
        void remember_fastest_mesh_speed(const mesh::CellList& active, const Vec* mesh_velocity);
        double fastest_mesh_speed_here() const { return fastest_here; }
        void take_fastest_mesh_speed(double over_ranks);

        // get max distance a seed moved in this top step
        double drift_margin(const Sync& sync) const;

        // get source times of active cells for this half
        SourceTimes times_of_sources(Half                  half,
                                     const mesh::CellList& active,
                                     const CellSteps&      steps,
                                     double*               source_clock);

        // get pointers for GPU kernels
        StepPointers pointers(const Sync& sync, const CellSteps& steps) const;

        // START in log: top step, then 1st halves of fluxes
        void print_begin_of_steps(const Sync&               sync,
                                  int                       step,
                                  double                    seconds_left,
                                  const mesh::MeshPointers& mesh,
                                  const mesh::CellList&     active,
                                  const CellSteps&          steps);

        // TIME in log: sync and its active cells
        void print_sync(const Sync& sync, const mesh::CellList& active, const CellSteps& steps);

        // FINISH in log: 2nd halves of fluxes
        void print_end_of_steps() const;

        // print cells per bin (all ranks)
        void print_cells_per_bin(const CellSteps& steps, int n_cells) const;

        // print syncs and mean steps per cell (all ranks)
        void print_syncs_and_steps(int n_cells) const;

      private:
        // top step
        double start_time  = 0.0;
        double end_time    = 0.0; // exactly stop_time if the top step was cut there
        double length      = 0.0;
        double tick_length = 0.0; // length / 2^FINEST_BIN

        // fastest mesh speed
        double fastest_mesh_speed = 0.0; // over all ranks
        double fastest_here       = 0.0; // this rank, at the last START

        // counters for the log (this rank, this top step)
        int       n_syncs      = 0;
        long long n_cell_steps = 0;

        // bins of the active cells at the last START and TIME (for the log)
        BinRange bins_that_begin{0, 0};
        BinRange bins_that_end{0, 0};

        // cell lists and temp arrays
        device::Array<int>    active{"timesteps: active cells", 0};
        device::Array<int>    with_faces{"timesteps: cells whose faces open or close", 0};
        device::Array<bool>   has_faces{"timesteps: marks of the cells whose faces open or close", 0};
        device::Array<int>    next_need{"timesteps: needs of the next sweep", 0};
        device::Array<double> source_time{"timesteps: times of the sources in a half", 0};
    };

    /* ---- work and face times ---- */

    // get work of each cell in this top step (for load balancing)
    void work_of_cells(const CellSteps& steps, int n_cells, long* work);

    // get flux times of a face in this half
    HD inline FaceTimes face_times(const StepPointers& steps, int cell, int neighbour, Half half);

    // get time since step start / planned step length / start tick of a cell
    HD inline double since_start(const StepPointers& steps, int cell);
    HD inline double planned_length_of_step(const StepPointers& steps, int cell);
    HD inline int start_of_step(const StepPointers& steps, int cell);

    // stores pointers for GPU kernels (null with one bin)
    struct StepPointers {
        int        tick;
        double     tick_length;
        const int* start;
        const int* planned_end;
        const int* end;
    };

} // namespace timesteps

// implementation of face times
#include "face_times.h"
