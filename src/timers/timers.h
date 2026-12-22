#pragma once

//  Timers module:
//      - measures time of named phases of the run, per rank (only with ENABLE_PROFILING)
//      - stores the totals of each top step as a row of the profile (the profile module sums them up)

#include "config/config.h"

#include <string>
#include <vector>

namespace timers {

    /* ---- scopes ---- */

    // kind of a timed scope (phase of the run, MPI call or GPU loop)
    enum class Type { work, mpi, gpu };

    // start / stop timer of a scope (called by Scope)
    void open_scope(const char* name, Type type);
    void close_scope();

    // times its scope into the timer of its name, inside the scope around it (e.g. TOTAL.START.FLUX)
    class Scope {
      public:
        // open scope on creation
        explicit Scope(const char* name, Type type = Type::work) {
            if constexpr (config::profiling) open_scope(name, type);
        }

        // close scope on destruction
        ~Scope() {
            if constexpr (config::profiling) close_scope();
        }

        // no copies
        Scope(const Scope&)            = delete;
        Scope& operator=(const Scope&) = delete;
    };

    /* ---- totals ---- */

    // stores a timer of this rank so far
    struct Total {
        std::string path; // name with all scopes around it (e.g. TOTAL.START.FLUX)
        double      seconds;
        long long   calls;
        Type        type;
    };

    // get all timers of this rank, sorted by path (open scopes count up to now)
    std::vector<Total> totals_of_this_rank();

    /* ---- profile rows ---- */

    // stores a row of the profile (only the paths known when it was recorded)
    struct RowOfTopStep {
        int                 step;
        double              time;
        std::vector<double> seconds; // seconds of each path (column: place_in_rows_of_top_steps)
    };

    // store the totals of this rank as a row of the profile (at the end of a top step)
    void record_top_step(int step, double time);

    // get all rows of the profile
    const std::vector<RowOfTopStep>& rows_of_top_steps();

    // get column of a path in the rows (-1 if no row knows it)
    int place_in_rows_of_top_steps(const std::string& path);

} // namespace timers
