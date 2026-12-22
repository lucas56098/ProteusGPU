//  Timers module: implementation of timers.h

#include "timers/timers.h"

#ifdef CUDA_PROFILING
#include <nvtx3/nvToolsExt.h>
#endif

#include <chrono>
#include <map>

namespace timers {

    /* ---- state of the timers (global per rank) ---- */

    namespace {

        using Clock = std::chrono::steady_clock;

        // stores total time, number of calls and type of a timer
        struct Timer {
            double    seconds = 0.0;
            long long calls   = 0;
            Type      type    = Type::work;
        };

        // stores path and start time of an open scope
        struct OpenScope {
            std::string       path;
            Clock::time_point start;
        };

        std::map<std::string, Timer> timers_of_rank; // timers of this rank, by path
        std::vector<OpenScope>       open_scopes;    // open scopes (innermost last)

        std::vector<RowOfTopStep>  rows_of_profile; // rows of the profile (one per top step)
        std::vector<std::string>   paths_of_rows;   // path of each column of the rows
        std::map<std::string, int> place_in_rows;   // column of each path

    } // namespace

    /* ---- scopes ---- */

    // start timer of a scope (with CUDA_PROFILING also a named range in Nsight Systems)
    void open_scope(const char* name, Type type) {

        // path = path of the scope around it + name
        const std::string path = open_scopes.empty() ? std::string(name) : open_scopes.back().path + "." + name;

        // count call
        Timer& timer = timers_of_rank[path];
        timer.type   = type;
        timer.calls++;

        // start Nsight range
#ifdef CUDA_PROFILING
        nvtxRangePushA(path.c_str());
#endif

        // remember start time
        open_scopes.push_back(OpenScope{path, Clock::now()});
    }

    // stop timer of the innermost scope
    void close_scope() {

        // add time since start
        const OpenScope& scope = open_scopes.back();
        timers_of_rank[scope.path].seconds += std::chrono::duration<double>(Clock::now() - scope.start).count();

        // end Nsight range
#ifdef CUDA_PROFILING
        nvtxRangePop();
#endif

        open_scopes.pop_back();
    }

    /* ---- totals ---- */

    // get all timers of this rank, sorted by path (open scopes count up to now)
    std::vector<Total> totals_of_this_rank() {

        // copy timers and add time of open scopes up to now
        std::map<std::string, Timer> timers = timers_of_rank;
        const Clock::time_point      now    = Clock::now();
        for (const OpenScope& scope : open_scopes)
            timers[scope.path].seconds += std::chrono::duration<double>(now - scope.start).count();

        // convert into totals (map is sorted by path)
        std::vector<Total> totals;
        for (const auto& [path, timer] : timers)
            totals.push_back(Total{path, timer.seconds, timer.calls, timer.type});

        return totals;
    }

    /* ---- profile rows ---- */

    // store the totals of this rank as a row of the profile (at the end of a top step)
    void record_top_step(int step, double time) {

        // give new paths a column
        const std::vector<Total> totals = totals_of_this_rank();
        for (const Total& total : totals) {
            if (place_in_rows.count(total.path) == 0) {
                place_in_rows[total.path] = (int)paths_of_rows.size();
                paths_of_rows.push_back(total.path);
            }
        }

        // store row
        RowOfTopStep row{step, time, std::vector<double>(paths_of_rows.size(), 0.0)};
        for (const Total& total : totals)
            row.seconds[place_in_rows[total.path]] = total.seconds;
        rows_of_profile.push_back(row);
    }

    // get all rows of the profile
    const std::vector<RowOfTopStep>& rows_of_top_steps() {
        return rows_of_profile;
    }

    // get column of a path in the rows (-1 if no row knows it)
    int place_in_rows_of_top_steps(const std::string& path) {

        const auto found = place_in_rows.find(path);
        return (found == place_in_rows.end()) ? -1 : found->second;
    }

} // namespace timers
