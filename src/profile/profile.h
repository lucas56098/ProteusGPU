#pragma once

//  Profile module:
//      - sums up the timers of all ranks
//      - prints the summary at the end of a run, and makes the rows of the profile file

#include <string>
#include <vector>

namespace profile {

    // stores timers of all ranks (one row of seconds per recorded top step)
    struct Profile {
        std::vector<std::string> paths;         // path of each timer
        std::vector<int>         communication; // 1 for an MPI timer, else 0
        std::vector<int>         steps;         // top step of each row
        std::vector<double>      times;         // time of each row
        std::vector<double>      seconds;       // seconds[row * paths.size() + timer]
    };

    // get profile of the run so far
    Profile profile_of_run();

    // print summary of all timers (on rank 0)
    void print_summary();

} // namespace profile
