#pragma once

// Starts a run and finishes it.

#include "simulation/simulation.h"

namespace setup {

    // the version of the code, in the hello message; the badge in README.md must show the same (make check)
    constexpr const char* VERSION = "1.0";

    // hello, parameters, device, the cells, first cuts, first mesh and snapshot 0; false, with a warning, if the last
    // snapshot in output_directory is already at time_end, so no time remains to run; collective
    bool init(int argc, char* argv[], simulation::Simulation& sim);

    // the last step and time, the profile file, timer summary, memory and the last line of the log; collective
    void finish(const simulation::Simulation& sim);

} // namespace setup
