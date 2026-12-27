#pragma once

//  Setup module:
//      - starts a run (parameters, device, cells, domain, first mesh, snapshot 0)
//      - finishes a run (profile, summary, last log line)

#include "simulation/simulation.h"

namespace setup {

    // code version (badge in README.md must match, see make check)
    constexpr const char* VERSION = "1.0";

    // start a run (returns false if the last snapshot is already at time_end)
    bool init(int argc, char* argv[], simulation::Simulation& sim);

    // finish a run
    void finish(const simulation::Simulation& sim);

} // namespace setup
