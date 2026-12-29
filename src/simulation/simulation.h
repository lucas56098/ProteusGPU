#pragma once

//  Simulation module:
//      - stores everything a run works on (filled by setup, used by the loop of the integrator)

#include "astro/astro.h"
#include "cells/cells.h"
#include "domain/domain.h"
#include "ghosts/ghosts.h"
#include "gravity_static/gravity_static.h"
#include "mesh/mesh.h"
#include "params/params.h"
#include "signals/signals.h"
#include "timesteps/timesteps.h"
#include "turbulence/turbulence.h"

#include <chrono>
#include <string>

namespace simulation {

    // stores number and due time of the next snapshot
    struct Snapshots {
        int    number;
        double next_time;
    };

    // stores the whole state of a run
    struct Simulation {

        // parts of the run
        params::RunParameters         parameters;
        cells::Cells                  cells;
        astro::Sources                sources;
        gravity_static::GravityStatic gravity_static;
        turbulence::Turbulence        turbulence;
        signals::Signals              signals;
        domain::Domain                domain;
        ghosts::Ghosts                ghosts;
        mesh::Mesh                    mesh;

        // time stepping
        timesteps::TopStep top;
        timesteps::Sync    sync{};
        Snapshots          snapshots{};

        // counters for the log (this rank, top step so far)
        long long fluxes              = 0;   // fluxes
        long long limited_fluxes      = 0;   // fluxes reduced by the limiter
        int       flux_passes         = 0;   // halves of fluxes
        int       redone_passes       = 0;   // halves of fluxes redone with the limiter
        long long first_half_too_much = 0;   // cells that would lose too much mass in the 1st half
        long long floored_cells       = 0;   // cells with neg thermal energy set to zero
        double    floor_energy        = 0.0; // energy added by that

        // run info
        int                                   step       = 0;   // top steps done so far
        double                                start_time = 0.0; // start time of this run (also after a restart)
        std::string                           profile;          // file name of the profile
        std::chrono::steady_clock::time_point start_of_run;     // wall clock time at start of the run
    };

} // namespace simulation
