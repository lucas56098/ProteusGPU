#pragma once

//  Params module:
//      - reads the config file given on the command line
//      - each parameter of a run is read here once (section, key, range, meaning)
//      - stops the run if the file has an error or was made for other [options]

#include "astro/astro.h"
#include "gravity_static/gravity_static.h"
#include "turbulence/turbulence.h"

#include <string>

namespace params {

    // stores the parameters of a run (CPU only)
    struct RunParameters {

        // files
        std::string ic_file;
        std::string output_directory;

        // run
        double    output_dt           = 0.0;  // time between snapshots
        bool      write_snapshots     = true; // false: profile only (for timing runs)
        double    time_end            = 0.0;
        double    cfl_fraction        = 0.0;  // part of its CFL timestep a cell takes
        double    memory_limit_in_gb  = 0.0;  // per rank
        double    reference_cell_size = 0.0;  // for regularization by volume (0: mean cell)
        long long most_cells_per_rank = 0;    // max cells per rank after rebalancing (0: no limit)

        // acoustic test (instead of ic_file)
        long acoustic_cells_per_wave = 0;
        long acoustic_waves_per_side = 0;

        // static gravity (code units)
        gravity_static::Parameters gravity_static;

        // with turbulence: the driving, in code units
        turbulence::Parameters turbulence;

        // astro physics (code units and sources)
        astro::Parameters astro;
    };

    // read all parameters from the config file (stops the run if anything is wrong)
    RunParameters read_parameters(int argc, char* argv[]);

} // namespace params
