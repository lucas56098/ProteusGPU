#pragma once

// Reads the command line and the config file, with every parameter of a run defined once.

#include "astro/astro.h"
#include "gravity_static/gravity_static.h"

#include <string>

namespace params {

    // the parameters of a run; on the CPU only
    struct RunParameters {
        std::string ic_file;
        std::string output_directory;
        double      output_dt           = 0.0; // time between two snapshots
        bool        from_last_snapshot  = false; // go on from the last snapshot in output_directory
        bool        write_snapshots     = true; // false: only the profile, as for timing runs
        double      time_end            = 0.0;
        double      cfl_fraction        = 0.0; // the share of its CFL step a cell takes
        double      memory_limit_in_gb  = 0.0; // per rank
        double      reference_cell_size = 0.0; // of the volume regularization; 0 for the mean cell
        long long   most_cells_per_rank = 0; // the rebalancing gives no rank more cells; 0 for no limit

        // with acoustic_test, instead of ic_file: the cells along a side of one wave, and the waves along a side
        long acoustic_cells_per_wave = 0;
        long acoustic_waves_per_side = 0;

        // with gravity_static: the static external acceleration, in code units
        gravity_static::Parameters gravity_static;

        // with astro_physics: the code units and the sources of the options turned on
        astro::Parameters astro;
    };

    // reads the command line, <config file> [0|1, 1 to restart], and the file; stops the run if anything is wrong, or
    // if the [options] of the file are not the ones of this build (other [build] options only give a warning)
    RunParameters read_parameters(int argc, char* argv[]);

} // namespace params
