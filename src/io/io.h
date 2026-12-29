#pragma once

//  IO module:
//      - reads initial conditions and snapshots (HDF5 files, all ranks together)
//      - writes snapshots and the profile file

#include "astro/astro.h"
#include "cells/cells.h"
#include "mesh/mesh.h"
#include "profile/profile.h"
#include "timesteps/timesteps.h"
#include "turbulence/turbulence.h"

#include <string>

namespace io {

    /* ---- read ---- */

    // read initial conditions into cells (each rank an even share of rows)
    void read_initial_conditions(const char* path, cells::Cells& cells);

    // make acoustic wave in the code instead of reading a file (ACOUSTIC_TEST)
    void make_acoustic_wave(long cells_per_wave, long waves_per_side, cells::Cells& cells);

    // get number of the last snapshot in directory (-1 if none)
    int last_snapshot_number(const std::string& directory);

    // stores time and top steps completed, as well as module-specific metadata (e.g. turbulence state)
    struct SnapshotHeader {
        double            time;
        int               step;
        turbulence::State turbulence;
    };

    // get time of a snapshot
    double snapshot_time(const std::string& directory, int number);

    // read a snapshot into cells (for a restart)
    SnapshotHeader read_snapshot(const std::string& directory, int number, cells::Cells& cells);

    /* ---- write ---- */

    // make output directory if it is not there
    void prepare_output_directory(const std::string& directory);

    // write a snapshot (one file, each rank its cells as a block of rows)
    void write_snapshot(const std::string&             directory,
                        int                            number,
                        double                         time,
                        int                            step,
                        const astro::Units&            units,
                        const turbulence::State&       turbulence,
                        const cells::Cells&            cells,
                        const mesh::MeshPointers&      mesh,
                        const ghosts::GhostPointers&   ghosts,
                        const timesteps::StepPointers& steps);

    // write profile of the run so far (seconds of each timer per rank and top step)
    void write_profile(const std::string& directory, const std::string& name, const profile::Profile& profile);

} // namespace io
