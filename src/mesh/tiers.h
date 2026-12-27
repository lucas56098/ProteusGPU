#pragma once

//  Mesh module: builds the open cells of a round (used by the .cu files of mesh)
//      - fast and slow tier on the GPU, exact tier on the CPU

#include "mesh/mesh.h"

namespace mesh {

    constexpr double MAX_BALL_RADIUS    = 0.49;                           // beyond, a cell meets its periodic copy
    constexpr int    NEAREST_NEIGHBOURS = (config::dim == 2) ? 15 : 35;   // first cuts of a cell (and first guess)

    // stores cells built per tier (without builds again for room)
    struct CellsPerTier {
        long long fast  = 0;
        long long slow  = 0;
        long long exact = 0;

        // add counts
        void add(const CellsPerTier& more) {
            fast += more.fast;
            slow += more.slow;
            exact += more.exact;
        }
    };

    // build open cells of the round (each ends certain or asks for more points)
    CellsPerTier build_open_cells(int                       n_cells,
                                  const domain::Domain&     domain,
                                  double                    drift_margin,
                                  const ghosts::Ghosts&     ghosts,
                                  const device::Array<Vec>& seed,
                                  device::Array<double>&    volume,
                                  device::Array<Vec>&       centroid_from_seed,
                                  Faces&                    faces,
                                  BuildWork&                work);

} // namespace mesh
