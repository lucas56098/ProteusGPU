#pragma once

//  Mesh motion module:
//      - calculates mesh velocity of each cell (gas velocity + regularization that keeps cells round)

#include "gas/gas.h"
#include "mesh/mesh.h"

namespace mesh_motion {

    /* ---- mesh velocities ---- */

    // calc mesh velocity for all cells in list
    void mesh_velocities(const mesh::CellList&         cells,
                         const mesh::MeshPointers&     mesh,
                         const gas::PrimitivePointers& state,
                         const Vec*                    density_gradient,
                         Vec*                          mesh_velocity); // out: mesh velocity of each cell

} // namespace mesh_motion
