#pragma once

//  Gradients module:
//      - calculates limited gradients of primvars (least squares fit over neighbours)
//      - predicts primvars of a cell at another point and time

#include "gas/gas.h"
#include "mesh/mesh.h"
#include "timesteps/timesteps.h"

namespace gradients {

    /* ---- gradient state ---- */

    // stores gradients of the primvars of a cell
    struct Gradient {
        Vec density;
        Vec velocity[config::dim]; // velocity[d] = gradient of velocity component d
        Vec pressure;
        Vec anchor;                // where gradients were calculated (cell centroid, relative to seed)
    };

    // stores pointers to the gradient arrays of all cells (for GPU kernels)
    struct GradientPointers {
        Vec* density;
        Vec* velocity[config::dim];
        Vec* pressure;
        Vec* anchor;
    };

    /* ---- load and store ---- */

    // load gradients of a cell from the arrays
    HD inline Gradient load(const GradientPointers& gradients, int cell);

    // store gradients of a cell into the arrays
    HD inline void store(const GradientPointers& gradients, int cell, const Gradient& value);

    /* ---- calc gradients ---- */

    // calc limited gradients for all cells in list
    void compute_gradients(const mesh::CellList&          cells,
                           const mesh::MeshPointers&      mesh,
                           const gas::PrimitivePointers&  state,      // primvars (cells first, then ghost cells)
                           const Vec*                     mesh_velocity,
                           const timesteps::StepPointers& steps,      // timesteps of cells
                           const GradientPointers&        gradients); // out: gradients

    /* ---- prediction ---- */

    // predict primvars at a point and dt later (keeps w if density or pressure would get <= 0)
    HD inline gas::Primitive predicted(const gas::Primitive& w,
                                       const Gradient&       gradient,
                                       const Vec&            from_anchor, // point (moving mesh: incl. gas motion)
                                       double                dt);

} // namespace gradients

// implementation of load, store and prediction
#include "prediction.h"
