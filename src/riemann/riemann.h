#pragma once

//  Riemann module:
//      - calculates flux through face between two gas states (HLLC solver)

#include "gas/gas.h"

namespace riemann {

    // calc HLLC flux through face (in face frame, normal along x)
    HD inline gas::Flux hllc(const gas::Primitive& left, const gas::Primitive& right);

} // namespace riemann

// HLLC solver
#include "hllc.h"
