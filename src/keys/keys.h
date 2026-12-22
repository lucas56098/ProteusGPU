#pragma once

//  Keys module:
//      - calculates Morton keys of points in [-0.5, 1.5) (box + ghosts, for the tree and the order of the cells)
//      - calculates Hilbert keys of points in [0, 1) (box only, for the domain decomposition)

#include "math/math.h"

#include <cstdint>

namespace keys {

    constexpr int HILBERT_LEVELS = (config::dim == 2) ? 30 : 20;   // levels of the Hilbert curve (bits per axis)

    /* ---- keys ---- */

    // calc Morton key of a point in [-0.5, 1.5)
    HD inline uint64_t morton_key(const Vec& p);

    // calc Hilbert key of a point in [0, 1)
    HD inline uint64_t hilbert_key(const Vec& p);

    // calc first and last Hilbert key of a cube (side 2^-level, corner at corner * 2^-level)
    HD inline void hilbert_keys_of_cube(int level, const unsigned int* corner, uint64_t* first, uint64_t* last);

} // namespace keys

// implementation
#include "hilbert.h"
#include "morton.h"
