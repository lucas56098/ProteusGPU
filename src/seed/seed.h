#pragma once

//  Seed module:
//      - calculates position of a seed at a given tick (from its position and velocity at its step start)

#include "math/math.h"

namespace seed {

    // stores position and velocity of a seed at the start of its step
    struct Seed {
        Vec position_at_start;
        Vec velocity;
        int start_tick; // tick at which its step started
    };

    // calc position of a seed at a given tick (rounded to box precision, so periodic shifts stay exact)
    HD inline Vec position_at_tick(const Seed& seed, int tick, double tick_length) {

        const double since_start = (double)(tick - seed.start_tick) * tick_length; // time since step start
        return rounded_to_box_precision(seed.position_at_start + since_start * seed.velocity);
    }

} // namespace seed
