#pragma once

//  Math module: implementation of the periodic unit box

// calc a - b to the nearest periodic image
HD inline Vec periodic_difference(const Vec& a, const Vec& b) {

    // shift each component into [-0.5, 0.5]
    Vec difference = a - b;
    for (int d = 0; d < config::dim; d++) {
        if (difference[d] > 0.5) difference[d] -= 1.0;
        if (difference[d] < -0.5) difference[d] += 1.0;
    }

    return difference;
}

// wrap point into the box (and round to box precision)
HD inline Vec wrapped_into_box(const Vec& p) {

    // round, then shift each component into [0, 1)
    Vec wrapped = rounded_to_box_precision(p);
    for (int d = 0; d < config::dim; d++) {
        if (wrapped[d] < 0.0) wrapped[d] += 1.0;
        if (wrapped[d] >= 1.0) wrapped[d] -= 1.0;
    }

    return wrapped;
}

// round point to box precision (so adding +-1 is exact)
HD inline Vec rounded_to_box_precision(Vec p) {

    // round each component in [-1, 2) to a multiple of 2^-51 (adding and removing 2 drops the lower bits)
    for (int d = 0; d < config::dim; d++)
        p[d] = (p[d] >= 0.0) ? (p[d] + 2.0) - 2.0 : (p[d] - 2.0) + 2.0;

    return p;
}
