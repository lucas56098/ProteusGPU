#pragma once

//  Voronoi cell module: exact tests on points (for cells built on the CPU)

namespace voronoi_cell {
    namespace exact_tests {

        // get orientation of points (2D: +1 if counterclockwise, 3D: +1 if p0 p1 p2 clockwise seen from p3)
        int orientation(const double* const* p);

        // check if q is in circle (sphere) through p (1: in, 0: out, -1: p flat or q on p; ties by point order)
        int in_circumsphere(const double* const* p, const double* q);

        // calc centre of circle (sphere) through p (exact up to the last rounding)
        void circumcentre(const double* const* p, double* out);

    } // namespace exact_tests
} // namespace voronoi_cell
