#pragma once

//  Voronoi cell module: implementation of cell building (start box, cuts, exact tests)

#include "exact_tests.h"

#include <cmath>

namespace voronoi_cell {

    constexpr double WALL_LOW              = 0.5 + 1e-14;   // walls of start box at -WALL_LOW and WALL_HIGH
    constexpr double WALL_HIGH             = 1.5 + 1e-14;   // (half a box of margin, plus a hair)
    constexpr double UNCERTAIN_DETERMINANT = 1e-13;         // rounding bound of a determinant (per row scales)
    constexpr double SECURITY_MARGIN       = 1.0 + 1e-6;    // for ties at security radius and rounded corners
    constexpr double WELL_POSED            = 1e-8;          // exact cell: corner from points below this

    // helpers (defined at end of file)
    HD inline double det2x2(double a11, double a12, double a21, double a22);
    HD inline double det3x3(double a11,
                            double a12,
                            double a13,
                            double a21,
                            double a22,
                            double a23,
                            double a31,
                            double a32,
                            double a33);
    HD inline void minors_of_det3x3(double  a11,
                                    double  a12,
                                    double  a21,
                                    double  a22,
                                    double  a31,
                                    double  a32,
                                    double* minor);
    HD inline void minors_of_det4x4(double  a11,
                                    double  a12,
                                    double  a13,
                                    double  a21,
                                    double  a22,
                                    double  a23,
                                    double  a31,
                                    double  a32,
                                    double  a33,
                                    double  a41,
                                    double  a42,
                                    double  a43,
                                    double* minor);

    /* ---- start box ---- */

    // start as the box plus a margin of half a box on every side
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD Cell<MAX_PLANES, MAX_CORNERS, EXACT>::Cell(int seed, const Vec* positions)
        : positions(positions), seed_position(positions[seed]) {

        // walls (plane 2 d is the low wall of axis d, 2 d + 1 the high one)
        static_assert(MAX_PLANES > 2 * config::dim, "room for the walls and at least one cut");

        for (int p = 0; p < 2 * config::dim; p++) {
            point_of_plane[p] = -1;
            planes[p]         = equation_of_plane(p);
        }
        n_planes      = 2 * config::dim;
        n_cut_away    = 0;
        first_in_ring = END_OF_RING;

        // corners of the box (each lists its walls in the same turning order)
        if constexpr (config::dim == 2) {
            constexpr int box_corners[4][2] = {{2, 0}, {1, 2}, {3, 1}, {0, 3}};
            for (int c = 0; c < 4; c++) {
                for (int d = 0; d < 2; d++)
                    corners[c].plane[d] = (PlaneIndex)box_corners[c][d];
                fill_corner(c);
            }
            n_corners = 4;
        } else {
            constexpr int box_corners[8][3] = {
                {2, 5, 0}, {5, 3, 0}, {1, 5, 2}, {5, 1, 3}, {4, 2, 0}, {4, 0, 3}, {2, 4, 1}, {4, 3, 1}};
            for (int c = 0; c < 8; c++) {
                for (int d = 0; d < 3; d++)
                    corners[c].plane[d] = (PlaneIndex)box_corners[c][d];
                fill_corner(c);
            }
            n_corners = 8;
        }
    }

    /* ---- cuts ---- */

    // cut cell by the plane halfway between seed and point (seed side stays)
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD void Cell<MAX_PLANES, MAX_CORNERS, EXACT>::cut_by(int point) {

        // farthest corner changes with the cut
        const bool farthest_was_known = farthest_corner_known;
        farthest_corner_known         = false;

        // add plane of point
        const int new_plane = add_plane(point);
        if (current_status != Status::ok) return;

        // park corners on the far side
        const Plane equation = equation_of_plane(new_plane);
        park_cut_away_corners(new_plane, equation);
        if (current_status != Status::ok) return;

        // no corner cut away: drop plane again, farthest corner stays
        if (n_cut_away == 0) {
            n_planes--;
            farthest_corner_known = farthest_was_known;
            return;
        }

        // link ring of planes around the cut away corners, add new corners along it
        planes[new_plane] = equation;
        link_ring_around_cut_away_corners();
        if (current_status != Status::ok || first_in_ring == END_OF_RING) return;
        add_corners_along_ring(new_plane);
    }

    // check if point is beyond security radius (then it and all farther points cannot cut)
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD bool Cell<MAX_PLANES, MAX_CORNERS, EXACT>::is_finished_before(int point) const {

        // beyond twice the distance of the farthest corner (with margin)?
        if (!farthest_corner_known) find_farthest_corner();
        const double squared_distance = norm2(positions[point] - seed_position);
        return squared_distance > 4.0 * SECURITY_MARGIN * farthest_squared_distance;
    }

    // add plane of point (returns its index, -1 if no room)
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD int Cell<MAX_PLANES, MAX_CORNERS, EXACT>::add_plane(int point) {

        if (n_planes >= MAX_PLANES) { // no room: stop build
            current_status = Status::too_many_planes;
            return -1;
        }
        point_of_plane[n_planes] = point;
        return n_planes++;
    }

    // move corners the new plane cuts away behind the others
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD void Cell<MAX_PLANES, MAX_CORNERS, EXACT>::park_cut_away_corners(int new_plane, const Plane& equation) {

        n_cut_away = 0;
        int i      = 0;
        while (i < n_corners) {
            if (is_cut_away(corners[i], new_plane, equation)) { // cut away: swap with last corner
                n_corners--;
                const Corner parked           = corners[i];
                corners[i]                    = corners[n_corners];
                corners[n_corners]            = parked;
                squared_distance_from_seed[i] = squared_distance_from_seed[n_corners];
                n_cut_away++;
            } else { // stays
                i++;
            }
        }
    }

    // link ring of planes around the hole the cut away corners leave
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD void Cell<MAX_PLANES, MAX_CORNERS, EXACT>::link_ring_around_cut_away_corners() {

        // empty ring
        for (int p = 0; p < n_planes; p++)
            next_in_ring[p] = END_OF_RING;
        first_in_ring = END_OF_RING;

        if constexpr (config::dim == 2) { // 2D: ring is the two lines at the ends of the hole

            // count cut away corners on each line
            int touched[MAX_PLANES];
            for (int p = 0; p < n_planes; p++)
                touched[p] = 0;
            for (int r = 0; r < n_cut_away; r++) {
                touched[corners[n_corners + r].plane[0]]++;
                touched[corners[n_corners + r].plane[1]]++;
            }

            // ends of the hole: lines that touch one cut away corner
            PlaneIndex ends[2];
            int        n_ends = 0;
            for (int p = 0; p < n_planes; p++) {
                if (touched[p] != 1) continue;
                if (n_ends < 2) ends[n_ends] = (PlaneIndex)p;
                n_ends++;
            }

            // stop build if not exactly two ends
            if (n_ends != 2) {
                current_status = Status::broken_ring;
                return;
            }

            // link the two ends
            first_in_ring         = ends[0];
            next_in_ring[ends[0]] = ends[1];
            next_in_ring[ends[1]] = ends[0];
        } else { // 3D: ring grows by one cut away corner at a time
            constexpr int MAX_TRIES = (MAX_CORNERS > 255) ? 100 * MAX_CORNERS : 10000;
            int           n_tries   = 0;
            int           t         = n_corners;
            while (n_cut_away > 0) {

                // stop build after too many tries
                if (n_tries++ > MAX_TRIES) {
                    current_status = Status::broken_ring;
                    return;
                }

                // for each edge of the corner: is its plane in the ring, does the ring have the edge reversed?
                const Corner corner = corners[t];
                bool         in_ring[3];
                bool         next_is_reverse[3];
                for (int e = 0; e < 3; e++) {
                    in_ring[e]         = (next_in_ring[corner.plane[e]] != END_OF_RING);
                    next_is_reverse[e] = (next_in_ring[corner.plane[(e + 1) % 3]] == corner.plane[e]);
                }

                // corner that would split the ring waits, first corner starts the ring
                bool keeps_ring_simple = true;
                for (int e = 0; e < 3; e++) {
                    if (!next_is_reverse[e] && !next_is_reverse[(e + 1) % 3] && in_ring[(e + 1) % 3]) {
                        keeps_ring_simple = false;
                    }
                }
                if (!next_is_reverse[0] && !next_is_reverse[1] && !next_is_reverse[2]) {
                    if (first_in_ring == END_OF_RING) {
                        for (int e = 0; e < 3; e++)
                            next_in_ring[corner.plane[e]] = corner.plane[(e + 1) % 3];
                        first_in_ring = corner.plane[0];
                    } else {
                        keeps_ring_simple = false;
                    }
                }

                // corner waits: go to next one
                if (!keeps_ring_simple) {
                    t++;
                    if (t == n_corners + n_cut_away) t = n_corners;
                    continue;
                }

                // add its edges to the ring, planes now inside the hole drop out
                for (int e = 0; e < 3; e++) {
                    if (!next_is_reverse[e]) next_in_ring[corner.plane[e]] = corner.plane[(e + 1) % 3];
                }
                for (int e = 0; e < 3; e++) {
                    if (!(next_is_reverse[e] && next_is_reverse[(e + 1) % 3])) continue;
                    const PlaneIndex inside = corner.plane[(e + 1) % 3];
                    if (first_in_ring == inside) first_in_ring = next_in_ring[inside];
                    next_in_ring[inside] = END_OF_RING;
                }

                // corner done: move it to the end, start again at the first
                corners[t]                          = corners[n_corners + n_cut_away - 1];
                corners[n_corners + n_cut_away - 1] = corner;
                t                                   = n_corners;
                n_cut_away--;
            }
        }
    }

    // add a corner where the new plane meets each edge of the ring
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD void Cell<MAX_PLANES, MAX_CORNERS, EXACT>::add_corners_along_ring(int new_plane) {

        PlaneIndex plane = first_in_ring;
        do {
            const PlaneIndex next = next_in_ring[plane];
            if (next == END_OF_RING) { // broken ring: stop build
                current_status = Status::broken_ring;
                return;
            }
            add_corner((PlaneIndex)new_plane, plane, next);
            if (current_status != Status::ok) return;
            plane = next;
        } while (plane != first_in_ring);
    }

    // add corner of planes a, b, c
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD void Cell<MAX_PLANES, MAX_CORNERS, EXACT>::add_corner(PlaneIndex a, PlaneIndex b, PlaneIndex c) {

        // stop build if no room
        if (n_corners + 1 >= MAX_CORNERS) {
            current_status = Status::too_many_corners;
            return;
        }

        // planes of the corner
        Corner& corner = corners[n_corners];
        if constexpr (config::dim == 2) { // 2D: two lines in the order that turns as the other corners
            (void)c;
            const Plane& pa   = planes[a];
            const Plane& pb   = planes[b];
            double       turn = det2x2(pa.normal[0], pa.normal[1], pb.normal[0], pb.normal[1]);
            // exact cell: exact test
            if constexpr (EXACT && !config::compiling_for_gpu) turn = exactly_turns_left(a, b) ? 1.0 : -1.0;
            corner.plane[0] = (turn > 0.0) ? b : a;
            corner.plane[1] = (turn > 0.0) ? a : b;
        } else { // 3D: in ring order
            corner.plane[0] = a;
            corner.plane[1] = b;
            corner.plane[2] = c;
        }

        // distance from seed, count corner
        fill_corner(n_corners);
        n_corners++;
    }

    // calc squared distance of corner from seed
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD void Cell<MAX_PLANES, MAX_CORNERS, EXACT>::fill_corner(int c) {

        const UndividedPosition position = position_of(corners[c]);
        squared_distance_from_seed[c]    = norm2(position.numerator - seed_position * position.denominator) /
                                        (position.denominator * position.denominator);
    }

    // check if new plane cuts corner away (determinant with the new plane > 0)
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD bool Cell<MAX_PLANES, MAX_CORNERS, EXACT>::is_cut_away(const Corner& corner,
                                                              int           new_plane,
                                                              const Plane&  equation) {

        // exact cell: exact test
        if constexpr (EXACT && !config::compiling_for_gpu) return exactly_cut_away(corner, new_plane);

        // minors of the determinant of the corner planes with the new one, rounding bound without its scale
        double       m[config::dim + 1];
        double       bound_scale;
        const Plane& a = planes[corner.plane[0]];
        const Plane& b = planes[corner.plane[1]];
        if constexpr (config::dim == 2) {
            minors_of_det3x3(a.normal[0], b.normal[0], a.normal[1], b.normal[1], a.offset, b.offset, m);
            bound_scale = UNCERTAIN_DETERMINANT * a.scale * b.scale;
        } else {
            const Plane& c = planes[corner.plane[2]];
            minors_of_det4x4(a.normal[0],
                             b.normal[0],
                             c.normal[0],
                             a.normal[1],
                             b.normal[1],
                             c.normal[1],
                             a.normal[2],
                             b.normal[2],
                             c.normal[2],
                             a.offset,
                             b.offset,
                             c.offset,
                             m);
            bound_scale = UNCERTAIN_DETERMINANT * a.scale * b.scale * c.scale;
        }

        // determinant with the new plane
        double determinant;
        if constexpr (config::dim == 2) {
            determinant = m[2] * equation.normal[0] - m[1] * equation.normal[1] + m[0] * equation.offset;
        } else {
            determinant = m[3] * equation.normal[0] - m[2] * equation.normal[1] + m[1] * equation.normal[2] -
                          m[0] * equation.offset;
        }

        // too close to call: needs exact tests
        const double bound = bound_scale * equation.scale;
        if (!(fabs(determinant) > bound)) current_status = Status::needs_exact_tests;
        return determinant > 0.0;
    }

    // get plane equation (wall, or plane halfway between seed and point with normal to the seed)
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD typename Cell<MAX_PLANES, MAX_CORNERS, EXACT>::Plane Cell<MAX_PLANES, MAX_CORNERS, EXACT>::equation_of_plane(
        int p) const {

        // wall
        Plane result{};
        if (p < 2 * config::dim) {
            const bool low       = (p % 2 == 0);
            result.normal[p / 2] = low ? 1.0 : -1.0;
            result.offset        = low ? WALL_LOW : WALL_HIGH;
            result.scale         = 1.0 + result.offset;
            return result;
        }

        // plane halfway between seed and point
        const Vec point        = positions[point_of_plane[p]];
        const Vec normal       = seed_position - point;
        const Vec twice_middle = seed_position + point;
        result.normal          = normal;
        result.offset          = -dot(twice_middle, normal) * 0.5;

        // scale bounds the size of its numbers
        double size_of_normal = 0.0, size_of_offset = 0.0;
        for (int d = 0; d < config::dim; d++) {
            size_of_normal += fabs(normal[d]);
            size_of_offset += fabs(twice_middle[d] * normal[d]);
        }
        result.scale = size_of_normal + 0.5 * size_of_offset;
        return result;
    }

    // calc corner position from its planes (Cramer's rule)
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD typename Cell<MAX_PLANES, MAX_CORNERS, EXACT>::UndividedPosition Cell<MAX_PLANES, MAX_CORNERS, EXACT>::
        position_of(const Corner& corner) const {

        // Cramer's rule
        UndividedPosition result{};
        const Plane&      a = planes[corner.plane[0]];
        const Plane&      b = planes[corner.plane[1]];
        double            normals_squared;
        if constexpr (config::dim == 2) {
            result.numerator[0] = -det2x2(a.offset, a.normal[1], b.offset, b.normal[1]);
            result.numerator[1] = -det2x2(a.normal[0], a.offset, b.normal[0], b.offset);
            result.denominator  = det2x2(a.normal[0], a.normal[1], b.normal[0], b.normal[1]);
            normals_squared     = norm2(a.normal) * norm2(b.normal);
        } else {
            const Plane& c      = planes[corner.plane[2]];
            result.numerator[0] = -det3x3(a.offset,
                                          a.normal[1],
                                          a.normal[2],
                                          b.offset,
                                          b.normal[1],
                                          b.normal[2],
                                          c.offset,
                                          c.normal[1],
                                          c.normal[2]);
            result.numerator[1] = -det3x3(a.normal[0],
                                          a.offset,
                                          a.normal[2],
                                          b.normal[0],
                                          b.offset,
                                          b.normal[2],
                                          c.normal[0],
                                          c.offset,
                                          c.normal[2]);
            result.numerator[2] = -det3x3(a.normal[0],
                                          a.normal[1],
                                          a.offset,
                                          b.normal[0],
                                          b.normal[1],
                                          b.offset,
                                          c.normal[0],
                                          c.normal[1],
                                          c.offset);
            result.denominator  = det3x3(a.normal[0],
                                        a.normal[1],
                                        a.normal[2],
                                        b.normal[0],
                                        b.normal[1],
                                        b.normal[2],
                                        c.normal[0],
                                        c.normal[1],
                                        c.normal[2]);
            normals_squared     = norm2(a.normal) * norm2(b.normal) * norm2(c.normal);
        }

        // nearly parallel planes (det^2 below WELL_POSED normals^2): exact cell calcs corner from the points
        if constexpr (EXACT && !config::compiling_for_gpu) {
            if (!(result.denominator * result.denominator > WELL_POSED * normals_squared))
                return exact_position_of(corner);
        }
        (void)normals_squared;
        return result;
    }

    // find squared distance of the farthest corner
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD void Cell<MAX_PLANES, MAX_CORNERS, EXACT>::find_farthest_corner() const {

        double farthest = 0.0;
        for (int i = 0; i < n_corners; i++) {
            if (squared_distance_from_seed[i] > farthest) farthest = squared_distance_from_seed[i];
        }
        farthest_squared_distance = farthest;
        farthest_corner_known     = true;
    }

    /* ---- exact tests (CPU only) ---- */

    // check exactly if new plane cuts corner away (new point inside sphere through seed and corner points)
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    bool Cell<MAX_PLANES, MAX_CORNERS, EXACT>::exactly_cut_away(const Corner& corner, int new_plane) {

        // seed, points of the corner planes, point of the new plane
        double points[config::dim + 2][config::dim];
        point_for_exact_tests(-1, points[0]);
        for (int d = 0; d < config::dim; d++)
            point_for_exact_tests(corner.plane[d], points[d + 1]);
        point_for_exact_tests(new_plane, points[config::dim + 1]);

        // cut away if new point is inside sphere through the others (-1: two points at one place)
        const double* through[config::dim + 1];
        for (int i = 0; i <= config::dim; i++)
            through[i] = points[i];
        const int side = exact_tests::in_circumsphere(through, points[config::dim + 1]);
        if (side < 0) current_status = Status::two_points_at_one_place;
        return side == 1;
    }

    // calc corner exactly (centre of sphere through seed and the points of its planes)
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    typename Cell<MAX_PLANES, MAX_CORNERS, EXACT>::UndividedPosition Cell<MAX_PLANES, MAX_CORNERS, EXACT>::
        exact_position_of(const Corner& corner) const {

        // seed and points of the corner planes
        double points[config::dim + 1][config::dim];
        point_for_exact_tests(-1, points[0]);
        for (int d = 0; d < config::dim; d++)
            point_for_exact_tests(corner.plane[d], points[d + 1]);

        // centre of sphere through them
        const double* through[config::dim + 1];
        for (int i = 0; i <= config::dim; i++)
            through[i] = points[i];
        double centre[config::dim];
        exact_tests::circumcentre(through, centre);

        UndividedPosition result{};
        for (int d = 0; d < config::dim; d++)
            result.numerator[d] = centre[d];
        result.denominator = 1.0;
        return result;
    }

    // check exactly if points of lines a, b and seed turn counterclockwise (2D)
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    bool Cell<MAX_PLANES, MAX_CORNERS, EXACT>::exactly_turns_left(int a, int b) const {

        double points[3][config::dim];
        point_for_exact_tests(a, points[0]);
        point_for_exact_tests(b, points[1]);
        point_for_exact_tests(-1, points[2]);
        const double* through[3] = {points[0], points[1], points[2]};
        return exact_tests::orientation(through) > 0;
    }

    // get point whose plane with the seed is p (-1: seed, wall: seed mirrored in it)
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    void Cell<MAX_PLANES, MAX_CORNERS, EXACT>::point_for_exact_tests(int p, double* out) const {

        // point of plane (or seed)
        const Vec point = (p >= 2 * config::dim) ? positions[point_of_plane[p]] : seed_position;
        for (int d = 0; d < config::dim; d++)
            out[d] = point[d];

        // return unless wall, else mirror seed in it
        if (p < 0 || p >= 2 * config::dim) return;
        const int axis = p / 2;
        out[axis]      = (p % 2 == 0) ? -2.0 * WALL_LOW - out[axis] : 2.0 * WALL_HIGH - out[axis];
    }

    /* ---- helpers for determinants (each in one fixed order of operations) ---- */

    // calc 2x2 determinant
    HD inline double det2x2(double a11, double a12, double a21, double a22) {
        return a11 * a22 - a12 * a21;
    }

    // calc 3x3 determinant
    HD inline double det3x3(double a11,
                            double a12,
                            double a13,
                            double a21,
                            double a22,
                            double a23,
                            double a31,
                            double a32,
                            double a33) {
        return a11 * det2x2(a22, a23, a32, a33) - a21 * det2x2(a12, a13, a32, a33) + a31 * det2x2(a12, a13, a22, a23);
    }

    // calc minors of a 3x3 determinant
    HD inline void minors_of_det3x3(double  a11,
                                    double  a12,
                                    double  a21,
                                    double  a22,
                                    double  a31,
                                    double  a32,
                                    double* minor) {

        // determinant = minor[2] a13 - minor[1] a23 + minor[0] a33
        minor[0] = det2x2(a11, a12, a21, a22);
        minor[1] = det2x2(a11, a12, a31, a32);
        minor[2] = det2x2(a21, a22, a31, a32);
    }

    // calc minors of a 4x4 determinant
    HD inline void minors_of_det4x4(double  a11,
                                    double  a12,
                                    double  a13,
                                    double  a21,
                                    double  a22,
                                    double  a23,
                                    double  a31,
                                    double  a32,
                                    double  a33,
                                    double  a41,
                                    double  a42,
                                    double  a43,
                                    double* minor) {

        // determinant = minor[3] a14 - minor[2] a24 + minor[1] a34 - minor[0] a44
        const double m12 = a21 * a12 - a11 * a22;
        const double m13 = a31 * a12 - a11 * a32;
        const double m14 = a41 * a12 - a11 * a42;
        const double m23 = a31 * a22 - a21 * a32;
        const double m24 = a41 * a22 - a21 * a42;
        const double m34 = a41 * a32 - a31 * a42;
        minor[0]         = m23 * a13 - m13 * a23 + m12 * a33;
        minor[1]         = m24 * a13 - m14 * a23 + m12 * a43;
        minor[2]         = m34 * a13 - m14 * a33 + m13 * a43;
        minor[3]         = m34 * a23 - m24 * a33 + m23 * a43;
    }

} // namespace voronoi_cell
