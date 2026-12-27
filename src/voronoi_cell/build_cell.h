#pragma once

//  Voronoi cell module: implementation of build_cell (nearest neighbours, then tree walk)

#include "cell.h"

namespace voronoi_cell {

    constexpr double ROUNDING_OF_A_BOX = 1e-10;   // box is inside last neighbour only if this share nearer

    // helpers (defined at end of file)
    template <int K, int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD void cut_by_points_the_walk_finds(Cell<MAX_PLANES, MAX_CORNERS, EXACT>& cell,
                                         const ngbtree::TreePointers&          tree,
                                         int                                   seed,
                                         const int*                            neighbours);
    HD inline bool is_among(int point, const int* list, int n);

    /* ---- build ---- */

    // cut cell by the K nearest neighbours of seed, then by the points a tree walk finds
    template <int K, int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD void build_cell(const ngbtree::TreePointers& tree, int seed, Cell<MAX_PLANES, MAX_CORNERS, EXACT>& cell) {

        // K nearest neighbours
        int neighbours[K];
        ngbtree::nearest_neighbours<K>(tree, seed, neighbours);

        // cut by neighbours, nearest first, until one is beyond security radius (-1: no more points)
        for (int k = 0; k < K; k++) {
            if (neighbours[k] < 0 || cell.is_finished_before(neighbours[k])) return;
            cell.cut_by(neighbours[k]);
            if (cell.status() != Status::ok) return;
        }

        // return if last neighbour is beyond (all other points are farther)
        if (cell.is_finished_before(neighbours[K - 1])) return;

        // else cut by the points a tree walk finds
        cut_by_points_the_walk_finds<K>(cell, tree, seed, neighbours);
    }

    // get corner spheres through the seed that reach inside a squared distance (returns how many)
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD int Cell<MAX_PLANES, MAX_CORNERS, EXACT>::corner_spheres(Vec*    centre,
                                                                double* squared_radius,
                                                                double  inside,
                                                                double& largest) const {

        // a point in a corner sphere is nearer to the corner than the seed, so its plane cuts the corner away
        int n   = 0;
        largest = 0.0;
        for (int c = 0; c < n_corners; c++) {
            // skip spheres that do not reach inside (with margin, a sphere reaches twice its radius from the seed)
            const double squared = squared_distance_from_seed[c];
            if (4.0 * SECURITY_MARGIN * squared < inside) continue;

            // add sphere
            const UndividedPosition corner = position_of(corners[c]);
            centre[n]                      = corner.numerator / corner.denominator;
            squared_radius[n]              = squared;
            n++;

            // largest squared radius (NaN if the doubles could not place a sphere, lets every box in)
            if (squared > largest || squared != squared) largest = squared;
        }
        return n;
    }

    /* ---- helpers ---- */

    // cut cell by the points the neighbours missed (in boxes that reach into a corner sphere)
    template <int K, int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD void cut_by_points_the_walk_finds(Cell<MAX_PLANES, MAX_CORNERS, EXACT>& cell,
                                         const ngbtree::TreePointers&          tree,
                                         int                                   seed,
                                         const int*                            neighbours) {

        // squared distance of last neighbour (as nearest_neighbours calcs it), minus rounding
        const Vec    at     = tree.positions[seed];
        const double last   = norm2(at - tree.positions[neighbours[K - 1]]);
        const double inside = last * (1.0 - ROUNDING_OF_A_BOX);

        // corner spheres that reach beyond the last neighbour
        Vec    centre[MAX_CORNERS];
        double squared_radius[MAX_CORNERS];
        double largest;
        int    n_spheres = cell.corner_spheres(centre, squared_radius, inside, largest);

        // check if the walk must enter a box
        const auto box_reaches_into_a_sphere = [&](const Vec& box_min, const Vec& box_max) {
            // no if build failed or box lies inside last neighbour
            if (cell.status() != Status::ok) return false;
            if (ngbtree::farthest_squared_distance_to_box(at, box_min, box_max) < inside) return false;

            // no if box is farther than twice the largest radius (with margin)
            if (ngbtree::squared_distance_to_box(at, box_min, box_max) > 4.0 * SECURITY_MARGIN * largest) return false;

            // yes if box reaches into a sphere (or a sphere the doubles could not place)
            for (int s = 0; s < n_spheres; s++) {
                const double squared_distance = ngbtree::squared_distance_to_box(centre[s], box_min, box_max);
                if (!(squared_distance > SECURITY_MARGIN * squared_radius[s])) return true;
            }
            return false;
        };

        // cut by a point that is not a neighbour, update spheres
        const auto cut_by_new_point = [&](int point) {
            if (point == seed) return;
            const double distance = norm2(at - tree.positions[point]);
            if (distance < last || (distance == last && is_among(point, neighbours, K))) return;
            cell.cut_by(point);
            n_spheres = cell.corner_spheres(centre, squared_radius, inside, largest);
        };

        // walk the tree, nearest boxes first
        ngbtree::walk_nearest_first(tree, at, box_reaches_into_a_sphere, cut_by_new_point);
    }

    // check if point is in list
    HD inline bool is_among(int point, const int* list, int n) {

        for (int i = 0; i < n; i++) {
            if (list[i] == point) return true;
        }
        return false;
    }

} // namespace voronoi_cell
