#pragma once

//  Voronoi cell module:
//      - builds one Voronoi cell: cuts a start box by the planes to the neighbours (Ray et al. 2018)
//      - finds the points that can still cut it with a tree walk (security radius)
//      - calculates volume, centroid and faces in a fixed order (same bits for any order of the cuts)
//      - decides cuts too close to call for doubles with exact tests (CPU only)

#include "math/math.h"
#include "ngbtree/ngbtree.h"

#include <cstdint>
#include <type_traits>

namespace voronoi_cell {

    /* ---- status and geometry ---- */

    // state of a build (anything but ok leaves the cell unfinished)
    enum class Status {
        ok,
        too_many_planes,         // no room for more planes
        too_many_corners,        // no room for more corners
        broken_ring,             // ring of planes around the cut away corners does not close
        needs_exact_tests,       // cut too close to call with doubles
        two_points_at_one_place, // found by the exact tests
    };

    // stores volume (area in 2D) and centroid relative to the seed
    struct CellGeometry {
        double volume;
        Vec    centroid_from_seed;
    };

    /* ---- cell ---- */

    // stores a cell while it is built (EXACT: decides every cut with exact tests, CPU only)
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT = false> class Cell {
      public:
        /* ---- build ---- */

        // start as the box plus a margin of half a box on every side
        HD Cell(int seed, const Vec* positions);

        // cut cell by the plane halfway between seed and point (seed side stays)
        HD void cut_by(int point);

        // check if point is beyond security radius (then it and all farther points cannot cut)
        HD bool is_finished_before(int point) const;

        // get status of the build
        HD Status status() const { return current_status; }

        // get corner spheres through the seed that reach inside a squared distance (returns how many)
        HD int corner_spheres(Vec*    centre,         // out
                              double* squared_radius, // out
                              double  inside,         // squared distance from seed they must reach
                              double& largest) const; // out: largest squared radius

        /* ---- geometry ---- */

        // calc volume and centroid, call store_face for each face in fixed order
        template <typename FaceFunction>
        HD CellGeometry compute_geometry(FaceFunction store_face) const; // gets neighbour (-1: wall), area, centroid

        // count faces
        HD int number_of_faces() const;

        // get security radius: twice the distance to the farthest corner (with margin)
        HD double security_radius() const;

      private:
        // index of a plane (one byte while at most 254 planes, END_OF_RING is none)
        using PlaneIndex                        = typename std::conditional<(MAX_PLANES < 255), uint8_t, int>::type;
        static constexpr PlaneIndex END_OF_RING = (PlaneIndex)(-1);

        // index of a corner (one byte while at most 254 corners)
        using CornerIndex = typename std::conditional<(MAX_CORNERS < 255), uint8_t, int>::type;

        // stores plane (points x with normal . x + offset >= 0 are inside)
        struct Plane {
            Vec    normal;
            double offset;
            double scale; // bounds the size of its numbers
        };

        // stores corner (its dim planes)
        struct Corner {
            PlaneIndex plane[config::dim];
        };

        // stores corners of each plane (3D), with the two planes after the plane in each corner
        struct CornersOfPlanes {
            short       end[MAX_PLANES]; // corners of plane p end at end[p] (and begin at end[p - 1])
            CornerIndex corner[3 * MAX_CORNERS];
            PlaneIndex  second_plane[3 * MAX_CORNERS];
            PlaneIndex  third_plane[3 * MAX_CORNERS];
        };

        // stores corner position before the division (numerator / denominator)
        struct UndividedPosition {
            Vec    numerator;
            double denominator;
        };

        // points, seed and status
        const Vec* positions;
        Vec        seed_position;
        Status     current_status = Status::ok;

        // planes (the first 2 dim are the walls of the box, with point -1)
        int   point_of_plane[MAX_PLANES];
        Plane planes[MAX_PLANES];
        int   n_planes;

        // corners (corners the last cut removed are parked behind the n_corners corners)
        Corner corners[MAX_CORNERS];
        double squared_distance_from_seed[MAX_CORNERS];
        int    n_corners;
        int    n_cut_away;

        // ring of planes around the cut away corners
        PlaneIndex first_in_ring;
        PlaneIndex next_in_ring[MAX_PLANES];

        // squared distance to the farthest corner (while no cut changed the cell)
        mutable bool   farthest_corner_known     = false;
        mutable double farthest_squared_distance = 0.0;

        // helpers for build (defined in cell.h)
        HD int add_plane(int point);
        HD void park_cut_away_corners(int new_plane, const Plane& equation);
        HD void link_ring_around_cut_away_corners();
        HD void add_corners_along_ring(int plane);
        HD void add_corner(PlaneIndex a, PlaneIndex b, PlaneIndex c);
        HD void fill_corner(int c);
        HD bool is_cut_away(const Corner& corner, int new_plane, const Plane& equation);
        HD Plane equation_of_plane(int p) const;
        HD UndividedPosition position_of(const Corner& corner) const;
        HD void find_farthest_corner() const;

        // helpers for geometry (defined in geometry.h)
        HD bool plane_comes_before(int a, int b) const;
        HD int faces_in_fixed_order(PlaneIndex* face) const;
        HD void mark_planes_with_corners(bool* has_corners) const;
        HD void list_corners_of_planes(CornersOfPlanes& list) const;
        HD int corners_around_face(int face, const CornersOfPlanes& list, CornerIndex* ring) const;
        HD Vec position_relative_to_seed(Corner corner) const;

        // helpers for exact tests (CPU only, defined in cell.h)
        bool exactly_cut_away(const Corner& corner, int new_plane);
        UndividedPosition exact_position_of(const Corner& corner) const;
        bool exactly_turns_left(int a, int b) const;
        void point_for_exact_tests(int p, double* out) const;
    };

    /* ---- build ---- */

    // cut cell by the K nearest neighbours of seed, then by the points a tree walk finds
    template <int K, int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD void build_cell(const ngbtree::TreePointers&          tree,
                       int                                   seed,
                       Cell<MAX_PLANES, MAX_CORNERS, EXACT>& cell); // made as Cell(seed, tree.positions)

} // namespace voronoi_cell

// implementation of build, cell and geometry
#include "build_cell.h"
#include "cell.h"
#include "geometry.h"
