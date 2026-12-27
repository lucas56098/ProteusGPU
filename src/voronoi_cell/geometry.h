#pragma once

//  Voronoi cell module: implementation of geometry (volume, centroid, faces, security radius)

#include "cell.h"

#include <cmath>

namespace voronoi_cell {

    /* ---- geometry ---- */

    // calc volume and centroid, call store_face for each face in fixed order
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    template <typename FaceFunction>
    HD CellGeometry Cell<MAX_PLANES, MAX_CORNERS, EXACT>::compute_geometry(FaceFunction store_face) const {

        // corners relative to seed (small cells keep their digits)
        Vec corner_position[MAX_CORNERS];
        for (int c = 0; c < n_corners; c++)
            corner_position[c] = position_relative_to_seed(corners[c]);

        // faces in fixed order (so the bits do not depend on the order of the cuts)
        PlaneIndex face[MAX_PLANES];
        const int  n_faces = faces_in_fixed_order(face);

        // corners of each plane (3D)
        CornersOfPlanes corners_of_planes;
        if constexpr (config::dim == 3) list_corners_of_planes(corners_of_planes);

        // sum triangles (2D) or tetrahedra (3D) between the seed and the faces
        double volume = 0.0;
        Vec    volume_times_centroid{};
        for (int f = 0; f < n_faces; f++) {

            // corners around the face
            CornerIndex ring[MAX_PLANES];
            const int   n_ring = corners_around_face(face[f], corners_of_planes, ring);
            const Vec   first  = corner_position[ring[0]];

            double area          = 0.0;
            Vec    face_centroid = first;
            if constexpr (config::dim == 2) { // 2D: face is a line, triangle with the seed
                const Vec    last          = corner_position[ring[1]];
                const double triangle_area = 0.5 * det2x2(first[0], first[1], last[0], last[1]);
                area                       = sqrt(norm2(last - first));
                face_centroid              = 0.5 * (first + last);
                volume += triangle_area;
                volume_times_centroid += (triangle_area / 3.0) * (first + last);
            } else { // 3D: fan of triangles from the first corner, tetrahedra with the seed
                Vec area_times_centroid{};
                for (int i = 1; i + 1 < n_ring; i++) {
                    const Vec    second             = corner_position[ring[i]];
                    const Vec    third              = corner_position[ring[i + 1]];
                    const double triangle_area      = 0.5 * sqrt(norm2(cross(second - first, third - first)));
                    const double tetrahedron_volume = dot(first, cross(second, third)) / 6.0;
                    area += triangle_area;
                    area_times_centroid += (triangle_area / 3.0) * (first + second + third);
                    volume += tetrahedron_volume;
                    volume_times_centroid += (tetrahedron_volume / 4.0) * (first + second + third);
                }
                if (area > 0.0) face_centroid = area_times_centroid / area;
            }

            // store face
            store_face(point_of_plane[face[f]], area, seed_position + face_centroid);
        }

        return CellGeometry{volume, volume_times_centroid / volume};
    }

    // count faces
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD int Cell<MAX_PLANES, MAX_CORNERS, EXACT>::number_of_faces() const {

        // planes with corners
        bool has_corners[MAX_PLANES];
        mark_planes_with_corners(has_corners);
        int n_faces = 0;
        for (int p = 0; p < n_planes; p++) {
            if (has_corners[p]) n_faces++;
        }
        return n_faces;
    }

    // get security radius: twice the distance to the farthest corner (with margin)
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD double Cell<MAX_PLANES, MAX_CORNERS, EXACT>::security_radius() const {

        // same margin as is_finished_before
        if (!farthest_corner_known) find_farthest_corner();
        return 2.0 * sqrt(SECURITY_MARGIN * farthest_squared_distance);
    }

    /* ---- helpers for fixed order ---- */

    // list faces in fixed order (returns how many)
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD int Cell<MAX_PLANES, MAX_CORNERS, EXACT>::faces_in_fixed_order(PlaneIndex* face) const {

        // planes with corners
        bool has_corners[MAX_PLANES];
        mark_planes_with_corners(has_corners);

        // sort them into fixed order (insertion sort)
        int n_faces = 0;
        for (int p = 0; p < n_planes; p++) {
            if (!has_corners[p]) continue;
            int i = n_faces++;
            while (i > 0 && plane_comes_before(p, face[i - 1])) {
                face[i] = face[i - 1];
                i--;
            }
            face[i] = (PlaneIndex)p;
        }
        return n_faces;
    }

    // check if plane a comes before b in fixed order (walls first, then by position of the point)
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD bool Cell<MAX_PLANES, MAX_CORNERS, EXACT>::plane_comes_before(int a, int b) const {

        // walls first, by number
        const bool a_is_wall = (a < 2 * config::dim);
        const bool b_is_wall = (b < 2 * config::dim);
        if (a_is_wall || b_is_wall) return a_is_wall && (!b_is_wall || a < b);

        // then by position of the point: x, then y, then z (normal = seed - point, so smaller point has larger normal)
        const Vec& normal_a = planes[a].normal;
        const Vec& normal_b = planes[b].normal;
        for (int d = 0; d < config::dim; d++) {
            if (normal_a[d] != normal_b[d]) return normal_a[d] > normal_b[d];
        }
        return false;
    }

    // mark planes that have corners
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD void Cell<MAX_PLANES, MAX_CORNERS, EXACT>::mark_planes_with_corners(bool* has_corners) const {

        for (int p = 0; p < n_planes; p++)
            has_corners[p] = false;
        for (int c = 0; c < n_corners; c++)
            for (int d = 0; d < config::dim; d++)
                has_corners[corners[c].plane[d]] = true;
    }

    // list corners of each plane (3D, corners stay in their order on each plane)
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD void Cell<MAX_PLANES, MAX_CORNERS, EXACT>::list_corners_of_planes(CornersOfPlanes& list) const {

        // count corners of each plane
        for (int p = 0; p < n_planes; p++)
            list.end[p] = 0;
        for (int c = 0; c < n_corners; c++) {
            for (int e = 0; e < 3; e++)
                list.end[corners[c].plane[e]]++;
        }

        // start of each plane's block (end moves to the real end while filling)
        int entries = 0;
        for (int p = 0; p < n_planes; p++) {
            const int on_plane = list.end[p];
            list.end[p]        = entries;
            entries += on_plane;
        }

        // fill blocks: corner, and the two planes after the plane in the corner
        for (int c = 0; c < n_corners; c++) {
            for (int e = 0; e < 3; e++) {
                const int entry          = list.end[corners[c].plane[e]]++;
                list.corner[entry]       = (CornerIndex)c;
                list.second_plane[entry] = corners[c].plane[(e + 1) % 3];
                list.third_plane[entry]  = corners[c].plane[(e + 2) % 3];
            }
        }
    }

    // list corners around a face in order (returns how many; 2D: counterclockwise, 3D: normal out of the cell)
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD int Cell<MAX_PLANES, MAX_CORNERS, EXACT>::corners_around_face(int                    face,
                                                                     const CornersOfPlanes& list,
                                                                     CornerIndex*           ring) const {

        if constexpr (config::dim == 2) { // 2D: the two corners of the line
            (void)list;
            ring[0] = 0;
            ring[1] = 0;
            for (int c = 0; c < n_corners; c++) {
                if (corners[c].plane[0] == face) ring[0] = (CornerIndex)c;
                if (corners[c].plane[1] == face) ring[1] = (CornerIndex)c;
            }
            return 2;
        } else { // 3D: chain the corners by their planes
            // corners on the face, with the two planes after the face in each
            ring[0]                           = 0;
            const int          begin          = (face == 0) ? 0 : list.end[face - 1];
            const int          n              = list.end[face] - begin;
            const CornerIndex* corner_on_face = &list.corner[begin];
            const PlaneIndex*  second_plane   = &list.second_plane[begin];
            const PlaneIndex*  third_plane    = &list.third_plane[begin];

            // start at corner whose second plane comes first
            int current = 0;
            for (int i = 1; i < n; i++) {
                if (plane_comes_before(second_plane[i], second_plane[current])) current = i;
            }

            // next corner has the third plane of this one as its second
            for (int k = 0; k < n; k++) {
                ring[k]  = corner_on_face[current];
                int next = 0;
                while (next < n && second_plane[next] != third_plane[current])
                    next++;
                if (next == n) return k + 1;
                current = next;
            }
            return n;
        }
    }

    // calc corner position relative to seed (planes sorted into fixed order first)
    template <int MAX_PLANES, int MAX_CORNERS, bool EXACT>
    HD Vec Cell<MAX_PLANES, MAX_CORNERS, EXACT>::position_relative_to_seed(Corner corner) const {

        // sort planes into fixed order (their order in a corner only says which way it turns)
        for (int i = 1; i < config::dim; i++) {
            for (int j = i; j > 0 && plane_comes_before(corner.plane[j], corner.plane[j - 1]); j--) {
                const PlaneIndex swapped = corner.plane[j];
                corner.plane[j]          = corner.plane[j - 1];
                corner.plane[j - 1]      = swapped;
            }
        }

        // solve, then relative to seed
        const UndividedPosition position = position_of(corner);
        return position.numerator / position.denominator - seed_position;
    }

} // namespace voronoi_cell
