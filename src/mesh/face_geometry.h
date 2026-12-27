#pragma once

//  Mesh module: implementation of face geometry

namespace mesh {

    /* ---- face geometry ---- */

    // get face centroid relative to seed of cell
    HD inline Vec face_centroid_from_seed(const MeshPointers& mesh, int cell, int face) {

        const Vec to_neighbour = periodic_difference(mesh.seed[mesh.neighbour[face]], mesh.seed[cell]);
        return face_centroid_from_seed(mesh, face, to_neighbour, frame_around(to_neighbour));
    }

    // get face centroid relative to seed (direction to neighbour and frame known already)
    HD inline Vec face_centroid_from_seed(const MeshPointers& mesh,
                                          int                 face,
                                          const Vec&          to_neighbour,
                                          const Frame&        frame) {

        // middle of the seeds, plus centroid along the tangents
        Vec centroid = 0.5 * to_neighbour;
        for (int t = 0; t < config::dim - 1; t++)
            centroid += mesh.centroid_along_face[(config::dim - 1) * (long)face + t] * frame.tangent[t];
        return centroid;
    }

    // get area below which a face of the cell counts as no face (gradients and bins)
    HD inline double negligible_area_of(const MeshPointers& mesh, int cell) {

        // sum face areas of the cell
        double surface = 0.0;
        for (int f = mesh.first_face[cell]; f < mesh.first_face[cell] + mesh.n_faces[cell]; f++)
            surface += mesh.area[f];

        return NEGLIGIBLE_FACE * surface;
    }

} // namespace mesh
