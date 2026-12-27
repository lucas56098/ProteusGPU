#pragma once

//  Mesh module:
//      - builds the Voronoi cells of this rank's seeds (volume, centroid, faces)
//      - asks for ghost seeds in rounds, until every cell has all points that can cut it
//      - builds the whole mesh, or only lists of cells at a sync (moving mesh, individual timesteps)
//      - gives ghost cells to the ghost seeds the faces name

#include "device/device.h"
#include "domain/domain.h"
#include "ghosts/ghosts.h"
#include "ngbtree/ngbtree.h"
#include "voronoi_cell/voronoi_cell.h"

namespace mesh {

    constexpr double NEGLIGIBLE_FACE = 1e-10;   // face with at most this share of cell surface counts as no face

    /* ---- pointers for kernels ---- */

    // stores pointers to the mesh (ghost cells behind the cells)
    struct MeshPointers {

        // cells
        int           n_cells;
        int           n_ghost_cells;
        const Vec*    seed;   // in the box (ghost cell: as seen from this rank)
        const double* volume; // area in 2D (ghost cell: only with REGULARIZE_MESH_VOLUME)
        const Vec*    centroid_from_seed;

        // faces
        const int*    first_face;
        const int*    n_faces;
        const int*    neighbour;           // cell behind face (-1: wall, n_cells + g: ghost cell g)
        const double* area;                // length in 2D
        const double* centroid_along_face; // [(dim - 1) face + t]: from middle of seeds along tangent t

        // static mesh with individual timesteps: cells next to each ghost cell (else nullptr)
        const int* first_cell_next_to_ghost_cell;
        const int* cell_next_to_ghost_cell;

        double reference_radius; // REGULARIZE_MESH_VOLUME: radius a cell is compared with
    };

    // stores cells a kernel works on (all cells if cell is nullptr)
    struct CellList {
        int        n;
        const int* cell;
        HD int operator[](int i) const { return cell ? cell[i] : i; }
        bool is_every_cell() const { return cell == nullptr; }
    };

    // get list of all cells
    inline CellList every_cell(const MeshPointers& mesh) {
        return CellList{mesh.n_cells, nullptr};
    }

    /* ---- build state ---- */

    // stores faces of all cells (in the order the cells were finished)
    struct Faces {
        device::Array<int>    first_face{"mesh: first face of every cell", 0};
        device::Array<int>    n_faces{"mesh: faces of every cell", 0};
        device::Array<int>    neighbour{"mesh: neighbours", 0};
        device::Array<double> area{"mesh: face areas", 0};
        device::Array<double> centroid_along_face{"mesh: face centroids along the faces", 0};
    };

    // state of a cell in a build
    enum class Progress {
        not_in_this_build,    // left out by a build of a list
        open,                 // to be built in this round
        asks_for_more_points, // built, but a point that cuts it may be missing
        no_room_for_faces,    // certain, but its faces did not fit (built again with more room)
        certain,              // built with all points that can cut it, faces stored
    };

    // stores build counts since the last log line
    struct BuildsSinceLog {
        long long n_cells          = 0;
        long long slow             = 0; // cells built by slow tier
        long long exact            = 0; // cells built by exact tier (CPU)
        int       n_request_rounds = 0;
        int       n_lists          = 0;
    };

    // stores arrays of a build (kept for the next one)
    struct BuildWork {
        // tree of seeds, then ghost seeds (ghosts answers queries from it too)
        ngbtree::Tree      tree;
        bool               tree_holds_these_seeds = false; // no seed moved since tree was built or refit
        device::Array<Vec> points{"mesh: seeds and ghost seeds", 0};
        device::Array<int> tree_index_of_cell{"mesh: tree index of every cell", 0};

        // state of each cell
        device::Array<Progress>             progress{"mesh: progress of every cell", 0};
        device::Array<voronoi_cell::Status> status{"mesh: status of the last build of every cell", 0};
        device::Array<double>               known_radius{"mesh: radius around every seed with all points here", 0};
        device::Array<double>               next_radius{"mesh: radius every cell asks for next", 0};

        // what a cell learned in this top step (ghost seeds stay until its end, seeds move at most drift margin)
        device::Array<double> knowledge{"mesh: known radius plus twice the drift margin then", 0};
        device::Array<double> last_security_radius{"mesh: security radius at the last build", 0};

        // face counter (one int) and its value at start of the build
        device::Array<int> face_counter{"mesh: counter of faces", 0};
        int                faces_before = 0;

        // temp list of cells, and balls of the asking cells
        device::Array<int>    list{"mesh: list of cells", 0};
        device::Array<Vec>    ball_center{"mesh: centers of the balls", 0};
        device::Array<double> ball_radius{"mesh: radii of the balls", 0};

        BuildsSinceLog since_log;
    };

    /* ---- mesh ---- */

    // stores the mesh of this rank's cells
    class Mesh {
      public:
        /* ---- build ---- */

        // build mesh of the cells at positions, and their ghost cells
        void build(const Vec*            positions, // in the box, rounded to its precision
                   int                   n_cells,
                   const domain::Domain& domain,
                   ghosts::Ghosts&       ghosts);

        // forget faces (at a sync inside a top step, before the builds of lists)
        void forget_faces();

        // build cells of list at new seeds, move ghost seeds with their cells
        void build_list(const Vec*            seeds, // seeds at the sync (cells::seeds_at_sync)
                        int                   n_cells,
                        const CellList&       cells,
                        const domain::Domain& domain,
                        double                drift_margin,
                        ghosts::Ghosts&       ghosts);

        // get cells not built at this sync with a face to the list (also via ghost cells)
        CellList neighbours_not_built(const CellList& cells, ghosts::Ghosts& ghosts);

        /* ---- log ---- */

        // print one log line for the builds since the last call
        void print_builds(const ghosts::Ghosts& ghosts);

        /* ---- info ---- */

        // set radius a cell is compared with (REGULARIZE_MESH_VOLUME)
        void set_reference_radius(double radius) { reference_radius = radius; }

        // get pointers for kernels
        MeshPointers pointers() const;

        // get tree of the last build
        ngbtree::TreePointers tree() const;

        // get point of each tree index (cell, or n_cells + g for ghost seed g)
        const int* point_of_tree_index() const;

      private:
        // cells
        int                   n_cells          = 0;
        int                   n_ghost_cells    = 0;
        double                reference_radius = 0.0;
        device::Array<Vec>    seed{"mesh: seeds", 0};
        device::Array<double> volume{"mesh: volumes", 0};
        device::Array<Vec>    centroid_from_seed{"mesh: centroids relative to the seeds", 0};

        // faces and build work
        Faces     faces;
        BuildWork work;

        // static mesh with individual timesteps: cells next to each ghost cell
        device::Array<int> first_cell_next_to_ghost_cell{"mesh: first cell next to every ghost cell", 0};
        device::Array<int> cell_next_to_ghost_cell{"mesh: cells next to the ghost cells", 0};

        // moving mesh with individual timesteps: cells built at this sync, temp memory of neighbours_not_built
        device::Array<bool> built_at_sync{"mesh: cells built at this sync", 0};
        device::Array<bool> wanted{"mesh: cells next to a list", 0};
        device::Array<bool> wanted_ghost_cell{"mesh: ghost cells next to a list", 0};
        device::Array<int>  neighbours{"mesh: cells next to a list, not built yet", 0};
    };

    /* ---- face geometry ---- */

    // get face centroid relative to seed of cell
    HD inline Vec face_centroid_from_seed(const MeshPointers& mesh, int cell, int face);

    // get face centroid relative to seed (direction to neighbour and frame known already)
    HD inline Vec face_centroid_from_seed(const MeshPointers& mesh,
                                          int                 face,
                                          const Vec&          to_neighbour,
                                          const Frame&        frame);

    // get area below which a face of the cell counts as no face (gradients and bins)
    HD inline double negligible_area_of(const MeshPointers& mesh, int cell);

} // namespace mesh

// implementation of face geometry
#include "face_geometry.h"
