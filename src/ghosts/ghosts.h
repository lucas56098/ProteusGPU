#pragma once

//  Ghosts module:
//      - gets ghost seeds: copies of cells inside the balls of the mesh (from other ranks or periodic)
//      - gives ghost cells (places for values) to the ghost seeds the mesh uses
//      - copies fields of cells into their ghost cells
//      - moves ghost seeds with their cells

#include "device/device.h"
#include "domain/domain.h"
#include "mpi/mpi.h"
#include "ngbtree/ngbtree.h"

#include <cstdint>
#include <vector>

namespace ghosts {

    /* ---- pointers for kernels ---- */

    // stores pointers to ghost seeds and ghost cells
    struct GhostPointers {
        int        n_ghost_seeds; // ghost seed g is tree point n_cells + g
        const Vec* position;      // seen from this rank (outside [0, 1) for periodic copy)
        const int* owner;         // rank of its cell
        const int* cell_on_owner;
        const int* shift;         // periodic shift from cell to ghost seed
        int        n_ghost_cells; // values of ghost cell at n_cells + ghost_cell in field arrays
        const int* ghost_cell;    // of each ghost seed (-1 if none)
        const int* ghost_seed;    // of each ghost cell
    };

    /* ---- items sent in a build ---- */

    // stores ball one rank asks another for (center in frame of the owner)
    struct Query {
        Vec    center;
        double radius;
        int    shift; // periodic shift the answers get
    };

    // stores cell inside a query, as its owner sends it back
    struct Answer {
        Vec position; // moved by the shift into frame of asker
        int cell;     // cell on owner
        int shift;
    };

    // stores items to or from each rank (block of rank r: count[r] items from first[r] on)
    template <typename Item> struct ItemsByRank {
        int                 total = 0;
        device::Array<Item> items{"ghosts: items to or from the ranks", 0};
        device::Array<int>  count{"ghosts: items per rank", 0};
        device::Array<int>  first{"ghosts: first item per rank", 0};
    };

    // stores cells found in the queries that came (key: asker, cell, shift)
    struct Hits {
        // all hits
        int                     n = 0;
        device::Array<uint64_t> key{"ghosts: keys of the hits", 0};
        device::Array<int>      tree_index{"ghosts: tree indices of the hits", 0};
        device::Array<int>      count_of_query{"ghosts: hits per query", 0};
        device::Array<int>      first_of_query{"ghosts: first hit per query", 0};

        // new hits (not sent before in this build, in key order)
        int                     n_new = 0;
        device::Array<int>      new_hit{"ghosts: new hits", 0};
        device::Array<uint64_t> new_key{"ghosts: keys of the new hits", 0};
        device::Array<int>      new_tree_index{"ghosts: tree indices of the new hits", 0};
    };

    // stores new ghost cell, as its owner learns of it
    struct NewGhostCell {
        int cell;  // cell on owner
        int asker; // rank that holds the ghost cell
    };

    /* ---- ghosts ---- */

    // stores ghost seeds, ghost cells and what this rank sent
    class Ghosts {
      public:
        /* ---- build ---- */

        // forget ghost seeds, ghost cells and sent cells
        void start_new_build();

        // add cells in the balls as ghost seeds (returns balls asked for by all ranks)
        long long add_cells_in_balls(const Vec*            center,
                                     const double*         radius,
                                     int                   n_balls,
                                     double                drift_margin, // widens balls (seeds may have left rank)
                                     const domain::Domain& domain,
                                     const ngbtree::Tree&  tree,         // tree of the cells (input index < n_cells)
                                     int                   n_cells);

        // give ghost cell to each used ghost seed without one (behind the old ghost cells)
        void give_ghost_cells_to(const bool* used, int n_cells);

        // parts of give_ghost_cells_to (public only because nvcc needs GPU loops in public functions)
        void number_new_ghost_cells(const bool* used);
        void order_ghost_cells_by_owner(int n_cells);
        void tell_owners_of_new_ghost_cells(int old_ghost_cells);

        /* ---- copies to ghost cells ---- */

        // copy fields of cells to their ghost cells (for_each_field calls a function on each cell array)
        template <typename FieldList> void copy_to_ghost_cells(int n_cells, FieldList for_each_field);

        // copy fields only to the new ghost cells of the last give_ghost_cells_to
        template <typename FieldList> void copy_to_new_ghost_cells(FieldList for_each_field);

        // find cells and ghost cells whose step ends at tick
        void find_active_cells(const int* end, // end tick of cells and ghost cells
                               int        tick);

        // copy fields of active cells to their ghost cells
        template <typename FieldList>
        void copy_active_to_ghost_cells(bool every_cell_is_active, int n_cells, FieldList for_each_field);

        /* ---- move and mark ---- */

        // move ghost seeds to the seeds of their cells (plus periodic shift)
        void move_to(const Vec* seeds, // seeds of cells and ghost cells
                     int        n_cells);

        // mark cells whose ghost cell is marked on any rank
        void mark_cells_of_ghost_cells(int n_cells, const bool* marked_ghost_cell, bool* marked_cell);

        /* ---- info ---- */

        // get pointers for kernels
        GhostPointers pointers() const;

        // count other ranks this rank exchanges ghosts with (in this build)
        int n_partner_ranks() const;

      private:
        // ghost seeds
        int                n_ghost_seeds = 0;
        device::Array<Vec> position{"ghosts: positions", 0};
        device::Array<int> owner{"ghosts: owners", 0};
        device::Array<int> cell_on_owner{"ghosts: cells on their owners", 0};
        device::Array<int> shift{"ghosts: periodic shifts", 0};

        // sorted keys of the cells sent in this build (so none is sent twice)
        int                     n_sent = 0;
        device::Array<uint64_t> sent{"ghosts: sent keys", 0};
        device::Array<uint64_t> merged_sent{"ghosts: sent keys", 0};

        // ghost cells (their numbers stay until the next build)
        int                n_ghost_cells   = 0;
        int                n_seeds_checked = 0; // ghost seeds with ghost_cell set (-1 or a ghost cell)
        device::Array<int> ghost_cell{"ghosts: ghost cell of every ghost seed", 0};
        device::Array<int> ghost_seed{"ghosts: ghost seed of every ghost cell", 0};

        // ranks asking this rank, and ranks this rank asks (in this build)
        std::vector<int> askers;
        std::vector<int> owners;

        // ghost cells sorted by owner (order the values from the owners come in)
        device::Array<int>      ghost_cell_place_by_owner{"ghosts: places of the ghost cells by owner", 0};
        device::Array<int>      ghost_cell_by_owner{"ghosts: ghost cells by owner", 0};
        device::Array<uint64_t> owner_of_ghost_cell_by_owner{"ghosts: owners of the ghost cells, sorted", 0};

        // blocks of the copies, and cells sent sorted by asker
        mpi::Blocks             ghost_cells_from_owners;
        mpi::Blocks             cells_to_askers;
        int                     n_cells_sent = 0;
        device::Array<int>      cell_sent{"ghosts: cells sent, by asking rank", 0};
        device::Array<uint64_t> asker_of_cell_sent{"ghosts: asking ranks of the cells sent, sorted", 0};

        // last give_ghost_cells_to: new ghost cells of this rank, and new ones of other ranks
        mpi::Blocks                 new_from_owners;
        mpi::Blocks                 new_to_askers;
        device::Array<int>          new_by_owner{"ghosts: new ghost cells, in the order by owner", 0};
        device::Array<int>          place_of_new_ghost_cell{"ghosts: places of the new ghost cells by owner", 0};
        device::Array<NewGhostCell> new_to_tell_owners{"ghosts: new ghost cells to tell their owners", 0};
        device::Array<NewGhostCell> new_told_by_askers{"ghosts: new ghost cells of other ranks", 0};
        device::Array<int>          cell_of_new_asked{"ghosts: cells of the new ghost cells of other ranks", 0};

        // copies of the active cells at a sync
        mpi::Blocks        active_to_askers;
        mpi::Blocks        active_from_owners;
        int                n_active_cells_sent  = 0;
        int                n_active_ghost_cells = 0;
        device::Array<int> active_place_sent{"ghosts: places of the active cells sent", 0};
        device::Array<int> active_cell_sent{"ghosts: active cells sent", 0};
        device::Array<int> active_place_by_owner{"ghosts: places of the active ghost cells by owner", 0};
        device::Array<int> active_ghost_cell{"ghosts: active ghost cells", 0};

        // temp memory (kept so the next call reuses it)
        device::Array<char> values_sent{"ghosts: values sent to the ghost cells", 0};
        device::Array<char> values_received{"ghosts: values received for the ghost cells", 0};
        ItemsByRank<Query>  queries_out, queries_in;
        ItemsByRank<Answer> answers_out, answers_in;
        device::Array<int>  next_place{"ghosts: next place in the block of a rank", 0};
        Hits                hits;
    };

} // namespace ghosts

// implementation of the copy functions
#include "ghost_cells.h"
