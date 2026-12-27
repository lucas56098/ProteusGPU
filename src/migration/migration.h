#pragma once

//  Migration module:
//      - moves cells with all their fields to other ranks (caller gives the destination of each cell)

#include "device/device.h"
#include "mpi/mpi.h"

namespace migration {

    // stores the plan of a migration (which cells leave, counts per rank, which staying cells fill the holes)
    class Plan {
      public:
        // make plan for cell c to go to rank destination[c]
        void make(const int* destination, int n_cells);

        // get number of cells after the moves (staying cells first, then arrived cells by source rank)
        int n_cells_after() const;

        // move all fields of the leaving cells (for_each_field calls a function on each cell array)
        template <typename FieldList> void move_cells(FieldList for_each_field) const;

      private:
        // cell counts
        int n_cells    = 0;
        int n_leaving  = 0;
        int n_arriving = 0;

        // leaving cells (sorted by destination) and how many go to each rank
        device::Array<int> leaving_order{"migration: cells in the order they leave", 0};
        device::Array<int> send_count{"migration: cells to every rank", 0};

        // send and receive blocks per rank
        mpi::Blocks to;
        mpi::Blocks from;

        // holes (leaving cells in the first n_cells - n_leaving places) and the staying cells behind that fill them
        int                n_places = 0;
        device::Array<int> place{"migration: places of leaving cells to fill", 0};
        device::Array<int> filler{"migration: staying cells that fill them", 0};
    };

} // namespace migration

// implementation of move_cells
#include "moves.h"
