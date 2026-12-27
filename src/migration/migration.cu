//  Migration module: implementation of migration.h

#include "migration/migration.h"

#include <algorithm>

namespace migration {

    /* ---- plan ---- */

    // make plan for cell c to go to rank destination[c]
    void Plan::make(const int* destination, int n_cells) {

        // init
        const int n_ranks   = mpi::nranks();
        const int this_rank = mpi::rank();
        this->n_cells       = n_cells;
        leaving_order.grow_to_at_least(n_cells);
        send_count.grow_to_at_least(n_ranks);

        // find leaving cells
        int* leaving = leaving_order.data();
        n_leaving    = device::indices_where(n_cells, [=] HD(int c) { return destination[c] != this_rank; }, leaving);

        // sort them by destination (cells with the same destination keep their order)
        device::Array<uint64_t> key("migration: destinations as sort keys", n_leaving);
        uint64_t*               to_key = key.data();
        device::parallel_for(n_leaving, [=] HD(long i) { to_key[i] = (uint64_t)destination[leaving[i]]; });
        device::sort_by_key(n_leaving, key.data(), leaving);

        // count leaving cells per destination rank
        const uint64_t* first = key.data();
        const uint64_t* end   = key.data() + n_leaving;
        for (int rank = 0; rank < n_ranks; rank++) {
            const uint64_t* start_of_rank = std::lower_bound(first, end, (uint64_t)rank);
            const uint64_t* end_of_rank   = std::lower_bound(first, end, (uint64_t)rank + 1);
            send_count[rank]              = (int)(end_of_rank - start_of_rank);
        }

        // staying cells end up in the first n_staying places: find the holes there, and the staying cells behind
        const int n_staying = n_cells - n_leaving;
        place.grow_to_at_least(n_leaving);
        filler.grow_to_at_least(n_leaving);
        int* to_filler = filler.data();
        n_places =
            device::indices_where(n_staying, [=] HD(int c) { return destination[c] != this_rank; }, place.data());
        device::indices_where(n_leaving, [=] HD(int i) { return destination[n_staying + i] == this_rank; }, to_filler);
        device::parallel_for(n_places, [=] HD(long i) { to_filler[i] += n_staying; }); // index behind n_staying

        // exchange counts with all ranks
        to = mpi::blocks_of_counts(send_count.data(), n_ranks);
        mpi::counts_from_any_rank(to, 0, from);
        n_arriving = from.total;
    }

    // get number of cells after the moves (staying cells first, then arrived cells by source rank)
    int Plan::n_cells_after() const {
        return n_cells - n_leaving + n_arriving;
    }

} // namespace migration
