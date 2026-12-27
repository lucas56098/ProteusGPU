#pragma once

//  Domain module:
//      - cuts the Hilbert curve into one part per rank (by number of cells or by work)
//      - finds the owner rank of a point, and the ranks a ball touches

#include "device/device.h"
#include "math/math.h"

#include <cstdint>

namespace domain {

    constexpr double MOST_CELLS_OVER_MEAN = 1.1;   // cut again if the busiest rank has more than this times the mean

    struct DomainPointers;

    /* ---- cuts ---- */

    // stores the cuts (same on all ranks)
    class Domain {
      public:
        // cut curve so that each rank gets the same number of cells
        void cut_by_number_of_cells(const Vec* positions, int n_cells);

        // cut curve so that each rank gets the same work (returns true if most_cells limited it)
        bool cut_by_work(const Vec* positions, const long* work, int n_cells, long long most_cells);

        // get pointers for GPU kernels
        DomainPointers pointers() const;

      private:
        int                     n_ranks = 0;
        device::Array<uint64_t> cuts{"domain: cuts", 0};
    };

    // stores pointers to the cuts (for GPU kernels)
    struct DomainPointers {
        int             n_ranks;
        int             this_rank;
        const uint64_t* cuts; // n_ranks + 1 keys: 0 first, end of the curve last
    };

    /* ---- balance ---- */

    // check if the busiest rank has too many cells / too much work
    bool is_unbalanced(int n_cells);
    bool is_unbalanced_by_work(const long* work, int n_cells);

    // get cells / work of the busiest rank, as multiple of the mean
    double imbalance(int n_cells);
    double imbalance_by_work(const long* work, int n_cells);

    /* ---- owners ---- */

    // get owner rank of a point
    HD inline int owner_of(const DomainPointers& domain, const Vec& position);

    // call function(rank) for each rank whose part the ball touches (a rank can come more than once)
    template <typename Function>
    HD void for_each_rank_touched_by_ball(const DomainPointers& domain,
                                          const Vec&            center,
                                          double                radius,
                                          Function              function);

    // check if a ball lies inside the box and touches no other rank
    HD inline bool ball_is_inside_this_rank(const DomainPointers& domain, const Vec& center, double radius);

    // get room around a point inside the largest cube of this rank only (0 if none)
    HD inline double room_in_own_cube(const DomainPointers& domain, const Vec& position);

} // namespace domain

// implementation of owners
#include "owners.h"
