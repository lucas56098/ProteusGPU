#pragma once

//  Domain module: implementation of owners (walk over the cubes of the Hilbert curve)

#include "keys/keys.h"

namespace domain {

    /* ---- constants and helpers ---- */

    constexpr int    CHILDREN_OF_CUBE  = 1 << config::dim;                                  // children of a cube
    constexpr int    MAX_WAITING_CUBES = (CHILDREN_OF_CUBE - 1) * keys::HILBERT_LEVELS + 1; // max cubes in a walk
    constexpr double ROOM_SAFETY       = 1e-10;                                             // margin for rounding

    // stores a cube of the Hilbert curve (holds one stretch of keys)
    struct Cube {
        int          level;              // side 2^-level
        unsigned int corner[config::dim]; // lower corner at corner * 2^-level
    };

    // helpers (defined at end of file)
    HD inline int owner_of_key(const DomainPointers& domain, uint64_t key);
    HD inline double squared_distance_to_cube(const Cube& cube, const Vec& position);
    HD inline Cube child_of(const Cube& cube, int child);

    /* ---- owners ---- */

    // get owner rank of a point
    HD inline int owner_of(const DomainPointers& domain, const Vec& position) {
        return owner_of_key(domain, keys::hilbert_key(position));
    }

    // call function(rank) for each rank whose part the ball touches (a rank can come more than once)
    template <typename Function>
    HD void for_each_rank_touched_by_ball(const DomainPointers& domain,
                                          const Vec&            center,
                                          double                radius,
                                          Function              function) {

        // walk cubes from the whole box down
        Cube waiting[MAX_WAITING_CUBES];
        int  n_waiting       = 0;
        waiting[n_waiting++] = Cube{0, {}};
        while (n_waiting > 0) {

            // skip cubes the ball does not reach
            const Cube cube = waiting[--n_waiting];
            if (squared_distance_to_cube(cube, center) > radius * radius) continue;

            // cube of a single rank: call function for it
            uint64_t first, last;
            keys::hilbert_keys_of_cube(cube.level, cube.corner, &first, &last);
            const int owner = owner_of_key(domain, first);
            if (owner == owner_of_key(domain, last)) {
                function(owner);
                continue;
            }

            // cube of several ranks: walk its children
            for (int child = 0; child < CHILDREN_OF_CUBE; child++)
                waiting[n_waiting++] = child_of(cube, child);
        }
    }

    // check if a ball lies inside the box and touches no other rank
    HD inline bool ball_is_inside_this_rank(const DomainPointers& domain, const Vec& center, double radius) {

        // ball reaches past the box edge: periodic copies belong to no rank
        for (int d = 0; d < config::dim; d++) {
            if (center[d] - radius < 0.0 || center[d] + radius >= 1.0) return false;
        }

        // ball inside the own cube: no walk needed
        if (radius < (1.0 - ROOM_SAFETY) * room_in_own_cube(domain, center)) return true;

        // else walk
        bool only_this_rank = true;
        for_each_rank_touched_by_ball(domain, center, radius, [&](int rank) {
            if (rank != domain.this_rank) only_this_rank = false;
        });
        return only_this_rank;
    }

    // get room around a point inside the largest cube of this rank only (0 if none)
    HD inline double room_in_own_cube(const DomainPointers& domain, const Vec& position) {

        // point not on this rank: no room
        const uint64_t first_here = domain.cuts[domain.this_rank];
        const uint64_t end_here   = domain.cuts[domain.this_rank + 1];
        const uint64_t key        = keys::hilbert_key(position);
        if (key < first_here || key >= end_here) return 0.0;

        // find the largest cube around the point with keys of this rank only (from the whole box down)
        for (int level = 0; level <= keys::HILBERT_LEVELS; level++) {
            const int      unused = config::dim * (keys::HILBERT_LEVELS - level); // key bits below this level
            const uint64_t first  = (key >> unused) << unused;
            const uint64_t last   = first + ((1ull << unused) - 1);
            if (first < first_here || last >= end_here) continue;

            // room: distance to the nearest wall of that cube
            const double side = 1.0 / (double)(1ull << level);
            double       room = INFINITY;
            for (int d = 0; d < config::dim; d++) {
                const double low = (double)(keys::box_cell(position[d]) >> (keys::HILBERT_LEVELS - level)) * side;
                room             = fmin(room, fmin(position[d] - low, low + side - position[d]));
            }
            return fmax(room, 0.0);
        }

        return 0.0;
    }

    /* ---- helpers ---- */

    // get owner rank of a key (last rank whose cut is at or below key)
    HD inline int owner_of_key(const DomainPointers& domain, uint64_t key) {

        // binary search over the cuts
        int low  = 0;
        int high = domain.n_ranks;
        while (high - low > 1) {
            const int middle = (low + high) / 2;
            if (domain.cuts[middle] <= key) {
                low = middle;
            } else {
                high = middle;
            }
        }

        return low;
    }

    // calc squared distance from point to cube (zero inside, exact as the side is a power of two)
    HD inline double squared_distance_to_cube(const Cube& cube, const Vec& position) {

        const double side = 1.0 / (double)(1ull << cube.level);
        Vec          gap{};
        for (int d = 0; d < config::dim; d++) {
            const double low  = cube.corner[d] * side;
            const double high = low + side;
            if (position[d] < low) gap[d] = low - position[d];
            if (position[d] > high) gap[d] = position[d] - high;
        }
        return norm2(gap);
    }

    // get child of a cube (bit d of child: step along axis d)
    HD inline Cube child_of(const Cube& cube, int child) {

        Cube result{};
        result.level = cube.level + 1;
        for (int d = 0; d < config::dim; d++)
            result.corner[d] = 2 * cube.corner[d] + ((child >> d) & 1);
        return result;
    }

} // namespace domain
