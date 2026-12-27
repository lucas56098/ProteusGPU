#pragma once

//  Signals module:
//      - finds shortest signal time to each cell from any other cell (tree walk, as Springel 2010)
//      - shortens CFL timesteps to this signal time
//      - same result on any number of ranks

#include "domain/domain.h"
#include "gas/gas.h"
#include "mesh/mesh.h"

namespace signals {

    /* ---- search data ---- */

    // stores max sound speed and velocity range of all cells below a tree node (sound < 0: no cells)
    struct Bounds {
        double sound;
        Vec    slowest; // min velocity per axis
        Vec    fastest; // max velocity per axis
    };

    // stores a cell whose shortest signal time is searched
    struct Query {
        Vec    position;
        Vec    velocity;
        double sound;
        double radius;   // cell radius
        double shortest; // shortest signal time found so far
    };

    // stores search data for other ranks (pairs of a cell in list and a rank to search on)
    struct BetweenRanks {

        // bounds of each rank
        device::Array<Bounds> of_rank{"signals: bounds of the cells of every rank", 0};

        // pairs (per cell: number and first pair; per pair: cell, sort key, order by rank, time found)
        device::Array<int>      n_pairs_of_entry{"signals: ranks of every cell of the list", 0};
        device::Array<int>      first_pair{"signals: first pair of every cell of the list", 0};
        device::Array<int>      entry_of_pair{"signals: cell of the list of every pair", 0};
        device::Array<uint64_t> key_of_pair{"signals: rank, then pair", 0};
        device::Array<int>      pair_in_order{"signals: the pairs by rank", 0};
        device::Array<double>   time_of_pair{"signals: the time found for every pair", 0};

        // queries sent to and received from other ranks
        device::Array<int>   send_count{"signals: queries for every rank", 0};
        device::Array<Query> sent{"signals: queries sent", 0};
        device::Array<Query> received{"signals: queries received", 0};
    };

    /* ---- shorten CFL timesteps ---- */

    // stores search data (kept for the next search)
    class Signals {
      public:
        // shorten CFL timesteps of all cells in list to cfl_fraction * shortest signal time
        void shorten_cfl_steps(const mesh::CellList&         cells,
                               const mesh::Mesh&             mesh,
                               const gas::PrimitivePointers& state,
                               double                        cfl_fraction,
                               double                        longest_step_that_matters, // longer steps are cut anyway
                               const domain::Domain&         domain,
                               double                        drift_margin, // max distance a seed left its rank's part
                               double*                       cfl_step);    // in/out: CFL timestep of each cell

      private:
        // tree data (velocity and sound speed of each point, bounds of each node)
        device::Array<Vec>    velocity_in_tree{"signals: velocity of every point of the tree", 0};
        device::Array<double> sound_in_tree{"signals: sound speed of every point of the tree, below 0 for a ghost seed",
                                            0};
        device::Array<Bounds> bounds_of_node{"signals: bounds below the nodes of the tree", 0};
        device::Array<int>    arrivals{"signals: arrivals at the nodes", 0};

        // query of each cell in list
        device::Array<Query> query{"signals: the cells of the list", 0};

        // search data for other ranks
        BetweenRanks between_ranks;
    };

} // namespace signals
