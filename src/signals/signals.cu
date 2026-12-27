//  Signals module: implementation of signals.h (as Arepo's tree-based timesteps, Springel 2010)

#include "signals/signals.h"

#include "mpi/mpi.h"
#include "timers/timers.h"

#include <cmath>
#include <cstring>
#include <vector>

namespace signals {

    /* ---- constants and helpers ---- */

    namespace {

        constexpr int    THREADS_PER_BLOCK             = 64;      // GPU launch settings of the tree walk
        constexpr int    MIN_BLOCKS_PER_MULTIPROCESSOR = 16;
        constexpr double BOUND_SAFETY                  = 1e-10;   // margin on bounds (so rounding never skips a cell)
        constexpr int    RANKS_REMEMBERED              = 16;      // ranks remembered per cell (to not send twice)

        // helpers (defined at end of file)
        void put_cells_in_tree_order(const ngbtree::TreePointers&  tree,
                                     const int*                    point,
                                     int                           n_cells,
                                     const gas::PrimitivePointers& state,
                                     Vec*                          velocity_in_tree,
                                     double*                       sound_in_tree);
        HD Query query_of_cell(int                           cell,
                               const mesh::MeshPointers&     mesh,
                               const gas::PrimitivePointers& state,
                               double                        shortest);
        HD double shortest_time(const Query&                 query,
                                const ngbtree::TreePointers& tree,
                                const Vec*                   velocity_in_tree,
                                const double*                sound_in_tree,
                                const Bounds*                bounds_of_node);
        void search_other_ranks(const mesh::CellList&         cells,
                                const ngbtree::TreePointers&  tree,
                                const mesh::MeshPointers&     mesh,
                                const gas::PrimitivePointers& state,
                                const Vec*                    velocity_in_tree,
                                const double*                 sound_in_tree,
                                const Bounds*                 bounds_of_node,
                                Query*                        query,
                                const domain::DomainPointers& domain,
                                double                        drift_margin,
                                BetweenRanks&                 between);
        Bounds gather_bounds_of_ranks(const Bounds& mine, int n_ranks, device::Array<Bounds>& of_rank);
        template <typename Function>
        HD void for_each_rank_that_might_reach(const Query&                  query,
                                               const domain::DomainPointers& domain,
                                               const Bounds*                 of_rank,
                                               const Bounds&                 of_all,
                                               double                        drift_margin,
                                               Function                      function);
        HD Bounds bounds_of_point(const Vec& velocity, double sound);
        HD Bounds combined(const Bounds& a, const Bounds& b);
        HD double sound_speed_of(const gas::Primitive& w);
        HD double time_at_least(const Query& query, const Vec& box_min, const Vec& box_max, const Bounds& bounds);
        HD double time_at_least_from_beyond(const Query& query, double distance, const Bounds& bounds);
        HD double signal_time(const Query& query, const Vec& seed, const Vec& velocity, double sound);

    } // namespace

    /* ---- shorten CFL timesteps ---- */

    // shorten CFL timesteps of all cells in list to cfl_fraction * shortest signal time
    void Signals::shorten_cfl_steps(const mesh::CellList&         cells,
                                    const mesh::Mesh&             mesh,
                                    const gas::PrimitivePointers& state,
                                    double                        cfl_fraction,
                                    double                        longest_step_that_matters,
                                    const domain::Domain&         domain,
                                    double                        drift_margin,
                                    double*                       cfl_step) {

        const mesh::MeshPointers    on_mesh = mesh.pointers();
        const ngbtree::TreePointers tree    = mesh.tree();

        // velocity and sound speed of each tree point, bounds of each tree node
        {
            const timers::Scope timer("BOUNDS");
            this->velocity_in_tree.grow_to_at_least(tree.n_points);
            this->sound_in_tree.grow_to_at_least(tree.n_points);
            this->bounds_of_node.grow_to_at_least(tree.n_points);
            arrivals.grow_to_at_least(tree.n_points);
            Vec*    velocity_in_tree = this->velocity_in_tree.data();
            double* sound_in_tree    = this->sound_in_tree.data();
            put_cells_in_tree_order(
                tree, mesh.point_of_tree_index(), on_mesh.n_cells, state, velocity_in_tree, sound_in_tree);
            ngbtree::fill_node_values(
                tree,
                [=] HD(int tree_index) {
                    return bounds_of_point(velocity_in_tree[tree_index], sound_in_tree[tree_index]);
                },
                [=] HD(const Bounds& a, const Bounds& b) { return combined(a, b); },
                arrivals.data(),
                this->bounds_of_node.data());
        }
        const Vec*    velocity_in_tree = this->velocity_in_tree.data();
        const double* sound_in_tree    = this->sound_in_tree.data();
        const Bounds* bounds_of_node   = this->bounds_of_node.data();

        // make query of each cell (longer times than its CFL time do not matter)
        this->query.grow_to_at_least(cells.n);
        Query* query = this->query.data();
        device::parallel_for(cells.n, [=] HD(long i) {
            const int cell = cells[(int)i];

            query[i] =
                query_of_cell(cell, on_mesh, state, fmin(cfl_step[cell], longest_step_that_matters) / cfl_fraction);
        });

        // search shortest signal time in the tree of this rank
        {
            const timers::Scope timer("WALK");
            device::parallel_for<THREADS_PER_BLOCK, MIN_BLOCKS_PER_MULTIPROCESSOR>(cells.n, [=] HD(long i) {
                query[i].shortest = shortest_time(query[i], tree, velocity_in_tree, sound_in_tree, bounds_of_node);
            });
        }

        // search on other ranks
        if (mpi::nranks() > 1) {
            const timers::Scope timer("OTHER_RANKS");
            search_other_ranks(cells,
                               tree,
                               on_mesh,
                               state,
                               velocity_in_tree,
                               sound_in_tree,
                               bounds_of_node,
                               query,
                               domain.pointers(),
                               drift_margin,
                               between_ranks);
        }

        // shorten CFL timesteps
        device::parallel_for(cells.n, [=] HD(long i) {
            const int cell = cells[(int)i];

            if (query[i].shortest < fmin(cfl_step[cell], longest_step_that_matters) / cfl_fraction)
                cfl_step[cell] = cfl_fraction * query[i].shortest;
        });
    }

    /* ---- helpers ---- */

    namespace {

        // copy velocity and sound speed of each cell into tree order
        void put_cells_in_tree_order(const ngbtree::TreePointers&  tree,
                                     const int*                    point,
                                     int                           n_cells,
                                     const gas::PrimitivePointers& state,
                                     Vec*                          velocity_in_tree,
                                     double*                       sound_in_tree) {

            device::parallel_for(tree.n_points, [=] HD(long t) {
                const int cell = point[t];

                // ghost seed (cell of another rank or periodic copy): reaches no cell here, bounds nothing
                if (cell >= n_cells) {
                    velocity_in_tree[t] = Vec{};
                    sound_in_tree[t]    = -1.0;
                    return;
                }

                // cell of this rank
                const gas::Primitive w = gas::load(state, cell);
                velocity_in_tree[t]    = w.velocity;
                sound_in_tree[t]       = sound_speed_of(w);
            });
        }

        // make query of a cell
        HD Query query_of_cell(int                           cell,
                               const mesh::MeshPointers&     mesh,
                               const gas::PrimitivePointers& state,
                               double                        shortest) {

            const gas::Primitive w = gas::load(state, cell);
            return Query{mesh.seed[cell], w.velocity, sound_speed_of(w), radius_of_ball(mesh.volume[cell]), shortest};
        }

        // find shortest signal time to a cell in the tree of this rank
        HD double shortest_time(const Query&                 query,
                                const ngbtree::TreePointers& tree,
                                const Vec*                   velocity_in_tree,
                                const double*                sound_in_tree,
                                const Bounds*                bounds_of_node) {

            double shortest = query.shortest;

            // lower bound of signal time from a box
            const auto time_of_box = [&](const Vec& box_min, const Vec& box_max, int node) {
                return time_at_least(query, box_min, box_max, bounds_of_node[node]);
            };

            // signal time from a single point (skip ghost seeds)
            const auto offer = [&](int tree_index) {
                const double sound = sound_in_tree[tree_index];
                if (sound < 0.0) return;
                shortest =
                    fmin(shortest, signal_time(query, tree.positions[tree_index], velocity_in_tree[tree_index], sound));
            };

            // walk the tree (soonest box first, skip boxes that cannot be sooner)
            ngbtree::walk_lowest_value_first(tree, time_of_box, [&] { return shortest; }, offer);
            return shortest;
        }

        // search shortest signal time on other ranks (send queries to ranks that might reach a cell sooner)
        void search_other_ranks(const mesh::CellList&         cells,
                                const ngbtree::TreePointers&  tree,
                                const mesh::MeshPointers&     mesh,
                                const gas::PrimitivePointers& state,
                                const Vec*                    velocity_in_tree,
                                const double*                 sound_in_tree,
                                const Bounds*                 bounds_of_node,
                                Query*                        query,
                                const domain::DomainPointers& domain,
                                double                        drift_margin,
                                BetweenRanks&                 between) {

            const int n_ranks = mpi::nranks();

            // bounds of all cells of each rank
            const Bounds mine = device::reduce(
                mesh.n_cells,
                Bounds{-1.0, Vec{}, Vec{}},
                [=] HD(long i) {
                    const gas::Primitive w = gas::load(state, (int)i);
                    return bounds_of_point(w.velocity, sound_speed_of(w));
                },
                [=] HD(const Bounds& a, const Bounds& b) { return combined(a, b); });
            const Bounds  of_all  = gather_bounds_of_ranks(mine, n_ranks, between.of_rank);
            const Bounds* of_rank = between.of_rank.data();

            // count pairs of a cell and a rank that might reach it sooner
            between.n_pairs_of_entry.grow_to_at_least(cells.n);
            between.first_pair.grow_to_at_least(cells.n);
            int* n_pairs_of_entry = between.n_pairs_of_entry.data();
            device::parallel_for(cells.n, [=] HD(long i) {
                int n = 0;
                for_each_rank_that_might_reach(query[i], domain, of_rank, of_all, drift_margin, [&](int) { n++; });
                n_pairs_of_entry[i] = n;
            });
            const int n_pairs = device::offsets_from_counts(cells.n, n_pairs_of_entry, between.first_pair.data());

            // make pairs and sort them by rank
            between.entry_of_pair.grow_to_at_least(n_pairs);
            between.key_of_pair.grow_to_at_least(n_pairs);
            between.pair_in_order.grow_to_at_least(n_pairs);
            between.time_of_pair.grow_to_at_least(n_pairs);
            int*       entry_of_pair = between.entry_of_pair.data();
            uint64_t*  key_of_pair   = between.key_of_pair.data();
            int*       pair_in_order = between.pair_in_order.data();
            const int* first_pair    = between.first_pair.data();
            device::parallel_for(cells.n, [=] HD(long i) {
                if (n_pairs_of_entry[i] == 0) return;
                int pair = first_pair[i];
                for_each_rank_that_might_reach(query[i], domain, of_rank, of_all, drift_margin, [&](int rank) {
                    entry_of_pair[pair] = (int)i;
                    key_of_pair[pair]   = (uint64_t)rank * (uint64_t)n_pairs + (uint64_t)pair;
                    pair_in_order[pair] = pair;
                    pair++;
                });
            });
            device::sort_by_key(n_pairs, key_of_pair, pair_in_order);

            // make queries for each rank (in rank order)
            between.send_count.grow_to_at_least(n_ranks);
            between.sent.grow_to_at_least(n_pairs);
            int* send_count = between.send_count.data();
            for (int rank = 0; rank < n_ranks; rank++)
                send_count[rank] = 0;
            Query* sent = between.sent.data();
            device::parallel_for(n_pairs, [=] HD(long k) {
                sent[k] = query[entry_of_pair[pair_in_order[k]]];
                device::atomic_add(&send_count[key_of_pair[k] / (uint64_t)n_pairs], 1);
            });

            // send queries, search received queries here, send results back
            const mpi::Blocks to = mpi::blocks_of_counts(send_count, n_ranks);
            mpi::Blocks       from;
            mpi::counts_from_any_rank(to, 0, from);
            between.received.grow_to_at_least(from.total);
            Query* received = between.received.data();
            device::exchange_items(sent, to, received, from, sizeof(Query));
            device::parallel_for<THREADS_PER_BLOCK, MIN_BLOCKS_PER_MULTIPROCESSOR>(from.total, [=] HD(long k) {
                received[k].shortest =
                    shortest_time(received[k], tree, velocity_in_tree, sound_in_tree, bounds_of_node);
            });
            device::exchange_items(received, from, sent, to, sizeof(Query));

            // shortest time of each cell over its pairs
            double* time_of_pair = between.time_of_pair.data();
            device::parallel_for(n_pairs, [=] HD(long k) { time_of_pair[pair_in_order[k]] = sent[k].shortest; });
            device::parallel_for(cells.n, [=] HD(long i) {
                for (int pair = first_pair[i]; pair < first_pair[i] + n_pairs_of_entry[i]; pair++)
                    query[i].shortest = fmin(query[i].shortest, time_of_pair[pair]);
            });
        }

        // gather bounds of all ranks (returns bounds of all ranks together)
        Bounds gather_bounds_of_ranks(const Bounds& mine, int n_ranks, device::Array<Bounds>& of_rank) {

            // gather
            std::vector<Bounds> all(n_ranks);
            mpi::gather_one_item_from_all_ranks(&mine, (int)sizeof(Bounds), all.data());

            // store bounds of each rank and combine them
            of_rank.grow_to_at_least(n_ranks);
            Bounds of_all{-1.0, Vec{}, Vec{}};
            for (int rank = 0; rank < n_ranks; rank++) {
                of_rank[rank] = all[rank];
                of_all        = combined(of_all, all[rank]);
            }

            return of_all;
        }

        // call function for each other rank that might reach the cell sooner (walk Hilbert cubes)
        template <typename Function>
        HD void for_each_rank_that_might_reach(const Query&                  query,
                                               const domain::DomainPointers& domain,
                                               const Bounds*                 of_rank,
                                               const Bounds&                 of_all,
                                               double                        drift_margin,
                                               Function                      function) {

            // skip if cell lies deep inside a cube of this rank (all other ranks are too far)
            const double room = domain::room_in_own_cube(domain, query.position) - drift_margin;
            if (room > 0.0 && !(time_at_least_from_beyond(query, room, of_all) < query.shortest)) return;

            // walk cubes from the whole box down
            domain::Cube waiting[domain::MAX_WAITING_CUBES];
            int          n_waiting = 0;
            int          remembered[RANKS_REMEMBERED];
            int          n_remembered = 0;
            waiting[n_waiting++]      = domain::Cube{0, {}};
            while (n_waiting > 0) {

                // box of the cube (widened by drift margin, as seeds may have left the part of their rank)
                const domain::Cube cube = waiting[--n_waiting];
                const double       side = 1.0 / (double)(1ull << cube.level);
                Vec                box_min{}, box_max{};
                for (int d = 0; d < config::dim; d++) {
                    box_min[d] = cube.corner[d] * side - drift_margin;
                    box_max[d] = (cube.corner[d] + 1) * side + drift_margin;
                }

                // skip cube if no cell of any rank might reach the cell sooner
                if (!(time_at_least(query, box_min, box_max, of_all) < query.shortest)) continue;

                // cube of a single rank: call function once for that rank (if other rank and it might be sooner)
                uint64_t first, last;
                keys::hilbert_keys_of_cube(cube.level, cube.corner, &first, &last);
                const int owner = domain::owner_of_key(domain, first);
                if (owner == domain::owner_of_key(domain, last)) {
                    if (owner == domain.this_rank) continue;
                    if (!(time_at_least(query, box_min, box_max, of_rank[owner]) < query.shortest)) continue;
                    bool known = false;
                    for (int i = 0; i < n_remembered; i++)
                        known = known || remembered[i] == owner;
                    if (known) continue;
                    if (n_remembered < RANKS_REMEMBERED) remembered[n_remembered++] = owner;
                    function(owner);
                    continue;
                }

                // cube of several ranks: walk its children
                for (int child = 0; child < domain::CHILDREN_OF_CUBE; child++)
                    waiting[n_waiting++] = domain::child_of(cube, child);
            }
        }

        // make bounds of a single point
        HD Bounds bounds_of_point(const Vec& velocity, double sound) {
            return Bounds{sound, velocity, velocity};
        }

        // combine two bounds
        HD Bounds combined(const Bounds& a, const Bounds& b) {

            // one is empty: take the other
            if (a.sound < 0.0) return b;
            if (b.sound < 0.0) return a;

            // max sound speed, min and max velocity per axis
            Bounds both{fmax(a.sound, b.sound), a.slowest, a.fastest};
            for (int d = 0; d < config::dim; d++) {
                both.slowest[d] = fmin(a.slowest[d], b.slowest[d]);
                both.fastest[d] = fmax(a.fastest[d], b.fastest[d]);
            }

            return both;
        }

        // calc sound speed (zero for unphysical gas)
        HD double sound_speed_of(const gas::Primitive& w) {
            return (w.density > 0.0 && w.pressure > 0.0) ? gas::sound_speed(w) : 0.0;
        }

        // calc lower bound of signal time from any cell in a box
        HD double time_at_least(const Query& query, const Vec& box_min, const Vec& box_max, const Bounds& bounds) {

            // empty box
            if (bounds.sound < 0.0) return INFINITY;

            // sum over axes (away: scales the safety margin)
            double squared_distance = 0.0, squared_towards = 0.0, away = 0.0;
            for (int d = 0; d < config::dim; d++) {

                // gap to box (nearest periodic image, as in signal_time)
                const double low = box_min[d] - query.position[d], high = box_max[d] - query.position[d];
                double       gap   = INFINITY;
                bool         below = false, above = false;
                if (low >= -0.5 && high <= 0.5) { // no shift needed
                    gap   = fmax(fmax(low, -high), 0.0);
                    below = low < 0.0;
                    above = high > 0.0;
                } else { // try all shifts
                    for (int shift = -1; shift <= 1; shift++) {
                        const double from = fmax(low + shift, -0.5), to = fmin(high + shift, 0.5);
                        if (from > to) continue;
                        gap = fmin(gap, fmax(fmax(from, -to), 0.0));
                        below |= from < 0.0;
                        above |= to > 0.0;
                    }
                }
                squared_distance += gap * gap;

                // fastest approach of a cell in the box
                const double from_below = bounds.fastest[d] - query.velocity[d];
                const double from_above = query.velocity[d] - bounds.slowest[d];
                const double towards    = fmax(fmax(below ? from_below : 0.0, above ? from_above : 0.0), 0.0);
                squared_towards += towards * towards;
                away += fmax(fabs(from_below), fabs(from_above));
            }

            // return shortest distance / fastest approach speed (with safety margin)
            const double speed = query.sound + bounds.sound + sqrt(squared_towards) + BOUND_SAFETY * away;
            if (!(speed > 0.0)) return INFINITY;
            return (1.0 - BOUND_SAFETY) * (sqrt(squared_distance) + query.radius) / speed;
        }

        // calc lower bound of signal time from any cell at least distance away
        HD double time_at_least_from_beyond(const Query& query, double distance, const Bounds& bounds) {

            // empty bounds
            if (bounds.sound < 0.0) return INFINITY;

            // fastest approach from any side
            double squared_towards = 0.0, away = 0.0;
            for (int d = 0; d < config::dim; d++) {
                const double from_below = bounds.fastest[d] - query.velocity[d];
                const double from_above = query.velocity[d] - bounds.slowest[d];
                const double towards    = fmax(fmax(from_below, from_above), 0.0);
                squared_towards += towards * towards;
                away += fmax(fabs(from_below), fabs(from_above));
            }

            // return distance / fastest approach speed (with safety margin)
            const double speed = query.sound + bounds.sound + sqrt(squared_towards) + BOUND_SAFETY * away;
            if (!(speed > 0.0)) return INFINITY;
            return (1.0 - BOUND_SAFETY) * ((1.0 - BOUND_SAFETY) * distance + query.radius) / speed;
        }

        // calc signal time from another point to the cell (infinite if both move apart faster than sound)
        HD double signal_time(const Query& query, const Vec& seed, const Vec& velocity, double sound) {

            // distance (nearest periodic image)
            const Vec    to_other = periodic_difference(seed, query.position);
            const double distance = sqrt(norm2(to_other));
            if (distance == 0.0) return INFINITY;

            // approach speed: both sound speeds + relative velocity towards each other
            const double speed = query.sound + sound - dot(velocity - query.velocity, to_other) / distance;
            if (!(speed > 0.0)) return INFINITY;

            // return (distance + cell radius) / approach speed
            return (distance + query.radius) / speed;
        }

    } // namespace

} // namespace signals
