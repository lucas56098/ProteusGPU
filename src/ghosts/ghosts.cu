//  Ghosts module: implementation of ghosts.h

#include "ghosts/ghosts.h"

#include "logging/logging.h"

#include <algorithm>
#include <climits>
#include <utility>

namespace ghosts {

    /* ---- constants and helpers ---- */

    namespace {

        constexpr int N_SHIFTS         = (config::dim == 2) ? 9 : 27;   // periodic shift vectors (parts -1, 0, 1)
        constexpr int NO_SHIFT         = (N_SHIFTS - 1) / 2;            // shift number of the zero vector
        constexpr int RANKS_REMEMBERED = 16;                            // ranks per shift kept to not ask twice
        constexpr int SHIFT_BITS       = 5;                             // bits of a hit key: asker, cell, shift
        constexpr int CELL_BITS        = 31;
        static_assert(N_SHIFTS <= (1 << SHIFT_BITS), "every shift fits into its bits");

        // helpers (defined at end of file)
        void write_queries_by_rank(const Vec*                    center,
                                   const double*                 radius,
                                   int                           n_balls,
                                   double                        drift_margin,
                                   const domain::DomainPointers& domain,
                                   ItemsByRank<Query>&           queries, // out: queries by rank
                                   device::Array<int>&           next_place); // temp memory
        template <typename Item>
        void receive_items(const ItemsByRank<Item>& out, // items to send
                           const mpi::Blocks&       to,
                           const mpi::Blocks&       from,
                           ItemsByRank<Item>&       in); // out: items received
        void find_hits(const ngbtree::Tree& tree, int n_cells, const ItemsByRank<Query>& queries, Hits& hits);
        void keep_new_hits(const device::Array<uint64_t>& sent, int n_sent, Hits& hits);
        void write_answers(const ngbtree::Tree& tree, const Hits& hits, ItemsByRank<Answer>& answers);
        void remember_as_sent(const Hits&              hits,
                              device::Array<uint64_t>& sent,
                              int&                     n_sent,
                              device::Array<uint64_t>& merged_sent); // temp memory
        void append_ghost_seeds(const ItemsByRank<Answer>& answers,
                                int&                       n_ghost_seeds,
                                device::Array<Vec>&        position,
                                device::Array<int>&        owner,
                                device::Array<int>&        cell_on_owner,
                                device::Array<int>&        shift);
        void add_ranks_with_items(const mpi::Blocks& blocks, std::vector<int>& ranks);
        mpi::Blocks blocks_of_sorted_ranks(const uint64_t* rank_of_item, int n, const std::vector<int>& ranks);
        mpi::Blocks blocks_of_places(const int* place, int n, const mpi::Blocks& all);

        template <typename Function>
        HD void for_each_query_of_ball(const domain::DomainPointers& domain,
                                       const Vec&                    center,
                                       double                        radius,
                                       double                        drift_margin,
                                       Function                      function); // called with rank and query
        HD inline Vec shift_vector(int shift);
        HD inline uint64_t key_of_hit(int asker, int cell, int shift);
        HD inline int asker_of_key(uint64_t key);
        HD inline int cell_of_key(uint64_t key);
        HD inline int shift_of_key(uint64_t key);
        HD inline int rank_of_item(const int* first, int n_ranks, int item);
        template <typename Key> HD inline int number_below(const Key* sorted, int n, Key key);

    } // namespace

    /* ---- build ---- */

    // forget ghost seeds, ghost cells and sent cells
    void Ghosts::start_new_build() {

        // reset counts
        n_ghost_seeds   = 0;
        n_sent          = 0;
        n_ghost_cells   = 0;
        n_seeds_checked = 0;
        n_cells_sent    = 0;

        // forget partner ranks and their blocks
        askers.clear();
        owners.clear();
        ghost_cells_from_owners.clear();
        cells_to_askers.clear();
    }

    // add cells in the balls as ghost seeds (returns balls asked for by all ranks)
    long long Ghosts::add_cells_in_balls(const Vec*            center,
                                         const double*         radius,
                                         int                   n_balls,
                                         double                drift_margin,
                                         const domain::Domain& domain,
                                         const ngbtree::Tree&  tree,
                                         int                   n_cells) {

        // write queries of the balls and send their counts to the ranks
        write_queries_by_rank(center, radius, n_balls, drift_margin, domain.pointers(), queries_out, next_place);
        const mpi::Blocks queries_to = mpi::blocks_of_counts(queries_out.count.data(), mpi::nranks());
        mpi::Blocks       queries_from;
        const long long   n_asked = mpi::counts_from_any_rank(queries_to, n_balls, queries_from);

        // return if no rank asked for a ball
        if (n_asked == 0) return 0;

        // exchange queries
        receive_items(queries_out, queries_to, queries_from, queries_in);

        // find cells in the queries that came, keep those not sent before and write answers
        find_hits(tree, n_cells, queries_in, hits);
        keep_new_hits(sent, n_sent, hits);
        write_answers(tree, hits, answers_out);
        remember_as_sent(hits, sent, n_sent, merged_sent);

        // exchange answers (every asker gets one, also an empty one)
        mpi::Blocks answers_to, answers_from;
        for (int asker : queries_from.ranks)
            answers_to.add(asker, answers_out.count[asker]);
        mpi::counts_from_known_ranks(answers_to, queries_to.ranks, answers_from);
        receive_items(answers_out, answers_to, answers_from, answers_in);

        // add answers as ghost seeds and remember partner ranks
        append_ghost_seeds(answers_in, n_ghost_seeds, position, owner, cell_on_owner, shift);
        add_ranks_with_items(answers_to, askers);
        add_ranks_with_items(answers_from, owners);

        return n_asked;
    }

    // give ghost cell to each used ghost seed without one (behind the old ghost cells)
    void Ghosts::give_ghost_cells_to(const bool* used, int n_cells) {

        // number new ghost cells, sort all by owner, tell owners of the new ones
        const int old_ghost_cells = n_ghost_cells;
        number_new_ghost_cells(used);
        order_ghost_cells_by_owner(n_cells);
        tell_owners_of_new_ghost_cells(old_ghost_cells);
    }

    // number new ghost cells (behind the old ones)
    void Ghosts::number_new_ghost_cells(const bool* used) {

        // grow arrays
        const int n_ghost_seeds = this->n_ghost_seeds;
        this->ghost_cell.grow_to_at_least(n_ghost_seeds);
        this->ghost_seed.grow_to_at_least(n_ghost_seeds);

        // ghost seeds not checked yet have no ghost cell
        int*      ghost_cell = this->ghost_cell.data();
        const int n_checked  = n_seeds_checked;
        device::parallel_for(n_ghost_seeds - n_checked, [=] HD(long i) { ghost_cell[n_checked + i] = -1; });

        // list used ghost seeds without ghost cell (behind the old ghost cells)
        int*      ghost_seed      = this->ghost_seed.data();
        const int old_ghost_cells = this->n_ghost_cells;
        const int n_new           = device::indices_where(
            n_ghost_seeds, [=] HD(int g) { return used[g] && ghost_cell[g] < 0; }, ghost_seed + old_ghost_cells);

        // give them the next ghost cell numbers
        device::parallel_for(
            n_new, [=] HD(long i) { ghost_cell[ghost_seed[old_ghost_cells + i]] = old_ghost_cells + (int)i; });

        // update counts
        this->n_ghost_cells = old_ghost_cells + n_new;
        n_seeds_checked     = n_ghost_seeds;
    }

    // sort ghost cells by owner (new ghost cells of an owner come after its old ones)
    void Ghosts::order_ghost_cells_by_owner(int n_cells) {

        // grow arrays
        const int n_ghost_cells = this->n_ghost_cells;
        owner_of_ghost_cell_by_owner.grow_to_at_least(n_ghost_cells);
        ghost_cell_by_owner.grow_to_at_least(n_ghost_cells);
        ghost_cell_place_by_owner.grow_to_at_least(n_ghost_cells);

        // sort ghost cells by owner (sort keeps the order within an owner)
        const int* owner      = this->owner.data();
        const int* ghost_seed = this->ghost_seed.data();
        uint64_t*  key        = owner_of_ghost_cell_by_owner.data();
        int*       order      = ghost_cell_by_owner.data();
        device::parallel_for(n_ghost_cells, [=] HD(long i) {
            key[i]   = (uint64_t)owner[ghost_seed[i]];
            order[i] = (int)i;
        });
        device::sort_by_key(n_ghost_cells, key, order);

        // place of each ghost cell in the field arrays
        int* place = ghost_cell_place_by_owner.data();
        device::parallel_for(n_ghost_cells, [=] HD(long i) { place[i] = n_cells + order[i]; });

        // make block of each owner
        ghost_cells_from_owners = blocks_of_sorted_ranks(key, n_ghost_cells, owners);
    }

    // tell owners of new ghost cells (owners add them behind the cells they send already)
    void Ghosts::tell_owners_of_new_ghost_cells(int old_ghost_cells) {

        // ghost cells sorted by owner
        const int       n_ghost_cells = this->n_ghost_cells;
        const uint64_t* key           = owner_of_ghost_cell_by_owner.data();
        const int*      order         = ghost_cell_by_owner.data();
        const int*      place         = ghost_cell_place_by_owner.data();
        const int*      ghost_seed    = this->ghost_seed.data();
        const int*      cell_on_owner = this->cell_on_owner.data();
        const int       this_rank     = mpi::rank();

        // list new ghost cells in owner order
        this->new_by_owner.grow_to_at_least(n_ghost_cells);
        int*      new_by_owner = this->new_by_owner.data();
        const int n_new =
            device::indices_where(n_ghost_cells, [=] HD(int i) { return order[i] >= old_ghost_cells; }, new_by_owner);

        // send count of new ghost cells to each owner (also 0, as it waits for one from each asker)
        new_from_owners.clear();
        for (int rank : owners) {
            const int begin = number_below(key, n_ghost_cells, (uint64_t)rank);
            const int end   = number_below(key, n_ghost_cells, (uint64_t)rank + 1);
            new_from_owners.add(rank,
                                number_below(new_by_owner, n_new, end) - number_below(new_by_owner, n_new, begin));
        }
        mpi::counts_from_known_ranks(new_from_owners, askers, new_to_askers);

        // send new ghost cells to their owners
        new_to_tell_owners.grow_to_at_least(n_new);
        place_of_new_ghost_cell.grow_to_at_least(n_new);
        new_told_by_askers.grow_to_at_least(new_to_askers.total);
        NewGhostCell* to_tell   = new_to_tell_owners.data();
        int*          place_new = place_of_new_ghost_cell.data();
        device::parallel_for(n_new, [=] HD(long k) {
            to_tell[k]   = NewGhostCell{cell_on_owner[ghost_seed[order[new_by_owner[k]]]], this_rank};
            place_new[k] = place[new_by_owner[k]];
        });
        device::exchange_items(new_to_tell_owners.data(),
                               new_from_owners,
                               new_told_by_askers.data(),
                               new_to_askers,
                               (int)sizeof(NewGhostCell));

        // return if no rank told this rank of new ghost cells
        const int n_new_asked = new_to_askers.total;
        if (n_new_asked == 0) return;

        // grow cells sent
        const int n_old_sent = n_cells_sent;
        n_cells_sent         = n_old_sent + n_new_asked;
        cell_sent.grow_to_at_least(n_cells_sent);
        asker_of_cell_sent.grow_to_at_least(n_cells_sent);
        cell_of_new_asked.grow_to_at_least(n_new_asked);

        // append the told cells to cells sent
        const NewGhostCell* told     = new_told_by_askers.data();
        int*                cell     = cell_sent.data();
        uint64_t*           asker    = asker_of_cell_sent.data();
        int*                new_cell = cell_of_new_asked.data();
        device::parallel_for(n_new_asked, [=] HD(long k) {
            cell[n_old_sent + k]  = told[k].cell;
            asker[n_old_sent + k] = (uint64_t)told[k].asker;
            new_cell[k]           = told[k].cell;
        });

        // sort cells sent by asker and make block of each asker
        device::sort_by_key(n_cells_sent, asker, cell);
        cells_to_askers = blocks_of_sorted_ranks(asker, n_cells_sent, askers);
    }

    /* ---- copies to ghost cells ---- */

    // find cells and ghost cells whose step ends at tick
    void Ghosts::find_active_cells(const int* end, int tick) {

        // grow arrays
        active_place_sent.grow_to_at_least(n_cells_sent);
        active_cell_sent.grow_to_at_least(n_cells_sent);
        active_place_by_owner.grow_to_at_least(n_ghost_cells);
        active_ghost_cell.grow_to_at_least(n_ghost_cells);

        // find active cells sent (places in sent order, so those of an asker make one block)
        const int* cell_sent = this->cell_sent.data();
        int*       place     = active_place_sent.data();
        int*       cell      = active_cell_sent.data();
        n_active_cells_sent =
            device::indices_where(n_cells_sent, [=] HD(int i) { return end[cell_sent[i]] == tick; }, place);
        device::parallel_for(n_active_cells_sent, [=] HD(long k) { cell[k] = cell_sent[place[k]]; });
        active_to_askers = blocks_of_places(place, n_active_cells_sent, cells_to_askers);

        // find active ghost cells (places in owner order, so those of an owner make one block)
        const int* ghost_place = ghost_cell_place_by_owner.data();
        int*       by_owner    = active_place_by_owner.data();
        int*       ghost       = active_ghost_cell.data();
        n_active_ghost_cells =
            device::indices_where(n_ghost_cells, [=] HD(int i) { return end[ghost_place[i]] == tick; }, by_owner);
        device::parallel_for(n_active_ghost_cells, [=] HD(long k) { ghost[k] = ghost_place[by_owner[k]]; });
        active_from_owners = blocks_of_places(by_owner, n_active_ghost_cells, ghost_cells_from_owners);
    }

    /* ---- move and mark ---- */

    // move ghost seeds to the seeds of their cells (plus periodic shift)
    void Ghosts::move_to(const Vec* seeds, int n_cells) {

        const int  this_rank     = mpi::rank();
        Vec*       position      = this->position.data();
        const int* owner         = this->owner.data();
        const int* cell_on_owner = this->cell_on_owner.data();
        const int* shift         = this->shift.data();
        const int* ghost_cell    = this->ghost_cell.data();

        device::parallel_for(n_ghost_seeds, [=] HD(long g) {
            // seed of its cell (cell on this rank, or copy in its ghost cell)
            const Vec seed = (owner[g] == this_rank) ? seeds[cell_on_owner[g]] : seeds[n_cells + ghost_cell[g]];

            // add shift (exact, as seeds are rounded to box precision)
            position[g] = seed + shift_vector(shift[g]);
        });
    }

    // mark cells whose ghost cell is marked on any rank
    void Ghosts::mark_cells_of_ghost_cells(int n_cells, const bool* marked_ghost_cell, bool* marked_cell) {

        // one flag per ghost cell, in owner order (owner reads them in the order of its cells sent)
        device::Array<char> flag_out("ghosts: marks of the ghost cells by owner", n_ghost_cells);
        const int*          place = ghost_cell_place_by_owner.data();
        char*               out   = flag_out.data();
        device::parallel_for(n_ghost_cells, [=] HD(long i) { out[i] = marked_ghost_cell[place[i] - n_cells] ? 1 : 0; });

        // send flags to owners
        device::Array<char> flag_in("ghosts: marks of the cells sent", n_cells_sent);
        device::exchange_items(
            flag_out.data(), ghost_cells_from_owners, flag_in.data(), cells_to_askers, (int)sizeof(char));

        // mark cells with a set flag
        const char* in   = flag_in.data();
        const int*  cell = cell_sent.data();
        device::parallel_for(n_cells_sent, [=] HD(long i) {
            if (in[i]) marked_cell[cell[i]] = true;
        });
    }

    /* ---- info ---- */

    // get pointers for kernels
    GhostPointers Ghosts::pointers() const {
        return GhostPointers{n_ghost_seeds,
                             position.data(),
                             owner.data(),
                             cell_on_owner.data(),
                             shift.data(),
                             n_ghost_cells,
                             ghost_cell.data(),
                             ghost_seed.data()};
    }

    // count other ranks this rank exchanges ghosts with (in this build)
    int Ghosts::n_partner_ranks() const {

        // join askers and owners
        std::vector<int> partners(askers);
        partners.insert(partners.end(), owners.begin(), owners.end());

        // remove doubles and this rank
        std::sort(partners.begin(), partners.end());
        partners.erase(std::unique(partners.begin(), partners.end()), partners.end());
        partners.erase(std::remove(partners.begin(), partners.end(), mpi::rank()), partners.end());

        return (int)partners.size();
    }

    /* ---- helpers for add_cells_in_balls ---- */

    namespace {

        // write queries of the balls, sorted by rank
        void write_queries_by_rank(const Vec*                    center,
                                   const double*                 radius,
                                   int                           n_balls,
                                   double                        drift_margin,
                                   const domain::DomainPointers& domain,
                                   ItemsByRank<Query>&           queries,
                                   device::Array<int>&           next_place) {

            // grow arrays
            const int n_ranks = domain.n_ranks;
            queries.count.grow_to_at_least(n_ranks);
            queries.first.grow_to_at_least(n_ranks);
            next_place.grow_to_at_least(n_ranks);
            queries.count.fill(0);

            // count queries per rank
            int* count = queries.count.data();
            device::parallel_for(n_balls, [=] HD(long i) {
                for_each_query_of_ball(domain, center[i], radius[i], drift_margin, [&](int rank, const Query&) {
                    device::atomic_add(&count[rank], 1);
                });
            });

            // first query of each rank
            queries.total = device::offsets_from_counts(n_ranks, count, queries.first.data());

            // write queries into the block of their rank (order in a block does not matter, the owner sorts)
            queries.items.grow_to_at_least(queries.total);
            device::copy(queries.first, next_place, n_ranks);
            Query* items = queries.items.data();
            int*   place = next_place.data();
            device::parallel_for(n_balls, [=] HD(long i) {
                for_each_query_of_ball(domain, center[i], radius[i], drift_margin, [&](int rank, const Query& query) {
                    items[device::atomic_add(&place[rank], 1)] = query;
                });
            });
        }

        // send items to other ranks, receive their items (sorted by rank)
        template <typename Item>
        void receive_items(const ItemsByRank<Item>& out,
                           const mpi::Blocks&       to,
                           const mpi::Blocks&       from,
                           ItemsByRank<Item>&       in) {

            // count and first item of each rank (so kernels can find the rank of an item)
            const int n_ranks = mpi::nranks();
            in.count.grow_to_at_least(n_ranks);
            in.first.grow_to_at_least(n_ranks);
            in.count.fill(0);
            for (size_t b = 0; b < from.ranks.size(); b++)
                in.count[from.ranks[b]] = from.counts[b];
            in.total = device::offsets_from_counts(n_ranks, in.count.data(), in.first.data());

            // exchange items
            in.items.grow_to_at_least(in.total);
            device::exchange_items(out.items.data(), to, in.items.data(), from, (int)sizeof(Item));
        }

        // find cells inside the queries (ghost seeds in the tree are skipped)
        void find_hits(const ngbtree::Tree& tree, int n_cells, const ItemsByRank<Query>& queries, Hits& hits) {

            // grow arrays
            const ngbtree::TreePointers tree_pointers = tree.pointers();
            const int*                  point_of      = tree.input_indices();
            const Query*                query         = queries.items.data();
            hits.count_of_query.grow_to_at_least(queries.total);
            hits.first_of_query.grow_to_at_least(queries.total);

            // count cells in each query (tree points from n_cells on are ghost seeds)
            int* count = hits.count_of_query.data();
            device::parallel_for(queries.total, [=] HD(long q) {
                int n = 0;
                ngbtree::for_each_point_in_ball(tree_pointers, query[q].center, query[q].radius, [&](int hit) {
                    if (point_of[hit] < n_cells) n++;
                });
                count[q] = n;
            });

            // stop run if the hits do not fit into an int
            const long long all_hits = device::sum(queries.total, [=] HD(long q) { return (long long)count[q]; });
            if (all_hits > (long long)INT_MAX) {
                logging::stop_run(
                    "GHOSTS: rank %d holds %lld points in the %d balls asked for, more than an int counts",
                    mpi::rank(),
                    all_hits,
                    queries.total);
            }

            // first hit of each query
            hits.n = device::offsets_from_counts(queries.total, count, hits.first_of_query.data());

            // write key and tree index of each hit
            hits.key.grow_to_at_least(hits.n);
            hits.tree_index.grow_to_at_least(hits.n);
            const int* first_of_rank = queries.first.data();
            const int  n_ranks       = mpi::nranks();
            const int* first_hit     = hits.first_of_query.data();
            uint64_t*  key           = hits.key.data();
            int*       tree_index    = hits.tree_index.data();
            device::parallel_for(queries.total, [=] HD(long q) {
                const int asker = rank_of_item(first_of_rank, n_ranks, (int)q);
                int       at    = first_hit[q];
                ngbtree::for_each_point_in_ball(tree_pointers, query[q].center, query[q].radius, [&](int hit) {
                    if (point_of[hit] >= n_cells) return;
                    key[at]        = key_of_hit(asker, point_of[hit], query[q].shift);
                    tree_index[at] = hit;
                    at++;
                });
            });
        }

        // keep hits not sent before in this build
        void keep_new_hits(const device::Array<uint64_t>& sent, int n_sent, Hits& hits) {

            // sort hits by key
            device::sort_by_key(hits.n, hits.key.data(), hits.tree_index.data());

            // keep first hit of each key, if not sent before
            const uint64_t* key      = hits.key.data();
            const uint64_t* sent_key = sent.data();
            hits.new_hit.grow_to_at_least(hits.n);
            hits.n_new = device::indices_where(
                hits.n,
                [=] HD(int h) {
                    if (h > 0 && key[h] == key[h - 1]) return false;
                    const int place = number_below(sent_key, n_sent, key[h]);
                    return place == n_sent || sent_key[place] != key[h];
                },
                hits.new_hit.data());

            // copy key and tree index of the new hits
            hits.new_key.grow_to_at_least(hits.n_new);
            hits.new_tree_index.grow_to_at_least(hits.n_new);
            const int* new_hit        = hits.new_hit.data();
            const int* tree_index     = hits.tree_index.data();
            uint64_t*  new_key        = hits.new_key.data();
            int*       new_tree_index = hits.new_tree_index.data();
            device::parallel_for(hits.n_new, [=] HD(long k) {
                new_key[k]        = key[new_hit[k]];
                new_tree_index[k] = tree_index[new_hit[k]];
            });
        }

        // write answers for the new hits
        void write_answers(const ngbtree::Tree& tree, const Hits& hits, ItemsByRank<Answer>& answers) {

            // grow arrays
            const int n_ranks = mpi::nranks();
            answers.count.grow_to_at_least(n_ranks);
            answers.first.grow_to_at_least(n_ranks);
            answers.count.fill(0);

            // count answers of each asker
            const uint64_t* key   = hits.new_key.data();
            int*            count = answers.count.data();
            device::parallel_for(hits.n_new, [=] HD(long k) { device::atomic_add(&count[asker_of_key(key[k])], 1); });

            // first answer of each asker
            answers.total = device::offsets_from_counts(n_ranks, count, answers.first.data());

            // write answers (new hits in key order are grouped by asker already)
            answers.items.grow_to_at_least(answers.total);
            const ngbtree::TreePointers tree_pointers = tree.pointers();
            const int*                  tree_index    = hits.new_tree_index.data();
            Answer*                     items         = answers.items.data();
            device::parallel_for(hits.n_new, [=] HD(long k) {
                const Vec position = tree_pointers.positions[tree_index[k]] + shift_vector(shift_of_key(key[k]));
                items[k]           = Answer{position, cell_of_key(key[k]), shift_of_key(key[k])};
            });
        }

        // merge keys of the new hits into the sorted sent keys
        void remember_as_sent(const Hits&              hits,
                              device::Array<uint64_t>& sent,
                              int&                     n_sent,
                              device::Array<uint64_t>& merged_sent) {

            // grow merged keys
            const int n_old = n_sent;
            const int n_new = hits.n_new;
            merged_sent.grow_to_at_least(n_old + n_new);

            // place of a key = its index + keys of the other list below it (both sorted, no key in both)
            const uint64_t* old_key = sent.data();
            const uint64_t* new_key = hits.new_key.data();
            uint64_t*       merged  = merged_sent.data();
            device::parallel_for(n_old,
                                 [=] HD(long i) { merged[i + number_below(new_key, n_new, old_key[i])] = old_key[i]; });
            device::parallel_for(n_new,
                                 [=] HD(long k) { merged[k + number_below(old_key, n_old, new_key[k])] = new_key[k]; });

            // use merged keys as sent keys
            std::swap(sent, merged_sent);
            n_sent = n_old + n_new;
        }

        // append answers as ghost seeds (by owner, in the order it sent them)
        void append_ghost_seeds(const ItemsByRank<Answer>& answers,
                                int&                       n_ghost_seeds,
                                device::Array<Vec>&        position,
                                device::Array<int>&        owner,
                                device::Array<int>&        cell_on_owner,
                                device::Array<int>&        shift) {

            // grow arrays
            const int first_new = n_ghost_seeds;
            n_ghost_seeds += answers.total;
            position.grow_to_at_least(n_ghost_seeds);
            owner.grow_to_at_least(n_ghost_seeds);
            cell_on_owner.grow_to_at_least(n_ghost_seeds);
            shift.grow_to_at_least(n_ghost_seeds);

            // copy answers (owner from the block of the answer)
            const Answer* answer        = answers.items.data();
            const int*    first_of_rank = answers.first.data();
            const int     n_ranks       = mpi::nranks();
            Vec*          new_position  = position.data() + first_new;
            int*          new_owner     = owner.data() + first_new;
            int*          new_cell      = cell_on_owner.data() + first_new;
            int*          new_shift     = shift.data() + first_new;
            device::parallel_for(answers.total, [=] HD(long a) {
                new_position[a] = answer[a].position;
                new_owner[a]    = rank_of_item(first_of_rank, n_ranks, (int)a);
                new_cell[a]     = answer[a].cell;
                new_shift[a]    = answer[a].shift;
            });
        }

    } // namespace

    /* ---- helpers for partner ranks and blocks ---- */

    namespace {

        // add other ranks with items in the blocks to the sorted list of ranks
        void add_ranks_with_items(const mpi::Blocks& blocks, std::vector<int>& ranks) {

            const int this_rank = mpi::rank();
            for (size_t b = 0; b < blocks.ranks.size(); b++) {
                // skip this rank and empty blocks
                if (blocks.ranks[b] == this_rank || blocks.counts[b] == 0) continue;

                // insert rank if not in list yet
                const auto place = std::lower_bound(ranks.begin(), ranks.end(), blocks.ranks[b]);
                if (place == ranks.end() || *place != blocks.ranks[b]) ranks.insert(place, blocks.ranks[b]);
            }
        }

        // make blocks from the sorted rank of each item (ranks without items get no block)
        mpi::Blocks blocks_of_sorted_ranks(const uint64_t* rank_of_item, int n, const std::vector<int>& ranks) {

            mpi::Blocks blocks;
            for (int rank : ranks) {
                const int count =
                    number_below(rank_of_item, n, (uint64_t)rank + 1) - number_below(rank_of_item, n, (uint64_t)rank);
                if (count > 0) blocks.add(rank, count);
            }
            return blocks;
        }

        // make blocks of the sorted places that lie in each block of all (empty blocks are left out)
        mpi::Blocks blocks_of_places(const int* place, int n, const mpi::Blocks& all) {

            mpi::Blocks blocks;
            for (size_t b = 0; b < all.ranks.size(); b++) {
                const int count =
                    number_below(place, n, all.first[b] + all.counts[b]) - number_below(place, n, all.first[b]);
                if (count > 0) blocks.add(all.ranks[b], count);
            }
            return blocks;
        }

    } // namespace

    /* ---- helpers for queries, keys and search ---- */

    namespace {

        // call function for each rank a periodic copy of the ball touches (not this rank without shift)
        template <typename Function>
        HD void for_each_query_of_ball(const domain::DomainPointers& domain,
                                       const Vec&                    center,
                                       double                        radius,
                                       double                        drift_margin,
                                       Function                      function) {

            // widen ball by drift margin
            const double reach = radius + drift_margin;

            // loop over periodic shifts
            for (int shift = 0; shift < N_SHIFTS; shift++) {

                // move center back by shift (so cell is in query exactly when its copy is in the ball)
                const Vec center_seen_by_owner = center - shift_vector(shift);

                // ranks of this shift asked already
                int remembered[RANKS_REMEMBERED];
                int n_remembered = 0;

                // ask each rank the ball touches
                domain::for_each_rank_touched_by_ball(domain, center_seen_by_owner, reach, [&](int rank) {
                    // skip this rank without shift
                    if (rank == domain.this_rank && shift == NO_SHIFT) return;

                    // skip ranks asked already
                    for (int i = 0; i < n_remembered; i++) {
                        if (remembered[i] == rank) return;
                    }

                    // remember rank and ask it
                    if (n_remembered < RANKS_REMEMBERED) remembered[n_remembered++] = rank;
                    function(rank, Query{center_seen_by_owner, radius, shift});
                });
            }
        }

        // get vector of a shift number
        HD inline Vec shift_vector(int shift) {

            // digit d of the number (base 3) is part d + 1
            Vec result{};
            for (int d = 0; d < config::dim; d++) {
                result[d] = (double)(shift % 3 - 1);
                shift /= 3;
            }
            return result;
        }

        // make key of a hit (asker first, so sorting groups the hits by asker)
        HD inline uint64_t key_of_hit(int asker, int cell, int shift) {
            return ((uint64_t)asker << (CELL_BITS + SHIFT_BITS)) | ((uint64_t)cell << SHIFT_BITS) | (uint64_t)shift;
        }

        // get asker of a key
        HD inline int asker_of_key(uint64_t key) {
            return (int)(key >> (CELL_BITS + SHIFT_BITS));
        }

        // get cell of a key
        HD inline int cell_of_key(uint64_t key) {
            return (int)((key >> SHIFT_BITS) & ((1ull << CELL_BITS) - 1));
        }

        // get shift of a key
        HD inline int shift_of_key(uint64_t key) {
            return (int)(key & ((1ull << SHIFT_BITS) - 1));
        }

        // find rank whose block holds item (last rank with first[rank] <= item, as empty blocks share it)
        HD inline int rank_of_item(const int* first, int n_ranks, int item) {

            // binary search
            int low  = 0;
            int high = n_ranks;
            while (high - low > 1) {
                const int middle = (low + high) / 2;
                if (first[middle] <= item) {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            return low;
        }

        // count sorted values below key (binary search)
        template <typename Key> HD inline int number_below(const Key* sorted, int n, Key key) {

            int low  = 0;
            int high = n;
            while (low < high) {
                const int middle = (low + high) / 2;
                if (sorted[middle] < key) {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            return low;
        }

    } // namespace

} // namespace ghosts
