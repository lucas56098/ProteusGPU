//  Mesh module: implementation of mesh.h

#include "mesh/mesh.h"

#include "logging/logging.h"
#include "mesh/tiers.h"
#include "mpi/mpi.h"
#include "timers/timers.h"

#include <cmath>
#include <cstdio>

namespace mesh {

    /* ---- constants and helpers ---- */

    namespace {

        constexpr int    FACES_PER_CELL_AT_START = (config::dim == 2) ? 8 : 17;   // a bit above mean faces of a cell
        constexpr double SPACINGS_WITHOUT_ASKING = 4.0;                           // first ball (in mean spacings)
        constexpr int    MAX_ROUNDS              = 24;                            // max rounds of asking for points
        constexpr double GROWTH_OF_GUESS         = 1.1;                           // growth of last security radius

        // helpers (defined at end of file)
        void start_build(const Vec*             positions,
                         int                    n_cells,
                         device::Array<Vec>&    seed,
                         device::Array<double>& volume,
                         device::Array<Vec>&    centroid_from_seed,
                         Faces&                 faces,
                         BuildWork&             work);
        CellsPerTier build_cells_in_rounds(const CellList&        cells,
                                           int                    n_cells,
                                           const domain::Domain&  domain,
                                           double                 drift_margin,
                                           bool                   keep_tree_order,
                                           ghosts::Ghosts&        ghosts,
                                           device::Array<Vec>&    seed,
                                           device::Array<double>& volume,
                                           device::Array<Vec>&    centroid_from_seed,
                                           Faces&                 faces,
                                           BuildWork&             work);
        void put_cells_and_ghost_seeds_into_tree(int                       n_cells,
                                                 const device::Array<Vec>& seed,
                                                 const ghosts::Ghosts&     ghosts,
                                                 bool                      keep_order,
                                                 BuildWork&                work);
        void make_first_guess(const CellList&       cells,
                              int                   n_cells,
                              double                drift_margin,
                              const domain::Domain& domain,
                              BuildWork&            work);
        double mean_cell_spacing(int n_cells, const domain::DomainPointers& domain);
        long long ask_for_balls(int                       n_cells,
                                const domain::Domain&     domain,
                                double                    drift_margin,
                                const device::Array<Vec>& seed,
                                ghosts::Ghosts&           ghosts,
                                BuildWork&                work);
        void stop_if_a_ball_cannot_grow(int n_asking, const BuildWork& work);

        int give_ghost_cells_to_ghost_seeds_of_faces(const CellList&        cells,
                                                     int                    n_cells,
                                                     ghosts::Ghosts&        ghosts,
                                                     Faces&                 faces,
                                                     device::Array<Vec>&    seed,
                                                     device::Array<double>& volume,
                                                     device::Array<Vec>&    centroid_from_seed);
        void list_cells_next_to_ghost_cells(int                 n_cells,
                                            int                 n_ghost_cells,
                                            const Faces&        faces,
                                            device::Array<int>& first_cell_next_to_ghost_cell,
                                            device::Array<int>& cell_next_to_ghost_cell);

        void count_for_log(int n_cells, const CellsPerTier& built, BuildsSinceLog& since_log);
        void print_request_round(long long n_asked, int round, BuildsSinceLog& since_log);

    } // namespace

    /* ---- build ---- */

    // build mesh of the cells at positions, and their ghost cells
    void Mesh::build(const Vec* positions, int n_cells, const domain::Domain& domain, ghosts::Ghosts& ghosts) {

        // copy seeds in, make room, start a new ghost build
        this->n_cells = n_cells;
        start_build(positions, n_cells, seed, volume, centroid_from_seed, faces, work);
        ghosts.start_new_build();

        // forget what cells learned (ghost seeds are gone, cells may have moved to other places)
        work.knowledge.grow_to_at_least(n_cells);
        work.last_security_radius.grow_to_at_least(n_cells);
        work.knowledge.fill(-1.0);
        work.last_security_radius.fill(-1.0);

        // build all cells in rounds
        const CellList     every = CellList{n_cells, nullptr};
        const CellsPerTier built = build_cells_in_rounds(
            every, n_cells, domain, 0.0, false, ghosts, seed, volume, centroid_from_seed, faces, work);

        // give ghost cells to the ghost seeds of the faces
        {
            const timers::Scope timer("GHOST_CELLS");
            n_ghost_cells = give_ghost_cells_to_ghost_seeds_of_faces(
                every, n_cells, ghosts, faces, seed, volume, centroid_from_seed);
        }

        // print partner ranks of the ghosts
        if (mpi::nranks() > 1) {
            const int       partners = ghosts.n_partner_ranks();
            const long long all      = mpi::sum_over_ranks((long long)partners);
            logging::print_labelled("VORONOI",
                                    "Partner ranks of the ghosts per rank: min %d, mean %.1f, max %d",
                                    mpi::min_over_ranks(partners),
                                    (double)all / mpi::nranks(),
                                    mpi::max_over_ranks(partners));
        }

        // moving mesh with individual timesteps: all cells built at this sync
        if constexpr (config::moving_mesh && config::individual_timesteps) {
            built_at_sync.grow_to_at_least(n_cells);
            built_at_sync.fill(true);
        }

        // static mesh with individual timesteps: list cells next to each ghost cell
        if constexpr (config::individual_timesteps && !config::moving_mesh) {
            list_cells_next_to_ghost_cells(
                n_cells, n_ghost_cells, faces, first_cell_next_to_ghost_cell, cell_next_to_ghost_cell);
        }

        // count for log
        count_for_log(n_cells, built, work.since_log);
    }

    // forget faces (at a sync inside a top step, before the builds of lists)
    void Mesh::forget_faces() {

        // seeds move: tree must be updated, faces start at zero
        work.tree_holds_these_seeds = false;
        work.face_counter[0]        = 0;
        faces.n_faces.fill(0);

        // no cell built at this sync yet
        built_at_sync.grow_to_at_least(n_cells);
        built_at_sync.fill(false);
    }

    // build cells of list at new seeds, move ghost seeds with their cells
    void Mesh::build_list(const Vec*            seeds,
                          int                   n_cells,
                          const CellList&       cells,
                          const domain::Domain& domain,
                          double                drift_margin,
                          ghosts::Ghosts&       ghosts) {

        // copy new seeds in, move the kept ghost seeds with their cells
        Vec* seed = this->seed.data();
        device::parallel_for(n_cells, [=] HD(long c) { seed[c] = seeds[c]; });
        ghosts.move_to(seeds, n_cells);

        // build cells of list in rounds (faces of other cells stay)
        work.faces_before = work.face_counter[0];
        work.progress.fill(Progress::not_in_this_build);
        const CellsPerTier per_tier = build_cells_in_rounds(
            cells, n_cells, domain, drift_margin, true, ghosts, this->seed, volume, centroid_from_seed, faces, work);

        // give ghost cells to the ghost seeds of the faces
        {
            const timers::Scope timer("GHOST_CELLS");
            n_ghost_cells = give_ghost_cells_to_ghost_seeds_of_faces(
                cells, n_cells, ghosts, faces, this->seed, volume, centroid_from_seed);
        }

        // mark cells of list as built at this sync
        bool* built = built_at_sync.data();
        device::parallel_for(cells.n, [=] HD(long i) { built[cells[(int)i]] = true; });

        // count for log
        count_for_log(cells.n, per_tier, work.since_log);
    }

    // get cells not built at this sync with a face to the list (also via ghost cells)
    CellList Mesh::neighbours_not_built(const CellList& cells, ghosts::Ghosts& ghosts) {

        // grow and clear marks
        const int n_cells = this->n_cells;
        this->wanted.grow_to_at_least(n_cells);
        this->wanted_ghost_cell.grow_to_at_least(n_ghost_cells);
        neighbours.grow_to_at_least(n_cells);
        this->wanted.fill(false);
        this->wanted_ghost_cell.fill(false);

        // mark cells and ghost cells behind the faces of the list
        bool*      wanted            = this->wanted.data();
        bool*      wanted_ghost_cell = this->wanted_ghost_cell.data();
        const int* first_face        = faces.first_face.data();
        const int* n_faces           = faces.n_faces.data();
        const int* neighbour         = faces.neighbour.data();
        device::parallel_for(cells.n, [=] HD(long i) {
            const int cell = cells[(int)i];

            for (int f = first_face[cell]; f < first_face[cell] + n_faces[cell]; f++) {
                if (neighbour[f] < n_cells) {
                    wanted[neighbour[f]] = true;
                } else {
                    wanted_ghost_cell[neighbour[f] - n_cells] = true;
                }
            }
        });

        // mark cells whose ghost cell is marked on any rank
        ghosts.mark_cells_of_ghost_cells(n_cells, wanted_ghost_cell, wanted);

        // return marked cells not built yet (in cell order)
        const bool* built = built_at_sync.data();
        const int   n =
            device::indices_where(n_cells, [=] HD(int c) { return wanted[c] && !built[c]; }, neighbours.data());
        return CellList{n, neighbours.data()};
    }

    /* ---- log ---- */

    // print one log line for the builds since the last call
    void Mesh::print_builds(const ghosts::Ghosts& ghosts) {

        // sum counts over ranks, reset them
        const timers::Scope         timer("LOG");
        const ghosts::GhostPointers ghost = ghosts.pointers();
        const BuildsSinceLog&       since = work.since_log;
        long long number[5] = {since.n_cells, since.slow, since.exact, ghost.n_ghost_seeds, ghost.n_ghost_cells};
        const int n_rounds  = since.n_request_rounds;
        mpi::sum_over_ranks(number, 5);
        work.since_log = BuildsSinceLog{};

        // write details: share of slow tier, ghosts, CPU fallback, request rounds
        char details[256];
        int  written =
            std::snprintf(details, sizeof details, "%g%% slow tier", 100.0 * (double)number[1] / (double)number[0]);
        if (mpi::nranks() > 1) {
            written += std::snprintf(
                details + written, sizeof details - written, ", ghosts=%lld, used=%lld", number[3], number[4]);
        }
        if (number[2] > 0) {
            written += std::snprintf(details + written, sizeof details - written, ", cpu_fallback=%lld", number[2]);
        }
        if (n_rounds > 0) std::snprintf(details + written, sizeof details - written, ", %d request rounds", n_rounds);

        // print
        logging::print_labelled("VORONOI", "Generated %lld cells (%s)", number[0], details);
    }

    /* ---- info ---- */

    // get pointers for kernels
    MeshPointers Mesh::pointers() const {
        return MeshPointers{n_cells,
                            n_ghost_cells,
                            seed.data(),
                            volume.data(),
                            centroid_from_seed.data(),
                            faces.first_face.data(),
                            faces.n_faces.data(),
                            faces.neighbour.data(),
                            faces.area.data(),
                            faces.centroid_along_face.data(),
                            first_cell_next_to_ghost_cell.data(),
                            cell_next_to_ghost_cell.data(),
                            reference_radius};
    }

    // get tree of the last build
    ngbtree::TreePointers Mesh::tree() const {
        return work.tree.pointers();
    }

    // get point of each tree index (cell, or n_cells + g for ghost seed g)
    const int* Mesh::point_of_tree_index() const {
        return work.tree.input_indices();
    }

    /* ---- helpers for build ---- */

    namespace {

        // copy seeds in, make room for the arrays (face counter starts at zero)
        void start_build(const Vec*             positions,
                         int                    n_cells,
                         device::Array<Vec>&    seed,
                         device::Array<double>& volume,
                         device::Array<Vec>&    centroid_from_seed,
                         Faces&                 faces,
                         BuildWork&             work) {

            // cell arrays
            seed.grow_to_at_least(n_cells);
            volume.grow_to_at_least(n_cells);
            centroid_from_seed.grow_to_at_least(n_cells);
            faces.first_face.grow_to_at_least(n_cells);
            faces.n_faces.grow_to_at_least(n_cells);

            // face arrays
            const long room = (long)FACES_PER_CELL_AT_START * n_cells;
            faces.neighbour.grow_to_at_least(room);
            faces.area.grow_to_at_least(room);
            faces.centroid_along_face.grow_to_at_least((config::dim - 1) * room);

            // build work
            work.tree_index_of_cell.grow_to_at_least(n_cells);
            work.progress.grow_to_at_least(n_cells);
            work.status.grow_to_at_least(n_cells);
            work.known_radius.grow_to_at_least(n_cells);
            work.next_radius.grow_to_at_least(n_cells);
            work.list.grow_to_at_least(n_cells);
            work.face_counter.grow_to_at_least(1);
            work.face_counter[0] = 0;
            work.faces_before    = 0;

            // copy seeds
            Vec* to = seed.data();
            device::parallel_for(n_cells, [=] HD(long c) { to[c] = positions[c]; });
        }

        // build open cells of list in rounds, until no cell on any rank asks for more points
        CellsPerTier build_cells_in_rounds(const CellList&        cells,
                                           int                    n_cells,
                                           const domain::Domain&  domain,
                                           double                 drift_margin,
                                           bool                   keep_tree_order,
                                           ghosts::Ghosts&        ghosts,
                                           device::Array<Vec>&    seed,
                                           device::Array<double>& volume,
                                           device::Array<Vec>&    centroid_from_seed,
                                           Faces&                 faces,
                                           BuildWork&             work) {

            // put seeds and ghost seeds into tree
            {
                const timers::Scope timer("TREE");
                put_cells_and_ghost_seeds_into_tree(n_cells, seed, ghosts, keep_tree_order, work);
            }

            // first guess of the ball of each cell
            {
                const timers::Scope timer("FIRST_GUESS");
                make_first_guess(cells, n_cells, drift_margin, domain, work);
            }

            // ask for points in the first balls
            work.since_log.n_lists++;
            int round = 0;
            {
                const timers::Scope timer("GHOST_SEEDS");
                const long long     n_asked = ask_for_balls(n_cells, domain, drift_margin, seed, ghosts, work);
                if (n_asked > 0) print_request_round(n_asked, ++round, work.since_log);
            }

            // build open cells and ask for more points, until no cell asks
            CellsPerTier built;
            int          n_rounds = 0;
            bool         asked    = true;
            while (asked) {

                // stop run after too many rounds
                if (n_rounds == MAX_ROUNDS)
                    logging::stop_run("VORONOI: the cells still ask for points after %d rounds", n_rounds);

                // update tree if there are new ghost seeds (seeds stay during the rounds)
                if (n_cells + ghosts.pointers().n_ghost_seeds != work.tree.pointers().n_points) {
                    const timers::Scope timer("TREE");
                    put_cells_and_ghost_seeds_into_tree(n_cells, seed, ghosts, false, work);
                }

                // build open cells
                {
                    const timers::Scope timer("CELLS");
                    built.add(build_open_cells(
                        n_cells, domain, drift_margin, ghosts, seed, volume, centroid_from_seed, faces, work));
                }
                n_rounds++;

                // ask for more points
                const timers::Scope timer("GHOST_SEEDS");
                const long long     n_asked = ask_for_balls(n_cells, domain, drift_margin, seed, ghosts, work);
                asked                       = n_asked > 0;
                if (asked) print_request_round(n_asked, ++round, work.since_log);
            }

            return built;
        }

        // put seeds and ghost seeds into tree (keep_order: new ghost seeds only come behind)
        void put_cells_and_ghost_seeds_into_tree(int                       n_cells,
                                                 const device::Array<Vec>& seed,
                                                 const ghosts::Ghosts&     ghosts,
                                                 bool                      keep_order,
                                                 BuildWork&                work) {

            // return if tree holds these seeds already (lists of one sync see the same seeds)
            const ghosts::GhostPointers ghost    = ghosts.pointers();
            const int                   n_points = n_cells + ghost.n_ghost_seeds;
            if (keep_order && work.tree_holds_these_seeds && work.tree.pointers().n_points == n_points) return;
            work.tree_holds_these_seeds = true;
            work.points.grow_to_at_least(n_points);

            // copy seeds, then ghost seeds
            const Vec* cell_seed = seed.data();
            Vec*       points    = work.points.data();
            device::parallel_for(
                n_points, [=] HD(long i) { points[i] = (i < n_cells) ? cell_seed[i] : ghost.position[i - n_cells]; });

            // same number of points means same points (keep_order): move them in the tree
            if (keep_order && work.tree.pointers().n_points == n_points) {
                work.tree.move_points(points);
                return;
            }

            // else build new tree
            work.tree.build(points, n_points);

            // tree index of each cell
            const int* point_of           = work.tree.input_indices();
            int*       tree_index_of_cell = work.tree_index_of_cell.data();
            device::parallel_for(n_points, [=] HD(long t) {
                if (point_of[t] < n_cells) tree_index_of_cell[point_of[t]] = (int)t;
            });
        }

        // make first guess of the ball of each cell (cells with ball inside this rank are open)
        void make_first_guess(const CellList&       cells,
                              int                   n_cells,
                              double                drift_margin,
                              const domain::Domain& domain,
                              BuildWork&            work) {

            // ball radius that needs no asking
            const domain::DomainPointers rank_part = domain.pointers();
            const double                 without_asking =
                fmin(SPACINGS_WITHOUT_ASKING * mean_cell_spacing(n_cells, rank_part), MAX_BALL_RADIUS);

            // guess ball of each cell
            const ngbtree::TreePointers tree       = work.tree.pointers();
            const int*                  tree_index = work.tree_index_of_cell.data();
            double*                     known      = work.known_radius.data();
            double*                     next       = work.next_radius.data();
            Progress*                   progress   = work.progress.data();
            const double*               knowledge  = work.knowledge.data();
            const double*               security   = work.last_security_radius.data();
            device::parallel_for(cells.n, [=] HD(long i) {
                const int cell = cells[(int)i];

                // ball inside this rank: open, knows all points in it
                const int t    = tree_index[cell];
                const Vec seed = tree.positions[t];
                if (domain::ball_is_inside_this_rank(rank_part, seed, without_asking + drift_margin)) {
                    known[cell]    = without_asking;
                    progress[cell] = Progress::open;
                    return;
                }

                // guess: last security radius (grown), else farthest of the nearest neighbours
                double guess = 0.0;
                if (security[cell] > 0.0) {
                    guess = GROWTH_OF_GUESS * security[cell];
                } else {
                    int neighbours[NEAREST_NEIGHBOURS];
                    ngbtree::nearest_neighbours<NEAREST_NEIGHBOURS>(tree, (int)t, neighbours);
                    for (int k = 0; k < NEAREST_NEIGHBOURS && neighbours[k] >= 0; k++)
                        guess = sqrt(norm2(tree.positions[neighbours[k]] - seed));
                }
                guess = (guess > 0.0 && guess < MAX_BALL_RADIUS) ? guess : MAX_BALL_RADIUS;

                // open if what the cell learned in this top step is enough
                const double known_now = knowledge[cell] - 2.0 * drift_margin;
                if (known_now >= guess) {
                    known[cell]    = known_now;
                    progress[cell] = Progress::open;
                    return;
                }

                // else ask for ball of guessed radius
                known[cell]    = (known_now > 0.0) ? known_now : 0.0;
                next[cell]     = guess;
                progress[cell] = Progress::asks_for_more_points;
            });
        }

        // calc mean cell spacing of this rank (only for the first guess)
        double mean_cell_spacing(int n_cells, const domain::DomainPointers& domain) {

            // share of the curve this rank holds
            const double share = (double)(domain.cuts[domain.this_rank + 1] - domain.cuts[domain.this_rank]) /
                                 (double)domain.cuts[domain.n_ranks];

            // spacing (rounding of pow does not matter here)
            return std::pow(share / (double)((n_cells > 0) ? n_cells : 1), 1.0 / config::dim);
        }

        // send balls of asking cells to ghosts, open the cells again (returns balls asked on all ranks)
        long long ask_for_balls(int                       n_cells,
                                const domain::Domain&     domain,
                                double                    drift_margin,
                                const device::Array<Vec>& seed,
                                ghosts::Ghosts&           ghosts,
                                BuildWork&                work) {

            // list asking cells, stop run if a ball cannot grow
            Progress* progress = work.progress.data();
            int*      asking   = work.list.data();
            const int n_asking = device::indices_where(
                n_cells, [=] HD(int c) { return progress[c] == Progress::asks_for_more_points; }, asking);
            stop_if_a_ball_cannot_grow(n_asking, work);

            // balls of asking cells
            work.ball_center.grow_to_at_least(n_asking);
            work.ball_radius.grow_to_at_least(n_asking);
            const Vec*    cell_seed = seed.data();
            double*       known     = work.known_radius.data();
            const double* next      = work.next_radius.data();
            Vec*          center    = work.ball_center.data();
            double*       radius    = work.ball_radius.data();
            device::parallel_for(n_asking, [=] HD(long i) {
                center[i] = cell_seed[asking[i]];
                radius[i] = next[asking[i]];
            });

            // add cells in the balls as ghost seeds
            const long long n_asked =
                ghosts.add_cells_in_balls(center, radius, n_asking, drift_margin, domain, work.tree, n_cells);

            // asking cells know all points in their balls now (also for later builds of this top step)
            double* knowledge = work.knowledge.data();
            device::parallel_for(n_asking, [=] HD(long i) {
                known[asking[i]]     = next[asking[i]];
                knowledge[asking[i]] = fmax(knowledge[asking[i]], next[asking[i]] + 2.0 * drift_margin);
                progress[asking[i]]  = Progress::open;
            });

            return n_asked;
        }

        // stop run if a ball cannot grow (box has too few cells)
        void stop_if_a_ball_cannot_grow(int n_asking, const BuildWork& work) {

            // count cells that ask for no more than they know (ball at MAX_BALL_RADIUS)
            const int*    asking = work.list.data();
            const double* known  = work.known_radius.data();
            const double* next   = work.next_radius.data();
            const int     n_stuck =
                device::sum(n_asking, [=] HD(long i) { return (next[asking[i]] <= known[asking[i]]) ? 1 : 0; });

            // stop run if any
            if (n_stuck > 0) {
                logging::stop_run(
                    "VORONOI: %d cells need points from farther than %g of the box; the box has too few cells",
                    n_stuck,
                    MAX_BALL_RADIUS);
            }
        }

    } // namespace

    /* ---- helpers for ghost cells ---- */

    namespace {

        // give ghost cells to the ghost seeds the faces name (returns number of ghost cells)
        int give_ghost_cells_to_ghost_seeds_of_faces(const CellList&        cells,
                                                     int                    n_cells,
                                                     ghosts::Ghosts&        ghosts,
                                                     Faces&                 faces,
                                                     device::Array<Vec>&    seed,
                                                     device::Array<double>& volume,
                                                     device::Array<Vec>&    centroid_from_seed) {

            // ghost seeds and faces
            const ghosts::GhostPointers before        = ghosts.pointers();
            const int                   n_ghost_seeds = before.n_ghost_seeds;
            const int                   this_rank     = mpi::rank();
            const int*                  first_face    = faces.first_face.data();
            const int*                  n_faces       = faces.n_faces.data();
            int*                        neighbour     = faces.neighbour.data();

            // count faces naming each ghost seed
            device::Array<int>  faces_naming("mesh: faces naming every ghost seed", n_ghost_seeds);
            device::Array<bool> used("mesh: ghost seeds a face names", n_ghost_seeds);
            faces_naming.fill(0);
            int*  naming  = faces_naming.data();
            bool* is_used = used.data();
            device::parallel_for(cells.n, [=] HD(long i) {
                const int cell = cells[(int)i];

                for (int f = first_face[cell]; f < first_face[cell] + n_faces[cell]; f++) {
                    if (neighbour[f] >= n_cells) device::atomic_add(&naming[neighbour[f] - n_cells], 1);
                }
            });

            // used ghost seeds: named by a face (moving mesh + individual timesteps: all of other ranks)
            constexpr bool every_ghost_seed = config::moving_mesh && config::individual_timesteps;
            device::parallel_for(n_ghost_seeds, [=] HD(long g) {
                is_used[g] = every_ghost_seed ? before.owner[g] != this_rank : naming[g] > 0;
            });

            // give ghost cells to used ghost seeds
            ghosts.give_ghost_cells_to(used.data(), n_cells);

            // grow seeds and centroids for the ghost cells
            const ghosts::GhostPointers ghost = ghosts.pointers();
            seed.grow_to_at_least(n_cells + ghost.n_ghost_cells);
            centroid_from_seed.grow_to_at_least(n_cells + ghost.n_ghost_cells);

            // faces name ghost cells instead of ghost seeds
            device::parallel_for(cells.n, [=] HD(long i) {
                const int cell = cells[(int)i];

                for (int f = first_face[cell]; f < first_face[cell] + n_faces[cell]; f++) {
                    if (neighbour[f] >= n_cells) neighbour[f] = n_cells + ghost.ghost_cell[neighbour[f] - n_cells];
                }
            });

            // seeds of ghost cells
            Vec* ghost_cell_seed = seed.data() + n_cells;
            device::parallel_for(ghost.n_ghost_cells,
                                 [=] HD(long i) { ghost_cell_seed[i] = ghost.position[ghost.ghost_seed[i]]; });

            // copy centroids to ghost cells
            if constexpr (config::regularization_speed_by_volume > 0.0) { // and volumes (regularization by volume)
                volume.grow_to_at_least(n_cells + ghost.n_ghost_cells);
                ghosts.copy_to_ghost_cells(n_cells, [&](auto function) {
                    function(centroid_from_seed);
                    function(volume);
                });
            } else {
                ghosts.copy_to_ghost_cells(n_cells, [&](auto function) { function(centroid_from_seed); });
            }

            return ghost.n_ghost_cells;
        }

        // list cells next to each ghost cell (sorted by ghost cell, then in cell order)
        void list_cells_next_to_ghost_cells(int                 n_cells,
                                            int                 n_ghost_cells,
                                            const Faces&        faces,
                                            device::Array<int>& first_cell_next_to_ghost_cell,
                                            device::Array<int>& cell_next_to_ghost_cell) {

            // faces
            const int* first_face = faces.first_face.data();
            const int* n_faces    = faces.n_faces.data();
            const int* neighbour  = faces.neighbour.data();

            // count faces to ghost cells of each cell (one pair per face), first pair of each cell
            device::Array<int> faces_to_ghost_cells("mesh: faces of every cell to ghost cells", n_cells);
            device::Array<int> first_pair("mesh: first pair of every cell", n_cells);
            int*               to_ghost_cells = faces_to_ghost_cells.data();
            device::parallel_for(n_cells, [=] HD(long c) {
                int n = 0;
                for (int f = first_face[c]; f < first_face[c] + n_faces[c]; f++)
                    n += (neighbour[f] >= n_cells) ? 1 : 0;
                to_ghost_cells[c] = n;
            });
            const int n_pairs = device::offsets_from_counts(n_cells, to_ghost_cells, first_pair.data());

            // write pairs (ghost cell, cell), sort by ghost cell (keeps cell order)
            device::Array<uint64_t> ghost_cell_of_pair("mesh: ghost cell of every pair", n_pairs);
            cell_next_to_ghost_cell.grow_to_at_least(n_pairs);
            first_cell_next_to_ghost_cell.grow_to_at_least(n_ghost_cells + 1);
            uint64_t*  ghost_cell = ghost_cell_of_pair.data();
            int*       cell       = cell_next_to_ghost_cell.data();
            const int* first      = first_pair.data();
            device::parallel_for(n_cells, [=] HD(long c) {
                int pair = first[c];
                for (int f = first_face[c]; f < first_face[c] + n_faces[c]; f++) {
                    if (neighbour[f] < n_cells) continue;
                    ghost_cell[pair] = (uint64_t)(neighbour[f] - n_cells);
                    cell[pair]       = (int)c;
                    pair++;
                }
            });
            device::sort_by_key(n_pairs, ghost_cell, cell);

            // first cell of each ghost cell (every ghost cell has a face)
            int* first_cell = first_cell_next_to_ghost_cell.data();
            device::parallel_for(n_pairs, [=] HD(long i) {
                if (i == 0 || ghost_cell[i] != ghost_cell[i - 1]) first_cell[ghost_cell[i]] = (int)i;
            });
            first_cell[n_ghost_cells] = n_pairs;
        }

    } // namespace

    /* ---- helpers for log ---- */

    namespace {

        // add built cells to the log counts
        void count_for_log(int n_cells, const CellsPerTier& built, BuildsSinceLog& since_log) {

            since_log.n_cells += n_cells;
            since_log.slow += built.slow;
            since_log.exact += built.exact;
        }

        // print a request round (numbered within the list, list within the sync)
        void print_request_round(long long n_asked, int round, BuildsSinceLog& since_log) {

            since_log.n_request_rounds++;
            logging::print_labelled(
                "VORONOI", "List %d, round %d: %lld cells asked for more points", since_log.n_lists, round, n_asked);
        }

    } // namespace

} // namespace mesh
