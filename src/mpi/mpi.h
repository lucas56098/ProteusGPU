#pragma once

//  MPI module:
//      - communication between ranks (only module that calls MPI)
//      - without MPI the same functions work for a single rank

#include <string>
#include <vector>
#ifdef USE_MPI
// only the C interface of MPI
#define OMPI_SKIP_MPICXX
#define MPICH_SKIP_MPICXX
#include <mpi.h>
#endif

namespace mpi {

    /* ---- start and stop ---- */

    // start / end MPI
    void init(int* argc, char*** argv);
    void finalize();

    // get communicator
#ifdef USE_MPI
    MPI_Comm communicator();
#endif

    // flush output and stop all ranks
    [[noreturn]] void stop_all_ranks();

    /* ---- rank info ---- */

    // get rank, number of ranks, and if this is rank 0
    int rank();
    int nranks();
    bool is_root();

    // get rank and number of ranks on this node
    int node_rank();
    int node_size();

    // gather a value from all ranks on this node
    std::vector<long long> gather_on_node(long long value);

    // get MPI library info for the log
    std::vector<std::string> about_library();

    /* ---- reductions ---- */

    // min / max / sum over all ranks
    int min_over_ranks(int value);
    long long min_over_ranks(long long value);
    double min_over_ranks(double value);
    int max_over_ranks(int value);
    long long max_over_ranks(long long value);
    double max_over_ranks(double value);
    long long sum_over_ranks(long long value);
    double sum_over_ranks(double value);

    // sum / max over all ranks (n values, in place)
    void sum_over_ranks(long long* values, int n);
    void max_over_ranks(double* values, int n);

    // check if value is true on any rank
    bool on_any_rank(bool value);

    /* ---- gathers ---- */

    // gather a value from all ranks
    void gather_from_all_ranks(long long value, long long* value_of_rank);

    // gather items from all ranks (as bytes)
    std::vector<char> gather_items_from_all_ranks(const void* items, int n, int item_bytes);

    // gather one item from all ranks
    void gather_one_item_from_all_ranks(const void* item, int item_bytes, void* all_items);

    /* ---- exchange of items ---- */

    // stores blocks of items for or from other ranks (by rising rank)
    struct Blocks {
        std::vector<int> ranks; // rank of block
        std::vector<int> counts; // items in block
        std::vector<int> first; // first item of block
        int              total = 0; // items in all blocks

        // remove all blocks
        void clear();

        // add a block
        void add(int rank, int count);
    };

    // make blocks for all ranks with count > 0
    Blocks blocks_of_counts(const int* count, int n_ranks);

    // get counts of items from unknown senders (returns sum of to_sum)
    long long counts_from_any_rank(const Blocks& out, long long to_sum, Blocks& in);

    // get counts of items from known senders
    void counts_from_known_ranks(const Blocks& out, const std::vector<int>& senders, Blocks& in);

    // send and receive items (own block is copied by device::exchange_items)
    void exchange_items(const void* send, const Blocks& out, void* receive, const Blocks& in, int item_bytes);

} // namespace mpi
