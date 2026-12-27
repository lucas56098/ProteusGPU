#pragma once

//  Device module:
//      - memory, loops and reductions on CPU or GPU (same results on both)
//      - the only module with CUDA code (besides HD in config)
//      - arrays, sorting, and packing of items for MPI

#include "config/config.h"
#include "timers/timers.h"

#include <cstdint>
#include <type_traits>
#include <utility>

namespace mpi {
    struct Blocks;
}

namespace device {

    /* ---- setup ---- */

    // pick GPU and set memory limit (this rank)
    void init(int node_rank, int ranks_on_node, double memory_limit_in_gb);

    // get number of OpenMP threads
    int n_threads();

    /* ---- memory ---- */

    // allocate / free / copy memory (allocate stops the run above the memory limit)
    void* allocate_bytes(const char* name, long bytes);
    void free_bytes(void* memory, long bytes);
    void copy_bytes(void* to, const void* from, long bytes);

    // get peak memory of this rank, print max memory used
    long peak_memory_in_bytes();
    void print_max_memory_usage();

    /* ---- arrays ---- */

    // stores an array usable on CPU and GPU (owns its memory, can be moved but not copied)
    template <typename ElementType> class Array {

        static_assert(std::is_trivially_copyable<ElementType>::value,
                      "an Array holds plain values that can be copied as bytes");

      public:
        // make array (name is shown when memory runs out)
        Array() = default;
        Array(const char* name, long size);
        ~Array();

        // no copies, only moves
        Array(const Array&)            = delete;
        Array& operator=(const Array&) = delete;
        Array(Array&& other) noexcept { swap(other); }
        Array& operator=(Array&& other) noexcept {
            swap(other);
            return *this;
        }

        // get size and data
        long size() const { return length; }
        ElementType* data() { return elements; }
        const ElementType* data() const { return elements; }

        // get element (on the CPU)
        ElementType& operator[](long i) { return elements[i]; }
        const ElementType& operator[](long i) const { return elements[i]; }

        // grow to at least size elements (keeps old elements)
        void grow_to_at_least(long size);

        // set all elements to value
        void fill(const ElementType& value);

      private:
        const char*  name     = "";
        long         length   = 0;
        ElementType* elements = nullptr;

        // swap with other array
        void swap(Array& other) {
            std::swap(name, other.name);
            std::swap(length, other.length);
            std::swap(elements, other.elements);
        }
    };

    // copy first n elements
    template <typename ElementType> void copy(const Array<ElementType>& from, Array<ElementType>& to, long n);

    /* ---- loops ---- */

    // call function(i) for each i in [0, n) (on GPU or CPU)
    template <typename Function> void parallel_for(long n, Function function);

    // same, with tunable GPU block size
    template <int THREADS_PER_BLOCK, int MIN_BLOCKS_PER_MULTIPROCESSOR, typename Function>
    void parallel_for(long n, Function function);

    // same, always on the CPU
    template <typename Function> void parallel_for_on_cpu(long n, Function function);

    /* ---- reductions, scans and sorting ---- */

    // sum / min / max / general reduction of value_of_index(i) over [0, n)
    template <typename ValueFunction> auto sum(long n, ValueFunction value_of_index);
    template <typename ValueFunction> auto min(long n, ValueFunction value_of_index);
    template <typename ValueFunction> auto max(long n, ValueFunction value_of_index);
    template <typename Result, typename ValueFunction, typename CombineFunction>
    Result reduce(long n, Result start, ValueFunction value_of_index, CombineFunction combine);

    // write each i in [0, n) with condition(i) into indices (returns how many)
    template <typename Integer, typename ConditionFunction>
    Integer indices_where(Integer n, ConditionFunction condition, Integer* indices);

    // offsets[i] = sum of counts before i (returns the total)
    int offsets_from_counts(long n, const int* counts, int* offsets);
    long offsets_from_counts(long n, const long* counts, long* offsets);

    // sort keys and move values along (same keys keep their order)
    void sort_by_key(long n, uint64_t* keys, int* values);
    void sort_by_key(long n, uint64_t* keys, long* values);

    /* ---- thread helpers ---- */

    // atomic add (returns the old value)
    HD inline int atomic_add(int* counter, int value);

    // read a value another thread just wrote (past the GPU cache)
    template <typename Value> HD inline Value read_written_by_other_thread(const Value* address);

    // count leading zero bits
    HD inline int count_leading_zero_bits(uint64_t x);
    HD inline int count_leading_zero_bits(uint32_t x);

    /* ---- items for MPI ---- */

    // pack field[index[i]] into item i (item: fixed block of bytes, e.g. all fields of a cell)
    template <typename ElementType>
    void pack_into_items(const Array<ElementType>& field,
                         const int*                index,
                         long                      n,
                         int                       item_bytes,
                         int                       offset,
                         Array<char>&              items);

    // unpack item i into field[first + i]
    template <typename ElementType>
    void unpack_from_items(const Array<char>&  items,
                           long                n,
                           int                 item_bytes,
                           int                 offset,
                           long                first,
                           Array<ElementType>& field);

    // unpack item i into field[index[i]]
    template <typename ElementType>
    void unpack_from_items_at(const Array<char>&  items,
                              long                n,
                              int                 item_bytes,
                              int                 offset,
                              const int*          index,
                              Array<ElementType>& field);

    // send and receive items (mpi::exchange_items for array memory, own block is copied)
    void exchange_items(const void* send, const mpi::Blocks& out, void* receive, const mpi::Blocks& in, int item_bytes);

} // namespace device

// implementation of arrays and loops
#include "array.h"
#include "loops.h"
