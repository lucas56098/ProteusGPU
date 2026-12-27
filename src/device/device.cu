//  Device module: implementation of device.h (functions that are no templates)

#include "device/device.h"

#include "logging/logging.h"
#include "mpi/mpi.h"

#ifdef USE_OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

namespace device {

    /* ---- constants and helpers ---- */

    namespace {

        constexpr double BYTES_PER_GB = 1e9;   // bytes per GB

        // stores memory use of this rank (on the GPU also the pool of temp memory)
        struct Memory {
            long limit_in_bytes  = LONG_MAX;
            long in_use_in_bytes = 0;
            long peak_in_bytes   = 0;
#ifdef CUDA
            cudaMemPool_t pool = nullptr;
#endif
        };
        Memory memory;

        // helpers (defined at end of file)
        void warn_if_limit_above(double bytes_of_rank, const char* what);
        void count_new_bytes(const char* name, long bytes);
        long bytes_held();
        void copy_block_of_this_rank(const void*        send,
                                     const mpi::Blocks& out,
                                     void*              receive,
                                     const mpi::Blocks& in,
                                     int                item_bytes);
#ifdef CUDA
        // stores a staging buffer for MPI (the network needs plain device or pinned memory, not managed memory)
        struct StagingBuffer {
            void* memory = nullptr;
            long  bytes  = 0;
        };

        // staging buffers (only grow and keep their place, so the network registers them once)
        StagingBuffer staging_to_send;
        StagingBuffer staging_received;
        void* staging(StagingBuffer& buffer, long bytes);
#endif

    } // namespace

    /* ---- setup ---- */

    // pick GPU and set memory limit (this rank)
    void init(int node_rank, int ranks_on_node, double memory_limit_in_gb) {

        // memory limit
        memory.limit_in_bytes = (long)(memory_limit_in_gb * BYTES_PER_GB);

#ifdef CUDA
        // count GPUs of the node
        int n_gpus = 0;
        stop_on_cuda_error(cudaGetDeviceCount(&n_gpus), "counting the GPUs of the node");
        if (n_gpus == 0) logging::stop_run("DEVICE: no GPU on this node");

        // pick GPU by node rank (the scheduler may also show each rank only its own)
        const int gpu = node_rank % n_gpus;
        stop_on_cuda_error(cudaSetDevice(gpu), "choosing the GPU");
        cudaDeviceProp properties;
        stop_on_cuda_error(cudaGetDeviceProperties(&properties, gpu), "reading the GPU properties");

        // count ranks per GPU and GPUs used (the PCI address tells physical GPUs apart)
        const long long address =
            ((long long)properties.pciDomainID << 16) | (properties.pciBusID << 8) | properties.pciDeviceID;
        std::vector<long long> address_of_node_rank = mpi::gather_on_node(address);
        const int ranks_on_gpu = (int)std::count(address_of_node_rank.begin(), address_of_node_rank.end(), address);
        std::sort(address_of_node_rank.begin(), address_of_node_rank.end());
        const int gpus_used =
            (int)(std::unique(address_of_node_rank.begin(), address_of_node_rank.end()) - address_of_node_rank.begin());

        // log GPUs, warn if the limit is above the GPU memory of this rank
        logging::print("BEGRUN: GPUs used per node = %d (%d ranks/node, %d GPUs visible to a rank)",
                       gpus_used,
                       ranks_on_node,
                       n_gpus);
        logging::print_from_this_rank("CUDA: rank %d on device %d (%s, PCI %04x:%02x:%02x), SM %d.%d, %d rank(s) on it",
                                      mpi::rank(),
                                      gpu,
                                      properties.name,
                                      properties.pciDomainID,
                                      properties.pciBusID,
                                      properties.pciDeviceID,
                                      properties.major,
                                      properties.minor,
                                      ranks_on_gpu);
        warn_if_limit_above((double)properties.totalGlobalMem / ranks_on_gpu, "its share of the GPU memory");

        // keep freed temp memory in the pool up to the limit (so the next temp memory can reuse it)
        stop_on_cuda_error(cudaDeviceGetDefaultMemPool(&memory.pool, gpu), "finding the memory pool of the GPU");
        uint64_t kept = (uint64_t)memory.limit_in_bytes;
        stop_on_cuda_error(cudaMemPoolSetAttribute(memory.pool, cudaMemPoolAttrReleaseThreshold, &kept),
                           "keeping temporary memory in the pool");
#else
        // warn if the limit is above the RAM of this rank
        (void)node_rank;
        const double node_ram = (double)sysconf(_SC_PHYS_PAGES) * (double)sysconf(_SC_PAGE_SIZE);
        warn_if_limit_above(node_ram / ranks_on_node, "its share of the node RAM");
#endif
    }

    // get number of OpenMP threads
    int n_threads() {

#ifdef USE_OPENMP
        return omp_get_max_threads();
#else
        return 1;
#endif
    }

    /* ---- memory ---- */

    // allocate memory (stops the run above the memory limit)
    void* allocate_bytes(const char* name, long bytes) {

        // count bytes
        if (bytes <= 0) return nullptr;
        count_new_bytes(name, bytes);

        void* memory_of_array = nullptr;
#ifdef CUDA
        // GPU: managed memory that prefers to stay on the GPU (the CPU reads it from there)
        stop_on_cuda_error(cudaMallocManaged(&memory_of_array, bytes), name);
        cudaMemLocation gpu = {};
        gpu.type            = cudaMemLocationTypeDevice;
        stop_on_cuda_error(cudaGetDevice(&gpu.id), "finding the GPU");
        stop_on_cuda_error(cudaMemAdvise(memory_of_array, bytes, cudaMemAdviseSetPreferredLocation, gpu), name);
#else
        // CPU: plain memory
        memory_of_array = std::malloc(bytes);
        if (memory_of_array == nullptr) logging::stop_run("DEVICE: no memory left for array %s", name);
#endif
        return memory_of_array;
    }

    // free memory
    void free_bytes(void* memory_of_array, long bytes) {

        if (memory_of_array == nullptr) return;
#ifdef CUDA
        stop_on_cuda_error(cudaFree(memory_of_array), "freeing an array");
#else
        std::free(memory_of_array);
#endif
        memory.in_use_in_bytes -= bytes;
    }

    // copy memory (CPU or GPU)
    void copy_bytes(void* to, const void* from, long bytes) {

        if (bytes <= 0) return;
#ifdef CUDA
        const timers::Scope timer("GPU", timers::Type::gpu);
        stop_on_cuda_error(cudaMemcpy(to, from, bytes, cudaMemcpyDefault), "copying an array");
#else
        std::memcpy(to, from, bytes);
#endif
    }

    // get peak memory of this rank
    long peak_memory_in_bytes() {
        return memory.peak_in_bytes;
    }

    // print max CPU and GPU memory used
    void print_max_memory_usage() {

        constexpr double MIB = 1024.0 * 1024.0;
        const char*      tag = mpi::nranks() > 1 ? " (rank 0)" : "";

        // CPU (ru_maxrss is in KB on Linux)
        struct rusage usage;
        getrusage(RUSAGE_SELF, &usage);
        const double node_ram = (double)sysconf(_SC_PHYS_PAGES) * (double)sysconf(_SC_PAGE_SIZE);
        logging::print("MAIN: maximum CPU memory used%s: %g MiB (%g MiB total)",
                       tag,
                       (double)usage.ru_maxrss * 1024.0 / MIB,
                       node_ram / MIB);

        // GPU
#ifdef CUDA
        size_t free_bytes = 0, total_bytes = 0;
        stop_on_cuda_error(cudaMemGetInfo(&free_bytes, &total_bytes), "reading the GPU memory");
        logging::print("MAIN: maximum GPU memory used%s: %g MiB (%g MiB total)",
                       tag,
                       (double)memory.peak_in_bytes / MIB,
                       (double)total_bytes / MIB);
#endif
    }

    /* ---- items for MPI ---- */

    // send and receive items (mpi::exchange_items for array memory, own block is copied)
    void exchange_items(const void*        send,
                        const mpi::Blocks& out,
                        void*              receive,
                        const mpi::Blocks& in,
                        int                item_bytes) {

        // GPU with several ranks: through the staging buffers (own block last, as receive is overwritten)
#ifdef CUDA
        if (mpi::nranks() > 1) {
            const long send_bytes    = (long)out.total * item_bytes;
            const long receive_bytes = (long)in.total * item_bytes;
            void*      to_send       = staging(staging_to_send, send_bytes);
            void*      received      = staging(staging_received, receive_bytes);
            if (send_bytes > 0)
                stop_on_cuda_error(cudaMemcpy(to_send, send, send_bytes, cudaMemcpyDefault), "staging items to send");
            mpi::exchange_items(to_send, out, received, in, item_bytes);
            if (receive_bytes > 0) {
                stop_on_cuda_error(cudaMemcpy(receive, received, receive_bytes, cudaMemcpyDefault),
                                   "taking the items received");
            }
            copy_block_of_this_rank(send, out, receive, in, item_bytes);
            return;
        }
#endif

        // else: copy own block, exchange the rest
        copy_block_of_this_rank(send, out, receive, in, item_bytes);
        mpi::exchange_items(send, out, receive, in, item_bytes);
    }

    /* ---- helpers of the loops (declared in loops.h) ---- */

    // wait for the GPU (stops run if its work failed)
    void wait_for_gpu(const char* what) {

#ifdef CUDA
        stop_on_cuda_error(cudaGetLastError(), what);
        stop_on_cuda_error(cudaDeviceSynchronize(), what);
#else
        (void)what;
#endif
    }

    // allocate temp memory for one loop (on the GPU from CUDA's fast pool, where the whole pool counts)
    void* allocate_temporary(long bytes) {

        void* temporary = nullptr;
#ifdef CUDA
        stop_on_cuda_error(cudaMallocAsync(&temporary, bytes, 0), "allocating temporary memory");
        count_new_bytes("temporary memory", 0);
#else
        count_new_bytes("temporary memory", bytes);
        temporary = std::malloc(bytes);
        if (temporary == nullptr) logging::stop_run("DEVICE: no memory left for temporary memory");
#endif
        return temporary;
    }

    // free temp memory (on the GPU back into the pool, where it still counts)
    void free_temporary(void* temporary, long bytes) {

#ifdef CUDA
        (void)bytes;
        stop_on_cuda_error(cudaFreeAsync(temporary, 0), "freeing temporary memory");
#else
        std::free(temporary);
        memory.in_use_in_bytes -= bytes;
#endif
    }

    // stop run on a CUDA error
#ifdef CUDA
    void stop_on_cuda_error(cudaError_t result, const char* what) {
        if (result != cudaSuccess) logging::stop_run("DEVICE: CUDA error at %s: %s", what, cudaGetErrorString(result));
    }
#endif

    /* ---- helpers ---- */

    namespace {

        // warn if the memory limit is above the memory this rank has
        void warn_if_limit_above(double bytes_of_rank, const char* what) {

            if (memory.limit_in_bytes > bytes_of_rank) {
                logging::print_from_this_rank(
                    "BEGRUN: Warning! rank %d: the memory limit of %.3f GB is more than %s, %.3f GB",
                    mpi::rank(),
                    memory.limit_in_bytes / BYTES_PER_GB,
                    what,
                    bytes_of_rank / BYTES_PER_GB);
            }
        }

        // count new bytes and the peak (stops the run above the memory limit)
        void count_new_bytes(const char* name, long bytes) {

            long held = bytes_held() + bytes;

            // above limit: the pool first gives back what it keeps (GPU)
#ifdef CUDA
            if (held > memory.limit_in_bytes) {
                stop_on_cuda_error(cudaDeviceSynchronize(), "waiting for the GPU before the pool gives back memory");
                stop_on_cuda_error(cudaMemPoolTrimTo(memory.pool, 0), "giving back the memory the pool keeps");
                held = bytes_held() + bytes;
            }
#endif

            // still above limit: stop run
            if (held > memory.limit_in_bytes) {
                logging::stop_run("DEVICE: %s takes this rank to %.3f GB, above its limit of %.3f GB",
                                  name,
                                  held / BYTES_PER_GB,
                                  memory.limit_in_bytes / BYTES_PER_GB);
            }

            // count bytes and peak
            memory.in_use_in_bytes += bytes;
            if (held > memory.peak_in_bytes) memory.peak_in_bytes = held;
        }

        // get memory this rank holds (on the GPU incl. the pool)
        long bytes_held() {

#ifdef CUDA
            uint64_t in_pool = 0;
            stop_on_cuda_error(cudaMemPoolGetAttribute(memory.pool, cudaMemPoolAttrReservedMemCurrent, &in_pool),
                               "reading the memory the pool holds");
            return memory.in_use_in_bytes + (long)in_pool;
#else
            return memory.in_use_in_bytes;
#endif
        }

        // copy own block (periodic copies of own cells are the only blocks a rank has with itself)
        void copy_block_of_this_rank(const void*        send,
                                     const mpi::Blocks& out,
                                     void*              receive,
                                     const mpi::Blocks& in,
                                     int                item_bytes) {

            // find own block in out and in
            const int  this_rank = mpi::rank();
            const auto in_out    = std::lower_bound(out.ranks.begin(), out.ranks.end(), this_rank);
            const auto in_in     = std::lower_bound(in.ranks.begin(), in.ranks.end(), this_rank);
            const bool in_both =
                in_out != out.ranks.end() && *in_out == this_rank && in_in != in.ranks.end() && *in_in == this_rank;
            if (!in_both) return;

            // copy it
            const long from = out.first[in_out - out.ranks.begin()];
            const long to   = in.first[in_in - in.ranks.begin()];
            copy_bytes(static_cast<char*>(receive) + to * item_bytes,
                       static_cast<const char*>(send) + from * item_bytes,
                       (long)out.counts[in_out - out.ranks.begin()] * item_bytes);
        }

        // get staging buffer of at least bytes (25% extra when it grows; device memory with GPU_AWARE_MPI, else pinned)
#ifdef CUDA
        void* staging(StagingBuffer& buffer, long bytes) {

            if (bytes <= buffer.bytes) return buffer.memory;
            const long size = bytes + bytes / 4;
#ifdef GPU_AWARE_MPI
            if (buffer.memory) stop_on_cuda_error(cudaFree(buffer.memory), "freeing a staging buffer");
            stop_on_cuda_error(cudaMalloc(&buffer.memory, size), "allocating a staging buffer for MPI");
#else
            if (buffer.memory) stop_on_cuda_error(cudaFreeHost(buffer.memory), "freeing a staging buffer");
            stop_on_cuda_error(cudaMallocHost(&buffer.memory, size), "allocating a staging buffer for MPI");
#endif
            buffer.bytes = size;
            return buffer.memory;
        }
#endif

    } // namespace

} // namespace device
