#include "qsa-host-store.h"
#include "qsa-host-geometry.h"
#include "ggml.h"
#include "../../ggml/src/ggml-cuda/custom-dispatch.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda.h>
#define QSA_HAS_CUDA_DRIVER_VMM 1
#else
#define QSA_HAS_CUDA_DRIVER_VMM 0
#endif
#include <math_constants.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <sys/stat.h>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#else
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <winioctl.h>
#include <io.h>
#include <intrin.h>
#include <malloc.h>
#endif

inline int qsa_ctz(uint32_t x) {
#ifdef _WIN32
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return (int) idx;
#else
    return __builtin_ctz(x);
#endif
}
#ifdef __linux__
#include <linux/falloc.h>
#endif

namespace qsa_host {
namespace {

void cu(cudaError_t e) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("QSA host CUDA: ") + cudaGetErrorString(e));
    }
}

size_t mul(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max()/b) {
        throw std::invalid_argument("QSA host size overflow");
    }
    return a*b;
}

size_t add(size_t a, size_t b) {
    if (a > std::numeric_limits<size_t>::max() - b) {
        throw std::invalid_argument("QSA host size overflow");
    }
    return a + b;
}

uint64_t fingerprint(const unsigned char * data, size_t bytes) {
    uint64_t hash = 1469598103934665603ull;
    for (size_t i = 0; i < bytes; ++i) {
        hash = (hash ^ data[i])*1099511628211ull;
    }
    return hash;
}

struct device_buffer {
    void * p = nullptr;
    void allocate(size_t n) { reset(); if (n) cu(cudaMalloc(&p, n)); }
    void reset() { if (p) cudaFree(p); p = nullptr; }
    ~device_buffer() { reset(); }
};

#if QSA_HAS_CUDA_DRIVER_VMM
struct vmm_driver_api {
    bool probed = false;
    bool available = false;
    decltype(&cuDeviceGet) dev_get = nullptr;
    decltype(&cuDeviceGetAttribute) dev_attr = nullptr;
    decltype(&cuMemGetAllocationGranularity) mem_gran = nullptr;
    decltype(&cuMemAddressReserve) mem_reserve = nullptr;
    decltype(&cuMemAddressFree) mem_free = nullptr;
    decltype(&cuMemCreate) mem_create = nullptr;
    decltype(&cuMemRelease) mem_release = nullptr;
    decltype(&cuMemMap) mem_map = nullptr;
    decltype(&cuMemUnmap) mem_unmap = nullptr;
    decltype(&cuMemSetAccess) mem_set_access = nullptr;

    static vmm_driver_api & instance() {
        static vmm_driver_api api;
        return api;
    }

    template <typename Fn>
    static bool resolve(const char * name, Fn & out) {
        void * fn = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
        const cudaError_t err = cudaGetDriverEntryPointByVersion(name, &fn, CUDA_VERSION, cudaEnableDefault, nullptr);
#elif defined(CUDART_VERSION) && CUDART_VERSION >= 11030
        const cudaError_t err = cudaGetDriverEntryPoint(name, &fn, cudaEnableDefault, nullptr);
#else
        const cudaError_t err = cudaErrorNotSupported;
#endif
        if (err != cudaSuccess || !fn) {
            return false;
        }
        out = reinterpret_cast<Fn>(fn);
        return true;
    }

    bool init(int device_ordinal, size_t * gran_out) {
        if (!probed) {
            probed = true;
            const char * vmm_env = std::getenv("BEL_QSA_VMM");
            if (!vmm_env || std::strcmp(vmm_env, "0") != 0) {
                cudaFree(0);
                available =
                    resolve("cuDeviceGet", dev_get) &&
                    resolve("cuDeviceGetAttribute", dev_attr) &&
                    resolve("cuMemGetAllocationGranularity", mem_gran) &&
                    resolve("cuMemAddressReserve", mem_reserve) &&
                    resolve("cuMemAddressFree", mem_free) &&
                    resolve("cuMemCreate", mem_create) &&
                    resolve("cuMemRelease", mem_release) &&
                    resolve("cuMemMap", mem_map) &&
                    resolve("cuMemUnmap", mem_unmap) &&
                    resolve("cuMemSetAccess", mem_set_access);
            }
        }
        if (!available) return false;
        CUdevice cu_dev = 0;
        int supported = 0;
        if (dev_get(&cu_dev, device_ordinal) != CUDA_SUCCESS ||
                dev_attr(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev) != CUDA_SUCCESS ||
                !supported) {
            return false;
        }
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = cu_dev;
        size_t gran = 0;
        if (mem_gran(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS || gran == 0) {
            return false;
        }
        if (gran_out) *gran_out = gran;
        return true;
    }
};
#endif

struct direct_kv_storage {
    struct vmm_chunk {
        uintptr_t ptr = 0;
        size_t bytes = 0;
    };
    bool use_vmm = false;
    int device_ordinal = 0;
    uint32_t layers = 0;
    uint32_t max_cells = 0;
    uint32_t mapped_cells = 0;
    size_t row_bytes = 576;
    size_t gran = 0;
    size_t layer_va_stride = 0;
    size_t mapped_layer_bytes = 0;
    uintptr_t va_base = 0;
    size_t va_bytes = 0;
    std::vector<vmm_chunk> chunks;
    uint8_t * realloc_buf = nullptr;
    size_t realloc_layer_bytes = 0;

    static size_t round_up_gran(size_t x, size_t g) {
        return g ? ((x + g - 1)/g)*g : x;
    }

    uint8_t * layer_ptr(uint32_t layer) const {
        if (use_vmm) {
            return reinterpret_cast<uint8_t *>(va_base) + size_t(layer)*layer_va_stride;
        }
        return realloc_buf ? realloc_buf + size_t(layer)*realloc_layer_bytes : nullptr;
    }

    size_t mapped_bytes() const {
        return use_vmm ? mapped_layer_bytes*layers : realloc_layer_bytes*layers;
    }

    size_t reserved_bytes() const {
        return use_vmm ? va_bytes : realloc_layer_bytes*layers;
    }

    size_t estimate_grow_bytes(uint32_t target_cells) const {
        if (target_cells <= mapped_cells) return 0;
        const uint32_t clamped = std::min(target_cells, max_cells);
        const size_t target_lb = size_t(clamped)*row_bytes;
        if (use_vmm) {
            const size_t new_lb = round_up_gran(target_lb, gran);
            return new_lb > mapped_layer_bytes ? (new_lb - mapped_layer_bytes)*layers : 0;
        }
        return target_lb*layers;
    }

    void reset() {
#if QSA_HAS_CUDA_DRIVER_VMM
        if (use_vmm && va_base) {
            auto & api = vmm_driver_api::instance();
            for (const auto & ch : chunks) {
                api.mem_unmap(static_cast<CUdeviceptr>(ch.ptr), ch.bytes);
            }
            chunks.clear();
            api.mem_free(static_cast<CUdeviceptr>(va_base), va_bytes);
            va_base = 0;
            va_bytes = 0;
            mapped_layer_bytes = 0;
        }
#endif
        if (realloc_buf) {
            cudaFree(realloc_buf);
            realloc_buf = nullptr;
            realloc_layer_bytes = 0;
        }
        use_vmm = false;
        mapped_cells = 0;
    }

    ~direct_kv_storage() { reset(); }

    void init(int dev, uint32_t n_layers, uint32_t n_max_cells, uint32_t n_init_cells, size_t bytes_per_row) {
        reset();
        device_ordinal = dev;
        layers = n_layers;
        max_cells = n_max_cells;
        row_bytes = bytes_per_row;
        const uint32_t init_c = std::max<uint32_t>(1, std::min(n_init_cells ? n_init_cells : n_max_cells, n_max_cells));
#if QSA_HAS_CUDA_DRIVER_VMM
        auto & api = vmm_driver_api::instance();
        size_t g = 0;
        if (api.init(dev, &g)) {
            gran = g;
            layer_va_stride = round_up_gran(size_t(max_cells)*row_bytes, gran);
            va_bytes = layer_va_stride*layers;
            CUdeviceptr reserved = 0;
            if (api.mem_reserve(&reserved, va_bytes, gran, 0, 0) == CUDA_SUCCESS && reserved != 0) {
                use_vmm = true;
                va_base = static_cast<uintptr_t>(reserved);
                try {
                    grow(init_c, nullptr);
                    cu(cudaDeviceSynchronize());
                    return;
                } catch (...) {
                    reset();
                }
            }
        }
#endif
        use_vmm = false;
        const size_t lb = size_t(init_c)*row_bytes;
        cu(cudaMalloc(&realloc_buf, lb*layers));
        cu(cudaMemset(realloc_buf, 0, lb*layers));
        cu(cudaDeviceSynchronize());
        realloc_layer_bytes = lb;
        mapped_cells = init_c;
    }

    // Returns true iff base virtual addresses of existing layers moved.
    bool grow(uint32_t target_cells, cudaStream_t stream) {
        const uint32_t next_cells = std::min(target_cells, max_cells);
        if (next_cells <= mapped_cells) return false;
#if QSA_HAS_CUDA_DRIVER_VMM
        if (use_vmm) {
            auto & api = vmm_driver_api::instance();
            const size_t new_lb = round_up_gran(size_t(next_cells)*row_bytes, gran);
            if (new_lb > mapped_layer_bytes) {
                const size_t delta = new_lb - mapped_layer_bytes;
                CUdevice cu_dev = 0;
                if (api.dev_get(&cu_dev, device_ordinal) != CUDA_SUCCESS) {
                    throw std::runtime_error("QSA VMM device lookup failed");
                }
                CUmemAllocationProp prop = {};
                prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
                prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                prop.location.id = cu_dev;
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = cu_dev;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                std::vector<vmm_chunk> added;
                added.reserve(layers);
                for (uint32_t l = 0; l < layers; ++l) {
                    CUmemGenericAllocationHandle handle = 0;
                    const CUresult cr = api.mem_create(&handle, delta, &prop, 0);
                    if (cr != CUDA_SUCCESS) {
                        for (const auto & ch : added) api.mem_unmap(static_cast<CUdeviceptr>(ch.ptr), ch.bytes);
                        throw std::runtime_error("QSA VMM cuMemCreate out of memory");
                    }
                    const CUdeviceptr ptr = static_cast<CUdeviceptr>(va_base + size_t(l)*layer_va_stride + mapped_layer_bytes);
                    const CUresult mr = api.mem_map(ptr, delta, 0, handle, 0);
                    api.mem_release(handle);
                    if (mr != CUDA_SUCCESS || api.mem_set_access(ptr, delta, &access, 1) != CUDA_SUCCESS) {
                        if (mr == CUDA_SUCCESS) api.mem_unmap(ptr, delta);
                        for (const auto & ch : added) api.mem_unmap(static_cast<CUdeviceptr>(ch.ptr), ch.bytes);
                        throw std::runtime_error("QSA VMM map/access failed");
                    }
                    added.push_back({ static_cast<uintptr_t>(ptr), delta });
                    if (stream) {
                        cu(cudaMemsetAsync(reinterpret_cast<void *>(ptr), 0, delta, stream));
                    } else {
                        cu(cudaMemset(reinterpret_cast<void *>(ptr), 0, delta));
                    }
                }
                chunks.insert(chunks.end(), added.begin(), added.end());
                mapped_layer_bytes = new_lb;
            }
            mapped_cells = next_cells;
            return false;
        }
#endif
        const size_t new_lb = size_t(next_cells)*row_bytes;
        uint8_t * next_buf = nullptr;
        cu(cudaMalloc(&next_buf, new_lb*layers));
        try {
            if (stream) {
                cu(cudaMemsetAsync(next_buf, 0, new_lb*layers, stream));
                for (uint32_t l = 0; l < layers; ++l) {
                    if (realloc_buf && realloc_layer_bytes > 0) {
                        cu(cudaMemcpyAsync(next_buf + size_t(l)*new_lb, realloc_buf + size_t(l)*realloc_layer_bytes,
                                realloc_layer_bytes, cudaMemcpyDeviceToDevice, stream));
                    }
                }
                cu(cudaStreamSynchronize(stream));
            } else {
                cu(cudaMemset(next_buf, 0, new_lb*layers));
                for (uint32_t l = 0; l < layers; ++l) {
                    if (realloc_buf && realloc_layer_bytes > 0) {
                        cu(cudaMemcpy(next_buf + size_t(l)*new_lb, realloc_buf + size_t(l)*realloc_layer_bytes,
                                realloc_layer_bytes, cudaMemcpyDeviceToDevice));
                    }
                }
            }
        } catch (...) {
            cudaFree(next_buf);
            throw;
        }
        if (realloc_buf) cudaFree(realloc_buf);
        realloc_buf = next_buf;
        realloc_layer_bytes = new_lb;
        mapped_cells = next_cells;
        return true;
    }
};

struct pinned_buffer {
    void * p = nullptr;
    void allocate(size_t n, unsigned flags = cudaHostAllocDefault) { reset(); if (n) cu(cudaHostAlloc(&p, n, flags)); }
    void reset() { if (p) cudaFreeHost(p); p = nullptr; }
    ~pinned_buffer() { reset(); }
};

struct anon_mmap {
    unsigned char * p = nullptr;
    size_t size = 0;
    void allocate(size_t n) {
        reset();
#ifndef _WIN32
        int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_NORESERVE
        flags |= MAP_NORESERVE;
#endif
        void * value = mmap(nullptr, n, PROT_READ | PROT_WRITE, flags, -1, 0);
        if (value == MAP_FAILED) throw std::bad_alloc();
        p = static_cast<unsigned char *>(value);
        size = n;
#else
        GGML_UNUSED(n);
        throw std::bad_alloc();
#endif
    }
    void reset() {
#ifndef _WIN32
        if (p) munmap(p, size);
#endif
        p = nullptr;
        size = 0;
    }
    ~anon_mmap() { reset(); }
};

struct aligned_buffer {
    unsigned char * p = nullptr;
    size_t size = 0;
    void allocate(size_t n) {
        void * value = nullptr;
#ifdef _WIN32
        value = _aligned_malloc(n, 4096);
        if (value == nullptr) throw std::bad_alloc();
#else
        if (posix_memalign(&value, 4096, n) != 0) throw std::bad_alloc();
#endif
        p = static_cast<unsigned char *>(value);
        size = n;
        std::memset(p, 0, n);
    }
    ~aligned_buffer() {
#ifdef _WIN32
        _aligned_free(p);
#else
        std::free(p);
#endif
    }
};

inline int qsa_close_fd(int fd) {
#ifdef _WIN32
    return _close(fd);
#else
    return close(fd);
#endif
}

struct file_descriptor {
    int value = -1;
    void reset(int fd) { if (value >= 0) qsa_close_fd(value); value = fd; }
    ~file_descriptor() { if (value >= 0) qsa_close_fd(value); }
};

#ifdef _WIN32
struct win_file_handle {
    win_file_handle() = default;
    HANDLE value = INVALID_HANDLE_VALUE;
    void reset(HANDLE h) { if (value != INVALID_HANDLE_VALUE) CloseHandle(value); value = h; }
    ~win_file_handle() { if (value != INVALID_HANDLE_VALUE) CloseHandle(value); }
    win_file_handle(const win_file_handle &) = delete;
    win_file_handle & operator=(const win_file_handle &) = delete;
};
#endif

struct events {
    cudaStream_t stream = nullptr;
    cudaEvent_t ready[2] = {nullptr, nullptr};
    cudaEvent_t done[2] = {nullptr, nullptr};
    cudaEvent_t pack_done[2] = {nullptr, nullptr};
    cudaEvent_t stage_done = nullptr;
    void allocate() {
        cu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        for (int i = 0; i < 2; ++i) {
            cu(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming));
            cu(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
            cu(cudaEventCreateWithFlags(&pack_done[i], cudaEventDisableTiming));
        }
        cu(cudaEventCreateWithFlags(&stage_done, cudaEventDisableTiming));
    }
    ~events() {
        if (stage_done) cudaEventDestroy(stage_done);
        for (int i = 0; i < 2; ++i) {
            if (pack_done[i]) cudaEventDestroy(pack_done[i]);
            if (done[i]) cudaEventDestroy(done[i]);
            if (ready[i]) cudaEventDestroy(ready[i]);
        }
        if (stream) cudaStreamDestroy(stream);
    }
};

struct host_pin_guard {
    void * p = nullptr;
    void * dev_ptr = nullptr;
    size_t size = 0;
    bool registered = false;
    bool mapped = false;

    bool register_range(void * ptr, size_t bytes, const char * label, bool allow_mapped) {
        unregister();
        if (!ptr || !bytes) return false;
        if (const char * env = std::getenv("BEL_QSA_NO_HOST_PIN")) {
            if (env[0] == '1' && env[1] == '\0') return false;
        }
        if (allow_mapped) {
            const cudaError_t err = cudaHostRegister(ptr, bytes, cudaHostRegisterMapped);
            if (err == cudaSuccess) {
                void * dp = nullptr;
                const cudaError_t gerr = cudaHostGetDevicePointer(&dp, ptr, 0);
                if (gerr == cudaSuccess && dp) {
                    p = ptr;
                    dev_ptr = dp;
                    size = bytes;
                    registered = true;
                    mapped = true;
                    return true;
                }
                (void) cudaGetLastError();
                p = ptr;
                dev_ptr = nullptr;
                size = bytes;
                registered = true;
                mapped = false;
                return true;
            }
            (void) cudaGetLastError();
        }
        const cudaError_t err = cudaHostRegister(ptr, bytes, cudaHostRegisterDefault);
        if (err == cudaSuccess) {
            p = ptr;
            dev_ptr = nullptr;
            size = bytes;
            registered = true;
            mapped = false;
            return true;
        }
        (void) cudaGetLastError();
        std::fprintf(stderr, "QSA host: cudaHostRegister(%s, %zu B) failed (%s); "
                     "falling back to staged copies\n", label, bytes, cudaGetErrorString(err));
        return false;
    }

    void unregister() noexcept {
        if (registered && p) {
            cudaHostUnregister(p);
        }
        p = nullptr;
        dev_ptr = nullptr;
        size = 0;
        registered = false;
        mapped = false;
    }

    ~host_pin_guard() { unregister(); }
};

struct split_admit_desc {
    uint32_t dst_slot;
    uint32_t src_hslot;
    uint32_t block_id;
    uint32_t pad;
};

struct split_row_desc {
    uint32_t dst_row;
    uint32_t src_hslot;
    uint32_t block_id;
    uint32_t row_in_block;
};

struct copy_block_desc {
    uint64_t src_byte_off;
    uint32_t dst_slot;
    uint32_t pad;
};

struct copy_run_item {
    const unsigned char * src;
    size_t dst_slot;
};

// One warp per selected row, adapted from BasinKV's QSA hot/UVA gather; copy raw bytes instead of dequantizing.
__global__ void pack(const unsigned char * const * src, unsigned char * dst, size_t row_bytes, uint32_t n) {
    const uint32_t row = blockIdx.x*4 + threadIdx.x/32;
    const uint32_t lane = threadIdx.x%32;
    if (row >= n) return;
    const unsigned char * s = src[row];
    if (!s) return;
    const auto * from = reinterpret_cast<const uint32_t *>(s);
    auto * to = reinterpret_cast<uint32_t *>(dst + row*row_bytes);
    for (size_t i = lane; i < row_bytes/4; i += 32) to[i] = from[i];
}

// Recombine split-plane NVFP4 blocks (8,192 B payload in pinned history_ram +
// 1,024 B scales in pinned scale_plane) directly into GPU hot slots (9,216 B
// interleaved), byte-identical to join_nvfp4_block(). Grid: (n_blocks), Block: (256).
__global__ void join_split_blocks_kernel(
        const unsigned char * __restrict__ history_ram_dev,
        const unsigned char * __restrict__ scale_plane_dev,
        unsigned char * __restrict__ hot_dev,
        const split_admit_desc * __restrict__ descs,
        size_t ram_stride,
        size_t scale_block_bytes,
        size_t block_bytes,
        uint32_t n_blocks) {
    const uint32_t idx_blk = blockIdx.x;
    if (idx_blk >= n_blocks) return;
    const split_admit_desc d = descs[idx_blk];
    const uint32_t * __restrict__ pay32 = reinterpret_cast<const uint32_t *>(
            history_ram_dev + size_t(d.src_hslot)*ram_stride);
    const uint32_t * __restrict__ scl32 = reinterpret_cast<const uint32_t *>(
            scale_plane_dev + size_t(d.block_id)*scale_block_bytes);
    uint32_t * __restrict__ dst32 = reinterpret_cast<uint32_t *>(
            hot_dev + size_t(d.dst_slot)*block_bytes);
    const uint32_t t = threadIdx.x;
    // 16 rows * 4 sub-rows = 64 sub-rows. Each sub-row is 36 uint32s:
    // 32 uint32s (128 B) payload followed by 4 uint32s (16 B) E4M3 scales.
    #pragma unroll
    for (uint32_t i = t; i < 2048u; i += 256u) {
        const uint32_t sr = i >> 5;
        const uint32_t pw = i & 31u;
        dst32[sr*36u + pw] = pay32[i];
    }
    // 64 sub-rows * 4 uint32s = 256 uint32s of scales (one per thread).
    const uint32_t sr = t >> 2;
    const uint32_t sw = t & 3u;
    dst32[sr*36u + 32u + sw] = scl32[t];
}

// Gather and recombine individual split-plane NVFP4 rows directly from pinned
// history_ram + scale_plane into packed[dst_row], one warp (32 threads) per row.
// Grid: ((n_rows + 3)/4), Block: (128).
__global__ void pack_split_rows_kernel(
        const unsigned char * __restrict__ history_ram_dev,
        const unsigned char * __restrict__ scale_plane_dev,
        unsigned char * __restrict__ packed_dev,
        const split_row_desc * __restrict__ descs,
        size_t ram_stride,
        size_t scale_block_bytes,
        uint32_t n_rows) {
    const uint32_t idx = blockIdx.x*4u + threadIdx.x/32u;
    const uint32_t lane = threadIdx.x & 31u;
    if (idx >= n_rows) return;
    const split_row_desc d = descs[idx];
    const uint32_t * __restrict__ pay32 = reinterpret_cast<const uint32_t *>(
            history_ram_dev + size_t(d.src_hslot)*ram_stride + size_t(d.row_in_block)*512u);
    const uint32_t * __restrict__ scl32 = reinterpret_cast<const uint32_t *>(
            scale_plane_dev + size_t(d.block_id)*scale_block_bytes + size_t(d.row_in_block)*64u);
    uint32_t * __restrict__ dst32 = reinterpret_cast<uint32_t *>(
            packed_dev + size_t(d.dst_row)*576u);
    #pragma unroll
    for (uint32_t s = 0; s < 4u; ++s) {
        dst32[s*36u + lane] = pay32[s*32u + lane];
    }
    if (lane < 16u) {
        const uint32_t s = lane >> 2;
        const uint32_t sw = lane & 3u;
        dst32[s*36u + 32u + sw] = scl32[lane];
    }
}

// Copy whole interleaved/dense blocks from a pinned-mapped host buffer into
// GPU hot slots in one launch. Grid: (n_blocks), Block: (256).
__global__ void copy_blocks_kernel(
        const unsigned char * __restrict__ src_base_dev,
        unsigned char * __restrict__ hot_dev,
        const copy_block_desc * __restrict__ descs,
        size_t block_bytes,
        uint32_t n_blocks) {
    const uint32_t idx_blk = blockIdx.x;
    if (idx_blk >= n_blocks) return;
    const copy_block_desc d = descs[idx_blk];
    const uint32_t * __restrict__ from = reinterpret_cast<const uint32_t *>(src_base_dev + d.src_byte_off);
    uint32_t * __restrict__ to = reinterpret_cast<uint32_t *>(hot_dev + size_t(d.dst_slot)*block_bytes);
    const size_t words = block_bytes/4;
    for (size_t i = threadIdx.x; i < words; i += 256u) {
        to[i] = from[i];
    }
}

__global__ void scatter(const unsigned char * src, unsigned char * dst, const uint32_t * offsets, size_t row_bytes, uint32_t n) {
    const uint32_t row = blockIdx.x*4 + threadIdx.x/32;
    const uint32_t lane = threadIdx.x%32;
    if (row >= n) return;
    const auto * from = reinterpret_cast<const uint32_t *>(src + row*row_bytes);
    auto * to = reinterpret_cast<uint32_t *>(dst + offsets[row]);
    for (size_t i = lane; i < row_bytes/4; i += 32) to[i] = from[i];
}

__global__ void fill_half(uint16_t * dst, size_t n, uint16_t value) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < n) dst[i] = value;
}

__global__ void scatter_q4_rows(const unsigned char * src, const uint32_t * cells,
        unsigned char * dst, uint32_t n, uint32_t cap) {
    const uint32_t row = blockIdx.x;
    if (row >= n) return;
    const uint32_t cell = cells[row];
    if (cell >= cap) return;
    const auto * from = src + size_t(row)*576;
    for (uint32_t i = threadIdx.x; i < 288; i += blockDim.x) {
        dst[size_t(cell)*288 + i] = from[i];
        dst[size_t(cap)*288 + size_t(cell)*288 + i] = from[288 + i];
    }
}

__global__ void scatter_q4_compact_rows(const unsigned char * src, unsigned char * dst,
        uint32_t n, uint32_t cap) {
    const uint32_t row = blockIdx.x;
    if (row >= n || row >= cap) return;
    const auto * from = src + size_t(row)*576;
    for (uint32_t i = threadIdx.x; i < 288; i += blockDim.x) {
        dst[size_t(row)*288 + i] = from[i];
        dst[size_t(cap)*288 + size_t(row)*288 + i] = from[288 + i];
    }
}

__global__ void set_mask_from_ids(const int32_t * ids, __half * mask, uint32_t stride,
        uint32_t width, uint32_t cells, uint32_t cap) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const size_t total = size_t(stride)*width;
    if (i < total) {
        const int32_t cell = ids[i];
        if (cell >= 0 && uint32_t(cell) < cells) mask[(i/stride)*cap + cell] = __float2half(0.0f);
    }
}

// Device twins of the CPU NVFP4 helpers in qsa-host-store.h. Keep in sync;
// test-qsa-nvfp4 compares CUDA and CPU bytes on edge-case inputs.
__device__ __forceinline__ uint8_t nvfp4_e4m3_encode_dev(float v) {
    if (isnan(v)) return 0x7f;
    const uint8_t sign = signbit(v) ? 0x80 : 0x00;
    const float ax = fabsf(v);
    if (!(ax > 0.0f)) return sign;
    if (ax >= 448.0f) return sign | 0x7e;
    auto round_even = [](float x) {
        const float lo = floorf(x);
        const float frac = x - lo;
        int r = (int) lo;
        if (frac > 0.5f || (frac == 0.5f && (r & 1))) ++r;
        return r;
    };
    int e = 0;
    const float f = frexpf(ax, &e);
    int exp_unb = e - 1;
    if (exp_unb < -6) {
        const int m = round_even(ax*512.0f);
        if (m >= 8) return sign | 0x08;
        return sign | (uint8_t) m;
    }
    int m = round_even((2.0f*f - 1.0f)*8.0f);
    if (m == 8) { m = 0; ++exp_unb; }
    if (exp_unb > 8) return sign | 0x7e;
    return sign | (uint8_t) ((exp_unb + 7) << 3 | m);
}

__device__ __forceinline__ float nvfp4_e4m3_decode_dev(uint8_t b) {
    const int e = (b >> 3) & 0xf;
    const int m = b & 0x7;
    float v;
    if (e == 15 && m == 7) {
        v = nanf("");
    } else if (e == 0) {
        v = ldexpf((float) m, -9);
    } else {
        v = ldexpf((float) (8 + m), e - 10);
    }
    return (b >> 7) ? -v : v;
}

__device__ __forceinline__ float nvfp4_load(const void * src, uint32_t kind, size_t byte_off) {
    if (kind == 0) return reinterpret_cast<const float *>(src)[byte_off/4];
    if (kind == 1) return __half2float(reinterpret_cast<const __half *>(src)[byte_off/2]);
    const uint16_t h = reinterpret_cast<const uint16_t *>(src)[byte_off/2];
    return __int_as_float((int) ((uint32_t) h << 16));
}

// One block quantizes one 256-wide head row (256 threads).
__global__ void quantize_nvfp4_head_rows(const void * src, uint32_t kind, uint32_t rows,
        size_t src_stride, void * dst) {
    const uint32_t row = blockIdx.x/2;
    const uint32_t head = blockIdx.x % 2;
    if (row >= rows) return;
    const uint32_t t = threadIdx.x;
    const size_t elem_bytes = kind == 0 ? 4 : 2;
    const size_t base = size_t(row)*src_stride + size_t(head)*256*elem_bytes;
    __shared__ float vals[256];
    __shared__ uint8_t codes[256];
    __shared__ float scales[16];
    __shared__ uint8_t scale_bytes[16];
    vals[t] = nvfp4_load(src, kind, base + size_t(t)*elem_bytes);
    __syncthreads();
    if (t < 16) {
        float amax = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float v = vals[t*16 + j];
            amax = isnan(v) ? CUDART_INF_F : fmaxf(amax, fabsf(v));
        }
        float scaled = amax*(1.0f/6.0f);
        if (scaled < 0x1p-9f) scaled = 0x1p-9f;
        if (scaled > 448.0f) scaled = 448.0f;
        const uint8_t enc = nvfp4_e4m3_encode_dev(scaled);
        scale_bytes[t] = (amax < CUDART_INF_F) ? enc : 0x7f;
        scales[t] = nvfp4_e4m3_decode_dev(enc);
    }
    __syncthreads();
    const float v = vals[t];
    const float ax = fabsf(v);
    const float s = scales[t/16];
    uint32_t mag = 0;
    mag += (ax > 0.25f*s);
    mag += (ax >= 0.75f*s);
    mag += (ax > 1.25f*s);
    mag += (ax >= 1.75f*s);
    mag += (ax > 2.5f*s);
    mag += (ax >= 3.5f*s);
    mag += (ax > 5.0f*s);
    codes[t] = (uint8_t) (mag | (signbit(v) ? 8u : 0u));
    __syncthreads();
    auto * out = static_cast<uint8_t *>(dst) + size_t(row)*288 + size_t(head)*144;
    if ((t & 1) == 0) out[t/2] = (uint8_t) (codes[t] | (codes[t + 1] << 4));
    if (t < 16) out[128 + t] = scale_bytes[t];
}

__global__ void mark_selected_cells(const int32_t * ids, uint32_t * bitmap,
        uint32_t * invalid, size_t count, uint32_t cells) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int32_t cell = ids[i];
    if (cell < 0) return;
    if (uint32_t(cell) >= cells) {
        atomicOr(invalid, 1u);
        return;
    }
    atomicOr(bitmap + uint32_t(cell)/32, 1u << (uint32_t(cell)%32));
}

__global__ void popcount_words(const uint32_t * bitmap, uint32_t * counts, uint32_t words) {
    const uint32_t w = blockIdx.x*blockDim.x + threadIdx.x;
    if (w < words) counts[w] = (uint32_t) __popc(bitmap[w]);
}

// Single-threaded in-place prefix sum over word popcounts (words <= 16384
// for the validated cell counts; cost is microseconds next to the sync it
// replaces). prefix[w] becomes the compact index of word w's first cell, and
// prefix[words] stores the total selected cell count.
__global__ void scan_word_prefix(uint32_t * prefix, uint32_t words) {
    uint32_t running = 0;
    for (uint32_t w = 0; w < words; ++w) {
        const uint32_t c = prefix[w];
        prefix[w] = running;
        running += c;
    }
    prefix[words] = running;
}

// Parallel single-block exclusive prefix sum over `words` uint32s in `prefix[]`,
// writing the total selected count into `prefix[words]`. Launch <<<1, 256>>>.
__global__ void scan_word_prefix_parallel(uint32_t * prefix, uint32_t words) {
    __shared__ uint32_t smem[256];
    __shared__ uint32_t carry;
    const uint32_t t = threadIdx.x;
    if (t == 0) carry = 0;
    __syncthreads();
    for (uint32_t base = 0; base < words; base += 256u) {
        const uint32_t idx = base + t;
        smem[t] = (idx < words) ? prefix[idx] : 0u;
        __syncthreads();
        for (uint32_t off = 1u; off < 256u; off <<= 1) {
            const uint32_t add = (t >= off) ? smem[t - off] : 0u;
            __syncthreads();
            smem[t] += add;
            __syncthreads();
        }
        const uint32_t excl = (t > 0 ? smem[t - 1] : 0u) + carry;
        if (idx < words) prefix[idx] = excl;
        __syncthreads();
        if (t == 0) carry += smem[255];
        __syncthreads();
    }
    if (t == 0) prefix[words] = carry;
}

// Expand bitmap into sorted cell IDs without trapping if prefix[words] > cap
// (host checks invalid and count > tile_rows and throws the exact exception).
__global__ void expand_bitmap_bounded(
        const uint32_t * __restrict__ bitmap,
        const uint32_t * __restrict__ prefix,
        uint32_t * __restrict__ cells,
        uint32_t words,
        uint32_t cap) {
    const uint32_t w = blockIdx.x*blockDim.x + threadIdx.x;
    if (w >= words) return;
    if (prefix[words] > cap) return;
    uint32_t bits = bitmap[w];
    if (!bits) return;
    uint32_t pos = prefix[w];
    while (bits) {
        const uint32_t b = (uint32_t) __ffs((int) bits) - 1u;
        cells[pos++] = w*32u + b;
        bits &= bits - 1u;
    }
}

__global__ void set_mask_from_bitmap(const int32_t * ids, const uint32_t * bitmap,
        const uint32_t * prefix, uint16_t * mask, size_t stride, size_t width,
        uint32_t cells, uint32_t cap) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= stride*width) return;
    const int32_t cell = ids[i];
    if (cell < 0 || uint32_t(cell) >= cells) return;
    const uint32_t word = uint32_t(cell)/32;
    const uint32_t bit = uint32_t(cell)%32;
    const uint32_t below = bit ? ((1u << bit) - 1u) : 0u;
    const uint32_t local = prefix[word] + (uint32_t) __popc(bitmap[word] & below);
    mask[(i/stride)*cap + local] = 0;
}

// Expand a cell bitmap into the sorted union list using word prefixes.
__global__ void expand_bitmap(const uint32_t * bitmap, const uint32_t * prefix, uint32_t * cells, uint32_t words, uint32_t cap = 0) {
    const uint32_t w = blockIdx.x;
    if (w >= words) return;
    if (cap && prefix[words] > cap) {
        if (w == 0) __trap();
        return;
    }
    uint32_t bits = bitmap[w];
    uint32_t pos = prefix[w];
    while (bits) {
        const uint32_t b = (uint32_t) __ffs((int) bits) - 1;
        cells[pos++] = w*32 + b;
        bits &= bits - 1;
    }
}

// Copy fresh K/V scratch rows into their physical cells of a layer buffer.
__global__ void append_rows_kernel(const uint8_t * kk, const uint8_t * vv, const int64_t * cells,
        uint8_t * buf, uint32_t rows, uint32_t limit, const int64_t * v_cells = nullptr,
        uint32_t * valid_bits = nullptr) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    if (uint64_t(cells[row]) >= limit || (v_cells && cells[row] != v_cells[row])) {
        __trap();
        return;
    }
    const uint32_t cell = uint32_t(cells[row]);
    if (threadIdx.x == 0 && valid_bits) {
        atomicOr(valid_bits + cell/32, 1u << (cell % 32));
    }
    uint8_t * dst = buf + size_t(cell)*576;
    const auto * krow = kk + size_t(row)*288;
    const auto * vrow = vv + size_t(row)*288;
    for (uint32_t i = threadIdx.x; i < 288; i += blockDim.x) {
        dst[i] = krow[i];
        dst[288 + i] = vrow[i];
    }
}

// Per-query local indices into the union + mask values, from the bitmap.
__global__ void remap_layer_rows(const int32_t * ids, const uint32_t * bitmap, const uint32_t * prefix,
        int32_t * kv_rows, uint16_t * mask, size_t stride, size_t width, uint32_t cells, uint32_t sel_len) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= stride*width) return;
    const int32_t cell = ids[i];
    const size_t out_idx = (i/stride)*sel_len + (i % stride);
    if (cell < 0 || uint32_t(cell) >= cells) {
        if (kv_rows) kv_rows[out_idx] = -1;
        if (mask) mask[out_idx] = 0xfc00;
        return;
    }
    const uint32_t word = uint32_t(cell)/32;
    const uint32_t bit = uint32_t(cell)%32;
    const uint32_t below = bit ? ((1u << bit) - 1u) : 0u;
    if (kv_rows) kv_rows[out_idx] = (int32_t) (prefix[word] + (uint32_t) __popc(bitmap[word] & below));
    if (mask) mask[out_idx] = 0;
}

#if QSA_HAS_CUDA_DRIVER_VMM
// One thread expands two adjacent E2M1 values. Both magnitudes and the E4M3 scale are exactly representable in FP16.
__global__ void unpack_direct_nvfp4(const uint8_t * packed, half2 * dst, uint32_t cap, uint32_t cells, const uint32_t * selected) {
    const uint32_t row = blockIdx.x;
    const uint32_t side = blockIdx.y;
    const uint32_t t = threadIdx.x;
    if (selected[(cells + 31)/32]) __trap();
    half2 out = __float2half2_rn(0.0f);
    if (row < cells && (selected[row/32] & (1u << (row%32)))) {
        const uint8_t * head = packed + size_t(row)*576 + side*288 + (t/128)*144;
        const uint32_t codes = head[t%128];
        const float scale = nvfp4_e4m3_decode_dev(head[128 + (t%128)/8]);
        // The table contains the high bytes of 0, 0.5, 1, 1.5, 2, 3, 4 and 6 in FP16.
        const uint32_t mag = __byte_perm(0x3e3c3800, 0x46444240, codes & 0x77);
        const half lo = __ushort_as_half(((mag & 255) << 8) | ((codes & 8) << 12));
        const half hi = __ushort_as_half((mag & 0xff00) | ((codes & 128) << 8));
        out = __hmul2(__halves2half2(lo, hi), __float2half2_rn(scale));
    }
    dst[(size_t(side)*cap + row)*256 + t] = out;
}
#endif

// One block dequantizes one stored cell side (K or V); 256 threads = 256 dims.
// cells == nullptr writes compact rows; otherwise rows land at physical cells.
__global__ void dequantize_nvfp4_cells(const uint8_t * packed, uint16_t * dst,
        uint32_t rows, uint32_t cap, const uint32_t * dst_cells,
        const uint32_t * src_cells = nullptr, uint32_t cell_limit = 0,
        const uint32_t * selected = nullptr,
        const uint32_t * compact_count = nullptr,
        const uint32_t * invalid_flag = nullptr) {
    const uint32_t row = blockIdx.x/2;
    const uint32_t side = blockIdx.x % 2; // 0 = K, 1 = V
    if (row >= rows) return;
    const uint32_t t = threadIdx.x;
    static constexpr float mag_val[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    if (invalid_flag && *invalid_flag) __trap();
    if (compact_count) {
        const uint32_t n_valid = *compact_count;
        if (n_valid > rows) __trap();
        if (row >= n_valid) {
            uint16_t * plane0 = dst + size_t(side)*cap*512 + size_t(row)*512;
            reinterpret_cast<half *>(plane0)[t] = __float2half(0.0f);
            reinterpret_cast<half *>(plane0)[256 + t] = __float2half(0.0f);
            return;
        }
    }
    const uint32_t dst_row = dst_cells ? dst_cells[row] : row;
    const uint32_t src_row = src_cells ? src_cells[row] : row;
    if (selected && selected[(cell_limit + 31)/32]) __trap();
    if ((cell_limit && src_row >= cell_limit) || (selected && !(selected[src_row/32] & (1u << (src_row%32))))) {
        // Stale union entry beyond the current tile count: never referenced
        // by kv_rows, but must not read out of bounds. Emit zeros.
        uint16_t * plane0 = dst + size_t(side)*cap*512 + size_t(dst_row)*512;
        reinterpret_cast<half *>(plane0)[t] = __float2half(0.0f);
        reinterpret_cast<half *>(plane0)[256 + t] = __float2half(0.0f);
        return;
    }
    const uint8_t * src = packed + size_t(src_row)*576 + size_t(side)*288;
    uint16_t * plane = dst + size_t(side)*cap*512 + size_t(dst_row)*512;
    for (uint32_t head = 0; head < 2; ++head) {
        const uint8_t * hsrc = src + size_t(head)*144;
        const float s = nvfp4_e4m3_decode_dev(hsrc[128 + t/16]);
        const uint8_t byte = hsrc[t/2];
        const uint8_t code = (t & 1) ? (uint8_t) (byte >> 4) : (uint8_t) (byte & 0xf);
        float v = mag_val[code & 0x7]*s;
        if (code >> 3) v = -v;
        reinterpret_cast<__half *>(plane)[size_t(head)*256 + t] = __float2half_rn(v);
    }
}

} // namespace

selection plan(const int32_t * ids, size_t count, uint32_t cells, uint32_t tile_rows) {
    if (count && !ids) throw std::invalid_argument("missing QSA selection");
    if (!tile_rows || tile_rows > INT32_MAX || count > 32u*2304u) {
        throw std::invalid_argument("QSA selection exceeds the configured tile");
    }
    selection out;
    out.cells.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] < 0) continue;
        if (uint32_t(ids[i]) >= cells) throw std::out_of_range("QSA selected cell");
        out.cells.push_back(ids[i]);
    }
    std::sort(out.cells.begin(), out.cells.end());
    out.cells.erase(std::unique(out.cells.begin(), out.cells.end()), out.cells.end());
    if (out.cells.size() > tile_rows) throw std::invalid_argument("QSA selection exceeds the configured tile");
    out.local.resize(count, -1);
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] >= 0) {
            out.local[i] = std::lower_bound(out.cells.begin(), out.cells.end(), uint32_t(ids[i])) - out.cells.begin();
        }
    }
    return out;
}

struct store::impl {
    static constexpr size_t absent = SIZE_MAX;

    struct block {
        size_t slot = absent;
        uint64_t generation = 0;
        size_t history_slot = absent;
        bool history_dirty = false;
        bool disk_valid = false;
    };
    static constexpr uint32_t nil = UINT32_MAX; // no slot (intrusive list links)

    enum hot_slot_state : uint8_t {
        HOT_FREE = 0,
        HOT_LRU = 1,
        HOT_LEASED = 2,
    };
    struct slot {
        size_t block_id = absent;
        uint64_t generation = 0;
        uint64_t dirty_rows = 0;
        uint32_t prev = nil;
        uint32_t next = nil;
        bool leased = false;
        uint8_t state = HOT_FREE;
    };

    struct history_slot {
        size_t block_id = absent;
        // Intrusive links between RAM-slot indices: LRU order while the slot
        // holds a block, free-list order while it is empty. They live in the
        // same 16-byte record the plan charges per slot, so the free list and
        // the LRU cost no RAM beyond the budget.
        uint32_t prev = nil;
        uint32_t next = nil;
    };

    struct disk_read {
        size_t block_id;
        unsigned char * dst;
        std::mutex mutex;
        std::condition_variable complete;
        bool done = false;
        int64_t result = -1;
        int error = 0;
    };

    struct trace_event {
        uint8_t kind;
        uint8_t reserved[3];
        uint32_t layer;
        uint32_t count;
        uint32_t p0;
        uint32_t p1;
    };

    static_assert(sizeof(block) == size_t(geometry::block_record_bytes), "geometry::block_record_bytes");
    static_assert(sizeof(slot) == size_t(geometry::hot_slot_record_bytes), "geometry::hot_slot_record_bytes");
    static_assert(sizeof(history_slot) == size_t(geometry::history_slot_record_bytes), "geometry::history_slot_record_bytes");
    static_assert(sizeof(uint8_t) + sizeof(uint64_t) == size_t(geometry::cell_record_bytes), "geometry::cell_record_bytes");
    static_assert(size_t(geometry::nvfp4_row_bytes) == nvfp4_row_bytes &&
            size_t(geometry::nvfp4_row_payload_bytes) == nvfp4_row_payload_bytes &&
            size_t(geometry::nvfp4_row_scale_bytes) == nvfp4_row_scale_bytes, "geometry NVFP4 row layout");

    config cfg;
    geometry::store_plan geom;
    uint32_t max_write_rows = 0;
    size_t blocks_per_layer;
    size_t block_bytes;
    size_t stage_bytes;
    size_t disk_stride = 0;       // interleaved block, page-rounded: reconstruction staging (and RAM/NVMe stride when not split)
    size_t ram_stride = 0;        // RAM history slot stride: disk_stride, or the payload plane stride when split
    size_t payload_stride = 0;    // NVMe extent per block: disk_stride, or the payload plane stride when split
    size_t payload_block_bytes = 0; // unpadded payload per block when split (8,192 B)
    size_t scale_block_bytes = 0;   // unpadded scales per block when split (1,024 B)
    size_t ptr_bytes;
    size_t device_ptr_bytes;
    size_t selector_bytes;
    // Last select_union_cuda result, reused by build_compact_mask_cuda for the
    // same tile (mask node depends on the kv node in the graph). Key includes
    // the ids device pointer; mutations invalidate. Single owner thread only.
    const int32_t * sel_cache_ids = nullptr;
    size_t sel_cache_count = 0;
    uint32_t sel_cache_cells = 0;
    bool sel_cache_valid = false;
    std::vector<uint32_t> sel_cache_selected;
    std::vector<int32_t> sel_cache_host_ids;
    int device;
    std::vector<block> directory;
    std::vector<slot> slots;
    // O(1) hot-slot index: free list, unleased LRU (MRU at head, LRU at tail),
    // and leased list (MRU at head). Links live in the 40 B slot record.
    uint32_t hot_free_head = nil;
    uint32_t hot_lru_head = nil;
    uint32_t hot_lru_tail = nil;
    uint32_t hot_leased_head = nil;
    uint32_t hot_leased_tail = nil;
    void hot_free_push(uint32_t s) {
        slots[s].prev = nil;
        slots[s].next = hot_free_head;
        slots[s].state = HOT_FREE;
        hot_free_head = s;
    }
    uint32_t hot_free_pop() {
        const uint32_t s = hot_free_head;
        if (s != nil) {
            hot_free_head = slots[s].next;
            slots[s].next = nil;
        }
        return s;
    }
    void hot_lru_unlink(uint32_t s) {
        auto & e = slots[s];
        if (e.prev != nil) slots[e.prev].next = e.next; else hot_lru_head = e.next;
        if (e.next != nil) slots[e.next].prev = e.prev; else hot_lru_tail = e.prev;
        e.prev = e.next = nil;
    }
    void hot_lru_push_front(uint32_t s) {
        auto & e = slots[s];
        e.prev = nil;
        e.next = hot_lru_head;
        if (hot_lru_head != nil) slots[hot_lru_head].prev = s; else hot_lru_tail = s;
        hot_lru_head = s;
    }
    void hot_leased_unlink(uint32_t s) {
        auto & e = slots[s];
        if (e.prev != nil) slots[e.prev].next = e.next; else hot_leased_head = e.next;
        if (e.next != nil) slots[e.next].prev = e.prev; else hot_leased_tail = e.prev;
        e.prev = e.next = nil;
    }
    void hot_leased_push_front(uint32_t s) {
        auto & e = slots[s];
        e.prev = nil;
        e.next = hot_leased_head;
        if (hot_leased_head != nil) slots[hot_leased_head].prev = s; else hot_leased_tail = s;
        hot_leased_head = s;
    }
    void hot_init(size_t n) {
        slots.assign(n, {});
        hot_free_head = hot_lru_head = hot_lru_tail = hot_leased_head = hot_leased_tail = nil;
        for (size_t s = n; s-- > 0;) hot_free_push(uint32_t(s));
    }
    void hot_lease(size_t s) {
        auto & e = slots[s];
        if (e.state == HOT_LEASED) return;
        if (e.state == HOT_LRU) hot_lru_unlink(uint32_t(s));
        e.leased = true;
        e.state = HOT_LEASED;
        hot_leased_push_front(uint32_t(s));
    }
    void hot_touch(size_t s) {
        const uint32_t s32 = uint32_t(s);
        auto & e = slots[s];
        if (e.state == HOT_LEASED) {
            if (hot_leased_head != s32) {
                hot_leased_unlink(s32);
                hot_leased_push_front(s32);
            }
        } else if (e.state == HOT_LRU) {
            if (hot_lru_head != s32) {
                hot_lru_unlink(s32);
                hot_lru_push_front(s32);
            }
        }
    }
    void hot_unlease(size_t s) {
        const uint32_t s32 = uint32_t(s);
        auto & e = slots[s];
        if (e.state == HOT_LEASED) {
            hot_leased_unlink(s32);
            e.leased = false;
            e.state = HOT_LRU;
            hot_lru_push_front(s32);
        } else if (e.state == HOT_LRU) {
            hot_touch(s);
        }
    }
    void hot_unlease_all() {
        if (hot_leased_head == nil) return;
        for (uint32_t cur = hot_leased_head; cur != nil; cur = slots[cur].next) {
            slots[cur].leased = false;
            slots[cur].state = HOT_LRU;
        }
        slots[hot_leased_tail].next = hot_lru_head;
        if (hot_lru_head != nil) slots[hot_lru_head].prev = hot_leased_tail;
        else hot_lru_tail = hot_leased_tail;
        hot_lru_head = hot_leased_head;
        hot_leased_head = hot_leased_tail = nil;
    }
    void hot_free(size_t s) {
        const uint32_t s32 = uint32_t(s);
        auto & e = slots[s];
        if (e.state == HOT_LRU) hot_lru_unlink(s32);
        else if (e.state == HOT_LEASED) hot_leased_unlink(s32);
        e = {};
        hot_free_push(s32);
    }
    std::vector<uint8_t> cell_state;
    std::vector<uint64_t> cell_hash;
    std::vector<unsigned char> history;
    anon_mmap history_mmap;
    std::vector<history_slot> history_slots;
    // RAM history slot lists (indices into history_slots): free slots, and
    // occupied slots from most (lru_head) to least (lru_tail) recently used.
    uint32_t free_head = nil;
    uint32_t lru_head = nil;
    uint32_t lru_tail = nil;
    void lru_unlink(uint32_t s) {
        auto & e = history_slots[s];
        if (e.prev != nil) history_slots[e.prev].next = e.next; else lru_head = e.next;
        if (e.next != nil) history_slots[e.next].prev = e.prev; else lru_tail = e.prev;
        e.prev = e.next = nil;
    }
    void lru_push_front(uint32_t s) {
        auto & e = history_slots[s];
        e.prev = nil;
        e.next = lru_head;
        if (lru_head != nil) history_slots[lru_head].prev = s; else lru_tail = s;
        lru_head = s;
    }
    void lru_touch(uint32_t s) { // O(1) replacement for the old last_use epoch
        if (lru_head == s) return;
        lru_unlink(s);
        lru_push_front(s);
    }
    void free_push(uint32_t s) { // s must already be out of the LRU list
        history_slots[s].prev = nil;
        history_slots[s].next = free_head;
        free_head = s;
    }
    uint32_t free_pop() {
        const uint32_t s = free_head;
        if (s != nil) {
            free_head = history_slots[s].next;
            history_slots[s].next = nil;
        }
        return s;
    }
    aligned_buffer history_ram;        // RAM slots; split: payload plane only (ram_stride = 8,192 B)
    aligned_buffer io_staging;         // interleaved reconstruction buffer (both layouts)
    aligned_buffer payload_staging;    // split: payload read target (io thread writes, owner joins after wait)
    std::vector<unsigned char> scale_plane; // split: resident E4M3 scales for every block, by block_id,
                                            // authoritative whether the payload is in RAM or on NVMe
    host_pin_guard history_ram_pin;
    host_pin_guard scale_plane_pin;
    host_pin_guard history_host_pin;
    bool can_map_host = false;
    size_t last_read_block = absent;
    file_descriptor nvme_fd;
#ifdef _WIN32
    win_file_handle nvme_handle;
#endif
    std::mutex io_mutex;
    std::condition_variable io_ready;
    std::deque<disk_read *> io_queue;
    std::thread io_thread;
    bool io_stopping = false;
    pinned_buffer history_pin, stage, ptrs[2], writeback, q4_cells[2];
    device_buffer hot, packed[2], device_stage, device_ptrs[2], device_write, direct_valid;
    // Double-buffered GPU gather descriptor buffers (allocated when pin_budget allows).
    pinned_buffer gather_desc_host[2];
    device_buffer gather_desc_dev[2];
    size_t gather_desc_bytes = 0;
    // Dedicated device-side bitmap selector workspace and stream/events.
    cudaStream_t sel_stream = nullptr;
    cudaEvent_t sel_in_ready[2] = {nullptr, nullptr};
    cudaEvent_t sel_done[2] = {nullptr, nullptr};
    device_buffer sel_dev[2];
    pinned_buffer sel_host[2];
    size_t sel_dev_bytes = 0;
    uint32_t sel_host_cap = 0;
    bool sel_pending[2] = {false, false};
    int sel_next_buf = 0;
    bool double_buf = false;
    int active_tile_buf = 0;
    int next_tile_buf = 0;
    bool tile_pending[2] = {false, false};
    bool pack_pending[2] = {false, false};
    bool stage_pending = false;
    std::vector<split_admit_desc> gather_split_admits;
    std::vector<copy_block_desc> gather_copy_admits;
    std::vector<copy_run_item> gather_copy_runs;
    std::vector<split_row_desc> gather_split_cold;
    size_t direct_valid_words = 0;
    std::vector<uint32_t> direct_removed;
    direct_kv_storage hot_direct;
    uint32_t * direct_valid_layer(uint32_t layer) {
        return static_cast<uint32_t *>(direct_valid.p) + size_t(layer)*direct_valid_words;
    }
    const uint32_t * direct_valid_layer(uint32_t layer) const {
        return static_cast<const uint32_t *>(direct_valid.p) + size_t(layer)*direct_valid_words;
    }
    void direct_mark_removed(uint32_t layer, uint32_t cell) {
        direct_removed[size_t(layer)*direct_valid_words + cell/32] |= (1u << (cell % 32));
    }
    void direct_clear_removed(uint32_t layer, uint32_t cell) {
        direct_removed[size_t(layer)*direct_valid_words + cell/32] &= ~(1u << (cell % 32));
    }
    bool direct_test_removed(uint32_t layer, uint32_t cell) const {
        const size_t idx = size_t(layer)*direct_valid_words + cell/32;
        return idx < direct_removed.size() && ((direct_removed[idx] >> (cell % 32)) & 1u) != 0;
    }
    device_buffer layer_bufs[2];
    bool layer_bufs_ready = false;
    uint32_t layer_counter = 0;
    uint32_t layer_slot = 0;
    // GPU-resident prefill: one persistent buffer per store layer.
    std::vector<std::unique_ptr<device_buffer>> resident_bufs;
    std::vector<uint32_t> resident_upto; // leading cells authoritative on GPU
    std::vector<uint32_t> host_upto;     // leading cells known written to host
    bool resident_ready = false;
    bool resident_active = false;
    bool resident_flushing = false;
    uint32_t resident_layer = 0;
    uint32_t resident_first = 0;
    std::function<void()> resident_flush_hook;
    bool resident_dirty() const {
        if (!resident_active) return false;
        for (size_t i = 0; i < resident_upto.size(); ++i) {
            if (resident_upto[i] > host_upto[i]) return true;
        }
        return false;
    }
    unsigned char * active_layer_buf() {
        return resident_active ? static_cast<unsigned char *>((*resident_bufs[resident_layer]).p)
                               : static_cast<unsigned char *>(layer_bufs[layer_slot].p);
    }
    events sync;
    ggml_cuda_custom_dispatch append_dispatch{};
    ggml_cuda_custom_dispatch gather_dispatch{};
    ggml_cuda_custom_dispatch quantize_dispatch{};
    ggml_cuda_custom_dispatch layer_dispatch{};
    unsigned char * host = nullptr;
    unsigned char * host_uva = nullptr;
    bool history_allocated = false;
    stats metrics;
    FILE * trace_fp = nullptr;
    uint64_t epoch = 0;
    bool live = false;
    bool failed = false;

    explicit impl(const config & c) : cfg(c) {
        const bool use_nvme = c.nvme_path && *c.nvme_path;
        if (!c.layers || !c.cells || !c.block_rows || c.block_rows > 64 || !c.hot_blocks || c.tile_rows < c.block_rows ||
                c.tile_rows > INT32_MAX || (c.write_rows && c.write_rows > c.tile_rows) ||
                !c.row_bytes || c.row_bytes%4 || c.admit_rows > c.block_rows ||
                (use_nvme != (c.nvme_budget != 0)) || (use_nvme && c.uva)) {
            throw std::invalid_argument("invalid QSA host geometry");
        }
        if (c.split_planes && (!use_nvme || c.kv_format != KV_NVFP4 || c.row_bytes != nvfp4_row_bytes ||
                c.block_rows != 16 || c.direct || c.uva)) {
            throw std::invalid_argument("split NVFP4 planes require NVMe-backed NVFP4 rows of 576 B in 16-row blocks");
        }
        max_write_rows = c.write_rows ? c.write_rows : c.tile_rows;
        // Every size below comes from one geometry plan (qsa-host-geometry.h,
        // address math from the TI-Nspire addrmath port), which also audits
        // alignment, extents and the RAM budget map and fails with the exact
        // shortfall. Split planes: RAM slots and NVMe extents both hold only
        // the 8,192 B payload (2 pages instead of 3); the 1,024 B E4M3 scales
        // of every block stay resident in the scale plane, charged to the
        // same RAM budget.
        geometry::store_input gin;
        gin.layers = c.layers;
        gin.cells = c.cells;
        gin.block_rows = c.block_rows;
        gin.row_bytes = (geometry::i64) c.row_bytes;
        gin.hot_blocks = c.hot_blocks;
        gin.ram_budget = (geometry::i64) std::min<size_t>(c.history_budget, size_t(std::numeric_limits<int64_t>::max()));
        gin.nvme_budget = use_nvme ? (geometry::i64) c.nvme_budget : 0;
        gin.split = c.split_planes;
        geom = geometry::plan_store(gin);
        blocks_per_layer = size_t(geom.blocks_per_layer);
        const size_t blocks = size_t(geom.blocks);
        block_bytes = size_t(geom.block_bytes);
        disk_stride = size_t(geom.staging_stride);
        ram_stride = use_nvme ? size_t(geom.ram_stride) : block_bytes;
        payload_stride = use_nvme ? size_t(geom.disk_stride) : disk_stride;
        if (c.split_planes) {
            payload_block_bytes = size_t(geom.payload_block_bytes);
            scale_block_bytes = size_t(geom.scale_block_bytes);
            metrics.scale_plane_bytes = size_t(geom.scale_plane_bytes);
            metrics.disk_payload_stride = payload_stride;
        }
        metrics.ram_slot_stride = use_nvme ? ram_stride : 0;
        metrics.history_bytes = mul(block_bytes, blocks);
        metrics.host_metadata_bytes = size_t(geom.host_metadata_bytes);
        metrics.ram_history_bytes = size_t(geom.ram_history_bytes);
        if (use_nvme) metrics.nvme_capacity_bytes = c.nvme_budget;
        if (c.direct && (c.kv_format != KV_NVFP4 || c.row_bytes != 576 || c.hot_blocks != blocks ||
                c.block_rows != 16 || c.uva || use_nvme || (c.cells <= 32768 && c.tile_rows < c.cells))) {
            throw std::invalid_argument("invalid direct NVFP4 geometry");
        }
        const size_t rows_bytes = mul(c.row_bytes, c.tile_rows);
        const size_t write_bytes = mul(c.row_bytes, max_write_rows);
        const size_t words = (size_t(c.cells) + 31)/32;
        const size_t bitmap_work_bytes = mul(add(add(mul(words, 2), 2), c.tile_rows), sizeof(uint32_t));
        device_ptr_bytes = std::max(mul(c.tile_rows, sizeof(void *)), bitmap_work_bytes);
        selector_bytes = std::max(device_ptr_bytes, mul(c.selector_ids, sizeof(int32_t)));
        ptr_bytes = selector_bytes;
        const size_t max_tile_stage_bytes = mul(size_t(c.tile_rows)/std::max<uint32_t>(1u, c.admit_rows) + 1, block_bytes);
        stage_bytes = c.uva ? rows_bytes : add(rows_bytes, std::min(mul(c.hot_blocks, block_bytes), max_tile_stage_bytes));
        metrics.gpu_hot_bytes = mul(c.hot_blocks, block_bytes);
        metrics.pinned_bytes = add(add(add(stage_bytes, ptr_bytes), mul(c.tile_rows, sizeof(uint32_t))),
                add(block_bytes, c.uva ? metrics.history_bytes : 0));
        if (!c.direct && metrics.pinned_bytes > c.pin_budget) throw std::invalid_argument("QSA host pin budget exceeded");
        metrics.gpu_work_bytes = add(add(add(rows_bytes, device_ptr_bytes), write_bytes), c.uva ? 0 : rows_bytes);
        cu(cudaGetDevice(&device));
    {
        int mapped = 0;
        if (cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device) == cudaSuccess) {
            can_map_host = (mapped != 0);
        } else {
            (void) cudaGetLastError();
        }
    }
        if (c.uva) {
        if (!can_map_host) throw std::runtime_error("QSA host UVA unavailable");
        }
        if (c.direct) {
            metrics.ram_history_bytes = metrics.host_metadata_bytes = metrics.pinned_bytes = 0;
            const uint32_t init_cells = c.direct_init_cells ? std::min(c.direct_init_cells, c.cells) : c.cells;
            hot_direct.init(device, c.layers, c.cells, init_cells, c.row_bytes);
            direct_valid_words = (c.cells + 31)/32;
            const size_t dv_bytes = mul(mul(c.layers, direct_valid_words), sizeof(uint32_t));
            direct_valid.allocate(dv_bytes);
            cu(cudaMemset(direct_valid.p, 0, dv_bytes));
            cu(cudaDeviceSynchronize());
            direct_removed.assign(mul(c.layers, direct_valid_words), 0);
            metrics.gpu_work_bytes = add(device_ptr_bytes, dv_bytes);
        device_ptrs[0].allocate(device_ptr_bytes);
            metrics.gpu_hot_bytes = hot_direct.mapped_bytes();
            metrics.gpu_hot_reserved_bytes = hot_direct.reserved_bytes();
            metrics.direct_mapped_cells = hot_direct.mapped_cells;
            metrics.direct_vmm = hot_direct.use_vmm;
            return;
        }
        sync.allocate();
        directory.resize(blocks);
    hot_init(c.hot_blocks);
        cell_state.resize(mul(c.cells, c.layers), 0);
        cell_hash.resize(mul(c.cells, c.layers), 0);
        if (use_nvme) {
            const size_t count = size_t(geom.ram_slots);
            history_slots.resize(count);
            // Free list 0 -> 1 -> ... -> count-1: slot 0 is handed out first, the
            // same first placement the old lowest-free-index scan produced.
            // (plan_store keeps count below the 32-bit link sentinel.)
            for (size_t s = count; s-- > 0;) free_push(uint32_t(s));
            history_ram.allocate(metrics.ram_history_bytes);
        history_ram_pin.register_range(history_ram.p, history_ram.size, "history_ram", can_map_host);
            io_staging.allocate(disk_stride);
            if (c.split_planes) {
                scale_plane.assign(metrics.scale_plane_bytes, 0);
            scale_plane_pin.register_range(scale_plane.data(), scale_plane.size(), "scale_plane", can_map_host);
                payload_staging.allocate(payload_stride);
            }
#ifdef _WIN32
            const size_t file_bytes = mul(blocks, payload_stride);
            std::string dir(c.nvme_path);
            if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir.push_back('\\');
            HANDLE created = INVALID_HANDLE_VALUE;
            DWORD create_error = 0;
            for (uint32_t attempt = 0; attempt < 100; ++attempt) {
                const std::string path = dir + "qsa-host-" + std::to_string(GetCurrentProcessId()) +
                        "-" + std::to_string(GetTickCount64()) + "-" + std::to_string(attempt);
                created = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS |
                        FILE_FLAG_DELETE_ON_CLOSE, nullptr);
                if (created != INVALID_HANDLE_VALUE) break;
                create_error = GetLastError();
                if (create_error != ERROR_FILE_EXISTS) break;
            }
            if (created == INVALID_HANDLE_VALUE) {
                throw std::runtime_error("QSA NVMe temporary file creation failed (Win32 error " +
                        std::to_string(create_error) + ")");
            }
            nvme_handle.reset(created);
            // Mark the file sparse before sizing it, so the full-length file
            // (every block addressable) only takes disk space for the extents
            // actually written, which is what the geometry plan budgets
            // (disk_required_bytes <= BEL_QSA_NVME_MIB), and FSCTL_SET_ZERO_DATA
            // in punch_disk_block really frees space. Without it NTFS allocates
            // the whole file at SetEndOfFile.
            {
                OVERLAPPED ov = {};
                DWORD returned = 0;
                FILE_SET_SPARSE_BUFFER sparse = {};
                sparse.SetSparse = TRUE;
                BOOL ok = DeviceIoControl(created, FSCTL_SET_SPARSE, &sparse, sizeof(sparse),
                        nullptr, 0, &returned, &ov);
                if (!ok && GetLastError() == ERROR_IO_PENDING) ok = GetOverlappedResult(created, &ov, &returned, TRUE);
                if (!ok) {
                    // e.g. FAT/exFAT: the whole file is allocated, so it must fit on the volume.
                    const DWORD sparse_error = GetLastError();
                    ULARGE_INTEGER free_bytes = {};
                    if (!GetDiskFreeSpaceExA(dir.c_str(), &free_bytes, nullptr, nullptr) ||
                            free_bytes.QuadPart < uint64_t(file_bytes)) {
                        throw std::runtime_error("QSA NVMe backing file cannot be sparse (Win32 error " +
                                std::to_string(sparse_error) + ") and its full size of " +
                                std::to_string(file_bytes) + " B does not fit the free space under BEL_QSA_NVME_PATH");
                    }
                    std::fprintf(stderr, "QSA NVMe: backing file is not sparse (Win32 error %lu); "
                            "%zu B will be allocated up front\n", (unsigned long) sparse_error, file_bytes);
                }
            }
            LARGE_INTEGER size_li;
            size_li.QuadPart = LONGLONG(file_bytes);
            if (!SetFilePointerEx(created, size_li, nullptr, FILE_BEGIN) || !SetEndOfFile(created)) {
                throw std::runtime_error("QSA NVMe file sizing failed (Win32 error " +
                        std::to_string(GetLastError()) + ")");
            }
#else
            const size_t file_bytes = mul(blocks, payload_stride);
            const size_t path_len = std::strlen(c.nvme_path);
            std::string pattern(c.nvme_path, path_len);
            if (!pattern.empty() && pattern.back() != '/') pattern.push_back('/');
            pattern += "qsa-host-XXXXXX";
            std::vector<char> path(pattern.begin(), pattern.end());
            path.push_back('\0');
            const int create_fd = mkstemp(path.data());
            if (create_fd < 0) throw std::runtime_error("QSA NVMe temporary file creation failed");
            close(create_fd);
#ifdef O_DIRECT
            const int direct_fd = open(path.data(), O_RDWR | O_DIRECT | O_CLOEXEC);
#else
            const int direct_fd = -1;
            errno = ENOTSUP;
#endif
            const int open_error = errno;
            unlink(path.data());
            if (direct_fd < 0) throw std::runtime_error(std::string("QSA NVMe O_DIRECT open failed: ") + std::strerror(open_error));
            if (ftruncate(direct_fd, file_bytes) != 0) {
                const int error = errno;
                close(direct_fd);
                throw std::runtime_error(std::string("QSA NVMe file sizing failed: ") + std::strerror(error));
            }
            nvme_fd.reset(direct_fd);
#endif
        }
        // DMA/UVA history backing: allocated lazily by ensure_history().
        stage.allocate(stage_bytes);
    ptrs[0].allocate(ptr_bytes);
    q4_cells[0].allocate(mul(c.tile_rows, sizeof(uint32_t)));
        writeback.allocate(block_bytes);
        hot.allocate(metrics.gpu_hot_bytes);
    packed[0].allocate(rows_bytes);
        device_write.allocate(write_bytes);
    device_ptrs[0].allocate(device_ptr_bytes);
        if (!c.uva) device_stage.allocate(rows_bytes);
    init_selector_and_double_buf(rows_bytes);
        if (const char * path = std::getenv("BEL_QSA_TRACE")) {
            if (*path) {
                trace_fp = std::fopen(path, "wb");
                if (!trace_fp) throw std::runtime_error(std::string("failed to open QSA trace: ") + path);
                const char magic[4] = {'Q', 'S', 'T', '1'};
                const uint32_t version = 1;
                if (std::fwrite(magic, sizeof(magic), 1, trace_fp) != 1 ||
                        std::fwrite(&version, sizeof(version), 1, trace_fp) != 1) {
                    throw std::runtime_error("failed to write QSA trace header");
                }
            }
        }
        if (use_nvme) io_thread = std::thread([this] { io_loop(); });
    }

void init_selector_and_double_buf(size_t rows_bytes) {
    cu(cudaStreamCreateWithFlags(&sel_stream, cudaStreamNonBlocking));
    for (int i = 0; i < 2; ++i) {
        cu(cudaEventCreateWithFlags(&sel_in_ready[i], cudaEventDisableTiming));
        cu(cudaEventCreateWithFlags(&sel_done[i], cudaEventDisableTiming));
    }
    sel_dev_bytes = device_ptr_bytes;
    sel_dev[0].allocate(sel_dev_bytes);
    sel_host_cap = std::min<uint32_t>(cfg.tile_rows, 16384u);
    const size_t sel_host_bytes = size_t(sel_host_cap + 2u)*sizeof(uint32_t);
    const size_t q4_bytes = mul(cfg.tile_rows, sizeof(uint32_t));
    const size_t desc_bytes = mul(size_t(cfg.tile_rows), sizeof(split_admit_desc));
    // Enable double-buffered tiles and dedicated selector pinned buffers when
    // pin_budget and VRAM permit; otherwise fall back cleanly to single-buffered.
    const size_t extra_pin_sel = add(sel_host_bytes, sel_host_bytes);
    const size_t extra_pin_db = add(add(ptr_bytes, q4_bytes), mul(desc_bytes, 2));
    const bool pin_ok_sel = add(metrics.pinned_bytes, extra_pin_sel) <= cfg.pin_budget;
    if (pin_ok_sel) {
        try {
            sel_host[0].allocate(sel_host_bytes);
            sel_host[1].allocate(sel_host_bytes);
        } catch (...) {
            sel_host[0].reset();
            sel_host[1].reset();
        }
    }
    if (pin_ok_sel && add(add(metrics.pinned_bytes, extra_pin_sel), extra_pin_db) <= cfg.pin_budget) {
        try {
            packed[1].allocate(rows_bytes);
            ptrs[1].allocate(ptr_bytes);
            q4_cells[1].allocate(q4_bytes);
            device_ptrs[1].allocate(device_ptr_bytes);
            sel_dev[1].allocate(sel_dev_bytes);
            gather_desc_host[0].allocate(desc_bytes);
            gather_desc_host[1].allocate(desc_bytes);
            gather_desc_dev[0].allocate(desc_bytes);
            gather_desc_dev[1].allocate(desc_bytes);
            gather_desc_bytes = desc_bytes;
            double_buf = true;
            metrics.gpu_work_bytes = add(metrics.gpu_work_bytes,
                    add(add(rows_bytes, device_ptr_bytes), add(sel_dev_bytes, mul(desc_bytes, 2))));
        } catch (...) {
            packed[1].reset();
            ptrs[1].reset();
            q4_cells[1].reset();
            device_ptrs[1].reset();
            sel_dev[1].reset();
            gather_desc_host[0].reset();
            gather_desc_host[1].reset();
            gather_desc_dev[0].reset();
            gather_desc_dev[1].reset();
            gather_desc_bytes = 0;
            double_buf = false;
        }
    }
}

    ~impl() {
        cudaSetDevice(device);
    for (int i = 0; i < 2; ++i) {
        if (tile_pending[i]) cudaEventSynchronize(sync.done[i]);
        if (sel_pending[i]) cudaEventSynchronize(sel_done[i]);
    }
        if (sync.stream) cudaStreamSynchronize(sync.stream);
    if (sel_stream) cudaStreamSynchronize(sel_stream);
    for (int i = 0; i < 2; ++i) {
        if (sel_done[i]) cudaEventDestroy(sel_done[i]);
        if (sel_in_ready[i]) cudaEventDestroy(sel_in_ready[i]);
    }
    if (sel_stream) cudaStreamDestroy(sel_stream);
        if (io_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lock(io_mutex);
                io_stopping = true;
            }
            io_ready.notify_one();
            io_thread.join();
        }
    history_ram_pin.unregister();
    scale_plane_pin.unregister();
    history_host_pin.unregister();
        if (trace_fp) std::fclose(trace_fp);
    }

    unsigned char * slot_ptr(size_t s) { return static_cast<unsigned char *>(hot.p) + s*block_bytes; }
    // Host history backing is allocated lazily at the first host-side
    // touch, so a GPU-authoritative resident prefill session carries no
    // duplicate host copy in RAM. NVMe mode allocates at construction.
    void ensure_history() {
        if (history_allocated) return;
        history_allocated = true;
        if (cfg.nvme_path && *cfg.nvme_path) return;
        if (cfg.uva) {
            history_pin.allocate(metrics.history_bytes, cudaHostAllocMapped);
            host = static_cast<unsigned char *>(history_pin.p);
            cu(cudaHostGetDevicePointer(reinterpret_cast<void **>(&host_uva), host, 0));
            std::memset(host, 0, metrics.history_bytes);
        } else {
            const char * lazy_env = std::getenv("BEL_QSA_LAZY_HISTORY");
            const bool use_lazy = !lazy_env || std::strcmp(lazy_env, "0") != 0;
#ifndef _WIN32
            if (use_lazy && metrics.history_bytes > 0) {
                history_mmap.allocate(metrics.history_bytes);
                host = history_mmap.p;
            } else
#endif
            {
                history.assign(metrics.history_bytes, 0);
                host = history.data();
            }
            if (metrics.history_bytes > 0 && metrics.history_bytes <= cfg.history_budget) {
                history_host_pin.register_range(host, metrics.history_bytes, "history", can_map_host);
            }
        }
        metrics.history_live = true;
    }
    unsigned char * host_ptr(size_t b) { ensure_history(); return host + b*block_bytes; }
    unsigned char * history_ptr(size_t s) { return history_ram.p + s*ram_stride; }
    bool split() const { return cfg.split_planes; }
    unsigned char * scale_ptr(size_t b) { return scale_plane.data() + b*scale_block_bytes; }
    // Interleaved row range [offset, offset+bytes) of a block, as rows. All
    // callers pass whole rows (block reads, row reads, dirty-row spans).
    void rows_of(size_t offset, size_t bytes, size_t & row0, size_t & rows) const {
        if (addrmath::aligned(geometry::i64(offset), geometry::i64(cfg.row_bytes)) != 1 ||
                addrmath::aligned(geometry::i64(bytes), geometry::i64(cfg.row_bytes)) != 1 ||
                addrmath::inrange(geometry::i64(offset + bytes), 0, geometry::i64(block_bytes)) != 1) {
            throw std::logic_error("QSA split-plane access is not whole rows of one block");
        }
        row0 = offset/cfg.row_bytes;
        rows = bytes/cfg.row_bytes;
    }
    // Split planes: interleaved rows <-> (payload slot, scale plane) of block b.
    void join_rows(size_t b, const unsigned char * payload_block, size_t offset, size_t bytes, void * dst) {
        size_t row0 = 0, rows = 0;
        rows_of(offset, bytes, row0, rows);
        join_nvfp4_block(payload_block + row0*nvfp4_row_payload_bytes, scale_ptr(b) + row0*nvfp4_row_scale_bytes,
                static_cast<unsigned char *>(dst), rows);
    }
    void split_rows(size_t b, unsigned char * payload_block, size_t offset, size_t bytes, const void * src) {
        size_t row0 = 0, rows = 0;
        rows_of(offset, bytes, row0, rows);
        split_nvfp4_block(static_cast<const unsigned char *>(src), payload_block + row0*nvfp4_row_payload_bytes,
                scale_ptr(b) + row0*nvfp4_row_scale_bytes, rows);
    }
#ifdef _WIN32
    // Positional I/O on the FILE_FLAG_OVERLAPPED|FILE_FLAG_NO_BUFFERING handle.
    // Buffers, byte counts and offsets are all 4 KiB-aligned by construction
    // (aligned_buffer staging, page-rounded strides), as NO_BUFFERING requires.
    bool win_read_at(void * dst, size_t bytes, uint64_t offset, DWORD & result_error) {
        size_t done = 0;
        result_error = 0;
        while (done < bytes) {
            const DWORD chunk = DWORD(std::min<size_t>(bytes - done, size_t(1) << 30));
            OVERLAPPED ov = {};
            ov.Offset = DWORD((offset + done) & 0xffffffffull);
            ov.OffsetHigh = DWORD(((offset + done) >> 32) & 0xffffffffull);
            DWORD got = 0;
            BOOL ok = ReadFile(nvme_handle.value, static_cast<unsigned char *>(dst) + done, chunk, &got, &ov);
            if (!ok && GetLastError() == ERROR_IO_PENDING) {
                ok = GetOverlappedResult(nvme_handle.value, &ov, &got, TRUE);
            }
            if (!ok) { result_error = GetLastError(); return false; }
            if (!got) { result_error = ERROR_HANDLE_EOF; return false; }
            done += got;
        }
        return true;
    }
    bool win_write_at(const void * src, size_t bytes, uint64_t offset, DWORD & result_error) {
        size_t done = 0;
        result_error = 0;
        while (done < bytes) {
            const DWORD chunk = DWORD(std::min<size_t>(bytes - done, size_t(1) << 30));
            OVERLAPPED ov = {};
            ov.Offset = DWORD((offset + done) & 0xffffffffull);
            ov.OffsetHigh = DWORD(((offset + done) >> 32) & 0xffffffffull);
            DWORD put = 0;
            BOOL ok = WriteFile(nvme_handle.value, static_cast<const unsigned char *>(src) + done, chunk, &put, &ov);
            if (!ok && GetLastError() == ERROR_IO_PENDING) {
                ok = GetOverlappedResult(nvme_handle.value, &ov, &put, TRUE);
            }
            if (!ok) { result_error = GetLastError(); return false; }
            if (!put) { result_error = ERROR_WRITE_FAULT; return false; }
            done += put;
        }
        return true;
    }
#endif
    size_t id(uint32_t layer, uint32_t cell) const {
        if (layer >= cfg.layers || cell >= cfg.cells) throw std::out_of_range("QSA host cell");
        return size_t(layer)*blocks_per_layer + cell/cfg.block_rows;
    }
    size_t offset(uint32_t cell) const { return (cell%cfg.block_rows)*cfg.row_bytes; }
    size_t cell_id(uint32_t layer, uint32_t cell) const { return size_t(layer)*cfg.cells + cell; }

    void io_loop() {
        while (true) {
            disk_read * request = nullptr;
            {
                std::unique_lock<std::mutex> lock(io_mutex);
                io_ready.wait(lock, [&] { return io_stopping || !io_queue.empty(); });
                if (io_stopping && io_queue.empty()) return;
                request = io_queue.front();
                io_queue.pop_front();
            }
            size_t done = 0;
            int error = 0;
#ifdef _WIN32
            {
                DWORD win_error = 0;
                if (win_read_at(request->dst, payload_stride,
                        uint64_t(request->block_id)*payload_stride, win_error)) {
                    done = payload_stride;
                } else {
                    error = EIO;
                    std::fprintf(stderr, "QSA NVMe Win32 read failed: error %lu\n",
                            (unsigned long) win_error);
                }
            }
#else
            while (done < payload_stride) {
                const off_t offset = off_t(request->block_id*payload_stride + done);
                const ssize_t result = pread(nvme_fd.value, request->dst + done, payload_stride - done, offset);
                if (result < 0 && errno == EINTR) continue;
                if (result <= 0) {
                    error = result < 0 ? errno : EIO;
                    break;
                }
                done += size_t(result);
            }
#endif
            {
                std::lock_guard<std::mutex> lock(request->mutex);
                request->result = int64_t(done);
                request->error = error;
                request->done = true;
            }
            request->complete.notify_one();
        }
    }

    void read_disk_block(size_t b, unsigned char * dst) {
        disk_read request{b, dst};
        const auto start = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(io_mutex);
            io_queue.push_back(&request);
        }
        io_ready.notify_one();
        {
            std::unique_lock<std::mutex> lock(request.mutex);
            request.complete.wait(lock, [&] { return request.done; });
        }
        metrics.nvme_read_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count();
        if (request.result != int64_t(payload_stride)) {
            throw std::runtime_error(std::string("QSA NVMe read failed: ") + std::strerror(request.error));
        }
        metrics.nvme_read_bytes += payload_stride;
        ++metrics.nvme_read_ops;
    }

    // Read one NVMe block into the interleaved staging layout the rest of the
    // store consumes. Split planes: payload comes from NVMe, scales come from
    // the resident scale plane for the same block_id; the recombined record
    // is byte-identical to the interleaved block that was written.
    void read_disk_block_interleaved(size_t b, unsigned char * dst) {
        if (!split()) {
            read_disk_block(b, dst);
            return;
        }
        read_disk_block(b, payload_staging.p);
        join_nvfp4_block(payload_staging.p, scale_ptr(b), dst, cfg.block_rows);
        if (disk_stride > block_bytes) std::memset(dst + block_bytes, 0, disk_stride - block_bytes);
    }

    // src is one RAM history slot (ram_stride bytes == payload_stride bytes).
    // Split planes: the slot already holds only the payload plane and the
    // block's scales already live in the scale plane, so the slot goes to its
    // NVMe extent as is, with no split pass and no bounce buffer.
    void write_disk_block(size_t b, const unsigned char * src) {
        const unsigned char * disk_src = src;
        const auto start = std::chrono::steady_clock::now();
#ifdef _WIN32
        DWORD win_error = 0;
        if (!win_write_at(disk_src, payload_stride, uint64_t(b)*payload_stride, win_error)) {
            throw std::runtime_error("QSA NVMe Win32 write failed (Win32 error " +
                    std::to_string(win_error) + ")");
        }
#else
        size_t done = 0;
        while (done < payload_stride) {
            const off_t offset = off_t(b*payload_stride + done);
            const ssize_t result = pwrite(nvme_fd.value, disk_src + done, payload_stride - done, offset);
            if (result < 0 && errno == EINTR) continue;
            if (result <= 0) throw std::runtime_error(std::string("QSA NVMe write failed: ") + std::strerror(errno));
            done += size_t(result);
        }
#endif
        metrics.nvme_write_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count();
        metrics.nvme_write_bytes += payload_stride;
        ++metrics.nvme_write_ops;
        if (last_read_block == b) last_read_block = absent;
    }

    void punch_disk_block(size_t b) {
#ifdef __linux__
        const off_t offset = off_t(b*payload_stride);
        if (fallocate(nvme_fd.value, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, offset, payload_stride) != 0) {
            throw std::runtime_error(std::string("QSA NVMe hole punch failed: ") + std::strerror(errno));
        }
        if (last_read_block == b) last_read_block = absent;
#elif defined(_WIN32)
        FILE_ZERO_DATA_INFORMATION info = {};
        info.FileOffset.QuadPart = LONGLONG(uint64_t(b)*payload_stride);
        info.BeyondFinalZero.QuadPart = LONGLONG(uint64_t(b + 1)*payload_stride);
        OVERLAPPED ov = {};
        DWORD returned = 0;
        BOOL ok = DeviceIoControl(nvme_handle.value, FSCTL_SET_ZERO_DATA, &info, sizeof(info),
                nullptr, 0, &returned, &ov);
        if (!ok && GetLastError() == ERROR_IO_PENDING) {
            ok = GetOverlappedResult(nvme_handle.value, &ov, &returned, TRUE);
        }
        if (!ok) {
            // Filesystems without zero-data support: zero the range explicitly.
            // Logical contents are identical; only space reclamation differs.
            aligned_buffer zeros;
            zeros.allocate(payload_stride);
            DWORD win_error = 0;
            if (!win_write_at(zeros.p, payload_stride, uint64_t(b)*payload_stride, win_error)) {
                throw std::runtime_error("QSA NVMe hole punch failed (Win32 error " +
                        std::to_string(win_error) + ")");
            }
        }
        if (last_read_block == b) last_read_block = absent;
#else
        GGML_UNUSED(b);
        throw std::runtime_error("QSA NVMe overflow requires Linux hole punching");
#endif
    }

    void evict_history_slot(size_t s) {
        auto & entry = history_slots[s];
        if (entry.block_id == absent) return;
        auto & block = directory[entry.block_id];
        if (block.history_dirty || !block.disk_valid) {
            if (!block.disk_valid && add(metrics.nvme_resident_bytes, payload_stride) > cfg.nvme_budget) {
                throw std::runtime_error("QSA NVMe overflow budget exhausted");
            }
            write_disk_block(entry.block_id, history_ptr(s));
            if (!block.disk_valid) metrics.nvme_resident_bytes += payload_stride;
            block.disk_valid = true;
            block.history_dirty = false;
        }
        block.history_slot = absent;
        entry.block_id = absent; // links are kept; the caller relinks the slot
    }

    size_t history_slot_for(size_t b) {
        auto & block = directory[b];
        if (block.history_slot != absent) {
            auto & entry = history_slots[block.history_slot];
            if (entry.block_id == b) {
                lru_touch(uint32_t(block.history_slot));
                ++metrics.ram_history_hits;
                return block.history_slot;
            }
            block.history_slot = absent;
        }
        ++metrics.ram_history_misses;
        const bool from_disk = block.disk_valid;
        // The slot image to restore (ram_stride bytes): the interleaved block,
        // or with split planes just its payload plane. Scales never left RAM.
        const unsigned char * restore = nullptr;
        if (from_disk) {
            if (split()) {
                if (last_read_block == b) {
                    // io_staging already holds the joined block; take its payload back out
                    // (the scales written alongside are the scale plane's own bytes).
                    unsigned char scales_unused[geometry::nvfp4_scale_block_bytes];
                    split_nvfp4_block(io_staging.p, payload_staging.p, scales_unused, cfg.block_rows);
                } else {
                    read_disk_block(b, payload_staging.p);
                }
                restore = payload_staging.p;
            } else {
                if (last_read_block != b) {
                    read_disk_block_interleaved(b, io_staging.p);
                    last_read_block = b;
                }
                restore = io_staging.p;
            }
            punch_disk_block(b);
            block.disk_valid = false;
            metrics.nvme_resident_bytes -= payload_stride;
        }
        // O(1) victim: a free slot if there is one, otherwise the least
        // recently used slot (tail of the LRU list). Same policy as the old
        // lowest-free-index / smallest-epoch scans, without scanning every
        // RAM slot on each miss once RAM is full.
        uint32_t s32 = free_pop();
        if (s32 == nil) {
            s32 = lru_tail;
            if (s32 == nil) throw std::logic_error("QSA RAM history has no evictable block");
            evict_history_slot(s32); // may throw (NVMe budget): lists still intact
            lru_unlink(s32);
        }
        const size_t victim = s32;
        auto & entry = history_slots[victim];
        entry.block_id = b;
        lru_push_front(s32);
        block.history_slot = victim;
        if (restore) {
            std::memcpy(history_ptr(victim), restore, ram_stride);
        } else {
            // A block that was never written reads as zeros, scales included.
            std::memset(history_ptr(victim), 0, ram_stride);
            if (split()) std::memset(scale_ptr(b), 0, scale_block_bytes);
        }
        return victim;
    }

    void read_history(size_t b, size_t offset, void * dst, size_t bytes) {
        if (cfg.nvme_path && *cfg.nvme_path) {
            auto & block = directory[b];
            if (block.history_slot != absent && history_slots[block.history_slot].block_id == b) {
                lru_touch(uint32_t(block.history_slot));
                ++metrics.ram_history_hits;
                if (split()) {
                    join_rows(b, history_ptr(block.history_slot), offset, bytes, dst);
                } else {
                    std::memcpy(dst, history_ptr(block.history_slot) + offset, bytes);
                }
            } else if (block.disk_valid) {
                ++metrics.ram_history_misses;
                if (last_read_block != b) {
                    read_disk_block_interleaved(b, io_staging.p);
                    last_read_block = b;
                }
                std::memcpy(dst, io_staging.p + offset, bytes);
            } else {
                ++metrics.ram_history_misses;
                std::memset(dst, 0, bytes);
            }
        } else {
            std::memcpy(dst, host_ptr(b) + offset, bytes);
        }
    }

    void write_history(size_t b, size_t offset, const void * src, size_t bytes) {
        if (cfg.nvme_path && *cfg.nvme_path) {
            const size_t s = history_slot_for(b);
            auto & block = directory[b];
            if (block.disk_valid) {
                punch_disk_block(b);
                block.disk_valid = false;
                metrics.nvme_resident_bytes -= payload_stride;
            }
            if (split()) {
                split_rows(b, history_ptr(s), offset, bytes, src);
            } else {
                std::memcpy(history_ptr(s) + offset, src, bytes);
            }
            block.history_dirty = true;
        } else {
            std::memcpy(host_ptr(b) + offset, src, bytes);
        }
    }

    void record(uint8_t kind, uint32_t layer, const uint32_t * cells, size_t count, uint32_t p0 = 0, uint32_t p1 = 0) {
        if (!trace_fp) return;
        const trace_event event{kind, {}, layer, (uint32_t) count, p0, p1};
        std::fwrite(&event, sizeof(event), 1, trace_fp);
        if (count) std::fwrite(cells, sizeof(uint32_t), count, trace_fp);
    }

    uint8_t * direct_layer(uint32_t layer) {
        if (!cfg.direct || layer >= cfg.layers) throw std::out_of_range("direct NVFP4 layer");
        return hot_direct.layer_ptr(layer);
    }

    void prepare() {
        if (cfg.direct) throw std::logic_error("host paging is unavailable for direct NVFP4");
        cu(cudaSetDevice(device));
        if (failed) throw std::runtime_error("QSA host store failed");
        if (live) throw std::logic_error("QSA host tile still leased");
        if (!resident_flushing && resident_flush_hook && resident_dirty()) resident_flush_hook();
        for (int i = 0; i < 2; ++i) {
            if (tile_pending[i]) {
                const auto start = std::chrono::steady_clock::now();
                cu(cudaEventSynchronize(sync.done[i]));
                const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
                metrics.lease_wait_ns += elapsed;
                metrics.sync_wait_ns += elapsed;
                tile_pending[i] = false;
            }
            if (pack_pending[i]) {
                cu(cudaEventSynchronize(sync.pack_done[i]));
                pack_pending[i] = false;
            }
        }
        if (stage_pending) {
            cu(cudaEventSynchronize(sync.stage_done));
            stage_pending = false;
        }
        hot_unlease_all();
    }

    void prepare_gather(int bi) {
        if (cfg.direct) throw std::logic_error("host paging is unavailable for direct NVFP4");
        cu(cudaSetDevice(device));
        if (failed) throw std::runtime_error("QSA host store failed");
        if (live) throw std::logic_error("QSA host tile still leased");
        if (!resident_flushing && resident_flush_hook && resident_dirty()) resident_flush_hook();
        if (tile_pending[bi]) {
            const auto start = std::chrono::steady_clock::now();
            cu(cudaEventSynchronize(sync.done[bi]));
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
            metrics.lease_wait_ns += elapsed;
            metrics.sync_wait_ns += elapsed;
            tile_pending[bi] = false;
        }
        if (pack_pending[bi]) {
            cu(cudaEventSynchronize(sync.pack_done[bi]));
            pack_pending[bi] = false;
        }
        hot_unlease_all();
    }

    void sync_stream(cudaStream_t stream) {
        const auto start = std::chrono::steady_clock::now();
        cu(cudaStreamSynchronize(stream));
        metrics.sync_wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    }

    void flush_slot(size_t s) {
        auto & entry = slots[s];
        if (!entry.dirty_rows) return;
        size_t bytes = 0;
        for (uint32_t row = 0; row < cfg.block_rows;) {
            if (!(entry.dirty_rows & (1ull << row))) {
                ++row;
                continue;
            }
            const uint32_t first = row;
            while (row < cfg.block_rows && (entry.dirty_rows & (1ull << row))) ++row;
            const size_t offset = size_t(first)*cfg.row_bytes;
            const size_t span = size_t(row - first)*cfg.row_bytes;
            cu(cudaMemcpyAsync(static_cast<unsigned char *>(writeback.p) + offset, slot_ptr(s) + offset,
                    span, cudaMemcpyDeviceToHost, sync.stream));
            bytes += span;
        }
        sync_stream(sync.stream);
        for (uint32_t row = 0; row < cfg.block_rows;) {
            if (!(entry.dirty_rows & (1ull << row))) {
                ++row;
                continue;
            }
            const uint32_t first = row;
            while (row < cfg.block_rows && (entry.dirty_rows & (1ull << row))) ++row;
            const size_t offset = size_t(first)*cfg.row_bytes;
            const size_t span = size_t(row - first)*cfg.row_bytes;
            write_history(entry.block_id, offset, static_cast<unsigned char *>(writeback.p) + offset, span);
        }
        entry.dirty_rows = 0;
        ++metrics.writebacks;
        metrics.d2h_bytes += bytes;
        metrics.d2h_writeback_bytes += bytes;
    }

    size_t hit(size_t b) const {
        const auto & info = directory[b];
        const size_t s = info.slot;
        if (s != absent && slots[s].block_id == b && slots[s].generation == info.generation) return s;
        return absent;
    }

    size_t admit(size_t b) {
        uint32_t s32 = hot_free_pop();
        bool from_lru = false;
        if (s32 == nil) {
            s32 = hot_lru_tail;
            if (s32 == nil) return absent;
            from_lru = true;
        }
        const size_t victim = s32;
        const bool dirty_victim = slots[victim].dirty_rows != 0;
        flush_slot(victim);
        auto & entry = slots[victim];
        if (from_lru) hot_lru_unlink(s32);
        if (entry.block_id != absent) {
            directory[entry.block_id].slot = absent;
            ++metrics.evictions;
            if (dirty_victim) ++metrics.dirty_evictions;
            else ++metrics.clean_evictions;
        }
        auto & block = directory[b];
        block.slot = victim;
        entry.block_id = b;
        entry.generation = block.generation;
        entry.dirty_rows = 0;
        entry.prev = nil;
        entry.next = nil;
        entry.leased = true;
        entry.state = HOT_LEASED;
        hot_leased_push_front(s32);
        return victim;
    }

    void release(cudaStream_t stream) noexcept {
        const auto status = cudaSetDevice(device);
        const int bi = active_tile_buf;
        if (status == cudaSuccess && cudaEventRecord(sync.done[bi], stream) == cudaSuccess) {
            tile_pending[bi] = true;
        } else {
            cudaDeviceSynchronize();
            failed = true;
        }
        live = false;
    }
};

store::store(const config & cfg) : pool(std::make_shared<impl>(cfg)) {
    pool->resident_flush_hook = [this] { flush_resident(); };
}
store::~store() = default;
store::tile::tile(std::shared_ptr<impl> p) : pool(std::move(p)) {}
store::tile::tile(tile && other) noexcept = default;
store::tile::~tile() {
    if (pool) pool->release(consuming ? consumer : pool->sync.stream);
}
const void * store::tile::data(cudaStream_t stream) {
    if (!pool || (consuming && stream != consumer)) throw std::logic_error("invalid QSA host tile consumer");
    cu(cudaSetDevice(pool->device));
    const int bi = pool->active_tile_buf;
    cu(cudaStreamWaitEvent(stream, pool->sync.ready[bi], 0));
    consumer = stream;
    consuming = true;
    return pool->packed[bi].p;
}

void store::tile::copy_to_host(void * dst, size_t bytes) {
    if (!pool || !dst || bytes > pool->cfg.tile_rows*pool->cfg.row_bytes) throw std::invalid_argument("invalid QSA host tile copy");
    auto * src = static_cast<const unsigned char *>(data(nullptr));
    const auto start = std::chrono::steady_clock::now();
    cu(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, nullptr));
    pool->sync_stream(nullptr);
    pool->metrics.d2h_bytes += bytes;
    pool->metrics.d2h_gather_bytes += bytes;
    pool->metrics.copy_to_host_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
}

void store::tile::copy_q4(void * dst, const uint32_t * cells, size_t rows,
        uint32_t active_cells, uint32_t cap, cudaStream_t stream) {
    if (!pool || !dst || !cells || !rows || rows > pool->cfg.tile_rows ||
            active_cells > pool->cfg.cells || cap < active_cells) {
        throw std::invalid_argument("invalid QSA host Q4 tile copy");
    }
    if (pool->cfg.row_bytes != 576) throw std::invalid_argument("QSA host Q4 tile copy requires 576-byte rows");
    auto * p = pool.get();
    for (size_t i = 0; i < rows; ++i) {
        if (cells[i] >= active_cells) throw std::invalid_argument("QSA host Q4 cell exceeds active context");
    }
    const auto * packed = static_cast<const unsigned char *>(data(stream));
    const int bi = p->active_tile_buf;
    const size_t map_bytes = rows*sizeof(uint32_t);
    std::memcpy(p->q4_cells[bi].p, cells, map_bytes);
    cu(cudaMemcpyAsync(p->device_ptrs[bi].p, p->q4_cells[bi].p, map_bytes, cudaMemcpyHostToDevice, stream));
    p->metrics.h2d_metadata_bytes += map_bytes;
    cu(cudaMemsetAsync(dst, 0, size_t(cap)*576, stream));
    scatter_q4_rows<<<rows, 128, 0, stream>>>(packed, static_cast<const uint32_t *>(p->device_ptrs[bi].p),
            static_cast<unsigned char *>(dst), rows, cap);
    cu(cudaGetLastError());
}

void store::tile::copy_q4_compact(void * dst, size_t rows, uint32_t cap, cudaStream_t stream) {
    if (!pool || !dst || !rows || rows > pool->cfg.tile_rows || rows > cap || pool->cfg.row_bytes != 576) {
        throw std::invalid_argument("invalid QSA compact Q4 tile copy");
    }
    auto * p = pool.get();
    const auto * packed = static_cast<const unsigned char *>(data(stream));
    cu(cudaMemsetAsync(dst, 0, size_t(cap)*576, stream));
    scatter_q4_compact_rows<<<rows, 128, 0, stream>>>(packed, static_cast<unsigned char *>(dst), rows, cap);
    cu(cudaGetLastError());
}

void store::tile::copy_nvfp4_f16_compact(void * dst, size_t rows, uint32_t cap, cudaStream_t stream) {
    if (!pool || !dst || !rows || rows > pool->cfg.tile_rows || rows > cap || pool->cfg.row_bytes != 576) {
        throw std::invalid_argument("invalid QSA compact NVFP4 tile copy");
    }
    const auto start = std::chrono::steady_clock::now();
    const auto * packed = static_cast<const uint8_t *>(data(stream));
    cu(cudaMemsetAsync(dst, 0, size_t(cap)*2048, stream));
    dequantize_nvfp4_cells<<<(uint32_t) rows*2, 256, 0, stream>>>(packed,
            static_cast<uint16_t *>(dst), (uint32_t) rows, cap, nullptr);
    cu(cudaGetLastError());
    pool->metrics.dequant_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count();
}

void store::tile::copy_nvfp4_f16_dense(void * dst, const uint32_t * cells, size_t rows,
        uint32_t active_cells, uint32_t cap, cudaStream_t stream) {
    if (!pool || !dst || !cells || !rows || rows > pool->cfg.tile_rows ||
            active_cells > pool->cfg.cells || cap < active_cells) {
        throw std::invalid_argument("invalid QSA NVFP4 dense tile copy");
    }
    if (pool->cfg.row_bytes != 576) throw std::invalid_argument("QSA NVFP4 dense tile copy requires 576-byte rows");
    auto * p = pool.get();
    for (size_t i = 0; i < rows; ++i) {
        if (cells[i] >= active_cells) throw std::invalid_argument("QSA host NVFP4 cell exceeds active context");
    }
    const auto * packed = static_cast<const uint8_t *>(data(stream));
    const int bi = p->active_tile_buf;
    const size_t map_bytes = rows*sizeof(uint32_t);
    if (map_bytes > p->device_ptr_bytes) throw std::invalid_argument("QSA NVFP4 cell map exceeds workspace");
    std::memcpy(p->q4_cells[bi].p, cells, map_bytes);
    cu(cudaMemcpyAsync(p->device_ptrs[bi].p, p->q4_cells[bi].p, map_bytes, cudaMemcpyHostToDevice, stream));
    p->metrics.h2d_metadata_bytes += map_bytes;
    cu(cudaMemsetAsync(dst, 0, size_t(cap)*2048, stream));
    dequantize_nvfp4_cells<<<(uint32_t) rows*2, 256, 0, stream>>>(packed,
            static_cast<uint16_t *>(dst), (uint32_t) rows, cap,
                                                                  static_cast<const uint32_t *>(p->device_ptrs[bi].p));
    cu(cudaGetLastError());
}

bool store::ensure_layer_buffers() {
    auto & p = *pool;
    if (p.cfg.direct) return false;
    // At large contexts the whole-layer buffers (2 x cells x row_bytes) can exceed
    // the free device memory next to the expert banks; the DMA staging path below
    // remains correct without them.
    if (const char * gate = std::getenv("BEL_QSA_NO_LAYER_BUFS")) {
        if (gate[0] == '1' && gate[1] == '\0') return false;
    }
    if (p.layer_bufs_ready || p.resident_ready) return true;
    if (p.cfg.gpu_resident) {
        const size_t bytes = mul(p.cfg.cells, p.cfg.row_bytes);
        try {
            p.resident_bufs.clear();
            for (uint32_t i = 0; i < p.cfg.layers; ++i) {
                p.resident_bufs.push_back(std::make_unique<device_buffer>());
                p.resident_bufs.back()->allocate(bytes);
            }
        } catch (...) {
            p.resident_bufs.clear();
            p.resident_active = false;
            goto fallback;
        }
        p.resident_upto.assign(p.cfg.layers, 0);
        if (p.host_upto.size() != p.cfg.layers) p.host_upto.assign(p.cfg.layers, 0);
        p.resident_active = true;
        p.resident_ready = true;
        p.metrics.gpu_resident_bytes = mul(size_t(p.cfg.layers), bytes);
        return true;
    }
fallback:
    const size_t bytes = mul(p.cfg.cells, p.cfg.row_bytes);
    try {
        p.layer_bufs[0].allocate(bytes);
        p.layer_bufs[1].allocate(bytes);
    } catch (...) {
        if (p.layer_bufs[0].p) { cudaFree(p.layer_bufs[0].p); p.layer_bufs[0].p = nullptr; }
        if (p.layer_bufs[1].p) { cudaFree(p.layer_bufs[1].p); p.layer_bufs[1].p = nullptr; }
        return false;
    }
    p.layer_bufs_ready = true;
    return true;
}

void store::flush_resident() {
    auto & p = *pool;
    if (!p.resident_active || p.resident_flushing) return;
    if (!p.resident_dirty()) {
        // No ownership transfer pending; still release the GPU buffers.
        // The device sync drains any queued kernels referencing them
        // (resident graphs carry custom ops, so no CUDA graph can hold
        // these pointers).
        cu(cudaDeviceSynchronize());
        p.resident_bufs.clear();
        p.resident_active = false;
        p.resident_ready = false;
        p.metrics.gpu_resident_bytes = 0;
        for (auto & u : p.resident_upto) u = 0;
        return;
    }
    p.resident_flushing = true;
    try {
        cu(cudaDeviceSynchronize());
        std::vector<uint32_t> cells;
        for (uint32_t layer = 0; layer < p.cfg.layers; ++layer) {
            uint32_t from = p.host_upto[layer];
            const uint32_t to = p.resident_upto[layer];
            auto * dev = static_cast<unsigned char *>((*p.resident_bufs[layer]).p);
            while (from < to) {
                const uint32_t n = std::min<uint32_t>(p.max_write_rows, to - from);
                cu(cudaMemcpyAsync(p.stage.p, dev + size_t(from)*p.cfg.row_bytes,
                        size_t(n)*p.cfg.row_bytes, cudaMemcpyDeviceToHost, p.sync.stream));
                cu(cudaStreamSynchronize(p.sync.stream));
                cells.resize(n);
                for (uint32_t i = 0; i < n; ++i) cells[i] = from + i;
                write_rows(layer, cells.data(), p.stage.p, n);
                p.metrics.d2h_bytes += size_t(n)*p.cfg.row_bytes;
                p.metrics.d2h_writeback_bytes += size_t(n)*p.cfg.row_bytes;
                from += n;
            }
            p.host_upto[layer] = to;
            p.resident_upto[layer] = 0;
        }
    } catch (...) {
        p.resident_flushing = false;
        p.failed = true;
        throw;
    }
    p.resident_flushing = false;
    // Ownership transferred to the host store: release the GPU buffers so
    // decode placement reclaims the VRAM. The next resident session
    // reallocates via ensure_layer_buffers() (graph-build gate).
    p.resident_bufs.clear();
    p.resident_active = false;
    p.resident_ready = false;
    p.metrics.gpu_resident_bytes = 0;
}

uint32_t store::load_layer(uint32_t layer, uint32_t first_cell, cudaStream_t consumer) {
    auto & p = *pool;
    (void) consumer;
    if (p.resident_active) {
        p.resident_flushing = true;
        p.prepare();
        p.resident_flushing = false;
        p.resident_layer = layer;
        p.resident_first = first_cell;
        if (first_cell > p.resident_upto[layer]) {
            auto * dev = static_cast<unsigned char *>((*p.resident_bufs[layer]).p);
            const uint32_t chunk_rows = (uint32_t) std::max<size_t>(p.cfg.block_rows,
                    (p.stage_bytes / p.cfg.row_bytes / p.cfg.block_rows) * p.cfg.block_rows);
            for (uint32_t base = p.resident_upto[layer]; base < first_cell; base += chunk_rows) {
                const uint32_t rows = std::min(chunk_rows, first_cell - base);
                for (uint32_t off = 0; off < rows; ) {
                    const uint32_t cell = base + off;
                    const uint32_t rows_in_block = std::min<uint32_t>(p.cfg.block_rows - cell % p.cfg.block_rows, rows - off);
                    p.read_history(p.id(layer, cell), p.offset(cell),
                            static_cast<unsigned char *>(p.stage.p) + size_t(off)*p.cfg.row_bytes,
                            size_t(rows_in_block)*p.cfg.row_bytes);
                    off += rows_in_block;
                }
                cu(cudaMemcpyAsync(dev + size_t(base)*p.cfg.row_bytes, p.stage.p,
                        size_t(rows)*p.cfg.row_bytes, cudaMemcpyHostToDevice, p.sync.stream));
                p.metrics.h2d_bytes += size_t(rows)*p.cfg.row_bytes;
                p.metrics.h2d_gather_row_bytes += size_t(rows)*p.cfg.row_bytes;
            }
            p.resident_upto[layer] = first_cell;
        }
        cu(cudaEventRecord(p.sync.ready[0], p.sync.stream));
        return layer;
    }
    if (!p.layer_bufs_ready) throw std::logic_error("QSA layer buffers not allocated");
    p.prepare();
    const uint32_t slot = p.layer_counter++ % 2;
    p.layer_slot = slot;
    if (first_cell) {
        auto * dev = static_cast<unsigned char *>(p.layer_bufs[slot].p);
        const uint32_t chunk_rows = (uint32_t) std::max<size_t>(p.cfg.block_rows,
                (p.stage_bytes / p.cfg.row_bytes / p.cfg.block_rows) * p.cfg.block_rows);
        for (uint32_t base = 0; base < first_cell; base += chunk_rows) {
            const uint32_t rows = std::min(chunk_rows, first_cell - base);
            for (uint32_t off = 0; off < rows; ) {
                const uint32_t cell = base + off;
                const uint32_t rows_in_block = std::min<uint32_t>(p.cfg.block_rows - cell % p.cfg.block_rows, rows - off);
                p.read_history(p.id(layer, cell), p.offset(cell),
                        static_cast<unsigned char *>(p.stage.p) + size_t(off)*p.cfg.row_bytes,
                        size_t(rows_in_block)*p.cfg.row_bytes);
                off += rows_in_block;
            }
            cu(cudaMemcpyAsync(dev + size_t(base)*p.cfg.row_bytes, p.stage.p,
                    size_t(rows)*p.cfg.row_bytes, cudaMemcpyHostToDevice, p.sync.stream));
            p.metrics.h2d_bytes += size_t(rows)*p.cfg.row_bytes;
            p.metrics.h2d_gather_row_bytes += size_t(rows)*p.cfg.row_bytes;
        }
    }
    cu(cudaEventRecord(p.sync.ready[0], p.sync.stream));
    return slot;
}

void store::append_layer_rows(const void * kk, const void * vv, const int64_t * cells,
        uint32_t rows, cudaStream_t stream) {
    auto & p = *pool;
    if (!(p.layer_bufs_ready || p.resident_active) || !kk || !vv || !cells || !rows) {
        throw std::invalid_argument("invalid QSA layer append");
    }
    const cudaStream_t s = stream ? stream : p.sync.stream;
    cu(cudaStreamWaitEvent(s, p.sync.ready[0], 0));
    append_rows_kernel<<<(rows), 256, 0, s>>>(
        static_cast<const uint8_t *>(kk), static_cast<const uint8_t *>(vv), cells,
        p.active_layer_buf(), rows, p.cfg.cells);
    cu(cudaGetLastError());
    if (!stream) cu(cudaStreamSynchronize(s));
    if (p.resident_active) {
        uint32_t & up = p.resident_upto[p.resident_layer];
        up = std::max(up, p.resident_first + rows);
    }
}

void store::dequant_layer_tiles(const int32_t * ids, size_t stride, size_t width,
        uint32_t cap, uint32_t sel_len, void * dst_f16, int32_t * kv_rows,
        uint16_t * mask, cudaStream_t stream) {
    layer_tiles_impl(ids, stride, width, cap, sel_len, dst_f16, kv_rows, mask, stream, 7);
}

void store::remap_layer_tiles(const int32_t * ids, size_t stride, size_t width,
        uint32_t sel_len, int32_t * kv_rows, uint16_t * mask, cudaStream_t stream) {
    layer_tiles_impl(ids, stride, width, 0, sel_len, nullptr, kv_rows, mask, stream, 6);
}

void store::mask_layer_tiles(const int32_t * ids, size_t stride, size_t width,
        uint32_t sel_len, uint16_t * mask, cudaStream_t stream) {
    layer_tiles_impl(ids, stride, width, 0, sel_len, nullptr, nullptr, mask, stream, 4);
}

void store::layer_tiles_impl(const int32_t * ids, size_t stride, size_t width,
        uint32_t cap, uint32_t sel_len, void * dst_f16, int32_t * kv_rows,
        uint16_t * mask, cudaStream_t stream, int mode) {
    auto & p = *pool;
    const cudaStream_t s = stream ? stream : p.sync.stream;
    if (!(p.layer_bufs_ready || p.resident_active) || !ids || !stride || !width) {
        throw std::invalid_argument("invalid QSA layer tiles");
    }
    const uint32_t words = (p.cfg.cells + 31)/32;
    const size_t bitmap_off = 0;
    const size_t invalid_off = size_t(words)*4;
    const size_t prefix_off = invalid_off + 4;
    const size_t union_off = prefix_off + size_t(words + 1)*4;
    if (union_off + size_t(p.cfg.tile_rows)*4 > p.device_ptr_bytes) {
        throw std::invalid_argument("QSA layer bitmap workspace exceeds buffers");
    }
    auto * base = static_cast<uint8_t *>(p.device_ptrs[0].p);
    auto * bitmap = reinterpret_cast<uint32_t *>(base + bitmap_off);
    auto * invalid = reinterpret_cast<uint32_t *>(base + invalid_off);
    auto * prefix = reinterpret_cast<uint32_t *>(base + prefix_off);
    auto * union_cells = reinterpret_cast<uint32_t *>(base + union_off);
    const size_t total = stride*width;
    cu(cudaMemsetAsync(bitmap, 0, (size_t(words)*4 + 4), s));
    mark_selected_cells<<<(unsigned int)((total + 255)/256), 256, 0, s>>>(ids, bitmap, invalid, total, p.cfg.cells);
    popcount_words<<<(words + 255)/256, 256, 0, s>>>(bitmap, prefix, words);
    scan_word_prefix_parallel<<<1, 256, 0, s>>>(prefix, words);
    if (mode & 1) {
        expand_bitmap<<<words, 1, 0, s>>>(bitmap, prefix, union_cells, words, cap);
        cu(cudaMemsetAsync(dst_f16, 0, size_t(cap)*2048, s));
        dequantize_nvfp4_cells<<<(cap*2), 256, 0, s>>>(
            p.active_layer_buf(),
            static_cast<uint16_t *>(dst_f16), cap, cap, nullptr, union_cells, p.cfg.cells);
    }
    if (mode & 6) {
        remap_layer_rows<<<(unsigned int)((total + 255)/256), 256, 0, s>>>(
            ids, bitmap, prefix, kv_rows, mask, stride, width, p.cfg.cells, sel_len);
    }
    cu(cudaGetLastError());
    if (!stream) cu(cudaStreamSynchronize(s));
}

void store::writeback_layer_rows(uint32_t layer, const int64_t * cells, uint32_t rows,
        cudaStream_t stream) {
    auto & p = *pool;
    if (!rows) return;
    if (p.resident_active) {
        // Rows stay on the GPU; flush_resident() copies them to the host at
        // the next host-side operation. Verify the sequential-append
        // contract the range tracking relies on; widen conservatively.
        bool sequential = layer == p.resident_layer && cells[0] == p.resident_first;
        uint32_t max_cell = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            sequential = sequential && cells[r] == cells[0] + int64_t(r);
            max_cell = std::max(max_cell, (uint32_t) cells[r] + 1);
        }
        if (!sequential) {
            if (cells[0] < int64_t(p.host_upto[layer])) p.host_upto[layer] = 0;
            p.resident_upto[layer] = std::max(p.resident_upto[layer], max_cell);
        }
        return;
    }
    if (!p.layer_bufs_ready || !cells) {
        throw std::invalid_argument("invalid QSA layer writeback");
    }
    cu(cudaEventRecord(p.sync.done[0], stream));
    p.tile_pending[0] = true;
    cu(cudaStreamWaitEvent(p.sync.stream, p.sync.done[0], 0));
    const auto * dev = static_cast<const unsigned char *>(p.layer_bufs[p.layer_slot].p);
    const size_t chunk_rows = std::max<size_t>(1, p.stage_bytes / p.cfg.row_bytes);
    std::vector<uint32_t> cell_ids;
    cell_ids.reserve(rows);
    for (uint32_t r = 0; r < rows; ++r) cell_ids.push_back((uint32_t) cells[r]);
    for (uint32_t base = 0; base < rows; base += (uint32_t) chunk_rows) {
        const uint32_t n = std::min<uint32_t>((uint32_t) chunk_rows, rows - base);
        bool contiguous = true;
        for (uint32_t r = 1; r < n; ++r) {
            if (cells[base + r] != cells[base] + r) { contiguous = false; break; }
        }
        if (contiguous) {
            cu(cudaMemcpyAsync(p.stage.p, dev + size_t(cells[base])*p.cfg.row_bytes,
                    size_t(n)*p.cfg.row_bytes, cudaMemcpyDeviceToHost, p.sync.stream));
            cu(cudaStreamSynchronize(p.sync.stream));
            write_rows(layer, cell_ids.data() + base, p.stage.p, n);
        } else {
            for (uint32_t r = 0; r < n; ++r) {
                cu(cudaMemcpyAsync(p.stage.p, dev + size_t(cells[base + r])*p.cfg.row_bytes,
                        p.cfg.row_bytes, cudaMemcpyDeviceToHost, p.sync.stream));
                cu(cudaStreamSynchronize(p.sync.stream));
                write_rows(layer, cell_ids.data() + base + r, p.stage.p, 1);
            }
        }
        p.metrics.d2h_bytes += size_t(n)*p.cfg.row_bytes;
        p.metrics.d2h_writeback_bytes += size_t(n)*p.cfg.row_bytes;
    }
    p.live = false;
    cu(cudaEventRecord(p.sync.ready[0], p.sync.stream));
}

void quantize_nvfp4_cuda(const void * src, uint32_t src_kind, uint32_t rows,
        size_t src_stride, void * dst, cudaStream_t stream) {
    if (!src || !dst || !rows || src_kind > 2) throw std::invalid_argument("invalid NVFP4 quantize arguments");
    quantize_nvfp4_head_rows<<<rows*2, 256, 0, stream>>>(src, src_kind, rows, src_stride, dst);
    cu(cudaGetLastError());
}

void store::seed(uint32_t layer, const void * rows, size_t bytes) {
    auto & p = *pool;
    p.sel_cache_valid = false;
    const size_t first = p.id(layer, 0);
    if (!rows || bytes != mul(p.cfg.cells, p.cfg.row_bytes)) throw std::invalid_argument("QSA host layer byte count");
    p.prepare();
    if (p.resident_active) { p.resident_upto[layer] = 0; p.host_upto[layer] = 0; }
    for (size_t b = first; b < first + p.blocks_per_layer; ++b) {
        const size_t s = p.hit(b);
        if (s != impl::absent) p.hot_free(s);
        p.directory[b].slot = impl::absent;
        ++p.directory[b].generation;
        if (p.cfg.nvme_path && *p.cfg.nvme_path) {
            auto & block = p.directory[b];
            if (block.history_slot != impl::absent && p.history_slots[block.history_slot].block_id == b) {
                const uint32_t s32 = uint32_t(block.history_slot);
                p.lru_unlink(s32);
                p.history_slots[s32].block_id = impl::absent;
                p.free_push(s32);
            }
            if (block.disk_valid) {
                p.punch_disk_block(b);
                p.metrics.nvme_resident_bytes -= p.payload_stride;
            }
            block.history_slot = impl::absent;
            block.history_dirty = false;
            block.disk_valid = false;
        }
    }
    const auto * data = static_cast<const unsigned char *>(rows);
    if (p.cfg.nvme_path && *p.cfg.nvme_path) {
        for (size_t b = first; b < first + p.blocks_per_layer; ++b) {
            const size_t s = p.history_slot_for(b); // fresh: slot (and split scales) zeroed
            const uint32_t first_cell = (b - first)*p.cfg.block_rows;
            const uint32_t count = std::min<uint32_t>(p.cfg.block_rows, p.cfg.cells - first_cell);
            if (p.split()) {
                p.split_rows(b, p.history_ptr(s), 0, size_t(count)*p.cfg.row_bytes,
                        data + size_t(first_cell)*p.cfg.row_bytes);
            } else {
                std::memcpy(p.history_ptr(s), data + size_t(first_cell)*p.cfg.row_bytes,
                        size_t(count)*p.cfg.row_bytes);
            }
            p.directory[b].history_dirty = true;
        }
    } else {
        std::memcpy(p.host_ptr(first), rows, bytes);
    }
    for (uint32_t cell = 0; cell < p.cfg.cells; ++cell) {
        p.cell_hash[p.cell_id(layer, cell)] = fingerprint(data + size_t(cell)*p.cfg.row_bytes, p.cfg.row_bytes);
    }
    std::fill(p.cell_state.begin() + size_t(layer)*p.cfg.cells,
            p.cell_state.begin() + size_t(layer + 1)*p.cfg.cells, 1);
}

void store::seq_rm(uint32_t layer, uint32_t p0, uint32_t p1) {
    auto & p = *pool;
    p.sel_cache_valid = false;
    if (layer >= p.cfg.layers || p0 > p1 || p1 > p.cfg.cells) throw std::out_of_range("QSA host cell");
    if (p0 == p1) return;
    if (p.cfg.direct) {
        const uint32_t end = std::min(p1, p.hot_direct.mapped_cells);
        if (p0 < end) {
            cu(cudaSetDevice(p.device));
            cu(cudaDeviceSynchronize());
            cu(cudaMemset(p.direct_layer(layer) + size_t(p0)*576, 0, size_t(end - p0)*576));
            const size_t w0 = p0/32;
            const size_t w1 = (end - 1)/32;
            const size_t nw = w1 - w0 + 1;
            std::vector<uint32_t> words(nw);
            cu(cudaMemcpy(words.data(), p.direct_valid_layer(layer) + w0, nw*sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (uint32_t cell = p0; cell < end; ++cell) {
                uint32_t & w = words[cell/32 - w0];
                const uint32_t mask = 1u << (cell % 32);
                if (w & mask) {
                    p.direct_mark_removed(layer, cell);
                    w &= ~mask;
                    ++p.metrics.ownership_invalidations;
                }
            }
            cu(cudaMemcpy(p.direct_valid_layer(layer) + w0, words.data(), nw*sizeof(uint32_t), cudaMemcpyHostToDevice));
            cu(cudaDeviceSynchronize());
        }
        return;
    }
    p.prepare(); // waits for the released consumer event, refuses a live tile
    if (p.resident_active) { p.resident_upto[layer] = 0; p.host_upto[layer] = 0; }
    p.record('R', layer, nullptr, 0, p0, p1);
    const size_t first = p.id(layer, p0);
    const size_t last  = p.id(layer, p1 - 1);
    for (size_t b = first; b <= last; ++b) {
        const size_t s = p.hit(b);
        if (s != impl::absent) {
            p.flush_slot(s); // exact bytes back to history before invalidation
            p.hot_free(s);
            ++p.metrics.evictions;
            ++p.metrics.ownership_invalidations;
        }
        p.directory[b].slot = impl::absent;
        ++p.directory[b].generation;
    }
    for (uint32_t cell = p0; cell < p1; ++cell) {
        auto & state = p.cell_state[p.cell_id(layer, cell)];
        if (state == 1) {
            state = 2;
            p.cell_hash[p.cell_id(layer, cell)] = 0;
        }
    }
}

void store::prepare_seq_rm(uint32_t layer, uint32_t p0, uint32_t p1) {
    auto & p = *pool;
    if (layer >= p.cfg.layers || p0 > p1 || p1 > p.cfg.cells) throw std::out_of_range("QSA host cell");
    if (p0 == p1 || p.cfg.direct) return;
    p.prepare();
    const size_t first = p.id(layer, p0);
    const size_t last = p.id(layer, p1 - 1);
    for (size_t b = first; b <= last; ++b) {
        const size_t s = p.hit(b);
        if (s != impl::absent) p.flush_slot(s);
    }
}

void store::seq_cp(uint32_t layer, uint32_t p0, uint32_t p1, uint32_t dst0) {
    auto & p = *pool;
    p.sel_cache_valid = false;
    if (layer >= p.cfg.layers || p0 > p1 || p1 > p.cfg.cells || dst0 > p.cfg.cells - (p1 - p0)) {
        throw std::out_of_range("QSA host cell");
    }
    if (p0 == p1 || p0 == dst0) return;
    if (p.cfg.direct) {
        const uint32_t count = p1 - p0;
        if (dst0 + count > p.hot_direct.mapped_cells) {
            p.hot_direct.grow(dst0 + count, nullptr);
            p.metrics.gpu_hot_bytes = p.hot_direct.mapped_bytes();
            p.metrics.direct_mapped_cells = p.hot_direct.mapped_cells;
        }
        cu(cudaSetDevice(p.device));
        cu(cudaDeviceSynchronize());
        uint8_t * base = p.direct_layer(layer);
        const size_t bytes = size_t(count)*576;
        if (dst0 + count > p0 && p0 + count > dst0) {
            device_buffer tmp;
            tmp.allocate(bytes);
            cu(cudaMemcpy(tmp.p, base + size_t(p0)*576, bytes, cudaMemcpyDeviceToDevice));
            cu(cudaMemcpy(base + size_t(dst0)*576, tmp.p, bytes, cudaMemcpyDeviceToDevice));
        } else {
            cu(cudaMemcpy(base + size_t(dst0)*576, base + size_t(p0)*576, bytes, cudaMemcpyDeviceToDevice));
        }
        cu(cudaDeviceSynchronize());
        std::vector<uint32_t> words(p.direct_valid_words);
        cu(cudaMemcpy(words.data(), p.direct_valid_layer(layer), words.size()*sizeof(uint32_t), cudaMemcpyDeviceToHost));
        std::vector<uint8_t> src_bits(count, 0);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t sc = p0 + i;
            src_bits[i] = (uint8_t) ((words[sc/32] >> (sc % 32)) & 1u);
        }
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t dc = dst0 + i;
            uint32_t & dw = words[dc/32];
            const uint32_t mask = 1u << (dc % 32);
            if (src_bits[i]) {
                dw |= mask;
                p.direct_clear_removed(layer, dc);
            } else {
                if (dw & mask) p.direct_mark_removed(layer, dc);
                dw &= ~mask;
            }
        }
        cu(cudaMemcpy(p.direct_valid_layer(layer), words.data(), words.size()*sizeof(uint32_t), cudaMemcpyHostToDevice));
        cu(cudaDeviceSynchronize());
        return;
    }
    p.prepare();
    if (p.resident_active) { p.resident_upto[layer] = 0; p.host_upto[layer] = 0; }
    // the source must be exact in history before it is copied
    for (size_t b = p.id(layer, p0); b <= p.id(layer, p1 - 1); ++b) {
        const size_t s = p.hit(b);
        if (s != impl::absent) p.flush_slot(s);
    }
    // destination bytes are preserved before being replaced, then invalidated
    for (size_t b = p.id(layer, dst0); b <= p.id(layer, dst0 + (p1 - p0) - 1); ++b) {
        const size_t s = p.hit(b);
        if (s != impl::absent) {
            p.flush_slot(s);
            p.hot_free(s);
            ++p.metrics.evictions;
            ++p.metrics.ownership_invalidations;
        }
        p.directory[b].slot = impl::absent;
        ++p.directory[b].generation;
    }
    auto * row = static_cast<unsigned char *>(p.stage.p);
    const uint32_t count = p1 - p0;
    const bool backward = dst0 > p0 && dst0 < p1;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t offset = backward ? count - 1 - i : i;
        p.read_history(p.id(layer, p0 + offset), p.offset(p0 + offset), row, p.cfg.row_bytes);
        p.write_history(p.id(layer, dst0 + offset), p.offset(dst0 + offset), row, p.cfg.row_bytes);
        p.cell_hash[p.cell_id(layer, dst0 + offset)] = fingerprint(row, p.cfg.row_bytes);
    }
    std::fill(p.cell_state.begin() + size_t(layer)*p.cfg.cells + dst0,
            p.cell_state.begin() + size_t(layer)*p.cfg.cells + dst0 + count, 1);
}

void store::seq_add(uint32_t, uint32_t, uint32_t, int32_t) {
    throw std::logic_error("QSA host store context shift is not implemented");
}

void store::state_save(std::vector<unsigned char> &) const {
    throw std::logic_error("QSA host store state save is not implemented");
}

void store::state_restore(const std::vector<unsigned char> &) {
    throw std::logic_error("QSA host store state restore is not implemented");
}

void store::write(uint32_t layer, uint32_t cell, const void * row) {
    auto & p = *pool;
    p.sel_cache_valid = false;
    const size_t b = p.id(layer, cell);
    if (!row) throw std::invalid_argument("missing QSA host write row");
    p.prepare();
    const auto start = std::chrono::steady_clock::now();
    try {
        p.record('W', layer, &cell, 1);
        size_t s = p.hit(b);
        const size_t off = p.offset(cell);
        const uint64_t hash = fingerprint(static_cast<const unsigned char *>(row), p.cfg.row_bytes);
        const size_t cid = p.cell_id(layer, cell);
        auto & cell_state = p.cell_state[cid];
        if (cell_state == 1) {
            if (p.cell_hash[cid] == hash) ++p.metrics.repeated_write_same_hash;
            else ++p.metrics.repeated_write_changed_hash;
        }
        if (s == impl::absent) {
            s = p.admit(b);
            if (s == impl::absent) throw std::logic_error("QSA host write has no evictable block");
            p.read_history(b, 0, p.stage.p, p.block_bytes);
            std::memcpy(static_cast<unsigned char *>(p.stage.p) + off, row, p.cfg.row_bytes);
            cu(cudaMemcpyAsync(p.slot_ptr(s), p.stage.p, p.block_bytes, cudaMemcpyHostToDevice, p.sync.stream));
            p.metrics.h2d_bytes += p.block_bytes;
            p.metrics.h2d_write_block_load_bytes += p.block_bytes;
        } else {
            std::memcpy(p.stage.p, row, p.cfg.row_bytes);
            cu(cudaMemcpyAsync(p.slot_ptr(s) + off, p.stage.p, p.cfg.row_bytes, cudaMemcpyHostToDevice, p.sync.stream));
            p.metrics.h2d_bytes += p.cfg.row_bytes;
        }
        p.slots[s].generation = ++p.directory[b].generation;
        p.slots[s].dirty_rows |= 1ull << (cell % p.cfg.block_rows);
        p.hot_touch(s);
        if (cell_state == 2) ++p.metrics.cell_reuses;
        cell_state = 1;
        p.cell_hash[cid] = hash;
        p.metrics.h2d_write_input_bytes += p.cfg.row_bytes;
        p.sync_stream(p.sync.stream);
        p.metrics.write_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    } catch (...) {
        p.failed = true;
        throw;
    }
}

void store::write_rows(uint32_t layer, const uint32_t * cells, const void * rows, size_t count) {
    auto & p = *pool;
    p.sel_cache_valid = false;
    if (layer >= p.cfg.layers || (count && (!cells || !rows)) || count > p.max_write_rows) {
        throw std::invalid_argument("invalid QSA host write batch");
    }
    if (!count) return;
    p.prepare();
    const auto start = std::chrono::steady_clock::now();
    try {
        std::vector<size_t> order(count);
        for (size_t i = 0; i < count; ++i) {
            p.id(layer, cells[i]);
            order[i] = i;
        }
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return cells[a] < cells[b]; });
        for (size_t i = 1; i < count; ++i) {
            if (cells[order[i - 1]] == cells[order[i]]) throw std::invalid_argument("duplicate QSA host write cell");
        }
        if (p.trace_fp) {
            std::vector<uint32_t> trace_cells(count);
            for (size_t i = 0; i < count; ++i) trace_cells[i] = cells[order[i]];
            p.record('W', layer, trace_cells.data(), trace_cells.size());
        }

        auto * staged = static_cast<unsigned char *>(p.stage.p);
        auto * offsets = static_cast<uint32_t *>(p.ptrs[0].p);
        const auto * src = static_cast<const unsigned char *>(rows);
        for (size_t i = 0; i < count; ++i) {
            const uint32_t cell = cells[order[i]];
            std::memcpy(staged + i*p.cfg.row_bytes, src + order[i]*p.cfg.row_bytes, p.cfg.row_bytes);
            offsets[i] = p.offset(cell);
        }

        const size_t data_bytes = count*p.cfg.row_bytes;
        cu(cudaMemcpyAsync(p.device_write.p, staged, data_bytes, cudaMemcpyHostToDevice, p.sync.stream));
        cu(cudaMemcpyAsync(p.device_ptrs[0].p, offsets, count*sizeof(uint32_t), cudaMemcpyHostToDevice, p.sync.stream));
        auto * device_offsets = static_cast<const uint32_t *>(p.device_ptrs[0].p);
        auto * device_rows = static_cast<const unsigned char *>(p.device_write.p);

        for (size_t i = 0; i < count;) {
            const size_t b = p.id(layer, cells[order[i]]);
            size_t end = i + 1;
            while (end < count && p.id(layer, cells[order[end]]) == b) ++end;
            const uint32_t block_first = (cells[order[i]]/p.cfg.block_rows)*p.cfg.block_rows;
            const uint32_t block_end = std::min<uint32_t>(block_first + p.cfg.block_rows, p.cfg.cells);
            const bool replaces_block = cells[order[i]] == block_first && cells[order[end - 1]] + 1 == block_end && end - i == block_end - block_first;
            size_t s = p.hit(b);
            if (s == impl::absent) {
                s = p.admit(b);
                if (s == impl::absent) throw std::logic_error("QSA host write has no evictable block");
                if (!replaces_block) {
                    if (p.cfg.nvme_path && *p.cfg.nvme_path) {
                        p.read_history(b, 0, p.writeback.p, p.block_bytes);
                        cu(cudaMemcpyAsync(p.slot_ptr(s), p.writeback.p, p.block_bytes, cudaMemcpyHostToDevice, p.sync.stream));
                        p.sync_stream(p.sync.stream);
                    } else {
                        cu(cudaMemcpyAsync(p.slot_ptr(s), p.host_ptr(b), p.block_bytes, cudaMemcpyHostToDevice, p.sync.stream));
                    }
                    p.metrics.h2d_bytes += p.block_bytes;
                    p.metrics.h2d_write_block_load_bytes += p.block_bytes;
                }
            }
            scatter<<<(end - i + 3)/4, 128, 0, p.sync.stream>>>(device_rows + i*p.cfg.row_bytes,
                    p.slot_ptr(s), device_offsets + i, p.cfg.row_bytes, end - i);
            cu(cudaGetLastError());
            auto & slot = p.slots[s];
            for (size_t j = i; j < end; ++j) {
                slot.generation = ++p.directory[b].generation;
                const uint32_t cell = cells[order[j]];
                const size_t cid = p.cell_id(layer, cell);
                const unsigned char * input = src + order[j]*p.cfg.row_bytes;
                const uint64_t hash = fingerprint(input, p.cfg.row_bytes);
                auto & cell_state = p.cell_state[cid];
                if (cell_state == 1) {
                    if (p.cell_hash[cid] == hash) ++p.metrics.repeated_write_same_hash;
                    else ++p.metrics.repeated_write_changed_hash;
                }
                if (cell_state == 2) ++p.metrics.cell_reuses;
                cell_state = 1;
                p.cell_hash[cid] = hash;
                slot.dirty_rows |= 1ull << (cell % p.cfg.block_rows);
            }
        p.hot_unlease(s);
            i = end;
        }
        p.metrics.h2d_bytes += data_bytes;
        p.metrics.h2d_write_input_bytes += data_bytes;
        p.metrics.h2d_metadata_bytes += count*sizeof(uint32_t);
        p.sync_stream(p.sync.stream);
        p.metrics.write_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    } catch (...) {
        p.failed = true;
        throw;
    }
}

void store::read(uint32_t layer, uint32_t cell, void * row) {
    auto & p = *pool;
    const size_t b = p.id(layer, cell);
    if (!row) throw std::invalid_argument("missing QSA host read row");
    if (p.cfg.direct) {
        if (cell >= p.hot_direct.mapped_cells) {
            std::memset(row, 0, 576);
            return;
        }
        cu(cudaSetDevice(p.device));
        cu(cudaDeviceSynchronize());
        cu(cudaMemcpy(row, p.direct_layer(layer) + size_t(cell)*576, 576, cudaMemcpyDeviceToHost));
        return;
    }
    p.prepare();
    try {
        if (const size_t s = p.hit(b); s != impl::absent) p.flush_slot(s);
        p.read_history(b, p.offset(cell), row, p.cfg.row_bytes);
    } catch (...) {
        p.failed = true;
        throw;
    }
}

void store::flush() {
    auto & p = *pool;
    p.prepare();
    try {
        for (size_t s = 0; s < p.slots.size(); ++s) p.flush_slot(s);
    } catch (...) {
        p.failed = true;
        throw;
    }
}

store::tile store::gather(uint32_t layer, const std::vector<uint32_t> & sorted_cells) {
    auto & p = *pool;
    if (layer >= p.cfg.layers || sorted_cells.empty() || sorted_cells.size() > p.cfg.tile_rows ||
            sorted_cells.back() >= p.cfg.cells || !std::is_sorted(sorted_cells.begin(), sorted_cells.end()) ||
            std::adjacent_find(sorted_cells.begin(), sorted_cells.end()) != sorted_cells.end()) {
        throw std::invalid_argument("invalid QSA host gather cells");
    }
    const auto gather_start = std::chrono::steady_clock::now();
    p.metrics.gather_calls += 1;
    const int bi = p.double_buf ? p.next_tile_buf : 0;
    p.prepare_gather(bi);
    const auto gather_body_start = std::chrono::steady_clock::now();
    p.metrics.gather_prepare_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(gather_body_start - gather_start).count();
    p.record('G', layer, sorted_cells.data(), sorted_cells.size());
    auto * staged = static_cast<unsigned char *>(p.stage.p);
    auto * dev_staged = static_cast<unsigned char *>(p.device_stage.p);
    auto ** ptr = static_cast<const unsigned char **>(p.ptrs[bi].p);
    const size_t rows_bytes = mul(p.cfg.row_bytes, p.cfg.tile_rows);
    const size_t cold_base = p.cfg.uva ? 0 : (p.stage_bytes - rows_bytes);
    size_t staged_bytes = 0;
    size_t cold_bytes = 0;
    bool used_stage = false;
    bool need_pack = false;
    size_t desc_cursor = 0;
    const bool use_nvme = p.cfg.nvme_path && *p.cfg.nvme_path;
    if (!use_nvme && !p.cfg.uva) p.ensure_history();
    const bool can_gpu_split = p.split() && !p.cfg.uva && p.history_ram_pin.mapped &&
                               p.scale_plane_pin.mapped && p.cfg.row_bytes == nvfp4_row_bytes;
    const bool can_gpu_nvme_interleaved = use_nvme && !p.split() && !p.cfg.uva &&
                                          p.history_ram_pin.mapped && (p.block_bytes % 4 == 0);
    const bool can_gpu_host_direct = !use_nvme && !p.cfg.uva && p.history_host_pin.mapped &&
                                     (p.block_bytes % 4 == 0);
    p.gather_split_admits.clear();
    p.gather_copy_admits.clear();
    p.gather_copy_runs.clear();
    p.gather_split_cold.clear();

    auto ensure_stage_ready = [&]() {
        if (!used_stage) {
            if (p.stage_pending) {
                cu(cudaEventSynchronize(p.sync.stage_done));
                p.stage_pending = false;
            }
            used_stage = true;
        }
    };

    // Helper to flush pending GPU-direct block admits (called at end of tile,
    // or early before a dirty NVMe eviction that might reuse a RAM slot).
    auto flush_gpu_admits = [&]() {
        if (p.gather_split_admits.empty() && p.gather_copy_admits.empty()) return;
        const auto copy_t0 = std::chrono::steady_clock::now();
        if (!p.gather_split_admits.empty()) {
            const uint32_t n_blk = uint32_t(p.gather_split_admits.size());
            const size_t dbytes = size_t(n_blk)*sizeof(split_admit_desc);
            void * h_desc = nullptr;
            void * d_desc = nullptr;
            if (p.gather_desc_bytes >= desc_cursor + dbytes) {
                h_desc = static_cast<unsigned char *>(p.gather_desc_host[bi].p) + desc_cursor;
                d_desc = static_cast<unsigned char *>(p.gather_desc_dev[bi].p) + desc_cursor;
                desc_cursor += dbytes;
            } else {
                ensure_stage_ready();
                const size_t off = (cold_bytes + desc_cursor + 15u) & ~size_t(15u);
                h_desc = staged + cold_base + off;
                d_desc = dev_staged + off;
                desc_cursor = (off - cold_bytes) + dbytes;
            }
            std::memcpy(h_desc, p.gather_split_admits.data(), dbytes);
            cu(cudaMemcpyAsync(d_desc, h_desc, dbytes, cudaMemcpyHostToDevice, p.sync.stream));
            p.metrics.h2d_metadata_bytes += dbytes;
            join_split_blocks_kernel<<<n_blk, 256, 0, p.sync.stream>>>(
                    static_cast<const unsigned char *>(p.history_ram_pin.dev_ptr),
                    static_cast<const unsigned char *>(p.scale_plane_pin.dev_ptr),
                    static_cast<unsigned char *>(p.hot.p),
                    static_cast<const split_admit_desc *>(d_desc),
                    p.ram_stride, p.scale_block_bytes, p.block_bytes, n_blk);
            cu(cudaGetLastError());
            p.gather_split_admits.clear();
        }
        if (!p.gather_copy_admits.empty()) {
            const uint32_t n_blk = uint32_t(p.gather_copy_admits.size());
            const size_t dbytes = size_t(n_blk)*sizeof(copy_block_desc);
            void * h_desc = nullptr;
            void * d_desc = nullptr;
            if (p.gather_desc_bytes >= desc_cursor + dbytes) {
                h_desc = static_cast<unsigned char *>(p.gather_desc_host[bi].p) + desc_cursor;
                d_desc = static_cast<unsigned char *>(p.gather_desc_dev[bi].p) + desc_cursor;
                desc_cursor += dbytes;
            } else {
                ensure_stage_ready();
                const size_t off = (cold_bytes + desc_cursor + 15u) & ~size_t(15u);
                h_desc = staged + cold_base + off;
                d_desc = dev_staged + off;
                desc_cursor = (off - cold_bytes) + dbytes;
            }
            std::memcpy(h_desc, p.gather_copy_admits.data(), dbytes);
            cu(cudaMemcpyAsync(d_desc, h_desc, dbytes, cudaMemcpyHostToDevice, p.sync.stream));
            p.metrics.h2d_metadata_bytes += dbytes;
            const unsigned char * src_base = use_nvme
                    ? static_cast<const unsigned char *>(p.history_ram_pin.dev_ptr)
                    : static_cast<const unsigned char *>(p.history_host_pin.dev_ptr);
            copy_blocks_kernel<<<n_blk, 256, 0, p.sync.stream>>>(
                    src_base, static_cast<unsigned char *>(p.hot.p),
                    static_cast<const copy_block_desc *>(d_desc), p.block_bytes, n_blk);
            cu(cudaGetLastError());
            p.gather_copy_admits.clear();
        }
        p.metrics.block_copy_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - copy_t0).count();
    };

    try {
        // Protect all hits before admitting any misses for this tile.
        for (const auto cell : sorted_cells) {
            if (const size_t s = p.hit(p.id(layer, cell)); s != impl::absent) p.hot_lease(s);
        }
        for (size_t i = 0; i < sorted_cells.size();) {
            const size_t b = p.id(layer, sorted_cells[i]);
            size_t end = i + 1;
            while (end < sorted_cells.size() && p.id(layer, sorted_cells[end]) == b) ++end;
            size_t s = p.hit(b);
            if (s != impl::absent) {
                ++p.metrics.block_hits;
                p.hot_touch(s);
            } else {
                ++p.metrics.block_misses;
                if (end - i >= p.cfg.admit_rows && p.cfg.admit_rows) {
                    // If admit will flush a dirty victim back to NVMe RAM history,
                    // launch any queued GPU-direct reads of history_ram first so
                    // flush_slot's stream sync drains them before RAM slot reuse.
                    if (use_nvme && p.hot_free_head == impl::nil && p.hot_lru_tail != impl::nil &&
                        p.slots[p.hot_lru_tail].dirty_rows != 0) {
                        flush_gpu_admits();
                    }
                    const auto admit_t0 = std::chrono::steady_clock::now();
                    s = p.admit(b);
                    p.metrics.admit_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - admit_t0).count();
                    if (s != impl::absent) {
                        const auto copy_t0 = std::chrono::steady_clock::now();
                        auto & blk = p.directory[b];
                        const bool ram_hit = use_nvme && blk.history_slot != impl::absent &&
                                             p.history_slots[blk.history_slot].block_id == b;
                        if (p.cfg.uva) {
                            p.gather_copy_runs.push_back({p.host_ptr(b), s});
                        } else if (can_gpu_split && ram_hit) {
                            p.lru_touch(uint32_t(blk.history_slot));
                            ++p.metrics.ram_history_hits;
                            p.gather_split_admits.push_back({uint32_t(s), uint32_t(blk.history_slot), uint32_t(b), 0});
                        } else if (can_gpu_nvme_interleaved && ram_hit) {
                            p.lru_touch(uint32_t(blk.history_slot));
                            ++p.metrics.ram_history_hits;
                            p.gather_copy_admits.push_back({uint64_t(blk.history_slot)*p.ram_stride, uint32_t(s), 0});
                        } else if (can_gpu_host_direct) {
                            p.gather_copy_admits.push_back({uint64_t(b)*p.block_bytes, uint32_t(s), 0});
                        } else if (use_nvme && !p.split() && p.history_ram_pin.registered && ram_hit) {
                            p.lru_touch(uint32_t(blk.history_slot));
                            ++p.metrics.ram_history_hits;
                            p.gather_copy_runs.push_back({p.history_ptr(blk.history_slot), s});
                        } else if (!use_nvme && p.history_host_pin.registered) {
                            p.gather_copy_runs.push_back({p.host_ptr(b), s});
                        } else {
                            ensure_stage_ready();
                            p.read_history(b, 0, staged + staged_bytes, p.block_bytes);
                            p.gather_copy_runs.push_back({staged + staged_bytes, s});
                            staged_bytes += p.block_bytes;
                        }
                        p.metrics.block_copy_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - copy_t0).count();
                        p.metrics.h2d_bytes += p.block_bytes;
                        p.metrics.h2d_gather_block_bytes += p.block_bytes;
                    }
                }
            }
            for (; i < end; ++i) {
                const size_t off = p.offset(sorted_cells[i]);
                if (s != impl::absent) {
                    ptr[i] = p.slot_ptr(s) + off;
                    need_pack = true;
                } else if (p.cfg.uva) {
                    ptr[i] = (p.ensure_history(), p.host_uva) + b*p.block_bytes + off;
                    p.metrics.uva_bytes += p.cfg.row_bytes;
                    need_pack = true;
                } else if (can_gpu_split && p.directory[b].history_slot != impl::absent &&
                           p.history_slots[p.directory[b].history_slot].block_id == b) {
                    const uint32_t hs = uint32_t(p.directory[b].history_slot);
                    p.lru_touch(hs);
                    ++p.metrics.ram_history_hits;
                    p.gather_split_cold.push_back({uint32_t(i), hs, uint32_t(b), uint32_t(sorted_cells[i] % p.cfg.block_rows)});
                    ptr[i] = nullptr;
                    p.metrics.h2d_bytes += p.cfg.row_bytes;
                    p.metrics.h2d_gather_row_bytes += p.cfg.row_bytes;
                } else if (can_gpu_nvme_interleaved && p.directory[b].history_slot != impl::absent &&
                           p.history_slots[p.directory[b].history_slot].block_id == b) {
                    const uint32_t hs = uint32_t(p.directory[b].history_slot);
                    p.lru_touch(hs);
                    ++p.metrics.ram_history_hits;
                    ptr[i] = static_cast<const unsigned char *>(p.history_ram_pin.dev_ptr) + size_t(hs)*p.ram_stride + off;
                    p.metrics.h2d_bytes += p.cfg.row_bytes;
                    p.metrics.h2d_gather_row_bytes += p.cfg.row_bytes;
                    need_pack = true;
                } else if (can_gpu_host_direct) {
                    ptr[i] = static_cast<const unsigned char *>(p.history_host_pin.dev_ptr) + b*p.block_bytes + off;
                    p.metrics.h2d_bytes += p.cfg.row_bytes;
                    p.metrics.h2d_gather_row_bytes += p.cfg.row_bytes;
                    need_pack = true;
                } else {
                    ensure_stage_ready();
                    p.read_history(b, off, staged + cold_base + cold_bytes, p.cfg.row_bytes);
                    ptr[i] = dev_staged + cold_bytes;
                    cold_bytes += p.cfg.row_bytes;
                    need_pack = true;
                }
            }
        }
        // Issue coalesced H2D runs for any fallback admitted blocks.
        if (!p.gather_copy_runs.empty()) {
            const auto copy_t0 = std::chrono::steady_clock::now();
            for (size_t r = 0; r < p.gather_copy_runs.size(); ) {
                const unsigned char * run_src = p.gather_copy_runs[r].src;
                const size_t run_slot = p.gather_copy_runs[r].dst_slot;
                size_t run_end = r + 1;
                while (run_end < p.gather_copy_runs.size() &&
                       p.gather_copy_runs[run_end].dst_slot == run_slot + (run_end - r) &&
                       p.gather_copy_runs[run_end].src == run_src + (run_end - r)*p.block_bytes) {
                    ++run_end;
                }
                cu(cudaMemcpyAsync(p.slot_ptr(run_slot), run_src, (run_end - r)*p.block_bytes,
                                   cudaMemcpyHostToDevice, p.sync.stream));
                r = run_end;
            }
            p.metrics.block_copy_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - copy_t0).count();
        }
        // Launch GPU-direct block join / copy kernels for pinned-mapped admits.
        flush_gpu_admits();
        if (cold_bytes) {
            cu(cudaMemcpyAsync(dev_staged, staged + cold_base, cold_bytes, cudaMemcpyHostToDevice, p.sync.stream));
            p.metrics.h2d_bytes += cold_bytes;
            p.metrics.h2d_gather_row_bytes += cold_bytes;
        }
        if (need_pack) {
            cu(cudaMemcpyAsync(p.device_ptrs[bi].p, p.ptrs[bi].p, sorted_cells.size()*sizeof(void *), cudaMemcpyHostToDevice, p.sync.stream));
            p.metrics.h2d_metadata_bytes += sorted_cells.size()*sizeof(void *);
            pack<<<(sorted_cells.size() + 3)/4, 128, 0, p.sync.stream>>>(
                    static_cast<const unsigned char * const *>(p.device_ptrs[bi].p),
                    static_cast<unsigned char *>(p.packed[bi].p), p.cfg.row_bytes, sorted_cells.size());
            cu(cudaGetLastError());
        }
        if (!p.gather_split_cold.empty()) {
            const uint32_t n_rows = uint32_t(p.gather_split_cold.size());
            const size_t dbytes = size_t(n_rows)*sizeof(split_row_desc);
            void * h_desc = nullptr;
            void * d_desc = nullptr;
            if (p.gather_desc_bytes >= desc_cursor + dbytes) {
                h_desc = static_cast<unsigned char *>(p.gather_desc_host[bi].p) + desc_cursor;
                d_desc = static_cast<unsigned char *>(p.gather_desc_dev[bi].p) + desc_cursor;
                desc_cursor += dbytes;
            } else {
                ensure_stage_ready();
                const size_t off = (cold_bytes + desc_cursor + 15u) & ~size_t(15u);
                h_desc = staged + cold_base + off;
                d_desc = dev_staged + off;
                desc_cursor = (off - cold_bytes) + dbytes;
            }
            std::memcpy(h_desc, p.gather_split_cold.data(), dbytes);
            cu(cudaMemcpyAsync(d_desc, h_desc, dbytes, cudaMemcpyHostToDevice, p.sync.stream));
            p.metrics.h2d_metadata_bytes += dbytes;
            pack_split_rows_kernel<<<(n_rows + 3u)/4u, 128, 0, p.sync.stream>>>(
                    static_cast<const unsigned char *>(p.history_ram_pin.dev_ptr),
                    static_cast<const unsigned char *>(p.scale_plane_pin.dev_ptr),
                    static_cast<unsigned char *>(p.packed[bi].p),
                    static_cast<const split_row_desc *>(d_desc),
                    p.ram_stride, p.scale_block_bytes, n_rows);
            cu(cudaGetLastError());
        }
        cu(cudaEventRecord(p.sync.pack_done[bi], p.sync.stream));
        p.pack_pending[bi] = true;
        if (used_stage) {
            cu(cudaEventRecord(p.sync.stage_done, p.sync.stream));
            p.stage_pending = true;
        }
        cu(cudaEventRecord(p.sync.ready[bi], p.sync.stream));
        p.active_tile_buf = bi;
        p.next_tile_buf = p.double_buf ? (bi ^ 1) : 0;
        p.metrics.gather_body_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - gather_body_start).count();
        p.live = true;
        return tile(pool);
    } catch (...) {
        p.failed = true;
        throw;
    }
}

stats store::statistics() const {
    stats result = pool->metrics;
#ifndef _WIN32
    if (pool->nvme_fd.value >= 0) {
        struct stat info = {};
        if (fstat(pool->nvme_fd.value, &info) == 0 && info.st_blocks > 0) {
            result.nvme_allocated_bytes = size_t(info.st_blocks)*512;
        }
    }
#endif
    return result;
}

void store::record_gather_time(uint64_t nanoseconds) {
    pool->metrics.gather_ns += nanoseconds;
}

void store::select_union_cuda(const int32_t * ids, size_t count, uint32_t cells,
        cudaStream_t stream, std::vector<uint32_t> & selected) {
    auto & p = *pool;
    if (!ids || !count || !cells || cells > p.cfg.cells || count > UINT32_MAX ||
            count > p.selector_bytes/sizeof(int32_t)) {
        throw std::invalid_argument("invalid QSA device selector list");
    }
    p.prepare();
    const auto start = std::chrono::steady_clock::now();
    const size_t bytes = count*sizeof(int32_t);
    cu(cudaMemcpyAsync(p.ptrs[0].p, ids, bytes, cudaMemcpyDeviceToHost, stream));
    p.sync_stream(stream);
    p.metrics.d2h_selector_bytes += bytes;
    p.metrics.selector_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count();
    const auto * host_ids = static_cast<const int32_t *>(p.ptrs[0].p);
    selected.clear();
    selected.reserve(std::min<size_t>(cells, count));
    for (size_t i = 0; i < count; ++i) {
        if (host_ids[i] < 0) continue;
        if (uint32_t(host_ids[i]) >= cells) throw std::out_of_range("QSA selector cell exceeds active context");
        selected.push_back(uint32_t(host_ids[i]));
    }
    std::sort(selected.begin(), selected.end());
    selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
    if (selected.size() > p.cfg.tile_rows) throw std::invalid_argument("QSA selector union exceeds tile workspace");
    p.sel_cache_ids = ids;
    p.sel_cache_count = count;
    p.sel_cache_cells = cells;
    p.sel_cache_selected = selected;
    p.sel_cache_host_ids.assign(host_ids, host_ids + count);
    p.sel_cache_valid = true;
}

void store::select_union_bitmap_cuda(const int32_t * ids, size_t count, uint32_t cells,
        cudaStream_t stream, std::vector<uint32_t> & selected) {
    auto & p = *pool;
    if (!ids || !count || !cells || cells > p.cfg.cells || count > UINT32_MAX) {
        throw std::invalid_argument("invalid QSA device selector list");
    }
    if (p.cfg.direct) throw std::logic_error("host paging is unavailable for direct NVFP4");
    cu(cudaSetDevice(p.device));
    if (p.failed) throw std::runtime_error("QSA host store failed");
    if (p.live) throw std::logic_error("QSA host tile still leased");
    if (!p.resident_flushing && p.resident_flush_hook && p.resident_dirty()) p.resident_flush_hook();
    const size_t words = (size_t(cells) + 31)/32;
    const size_t work_bytes = (2*words + 2 + size_t(p.cfg.tile_rows))*sizeof(uint32_t);
    if (work_bytes > p.sel_dev_bytes) throw std::invalid_argument("QSA selector bitmap exceeds workspace");
    const int sbi = p.double_buf ? p.sel_next_buf : 0;
    if (p.double_buf) p.sel_next_buf = sbi ^ 1;
    if (p.sel_pending[sbi]) {
        cu(cudaEventSynchronize(p.sel_done[sbi]));
        p.sel_pending[sbi] = false;
    }
    // Layout in sel_dev[sbi]:
    //   [0 .. words-1]                         bitmap
    //   [words .. 2*words]                     prefix (prefix[words] == total_count)
    //   [2*words + 1]                          invalid flag
    //   [2*words + 2 .. 2*words + 1 + tile]    compacted sorted union_cells
    // Placing total_count, invalid, and union_cells contiguously lets a single
    // async D2H copy + cudaEventSynchronize retrieve the compacted result.
    auto * ws = static_cast<uint32_t *>(p.sel_dev[sbi].p);
    auto * bitmap = ws;
    auto * prefix = ws + words;
    auto * invalid = prefix + words + 1;
    auto * union_cells = invalid + 1;
    const cudaStream_t sel_s = p.sel_stream ? p.sel_stream : stream;
    const auto t_launch0 = std::chrono::steady_clock::now();
    if (p.sel_stream && stream != p.sel_stream) {
        cu(cudaEventRecord(p.sel_in_ready[sbi], stream));
        cu(cudaStreamWaitEvent(sel_s, p.sel_in_ready[sbi], 0));
    }
    cu(cudaMemsetAsync(bitmap, 0, (2*words + 2)*sizeof(uint32_t), sel_s));
    mark_selected_cells<<<(count + 255)/256, 256, 0, sel_s>>>(ids, bitmap, invalid, count, cells);
    popcount_words<<<(uint32_t(words) + 255u)/256u, 256, 0, sel_s>>>(bitmap, prefix, uint32_t(words));
    scan_word_prefix_parallel<<<1, 256, 0, sel_s>>>(prefix, uint32_t(words));
    expand_bitmap_bounded<<<(uint32_t(words) + 255u)/256u, 256, 0, sel_s>>>(
            bitmap, prefix, union_cells, uint32_t(words), p.cfg.tile_rows);
    cu(cudaGetLastError());
    const size_t max_possible = std::min<size_t>(std::min<size_t>(size_t(cells), count), size_t(p.cfg.tile_rows));
    const bool one_shot = p.sel_host[sbi].p && max_possible <= size_t(p.sel_host_cap);
    uint32_t * host_buf = p.sel_host[sbi].p ? static_cast<uint32_t *>(p.sel_host[sbi].p) : nullptr;
    uint32_t stack_meta[2] = {0, 0};
    const size_t first_copy_bytes = one_shot ? (2 + max_possible)*sizeof(uint32_t) : 2*sizeof(uint32_t);
    void * first_dst = host_buf ? static_cast<void *>(host_buf) : static_cast<void *>(stack_meta);
    const auto start = std::chrono::steady_clock::now();
    p.metrics.selector_launch_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(start - t_launch0).count();
    cu(cudaMemcpyAsync(first_dst, prefix + words, first_copy_bytes, cudaMemcpyDeviceToHost, sel_s));
    cu(cudaEventRecord(p.sel_done[sbi], sel_s));
    cu(cudaEventSynchronize(p.sel_done[sbi]));
    const auto t_wait = std::chrono::steady_clock::now();
    const auto wait_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t_wait - start).count();
    p.metrics.selector_wait_ns += wait_ns;
    p.metrics.sync_wait_ns += wait_ns;
    p.metrics.d2h_selector_bytes += first_copy_bytes;
    p.metrics.selector_ns += wait_ns;
    const uint32_t total_count = host_buf ? host_buf[0] : stack_meta[0];
    const uint32_t invalid_flag = host_buf ? host_buf[1] : stack_meta[1];
    if (invalid_flag) throw std::out_of_range("QSA selector cell exceeds active context");
    if (total_count > p.cfg.tile_rows) throw std::invalid_argument("QSA selector union exceeds tile workspace");
    selected.resize(total_count);
    if (total_count > 0) {
        if (one_shot) {
            std::memcpy(selected.data(), host_buf + 2, size_t(total_count)*sizeof(uint32_t));
        } else {
            const size_t list_bytes = size_t(total_count)*sizeof(uint32_t);
            const auto t_list0 = std::chrono::steady_clock::now();
            cu(cudaMemcpyAsync(selected.data(), union_cells, list_bytes, cudaMemcpyDeviceToHost, sel_s));
            cu(cudaEventRecord(p.sel_done[sbi], sel_s));
            cu(cudaEventSynchronize(p.sel_done[sbi]));
            const auto list_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t_list0).count();
            p.metrics.selector_wait_ns += list_ns;
            p.metrics.sync_wait_ns += list_ns;
            p.metrics.selector_ns += list_ns;
            p.metrics.d2h_selector_bytes += list_bytes;
        }
    }
    p.metrics.selector_scan_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t_wait).count();
}

void store::clear_q4_cuda(void * dst, uint32_t active_cells, uint32_t cap, cudaStream_t stream) {
    if (!dst || active_cells > pool->cfg.cells || cap > pool->cfg.tile_rows || pool->cfg.row_bytes != 576) {
        throw std::invalid_argument("invalid QSA host Q4 output");
    }
    cu(cudaMemsetAsync(dst, 0, size_t(cap)*576, stream));
}

void store::build_mask_cuda(const int32_t * ids, size_t stride, size_t width,
        uint32_t cells, uint32_t cap, void * dst, cudaStream_t stream) {
    if (!ids || !stride || !width || width > 512 || !dst || cells > pool->cfg.cells || cap < cells) {
        throw std::invalid_argument("invalid QSA host mask output");
    }
    auto * mask = static_cast<__half *>(dst);
    const size_t mask_values = size_t(cap)*width;
    fill_half<<<(mask_values + 255)/256, 256, 0, stream>>>(reinterpret_cast<uint16_t *>(mask), mask_values, 0xfc00);
    cu(cudaGetLastError());
    const size_t selected = stride*width;
    set_mask_from_ids<<<(selected + 255)/256, 256, 0, stream>>>(ids, mask, stride, width, cells, cap);
    cu(cudaGetLastError());
}

void store::build_compact_mask_cuda(const int32_t * ids, size_t stride, size_t width,
        uint32_t cells, uint32_t cap, void * dst, cudaStream_t stream) {
    auto & p = *pool;
    if (!ids || !stride || !width || width > 256 || !dst || cells > p.cfg.cells ||
            stride*width > p.selector_bytes/sizeof(int32_t) || cap > p.cfg.tile_rows) {
        throw std::invalid_argument("invalid QSA compact mask output");
    }
    const auto start = std::chrono::steady_clock::now();
    std::vector<uint32_t> selected;
    const int32_t * host_ids;
    const bool cache_hit = p.sel_cache_valid && p.sel_cache_ids == ids &&
            p.sel_cache_count == stride*width && p.sel_cache_cells == cells;
    if (cache_hit) {
        p.prepare(); // same lease wait select_union_cuda would do before stage reuse
        selected = p.sel_cache_selected;
        host_ids = p.sel_cache_host_ids.data();
    } else {
        select_union_cuda(ids, stride*width, cells, stream, selected);
        host_ids = static_cast<const int32_t *>(p.ptrs[0].p);
    }
    if (selected.size() > cap) throw std::invalid_argument("QSA compact mask capacity exceeded");
    auto * host_mask = static_cast<uint16_t *>(p.stage.p);
    const size_t values = size_t(cap)*width;
    if (values > SIZE_MAX/sizeof(uint16_t) || values*sizeof(uint16_t) > p.stage_bytes) {
        throw std::invalid_argument("QSA compact mask staging exceeds pin budget");
    }
    std::fill(host_mask, host_mask + values, uint16_t(0xfc00));
    for (size_t i = 0; i < stride*width; ++i) {
        if (host_ids[i] < 0) continue;
        const auto it = std::lower_bound(selected.begin(), selected.end(), uint32_t(host_ids[i]));
        if (it == selected.end() || *it != uint32_t(host_ids[i])) throw std::logic_error("QSA selector remap failed");
        host_mask[(i/stride)*cap + size_t(it - selected.begin())] = 0;
    }
    cu(cudaMemcpyAsync(dst, host_mask, values*sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
    p.sync_stream(stream);
    p.metrics.selector_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count();
}

void store::build_compact_mask_bitmap_cuda(const int32_t * ids, size_t stride, size_t width,
        uint32_t cells, uint32_t cap, void * dst, cudaStream_t stream) {
    auto & p = *pool;
    const size_t words = (size_t(cells) + 31)/32;
    const size_t bytes = (2*words + 2)*sizeof(uint32_t);
    if (!ids || !stride || !width || width > 256 || !dst || cells > p.cfg.cells ||
            bytes > p.device_ptr_bytes || cap > p.cfg.tile_rows) {
        throw std::invalid_argument("invalid QSA compact bitmap mask output");
    }
    auto * bitmap = static_cast<uint32_t *>(p.device_ptrs[p.active_tile_buf].p);
    auto * invalid = bitmap + words;
    auto * prefix = bitmap + words + 1;
    const size_t total = stride*width;
    cu(cudaMemsetAsync(bitmap, 0, bytes, stream));
    mark_selected_cells<<<(total + 255)/256, 256, 0, stream>>>(ids, bitmap, invalid, total, cells);
    popcount_words<<<(uint32_t(words) + 255)/256, 256, 0, stream>>>(bitmap, prefix, (uint32_t) words);
    scan_word_prefix_parallel<<<1, 256, 0, stream>>>(prefix, (uint32_t) words);
    auto * mask = reinterpret_cast<uint16_t *>(dst);
    const size_t values = size_t(cap)*width;
    fill_half<<<(values + 255)/256, 256, 0, stream>>>(mask, values, 0xfc00);
    set_mask_from_bitmap<<<(total + 255)/256, 256, 0, stream>>>(ids, bitmap, prefix, mask,
            stride, width, cells, cap);
    cu(cudaGetLastError());
}

bool store::direct() const {
    return pool->cfg.direct;
}

uint32_t store::direct_mapped_cells() const {
    return pool->cfg.direct ? pool->hot_direct.mapped_cells : 0;
}

uint32_t store::direct_max_cells() const {
    return pool->cfg.cells;
}

bool store::direct_uses_vmm() const {
    return pool->cfg.direct && pool->hot_direct.use_vmm;
}

size_t store::estimate_grow_direct_bytes(uint32_t target_cells) const {
    if (!pool->cfg.direct) return 0;
    return pool->hot_direct.estimate_grow_bytes(target_cells);
}

size_t store::estimate_overflow_work_bytes() const {
    const auto & p = *pool;
    const size_t rows_bytes = mul(p.cfg.row_bytes, p.cfg.tile_rows);
    const size_t write_bytes = mul(p.cfg.row_bytes, p.max_write_rows);
    return add(add(mul(rows_bytes, 2), write_bytes), p.block_bytes);
}

bool store::grow_direct(uint32_t target_cells, cudaStream_t stream) {
    auto & p = *pool;
    if (!p.cfg.direct) throw std::logic_error("grow_direct called outside direct mode");
    cu(cudaSetDevice(p.device));
    const bool addr_changed = p.hot_direct.grow(target_cells, stream);
    p.metrics.gpu_hot_bytes = p.hot_direct.mapped_bytes();
    p.metrics.direct_mapped_cells = p.hot_direct.mapped_cells;
    return addr_changed;
}

void store::transition_direct_to_host(size_t hot_vram_budget, uint32_t populated_cells,
        const uint8_t * authoritative_valid, size_t authoritative_len) {
    auto & p = *pool;
    if (!p.cfg.direct) return;
    cu(cudaSetDevice(p.device));
    cu(cudaDeviceSynchronize());

    const size_t blocks = mul(p.blocks_per_layer, p.cfg.layers);
    const size_t rows_bytes = mul(p.cfg.row_bytes, p.cfg.tile_rows);
    const size_t write_bytes = mul(p.cfg.row_bytes, p.max_write_rows);
    const size_t target_hot_blocks = std::max<size_t>(1, std::min(blocks, hot_vram_budget/p.block_bytes));

    std::vector<uint32_t> valid_bits(mul(p.cfg.layers, p.direct_valid_words), 0);
    if (!valid_bits.empty()) {
        cu(cudaMemcpy(valid_bits.data(), p.direct_valid.p, valid_bits.size()*sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }

    p.sync.allocate();
    p.directory.assign(blocks, {});
    p.hot_init(target_hot_blocks);
    p.cell_state.assign(mul(p.cfg.cells, p.cfg.layers), 0);
    p.cell_hash.assign(mul(p.cfg.cells, p.cfg.layers), 0);
    for (uint32_t l = 0; l < p.cfg.layers; ++l) {
        for (uint32_t cell = 0; cell < p.cfg.cells; ++cell) {
            if (p.direct_test_removed(l, cell)) {
                p.cell_state[p.cell_id(l, cell)] = 2;
            }
        }
    }
    p.ensure_history();

    const uint32_t copy_cells = std::min(populated_cells, p.hot_direct.mapped_cells);
    auto is_cell_valid = [&](uint32_t layer, uint32_t cell) -> bool {
        if (authoritative_valid && (size_t(cell) >= authoritative_len || authoritative_valid[cell] == 0)) {
            return false;
        }
        const size_t idx = size_t(layer)*p.direct_valid_words + cell/32;
        return idx < valid_bits.size() && ((valid_bits[idx] >> (cell % 32)) & 1u) != 0;
    };

    if (copy_cells > 0) {
        const uint32_t chunk_cells = std::min<uint32_t>(8192, copy_cells);
        pinned_buffer bounce;
        bounce.allocate(size_t(chunk_cells)*p.cfg.row_bytes);
        auto * hbuf = static_cast<const uint8_t *>(bounce.p);
        for (uint32_t l = 0; l < p.cfg.layers; ++l) {
            const uint8_t * dev_layer = p.direct_layer(l);
            for (uint32_t off = 0; off < copy_cells; off += chunk_cells) {
                const uint32_t n = std::min(chunk_cells, copy_cells - off);
                cu(cudaMemcpy(bounce.p, dev_layer + size_t(off)*p.cfg.row_bytes, size_t(n)*p.cfg.row_bytes, cudaMemcpyDeviceToHost));
                for (uint32_t c = 0; c < n; c += p.cfg.block_rows) {
                    const uint32_t bn = std::min(p.cfg.block_rows, n - c);
                    const uint32_t cell_abs = off + c;
                    uint32_t valid_cnt = 0;
                    uint8_t row_valid[64] = {};
                    for (uint32_t r = 0; r < bn; ++r) {
                        if (is_cell_valid(l, cell_abs + r)) {
                            row_valid[r] = 1;
                            ++valid_cnt;
                        }
                    }
                    if (!valid_cnt) continue;
                    const uint8_t * src = hbuf + size_t(c)*p.cfg.row_bytes;
                    const size_t nbytes = size_t(bn)*p.cfg.row_bytes;
                    const size_t b = p.id(l, cell_abs);
                    uint8_t * dst_blk = p.host_ptr(b) + p.offset(cell_abs);
                    if (valid_cnt == bn && bn == p.cfg.block_rows) {
                        std::memcpy(dst_blk, src, nbytes);
                    } else {
                        ++p.metrics.migrated_partial_blocks;
                        for (uint32_t r = 0; r < bn; ++r) {
                            if (row_valid[r]) {
                                std::memcpy(dst_blk + size_t(r)*p.cfg.row_bytes, src + size_t(r)*p.cfg.row_bytes, p.cfg.row_bytes);
                            } else {
                                std::memset(dst_blk + size_t(r)*p.cfg.row_bytes, 0, p.cfg.row_bytes);
                            }
                        }
                    }
                    for (uint32_t r = 0; r < bn; ++r) {
                        const uint32_t cell = cell_abs + r;
                        const size_t cid = p.cell_id(l, cell);
                        if (row_valid[r]) {
                            p.cell_state[cid] = 1;
                            p.cell_hash[cid] = fingerprint(src + size_t(r)*p.cfg.row_bytes, p.cfg.row_bytes);
                            ++p.metrics.migrated_valid_cells;
                        } else {
                            p.cell_state[cid] = p.direct_test_removed(l, cell) ? 2 : 0;
                            p.cell_hash[cid] = 0;
                        }
                    }
                }
            }
        }
    }

    p.direct_valid.reset();
    p.direct_removed.clear();
    p.direct_valid_words = 0;
    p.hot_direct.reset();

    p.cfg.direct = false;
    p.cfg.hot_blocks = (uint32_t) target_hot_blocks;
    const size_t gpu_hot_bytes = mul(target_hot_blocks, p.block_bytes);
    const size_t max_tile_stage_bytes = mul(size_t(p.cfg.tile_rows)/std::max<uint32_t>(1u, p.cfg.admit_rows) + 1, p.block_bytes);
    p.stage_bytes = add(rows_bytes, std::min(gpu_hot_bytes, max_tile_stage_bytes));

    p.stage.allocate(p.stage_bytes);
    p.ptrs[0].allocate(p.ptr_bytes);
    p.q4_cells[0].allocate(mul(p.cfg.tile_rows, sizeof(uint32_t)));
    p.writeback.allocate(p.block_bytes);
    p.hot.allocate(gpu_hot_bytes);
    p.packed[0].allocate(rows_bytes);
    p.device_stage.allocate(rows_bytes);
    p.device_write.allocate(write_bytes);

    p.metrics.ram_history_bytes = p.metrics.history_bytes;
    p.metrics.host_metadata_bytes = add(mul(blocks, sizeof(impl::block)), add(mul(target_hot_blocks, sizeof(impl::slot)),
            mul(mul(p.cfg.cells, p.cfg.layers), sizeof(uint8_t) + sizeof(uint64_t))));
    p.metrics.pinned_bytes = add(add(add(p.stage_bytes, p.ptr_bytes), mul(p.cfg.tile_rows, sizeof(uint32_t))), p.block_bytes);
    p.metrics.gpu_hot_bytes = gpu_hot_bytes;
    p.metrics.gpu_hot_reserved_bytes = 0;
    p.metrics.direct_mapped_cells = 0;
    p.metrics.direct_vmm = false;
    p.metrics.overflowed = true;
    p.metrics.gpu_work_bytes = add(add(add(rows_bytes, p.device_ptr_bytes), write_bytes), rows_bytes);
    p.init_selector_and_double_buf(rows_bytes);

    p.gather_dispatch.graph_safe = false;
    p.quantize_dispatch.graph_safe = false;
    p.append_dispatch = {};
}

uint8_t store::cell_state(uint32_t layer, uint32_t cell) const {
    const auto & p = *pool;
    if (layer >= p.cfg.layers || cell >= p.cfg.cells) throw std::out_of_range("QSA host cell");
    if (p.cfg.direct) {
        if (cell < p.hot_direct.mapped_cells) {
            cu(cudaSetDevice(p.device));
            cu(cudaDeviceSynchronize());
            uint32_t word = 0;
            cu(cudaMemcpy(&word, p.direct_valid_layer(layer) + cell/32, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if ((word >> (cell % 32)) & 1u) return 1;
        }
        return p.direct_test_removed(layer, cell) ? 2 : 0;
    }
    return p.cell_state[p.cell_id(layer, cell)];
}

uint64_t store::cell_hash(uint32_t layer, uint32_t cell) const {
    const auto & p = *pool;
    if (layer >= p.cfg.layers || cell >= p.cfg.cells) throw std::out_of_range("QSA host cell");
    if (p.cfg.direct) return 0;
    return p.cell_hash[p.cell_id(layer, cell)];
}

void store::append_direct(uint32_t layer, const void * k, const void * v, const int64_t * ki, const int64_t * vi,
        uint32_t rows, cudaStream_t stream) {
    auto & p = *pool;
    if (!p.cfg.direct || !k || !v || !ki || !vi || !rows || rows > p.hot_direct.mapped_cells) {
        throw std::invalid_argument("invalid direct NVFP4 append");
    }
    auto * base = p.direct_layer(layer);
    append_rows_kernel<<<rows, 256, 0, stream>>>(static_cast<const uint8_t *>(k), static_cast<const uint8_t *>(v),
            ki, base, rows, p.hot_direct.mapped_cells, vi, p.direct_valid_layer(layer));
    cu(cudaGetLastError());
}

void store::gather_direct(uint32_t layer, const int32_t * ids, size_t count, uint32_t cells, uint32_t cap,
        void * dst, cudaStream_t stream, bool compact) {
    auto & p = *pool;
    if (!p.cfg.direct || !ids || !count || count > INT32_MAX || !dst || !cells ||
            cells > p.hot_direct.mapped_cells || cap > p.cfg.tile_rows || (!compact && cap < cells)) {
        throw std::invalid_argument("invalid direct NVFP4 gather");
    }
    auto * base = p.direct_layer(layer);
    const uint32_t words = (cells + 31)/32;
    if (!compact) {
        auto * bitmap = static_cast<uint32_t *>(p.device_ptrs[0].p);
        cu(cudaMemsetAsync(bitmap, 0, (words + 1)*sizeof(uint32_t), stream));
        mark_selected_cells<<<(count + 255)/256, 256, 0, stream>>>(ids, bitmap, bitmap + words, count, cells);
#if QSA_HAS_CUDA_DRIVER_VMM
        unpack_direct_nvfp4<<<dim3(cap, 2), 256, 0, stream>>>(base, static_cast<half2 *>(dst), cap, cells, bitmap);
#else
        dequantize_nvfp4_cells<<<cap*2, 256, 0, stream>>>(base, static_cast<uint16_t *>(dst), cap, cap, nullptr, nullptr, cells, bitmap);
#endif
        cu(cudaGetLastError());
        return;
    }
    auto * ws = static_cast<uint32_t *>(p.device_ptrs[0].p);
    auto * bitmap = ws;
    auto * invalid = bitmap + words;
    auto * prefix = invalid + 1;
    auto * union_cells = prefix + words + 1;
    cu(cudaMemsetAsync(bitmap, 0, (2*words + 2)*sizeof(uint32_t), stream));
    mark_selected_cells<<<(count + 255)/256, 256, 0, stream>>>(ids, bitmap, invalid, count, cells);
    popcount_words<<<(words + 255)/256, 256, 0, stream>>>(bitmap, prefix, words);
    scan_word_prefix_parallel<<<1, 256, 0, stream>>>(prefix, words);
    expand_bitmap<<<words, 1, 0, stream>>>(bitmap, prefix, union_cells, words, cap);
    dequantize_nvfp4_cells<<<cap*2, 256, 0, stream>>>(
        base, static_cast<uint16_t *>(dst), cap, cap, nullptr, union_cells, cells, nullptr, prefix + words, invalid);
    cu(cudaGetLastError());
}

void store::set_cuda_append_callback(cuda_callback callback) {
    if (!direct() || !callback) throw std::invalid_argument("invalid direct NVFP4 append callback");
    pool->append_dispatch = {callback, this, true};
}

ggml_cuda_custom_dispatch * store::cuda_append_dispatch() {
    return &pool->append_dispatch;
}

void store::set_cuda_gather_callback(cuda_callback callback) {
    if (!callback) throw std::invalid_argument("missing QSA host CUDA gather callback");
    pool->gather_dispatch = {callback, this, direct()};
}

ggml_cuda_custom_dispatch * store::cuda_gather_dispatch() {
    return &pool->gather_dispatch;
}

void store::set_cuda_quantize_callback(cuda_callback callback) {
    if (!callback) throw std::invalid_argument("missing QSA host CUDA quantize callback");
    pool->quantize_dispatch = {callback, this, direct()};
}

ggml_cuda_custom_dispatch * store::cuda_quantize_dispatch() {
    return &pool->quantize_dispatch;
}

uint32_t store::kv_format() const {
    return pool ? pool->cfg.kv_format : KV_Q4_0;
}

void store::set_cuda_layer_callback(cuda_callback callback) {
    if (!callback) throw std::invalid_argument("missing QSA host CUDA layer callback");
    pool->layer_dispatch = {callback, this, false};
}

ggml_cuda_custom_dispatch * store::cuda_layer_dispatch() {
    return &pool->layer_dispatch;
}

} // namespace qsa_host
