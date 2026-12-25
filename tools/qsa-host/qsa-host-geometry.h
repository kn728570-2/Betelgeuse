#pragma once

// One place that derives every size the host-backed KV path needs from the
// target context, so a launch at the target either fits or fails up front
// with the exact shortfall, instead of the capacity being found one context
// step at a time. Header-only, host code, no CUDA. All address, alignment,
// page-count, extent and bounds arithmetic goes through the C++ port of the
// TI-Nspire addrmath2 library (qsa-addrmath.h).
//
// Used by: qsa-host-store.cu (store sizing), llama-model.cpp (RAM budget
// auto-size), llama-memory-hybrid.cpp (tile rows, launch plan log),
// qwen35moe.cpp (attention chunking) and llama-context.cpp (graph nodes).

#include "qsa-addrmath.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>

namespace qsa_host {
namespace geometry {

using addrmath::i64;

// ---- NVFP4 block page geometry (bytes) ------------------------------------

inline constexpr i64 page_bytes = 4096;
inline constexpr i64 nvfp4_block_rows = 16;
inline constexpr i64 nvfp4_row_bytes = 576;          // 4 sub-rows x [128 B E2M1 | 16 B E4M3]
inline constexpr i64 nvfp4_row_payload_bytes = 512;
inline constexpr i64 nvfp4_row_scale_bytes = 64;
inline constexpr i64 nvfp4_block_bytes = nvfp4_block_rows*nvfp4_row_bytes;                 // 9,216 interleaved
inline constexpr i64 nvfp4_payload_block_bytes = nvfp4_block_rows*nvfp4_row_payload_bytes; // 8,192
inline constexpr i64 nvfp4_scale_block_bytes = nvfp4_block_rows*nvfp4_row_scale_bytes;     // 1,024
// Page-rounded strides: interleaved blocks take 3 pages, payload-only blocks 2.
inline constexpr i64 nvfp4_interleaved_stride = addrmath::alignup(nvfp4_block_bytes, page_bytes);       // 12,288
inline constexpr i64 nvfp4_payload_stride = addrmath::alignup(nvfp4_payload_block_bytes, page_bytes);   // 8,192

static_assert(nvfp4_payload_block_bytes + nvfp4_scale_block_bytes == nvfp4_block_bytes, "split planes lose bytes");
static_assert(nvfp4_interleaved_stride == 12288 && nvfp4_payload_stride == 8192, "NVFP4 page strides");
static_assert(addrmath::pages(nvfp4_block_bytes, page_bytes) == 3, "interleaved block pages");
static_assert(addrmath::pages(nvfp4_payload_block_bytes, page_bytes) == 2, "payload block pages");
static_assert(addrmath::aligned(nvfp4_payload_block_bytes, page_bytes) == 1, "payload plane fills whole pages");

// Store metadata records, per block / hot slot / RAM history slot / cell.
// qsa-host-store.cu static_asserts these against its private structs.
inline constexpr i64 block_record_bytes = 32;
inline constexpr i64 hot_slot_record_bytes = 40;
inline constexpr i64 history_slot_record_bytes = 16;
inline constexpr i64 cell_record_bytes = 9; // uint8 state + uint64 hash
// The 16-byte history slot record carries the free-list/LRU links (two uint32),
// so the free list and LRU cost no bytes beyond the per-slot charge above.
inline constexpr i64 max_ram_slots = i64(UINT32_MAX) - 1;

// ---- checked arithmetic ----------------------------------------------------

inline i64 checked_mul(i64 a, i64 b, const char * what) {
    if (a < 0 || b < 0 || (a != 0 && b > std::numeric_limits<i64>::max()/a)) {
        throw std::invalid_argument(std::string("QSA geometry overflow: ") + what);
    }
    return a*b;
}
inline i64 checked_add(i64 a, i64 b, const char * what) {
    if (a < 0 || b < 0 || a > std::numeric_limits<i64>::max() - b) {
        throw std::invalid_argument(std::string("QSA geometry overflow: ") + what);
    }
    return a + b;
}
inline i64 must(i64 v, const char * what) { // addrmath -1 sentinel -> exception
    if (v < 0) throw std::invalid_argument(std::string("QSA geometry invalid: ") + what);
    return v;
}
inline void require(int addrmath_result, const char * what) { // 1 required; 0 or -1 fail
    if (addrmath_result != 1) throw std::invalid_argument(std::string("QSA geometry check failed: ") + what);
}

inline double mib(i64 b) { return double(b)/(1024.0*1024.0); }

// ---- host store plan -------------------------------------------------------

struct store_input {
    i64 layers = 0;
    i64 cells = 0;        // per layer (target context)
    i64 block_rows = 0;
    i64 row_bytes = 0;
    i64 hot_blocks = 0;   // GPU hot slots (metadata only here)
    i64 ram_budget = 0;   // RAM history budget (--kv-host-mib), scale plane included
    i64 nvme_budget = 0;  // 0 = RAM-only store
    bool split = false;   // NVFP4 split planes
};

struct store_plan {
    store_input in;
    i64 blocks_per_layer = 0;
    i64 blocks = 0;
    i64 block_bytes = 0;            // interleaved record
    i64 staging_stride = 0;         // interleaved reconstruction buffer (page-rounded)
    i64 ram_stride = 0;             // bytes per RAM history slot
    i64 disk_stride = 0;            // bytes per NVMe extent (0 without NVMe)
    i64 payload_block_bytes = 0;    // split only
    i64 scale_block_bytes = 0;      // split only
    i64 scale_plane_bytes = 0;      // split only: resident scales for every block
    i64 fixed_metadata_bytes = 0;   // directory + hot slots + cells (+ scale plane when split)
    i64 ram_slots = 0;              // blocks that can be RAM-resident at once
    i64 ram_history_bytes = 0;
    i64 host_metadata_bytes = 0;    // fixed + history-slot records
    i64 overflow_blocks = 0;        // blocks that live on NVMe once every block is written
    i64 disk_required_bytes = 0;
    i64 file_bytes = 0;             // NVMe file: every block addressable
    i64 ram_resident_tokens = 0;    // tokens (all layers, written in order) before history spills to NVMe
    bool all_ram_resident = false;
};

// Exact RAM budget that keeps every block of the target context RAM-resident
// (scale plane, metadata and slot records included).
inline i64 ram_budget_all_resident(i64 layers, i64 cells, i64 block_rows, i64 row_bytes,
        i64 hot_blocks, bool nvme, bool split) {
    const i64 blocks = checked_mul(must(addrmath::pages(cells, block_rows), "cells/block_rows"), layers, "blocks");
    const i64 block_bytes = checked_mul(block_rows, row_bytes, "block bytes");
    i64 fixed = checked_add(checked_mul(blocks, block_record_bytes, "directory"),
            checked_add(checked_mul(hot_blocks, hot_slot_record_bytes, "hot slots"),
                    checked_mul(checked_mul(cells, layers, "cells"), cell_record_bytes, "cell records"), "metadata"),
            "metadata");
    if (!nvme) return checked_add(fixed, checked_mul(blocks, block_bytes, "history"), "RAM budget");
    i64 slot = must(addrmath::alignup(block_bytes, page_bytes), "interleaved stride");
    if (split) {
        fixed = checked_add(fixed, checked_mul(blocks, nvfp4_scale_block_bytes, "scale plane"), "metadata");
        slot = nvfp4_payload_stride;
    }
    // fixed < budget holds whenever there is at least one block, so no extra byte is needed
    return checked_add(fixed, checked_mul(blocks, slot + history_slot_record_bytes, "RAM slots"), "RAM budget");
}

inline store_plan plan_store(const store_input & in) {
    store_plan p;
    p.in = in;
    const bool nvme = in.nvme_budget > 0;
    if (in.layers <= 0 || in.cells <= 0 || in.block_rows <= 0 || in.row_bytes <= 0 || in.hot_blocks <= 0) {
        throw std::invalid_argument("invalid QSA host geometry");
    }
    if (in.split && (!nvme || in.block_rows != nvfp4_block_rows || in.row_bytes != nvfp4_row_bytes)) {
        throw std::invalid_argument("split NVFP4 planes require NVMe-backed NVFP4 rows of 576 B in 16-row blocks");
    }
    p.blocks_per_layer = must(addrmath::pages(in.cells, in.block_rows), "blocks per layer");
    p.blocks = checked_mul(p.blocks_per_layer, in.layers, "blocks");
    p.block_bytes = checked_mul(in.block_rows, in.row_bytes, "block bytes");
    p.staging_stride = must(addrmath::alignup(p.block_bytes, page_bytes), "staging stride");
    p.fixed_metadata_bytes = checked_add(checked_mul(p.blocks, block_record_bytes, "directory"),
            checked_add(checked_mul(in.hot_blocks, hot_slot_record_bytes, "hot slots"),
                    checked_mul(checked_mul(in.cells, in.layers, "cells"), cell_record_bytes, "cell records"),
                    "metadata"), "metadata");
    if (!nvme) {
        p.ram_stride = p.block_bytes; // dense RAM store: no page rounding, no slot records
        p.ram_slots = p.blocks;
        p.ram_history_bytes = checked_mul(p.blocks, p.block_bytes, "history");
        p.host_metadata_bytes = p.fixed_metadata_bytes;
        if (checked_add(p.ram_history_bytes, p.host_metadata_bytes, "RAM") > in.ram_budget) {
            throw std::invalid_argument("QSA host history budget exceeded: needs " +
                    std::to_string(checked_add(p.ram_history_bytes, p.host_metadata_bytes, "RAM")) +
                    " B, budget " + std::to_string(in.ram_budget) + " B");
        }
        p.all_ram_resident = true;
        p.ram_resident_tokens = in.cells;
        return p;
    }
    if (in.split) {
        p.payload_block_bytes = nvfp4_payload_block_bytes;
        p.scale_block_bytes = nvfp4_scale_block_bytes;
        p.ram_stride = nvfp4_payload_stride;   // RAM slots hold the payload plane only
        p.disk_stride = nvfp4_payload_stride;  // so do NVMe extents
        p.scale_plane_bytes = checked_mul(p.blocks, p.scale_block_bytes, "scale plane");
        p.fixed_metadata_bytes = checked_add(p.fixed_metadata_bytes, p.scale_plane_bytes, "metadata");
    } else {
        p.ram_stride = p.staging_stride;
        p.disk_stride = p.staging_stride;
    }
    if (p.fixed_metadata_bytes >= in.ram_budget) {
        throw std::invalid_argument("QSA host metadata exceeds the RAM history budget: needs " +
                std::to_string(p.fixed_metadata_bytes) + " B before any history, budget " +
                std::to_string(in.ram_budget) + " B");
    }
    const i64 slot_bytes = checked_add(p.ram_stride, history_slot_record_bytes, "slot");
    p.ram_slots = std::min(p.blocks, (in.ram_budget - p.fixed_metadata_bytes)/slot_bytes);
    if (!p.ram_slots) throw std::invalid_argument("QSA RAM history budget cannot hold one block");
    // RAM slot free/LRU lists use 32-bit links inside the 16-byte slot record.
    if (addrmath::inrange(p.ram_slots, 1, max_ram_slots) != 1) {
        throw std::invalid_argument("QSA RAM history holds more than 4,294,967,294 blocks (32-bit slot links)");
    }
    p.ram_history_bytes = checked_mul(p.ram_slots, p.ram_stride, "RAM history");
    p.host_metadata_bytes = checked_add(p.fixed_metadata_bytes,
            checked_mul(p.ram_slots, history_slot_record_bytes, "slot records"), "metadata");
    p.overflow_blocks = p.blocks - p.ram_slots;
    p.disk_required_bytes = checked_mul(p.overflow_blocks, p.disk_stride, "NVMe overflow");
    p.file_bytes = checked_mul(p.blocks, p.disk_stride, "NVMe file");
    p.all_ram_resident = p.overflow_blocks == 0;
    // Blocks of all layers fill in token order, so RAM covers this many tokens.
    p.ram_resident_tokens = std::min(in.cells, checked_mul(p.ram_slots/in.layers, in.block_rows, "resident tokens"));
    if (p.disk_required_bytes > in.nvme_budget) {
        throw std::invalid_argument("QSA NVMe budget cannot hold the historical overflow: needs " +
                std::to_string(p.disk_required_bytes) + " B for " + std::to_string(p.overflow_blocks) +
                " blocks, BEL_QSA_NVME_MIB gives " + std::to_string(in.nvme_budget) + " B");
    }

    // ---- addrmath audits (TI-Nspire functions) -----------------------------
    // Direct, unbuffered I/O: strides and extents are whole pages.
    require(addrmath::aligned(p.ram_stride, page_bytes), "RAM slot stride is page-aligned");
    require(addrmath::aligned(p.disk_stride, page_bytes), "NVMe extent stride is page-aligned");
    require(addrmath::aligned(p.file_bytes, page_bytes), "NVMe file size is page-aligned");
    // The on-disk record fits its extent, and neighbouring extents are disjoint.
    const i64 record = in.split ? p.payload_block_bytes : p.block_bytes;
    require(addrmath::inrange(must(addrmath::rend(0, record), "record end"), 0,
            must(addrmath::rend(0, p.disk_stride), "extent end")), "record fits its NVMe extent");
    require(addrmath::check_overlap(0, must(addrmath::rend(0, record), "record end"), p.disk_stride,
            must(addrmath::rend(p.disk_stride, record), "next record end")) == 0 ? 1 : 0,
            "adjacent NVMe extents are disjoint");
    // Last extent lies inside the file, and file offsets fit a signed 64-bit offset.
    const i64 last_off = checked_mul(p.blocks - 1, p.disk_stride, "last extent");
    require(addrmath::inrange(must(addrmath::rend(last_off, p.disk_stride), "last extent end"), 0,
            must(addrmath::rend(0, p.file_bytes), "file end")), "last NVMe extent inside the file");
    require(addrmath::fits(0, p.file_bytes, 63), "NVMe file offsets fit int64");
    // RAM budget map: metadata (+scale plane), slot records and slot payloads
    // are disjoint consecutive charges that end inside the budget.
    addrmath::range map[3];
    size_t n = 0;
    i64 at = 0;
    for (const i64 size : {p.fixed_metadata_bytes, checked_mul(p.ram_slots, history_slot_record_bytes, "slot records"),
                           p.ram_history_bytes}) {
        if (size <= 0) continue;
        map[n++] = {at, must(addrmath::rend(at, size), "budget region end")};
        at = checked_add(at, size, "budget map");
    }
    require(addrmath::mapcheck(map, n).first == 0 ? 1 : 0, "RAM budget charges do not overlap");
    require(addrmath::inrange(map[n - 1].hi, 0, must(addrmath::rend(0, in.ram_budget), "budget end")),
            "RAM charges end inside --kv-host-mib");
    return p;
}

inline void log_store_plan(const store_plan & p, const char * who) {
    if (!p.in.nvme_budget) {
        std::fprintf(stderr, "%s: KV page geometry: %lld layers x %lld cells, %lld blocks x %lld B dense RAM "
                "(%.2f MiB history + %.2f MiB metadata), all RAM-resident\n", who,
                (long long) p.in.layers, (long long) p.in.cells, (long long) p.blocks, (long long) p.ram_stride,
                mib(p.ram_history_bytes), mib(p.host_metadata_bytes));
        return;
    }
    std::fprintf(stderr, "%s: KV page geometry: %lld layers x %lld cells = %lld blocks; %s; RAM slot %lld B (%lld pages), "
            "NVMe extent %lld B, scale plane %.2f MiB resident\n", who,
            (long long) p.in.layers, (long long) p.in.cells, (long long) p.blocks,
            p.in.split ? "split planes (payload | scales)" : "interleaved",
            (long long) p.ram_stride, (long long) addrmath::pages(p.ram_stride, page_bytes),
            (long long) p.disk_stride, mib(p.scale_plane_bytes));
    std::fprintf(stderr, "%s: KV page geometry: RAM budget %.2f MiB holds %lld/%lld blocks (%.2f MiB slots + %.2f MiB metadata); %s",
            who, mib(p.in.ram_budget), (long long) p.ram_slots, (long long) p.blocks,
            mib(p.ram_history_bytes), mib(p.host_metadata_bytes),
            p.all_ram_resident ? "all history RAM-resident" : "history spills to NVMe after token ");
    if (!p.all_ram_resident) {
        std::fprintf(stderr, "%lld (%.2f MiB of %.2f MiB NVMe used at full context)",
                (long long) p.ram_resident_tokens, mib(p.disk_required_bytes), mib(p.in.nvme_budget));
    }
    const i64 full = ram_budget_all_resident(p.in.layers, p.in.cells, p.in.block_rows, p.in.row_bytes,
            p.in.hot_blocks, true, p.in.split);
    std::fprintf(stderr, "; all-RAM needs %.2f MiB\n", mib(full));
}

// ---- Qwen3.5-MoE host attention chunking -----------------------------------

inline constexpr i64 dense_max_cells = 65536;       // single-gather flash path for n_kv <= this
inline constexpr i64 tile_cap_cells = 131328;       // store tile workspace cap shared with qwen4exp
inline constexpr i64 cell_pad = 256;                // tile/cap padding (GGML_PAD 256)
inline constexpr i64 default_chunk_cells = 8192;    // the chunk size of the working 131,072-token launch
inline constexpr i64 max_f32_exact_cells = i64(1) << 24; // positions/cell ids are F32 aranges
// Graph nodes the chunked path adds, counted from qwen35moe.cpp build_layer_attn
// (79 per chunk at 2 KV heads); x1.25 margin applied in host_attn_graph_nodes.
inline constexpr i64 chunk_nodes_fixed = 12;
inline constexpr i64 chunk_nodes_per_head = 34;
inline constexpr i64 layer_nodes_fixed = 16;
inline constexpr i64 layer_nodes_per_head = 6;

// BEL_QSA_CHUNK_CELLS: cells per KV chunk above dense_max_cells. Fixed, not
// derived from n_ctx, so the attention workspace is the same at 131,072 and
// at 1,048,576 tokens; only the number of chunks grows.
inline i64 chunk_cells_setting() {
    const char * env = std::getenv("BEL_QSA_CHUNK_CELLS");
    if (!env || !*env) return default_chunk_cells;
    const std::string value(env);
    if (value.size() > 7 || value.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("BEL_QSA_CHUNK_CELLS must be a multiple of 256 from 256 to 131328");
    }
    const i64 c = std::stoll(value);
    if (addrmath::aligned(c, cell_pad) != 1 || addrmath::inrange(c, cell_pad, tile_cap_cells) != 1) {
        throw std::invalid_argument("BEL_QSA_CHUNK_CELLS must be a multiple of 256 from 256 to 131328");
    }
    return c;
}

struct attn_chunk_plan {
    bool dense = true;       // single gather + flash attention
    i64 chunk_cells = 0;
    i64 chunks = 0;
};

inline attn_chunk_plan plan_attn_chunks(i64 n_kv, i64 chunk_cells) {
    if (addrmath::inrange(n_kv, 1, max_f32_exact_cells) != 1) {
        throw std::invalid_argument("Qwen3.5-MoE host attention supports 1 to 16,777,216 KV cells (F32 positions)");
    }
    attn_chunk_plan c;
    c.dense = addrmath::inrange(n_kv, 1, dense_max_cells) == 1;
    c.chunk_cells = c.dense ? must(addrmath::alignup(n_kv, cell_pad), "dense cap") : chunk_cells;
    c.chunks = c.dense ? 1 : must(addrmath::pages(n_kv, chunk_cells), "chunk count");
    return c;
}

// Store tile workspace for Qwen3.5-MoE: the largest gather either path makes.
inline i64 qwen35_tile_rows(i64 kv_size, i64 chunk_cells) {
    const i64 widest = std::max(std::min(kv_size, dense_max_cells), std::min(kv_size, chunk_cells));
    return must(addrmath::alignup(widest, cell_pad), "tile rows");
}

inline i64 host_attn_graph_nodes(i64 n_ctx, i64 attn_layers, i64 n_head_kv, i64 chunk_cells) {
    if (n_ctx <= dense_max_cells) return 0;
    const i64 chunks = must(addrmath::pages(n_ctx, chunk_cells), "chunk count");
    const i64 per_chunk = chunk_nodes_fixed + chunk_nodes_per_head*n_head_kv;
    const i64 per_layer = checked_add(layer_nodes_fixed + layer_nodes_per_head*n_head_kv,
            checked_mul(chunks, per_chunk, "chunk nodes"), "layer nodes");
    const i64 nodes = checked_mul(attn_layers, per_layer, "graph nodes");
    return checked_add(nodes, nodes/4, "graph nodes");
}

} // namespace geometry
} // namespace qsa_host
