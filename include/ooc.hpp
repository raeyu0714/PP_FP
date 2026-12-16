#pragma once
#include "solver.hpp"
#include <charconv>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace pp {
inline std::size_t ooc_budget(const char* value) {
    if (!value) return std::size_t{64} << 20;
    std::size_t bytes = 0;
    const auto end = value + std::strlen(value);
    const auto parsed = std::from_chars(value, end, bytes);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !bytes)
        throw std::invalid_argument("PPFP_OOC_BYTES must be a positive integer byte count");
    return bytes;
}

struct SlabPlan {
    int core;                 // max interior planes, not including either halo
    std::size_t device_bytes; // both device buffers, each containing U and V
};

// The caller has already checked dimensions and volume against the I/O size limit.
inline SlabPlan ooc_plan(Shape s, std::size_t cap) {
    const std::size_t per_z = 4 * sizeof(float) * plane(s);
    const auto depth = std::min(cap / per_z, std::size_t(s.nz));
    if (depth < 3)
        throw std::invalid_argument("PPFP_OOC_BYTES too small for one core plane and two halos; need "
                                    + std::to_string(3 * per_z) + " bytes");
    const int core = int(depth) - 2;
    const auto count = 1 + (s.nz - 3) / core;
    // Check the larger traffic counter (uploads include duplicated halos).
    if (s.steps && (s.nz - 2 + 2ULL * count) >
            std::numeric_limits<unsigned long long>::max() / (per_z / 2) / s.steps)
        throw std::overflow_error("gpu-ooc transfer byte count would overflow");
    return {core, depth * per_z};
}

// Each callback must finish writing its disjoint core to next before returning.
// No callback may read next: crossing a slab seam must still read generation t.
template<class Transfer>
void ooc_step(Shape s, SlabPlan plan, const float* state, float* next, Transfer transfer) {
    const auto p = plane(s), n = volume(s);
    for (int first = 1; first < s.nz - 1; ) {
        const int core = std::min(plan.core, s.nz - 1 - first);
        const Shape local{s.nx, s.ny, core + 2, 1};
        const auto start = p * (first - 1);
        transfer(local, state + start, state + n + start,
                 next + start + p, next + n + start + p);
        first += core;
    }
}
}
