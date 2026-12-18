#pragma once
#include "solver.hpp"
#include <algorithm>
#include <stdexcept>

namespace pp {
// Conservative dispatch for the tested two-core GPU platform. No CPU
// stencil work is selected until it has a robust advantage over staging.
struct AutoTailPlan {
    bool resident;
    int tile, depth, copy_threads;
    long double payload_plane_pairs;
};

// Count U+V plane pairs moved by GPU-only tail: initial upload, final
// gather, and each epoch's host-side halo uploads and owned downloads.
// Each first tile has a single physical left halo; the last gets its
// remaining right halo from the resident device buffer, not host.
inline long double auto_tail_payload(int resident,int k,int count,int steps,int depth) {
    const auto epoch=[&](int t) {return 2.0L*k+1+2.0L*t*(count-1);};
    return 2.0L*resident-depth+(steps/depth)*epoch(depth)
           +(steps%depth?epoch(steps%depth):0);
}

inline AutoTailPlan auto_tail_plan(Shape s,std::size_t cap,int depth,int host_cores) {
    const auto bytes=plane(s)*sizeof(float);
    const int budget=int(std::min(cap/(4*bytes),std::size_t(s.nz)));
    if(budget>=s.nz) return {true,0,depth,0,2.0L*s.nz};
    if(budget<6) throw std::invalid_argument("team-auto requires >=6 double-buffered planes for spill");
    depth=depth==2&&s.steps>=2&&budget>=10?2:1;
    const int min_res=depth+2, slots=budget>=min_res+6*depth?2:1;
    // Same memory geometry as team_tail. Search powers of two, with the
    // previously screened 32-plane ceiling, and respect capacity/pinned staging.
    const int limit=std::min(std::max(depth,budget/16),
        std::max(depth,int(std::min<std::size_t>(32,(std::size_t(1)<<30)/(2*bytes)))));
    AutoTailPlan best{false,0,depth,host_cores>=2?2:1,0};
    for(int tile=depth;tile<=limit;tile*=2) {
        const int resident=budget-slots*(tile+2*depth);
        if(resident<min_res)continue;
        const int k=s.nz-resident+depth-1,count=1+(k-1)/tile;
        const auto cost=auto_tail_payload(resident,k,count,s.steps,depth);
        if(!best.tile||cost<best.payload_plane_pairs)
            best={false,tile,depth,best.copy_threads,cost};
    }
    if(!best.tile)throw std::logic_error("team-auto could not find a feasible spill tile");
    return best;
}
}
