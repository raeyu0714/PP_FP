#pragma once
#include "scheduler.hpp"
#include <chrono>
#include <cstddef>
#include <vector>
#include <string>
namespace pp {
using Clock=std::chrono::steady_clock;
inline double since(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
inline std::size_t plane(Shape s) { return std::size_t(s.nx)*s.ny; }
inline std::size_t volume(Shape s) { return plane(s)*s.nz; }
void cpu_step(Shape s, const float* in, float* out, int lo, int hi);
struct Result {
    double ms=0, pack=0, h2d=0, kernel=0, d2h=0, cpu=0, wait=0, commit=0, select=0;
    double halo_copy=0, halo_wait=0, gpu_halo_gap=0, cpu_interior=0, cpu_edge=0, gpu_interior=0, gpu_edge=0;
    unsigned long long halo_bytes=0,point_bytes=0,cpu_point_updates=0,gpu_point_updates=0;
    std::size_t ooc_cap=0,ooc_device=0;
    unsigned long long ooc_slabs=0,ooc_h2d=0,ooc_d2h=0;
    int ooc_core=0, ooc_tail=0;
    int team_t=0;
    double ready_ms=0, team_setup_ms=0, team_gather_ms=0;
    std::size_t cuda_free=0,cuda_total=0;
    int first=0,last=0,changes=0;
    long long cpu_plane_updates=0,gpu_plane_updates=0;
};
Result solve_cuda(Shape s,const std::string& mode,std::vector<float>& state,int fixed);
}
