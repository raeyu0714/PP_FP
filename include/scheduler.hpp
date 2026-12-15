#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
namespace pp {
struct Shape { int nx, ny, nz, steps; };
struct Rates { double cpu_points_ms, gpu_points_ms, h2d_bytes_ms, d2h_bytes_ms, launch_ms; };
struct SplitCost { long double cpu_ms, gpu_ms; };
inline bool valid_inputs(Shape s, Rates r) {
    auto positive=[](double x){return std::isfinite(x)&&x>0;};
    return s.nx>=3&&s.ny>=3&&s.nz>=4&&s.steps>0&&positive(r.cpu_points_ms)&&positive(r.gpu_points_ms)
        &&positive(r.h2d_bytes_ms)&&positive(r.d2h_bytes_ms)&&std::isfinite(r.launch_ms)&&r.launch_ms>=0;
}
inline SplitCost split_cost_per_step(Shape s,Rates r,int k) {
    if(!valid_inputs(s,r)||k<1||k>s.nz-3) {
        auto inf=std::numeric_limits<long double>::infinity(); return {inf,inf};
    }
    const long double g=s.nz-2-k, p=static_cast<long double>(s.nx-2)*(s.ny-2);
    const long double b=2*sizeof(float)*static_cast<long double>(s.nx)*s.ny;
    return {p*k/r.cpu_points_ms,p*g/r.gpu_points_ms+b*(g+2)/r.h2d_bytes_ms+b*g/r.d2h_bytes_ms+r.launch_ms};
}
// CPU cost rises and GPU cost falls as the split moves, so only the crossing and its predecessor can win.
inline int choose_cpu_planes(Shape s,Rates r) {
    if(!valid_inputs(s,r))return 0;
    int lo=1,hi=s.nz-3;
    while(lo<hi) {
        int mid=lo+(hi-lo)/2;
        auto c=split_cost_per_step(s,r,mid);
        if(c.cpu_ms>=c.gpu_ms) hi=mid; else lo=mid+1;
    }
    if(lo==1)return lo;
    auto a=split_cost_per_step(s,r,lo-1),b=split_cost_per_step(s,r,lo);
    return std::max(a.cpu_ms,a.gpu_ms)<=std::max(b.cpu_ms,b.gpu_ms)?lo-1:lo;
}
}
