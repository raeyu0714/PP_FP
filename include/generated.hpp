#pragma once
#include "solver.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <ostream>
#include <stdexcept>

namespace pp::generated {
inline constexpr unsigned seed = 42;
inline constexpr int fp64_limit = 20;
using Site = std::array<int,3>;

inline std::uint64_t hash(std::uint64_t i) {
    // Stateless indexed SplitMix64, independent of mode and OpenMP schedule.
    i += 0x9e3779b97f4a7c15ULL + seed;
    i = (i ^ (i >> 30)) * 0xbf58476d1ce4e5b9ULL;
    i = (i ^ (i >> 27)) * 0x94d049bb133111ebULL;
    return i ^ (i >> 31);
}
inline std::array<float,2> value(Shape s,int x,int y,std::size_t i) {
    const auto key=hash(i);
    const float a=float((key>>54)&1023u) * (1.f/1024.f);
    const float b=float(key&1023u) * (1.f/1024.f);
    // Noise throughout both fields, plus a seeded reaction column crossing
    // every Z partition. Both fields also vary on fixed physical faces.
    const bool reactive=std::abs(x-s.nx/2)<std::max(1,s.nx/10)
                      &&std::abs(y-s.ny/2)<std::max(1,s.ny/10);
    return reactive?std::array<float,2>{.48f+.08f*a,.24f+.04f*b}
                   :std::array<float,2>{.92f+.07f*a,.008f+.03f*b};
}
inline void fill(Shape s,std::vector<float>& state) {
    const auto n=volume(s);
    #pragma omp parallel for schedule(static) if(n>=32768)
    for(std::int64_t row=0;row<std::int64_t(s.ny)*s.nz;++row) {
        const int y=int(row%s.ny);
        const auto base=std::size_t(row)*s.nx;
        #pragma omp simd
        for(int x=0;x<s.nx;++x) {
            const auto v=value(s,x,y,base+x);
            state[base+x]=v[0]; state[n+base+x]=v[1];
        }
    }
}
inline std::size_t offset(Shape s,Site q) {
    return std::size_t(q[2])*plane(s)+std::size_t(q[1])*s.nx+q[0];
}
inline bool edge(Shape s,Site q) {
    return q[0]==0||q[0]==s.nx-1||q[1]==0||q[1]==s.ny-1||q[2]==0||q[2]==s.nz-1;
}
inline void add(std::vector<Site>& sites,Site q) {
    if(std::find(sites.begin(),sites.end(),q)==sites.end()) sites.push_back(q);
}
inline void seam_sites(std::vector<Site>& sites,Shape s,int cut) {
    if(!cut)return;
    for(int delta=-1;delta<=2;++delta) {
        const int z=int(std::clamp(std::int64_t(cut)+delta,std::int64_t(1),std::int64_t(s.nz-2)));
        add(sites,{s.nx/2,s.ny/2,z});
        add(sites,{std::min(s.nx-2,s.nx/2+std::max(1,s.nx/9)),s.ny/2,z});
    }
}
inline std::vector<Site> common_sites(Shape s,int cut) {
    const int x=s.nx/2,y=s.ny/2,z=s.nz/2;
    std::vector<Site> sites;
    add(sites,{0,y,z}); add(sites,{s.nx-1,y,z});
    add(sites,{x,0,z}); add(sites,{x,s.ny-1,z});
    add(sites,{x,y,0}); add(sites,{x,y,s.nz-1});
    add(sites,{0,0,0}); add(sites,{s.nx-1,s.ny-1,s.nz-1});
    add(sites,{1,1,1}); add(sites,{s.nx-2,s.ny-2,s.nz-2});
    for(int iz=1;iz<=3;++iz) {
        const int gz=int(std::int64_t(s.nz-1)*iz/4);
        const int zi=std::clamp(gz,1,s.nz-2);
        add(sites,{x,y,zi});
        add(sites,{std::max(1,x/2),std::max(1,y/2),zi});
    }
    seam_sites(sites,s,cut);
    return sites;
}

// A radius-t dependency cone covers a site after t 7-point steps. Allocate a
// clipped cube (at most 41^3 cells), use immutable initial values on actual
// fixed faces, and shrink the region at each step. Synthetic edges are used
// at generation 0 only; no external exchange is needed for the reference.
inline std::array<double,2> local_reference(Shape s,Site q) {
    const auto exact=value(s,q[0],q[1],offset(s,q));
    if(s.steps==0||edge(s,q))return {exact[0],exact[1]};
    const std::array<int,3> last{s.nx-1,s.ny-1,s.nz-1};
    std::array<int,3> low{},high{};
    const auto upper=[](int center,int bound,int radius){return center+std::min(radius,bound-center);};
    for(int d=0;d<3;++d) {
        low[d]=std::max(0,q[d]-s.steps);
        high[d]=upper(q[d],last[d],s.steps);
    }
    const Shape box{high[0]-low[0]+1,high[1]-low[1]+1,high[2]-low[2]+1,0};
    const auto p=plane(box),n=volume(box);
    std::vector<double> work(2*n);
    auto index=[&](int x,int y,int z){return offset(box,{x-low[0],y-low[1],z-low[2]});};
    for(int z=low[2];z<=high[2];++z)for(int y=low[1];y<=high[1];++y)for(int x=low[0];x<=high[0];++x) {
        const auto i=index(x,y,z);
        const auto v=value(s,x,y,offset(s,{x,y,z}));
        work[i]=v[0];work[n+i]=v[1];
    }
    auto next=work;
    auto lap=[&](const double* a,std::size_t i) {
        return a[i-1]+a[i+1]+a[i-box.nx]+a[i+box.nx]+a[i-p]+a[i+p]-6.*a[i];
    };
    for(int r=s.steps-1;r>=0;--r) {
        const auto* u=work.data();const auto* v=u+n;
        for(int z=std::max(1,q[2]-r);z<=upper(q[2],last[2]-1,r);++z)
        for(int y=std::max(1,q[1]-r);y<=upper(q[1],last[1]-1,r);++y)
        for(int x=std::max(1,q[0]-r);x<=upper(q[0],last[0]-1,r);++x) {
            const auto i=index(x,y,z);
            const double reaction=u[i]*v[i]*v[i];
            next[i]=u[i]+.16*lap(u,i)-reaction+.035*(1.-u[i]);
            next[n+i]=v[i]+.08*lap(v,i)+reaction-(.035+.062)*v[i];
        }
        work.swap(next);
    }
    const auto i=index(q[0],q[1],q[2]);
    return {work[i],work[n+i]};
}

inline void validate(std::ostream& out,Shape s,const std::vector<float>& state,const Result& r,int planned_cut) {
    const bool short_run=s.steps<=fp64_limit;
    const int seam=r.first?r.first:r.ooc_tail;
    const auto common=common_sites(s,planned_cut);
    auto all=common;
    seam_sites(all,s,seam);
    seam_sites(all,s,r.dynamic_cpu_sample);
    const auto n=volume(s);
    double max_error=0,max_ratio=0;
    for(const auto q:all) {
        const auto i=offset(s,q);
        const bool fixed=edge(s,q)||s.steps==0;
        std::array<double,2> ref{};
        if(fixed||short_run)ref=local_reference(s,q);
        for(int f=0;f<2;++f) {
            const double actual=state[i+f*n];
            const auto where=std::to_string(q[0])+":"+std::to_string(q[1])+":"+std::to_string(q[2])
                            +" field "+(f?"V":"U");
            if(!std::isfinite(actual)||actual<-.1||actual>2.)
                throw std::runtime_error("generated validation: nonfinite or out-of-range spot at "+where);
            if(fixed&&actual!=ref[f])
                throw std::runtime_error("generated validation: changed fixed spot at "+where);
            if(short_run) {
                const double error=std::abs(actual-ref[f]),ratio=error/(2e-6+2e-5*std::abs(ref[f]));
                if(ratio>1.)throw std::runtime_error("generated validation: FP64 spot mismatch at "+where);
                max_error=std::max(max_error,error);max_ratio=std::max(max_ratio,ratio);
            }
        }
    }
    out<<"GENERATED=1\nGENERATED_SEED="<<seed
       <<"\nVALIDATION="<<(short_run?"fp64_spots":"finite_spots")
       <<"\nVALIDATION_SPOTS="<<all.size()<<"\nVALIDATION_SEAM_Z="<<seam
       <<'\n'<<std::defaultfloat<<std::setprecision(std::numeric_limits<float>::max_digits10)
       <<"VALIDATION_MAX_ABS="<<max_error<<"\nVALIDATION_MAX_RATIO="<<max_ratio
       <<"\nVALIDATION_VALUES=";
    bool sep=false;
    for(const auto q:common) {
        const auto i=offset(s,q);
        if(sep)out<<';';
        out<<q[0]<<':'<<q[1]<<':'<<q[2]<<':'<<state[i]<<':'<<state[n+i];
        sep=true;
    }
    out<<'\n';
}
} // namespace pp::generated
