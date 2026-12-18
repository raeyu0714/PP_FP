#include "solver.hpp"
#include "ooc.hpp"
#include "tail_cpu.hpp"
#include "tail_auto.hpp"
#include <cstdlib>
#include <cuda_runtime.h>
#ifdef PPFP_UPSTREAM_GPU
#include "gpu_dispatch.hpp"
#include "z_streaming.hpp"
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <exception>
#include <omp.h>
#include <thread>
#if defined(__linux__)
#include <sched.h>
#endif
#endif
#include <algorithm>
#include <cstring>
#include <cstdint>
#if defined(__linux__)
#include <unistd.h>
#endif
#include <stdexcept>
#include <utility>

namespace pp {
namespace {
void check(cudaError_t status,const char* operation) {
    if(status!=cudaSuccess) throw std::runtime_error(std::string(operation)+": "+cudaGetErrorString(status));
}
#define CUDA(call) check((call),#call)
struct Device {
    float* p=nullptr;
    explicit Device(std::size_t n){ CUDA(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(float))); }
    ~Device(){ cudaFree(p); }
    Device(const Device&)=delete;
};
struct Pinned {
    float* p=nullptr;
    explicit Pinned(std::size_t n){ if(n) CUDA(cudaMallocHost(reinterpret_cast<void**>(&p),n*sizeof(float))); }
    ~Pinned(){ if(p) cudaFreeHost(p); }
    Pinned(const Pinned&)=delete;
};
struct Stream {
    cudaStream_t s{};
    Stream(){ CUDA(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking)); }
    ~Stream(){ cudaStreamSynchronize(s); cudaStreamDestroy(s); }
    Stream(const Stream&)=delete;
};
struct Event {
    cudaEvent_t e{};
    Event(){ CUDA(cudaEventCreate(&e)); }
    ~Event(){ cudaEventDestroy(e); }
    Event(const Event&)=delete;
    void record(const Stream& s){ CUDA(cudaEventRecord(e,s.s)); }
};
double elapsed(const Event& a,const Event& b) {
    float ms{}; CUDA(cudaEventElapsedTime(&ms,a.e,b.e)); return ms;
}
// The interior Z range is implicit: local plane zero and the last local plane are read-only halos.
// The XY faces in core planes are copied verbatim so D2H may safely copy whole planes.
template<bool SkipPoint>
__global__ void update_cuda(const float* in,float* out,int nx,int ny,int lo,int hi,std::size_t p,std::size_t n,std::size_t skip) {
    const auto xi=static_cast<unsigned long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    const auto yi=static_cast<unsigned long long>(blockIdx.y)*blockDim.y+threadIdx.y;
    if(xi>=static_cast<unsigned>(nx)||yi>=static_cast<unsigned>(ny))return;
    const auto x=static_cast<std::size_t>(xi),y=static_cast<std::size_t>(yi);
    const float* u=in; const float* v=in+n;
    for(unsigned long long z=static_cast<unsigned long long>(blockIdx.z)+lo;z<static_cast<unsigned>(hi);z+=gridDim.z) {
        const std::size_t i=static_cast<std::size_t>(z)*p+y*nx+x;
        if constexpr(SkipPoint) { if(i==skip)continue; }
        const float a=u[i],b=v[i];
        if(x==0||x==static_cast<unsigned>(nx-1)||y==0||y==static_cast<unsigned>(ny-1)) {
            out[i]=a;out[i+n]=b;continue;
        }
        const float q=a*b*b;
        const float lu=(u[i-1]+u[i+1]-2.f*a)+(u[i-nx]+u[i+nx]-2.f*a)+(u[i-p]+u[i+p]-2.f*a);
        const float lv=(v[i-1]+v[i+1]-2.f*b)+(v[i-nx]+v[i+nx]-2.f*b)+(v[i-p]+v[i+p]-2.f*b);
        out[i]=a+(.16f*lu+(.035f*(1.f-a)-q));
        out[i+n]=b+(.08f*lv+(q-(.035f+.062f)*b));
    }
}
template<bool SkipPoint=false>
void launch_range(const float* in,float* out,Shape s,const Stream& stream,int lo,int hi,std::size_t skip=0) {
    if(lo>=hi)return;
    const auto yblocks=(static_cast<unsigned>(s.ny)+3)/4;
    if(yblocks>65535)throw std::runtime_error("NY exceeds CUDA grid limit for this kernel");
    const dim3 blocks((static_cast<unsigned>(s.nx)+31)/32,yblocks,
                      std::min(static_cast<unsigned>(hi-lo),65535u));
    update_cuda<SkipPoint><<<blocks,dim3(32,4),0,stream.s>>>(in,out,s.nx,s.ny,lo,hi,plane(s),volume(s),skip);
    CUDA(cudaGetLastError());
}
void launch(const float* in,float* out,Shape s,const Stream& stream) {
    launch_range(in,out,s,stream,1,s.nz-1);
}
Result resident(Shape s,std::vector<float>& state,bool measure_team_phases=false) {
    const auto setup=measure_team_phases?Clock::now():Clock::time_point{};
    const std::size_t count=state.size(),bytes=count*sizeof(float);
    Device a(count),b(count);
    Event begin,end;
    Stream st;
    CUDA(cudaMemcpyAsync(a.p,state.data(),bytes,cudaMemcpyHostToDevice,st.s));
    CUDA(cudaMemcpyAsync(b.p,a.p,bytes,cudaMemcpyDeviceToDevice,st.s));
    CUDA(cudaStreamSynchronize(st.s));
    auto* in=a.p; auto* out=b.p;
    Result r;
    const auto start=Clock::now();
    if(measure_team_phases) r.team_setup_ms=std::chrono::duration<double,std::milli>(start-setup).count();
    begin.record(st);
    for(int j=0;j<s.steps;++j){ launch(in,out,s,st); std::swap(in,out); }
    end.record(st);
    CUDA(cudaStreamSynchronize(st.s));
    r.ms=since(start);r.kernel=elapsed(begin,end);
    r.gpu_plane_updates=static_cast<long long>(s.nz-2)*s.steps;
    const auto gather=measure_team_phases?Clock::now():Clock::time_point{};
    CUDA(cudaMemcpy(state.data(),in,bytes,cudaMemcpyDeviceToHost));
    if(measure_team_phases) r.team_gather_ms=since(gather);
    return r;
}
// Serial, single-stream, pageable staging baseline. The host owns both generations;
// the GPU executes every update using the exact same kernel as resident().
Result gpu_ooc(Shape s,std::vector<float>& state) {
    Result r;
    r.ooc_cap=ooc_budget(std::getenv("PPFP_OOC_BYTES"));
    if(!s.steps)return r;
    if(s.ny>4*65535)throw std::runtime_error("NY exceeds CUDA grid limit for this kernel");
    const auto plan=ooc_plan(s,r.ooc_cap);
    r.ooc_core=plan.core;
    r.ooc_device=plan.device_bytes;
    std::size_t free_bytes=0,total_bytes=0;
    CUDA(cudaMemGetInfo(&free_bytes,&total_bytes));
    if(plan.device_bytes>free_bytes)
        throw std::runtime_error("gpu-ooc slab buffers exceed free device memory; lower PPFP_OOC_BYTES");
    const auto count=plan.device_bytes/(2*sizeof(float));
    Device in(count),out(count);
    auto next=state; // initialize both physical Z faces once, for either step parity
    Event e0,e1,e2,e3;
    Stream st;
    const auto begin=Clock::now();
    for(int step=0;step<s.steps;++step) {
        ooc_step(s,plan,state.data(),next.data(),
            [&](Shape local,const float* u,const float* v,float* next_u,float* next_v) {
                // Recompute the field stride for the (possibly shorter) final slab.
                const auto p=plane(local),m=volume(local);
                const auto input_bytes=m*sizeof(float),core_bytes=(m-2*p)*sizeof(float);
                e0.record(st);
                CUDA(cudaMemcpyAsync(in.p,u,input_bytes,cudaMemcpyHostToDevice,st.s));
                CUDA(cudaMemcpyAsync(in.p+m,v,input_bytes,cudaMemcpyHostToDevice,st.s));
                e1.record(st);
                launch(in.p,out.p,local,st);
                e2.record(st);
                CUDA(cudaMemcpyAsync(next_u,out.p+p,core_bytes,cudaMemcpyDeviceToHost,st.s));
                CUDA(cudaMemcpyAsync(next_v,out.p+m+p,core_bytes,cudaMemcpyDeviceToHost,st.s));
                e3.record(st);
                const auto wait=Clock::now();
                CUDA(cudaStreamSynchronize(st.s));
                r.wait+=since(wait);
                r.h2d+=elapsed(e0,e1);
                r.kernel+=elapsed(e1,e2);
                r.d2h+=elapsed(e2,e3);
                r.ooc_h2d+=2*input_bytes;
                r.ooc_d2h+=2*core_bytes;
                ++r.ooc_slabs;
                r.gpu_plane_updates+=local.nz-2;
            });
        state.swap(next);
    }
    r.ms=since(begin);
    return r;
}
Result resident_point_control(Shape s,std::vector<float>& state,bool sync_each_step) {
    const std::size_t count=state.size(),bytes=count*sizeof(float),sentinel=volume(s);
    Device a(count),b(count);
    Stream stream;
    auto* in=a.p; auto* out=b.p;
    CUDA(cudaMemcpyAsync(in,state.data(),bytes,cudaMemcpyHostToDevice,stream.s));
    CUDA(cudaMemcpyAsync(out,in,bytes,cudaMemcpyDeviceToDevice,stream.s));
    CUDA(cudaStreamSynchronize(stream.s));
    Result r;
    const auto begin=Clock::now();
    for(int step=0;step<s.steps;++step) {
        // Same compiled SkipPoint=true kernel as Hybrid. No valid cell has index volume(s).
        launch_range<true>(in,out,s,stream,1,s.nz-1,sentinel);
        if(sync_each_step) {
            const auto wait=Clock::now();
            CUDA(cudaStreamSynchronize(stream.s));
            r.wait+=since(wait);
        }
        std::swap(in,out);
    }
    if(!sync_each_step) {
        const auto wait=Clock::now();
        CUDA(cudaStreamSynchronize(stream.s));
        r.wait+=since(wait);
    }
    r.ms=since(begin);
    r.gpu_point_updates=static_cast<unsigned long long>(s.nx-2)*(s.ny-2)*(s.nz-2)*s.steps;
    CUDA(cudaMemcpy(state.data(),in,bytes,cudaMemcpyDeviceToHost));
    return r;
}
__global__ void gather_point_neighbors(const float* state,float* packed,std::size_t i,
                                       std::size_t n,std::size_t x,std::size_t p) {
    const unsigned t=threadIdx.x;
    if(t>=12)return;
    const unsigned which=t%6;
    const std::size_t stride=which<2?1:(which<4?x:p);
    packed[t]=state[(t/6)*n+(which%2?i+stride:i-stride)];
}
Result resident_one_point(Shape s,std::vector<float>& state) {
    const auto p=plane(s),n=volume(s);
    const std::size_t i=std::size_t(s.nz/2)*p+std::size_t(s.ny/2)*s.nx+(s.nx/2);
    const std::size_t bytes=state.size()*sizeof(float);
    Device a(state.size()),b(state.size()),gathered(12);
    Pinned exchanges(14);
    Stream stream;
    float* neighbors=exchanges.p;
    float* update=neighbors+12;
    const std::size_t x=s.nx;
    const std::size_t ids[]={i-1,i+1,i-x,i+x,i-p,i+p};
    for(unsigned j=0;j<6;++j){neighbors[j]=state[ids[j]];neighbors[j+6]=state[ids[j]+n];}
    float u=state[i],v=state[n+i];
    auto *in=a.p,*out=b.p;
    CUDA(cudaMemcpyAsync(in,state.data(),bytes,cudaMemcpyHostToDevice,stream.s));
    CUDA(cudaMemcpyAsync(out,in,bytes,cudaMemcpyDeviceToDevice,stream.s));
    CUDA(cudaStreamSynchronize(stream.s));
    Result r;
    const auto begin=Clock::now();
    for(int step=0;step<s.steps;++step) {
        // GPU reads the old CPU-owned value, already published by the previous iteration.
        launch_range<true>(in,out,s,stream,1,s.nz-1,i);
        if(step+1<s.steps) {
            gather_point_neighbors<<<1,32,0,stream.s>>>(out,gathered.p,i,n,x,p);
            CUDA(cudaGetLastError());
        }
        const auto tick=Clock::now();
        auto lap=[&](const float* a,float c) {
            return (a[0]+a[1]-2.f*c)+(a[2]+a[3]-2.f*c)+(a[4]+a[5]-2.f*c);
        };
        const float q=u*v*v;
        update[0]=u+(.16f*lap(neighbors,u)+(.035f*(1.f-u)-q));
        update[1]=v+(.08f*lap(neighbors+6,v)+(q-(.035f+.062f)*v));
        u=update[0];v=update[1];
        r.cpu+=since(tick);
        CUDA(cudaMemcpyAsync(out+i,update,sizeof(float),cudaMemcpyHostToDevice,stream.s));
        CUDA(cudaMemcpyAsync(out+n+i,update+1,sizeof(float),cudaMemcpyHostToDevice,stream.s));
        if(step+1<s.steps) {
            CUDA(cudaMemcpyAsync(neighbors,gathered.p,12*sizeof(float),cudaMemcpyDeviceToHost,stream.s));
        }
        // A later generation needs the new CPU point and its new GPU neighbors.
        const auto wait=Clock::now();
        CUDA(cudaStreamSynchronize(stream.s));
        r.wait+=since(wait);
        std::swap(in,out);
    }
    r.ms=since(begin);
    r.cpu_point_updates=s.steps;
    r.gpu_point_updates=(static_cast<unsigned long long>(s.nx-2)*(s.ny-2)*(s.nz-2)-1)*s.steps;
    r.point_bytes=8ULL*s.steps+48ULL*(s.steps-1);
    CUDA(cudaMemcpy(state.data(),in,bytes,cudaMemcpyDeviceToHost));
    return r;
}
struct HaloPages {
    std::vector<void*> active;
    HaloPages()=default;
    HaloPages(const HaloPages&)=delete;
    ~HaloPages(){ for(auto it=active.rbegin();it!=active.rend();++it) cudaHostUnregister(*it); }
    void unpin_all() {
        while(!active.empty()) {
            CUDA(cudaHostUnregister(active.back()));
            active.pop_back();
        }
    }

    void pin_seams(float* a,float* b,std::size_t field,std::size_t p,int k) {
#if defined(__linux__)
        const long page_query=sysconf(_SC_PAGESIZE);
        if(page_query<=0)throw std::runtime_error("cannot determine host page size");
        const auto page=static_cast<std::uintptr_t>(page_query);
        using Span=std::pair<std::uintptr_t,std::uintptr_t>;
        std::vector<Span> pages;
        for(float* generation:{a,b}) for(std::size_t offset:{std::size_t(0),field}) {
            // Adjacent planes: CPU's last plane (send) and the GPU halo in the CPU buffer (receive).
            const auto begin=reinterpret_cast<std::uintptr_t>(generation+offset+p*k);
            const auto end=begin+2*p*sizeof(float);
            pages.emplace_back(begin-begin%page,end+(page-end%page)%page);
        }
        std::sort(pages.begin(),pages.end());
        std::vector<Span> merged;
        for(auto range:pages) {
            if(!merged.empty()&&range.first<=merged.back().second)
                merged.back().second=std::max(merged.back().second,range.second);
            else merged.push_back(range);
        }
        active.reserve(merged.size());
        for(auto range:merged) {
            auto* ptr=reinterpret_cast<void*>(range.first);
            CUDA(cudaHostRegister(ptr,range.second-range.first,cudaHostRegisterDefault));
            active.push_back(ptr);
        }
#else
        (void)a; (void)b; (void)field; (void)p; (void)k;
        throw std::runtime_error("halo-direct requires Linux page registration");
#endif
    }
};
enum class HaloMode { Sync, Overlap, Early, Direct };
Result resident_halo(Shape s,std::vector<float>& state,int k,HaloMode mode) {
    const std::size_t p=plane(s),n=volume(s),b=p*sizeof(float);
    const Shape local{s.nx,s.ny,s.nz-k,1};
    const std::size_t m=volume(local);
    Device a(2*m),d(2*m);
    const bool overlap=mode!=HaloMode::Sync;
    const bool direct=mode==HaloMode::Direct;
    const bool early=mode==HaloMode::Early||direct;
    auto next=state;
    HaloPages pages;
    Pinned send(direct?0:2*p),recv(direct?0:2*p);
    Event c0,c1,g0,g1,g2,g3;
    // Streams are destroyed before registered pages and vectors, including on exceptions.
    Stream copy,compute;
    auto* in=a.p; auto* out=d.p;
    // Pack directly into persistent device buffers once. Local z=0 maps to global z=k (CPU halo).
    CUDA(cudaMemcpy(in,state.data()+p*k,m*sizeof(float),cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(in+m,state.data()+n+p*k,m*sizeof(float),cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(out,in,2*m*sizeof(float),cudaMemcpyDeviceToDevice));
    CUDA(cudaDeviceSynchronize());
    // A single CUDA transfer cannot span both registered and unregistered host pages.
    // Upload the whole slab before pinning only the seam pages for per-step copies.
    if(direct)pages.pin_seams(state.data(),next.data(),n,p,k);
    Result r;
    r.first=r.last=k;
    const auto begin=Clock::now();
    for(int step=0;step<s.steps;++step) {
        auto gpu_inside=[&] {
            g0.record(compute);
            launch_range(in,out,local,compute,2,local.nz-1);
            g1.record(compute);
        };
        // Interior never reads the incoming local plane zero. Enqueue it before any host memcpy.
        if(early)gpu_inside();
        auto tick=Clock::now();
        const float* from_u=state.data()+p*k;
        const float* from_v=state.data()+n+p*k;
        float* to_u=state.data()+p*(k+1);
        float* to_v=state.data()+n+p*(k+1);
        if(!direct) {
            std::memcpy(send.p,from_u,b);
            std::memcpy(send.p+p,from_v,b);
            r.pack+=since(tick);
            from_u=send.p; from_v=send.p+p;
            to_u=recv.p; to_v=recv.p+p;
        }
        c0.record(copy);
        CUDA(cudaMemcpyAsync(in,from_u,b,cudaMemcpyHostToDevice,copy.s));
        CUDA(cudaMemcpyAsync(in+m,from_v,b,cudaMemcpyHostToDevice,copy.s));
        CUDA(cudaMemcpyAsync(to_u,in+p,b,cudaMemcpyDeviceToHost,copy.s));
        CUDA(cudaMemcpyAsync(to_v,in+m+p,b,cudaMemcpyDeviceToHost,copy.s));
        c1.record(copy);

        auto cpu_inside=[&] {
            if(k>1) {
                const auto t=Clock::now();
                cpu_step(s,state.data(),next.data(),1,k);
                r.cpu_interior+=since(t);
            }
        };
        auto receive=[&] {
            auto t=Clock::now();
            CUDA(cudaEventSynchronize(c1.e));
            r.halo_wait+=since(t);
            if(!direct) {
                t=Clock::now();
                std::memcpy(state.data()+p*(k+1),recv.p,b);
                std::memcpy(state.data()+n+p*(k+1),recv.p+p,b);
                r.commit+=since(t);
            }
        };
        if(!overlap)receive();
        if(!early)gpu_inside();
        // In overlap mode only the seam kernel depends on the copy stream.
        if(overlap) CUDA(cudaStreamWaitEvent(compute.s,c1.e,0));
        g2.record(compute);
        launch_range(in,out,local,compute,1,2);
        g3.record(compute);
        cpu_inside();
        if(overlap)receive();

        tick=Clock::now();
        cpu_step(s,state.data(),next.data(),k,k+1);
        r.cpu_edge+=since(tick);
        tick=Clock::now(); CUDA(cudaStreamSynchronize(compute.s));r.wait+=since(tick);
        r.halo_copy+=elapsed(c0,c1);
        r.gpu_interior+=elapsed(g0,g1);
        r.gpu_edge+=elapsed(g2,g3);
        r.gpu_halo_gap+=elapsed(g1,g2);
        r.halo_bytes+=4*b;
        r.cpu_plane_updates+=k;
        r.gpu_plane_updates+=local.nz-2;
        state.swap(next);
        std::swap(in,out);
    }
    r.ms=since(begin);
    r.cpu=r.cpu_interior+r.cpu_edge;
    r.kernel=r.gpu_interior+r.gpu_edge;
    // The loop completed both streams before each swap. Unpin before the mixed-range gather.
    if(direct)pages.unpin_all();
    // Gather only once. Outer physical Z planes were already initialized on the host.
    const std::size_t core_bytes=(m-2*p)*sizeof(float);
    CUDA(cudaMemcpy(state.data()+p*(k+1),in+p,core_bytes,cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(state.data()+n+p*(k+1),in+m+p,core_bytes,cudaMemcpyDeviceToHost));
    return r;
}
#ifdef PPFP_UPSTREAM_GPU
#include "cuda_team.hpp"
#endif
}
Result solve_cuda(Shape s,const std::string& mode,std::vector<float>& state,int fixed) {
    if(mode=="gpu-team"||mode=="gpu-team-tail"||mode=="hybrid-team"||mode=="hybrid-team-dynamic"||mode=="team-auto") {
#ifdef PPFP_UPSTREAM_GPU
        return run_team(s,mode,state,fixed);
#else
        throw std::runtime_error("team modes require PPFP_UPSTREAM_CPU and PPFP_UPSTREAM_GPU");
#endif
    }
    if(mode=="gpu-ooc")return gpu_ooc(s,state);
    if(s.steps==0) return {};
    CUDA(cudaFree(nullptr));  // keep CUDA context creation outside solver timing
    if(mode=="gpu")return resident(s,state);
    if(mode=="gpu-point-matched"||mode=="gpu-point-batched")
        return resident_point_control(s,state,mode=="gpu-point-matched");
    if(mode=="hybrid-point")return resident_one_point(s,state);
    if(s.nz<4)throw std::runtime_error("Hybrid requires at least two interior Z planes (NZ >= 4)");
    const bool adaptive=mode=="hybrid-adaptive";
    if(fixed>s.nz-3)throw std::runtime_error("PPFP_CPU_PLANES must leave at least one interior GPU plane");
    if(mode=="halo-sync"||mode=="halo-overlap"||mode=="halo-early"||mode=="halo-direct") {
        const auto variant=mode=="halo-sync"?HaloMode::Sync:mode=="halo-early"?HaloMode::Early:
                           mode=="halo-direct"?HaloMode::Direct:HaloMode::Overlap;
        return resident_halo(s,state,fixed?fixed:std::max(1,(s.nz-2)/8),variant);
    }
    const std::size_t p=plane(s),n=volume(s);
    const std::size_t max_local=p*(s.nz-(adaptive?1:std::max(1,fixed==0?(s.nz-2)/4:fixed)));
    auto next=state;
    Device a(2*max_local),b(2*max_local);
    Pinned staging(2*max_local);
    Event e0,e1,e2,e3;
    Stream st;
    Result r;
    // Initial rates are deliberately priors, not 5090 measurements. Update them from actual Hybrid steps.
    Rates rates{2.5e6,35e6,12e6,12e6,0};
    const auto begin=Clock::now();
    auto select_start=Clock::now();
    int k=adaptive?choose_cpu_planes(s,rates):(fixed?fixed:std::max(1,(s.nz-2)/4));
    r.select+=since(select_start);r.first=k;
    const double points_plane=static_cast<double>(s.nx-2)*(s.ny-2);
    for(int step=0;step<s.steps;++step) {
        const int g=s.nz-2-k;  // CPU [1,k+1); GPU [k+1,nz-1)
        const Shape local{s.nx,s.ny,g+2,1};
        const std::size_t m=volume(local);
        const std::size_t field_bytes=m*sizeof(float),core_bytes=p*g*sizeof(float);
        auto tick=Clock::now();
        // Host U and V each have global stride n; the two packed device fields have local stride m.
        std::memcpy(staging.p,state.data()+p*k,field_bytes);
        std::memcpy(staging.p+m,state.data()+n+p*k,field_bytes);
        const double pack_ms=since(tick); r.pack+=pack_ms;
        e0.record(st);
        CUDA(cudaMemcpyAsync(a.p,staging.p,2*field_bytes,cudaMemcpyHostToDevice,st.s));
        e1.record(st); launch(a.p,b.p,local,st); e2.record(st);
        CUDA(cudaMemcpyAsync(staging.p+p,b.p+p,core_bytes,cudaMemcpyDeviceToHost,st.s));
        CUDA(cudaMemcpyAsync(staging.p+m+p,b.p+m+p,core_bytes,cudaMemcpyDeviceToHost,st.s));
        e3.record(st);

        tick=Clock::now(); cpu_step(s,state.data(),next.data(),1,k+1);
        const double cpu_ms=since(tick); r.cpu+=cpu_ms;
        tick=Clock::now(); CUDA(cudaStreamSynchronize(st.s)); r.wait+=since(tick);
        const double h2d=elapsed(e0,e1),kernel=elapsed(e1,e2),d2h=elapsed(e2,e3);
        r.h2d+=h2d;r.kernel+=kernel;r.d2h+=d2h;
        tick=Clock::now();
        std::memcpy(next.data()+p*(k+1),staging.p+p,core_bytes);
        std::memcpy(next.data()+n+p*(k+1),staging.p+m+p,core_bytes);
        state.swap(next);
        const double commit_ms=since(tick);r.commit+=commit_ms;
        r.last=k;
        r.cpu_plane_updates+=k;r.gpu_plane_updates+=g;

        if(adaptive&&step+1<s.steps) {
            tick=Clock::now();
            // Effective rates include serial host staging. First two observations adapt quickly,
            // later steps smooth transient launch and contention noise.
            const double alpha=step==0?1.0:(step==1?.5:.25);
            auto fit=[&](double& rate,double items,double ms){
                if(ms>0)rate=(1.-alpha)*rate+alpha*(items/ms);
            };
            fit(rates.cpu_points_ms,points_plane*k,cpu_ms);
            fit(rates.gpu_points_ms,points_plane*g,kernel);
            fit(rates.h2d_bytes_ms,2.*field_bytes,pack_ms+h2d);
            fit(rates.d2h_bytes_ms,2.*core_bytes,d2h+commit_ms);
            const int candidate=choose_cpu_planes(s,rates);
            const auto previous=split_cost_per_step(s,rates,k), proposed=split_cost_per_step(s,rates,candidate);
            if(candidate!=k&&std::max(proposed.cpu_ms,proposed.gpu_ms)<.98L*std::max(previous.cpu_ms,previous.gpu_ms)) {
                k=candidate;++r.changes;
            }
            r.select+=since(tick);
        }
    }
    r.ms=since(begin);
    return r;
}
}
