#include "solver.hpp"
#include "generated.hpp"
#include <algorithm>
#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#ifdef PPFP_UPSTREAM_CPU
#include "stencil_cpu.hpp"
#endif
namespace pp {
template<class T> inline void update(const T* u,const T* v,T* a,T* b,std::size_t i,std::size_t x,std::size_t xy) {
    const T uc=u[i],vc=v[i],q=uc*vc*vc;
    const T lapu=(u[i-1]+u[i+1]-T(2)*uc)+(u[i-x]+u[i+x]-T(2)*uc)+(u[i-xy]+u[i+xy]-T(2)*uc);
    const T lapv=(v[i-1]+v[i+1]-T(2)*vc)+(v[i-x]+v[i+x]-T(2)*vc)+(v[i-xy]+v[i+xy]-T(2)*vc);
    a[i]=uc+(T(.16)*lapu+(T(.035)*(T(1)-uc)-q));
    b[i]=vc+(T(.08)*lapv+(q-(T(.035)+T(.062))*vc));
}
void cpu_step_fields(Shape s,const float* u,const float* v,float* a,float* b,int lo,int hi) {
#ifdef PPFP_UPSTREAM_CPU
    stencil_cpu::step_gray_scott_cpu(u,v,a,b,s.nx,s.ny,s.nz,lo,hi,.16f,.08f,1.f,.035f,.062f);
#else
    const auto p=plane(s);
    #pragma omp parallel for collapse(2) schedule(static) if(static_cast<std::size_t>(hi-lo)*p>=32768)
    for(int z=lo;z<hi;++z)
      for(int y=1;y<s.ny-1;++y) {
        const auto start=std::size_t(z)*p+std::size_t(y)*s.nx;
        #pragma omp simd
        for(int x=1;x<s.nx-1;++x) update(u,v,a,b,start+x,s.nx,p);
      }
#endif
}
void cpu_step(Shape s,const float* in,float* out,int lo,int hi) {
    const auto n=volume(s);
    cpu_step_fields(s,in,in+n,out,out+n,lo,hi);
}
static void ref_step(Shape s,const double* in,double* out) {
    const auto p=plane(s),n=volume(s);
    // A distinct accumulation order from the FP32 kernel.
    #pragma omp parallel for collapse(2) schedule(static) if(n>=32768)
    for(int z=1;z<s.nz-1;++z)
      for(int y=1;y<s.ny-1;++y) for(int x=1;x<s.nx-1;++x) {
        const auto i=std::size_t(z)*p+std::size_t(y)*s.nx+x;
        auto lap=[&](const double* a) {
            return a[i-1]+a[i+1]+a[i-s.nx]+a[i+s.nx]+a[i-p]+a[i+p]-6.0*a[i];
        };
        const auto* v=in+n;
        const double q=in[i]*v[i]*v[i];
        out[i]=in[i]+.16*lap(in)-q+.035*(1.-in[i]);
        out[i+n]=v[i]+.08*lap(v)+q-(.035+.062)*v[i];
      }
}
#ifndef PPFP_CUDA
Result solve_cuda(Shape,const std::string&,std::vector<float>&,int) {
    throw std::runtime_error("This executable was built without CUDA.");
}
#endif
}
static int integer(const char* text,int min) {
    int value=0;
    const char* end=text+std::strlen(text);
    const auto result=std::from_chars(text,end,value);
    if(result.ec!=std::errc{}||result.ptr!=end||value<min) throw std::runtime_error("invalid integer argument");
    return value;
}
template<class T> static void save(const char* name,const std::vector<T>& data) {
    std::ofstream out(name,std::ios::binary);
    if(!out.write(reinterpret_cast<const char*>(data.data()),static_cast<std::streamsize>(data.size()*sizeof(T))))
        throw std::runtime_error("cannot write output");
}
int main(int argc,char** argv) try {
    using namespace pp;
    if(argc!=8) throw std::runtime_error("usage: ppfp cpu|gpu|gpu-ooc|gpu-team|gpu-team-tail|team-auto|hybrid-team|hybrid-team-dynamic|hybrid-fixed|hybrid-adaptive|halo-sync|halo-overlap|halo-early|halo-direct|hybrid-point|gpu-point-matched|gpu-point-batched|reference NX NY NZ STEPS INPUT OUTPUT");
    const std::string mode=argv[1];
    const bool dynamic=mode=="hybrid-team-dynamic";
    const bool team=dynamic||mode=="gpu-team"||mode=="gpu-team-tail"||mode=="hybrid-team"||mode=="team-auto";
    if(!team&&mode!="cpu"&&mode!="reference"&&mode!="gpu"&&mode!="gpu-ooc"&&mode!="hybrid-fixed"&&mode!="hybrid-adaptive"&&mode!="halo-sync"&&mode!="halo-overlap"&&mode!="halo-early"&&mode!="halo-direct"&&mode!="hybrid-point"
       &&mode!="gpu-point-matched"&&mode!="gpu-point-batched")
        throw std::runtime_error("unknown mode");
    const Shape s{integer(argv[2],3),integer(argv[3],3),integer(argv[4],3),integer(argv[5],0)};
    const auto limit=std::size_t(std::numeric_limits<std::streamsize>::max())/(2*sizeof(double));
    if(std::size_t(s.nx)>limit/std::size_t(s.ny)/std::size_t(s.nz)) throw std::runtime_error("grid too large");
    const bool generate=std::strcmp(argv[6],"@generated")==0;
    const bool sample=std::strcmp(argv[7],"@validate")==0;
    if(generate!=sample|| (generate&&!team&&mode!="cpu"))
        throw std::runtime_error("@generated @validate must be paired and used with a team mode or cpu");
    int planned_cut=0;
    if(generate)
        if(const char* cut=std::getenv("PPFP_VALIDATION_CUT")) {
            planned_cut=integer(cut,0);
            if(planned_cut>s.nz-3) throw std::invalid_argument("PPFP_VALIDATION_CUT exceeds interior split");
        }
    const auto n=volume(s);
    const auto bytes=static_cast<std::streamsize>(2*n*sizeof(float));
    std::vector<float> state;
    if(generate) {
        state.resize(2*n);
        generated::fill(s,state);
    } else {
        std::ifstream input(argv[6],std::ios::binary|std::ios::ate);
        if(input.tellg()!=bytes) throw std::runtime_error("input missing or size does not match grid");
        state.resize(2*n);
        if(!input.seekg(0).read(reinterpret_cast<char*>(state.data()),bytes)) throw std::runtime_error("input read failed");
    }
    Result r;
    if(mode=="reference") {
        std::vector<double> a(state.begin(),state.end()),b=a;
        const auto start=Clock::now();
        for(int i=0;i<s.steps;++i) { ref_step(s,a.data(),b.data()); a.swap(b); }
        r.ms=since(start);
        save(argv[7],a);
    } else {
        const auto ready=Clock::now();
        if(mode=="cpu") {
            auto next=state;
            const auto start=Clock::now();
            for(int i=0;i<s.steps;++i) { cpu_step(s,state.data(),next.data(),1,s.nz-1); state.swap(next); }
            r.ms=r.cpu=since(start);
            r.cpu_plane_updates=static_cast<long long>(s.nz-2)*s.steps;
        } else {
            int fixed=0;
            if(mode=="hybrid-team"||mode=="hybrid-fixed"||mode=="halo-sync"||mode=="halo-overlap"||mode=="halo-early"||mode=="halo-direct")
                if(const char* e=std::getenv("PPFP_CPU_PLANES")) fixed=integer(e,1);
            r=solve_cuda(s,mode,state,fixed);
        }
        if(mode=="cpu") r.ready_ms=since(ready);
        if(!sample)save(argv[7],state);
    }
    std::cout<<std::fixed<<std::setprecision(8)
             <<"TIME_MS="<<std::max(r.ms,.00000001)<<'\n'
             <<"CPU_MS="<<r.cpu<<"\nPACK_MS="<<r.pack<<"\nH2D_MS="<<r.h2d
             <<"\nKERNEL_MS="<<r.kernel<<"\nD2H_MS="<<r.d2h<<"\nWAIT_MS="<<r.wait
             <<"\nCOMMIT_MS="<<r.commit<<"\nSELECT_MS="<<r.select
             <<"\nHALO_COPY_MS="<<r.halo_copy<<"\nHALO_WAIT_MS="<<r.halo_wait<<"\nHALO_BYTES="<<r.halo_bytes
             <<"\nGPU_HALO_GAP_MS="<<r.gpu_halo_gap<<"\nGPU_INTERIOR_MS="<<r.gpu_interior<<"\nGPU_EDGE_MS="<<r.gpu_edge
             <<"\nCPU_INTERIOR_MS="<<r.cpu_interior<<"\nCPU_EDGE_MS="<<r.cpu_edge
             <<"\nPOINT_BYTES="<<r.point_bytes<<"\nCPU_POINT_UPDATES="<<r.cpu_point_updates
             <<"\nGPU_POINT_UPDATES="<<r.gpu_point_updates
             <<"\nCPU_PLANES_FIRST="<<r.first<<"\nCPU_PLANES_LAST="<<r.last<<"\nCUT_CHANGES="<<r.changes
             <<"\nCPU_PLANE_UPDATES="<<r.cpu_plane_updates<<"\nGPU_PLANE_UPDATES="<<r.gpu_plane_updates<<'\n';
    if(team||mode=="cpu") std::cout<<"READY_MS="<<r.ready_ms<<'\n';
    if(team) std::cout<<"OOC_TAIL_PLANES="<<r.ooc_tail<<"\nTEAM_T="<<r.team_t<<"\nCUDA_FREE_BYTES="<<r.cuda_free
                      <<"\nCUDA_TOTAL_BYTES="<<r.cuda_total
                      <<"\nTEAM_SETUP_MS="<<r.team_setup_ms<<"\nTEAM_GATHER_MS="<<r.team_gather_ms<<'\n';
    if(mode=="gpu-ooc"||team)
        std::cout<<"OOC_CAP_BYTES="<<r.ooc_cap<<"\nOOC_DEVICE_BYTES="<<r.ooc_device
                 <<"\nOOC_SLAB_PLANES="<<r.ooc_core<<"\nOOC_SLABS="<<r.ooc_slabs
                 <<"\nOOC_H2D_BYTES="<<r.ooc_h2d<<"\nOOC_D2H_BYTES="<<r.ooc_d2h<<'\n';
    if(team)
        std::cout<<"TAIL_COPY_THREADS="<<r.tail_copy_threads<<"\nFEEDBACK_FIRST_TILES="<<r.feedback_first_tiles
                 <<"\nFEEDBACK_LAST_TILES="<<r.feedback_last_tiles<<"\nFEEDBACK_CHANGES="<<r.feedback_changes<<'\n';
    if(mode=="team-auto") std::cout<<"AUTO_MODE="<<r.auto_mode<<'\n';
    if(dynamic)
        std::cout<<"DYNAMIC_EPOCHS="<<r.dynamic_epochs<<"\nDYNAMIC_CPU_CLAIMS="<<r.dynamic_cpu_claims
                 <<"\nDYNAMIC_CPU_TILES="<<r.dynamic_cpu_tiles<<"\nDYNAMIC_GPU_CLAIMS="<<r.ooc_slabs
                 <<"\nDYNAMIC_SPILL_GPU_PLANE_UPDATES="<<r.dynamic_spill_gpu
                 <<"\nDYNAMIC_RESIDENT_GPU_PLANE_UPDATES="<<r.dynamic_resident_gpu
                 <<"\nDYNAMIC_CPU_THREADS="<<r.dynamic_cpu_threads
                 <<"\nCPU_BATCH_PLANES="<<r.cpu_batch_planes
                 <<"\nCPU_CLAIM_TILES="<<r.cpu_claim_tiles
                 <<"\nCPU_SCRATCH_BYTES="<<r.cpu_scratch_bytes
                 <<"\nDYNAMIC_AFFINITY_CPUS="<<r.dynamic_affinity_cpus
                 <<"\nDYNAMIC_CPU_WAIT_MS="<<r.dynamic_cpu_wait
                 <<"\nDYNAMIC_CPU_SAMPLE_Z="<<r.dynamic_cpu_sample<<'\n';
    if(sample)generated::validate(std::cout,s,state,r,planned_cut);
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"ppfp: "<<e.what()<<'\n';
    return 1;
}
