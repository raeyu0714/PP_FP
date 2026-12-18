#pragma once
#include "solver.hpp"
#include <algorithm>
#include <cstring>

namespace pp {
// The CPU stencil leaves fixed faces untouched. Copy only the needed faces;
// do not pack the whole source chunk. Z=0 is a genuine physical face, whereas
// chunk edges at higher Z are supplied by the previous global generation.
inline void cpu_tail_faces(Shape local,const float* in,float* out,int begin,int end) {
    const auto p=plane(local);
    const auto x=std::size_t(local.nx), row=x*sizeof(float);
    for(int z=begin;z<end;++z) {
        const auto base=std::size_t(z)*p;
        std::memcpy(out+base,in+base,row);
        std::memcpy(out+base+p-x,in+base+p-x,row);
        for(int y=1;y<local.ny-1;++y) {
            const auto i=base+std::size_t(y)*x;
            out[i]=in[i];
            out[i+x-1]=in[i+x-1];
        }
    }
}

template<class Step>
void cpu_tail_batch_one(Shape s,int first,int end,int t,const float* src,std::size_t src_stride,
                    float* dst,std::size_t dst_stride,float* mid,Step step) {
    const int lo=std::max(0,first-t);
    const Shape local{s.nx,s.ny,end+t-lo,t};
    const auto p=plane(s), m=volume(local), base=p*lo;
    const auto* u=src+base; const auto* v=src+src_stride+base;
    auto* a=dst+base; auto* b=dst+dst_stride+base;
    const int begin=first-lo,last=end-lo;
    cpu_tail_faces(local,u,a,begin,last);
    cpu_tail_faces(local,v,b,begin,last);
    if(t==1) {
        step(local,u,v,a,b,begin,last);
    } else {
        const int wide=std::max(1,begin-1);
        // The previous generation contains both sides of the task, including
        // the neighbors of the first-step ghost. Nothing reads the new output
        // until every CPU and GPU task in the epoch has completed.
        if(lo==0) {
            std::memcpy(mid,u,p*sizeof(float));
            std::memcpy(mid+m,v,p*sizeof(float));
        }
        cpu_tail_faces(local,u,mid,wide,last+1);
        cpu_tail_faces(local,v,mid+m,wide,last+1);
        step(local,u,v,mid,mid+m,wide,last+1);
        step(local,mid,mid+m,a,b,begin,last);
    }
}

// An independent CPU sub-batch needs its own T=2 dependency halo, but
// its final writes are disjoint. This changes neither tile ownership nor the
// GPU staging footprint. Keep T=1 whole: it has no intermediate buffer.
// The scratch bound is in planes per field; callers allocate twice this.
inline std::size_t tail_cpu_scratch_planes(int tile,int batch,int spill_planes) {
    return std::min<std::size_t>(std::min(2*tile,batch)+4,spill_planes);
}

template<class Step>
void cpu_tail_batches(Shape s,int first,int end,int t,const float* src,std::size_t src_stride,
                      float* dst,std::size_t dst_stride,float* mid,int batch,Step step) {
    if(t==1) {
        cpu_tail_batch_one(s,first,end,t,src,src_stride,dst,dst_stride,mid,step);
        return;
    }
    for(int z=first;z<end;) {
        const int next=z+std::min(batch,end-z);
        cpu_tail_batch_one(s,z,next,t,src,src_stride,dst,dst_stride,mid,step);
        z=next;
    }
}
}
