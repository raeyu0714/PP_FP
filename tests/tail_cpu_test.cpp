#include "tail_cpu.hpp"
#include <iostream>
#include <stdexcept>
#include <utility>
using namespace pp;

static void require(bool ok) {
    if(!ok) throw std::runtime_error("CPU sub-batch dependency or ownership failed");
}

// Integer-exact two-field S7 toy step. As with the upstream step API, it
// updates the requested Z interval and does not write fixed XY faces.
static void toy(Shape s,const float* u,const float* v,float* a,float* b,int lo,int hi) {
    const auto p=plane(s);
    for(int z=lo;z<hi;++z)
        for(int y=1;y<s.ny-1;++y)
            for(int x=1;x<s.nx-1;++x) {
                const auto i=std::size_t(z)*p+y*s.nx+x;
                a[i]=u[i]+u[i-p]+u[i+p]+u[i-1]+u[i+1]+u[i-s.nx]+u[i+s.nx]+v[i];
                b[i]=v[i]+v[i-p]+v[i+p]+v[i-1]+v[i+1]+v[i-s.nx]+v[i+s.nx]-u[i];
            }
}

static void fixture(int first,int end,int depth,int batch) {
    const Shape s{7,5,37,depth};
    const auto p=plane(s),n=volume(s),ss=n+7,ds=n+11;
    std::vector<float> src(2*ss),dst(2*ds,-12345),ref(2*n),out;
    for(std::size_t i=0;i<n;++i) {
        ref[i]=src[i]=float((i*7)%31+1);
        ref[n+i]=src[ss+i]=float((i*13)%43-21.0);
    }
    out=ref;
    for(int t=0;t<depth;++t) {
        toy(s,ref.data(),ref.data()+n,out.data(),out.data()+n,1,s.nz-1);
        ref.swap(out);
    }
    // Exact upper bound, deliberately not an oversized buffer.
    std::vector<float> scratch(depth==2?2*p*(std::min(batch,end-first)+4):0);
    cpu_tail_batches(s,first,end,depth,src.data(),ss,dst.data(),ds,scratch.data(),batch,toy);
    for(int f=0;f<2;++f) for(std::size_t i=0;i<ds;++i) {
        const bool owned=i>=std::size_t(first)*p&&i<std::size_t(end)*p;
        require(dst[f*ds+i]==(owned?ref[f*n+i]:-12345));
    }
}

int main() {
    require(tail_cpu_scratch_planes(16,8,200)==12);
    require(tail_cpu_scratch_planes(16,64,200)==36);
    require(tail_cpu_scratch_planes(16,8,9)==9);
    for(int depth: {1,2})
        for(int batch: {1,2,4,8,16,32,64})
            for(auto bounds: {std::pair<int,int>{1,2},{1,17},{3,4},{5,29},{19,34}})
                fixture(bounds.first,bounds.second,depth,batch);
    std::cout<<"CPU tail sub-batch seam/stride/coverage checks passed\n";
}
