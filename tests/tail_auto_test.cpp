#include "tail_auto.hpp"
#include <iostream>
#include <stdexcept>
using namespace pp;
static void check(bool ok) {
    if(!ok)throw std::runtime_error("auto tail capacity or traffic check failed");
}
int main() {
    const Shape s{1024,1024,2176,12};
    const auto cap=std::size_t{32598130688ULL};
    check(auto_tail_plan(s,cap,2,2).tile==16);
    check(auto_tail_plan({1024,1024,3072,12},cap,2,2).tile==32);
    check(auto_tail_plan({1024,2048,2048,12},cap,2,2).tile==32);
    check(auto_tail_plan(s,cap,2,1).copy_threads==1);
    check(auto_tail_plan({1024,1024,1024,12},cap,2,2).resident);
    for(int nz=8;nz<=90;++nz)for(int budget=6;budget<nz;++budget)
        for(int steps: {1,2,3,4,7,12}) {
            const Shape tiny{7,5,nz,steps};
            const auto q=auto_tail_plan(tiny,16*plane(tiny)*budget,steps==1?1:2,1);
            const int d=q.depth,min_res=d+2,slots=budget>=min_res+6*d?2:1;
            const int r=budget-slots*(q.tile+2*d),k=nz-r+d-1;
            check(!q.resident&&q.tile>=d&&r>=min_res&&q.tile<=std::max(d,budget/16));
            check(k>=1&&k<=nz-3);
            // Independent explicit iteration of the actual tile packing
            // ranges, including shortened first tile and odd final epoch.
            long double payload=2*r-d;
            const int count=1+(k-1)/q.tile;
            for(int left=steps;left;) {
                const int t=std::min(d,left);
                int z=1;
                for(int j=0;j<count;++j) {
                    const int core=j?q.tile:1+(k-1)%q.tile;
                    const int lo=std::max(0,z-t),hi=z+core+t;
                    payload+=std::min(hi,k+1)-lo+core;
                    z+=core;
                }
                check(z==k+1);
                left-=t;
            }
            check(payload==q.payload_plane_pairs);
        }
    std::cout<<"auto tail capacity and payload checks passed\n";
}
