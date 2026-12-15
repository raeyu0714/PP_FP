#include "scheduler.hpp"
#include <iostream>
int main() {
    using pp::Shape; using pp::Rates;
    const Rates r{4e6,32e6,24e6,24e6,.01};
    if(pp::choose_cpu_planes({3,3,4,1},r)!=1||pp::choose_cpu_planes({3,3,3,1},r)!=0
       ||pp::choose_cpu_planes({3,3,8,0},r)!=0||pp::choose_cpu_planes({3,3,8,1},{1,1,0,1,0})!=0) return 1;
    for(Shape s:{Shape{7,5,9,1},Shape{256,256,256,10},Shape{1024,1024,32,10},Shape{1024,32,1024,10}})
    for(Rates p:{r,Rates{1e6,1e9,1e9,1e9,0},Rates{1e9,1e6,1e6,1e6,10}}) {
        auto cost=[&](int k){auto c=pp::split_cost_per_step(s,p,k);return std::max(c.cpu_ms,c.gpu_ms);};
        int best=1; for(int k=2;k<=s.nz-3;++k) if(cost(k)<cost(best)) best=k;
        if(pp::choose_cpu_planes(s,p)!=best){std::cerr<<"scheduler differs from exhaustive search\n";return 2;}
    }
    auto c=pp::split_cost_per_step({4,4,5,1},{1,1,1,1,1},1);
    return c.cpu_ms==4&&c.gpu_ms==777?0:3;
}
