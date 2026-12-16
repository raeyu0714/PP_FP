#include "ooc.hpp"
#include <algorithm>
#include <iostream>

using namespace pp;

static void require(bool ok) {
    if (!ok) throw std::runtime_error("gpu-ooc planning or seam test failed");
}

template<class F> static void reject(F action) {
    try { action(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid gpu-ooc input was accepted");
}

// Distinct, nonuniform U and V. Use an exactly representable toy stencil to test
// the real host pointer arithmetic, tail depth and generation boundaries without CUDA.
static void fixture(Shape s, int width) {
    const auto n = volume(s), p = plane(s);
    const auto cap = 16*p*(width+2) + 1;
    const auto plan = ooc_plan(s, cap);
    require(plan.core == std::min(width, s.nz-2));
    require(plan.device_bytes == 16*p*(plan.core+2) && plan.device_bytes <= cap);
    std::vector<float> state(2*n);
    for (std::size_t i=0; i<2*n; ++i) state[i] = float(i%97 + 100*(i/n));
    auto next = state, whole = state, ref = state;
    for (int t=0; t<s.steps; ++t) {
        for (auto i=p; i<n-p; ++i) {
            ref[i] = whole[i-p] + whole[n+i+p];
            ref[n+i] = whole[n+i-p] - whole[i+p];
        }
        int calls = 0;
        ooc_step(s,plan,state.data(),next.data(),
            [&](Shape local, const float* u, const float* v, float* a, float* b) {
                ++calls;
                for (std::size_t j=0; j<volume(local)-2*p; ++j) {
                    a[j] = u[j] + v[j+2*p];
                    b[j] = v[j] - u[j+2*p];
                }
            });
        require(calls == 1 + (s.nz-3)/plan.core);
        state.swap(next);
        whole.swap(ref);
        require(state == whole);
    }
}

int main() {
    require(ooc_budget(nullptr) == 64u*1024*1024);
    require(ooc_budget("1024") == 1024);
    for (const char* v : {"","0","-1","12k","18446744073709551616"})
        reject([&]{ ooc_budget(v); });
    reject([]{ ooc_plan({7,5,9,1},16*7*5*3-1); });
    require(ooc_plan({256,256,256,10},64u<<20).core == 62);
    for (int nz : {3,4,9,17,18,19})
        for (int width : {1,2,3,5,8,32}) fixture({7,5,nz,6},width);
    std::cout << "gpu-ooc host planning and seam checks passed\n";
}
