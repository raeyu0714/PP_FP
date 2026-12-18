// Included in cuda.cu's private namespace. All three team paths launch the
// same pinned C1Trimmed implementation. Every local grid has dense U then V.
// Preinitialize both buffers' outer faces; upstream only writes the interior.
template<int Chunk,int Depth>
void team_tile(const float* in,float* out,const GridDesc& grid,dim3 blocks,const Stream& stream) {
    using Tile=z_streaming::C1Trimmed;
    z_streaming::kernel<Tile,Depth,Chunk><<<blocks,dim3(Tile::threads_x,Tile::threads_y),0,stream.s>>>(
        in,out,grid,gray_scott_parameters<float>);
    CUDA(cudaGetLastError());
}
void team_launch(const float* in,float* out,Shape local,const Stream& stream,int depth) {
    // Keep the upstream geometry selector; forcing depth 2 on tiny smoke grids
    // still exercises the actual tiled path instead of the small-grid fallback.
    const auto choice=gpu_dispatch(local.nx,local.ny,local.nz,std::max(depth,local.steps));
    const int chunk=choice.tiled?choice.bz:(depth==2?8:4);
    const GridDesc grid{local.nx,local.ny,local.nz,std::uint64_t(local.nx),plane(local),0};
    const dim3 blocks(1+(grid.nx-2)/32,1+(grid.ny-2)/8,1+(grid.nz-3)/chunk);
    if(blocks.y>65535||blocks.z>65535)
        throw std::runtime_error("team kernel exceeds CUDA launch dimensions");
    if(depth==2) {
        if(chunk==16) team_tile<16,2>(in,out,grid,blocks,stream);
        else if(chunk==8) team_tile<8,2>(in,out,grid,blocks,stream);
        else team_tile<4,2>(in,out,grid,blocks,stream);
    } else if(depth==1) {
        if(chunk==16) team_tile<16,1>(in,out,grid,blocks,stream);
        else if(chunk==8) team_tile<8,1>(in,out,grid,blocks,stream);
        else team_tile<4,1>(in,out,grid,blocks,stream);
    } else throw std::invalid_argument("team kernel needs one or two steps");
}

#include "cuda_resident_tail.hpp"

Result team_resident(Shape s,std::vector<float>& state,std::size_t cap,int depth,bool naive) {
    const auto bytes=state.size()*sizeof(float);
    if(2*bytes>cap) throw std::runtime_error("gpu-team exceeds device buffer budget");
    // Only the upstream dispatcher's small-grid fallback uses the original
    // PP_FP one-step kernel. Explicit PPFP_TEAM_T always forces C1Trimmed.
    Result r;
    if(naive) r=resident(s,state,true);
    else {
        const auto setup=Clock::now();
        Device a(state.size()),b(state.size());
        Event begin,end;
        Stream st;
        CUDA(cudaMemcpyAsync(a.p,state.data(),bytes,cudaMemcpyHostToDevice,st.s));
        CUDA(cudaMemcpyAsync(b.p,a.p,bytes,cudaMemcpyDeviceToDevice,st.s));
        CUDA(cudaStreamSynchronize(st.s));
        auto* in=a.p;auto* out=b.p;
        const auto t=Clock::now();
        r.team_setup_ms=std::chrono::duration<double,std::milli>(t-setup).count();
        begin.record(st);
        for(int left=s.steps;left>0;) {
            const auto batch=std::min(depth,left);
            team_launch(in,out,s,st,batch);
            std::swap(in,out);
            left-=batch;
        }
        end.record(st);
        CUDA(cudaStreamSynchronize(st.s));
        r.ms=since(t); r.kernel=elapsed(begin,end);
        const auto gather=Clock::now();
        CUDA(cudaMemcpy(state.data(),in,bytes,cudaMemcpyDeviceToHost));
        r.team_gather_ms=since(gather);
        r.gpu_plane_updates=static_cast<long long>(s.nz-2)*s.steps;
    }
    r.team_t=naive?1:depth;
    r.ooc_h2d=r.ooc_d2h=bytes;
    r.ooc_device=2*bytes;
    return r;
}

Result team_hybrid(Shape s,std::vector<float>& state,std::size_t cap,int depth,int k) {
    const auto setup=Clock::now();
    // Global CPU ownership [1,k], GPU ownership [k+1,NZ-2]. At T=2 the
    // innermost ghost is advanced redundantly for the intermediate step.
    // Only owned planes are gathered: no artificial face is a physical seam.
    if(k<1||k>s.nz-3)throw std::invalid_argument("hybrid-team needs 1..NZ-3 PPFP_CPU_PLANES");
    const int gpu_start=k+1-depth;
    const Shape gpu{s.nx,s.ny,s.nz-gpu_start,s.steps};
    const Shape cpu{s.nx,s.ny,k+1+depth,s.steps};
    const auto p=plane(s),n=volume(s),m=volume(gpu),h=volume(cpu);
    const auto b=p*sizeof(float),owned=std::size_t(s.nz-2-k);
    Result r;
    r.first=r.last=k;
    r.team_t=depth;
    r.ooc_device=4*m*sizeof(float);
    if(r.ooc_device>cap)throw std::runtime_error("hybrid-team exceeds device budget; increase PPFP_CPU_PLANES");

    Device a(2*m),d(2*m);
    std::vector<float> front(2*h);
    for(int f=0;f<2;++f)std::memcpy(front.data()+f*h,state.data()+f*n,h*sizeof(float));
    auto back=front;
    Pinned send(2*p*depth),recv(2*p*depth);
    Event h0,h1,h2,g0,g1;
    Stream compute;
    auto* in=a.p;auto* out=d.p;
    for(int f=0;f<2;++f)
        CUDA(cudaMemcpyAsync(in+f*m,state.data()+f*n+p*gpu_start,m*sizeof(float),cudaMemcpyHostToDevice,compute.s));
    CUDA(cudaMemcpyAsync(out,in,2*m*sizeof(float),cudaMemcpyDeviceToDevice,compute.s));
    CUDA(cudaStreamSynchronize(compute.s));
    r.ooc_h2d=2*m*sizeof(float);

    const auto start=Clock::now();
    r.team_setup_ms=std::chrono::duration<double,std::milli>(start-setup).count();
    for(int left=s.steps;left>0;) {
        const int batch=std::min(depth,left);
        const bool exchange=left!=s.steps; // initial upload includes depth old layers
        if(exchange) {
            const auto pack=Clock::now();
            for(int f=0;f<2;++f)
                std::memcpy(send.p+f*p*batch,front.data()+f*h+p*(k+1-batch),b*batch);
            r.pack+=since(pack);
            h0.record(compute);
            for(int f=0;f<2;++f)
                CUDA(cudaMemcpyAsync(in+f*m+p*(depth-batch),send.p+f*p*batch,b*batch,
                                     cudaMemcpyHostToDevice,compute.s));
            h1.record(compute);
            for(int f=0;f<2;++f)
                CUDA(cudaMemcpyAsync(recv.p+f*p*batch,in+f*m+p*depth,b*batch,
                                     cudaMemcpyDeviceToHost,compute.s));
            h2.record(compute);
            r.ooc_h2d+=2*b*batch;r.ooc_d2h+=2*b*batch;r.halo_bytes+=4*b*batch;
        }
        g0.record(compute);
        team_launch(in,out,gpu,compute,batch);
        g1.record(compute);

        // CPU interior overlaps the seam copies and CUDA work. At T=2,
        // CPU step 1 includes z=k+1, needed as an intermediate by z=k.
        auto tick=Clock::now();
        if(k>1)cpu_step(cpu,front.data(),back.data(),1,k);
        r.cpu_interior+=since(tick);
        if(exchange) {
            tick=Clock::now();CUDA(cudaEventSynchronize(h2.e));r.halo_wait+=since(tick);
            tick=Clock::now();
            for(int f=0;f<2;++f)
                std::memcpy(front.data()+f*h+p*(k+1),recv.p+f*p*batch,b*batch);
            r.commit+=since(tick);
            r.h2d+=elapsed(h0,h1);r.d2h+=elapsed(h1,h2);
        }
        tick=Clock::now();
        cpu_step(cpu,front.data(),back.data(),k,k+batch);
        r.cpu_edge+=since(tick);
        if(batch==2) {
            tick=Clock::now();
            cpu_step(cpu,back.data(),front.data(),1,k+1);
            r.cpu_interior+=since(tick);
        } else front.swap(back);
        tick=Clock::now();
        CUDA(cudaStreamSynchronize(compute.s));
        r.wait+=since(tick);
        r.kernel+=elapsed(g0,g1);
        r.cpu_plane_updates+=static_cast<long long>(k)*batch;
        r.gpu_plane_updates+=static_cast<long long>(owned)*batch;
        std::swap(in,out);left-=batch;
    }
    r.ms=since(start);
    r.halo_copy=r.h2d+r.d2h;
    r.cpu=r.cpu_interior+r.cpu_edge;
    const auto gather=Clock::now();
    for(int f=0;f<2;++f) {
        std::memcpy(state.data()+f*n+p,front.data()+f*h+p,k*b);
        CUDA(cudaMemcpy(state.data()+f*n+p*(k+1),in+f*m+p*depth,owned*b,cudaMemcpyDeviceToHost));
    }
    r.team_gather_ms=since(gather);
    r.ooc_d2h+=2*owned*b;
    return r;
}

Result run_team(Shape s,const std::string& mode,std::vector<float>& state,int fixed) {
    CUDA(cudaFree(nullptr));
    std::size_t free=0,total=0;
    CUDA(cudaMemGetInfo(&free,&total));
    const auto begin=Clock::now();
    const char* bytes=std::getenv("PPFP_OOC_BYTES");
    // Automatic direct CLI use leaves headroom for CUDA allocations. An
    // explicit equal-cap benchmark budget is preserved without adjustment.
    const auto reserve=std::size_t(256)<<20;
    const auto cap=bytes?ooc_budget(bytes):(mode=="team-auto"&&free>reserve?free-reserve:free);
    const char* env=std::getenv("PPFP_TEAM_T");
    if(env&&std::strcmp(env,"1")&&std::strcmp(env,"2"))
        throw std::invalid_argument("PPFP_TEAM_T must be 1 or 2");
    const int depth=std::min(s.steps,env&&*env=='1'?1:2);
    Result r;
    if(s.steps) {
        const auto limit=std::min(cap,free);
        if(mode=="team-auto") {
            const auto selection=Clock::now();
            int cores=omp_get_max_threads();
#if defined(__linux__)
            cpu_set_t allowed;
            if(sched_getaffinity(0,sizeof(allowed),&allowed)==0)
                cores=std::min(cores,CPU_COUNT(&allowed));
#endif
            const auto plan=auto_tail_plan(s,limit,depth,cores);
            const double select_ms=since(selection);
            if(plan.resident) {
                const bool naive=!env&&!gpu_dispatch(s.nx,s.ny,s.nz,s.steps).tiled;
                r=team_resident(s,state,limit,plan.depth,naive);
                r.auto_mode="resident";
            } else {
                r=team_tail(s,state,limit,plan.depth,false,plan.tile,plan.copy_threads);
                r.auto_mode=plan.copy_threads==2?"tail2":"tail";
            }
            r.select=select_ms;
        } else if(mode=="gpu-team") {
            const bool naive=!env&&!gpu_dispatch(s.nx,s.ny,s.nz,s.steps).tiled;
            r=team_resident(s,state,limit,depth,naive);
        } else if(mode=="hybrid-team")r=team_hybrid(s,state,limit,depth,fixed);
        else r=team_tail(s,state,limit,depth,mode=="hybrid-team-dynamic");
    }
    if(mode=="team-auto"&&!s.steps)r.auto_mode="noop";
    r.ready_ms=since(begin);r.ooc_cap=cap;r.cuda_free=free;r.cuda_total=total;
    return r;
}
