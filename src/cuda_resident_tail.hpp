#pragma once
// Included inside cuda.cu's private namespace, after team_launch.
// GPU-only and work-sharing comparisons under the same device-buffer budget.
// Keep the high-Z suffix resident; process the low-Z spill in a small ring.
// Only the old generation is ever read, including across the internal seam.
int tail_env(const char* name,int fallback,int low,int high) {
    const char* src=std::getenv(name);
    if(!src)return fallback;
    int value=0;
    const auto end=src+std::strlen(src);
    const auto conv=std::from_chars(src,end,value);
    if(conv.ec!=std::errc{}||conv.ptr!=end||value<low||value>high)
        throw std::invalid_argument(std::string(name)+" must be between "
            +std::to_string(low)+" and "+std::to_string(high));
    return value;
}

// The CPU stencil leaves fixed faces untouched. Copy only the needed faces;
// do not pack the whole source chunk. Z=0 is a genuine physical face, whereas
// chunk edges at higher Z are supplied by the previous global generation.
void cpu_tail_faces(Shape local,const float* in,float* out,int begin,int end) {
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

void cpu_tail_batch(Shape s,int first,int end,int t,const float* src,std::size_t src_stride,
                    float* dst,std::size_t dst_stride,float* mid) {
    const int lo=std::max(0,first-t);
    const Shape local{s.nx,s.ny,end+t-lo,t};
    const auto p=plane(s), m=volume(local), base=p*lo;
    const auto* u=src+base; const auto* v=src+src_stride+base;
    auto* a=dst+base; auto* b=dst+dst_stride+base;
    const int begin=first-lo,last=end-lo;
    cpu_tail_faces(local,u,a,begin,last);
    cpu_tail_faces(local,v,b,begin,last);
    if(t==1) {
        cpu_step_fields(local,u,v,a,b,begin,last);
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
        cpu_step_fields(local,u,v,mid,mid+m,wide,last+1);
        cpu_step_fields(local,mid,mid+m,a,b,begin,last);
    }
}

struct TailWorker {
    std::thread worker;
    ~TailWorker() { if(worker.joinable())worker.join(); }
};

// The second host core may assist staging instead of executing stencil cells.
// One persistent helper copies V while the CUDA coordinator copies U.
// Only the coordinator calls CUDA. Both copies finish before DMA or reuse.
class TailCopyHelper {
    std::mutex mu;
    std::condition_variable cv;
    bool pending=false, done=true, stop=false;
    void* dst=nullptr;
    const void* src=nullptr;
    std::size_t bytes=0;
    std::thread worker;
public:
    explicit TailCopyHelper(int threads) {
        if(threads==2) worker=std::thread([this]{
            std::unique_lock<std::mutex> lock(mu);
            for(;;) {
                cv.wait(lock,[&]{return pending||stop;});
                if(stop)return;
                auto d=dst; auto s=src; auto n=bytes;
                pending=false;
                lock.unlock();
                std::memcpy(d,s,n);
                lock.lock();
                done=true; cv.notify_all();
            }
        });
    }
    ~TailCopyHelper() {
        if(worker.joinable()) {
            {std::lock_guard<std::mutex> lock(mu); stop=true;}
            cv.notify_all(); worker.join();
        }
    }
    void copy(void* d0,const void* s0,void* d1,const void* s1,std::size_t n) {
        if(!worker.joinable()) {
            std::memcpy(d0,s0,n); std::memcpy(d1,s1,n); return;
        }
        {
            std::lock_guard<std::mutex> lock(mu);
            dst=d1; src=s1; bytes=n; done=false; pending=true;
        }
        cv.notify_all();
        std::memcpy(d0,s0,n);
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock,[&]{return done;});
    }
};

Result team_tail(Shape s, std::vector<float>& state, std::size_t cap, int depth,bool dynamic=false) {
    Result r;
    r.ooc_cap = cap;
    if (!s.steps) return r;
    const auto setup = Clock::now();
    const auto p = plane(s), n = volume(s), bytes = p * sizeof(float);
    const auto per_z = 4 * bytes;  // U,V x two generations
    const int budget = int(std::min(cap / per_z, std::size_t(s.nz)));
    if (budget >= s.nz)
        throw std::invalid_argument("gpu-team-tail requires a split; use gpu-team when the grid fits");
    if (budget < 6)
        throw std::invalid_argument("gpu-team-tail needs >=6 double-buffered planes; use gpu-ooc for smaller budgets");
    // Minimum for T=2: [2 seam,1 owned,1 fixed] + [2 halo,2 owned,2 halo].
    // The final tile has >=depth planes and supplies the next resident seam.
    depth = depth == 2 && s.steps >= 2 && budget >= 10 ? 2 : 1;
    const int min_res = depth + 2;
    const int slots = budget >= min_res + 6 * depth ? 2 : 1;
    // Bound pinned memory and the cost of displacing otherwise resident data.
    const int preferred = std::max(depth, int(std::min<std::size_t>(16, (32u<<20) / (2*bytes))));
    const int requested = tail_env("PPFP_DYNAMIC_CHUNK",0,depth,64);
    // Keep the historical 64 MiB / 32-plane cap unless explicitly expanded.
    const int tile_mib=tail_env("PPFP_TAIL_TILE_MIB",64,64,1024);
    const int tile_limit = std::max(depth,int(std::min<std::size_t>(
        tile_mib==64?32:64,(std::size_t(tile_mib)<<20)/(2*bytes))));
    const int tile = std::min(requested?std::min(requested,tile_limit):preferred,
                              std::max(depth, budget / 16));
    const int staging = tile + 2 * depth;
    const int resident = budget - slots * staging;
    if (resident < min_res) throw std::logic_error("invalid tail plan");
    const int base = s.nz - resident;     // global Z of the resident's local plane zero
    const int k = base + depth - 1;        // [1,k] is streamed, [k+1,NZ-2] stays resident
    const int count = 1 + (k - 1) / tile;
    const int first_core = 1 + (k-1)%tile;
    const auto start_of = [&](int j){return j==0?1:1+first_core+(j-1)*tile;};
    const int shareable=count-1; // Reserve the terminal tile for on-device seam injection.
    const int fixed_percent=dynamic?tail_env("PPFP_DYNAMIC_FIXED_PERCENT",-1,0,100):0;
    const char* policy_env=std::getenv("PPFP_DYNAMIC_POLICY");
    const std::string policy=policy_env?policy_env:"steal";
    if(policy!="steal"&&policy!="guided"&&policy!="feedback")
        throw std::invalid_argument("PPFP_DYNAMIC_POLICY must be steal, guided or feedback");
    if(dynamic&&fixed_percent>=0&&policy!="steal")
        throw std::invalid_argument("fixed percent cannot be combined with another policy");
    const bool feedback=dynamic&&fixed_percent<0&&policy=="feedback";
    const bool guided=dynamic&&fixed_percent<0&&policy=="guided";
    const bool stealing=dynamic&&fixed_percent<0&&!feedback;
    int fixed_tiles=feedback?(shareable?std::max(1,(shareable+2)/3):0):
        stealing?0:int((static_cast<long long>(shareable)*fixed_percent+99)/100);
    const bool use_cpu=stealing?shareable>0:fixed_tiles>0;
    const int copy_threads=tail_env("PPFP_TAIL_COPY_THREADS",1,1,2);
    if(copy_threads==2&&(dynamic||omp_get_max_threads()<2))
        throw std::invalid_argument("two staging threads require GPU-tail and OMP_NUM_THREADS>=2");
#if defined(__linux__)
    if(copy_threads==2) {
        cpu_set_t allowed;
        if(sched_getaffinity(0,sizeof(allowed),&allowed)==0&&CPU_COUNT(&allowed)<2)
            throw std::invalid_argument("two staging threads require two available CPUs");
    }
#endif
    r.tail_copy_threads=copy_threads;
    if(feedback) r.feedback_first_tiles=fixed_tiles;
    const int omp_threads=use_cpu?omp_get_max_threads():0;
    if(use_cpu) {
#if defined(__linux__)
        cpu_set_t allowed;
        if(sched_getaffinity(0,sizeof(allowed),&allowed)==0)
            r.dynamic_affinity_cpus=CPU_COUNT(&allowed);
#endif
        if(omp_threads<2||r.dynamic_affinity_cpus==1)
            throw std::runtime_error("hybrid-team-dynamic needs two allocated CPUs; use OMP_NUM_THREADS>=2 and OMP_PROC_BIND=false");
    }
    const int cpu_threads=use_cpu?omp_threads-1:0;
    r.dynamic_cpu_threads=cpu_threads;
    const auto max_planes = std::numeric_limits<unsigned long long>::max() / (2*bytes);
    if (static_cast<unsigned long long>(k) + 2ULL * depth * count >
            (max_planes - resident) / s.steps)
        throw std::overflow_error("gpu-team-tail transfer byte count would overflow");
    r.team_t = depth;
    r.ooc_tail = k;
    r.ooc_core = tile;
    r.ooc_device = per_z * budget;
    std::size_t free = 0, total = 0;
    CUDA(cudaMemGetInfo(&free, &total));
    if (free < r.ooc_device)
        throw std::runtime_error("gpu-team-tail: cap exceeds free device memory");

    const std::size_t stride = p * resident, work = p * staging, spill = p * (k+1);
    Device a(2*stride), b(2*stride), ring(4*slots*work);
    // Short spills can DMA directly from two compact pinned generations. For
    // large spills bound locked memory to the tile ring instead of pinning GiBs.
    const bool direct = spill <= (256ULL<<20)/(4*sizeof(float));
    Pinned locked(direct ? 4*spill : 4*slots*work);
    TailCopyHelper copier(copy_threads);
    std::vector<float> second(direct ? 0 : 2*spill);
    // At most two adjacent GPU-sized tiles per CPU claim, plus T=2 halos.
    const auto cpu_depth=std::min<std::size_t>(2*tile+4,std::size_t(k)+1);
    std::vector<float> intermediate(use_cpu&&depth==2?2*p*cpu_depth:0);
    float* src = direct ? locked.p : state.data();
    float* dst = direct ? locked.p + 2*spill : second.data();
    std::size_t src_stride = direct ? spill : n, dst_stride = spill;
    if (direct) {
        std::memcpy(src, state.data(), spill*sizeof(float));
        std::memcpy(src + spill, state.data()+n, spill*sizeof(float));
    }
    for (int f=0; f<2; ++f)
        std::memcpy(dst + f*dst_stride, src + f*src_stride, bytes); // fixed z=0
    auto* old = a.p;
    auto* next = b.p;
    // Streams are destroyed before any in-flight buffer, also on exceptions.
    struct Slot {
        int start=0, planes=0;
        Event start_copy, end_upload, start_kernel, end_kernel, end_copy;
        Stream stream;
    } q[2];
    Event res_begin, res_end;
    Stream compute;
    const Shape fixed{s.nx, s.ny, resident, depth};
    for (int f=0; f<2; ++f)
        CUDA(cudaMemcpyAsync(old + f*stride, state.data() + f*n + base*p,
                             stride*sizeof(float), cudaMemcpyHostToDevice, compute.s));
    r.ooc_h2d += 2*stride*sizeof(float);  // Total PCIe payload includes setup and final gather.
    CUDA(cudaMemcpyAsync(next, old, 2*stride*sizeof(float), cudaMemcpyDeviceToDevice, compute.s));
    CUDA(cudaStreamSynchronize(compute.s));

    // A ring slot owns its H2D source, two device buffers and D2H destination
    // until its stream drains. Packing a different slot may overlap all three.
    auto drain = [&](int i) {
        auto& job = q[i];
        if (!job.planes) return;
        const auto t = Clock::now();
        CUDA(cudaStreamSynchronize(job.stream.s));
        r.wait += since(t);
        r.h2d += elapsed(job.start_copy, job.end_upload);
        r.kernel += elapsed(job.start_kernel, job.end_kernel);
        r.d2h += elapsed(job.end_kernel, job.end_copy);
        if (!direct) {
            const auto start = Clock::now();
            copier.copy(dst+job.start*p,locked.p+(4*i+2)*work,
                        dst+dst_stride+job.start*p,locked.p+(4*i+3)*work,job.planes*bytes);
            r.commit += since(start);
        }
        job.planes = 0;
    };

    const auto begin = Clock::now();
    r.team_setup_ms = std::chrono::duration<double,std::milli>(begin-setup).count();
    for (int left=s.steps; left>0; ) {
        const int t = std::min(left, depth);
        const auto gpu_epoch_begin=Clock::now();
        res_begin.record(compute);
        team_launch(old, next, fixed, compute, t);
        res_end.record(compute);
        const auto resident_updates=static_cast<long long>(resident-depth-1)*t;
        r.gpu_plane_updates += resident_updates;
        if(dynamic) {
            ++r.dynamic_epochs;
            r.dynamic_resident_gpu+=resident_updates;
        }
        std::atomic<int> cursor{stealing&&use_cpu?1:0};
        const auto claim=[&](int wanted) {
            int j=cursor.load(std::memory_order_relaxed);
            while(j<shareable) {
                const int end=j+std::min(wanted,shareable-j);
                if(cursor.compare_exchange_weak(j,end,std::memory_order_relaxed))
                    return std::pair<int,int>{j,end};
            }
            return std::pair<int,int>{shareable,shareable};
        };
        long long cpu_updates=0;
        unsigned long long cpu_claims=0,cpu_tiles=0;
        int cpu_sample=0;
        double cpu_ms=0;
        std::exception_ptr cpu_error;
        TailWorker cpu;
        if(use_cpu) cpu.worker=std::thread([&]{
            try {
                omp_set_num_threads(cpu_threads);
                const auto work_cpu=[&](int a,int b) {
                    const int z0=start_of(a),z1=start_of(b);
                    const auto tick=Clock::now();
                    cpu_tail_batch(s,z0,z1,t,src,src_stride,dst,dst_stride,intermediate.data());
                    cpu_ms+=since(tick);
                    ++cpu_claims; cpu_tiles+=b-a;
                    cpu_updates+=static_cast<long long>(z1-z0)*t;
                    cpu_sample=z1-1;
                };
                if(stealing) {
                    // Give CPU exactly one first tile, then let the actual
                    // two service rates determine who claims the rest.
                    work_cpu(0,1);
                    for(;;) {
                        const int remaining=shareable-cursor.load(std::memory_order_relaxed);
                        const auto iy=claim(guided&&remaining<=8?1:2);
                        if(iy.first==iy.second)break;
                        work_cpu(iy.first,iy.second);
                    }
                } else {
                    for(int j=0;j<fixed_tiles;) {
                        const auto end=j+std::min(2,fixed_tiles-j);
                        work_cpu(j,end);
                        j=end;
                    }
                }
            } catch(...) { cpu_error=std::current_exception(); }
        });
        const float* last_output = nullptr;
        std::size_t last_stride=0, last_offset=0;
        // Short tile first, so that the final tile always supplies an entire
        // depth-wide seam. Do not pad beyond the true fixed z=0 face.
        for (int serial=fixed_tiles,dispatch=0;;++dispatch) {
            // Only the final (seam) tile is statically assigned to the GPU
            // in dynamic mode. All streamed jobs have disjoint output ranges.
            const int j=stealing?claim(1).first:serial++;
            const int i=dispatch%slots;
            const int first=start_of(j);
            drain(i);
            auto& job = q[i];
            const int core = j ? tile : first_core;
            const int lo = std::max(0, first-t), hi = first + core + t; // exclusive
            const int host = std::min(hi,k+1) - lo;
            const int on_device = hi - lo - host;
            const Shape local{s.nx,s.ny,hi-lo,t};
            const auto m = volume(local), offset = p * (first-lo);
            auto* in = ring.p + 4*i*work;
            auto* out = in + 2*work;
            job.start = first;
            job.planes = core;
            if (!direct) {
                const auto start = Clock::now();
                copier.copy(locked.p+4*i*work,src+lo*p,
                            locked.p+(4*i+1)*work,src+src_stride+lo*p,host*bytes);
                r.pack += since(start);
            }
            job.start_copy.record(job.stream);
            for (int f=0; f<2; ++f) {
                const float* from = direct ? src + f*src_stride + lo*p : locked.p + (4*i+f)*work;
                CUDA(cudaMemcpyAsync(in + f*m, from, host*bytes, cudaMemcpyHostToDevice, job.stream.s));
            }
            job.end_upload.record(job.stream);
            if (on_device) {
                for (int f=0; f<2; ++f)
                    CUDA(cudaMemcpyAsync(in + f*m + host*p, old + f*stride + depth*p,
                                         on_device*bytes, cudaMemcpyDeviceToDevice, job.stream.s));
            }
            // Team kernel does not overwrite fixed XY faces. They differ
            // between tiles, so a recycled staging output needs re-seeding.
            CUDA(cudaMemcpyAsync(out, in, 2*m*sizeof(float), cudaMemcpyDeviceToDevice, job.stream.s));
            job.start_kernel.record(job.stream);
            team_launch(in, out, local, job.stream, t);
            job.end_kernel.record(job.stream);
            for (int f=0; f<2; ++f) {
                float* to = direct ? dst + f*dst_stride + first*p : locked.p + (4*i+2+f)*work;
                CUDA(cudaMemcpyAsync(to, out + f*m + offset, core*bytes, cudaMemcpyDeviceToHost, job.stream.s));
            }
            job.end_copy.record(job.stream);
            r.ooc_h2d += 2*host*bytes;
            r.ooc_d2h += 2*core*bytes;
            ++r.ooc_slabs;
            const auto streamed_updates=static_cast<long long>(core)*t;
            r.gpu_plane_updates += streamed_updates;
            if(dynamic)r.dynamic_spill_gpu+=streamed_updates;
            if (j == count-1) {
                last_output = out;
                last_stride = m;
                last_offset = offset + p*(core-depth);
                break;
            }
        }
        for (int i=0; i<slots; ++i) drain(i);
        // Staging D2H has completed. Queue the new low-side halo *after*
        // resident computation so T=2 cannot overwrite it with redundant work.
        if (left > t) {
            for (int f=0; f<2; ++f)
                CUDA(cudaMemcpyAsync(next + f*stride, last_output + f*last_stride + last_offset,
                                     depth*bytes, cudaMemcpyDeviceToDevice, compute.s));
        }
        const auto wait = Clock::now();
        CUDA(cudaStreamSynchronize(compute.s));
        r.wait += since(wait);
        r.kernel += elapsed(res_begin, res_end);
        const double gpu_epoch_ms=since(gpu_epoch_begin);
        if(cpu.worker.joinable()) {
            const auto blocked=Clock::now();
            cpu.worker.join();
            r.dynamic_cpu_wait+=since(blocked);
            if(cpu_error)std::rethrow_exception(cpu_error);
            r.cpu+=cpu_ms;
            r.cpu_plane_updates+=cpu_updates;
            r.dynamic_cpu_claims+=cpu_claims; r.dynamic_cpu_tiles+=cpu_tiles;
            if(cpu_sample)r.dynamic_cpu_sample=cpu_sample;
        }
        if(feedback) {
            // Closed-loop prefix allocation. The measured GPU-side makespan
            // includes resident compute, staging and dispatch. Estimate the
            // slope conservatively and damp changes to avoid oscillation.
            r.feedback_last_tiles=fixed_tiles;
            if(left>t&&shareable>0&&cpu_tiles>0) {
                const double c=cpu_ms/cpu_tiles;
                const double g=gpu_epoch_ms/std::max(1,count-fixed_tiles);
                const double delta=0.5*(gpu_epoch_ms-cpu_ms)/std::max(1e-9,c+g);
                const double bounded=std::clamp(delta,-double(shareable),double(shareable));
                const int next_tiles=std::clamp(fixed_tiles+int(std::lround(bounded)),1,shareable);
                if(next_tiles!=fixed_tiles)++r.feedback_changes;
                fixed_tiles=next_tiles;
            }
        }
        std::swap(old, next);
        std::swap(src, dst);
        std::swap(src_stride, dst_stride);
        left -= t;
    }
    r.ms = since(begin);
    const auto gather = Clock::now();
    for (int f=0; f<2; ++f) {
        if (src != state.data())
            std::memcpy(state.data() + f*n, src + f*src_stride, spill*sizeof(float));
        CUDA(cudaMemcpy(state.data() + f*n + spill, old + f*stride + depth*p,
                        (resident-depth)*bytes, cudaMemcpyDeviceToHost));
    }
    r.team_gather_ms = since(gather);
    r.ooc_d2h += 2*(resident-depth)*bytes;
    return r;
}
