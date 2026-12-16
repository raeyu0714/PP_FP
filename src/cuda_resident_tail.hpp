#pragma once
// Included inside cuda.cu's private namespace, after team_launch.
// A GPU-only comparison under the same device-buffer budget as Hybrid.
// Keep the high-Z suffix resident; process the low-Z spill in a small ring.
// Only the old generation is ever read, including across the internal seam.
Result team_tail(Shape s, std::vector<float>& state, std::size_t cap, int depth) {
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
    const int tile = std::min(preferred, std::max(depth, budget / 16));
    const int staging = tile + 2 * depth;
    const int resident = budget - slots * staging;
    if (resident < min_res) throw std::logic_error("invalid tail plan");
    const int base = s.nz - resident;     // global Z of the resident's local plane zero
    const int k = base + depth - 1;        // [1,k] is streamed, [k+1,NZ-2] stays resident
    const int count = 1 + (k - 1) / tile;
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
    std::vector<float> second(direct ? 0 : 2*spill);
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
            for (int f=0; f<2; ++f)
                std::memcpy(dst + f*dst_stride + job.start*p, locked.p + (4*i+2+f)*work, job.planes*bytes);
            r.commit += since(start);
        }
        job.planes = 0;
    };

    const auto begin = Clock::now();
    r.team_setup_ms = std::chrono::duration<double,std::milli>(begin-setup).count();
    for (int left=s.steps; left>0; ) {
        const int t = std::min(left, depth);
        res_begin.record(compute);
        team_launch(old, next, fixed, compute, t);
        res_end.record(compute);
        r.gpu_plane_updates += static_cast<long long>(resident-depth-1) * t;
        const float* last_output = nullptr;
        std::size_t last_stride=0, last_offset=0;
        // Short tile first, so that the final tile always supplies an entire
        // depth-wide seam. Do not pad beyond the true fixed z=0 face.
        for (int j=0, first=1; j<count; ++j) {
            const int i = j % slots;
            drain(i);
            auto& job = q[i];
            const int core = j ? tile : 1 + (k-1)%tile;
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
                for (int f=0; f<2; ++f)
                    std::memcpy(locked.p + (4*i+f)*work, src + f*src_stride + lo*p, host*bytes);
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
            r.gpu_plane_updates += static_cast<long long>(core) * t;
            if (j == count-1) {
                last_output = out;
                last_stride = m;
                last_offset = offset + p*(core-depth);
            }
            first += core;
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
