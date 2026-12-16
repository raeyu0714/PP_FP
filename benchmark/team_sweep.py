"""Paired team CPU/GPU crossover tests. Launch via scripts/bench.sh team."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile

import numpy as np
from run import ALL, SMOKE, check, make_input, run

MiB, GiB = 1 << 20, 1 << 30
GPU, TAIL, HYB = "gpu-team", "gpu-team-tail", "hybrid-team"


def available_ram():
    # Conservative: don't assume charged file cache can be reclaimed.
    info = Path("/proc/meminfo").read_text().splitlines()
    caps = [int(l.split()[1])*1024 for l in info if l.startswith("MemAvailable:")]
    for entry in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, rel = entry.split(":", 2)
        if controllers and "memory" not in controllers.split(","):
            continue
        root = Path("/sys/fs/cgroup")
        limit, used = "memory.max", "memory.current"
        if controllers:
            root = root / "memory"
            limit, used = "memory.limit_in_bytes", "memory.usage_in_bytes"
        p = root / rel.lstrip("/")
        while root == p or root in p.parents:
            if (p / limit).is_file():
                n = (p / limit).read_text().strip()
                if n.isdigit():
                    caps.append(int(n)-int((p / used).read_text()))
            if p == root:
                break
            p = p.parent
    if os.getenv("SLURM_MEM_PER_NODE"):
        caps.append(int(os.environ["SLURM_MEM_PER_NODE"])*MiB)
    return min(caps)


def preflight(scratch, size, large):
    # size = whole-domain FP32 U/V ping-pong buffers. Large: two FP32 files,
    # no full FP64 file. Quick: input + FP64 reference + output.
    disk = shutil.disk_usage(scratch).free
    ram = available_ram()
    fs = subprocess.check_output(["stat", "-f", "-c", "%T", scratch], text=True).strip()
    need_disk = int((size if large else 2*size)*1.1) + 128*MiB
    need_ram = int(size*(1.25 if large else 2.5)) + (2*GiB if large else 192*MiB)
    if fs in ("tmpfs", "ramfs"):
        need_ram += need_disk
    print(f"RAM free/required={ram/GiB:.2f}/{need_ram/GiB:.2f} GiB; "
          f"{fs} scratch free/required={disk/GiB:.2f}/{need_disk/GiB:.2f} GiB (check user quota separately)")
    if disk < need_disk or ram < need_ram:
        raise RuntimeError("Insufficient RAM or scratch for this sweep. Use team quick or change TEAM_SCRATCH/TEAM_MEM.")


def fill(src, dims):
    # Nonuniform throughout: both owners and every cut see active data, not
    # just the centered disturbance from the original R14 timing case.
    x, y, z, _ = dims
    rng = np.random.default_rng(42)
    with src.open("wb") as stream:
        for base in (0.68, 0.15):
            for i in range(0, z, 8):
                buf = rng.random((min(8, z-i), y, x), dtype=np.float32)
                buf *= .08
                buf += base
                buf.tofile(stream)


def sample_check(src, dst, dims, cuts):
    """Independent FP64 dependency cubes. Only the center is scored per cube."""
    x, y, z, steps = dims
    shape = (2, z, y, x)
    if dst.stat().st_size != 8*x*y*z:
        raise ValueError("bad output length")
    before, after = [np.memmap(p, dtype="<f4", mode="r", shape=shape) for p in (src, dst)]
    centers = {(j, y//2, x//2) for k in cuts for j in (k-1, k, k+1, k+2) if 0 <= j < z}
    for k in (0, 1, z//2, z-2, z-1):
        for j, i in ((0, 1), (1, 0), (y//2, x//2), (y-2, x-2), (y-1, x-1)):
            centers.add((k, j, i))
    rng = np.random.default_rng(7)
    centers.update(map(tuple, rng.integers(0, [z, y, x], (16, 3))))
    worst = 0
    core = np.s_[1:-1, 1:-1, 1:-1]
    for pt in sorted(centers):
        slices = tuple(slice(max(0, j-steps), j+steps+1) for j in pt)
        center = tuple(j-s.start for j, s in zip(pt, slices))
        a, b = before[(slice(None), *slices)].astype(np.float64)
        for _ in range(steps):
            def lap(u):
                return (u[:-2,1:-1,1:-1] + u[2:,1:-1,1:-1] + u[1:-1,:-2,1:-1]
                        + u[1:-1,2:,1:-1] + u[1:-1,1:-1,:-2] + u[1:-1,1:-1,2:] - 6*u[core])
            q = a[core]*b[core]**2
            a[core] += .16*lap(a) - q + .035*(1-a[core])
            b[core] += .08*lap(b) + q - .097*b[core]
        expected = np.array([a[center], b[center]])
        actual = after[(slice(None), *pt)]
        err = np.max(np.abs(actual-expected)/(1.5e-4 + 2e-5*np.abs(expected)))
        if not np.isfinite(err) or err > 1:
            raise ValueError(f"sample mismatch z,y,x={pt}: {err}")
        worst = max(worst, float(err))
    return worst


def validate(m, mode, dims, cut, cap):
    x, y, z, steps = dims
    cpu = (z-2 if mode == "cpu" else cut if mode == HYB else 0)*steps
    if int(m["CPU_PLANE_UPDATES"]) != cpu or int(m["GPU_PLANE_UPDATES"]) != (z-2)*steps-cpu:
        raise ValueError(f"{mode}: wrong CPU/GPU workload: {m}")
    for key in ("TIME_MS", "READY_MS"):
        if not math.isfinite(float(m[key])) or (steps and float(m[key]) <= 0):
            raise ValueError(f"{mode}: invalid {key}")
    if not steps or mode == "cpu":
        return
    byte_count = int(m["OOC_DEVICE_BYTES"])
    if not 0 < byte_count <= cap or int(m["OOC_CAP_BYTES"]) != cap:
        raise ValueError(f"{mode}: invalid cap or allocation: {m}")
    t = int(m["TEAM_T"])
    if t not in (1, 2) or t > steps:
        raise ValueError("bad temporal depth")
    if mode == TAIL:
        if not 0 < int(m["OOC_TAIL_PLANES"]) <= z-3 or int(m["OOC_SLAB_PLANES"]) < 1:
            raise ValueError("invalid tail extent")
        if min(int(m[k]) for k in ("OOC_SLABS", "OOC_H2D_BYTES", "OOC_D2H_BYTES")) < 1:
            raise ValueError("no tail staged")
    else:
        expected = 16*x*y*(z-cut+t-1 if mode == HYB else z)
        if byte_count != expected:
            raise ValueError(f"{mode}: expected {expected} allocated bytes, got {byte_count}")


def summarize(name, rows, eligible, trials):
    grp = {mode: [r for r in rows if r["mode"] == mode] for mode in {r["mode"] for r in rows}}
    best = min(eligible, key=lambda mode: median(r["ready_ms"] for r in grp[mode]))
    pairs = [a["ready_ms"]/b["ready_ms"] for a, b in zip(grp[best], grp[HYB])]
    candidate = trials >= 5 and median(pairs) >= 1.10 and min(pairs) > 1
    print(f"{name}: {best}/hybrid READY_MS ratio median={median(pairs):.4f}x "
          f"range={min(pairs):.4f}..{max(pairs):.4f}x; "
          f"{'candidate, repeat in a new allocation' if candidate else 'not a clear win'}")
    return candidate


def measure(a, writer, file, tmp, name, dims, depth, cut, t, smoke=False, large=False, estimate=None, fixed_protocol=False, report=None):
    x, y, z, steps = dims
    per_z = 16*x*y
    cap = per_z*depth
    ALL[name] = dims
    src, dst, ref = [tmp / f"{k}.bin" for k in ("in", "out", "ref")]
    if smoke:
        make_input(name, src, cut)
    else:
        fill(src, dims)
    env = os.environ.copy()
    for key in ("PPFP_CPU_PLANES", "PPFP_TEAM_T", "PPFP_OOC_BYTES"):
        env.pop(key, None)
    if not large:
        run(a.exe, "reference", dims, src, ref, env, a.timeout)
    if smoke or report is not None:
        env["PPFP_TEAM_T"] = str(t)
    modes = [GPU if z <= depth else TAIL, HYB]
    eligible = modes[:1]
    if GPU not in modes and (not large or z*per_z+256*MiB <= a.free):
        modes.append(GPU)  # anchor only, deliberately above budget
    if not large:
        if smoke or z == 256:
            modes.append("cpu")
    if not smoke and not large and z == 256:
        print("256^3: full-domain perturbation, not historical R14 input")
    # Select one cut and tail depth using separate, validated, unscored runs.
    tail_t = t
    if not smoke and not fixed_protocol:
        for mode, choices in ((HYB, sorted({cut, estimate})), (TAIL, [1, 2])):
            if mode not in modes or len(choices) == 1:
                continue
            results = {}
            for choice in choices:
                k = choice if mode == HYB else cut
                options = dict(env, PPFP_OOC_BYTES=str(cap), PPFP_TEAM_T=str(t if mode == HYB else choice))
                if mode == HYB:
                    options["PPFP_CPU_PLANES"] = str(k)
                m, _ = run(a.exe, mode, dims, src, dst, options, a.timeout)
                validate(m, mode, dims, k, cap)
                if large:
                    sample_check(src, dst, dims, {k, int(m.get("OOC_TAIL_PLANES", k))})
                else:
                    check(name, src, ref, dst, k)
                results[choice] = float(m["READY_MS"])
            selected = min(results, key=results.get)
            print(f"{name} unscored {mode} {'k' if mode == HYB else 'T'} ready_ms={results} selected={selected}")
            if mode == HYB:
                cut = selected
            else:
                tail_t = selected
    rows = []
    trials = 1 if smoke else a.repeat
    safe, total = None, None
    for trial in range(0 if smoke else -1, trials):
        idx = (trial + (a.pair_index if fixed_protocol else 0)) % len(modes)
        for mode in modes[idx:] + modes[:idx]:
            options = env.copy()
            budget = max(z*per_z, cap) if mode == GPU else cap
            options["PPFP_OOC_BYTES"] = str(budget)
            if mode == HYB:
                options["PPFP_CPU_PLANES"] = str(cut)
                options["PPFP_TEAM_T"] = str(t)
            if mode == TAIL:
                options["PPFP_TEAM_T"] = str(tail_t)
            m, wall = run(a.exe, mode, dims, src, dst, options, a.timeout)
            validate(m, mode, dims, cut, budget)
            if fixed_protocol:
                if int(m["TEAM_T"]) != t:
                    raise RuntimeError(f"{mode} fell back from T={t}: do not compare this run")
                free, total = int(m["CUDA_FREE_BYTES"]), int(m["CUDA_TOTAL_BYTES"])
                if report is not None:
                    check_report_capacity(report, free, total)
                else:
                    check_ten_capacity(free, total)
            if mode == GPU and steps:
                safe, total = int(m["CUDA_FREE_BYTES"]), int(m["CUDA_TOTAL_BYTES"])
            if large:
                cuts = {cut}
                if mode == TAIL:
                    k = int(m["OOC_TAIL_PLANES"])
                    cuts.update(range(k, 0, -int(m["OOC_SLAB_PLANES"])))
                error = sample_check(src, dst, dims, cuts)
            else:
                error = check(name, src, ref, dst, cut)
            if trial < 0:
                continue
            row = dict(case=name, nx=x, ny=y, nz=z, steps=steps, mode=mode, trial=trial,
                       target_t=options.get("PPFP_TEAM_T", "auto"),
                       cap_bytes=cap, eligible_gpu=int(mode in eligible), cpu_planes=cut if mode == HYB else 0,
                       ready_ms=float(m["READY_MS"]), solver_ms=float(m["TIME_MS"]), process_ms=wall,
                       status="SAMPLE_FP64" if large else "FULL_FP64", error_ratio=error, metrics_json=json.dumps(m))
            writer.writerow(row)
            file.flush()
            rows.append(row)
    for mode in modes:
        data = [r for r in rows if r["mode"] == mode]
        times = [median(float(r[key]) for r in data) for key in ("ready_ms","solver_ms","process_ms")]
        actual_t = json.loads(data[0]["metrics_json"]).get("TEAM_T", "-")
        metrics = [json.loads(r["metrics_json"]) for r in data]
        h2d, d2h, kernel, cpu = (median(float(r.get(k, 0)) for r in metrics) for k in
                                  ("OOC_H2D_BYTES", "OOC_D2H_BYTES", "KERNEL_MS", "CPU_MS"))
        print(f"{name} T{actual_t} {mode} cap={cap/MiB:g}MiB k={data[0]['cpu_planes']} "
              f"ready/solve/process ms={times[0]:.3f}/{times[1]:.3f}/{times[2]:.3f} {data[0]['status']}"
              f" H2D/D2H MiB={h2d/MiB:.2f}/{d2h/MiB:.2f} GPU/CPU ms={kernel:.3f}/{cpu:.3f}"
              + (" above-budget anchor" if mode == GPU and z > depth else ""))
    if smoke:
        return safe, total
    if fixed_protocol:
        by_mode = {r["mode"]: r for r in rows}
        for r in by_mode.values():
            m = json.loads(r["metrics_json"])
            extra = r["ready_ms"] - r["solver_ms"]
            print(f"{r['mode']} non-loop READY_MS-TIME_MS={extra:.3f} ms "
                  "(setup, final gather, teardown; excludes file I/O and context init)")
            if "TEAM_SETUP_MS" in m and "TEAM_GATHER_MS" in m:
                setup, gather = float(m["TEAM_SETUP_MS"]), float(m["TEAM_GATHER_MS"])
                print(f"{r['mode']} setup={setup:.3f} ms gather={gather:.3f} ms "
                      f"other non-loop={extra-setup-gather:.3f} ms")
        gpu = eligible[0]
        ratio = by_mode[gpu]["ready_ms"]/by_mode[HYB]["ready_ms"]
        print(f"One scored pair: {gpu}/{HYB} READY_MS={ratio:.4f}x; "
              "report this as a screen, not an independently reproduced speedup.")
        return False
    return summarize(name, rows, eligible, trials)


def calibrate(a, tmp):
    # One small, independent pilot. Never optimize cuts on the scored trials.
    dims = (256, 256, 128, 5)
    src, dst, ref = [tmp / f"{k}.bin" for k in ("pilot", "out", "ref")]
    ALL["pilot"] = dims
    fill(src, dims)
    env = dict(os.environ, PPFP_OOC_BYTES=str(128*MiB))
    run(a.exe, "reference", dims, src, ref, env, a.timeout)
    times = []
    for mode in ("cpu", GPU):
        m, _ = run(a.exe, mode, dims, src, dst, env, a.timeout)
        validate(m, mode, dims, 0, 128*MiB)
        check("pilot", src, ref, dst, 0)
        times.append(float(m["TIME_MS"]))
    share = times[1]/sum(times)
    print(f"Pilot CPU/GPU solver ms: {times}; predicted CPU fraction {share:.6f} (before halo)")
    src.unlink()
    ref.unlink()
    dst.unlink()
    return share


def physical_plan(free, total, sizes=None):
    """Use post-context free memory for caps; total memory for strict overflow."""
    per_z = 16 * 1024**2
    headroom = 512 * MiB
    depth = (free - headroom) // per_z
    if not (0 < free <= total and 1024 <= depth <= 2304):
        raise ValueError("Physical preset needs ~16.5–36.5 GiB free VRAM; use team quick otherwise")
    first = total // per_z + 1
    if sizes is None:
        sizes = [depth - 8, first]
        if 36 * GiB > total:
            sizes.append(2304)
    sizes = sorted(set(sizes))
    if not sizes or not (16 <= sizes[0] <= sizes[-1] <= 2560):
        raise ValueError("Physical preset supports Z=16..2560; choose TEAM_Z or another GPU")
    cases = []
    for z in sizes:
        size = per_z * z
        kind = ("resident" if z <= depth else
                "physical-overflow" if size > total else "budget-spill")
        cases.append(dict(z=z, layout_bytes=size, kind=kind,
                          eligible_gpu=GPU if kind == "resident" else TAIL))
    return dict(observed_free_bytes=free, reported_total_bytes=total, headroom_bytes=headroom,
                cap_bytes=depth * per_z, cap_planes=depth, first_overflow_z=first, cases=cases)


TEN_DIMS = (1024, 1024, 2007, 10)
TEN_CAP = 32598130688
TEN_CUT = 65
TEN_DEPTH = 2
TEN_PLANE_BYTES = 16 * TEN_DIMS[0] * TEN_DIMS[1]
TEN_HEADROOM = 256 * MiB


def check_ten_capacity(free, total):
    layout = TEN_PLANE_BYTES * TEN_DIMS[2]
    if not 0 < free <= total:
        raise RuntimeError(f"Invalid CUDA memory observation: free={free} total={total}")
    if total >= layout:
        raise RuntimeError(f"Z=2007 is not physical overflow: layout={layout} CUDA total={total}")
    if free < TEN_CAP + TEN_HEADROOM:
        raise RuntimeError(f"Z=2007 fixed cap={TEN_CAP} plus {TEN_HEADROOM} headroom unavailable: "
                           f"free={free}; retry on another idle GPU, do not lower the cap")


def ten_run(a, writer, f, tmp, free, total):
    check_ten_capacity(free, total)
    x, y, z, steps = TEN_DIMS
    layout = TEN_PLANE_BYTES * z
    depth = TEN_CAP // TEN_PLANE_BYTES
    plan = dict(nx=x, ny=y, nz=z, steps=steps, cap_bytes=TEN_CAP, cpu_planes=TEN_CUT,
                team_t=TEN_DEPTH, headroom_bytes=TEN_HEADROOM, layout_bytes=layout,
                observed_free_bytes=free, reported_total_bytes=total,
                pair_index=a.pair_index, warmup_pairs=1, scored_pairs=1, validation="SAMPLE_FP64",
                protocol="locked ten-step versus existing 2-step physical overflow")
    (a.out / "physical-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Physical overflow: {x}x{y}x{z}, {steps} steps, fixed cap={TEN_CAP}, "
          f"T={TEN_DEPTH}, CPU k={TEN_CUT}; pair {a.pair_index+1}")
    if os.getenv("TEAM_PLAN_ONLY") == "1":
        print("Stopped after live plan; no large input or measured trials.")
        return
    preflight(a.scratch, layout, large=True)
    measure(a, writer, f, tmp, f"{x}x{y}x{z}-physical-overflow", TEN_DIMS, depth,
            TEN_CUT, TEN_DEPTH, large=True, fixed_protocol=True)


REPORT_CASES = {
    "fit": ("FIT30", 1935, "calibration-control", 0, False),
    "edge": ("EDGE31", 2007, "calibration", 0, True),
    "edge73": ("EDGE31-K73", 2007, "calibration-sensitivity", 8, True),
    "over": ("OVER34", 2176, "held-out", 0, True),
}


def report_plan(case):
    name, z, role, extra_cut, overflow = REPORT_CASES[case]
    nx, ny, _, steps = TEN_DIMS
    planes = TEN_CAP // (16*nx*ny)
    k_min = max(1, z - planes + TEN_DEPTH - 1)
    return dict(case=name, nx=nx, ny=ny, nz=z, steps=steps, role=role, overflow=overflow,
                eligible_gpu=TAIL if overflow else GPU, team_t=TEN_DEPTH, min_cpu_planes=k_min,
                cpu_planes=k_min+extra_cut, cap_bytes=planes*16*nx*ny, cap_planes=planes,
                layout_bytes=16*nx*ny*z, headroom_bytes=TEN_HEADROOM)


def check_report_capacity(plan, free, total):
    name, needed = plan["case"], plan["layout_bytes"]
    if not 0 < free <= total:
        raise RuntimeError(f"{name}: invalid CUDA memory observation free={free} total={total}")
    if (needed > total) != plan["overflow"]:
        raise RuntimeError(f"{name}: required physical class changed; layout={needed}, CUDA total={total}")
    cap, reserve = plan["cap_bytes"], plan["headroom_bytes"]
    if free < cap + reserve:
        raise RuntimeError(f"{name}: fixed cap={cap} plus {reserve} reserve unavailable: free={free}; "
                           "retry on an idle GPU, do not lower the cap")


def report_run(a, writer, f, tmp, free, total):
    plan = report_plan(a.report_case)
    check_report_capacity(plan, free, total)
    plan.update(observed_free_bytes=free, reported_total_bytes=total, pair_index=a.pair_index,
                warmup_pairs=1, scored_pairs=1, validation="SAMPLE_FP64",
                protocol="preregistered fixed T=2 pair, not a deployed adaptive scheduler")
    (a.out / "report-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    dims = tuple(plan[key] for key in ("nx", "ny", "nz", "steps"))
    print(f"{plan['case']} ({plan['role']}): {dims}, fixed cap={plan['cap_bytes']}, "
          f"T=2, CPU k={plan['cpu_planes']}, GPU={plan['eligible_gpu']}; pair {a.pair_index+1}")
    if os.getenv("TEAM_PLAN_ONLY") == "1":
        print("Stopped after live plan; no large input or measured trials.")
        return
    preflight(a.scratch, plan["layout_bytes"], large=True)
    measure(a, writer, f, tmp, plan["case"], dims, plan["cap_planes"], plan["cpu_planes"],
            plan["team_t"], large=True, fixed_protocol=True, report=plan)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--suite", choices=("smoke", "quick", "large", "physical", "ten", "report"), default="quick")
    p.add_argument("--pair-index", type=int, default=0)
    p.add_argument("--report-case", choices=REPORT_CASES)
    a = p.parse_args()
    if a.repeat < 1 or a.timeout < 1 or not a.scratch.is_dir():
        p.error("positive repeat/timeout and existing scratch directory required")
    if a.suite in ("ten", "report") and (a.repeat != 1 or a.pair_index < 0):
        p.error("the fixed protocol requires one pair per allocation (--repeat 1)")
    if (a.suite == "report") != (a.report_case is not None):
        p.error("provide --report-case exactly when using --suite report")
    a.exe = a.exe.resolve()
    a.out.mkdir(exist_ok=True, parents=True)
    fields = ("case nx ny nz steps mode trial target_t cap_bytes eligible_gpu cpu_planes ready_ms solver_ms "
              "process_ms status error_ratio metrics_json").split()
    with tempfile.TemporaryDirectory(dir=a.scratch) as work, (a.out / "team.csv").open("w", newline="") as f:
        tmp = Path(work)
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        # Preserve the original bidirectional perturbation, leave space for tail slots.
        observations = []
        for name, (x, y, z, steps) in SMOKE.items():
            z = max(z, 17)
            for t in ((1, 2) if steps >= 2 else (1,)):
                free, total = measure(a, writer, f, tmp, name, (x, y, z, steps),
                                      z-4+t-1, 4, t, smoke=True)
                if free:
                    observations.append((free, total))
        free, total = min(observations)
        a.free = free
        print(f"Post-context free={free/MiB:.1f} MiB, total={total/MiB:.1f} MiB")
        if a.suite == "smoke":
            return
        if a.suite == "report":
            report_run(a, writer, f, tmp, free, total)
            return
        if a.suite == "ten":
            ten_run(a, writer, f, tmp, free, total)
            return
        physical = a.suite == "physical"
        large = physical or a.suite == "large"
        steps = int(os.getenv("TEAM_STEPS", "10"))
        if not 2 <= steps <= (20 if large else 100):
            p.error("TEAM_STEPS must be 2..100 for quick, 2..20 for large")
        side = 1024 if large else 256
        per_z = 16*side*side
        z_override = os.getenv("TEAM_Z")
        if physical:
            override = list(map(int, z_override.split(","))) if z_override else None
            plan = physical_plan(free, total, override)
            plan.update(nx=side, ny=side, steps=steps, trials=a.repeat, validation="SAMPLE_FP64")
            depth = plan["cap_planes"]
            sizes = [c["z"] for c in plan["cases"]]
            (a.out / "physical-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
            print(f"Physical sweep cap={plan['cap_bytes']/GiB:.3f} GiB ({depth} planes), "
                  f"first strictly oversized Z={plan['first_overflow_z']}")
            for c in plan["cases"]:
                print(f"Planned Z={c['z']}: {c['layout_bytes']/GiB:.3f} GiB "
                      f"{c['kind']}, compare {c['eligible_gpu']} vs {HYB}")
            if os.getenv("TEAM_PLAN_ONLY") == "1":
                print("Stopped after live plan; no large input or measured trials.")
                return
        elif large:
            depth = (free-512*MiB)//per_z
            if not 1024 <= depth <= 2304:
                raise RuntimeError("Large preset requires ~16.5–36.5 GiB free VRAM; use team quick.")
            sizes = sorted({1024, depth-8, depth+8, total//per_z+1, 2304})
        else:
            depth, sizes = 224, [128, 224, 228, 256]
            if free < (max(sizes)+128)*per_z:
                raise RuntimeError("Insufficient VRAM even for quick test.")
        if z_override and not physical:
            sizes = sorted(set(map(int, z_override.split(","))))
            if min(sizes) < 16 or max(sizes) > (2560 if large else 512):
                raise ValueError("TEAM_Z outside supported range")
            if not large and free < (max(sizes)+128)*per_z:
                raise RuntimeError("Not enough VRAM for quick above-budget anchors.")
        # The physical suite can finish a smaller case even if a larger one
        # runs out of capacity; check each before writing, not after filling.
        preflight(a.scratch, 128*MiB if physical else max(per_z*max(sizes), 128*MiB),
                  large and not physical)
        share = calibrate(a, tmp)
        wins = []
        for z in sizes:
            if physical:
                print(f"Preflight before Z={z}, {per_z*z/GiB:.3f} GiB full layout")
                preflight(a.scratch, per_z*z, large=True)
            cap_kind = "resident" if z <= depth else ("physical-overflow" if z*per_z > total else "budget-spill")
            name = f"{side}x{side}x{z}-{cap_kind}"
            # T=2 GPU slab includes one additional halo plane at the internal cut.
            k_min = max(1, z-depth+1)
            estimate = max(k_min, min(z-3, round((z-2)*share)))
            if measure(a, writer, f, tmp, name, (side, side, z, steps), depth, k_min, 2,
                       large=large, estimate=estimate):
                wins.append(z)
            if physical:
                for fname in ("in.bin", "out.bin"):
                    (tmp / fname).unlink(missing_ok=True)
        print(f"Screened Z={sizes}, candidate Z={wins}; no interpolation. "
              "Repeat candidates independently before claiming an interval.")


if __name__ == "__main__":
    main()
