"""Locked, generated-memory PP_FP scaling runs; orchestration in scripts/team.sh."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import time

from team_sweep import GPU, HYB, TAIL, GiB, MiB, TEN_CAP, TEN_HEADROOM, available_ram, validate

MODES = (TAIL, HYB)
DYN = "hybrid-team-dynamic"
PLANE = 16 * 1024**2
GUARD_SECONDS = 220.0
TARGET_SECONDS = 180.0
MIN_LONG_STEPS = 22
MAX_LONG_STEPS = 8192


def write(path, doc):
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")


def capacity(m, nz, cap=TEN_CAP):
    free, total = (int(m[k]) for k in ("CUDA_FREE_BYTES", "CUDA_TOTAL_BYTES"))
    if not 0 < free <= total or PLANE*nz <= total:
        raise ValueError(f"not a strict physical overflow: Z={nz}, free={free}, total={total}")
    if free < cap + TEN_HEADROOM:
        raise ValueError(f"fixed cap {cap} + reserve {TEN_HEADROOM} unavailable, free={free}; do not lower cap")
    return free, total


def coordinates(m):
    values = {}
    for entry in m["VALIDATION_VALUES"].split(";"):
        x, y, z, u, v = entry.split(":")
        xyz = (int(x), int(y), int(z))
        uv = (float(u), float(v))
        if xyz in values or not all(map(math.isfinite, uv)):
            raise ValueError("duplicated or non-finite generated validation sample")
        values[xyz] = uv
    if not values:
        raise ValueError("empty generated validation samples")
    return values


def parity(a, b, steps):
    va, vb = coordinates(a), coordinates(b)
    if va.keys() != vb.keys():
        raise ValueError("generated validation sites differ between modes")
    tol_abs, tol_rel = ((5e-6, 2e-5) if steps <= 20 else (2e-5, 2e-4))
    errors = [(abs(u-v), abs(u-v)/(tol_abs + tol_rel*max(abs(u), abs(v))))
              for p in va for u, v in zip(va[p], vb[p])]
    worst_abs, worst_ratio = (max(t[i] for t in errors) for i in (0, 1))
    if worst_ratio > 1:
        raise ValueError(f"generated common samples disagree, max ratio {worst_ratio:.3g} > 1")
    return dict(sites=len(va), worst_abs=worst_abs, worst_ratio=worst_ratio)


def dynamic_work(m, dims, cap):
    """Check actual completed plane-step updates, not a chosen split."""
    _, _, z, steps = dims
    def val(key):
        return int(m[key])
    cpu, gpu = val("CPU_PLANE_UPDATES"), val("GPU_PLANE_UPDATES")
    tail = val("OOC_TAIL_PLANES")
    spill = val("DYNAMIC_SPILL_GPU_PLANE_UPDATES")
    resident = val("DYNAMIC_RESIDENT_GPU_PLANE_UPDATES")
    if not (0 < tail <= z-3 and 0 < gpu and 0 <= cpu and cpu+gpu == (z-2)*steps):
        raise ValueError("dynamic run did not cover all physical interior plane updates exactly")
    if (cpu+spill != tail*steps or resident != (z-2-tail)*steps
            or gpu != spill+resident or min(spill, resident) < 1):
        raise ValueError("dynamic run did not stage GPU spill and complete its resident work")
    if (val("DYNAMIC_EPOCHS") != (steps+1)//2 or val("DYNAMIC_GPU_CLAIMS") < 1
            or not 0 <= val("DYNAMIC_CPU_CLAIMS") <= val("DYNAMIC_CPU_TILES")
            or bool(val("DYNAMIC_CPU_TILES")) != bool(cpu)):
        raise ValueError("invalid dynamic epoch or claim counts")
    if not (val("OOC_CAP_BYTES") == cap and 0 < val("OOC_DEVICE_BYTES") <= cap):
        raise ValueError("dynamic run changed the fixed device budget")
    wait = float(m["DYNAMIC_CPU_WAIT_MS"])
    if not math.isfinite(wait) or wait < 0 or val("DYNAMIC_CPU_THREADS") < 1:
        raise ValueError("invalid CPU worker or wait counter")
    return dict(cpu_plane_updates=cpu, gpu_plane_updates=gpu, gpu_streamed_plane_updates=spill,
                gpu_resident_plane_updates=resident, spill_planes=tail,
                cpu_fraction_of_spill=cpu/(tail*steps), epochs=val("DYNAMIC_EPOCHS"),
                cpu_claims=val("DYNAMIC_CPU_CLAIMS"), cpu_tiles=val("DYNAMIC_CPU_TILES"),
                gpu_claims=val("DYNAMIC_GPU_CLAIMS"), cpu_worker_threads=val("DYNAMIC_CPU_THREADS"),
                cpu_wait_ms=wait)


def native(a, mode, dims, cut, cap, log_name, *, fixed_percent=None):
    env = dict(os.environ, PPFP_OOC_BYTES=str(cap), PPFP_TEAM_T="2",
               PPFP_VALIDATION_CUT=str(cut))
    env.pop("PPFP_DYNAMIC_FIXED_PERCENT", None)
    env.pop("PPFP_DYNAMIC_CHUNK", None)
    if mode == DYN:
        # Leave both Slurm cores available to the CUDA coordinator and CPU
        # worker. libgomp `close` can pin the parent before std::thread starts.
        env["OMP_PROC_BIND"] = "false"
        if fixed_percent is not None:
            env["PPFP_DYNAMIC_FIXED_PERCENT"] = str(fixed_percent)
    if mode == HYB:
        env["PPFP_CPU_PLANES"] = str(cut)
    else:
        env.pop("PPFP_CPU_PLANES", None)
    log = a.out / (log_name + ".txt")
    timeout = min(a.timeout, a.deadline - time.time())
    if timeout <= 1:
        raise RuntimeError("job wall budget exhausted before subprocess launch")
    print(f"{log_name}: {mode}, geometry={dims}, cap={cap}, timeout={timeout:.1f}s",
          flush=True)
    t = time.perf_counter()
    with log.open("w") as out:
        proc = subprocess.run([str(a.exe), mode, *map(str, dims), "@generated", "@validate"],
                              env=env, text=True, stdout=out, stderr=subprocess.STDOUT,
                              timeout=timeout)
    process_ms = (time.perf_counter() - t)*1000
    txt = log.read_text()
    if proc.returncode:
        raise RuntimeError(f"{mode} exit {proc.returncode}; {log}: {txt[-1400:]}")
    m = dict(re.findall(r"\b([A-Za-z_][A-Za-z_0-9]*)=([^\s]+)", txt))
    work = dynamic_work(m, dims, cap) if mode == DYN else None
    if mode != DYN:
        validate(m, mode, dims, cut, cap)
    expected = "fp64_spots" if dims[-1] <= 20 else "finite_spots"
    if (m["GENERATED"], m["GENERATED_SEED"], m["VALIDATION"], m["TEAM_T"]) != ("1", "42", expected, "2"):
        raise ValueError(f"unexpected solver/validation protocol in {log}")
    if int(m["VALIDATION_SPOTS"]) < 1:
        raise ValueError("no validation points")
    pts = coordinates(m)
    if any(not (0 <= x < dims[0] and 0 <= y < dims[1] and 0 <= z < dims[2])
           for x, y, z in pts):
        raise ValueError("invalid reported validation coordinates")
    if expected == "fp64_spots" and not 0 <= float(m["VALIDATION_MAX_RATIO"]) <= 1:
        raise ValueError("FP64 spots did not pass")
    loop, ready = (float(m[k]) for k in ("TIME_MS", "READY_MS"))
    if not 0 < loop <= ready <= process_ms + 1:
        raise ValueError("invalid measured timer scopes")
    print(f"{log_name}: ready/loop/process={ready/1000:.3f}/{loop/1000:.3f}/{process_ms/1000:.3f}s"
          f", validation={expected}, samples={len(pts)}", flush=True)
    result = dict(mode=mode, ready_ms=ready, loop_ms=loop, process_ms=process_ms, metrics=m)
    if work is not None:
        result.update(work=work, omp_proc_bind=env["OMP_PROC_BIND"], fixed_percent=fixed_percent)
        print(f"{log_name}: CPU/streamed GPU/resident GPU plane updates="
              f"{work['cpu_plane_updates']}/{work['gpu_streamed_plane_updates']}/"
              f"{work['gpu_resident_plane_updates']}; epochs={work['epochs']}", flush=True)
    return result


def native_case(a):
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    a.exe = a.exe.resolve()
    nz, steps = (2304 if a.stage == "36" else 3072), 10
    if a.stage == "dynamic":
        steps = a.steps
    dims0 = (33, 19, 35, 7)
    smoke_plane = 16*dims0[0]*dims0[1]
    c, d = 4, dims0[2]-3
    smoke = native(a, GPU, dims0, c, smoke_plane*dims0[2], "smoke-resident")
    for mode in MODES:
        probe = native(a, mode, dims0, c, smoke_plane*d, f"smoke-{mode}")
        parity(smoke["metrics"], probe["metrics"], dims0[-1])
    if a.stage == "dynamic" and a.mode == DYN:
        probe = native(a, DYN, dims0, c, smoke_plane*(dims0[2]-12),
                       "smoke-dynamic", fixed_percent=33)
        parity(smoke["metrics"], probe["metrics"], dims0[-1])
    free, total = capacity(smoke["metrics"], nz)
    ram, need = available_ram(), PLANE*nz*5//4 + 2*GiB
    if a.stage == "long48":
        plan = json.loads(a.plan.read_text())
        if (plan["revision"] != a.revision or plan["cap_bytes"] != TEN_CAP
                or plan["cuda_total"] != total):
            raise ValueError("long plan source/cap/device mismatch; recalibrate on this checkout and GPU")
        steps = plan["steps"]
        if not MIN_LONG_STEPS <= steps <= MAX_LONG_STEPS or steps % 2:
            raise ValueError("invalid long step count")
    cut = max(1, nz - (TEN_CAP//PLANE) + 1)  # T=2 adds a halo plane.
    print(f"Z={nz} dims=1024x1024x{nz} steps={steps} cut={cut} cap={TEN_CAP} free={free} total={total}; "
          f"host free/required={ram/GiB:.1f}/{need/GiB:.1f} GiB; no large scratch files")
    if os.getenv("TEAM_PLAN_ONLY") == "1":
        write(a.out/"plan-only.json", dict(nz=nz, steps=steps, cut=cut, cap_bytes=TEN_CAP,
                                          free_bytes=free, total_bytes=total, ram_bytes=ram, ram_required=need,
                                          mode=a.mode, fixed_percent=a.fixed_percent))
        print("Plan-only: no large allocation")
        return
    if ram < need:
        raise ValueError(f"insufficient job RAM: {ram} bytes, require {need}")
    if a.stage == "long48":
        predicted = plan["conservative_process_s"][a.mode]
        remaining = min(a.timeout, a.deadline - time.time())
        if not 0 < predicted <= remaining:
            raise ValueError(f"no time for planned {a.mode}: estimated {predicted:.1f}s, only {remaining:.1f}s left")
    dims = (1024, 1024, nz, steps)
    records = []
    if a.stage in ("long48", "dynamic"):
        modes = (a.mode,)
        trials = ("scored",)  # one large process; only the tiny gate warms up this job.
    else:
        modes = MODES if a.index % 2 == 0 else MODES[::-1]
        trials = ("warmup", "scored")
    for trial in trials:
        for mode in modes if trial == "scored" else modes[::-1]:
            row = native(a, mode, dims, cut, TEN_CAP, f"{trial}-{mode}",
                         fixed_percent=a.fixed_percent)
            capacity(row["metrics"], nz)
            if trial == "scored":
                records.append(row)
    result = dict(nz=nz, steps=steps, revision=a.revision, stage=a.stage, cuda_total=total,
                  cap_bytes=TEN_CAP, cut=cut, job=os.getenv("SLURM_JOB_ID"), records=records,
                  pair_index=a.index, node=socket.gethostname(),
                  cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"))
    if len(records) == 2:
        result["parity"] = parity(*(r["metrics"] for r in records), steps)
        times = {r["mode"]: r for r in records}
        result["ready_ratio_gpu_over_hybrid"] = times[TAIL]["ready_ms"]/times[HYB]["ready_ms"]
        print(f"Short one-pair screen (GPU / Hybrid ready): {result['ready_ratio_gpu_over_hybrid']:.4f}x")
    with (a.out/"big.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        fields = ("stage","nx","ny","nz","steps","mode","cpu_planes","cap_bytes","ready_ms","loop_ms","process_ms")
        work_keys = ("CPU_PLANE_UPDATES", "GPU_PLANE_UPDATES", "DYNAMIC_SPILL_GPU_PLANE_UPDATES",
                     "DYNAMIC_RESIDENT_GPU_PLANE_UPDATES", "DYNAMIC_EPOCHS") if a.stage == "dynamic" else ()
        w.writerow((*fields, *work_keys, "metrics_json"))
        for row in records:
            m = row["metrics"]
            cpu_planes = cut if row["mode"] == HYB else ("" if row["mode"] == DYN else 0)
            w.writerow((a.stage, *dims, row["mode"], cpu_planes, TEN_CAP,
                        row["ready_ms"], row["loop_ms"], row["process_ms"],
                        *(m.get(key, "") for key in work_keys), json.dumps(m)))
    write(a.out/"result.json", result)


def long_plan(paths, revision):
    worst = {m: [] for m in MODES}
    totals = set()
    for path in paths:
        r = json.loads(path.read_text())
        if (r["revision"] != revision or r["stage"] != "48" or r["nz"] != 3072
                or r["steps"] != 10 or r["cap_bytes"] != TEN_CAP or r["cut"] != 1130
                or set(x["mode"] for x in r["records"]) != set(MODES)):
            raise ValueError(f"wrong short-48 calibration: {path}")
        totals.add(r["cuda_total"])
        for x in r["records"]:
            m = x["metrics"]
            if (m["VALIDATION"], m["GENERATED_SEED"], m["TEAM_T"]) != ("fp64_spots", "42", "2"):
                raise ValueError(f"invalid calibration validation/depth/seed in {path}")
        parity(*(x["metrics"] for x in r["records"]), 10)
        for row in r["records"]:
            loop, ready, full = (row[k]/1000 for k in ("loop_ms", "ready_ms", "process_ms"))
            if not 0 < loop <= ready <= full < GUARD_SECONDS:
                raise ValueError("bad calibration timings")
            worst[row["mode"]].append((loop/10, full-loop))
    if len(totals) != 1:
        raise ValueError("calibrations must come from GPUs reporting the same device memory")
    rate = {m: max(v[0] for v in worst[m]) for m in MODES}
    outside = {m: max(v[1] for v in worst[m]) for m in MODES}
    # Protect both jobs, including cold generation/validation and observed non-loop
    # work. Allow 25% loop-rate drift, 50% overhead drift and 10 s extra per mode.
    limits = [MAX_LONG_STEPS, TARGET_SECONDS/rate[TAIL]]
    limits.extend((GUARD_SECONDS - 10 - 1.5*outside[m])/(1.25*rate[m]) for m in MODES)
    steps = int(min(limits))//2*2
    if steps < MIN_LONG_STEPS:
        raise RuntimeError(f"only {steps} safe predicted steps under both job budgets; no long run")
    return dict(cap_bytes=TEN_CAP, steps=steps, revision=revision, cuda_total=totals.pop(), target_gpu_loop_s=TARGET_SECONDS,
                rate_s_per_step=rate, outside_loop_s=outside, process_limit_s=GUARD_SECONDS,
                conservative_process_s={m: 1.25*rate[m]*steps + 1.5*outside[m] + 10 for m in MODES},
                expected_gpu_loop_s=rate[TAIL]*steps, calibrations=[str(p) for p in paths])


def compare(a, b):
    aa, bb = [json.loads(p.read_text()) for p in (a, b)]
    keys = ("steps", "revision", "nz", "cut", "cap_bytes", "stage", "cuda_total")
    if any(aa[k] != bb[k] for k in keys) or aa["stage"] != "long48":
        raise ValueError("long result protocols differ")
    x, y = (q["records"][0] for q in (aa, bb))
    if (x["mode"], y["mode"]) != MODES:
        raise ValueError("wrong long comparison modes")
    for row in (x, y):
        m = row["metrics"]
        if (m["VALIDATION"], m["GENERATED_SEED"], m["TEAM_T"]) != ("finite_spots", "42", "2"):
            raise ValueError("invalid long validation/depth/seed")
    p = parity(x["metrics"], y["metrics"], aa["steps"])
    return dict(**{k: aa[k] for k in keys}, gpu_job=aa["job"], hybrid_job=bb["job"], parity=p,
                ready_ratio_gpu_over_hybrid=x["ready_ms"]/y["ready_ms"],
                loop_ratio_gpu_over_hybrid=x["loop_ms"]/y["loop_ms"],
                validation="finite/physical-boundary checks and common-site parity, not FP64")


def compare_dynamic(paths):
    jobs = [json.loads(p.read_text()) for p in paths]
    first = jobs[0]
    keys = ("stage", "revision", "nz", "steps", "cap_bytes", "cut", "cuda_total", "pair_index")
    if first["stage"] != "dynamic" or any(any(j[k] != first[k] for k in keys) for j in jobs):
        raise ValueError("dynamic job protocols differ")
    if any(len(j["records"]) != 1 for j in jobs):
        raise ValueError("expected one measured mode in each dynamic allocation")
    rows = {}
    for job in jobs:
        row = job["records"][0]
        label = "fixed33" if row.get("fixed_percent") == 33 else row["mode"]
        if label in rows or row["metrics"]["VALIDATION"] != "fp64_spots":
            raise ValueError("duplicate mode or missing sampled FP64 validation")
        rows[label] = dict(row, job=job["job"], node=job["node"],
                           cuda_visible_devices=job.get("cuda_visible_devices"))
    if set(rows) not in ({TAIL, HYB, DYN}, {TAIL, HYB, DYN, "fixed33"}):
        raise ValueError("incomplete GPU-tail/static/dynamic comparison")
    ref, dyn = rows[TAIL], rows[DYN]
    for label, row in rows.items():
        if label == DYN or label == "fixed33":
            for key in ("OOC_TAIL_PLANES", "OOC_SLAB_PLANES", "OOC_DEVICE_BYTES"):
                if int(row["metrics"][key]) != int(ref["metrics"][key]):
                    raise ValueError(f"{label}: {key} differs from pure GPU tail at the same cap")
    checks = {label: parity(ref["metrics"], row["metrics"], first["steps"])
              for label, row in rows.items() if label != TAIL}
    ratios = {label: {kind: row[f"{kind}_ms"]/dyn[f"{kind}_ms"] for kind in ("ready", "loop", "process")}
              for label, row in rows.items() if label != DYN}
    useful = dyn["work"]["cpu_plane_updates"] > 0 and dyn["work"]["gpu_streamed_plane_updates"] > 0
    return dict(**{k: first[k] for k in keys}, modes=rows, parity_with_gpu_tail=checks,
                useful_mixed_work=useful, matched_node=len({r["node"] for r in rows.values()}) == 1,
                ratios_over_dynamic=ratios, interpretation="one matched screen across separate allocations")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("--stage", choices=("36","48","long48","dynamic"), required=True)
    run.add_argument("--mode", choices=(*MODES, DYN))
    run.add_argument("--steps", type=int, default=12)
    run.add_argument("--fixed-percent", type=int, choices=(33,))
    run.add_argument("--plan", type=Path)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--exe", type=Path, required=True)
    run.add_argument("--revision", required=True)
    run.add_argument("--index", type=int, default=0)
    run.add_argument("--timeout", type=float, default=260)
    run.add_argument("--deadline", type=float, required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--revision", required=True)
    plan.add_argument("--out", type=Path, required=True)
    plan.add_argument("calibration", nargs="+", type=Path)
    pair = sub.add_parser("compare")
    pair.add_argument("--out", type=Path, required=True)
    pair.add_argument("gpu", type=Path)
    pair.add_argument("hybrid", type=Path)
    dynamic = sub.add_parser("compare-dynamic")
    dynamic.add_argument("--out", type=Path, required=True)
    dynamic.add_argument("results", nargs="+", type=Path)
    a = p.parse_args()
    if a.action == "run":
        if a.stage == "long48" and (a.mode is None or a.plan is None):
            p.error("long48 requires --mode and --plan")
        if a.stage == "dynamic" and (a.mode is None or not 4 <= a.steps <= 20 or a.steps % 2):
            p.error("dynamic requires --mode and an even --steps in 4..20")
        if a.stage != "dynamic" and (a.mode == DYN or a.fixed_percent is not None):
            p.error("dynamic options require --stage dynamic")
        if a.fixed_percent is not None and a.mode != DYN:
            p.error("fixed fraction only applies to hybrid-team-dynamic")
        native_case(a)
    else:
        if a.action == "plan":
            result = long_plan(a.calibration, a.revision)
        elif a.action == "compare":
            result = compare(a.gpu, a.hybrid)
        else:
            result = compare_dynamic(a.results)
            for mode, ratios in result["ratios_over_dynamic"].items():
                print(f"{mode}/dynamic ready={ratios['ready']:.4f}x, loop={ratios['loop']:.4f}x, "
                      f"process={ratios['process']:.4f}x")
            if not result["matched_node"]:
                print("Jobs ran on different nodes; confirm timings on the same GPU4 host.")
            if not result["useful_mixed_work"]:
                print("No mixed dynamic spill work was observed; timings are diagnostic only.")
            print("One matched FP64 spot-checked screen across separate allocations; repeat before promotion.")
        write(a.out, result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
