#!/usr/bin/env python3
"""Run the frozen PP_FP report matrix one mode per Slurm allocation."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import socket
from statistics import median
import subprocess
import time

from team_big import (
    DYN, GPU, HYB, TAIL, GiB, TEN_CAP, TEN_HEADROOM,
    available_ram, coordinates, native, parity, validate, write,
)

# Edit neither dimensions nor step count after selecting the report cases.
MAIN_CASES = {
    "S1": (256, 256, 256, 12),
    "S2": (256, 256, 256, 120),
    "M1": (512, 512, 512, 120),
    "F30A": (1024, 1024, 1920, 24),
    "F30B": (1024, 2048, 960, 24),
    "O34A": (1024, 1024, 2176, 12),
    "O34B": (1024, 2048, 1088, 12),
    "O48": (1024, 1024, 3072, 12),
    "O64A": (1024, 1024, 4096, 32),
    "O64B": (1024, 2048, 2048, 32),
}
# Separate cohorts: never mix the short O64 validation probe with the original
# 32-step results, or the F30 Hybrid comparison with the CPU-only control.
FOLLOWUP_CASES = {
    "F30AH": MAIN_CASES["F30A"],
    "F30BH": MAIN_CASES["F30B"],
    "O64AS": (*MAIN_CASES["O64A"][:3], 12),
    "O64BS": (*MAIN_CASES["O64B"][:3], 12),
}
CASES = {**MAIN_CASES, **FOLLOWUP_CASES}
FIT_HYBRID_CUTS = {"F30AH": 16, "F30BH": 8}

MODES = {"resident": GPU, "cpu": "cpu", "tail": TAIL, "hybrid": HYB,
         "fixed33": DYN, "dynamic": DYN}
FIT = ("resident", "cpu")
OVERFLOW = ("tail", "hybrid", "fixed33", "dynamic")
STATES = ("PASS", "PLAN_ONLY", "UNAVAILABLE", "TIMEOUT", "ERROR", "MISSING")


class Unavailable(RuntimeError):
    pass


def protocol(case):
    x, y, z, steps = CASES[case]
    plane = 16*x*y
    layout = z*plane
    overflow = case.startswith("O")
    cap = TEN_CAP if overflow else layout
    cut = z - cap//plane + 1 if overflow else FIT_HYBRID_CUTS.get(case, 0)
    if (overflow or case in FIT_HYBRID_CUTS) and not 1 <= cut <= z-3:
        raise ValueError("invalid static T=2 cut")
    variants = OVERFLOW if overflow else ("resident", "hybrid") if cut else FIT
    return dict(case=case, nx=x, ny=y, nz=z, steps=steps, layout_bytes=layout,
                cap_bytes=cap, cut=cut, physical_overflow=overflow,
                variants=variants, team_t=2,
                validation="fp64_spots" if steps <= 20 else "finite_spots")


def sizes(p):
    return tuple(p[k] for k in ("nx", "ny", "nz", "steps"))


def case_plan(cases, index):
    for case in cases:
        variants = protocol(case)["variants"]
        rotate = index % len(variants)
        for variant in variants[rotate:] + variants[:rotate]:
            yield case, variant


def check_resources(p, available, total, ram):
    if not 0 < available <= total:
        raise ValueError("invalid CUDA memory telemetry")
    if (p["layout_bytes"] > total) != p["physical_overflow"]:
        raise Unavailable("GPU reports the wrong physical capacity class for this fixed case")
    if available < p["cap_bytes"]+TEN_HEADROOM:
        raise Unavailable("fixed device cap plus safety reserve does not fit live free VRAM")
    # Native host vectors, a bounded inference/validation workspace, and headroom.
    # With O64, this allows legacy Hybrid's large CPU prefix buffers as well.
    need = p["layout_bytes"]*5//4 + 2*GiB
    if ram < need:
        raise Unavailable(f"host RAM too low ({ram/GiB:.2f} GiB, require {need/GiB:.2f} GiB)")


def cpu_native(a, dims, cut, cap, name):
    """CPU-only has no CUDA/TEAM_T telemetry, but shares the same generated data."""
    env = dict(os.environ, OMP_NUM_THREADS="2", OMP_PROC_BIND="false",
               PPFP_VALIDATION_CUT=str(cut))
    out = a.out/f"{name}.txt"
    limit = min(a.timeout, a.deadline-time.time())
    if limit <= 1:
        raise subprocess.TimeoutExpired("cpu", limit)
    begin = time.perf_counter()
    with out.open("w") as stream:
        proc = subprocess.run([str(a.exe), "cpu", *map(str, dims), "@generated", "@validate"],
                              stdout=stream, stderr=subprocess.STDOUT, env=env, text=True,
                              timeout=limit)
    elapsed = (time.perf_counter()-begin)*1000
    text = out.read_text()
    if proc.returncode:
        raise RuntimeError(f"CPU process exited {proc.returncode}: {text[-900:]}")
    m = dict(re.findall(r"\b([A-Za-z_][A-Za-z_0-9]*)=([^\s]+)", text))
    validate(m, "cpu", dims, cut, cap)
    check_generated(m, dims)
    ready, loop = (float(m[x]) for x in ("READY_MS", "TIME_MS"))
    if not 0 < loop <= ready <= elapsed+1:
        raise ValueError("CPU timers not nested as expected")
    return dict(mode="cpu", ready_ms=ready, loop_ms=loop, process_ms=elapsed, metrics=m)


def check_generated(m, dims):
    status = "fp64_spots" if dims[-1] <= 20 else "finite_spots"
    if (m["GENERATED"], m["GENERATED_SEED"], m["VALIDATION"]) != ("1", "42", status):
        raise ValueError("unexpected input seed or validation scope")
    if (int(m["VALIDATION_SPOTS"]) < 1 or
            status == "fp64_spots" and not 0 <= float(m["VALIDATION_MAX_RATIO"]) <= 1):
        raise ValueError("invalid FP64 spot telemetry")
    if any(not (0 <= x < dims[0] and 0 <= y < dims[1] and 0 <= z < dims[2])
           for x, y, z in coordinates(m)):
        raise ValueError("generated validation sample outside the grid")


def measured(a, variant, dims, cut, cap, name):
    if min(a.timeout, a.deadline-time.time()) <= 1:
        raise subprocess.TimeoutExpired(variant, 0)
    if variant == "cpu":
        return cpu_native(a, dims, cut, cap, name)
    return native(a, MODES[variant], dims, cut, cap, name,
                  fixed_percent=33 if variant == "fixed33" else None)


def small_gate(a, p):
    # Exercise non-square XY, partial tiles, both edges and an odd step.
    # Swap the rectangular orientation to follow the selected large case.
    x, y = (21, 33) if p["nx"] < p["ny"] else (33, 21)
    z, steps = 39, 7
    dims = (x, y, z, steps)
    full = 16*x*y*z
    cap = 16*x*y*24 if p["physical_overflow"] else full
    cut = z - 24 + 1 if p["physical_overflow"] else min(p["cut"], z-3)
    reference = measured(a, "resident", dims, cut, full, "smoke-resident")
    if a.variant != "resident":
        # Force deterministic partial CPU work during the tiny dynamic gate.
        control = "fixed33" if a.variant == "dynamic" else a.variant
        probe = measured(a, control, dims, cut, cap, f"smoke-{control}")
        parity(reference["metrics"], probe["metrics"], steps)
    return reference["metrics"]


def run_case(a):
    p = protocol(a.case)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    a.out, a.exe = out, a.exe.resolve()
    # Baselines also get the full Slurm affinity mask, not only the scheduler
    # that starts an explicit CPU worker beside the CUDA coordinator.
    os.environ.update(OMP_NUM_THREADS="2", OMP_PROC_BIND="false", OPENBLAS_NUM_THREADS="1")
    result = dict(p, variant=a.variant, index=a.index, revision=a.revision, input_seed=42,
                  omp_threads=2, omp_proc_bind="false", node=socket.gethostname(),
                  cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"), job=os.getenv("SLURM_JOB_ID"),
                  same_shape_short_fp64=False)
    if a.variant not in p["variants"]:
        raise ValueError(f"{a.variant} does not belong in {a.case}")
    print(f"{a.case}: {sizes(p)} {a.variant} cap={p['cap_bytes']} cut={p['cut']}", flush=True)
    try:
        smoke = small_gate(a, p)
        result["small_fp64_gate"] = True
        ram = available_ram()
        free, total = (int(smoke[key]) for key in ("CUDA_FREE_BYTES", "CUDA_TOTAL_BYTES"))
        result.update(cuda_free=free, cuda_total=total, host_available=ram)
        print(f"Live CUDA free={free} total={total}; host available={ram}", flush=True)
        if os.getenv("TEAM_PLAN_ONLY") == "1":
            result["status"] = "PLAN_ONLY"
        else:
            check_resources(p, free, total, ram)
            row = measured(a, a.variant, sizes(p), p["cut"], p["cap_bytes"], "scored")
            m = row["metrics"]
            if a.variant != "cpu":
                live_free, live_total = (int(m[key]) for key in ("CUDA_FREE_BYTES", "CUDA_TOTAL_BYTES"))
                if live_total != total:
                    raise ValueError("live CUDA device changed between smoke and measured run")
                check_resources(p, live_free, live_total, ram)
            result.update(status="PASS", row=row, same_shape_short_fp64=p["steps"] <= 20)
            print(f"READY/LOOP/PROCESS={row['ready_ms']:.3f}/{row['loop_ms']:.3f}/"
                  f"{row['process_ms']:.3f} ms; validation={p['validation']}", flush=True)
            if a.variant in ("dynamic", "fixed33"):
                result["useful_mixed_work"] = (row["work"]["cpu_plane_updates"] > 0 and
                                               row["work"]["gpu_streamed_plane_updates"] > 0)
                if not result["useful_mixed_work"]:
                    print("No useful mixed spill work in this run; diagnostic only.", flush=True)
    except Unavailable as exc:
        result.update(status="UNAVAILABLE", diagnostic=str(exc))
    except subprocess.TimeoutExpired as exc:
        result.update(status="TIMEOUT", diagnostic=f"process exceeded remaining job budget: {exc.timeout}s")
    except Exception as exc:
        write(out/"result.json", dict(result, status="ERROR", diagnostic=str(exc)))
        raise
    write(out/"result.json", result)
    print(f"{a.case} {a.variant}: {result['status']}: {result.get('diagnostic','')}", flush=True)


def same_cohort(ref, row):
    keys = ("case","index","nx","ny","nz","steps","cap_bytes","cut","revision","input_seed",
            "omp_threads","omp_proc_bind","team_t","cuda_total","validation")
    if any(row[k] != ref[k] for k in keys):
        raise ValueError("matrix cohort changed revision, geometry, cap, steps, runtime or validation")


def read_requested(path):
    # A Slurm kill may prevent the worker from writing JSON; the launcher
    # ledger records which independent jobs were actually attempted.
    if not path.is_file():
        return {}
    lines = path.read_text().splitlines()
    requested = {}
    for line in lines:
        cols = line.split("\t")
        if len(cols) < 4 or not cols[0].isdigit():
            continue
        index, case, variant, rc = cols[:4]
        if case in CASES and variant in protocol(case)["variants"]:
            requested[(case, int(index), variant)] = rc
    return requested


def compare(paths, out):
    groups = {}
    for path in paths:
        r = json.loads(path.read_text())
        case, index, variant = (r[k] for k in ("case", "index", "variant"))
        p = protocol(case)
        if variant not in p["variants"] or r["status"] not in STATES[:-1]:
            raise ValueError(f"invalid {case} {variant} label/status: {path}")
        for k in ("nx","ny","nz","steps","cap_bytes","cut","team_t","validation"):
            if r[k] != p[k]:
                raise ValueError(f"unfrozen {k} in {path}")
        group = groups.setdefault((case, index), {})
        if variant in group:
            raise ValueError(f"duplicate matrix result for {case}/{index}/{variant}")
        group[variant] = r
    for (case, index, variant), rc in read_requested(out/"jobs.tsv").items():
        g = groups.setdefault((case, index), {})
        g.setdefault(variant, dict(status="MISSING", diagnostic=f"no result.json (srun exit {rc})"))

    flat, cases = [], {}
    issues = []
    states = {s: 0 for s in STATES}
    for (case, index), group in sorted(groups.items(), key=lambda kv: (list(CASES).index(kv[0][0]), kv[0][1])):
        p = protocol(case)
        ref_key = p["variants"][0]
        ref = group.get(ref_key, {})
        cr = cases.setdefault(case, dict(protocol=p, allocations=[]))
        cohort = dict(index=index, reference=ref_key, variants=group, comparisons={})
        cr["allocations"].append(cohort)
        for variant in p["variants"]:
            r = group.setdefault(variant, dict(status="MISSING", diagnostic="no result.json"))
            states[r["status"]] += 1
            line = dict(case=case,index=index,variant=variant,status=r["status"],
                        diagnostic=r.get("diagnostic",""),
                        nx=p["nx"],ny=p["ny"],nz=p["nz"],steps=p["steps"],cap_bytes=p["cap_bytes"],
                        validation=p["validation"],node=r.get("node"),job=r.get("job"),
                        same_shape_short_fp64=r.get("same_shape_short_fp64",False))
            if r["status"] == "PASS":
                row = r["row"]
                m = row["metrics"]
                line.update(**{k: row[k] for k in ("ready_ms","loop_ms","process_ms")},
                            cpu_plane_updates=int(m["CPU_PLANE_UPDATES"]), gpu_plane_updates=int(m["GPU_PLANE_UPDATES"]),
                            cpu_point_updates=int(m["CPU_PLANE_UPDATES"])*(p["nx"]-2)*(p["ny"]-2),
                            gpu_point_updates=int(m["GPU_PLANE_UPDATES"])*(p["nx"]-2)*(p["ny"]-2),
                            setup_ms=m.get("TEAM_SETUP_MS"), gather_ms=m.get("TEAM_GATHER_MS"),
                            ooc_device_bytes=int(m.get("OOC_DEVICE_BYTES",0)),
                            gpu_streamed_plane_updates=m.get("DYNAMIC_SPILL_GPU_PLANE_UPDATES"),
                            gpu_resident_plane_updates=m.get("DYNAMIC_RESIDENT_GPU_PLANE_UPDATES"),
                            useful_mixed_work=r.get("useful_mixed_work"))
                if ref.get("status") == "PASS" and variant != ref_key:
                    try:
                        same_cohort(ref, r)
                        rm = ref["row"]["metrics"]
                        if variant in ("fixed33", "dynamic"):
                            for k in ("OOC_TAIL_PLANES","OOC_SLAB_PLANES","OOC_DEVICE_BYTES"):
                                if int(m[k]) != int(rm[k]):
                                    raise ValueError(f"{k} differs from matched resident-tail")
                        val = parity(rm, m, p["steps"])
                        speed = {scope: ref["row"][f"{scope}_ms"]/row[f"{scope}_ms"]
                                 for scope in ("ready","loop","process")}
                        line.update(reference_ready_ratio=speed["ready"], parity_sites=val["sites"],
                                    matched_node=ref.get("node") == r.get("node"))
                        cohort["comparisons"][variant] = dict(val, ratios=speed, matched_node=line["matched_node"])
                    except (KeyError, ValueError) as exc:
                        line["diagnostic"] = str(exc)
                        cohort["comparisons"][variant] = dict(error=str(exc))
                        issues.append(f"{case} #{index} {variant}: {exc}")
            flat.append(line)
        # Isolate the scheduling change on the otherwise same partial solver.
        f, d = (group.get(v, {}) for v in ("fixed33","dynamic"))
        fc, dc = (cohort["comparisons"].get(v, {}) for v in ("fixed33","dynamic"))
        if (fc.get("matched_node") and dc.get("matched_node")
                and f.get("useful_mixed_work") and d.get("useful_mixed_work")):
            try:
                secondary = parity(f["row"]["metrics"], d["row"]["metrics"], p["steps"])
                sec_ratios = {scope: f["row"][f"{scope}_ms"]/d["row"][f"{scope}_ms"]
                              for scope in ("ready","loop","process")}
                cohort["fixed33_over_dynamic"] = dict(secondary, ratios=sec_ratios)
                flat[-1]["fixed33_over_dynamic_ready"] = sec_ratios["ready"]
            except (KeyError, ValueError) as exc:
                issues.append(f"{case} #{index} fixed33/dynamic: {exc}")
                cohort["fixed33_over_dynamic_error"] = str(exc)
                flat[-1]["diagnostic"] = str(exc)

    # Per-case medians use only primary, protocol-matched, parity-passing pairs.
    # Timings from other nodes/no mixed work still stay in raw rows.
    for case, info in cases.items():
        med = {}
        for v in info["protocol"]["variants"]:
            matches = [c["comparisons"].get(v, {}) for c in info["allocations"]
                       if c["variants"][v].get("useful_mixed_work", True)]
            good = [m["ratios"] for m in matches if m.get("matched_node") and "ratios" in m]
            if good:
                med[v] = dict(n=len(good), **{k: median(m[k] for m in good)
                                               for k in ("ready","loop","process")})
        controls = [c["fixed33_over_dynamic"]["ratios"] for c in info["allocations"]
                    if "fixed33_over_dynamic" in c]
        if controls:
            med["fixed33_over_dynamic"] = dict(n=len(controls), **{k: median(m[k] for m in controls)
                                                                    for k in ("ready","loop","process")})
        info["paired_median_ratios"] = med

    fields = ("case index variant status diagnostic nx ny nz steps cap_bytes validation node job "
              "same_shape_short_fp64 ready_ms loop_ms process_ms setup_ms gather_ms cpu_plane_updates gpu_plane_updates "
              "cpu_point_updates gpu_point_updates ooc_device_bytes gpu_streamed_plane_updates gpu_resident_plane_updates "
              "useful_mixed_work reference_ready_ratio fixed33_over_dynamic_ready parity_sites matched_node").split()
    with (out/"matrix.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        w.writerows(flat)
    write(out/"matrix.json", dict(cases=cases, statuses=states, comparison_errors=issues,
                                 timing_scope="one timed mode per independent allocation",
                                 long_scope="finite/physical-boundary spots plus common-site parity, not FP64"))
    print(f"Matrix {len(cases)} cases, {len(flat)} mode rows: {states}")
    if issues:
        raise ValueError("unmatched or invalid comparison(s); inspect matrix.json")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--case", choices=(*CASES,"all"), action="append")
    plan.add_argument("--index", type=int, default=0)
    run = sub.add_parser("run")
    run.add_argument("--case", choices=CASES, required=True)
    run.add_argument("--variant", choices=MODES, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--exe", type=Path, required=True)
    run.add_argument("--revision", required=True)
    run.add_argument("--index", type=int, default=0)
    run.add_argument("--timeout", type=float, default=260)
    run.add_argument("--deadline", type=float, required=True)
    cmp = sub.add_parser("compare")
    cmp.add_argument("--out", type=Path, required=True)
    cmp.add_argument("results", nargs="*", type=Path)
    a = p.parse_args()
    if a.action == "plan":
        requested = a.case or ["all"]
        chosen = dict.fromkeys(case for key in requested
                               for case in (MAIN_CASES if key == "all" else (key,)))
        for case, variant in case_plan(chosen, a.index):
            print(f"{case}\t{variant}")
    elif a.action == "run":
        if a.index < 0 or not math.isfinite(a.timeout) or a.timeout <= 0 or not math.isfinite(a.deadline):
            p.error("invalid index, timeout or deadline")
        run_case(a)
    else:
        a.out.mkdir(parents=True, exist_ok=True)
        compare(a.results, a.out)


if __name__ == "__main__":
    main()
