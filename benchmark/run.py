#!/usr/bin/env python3
"""PP_FP: deterministic Gray–Scott fixtures, FP64 validation and repeatable timing."""
import argparse
from array import array
import csv
import json
import math
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time

try:
    import numpy as np  # optional: vectorized validation of large cases
except ImportError:
    np = None

SMOKE = {"zero": (7, 5, 9, 0), "left": (7, 5, 9, 1), "right": (7, 5, 9, 2),
         "odd": (31, 13, 17, 7), "even": (35, 18, 19, 10)}
PERF = {"R14": (256, 256, 256, 10), "A01": (1024, 1024, 32, 10),
        "A05": (1024, 32, 1024, 10)}
HALO_SHAPES = {"Z128": (256, 256, 128, 10), "Z512": (256, 256, 512, 10), "P512": (512, 512, 512, 10)}
ALL = {**SMOKE, **PERF, **HALO_SHAPES}
POINT_CONTROLS = ("gpu-point-matched", "gpu-point-batched")
HALO_MODES = ("halo-sync", "halo-overlap", "halo-early", "halo-direct")
HALO_SYNC_PAIR = ("halo-sync", "halo-overlap")
DEFAULT = "cpu,gpu,hybrid-fixed,hybrid-adaptive"
F32 = struct.Struct("<f")
MASK = (1 << 64) - 1


def f32(x):
    return F32.unpack(F32.pack(x))[0]


def seed_value(idx):
    # Match Stencil3D benchmark/generate.py seed 42; round eta before U,V.
    x = (idx + 42) & MASK
    for shift, multiplier in ((30, 0xbf58476d1ce4e5b9), (27, 0x94d049bb133111eb)):
        x = ((x ^ (x >> shift)) * multiplier) & MASK
    return f32(((x ^ (x >> 31)) >> 40) * f32(0.02 / 2**24))


def boundary(i, nx, ny, nz):
    z, rem = divmod(i, nx * ny)
    y, x = divmod(rem, nx)
    return z in (0, nz - 1) or y in (0, ny - 1) or x in (0, nx - 1)


def make_input(name, source, planes):
    nx, ny, nz, _ = ALL[name]
    n = nx * ny * nz
    # Stream uniform regions; populate only the perturbed box on large cases.
    with source.open("wb") as f:
        for field in (0, 1):
            base = F32.pack(1.0 - field) * (nx * ny)
            for z in range(nz):
                if name not in SMOKE and abs(z - nz // 2) >= max(1, nz // 10):
                    f.write(base)
                    continue
                buf = bytearray(base)
                if name not in SMOKE:
                    for y in range(ny // 2 - ny // 10 + 1, ny // 2 + ny // 10):
                        for x in range(nx // 2 - nx // 10 + 1, nx // 2 + nx // 10):
                            j = y * nx + x
                            eta = seed_value(z * nx * ny + j)
                            F32.pack_into(buf, 4 * j, 0.25 + eta if field else 0.5 - eta)
                elif name in ("left", "right"):
                    if z == planes + int(name == "right"):
                        F32.pack_into(buf, 4 * (2 * nx + 3), 0.25 if field else 0.5)
                else:
                    for j in range(nx * ny):
                        a = ((z * nx * ny + j) * 37 % 113) / 113
                        F32.pack_into(buf, j * 4, 0.03 + 0.13 * a if field else 0.91 - 0.15 * a)
                f.write(buf)
        if f.tell() != 8 * n:
            raise RuntimeError("input size mismatch")


def check(name, source, ref, result, planes):
    nx, ny, nz, steps = ALL[name]
    n = nx * ny * nz
    if ref.stat().st_size != 16*n or result.stat().st_size != 8*n:
        raise ValueError("wrong output length")
    if name in SMOKE:
        initial = array("f", source.read_bytes())
        actual = array("f", result.read_bytes())
        for i, (before, after) in enumerate(zip(initial, actual)):
            if (not steps or boundary(i % n, nx, ny, nz)) and before != after:
                raise ValueError(f"modified fixed point or zero-step value at {i}")
        if name in ("left", "right") and planes not in (1, nz - 3):
            z = planes + int(name == "left")
            j = (z * ny + 2) * nx + 3
            target = (0.92, 0.02) if name == "left" else (0.993832, 0.019788)
            if any(abs(actual[j + k*n] - target[k]) > 2e-6 for k in range(2)):
                raise ValueError("cross-slab seam check failed")
    worst = 0.0
    with ref.open("rb") as f, result.open("rb") as g:
        for field in ("U", "V"):
            se = sr = me = mr = 0.0
            for offset in range(0, n, 1 << 19):
                m = min(n - offset, 1 << 19)
                if np is not None:
                    r = np.fromfile(f, dtype="<f8", count=m)
                    e = np.fromfile(g, dtype="<f4", count=m) - r
                    if not (np.isfinite(r).all() and np.isfinite(e).all()):
                        raise ValueError(f"nonfinite {field}")
                    se += float(np.sum(e*e))
                    sr += float(np.sum(r*r))
                    me = max(me, float(np.max(np.abs(e))))
                    mr = max(mr, float(np.max(np.abs(r))))
                else:
                    for r, a in zip(array("d", f.read(8*m)), array("f", g.read(4*m))):
                        if not (math.isfinite(r) and math.isfinite(a)):
                            raise ValueError(f"nonfinite {field}")
                        se += (a-r)**2
                        sr += r*r
                        me = max(me, abs(a-r))
                        mr = max(mr, abs(r))
            ratio = max(math.sqrt(se/n) / (2e-6 + 2e-5*math.sqrt(sr/n)),
                        me / (1.5e-4 + 2e-5*mr))
            if not math.isfinite(ratio) or ratio > 1:
                raise ValueError(f"{field} error/limit={ratio:.6g}")
            worst = max(worst, ratio)
    return worst


def run(exe, mode, dims, source, dest, env, timeout):
    dest.unlink(missing_ok=True)
    begin = time.perf_counter()
    proc = subprocess.run([str(exe), mode, *map(str, dims), str(source), str(dest)],
                          text=True, capture_output=True, env=env, timeout=timeout)
    wall = (time.perf_counter() - begin) * 1e3
    if proc.returncode:
        raise RuntimeError(f"{mode} exited {proc.returncode}: {proc.stderr[-1500:]} {proc.stdout[-500:]}")
    if not dest.is_file():
        raise RuntimeError(f"{mode} produced no output")
    return dict(re.findall(r"\b([A-Za-z_]\w*)=([^\s,]+)", proc.stdout)), wall


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=Path("build/ppfp"))
    p.add_argument("--suite", choices=("smoke", "perf"), default="smoke")
    p.add_argument("--case", choices=list(ALL), action="append", help="repeat for several cases; overrides suite")
    p.add_argument("--modes", default=DEFAULT, help="comma-separated")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--cpu-planes", type=int, default=os.environ.get("PPFP_CPU_PLANES"))
    p.add_argument("--steps", type=int, help="override steps for explicit non-smoke cases")
    p.add_argument("--sweep-cuts", type=int, nargs="+", help="compare resident GPU with these halo-overlap CPU cuts")
    p.add_argument("--timeout", type=int, default=600, help="seconds per process")
    p.add_argument("--csv", type=Path, default=Path("results/runs.csv"))
    p.add_argument("--scratch", type=Path, help="temporary directory parent; defaults to CSV directory")
    a = p.parse_args()
    modes = [s.strip() for s in a.modes.split(",")]
    if a.repeat < 1 or a.warmup < 0 or a.timeout <= 0 or not all(modes):
        p.error("invalid repeat/warmup/timeout/modes")
    if sys.byteorder != "little":
        p.error("little-endian host required")
    if not a.exe.is_file():
        p.error(f"missing executable: {a.exe}")
    ids = a.case or list(SMOKE if a.suite == "smoke" else PERF)
    if a.steps is not None:
        if a.steps < 1 or not a.case or any(name in SMOKE for name in ids):
            p.error("--steps requires explicit non-smoke cases and a positive count")
        for name in ids:
            ALL[name] = (*ALL[name][:3], a.steps)
    if a.sweep_cuts is not None:
        if not a.case or any(name in SMOKE for name in ids) or a.cpu_planes is not None:
            p.error("--sweep-cuts requires explicit non-smoke cases and no fixed PPFP_CPU_PLANES")
        if len(set(a.sweep_cuts)) != len(a.sweep_cuts) or min(a.sweep_cuts) < 1:
            p.error("sweep cuts must be distinct, positive plane counts")
        modes = ["gpu"] + [f"halo-overlap-k{k}" for k in a.sweep_cuts]
    a.csv.parent.mkdir(parents=True, exist_ok=True)
    scratch = a.scratch or a.csv.parent
    scratch.mkdir(parents=True, exist_ok=True)
    with a.csv.open("w", newline="") as report:
        csvout = csv.writer(report)
        csvout.writerow(["case","nx","ny","nz","steps","mode","trial","time_ms","process_wall_ms",
                         "gstencil_s","err_tol","status","metrics_json"])
        for name in ids:
            dims = ALL[name]
            nx, ny, nz, steps = dims
            fixed = a.cpu_planes if a.cpu_planes is not None else (2 if name in SMOKE else max(1, round((nz-2)/8)))
            if not 1 <= fixed <= nz-3:
                p.error(f"{name}: choose 1..{nz-3} CPU planes")
            if a.sweep_cuts and max(a.sweep_cuts) > nz-3:
                p.error(f"{name}: every cut must leave at least one GPU plane")
            with tempfile.TemporaryDirectory(dir=scratch) as d:
                src, ref, dst = (Path(d)/t for t in ("input", "ref", "output"))
                make_input(name, src, fixed)
                env = os.environ.copy()
                env.pop("PPFP_CPU_PLANES", None)
                run(a.exe.resolve(), "reference", dims, src, ref, env, a.timeout)
                times = {mode: [] for mode in modes}
                halo_metrics = {mode: [] for mode in modes if mode in HALO_MODES or mode.startswith("halo-overlap-k")}
                for trial in range(-a.warmup, a.repeat):
                    start = trial % len(modes)
                    halo_output = None
                    for mode in modes[start:] + modes[:start]:
                        options = env.copy()
                        cut = fixed
                        backend = mode
                        if mode.startswith("halo-overlap-k"):
                            cut = int(mode.split("-k", 1)[1])
                            backend = "halo-overlap"
                        if backend == "hybrid-fixed" or backend in HALO_MODES:
                            options["PPFP_CPU_PLANES"] = str(cut)
                        try:
                            metrics, wall = run(a.exe.resolve(), backend, dims, src, dst, options, a.timeout)
                            ms = float(metrics["TIME_MS"])
                            if not math.isfinite(ms) or ms < 0 or (steps and ms == 0):
                                raise ValueError(f"bad time {ms}")
                            ratio = check(name, src, ref, dst, cut)
                            if mode == "hybrid-point":
                                expected = (steps, ((nx-2)*(ny-2)*(nz-2)-1)*steps, 8*steps+48*max(0,steps-1))
                                keys = ("CPU_POINT_UPDATES", "GPU_POINT_UPDATES", "POINT_BYTES")
                                if tuple(int(metrics[k]) for k in keys) != expected:
                                    raise ValueError("wrong per-point work coverage or payload")
                            if mode in POINT_CONTROLS:
                                expected = (0, (nx-2)*(ny-2)*(nz-2)*steps, 0)
                                keys = ("CPU_POINT_UPDATES", "GPU_POINT_UPDATES", "POINT_BYTES")
                                if tuple(int(metrics[k]) for k in keys) != expected:
                                    raise ValueError("point control must compute every interior point on GPU")
                            if backend in HALO_MODES:
                                expected = (16*nx*ny*steps, cut*steps, (nz-2-cut)*steps)
                                keys = ("HALO_BYTES", "CPU_PLANE_UPDATES", "GPU_PLANE_UPDATES")
                                if tuple(int(metrics[key]) for key in keys) != expected:
                                    raise ValueError("wrong halo bytes or work coverage")
                                if steps and int(metrics["CPU_PLANES_LAST"]) != cut:
                                    raise ValueError("resident halo cut changed")
                                if backend == "halo-direct" and (float(metrics["PACK_MS"]) or float(metrics["COMMIT_MS"])):
                                    raise ValueError("halo-direct must not use host staging copies")
                                if name in SMOKE:
                                    current = dst.read_bytes()
                                    if halo_output is not None and current != halo_output:
                                        raise ValueError("halo variants produced different FP32 results")
                                    halo_output = current
                        except Exception as exc:
                            csvout.writerow([name,*dims,mode,trial,"","","","","FAIL",json.dumps(str(exc))])
                            report.flush()
                            raise RuntimeError(f"{name}/{mode} trial {trial}: {exc}") from exc
                        if trial >= 0:
                            rate = (nx-2)*(ny-2)*(nz-2)*steps/ms/1e6 if ms else 0
                            csvout.writerow([name,*dims,mode,trial,ms,wall,rate,ratio,"AC",json.dumps(metrics)])
                            report.flush()
                            times[mode].append(ms)
                            if backend in HALO_MODES:
                                halo_metrics[mode].append(metrics)
                for mode, samples in times.items():
                    print(f"{name} {mode}: AC {len(samples)} runs median={statistics.median(samples):.6f} ms", flush=True)
                for mode, samples in halo_metrics.items():
                    keys = ("PACK_MS", "COMMIT_MS", "HALO_COPY_MS", "HALO_WAIT_MS", "GPU_HALO_GAP_MS", "GPU_INTERIOR_MS",
                            "CPU_INTERIOR_MS", "HALO_BYTES")
                    summary = " ".join(f"{key}={statistics.median(float(s[key]) for s in samples):.6g}"
                                       for key in keys)
                    print(f"{name} {mode} {summary}", flush=True)
                if a.sweep_cuts:
                    gpu_times = times["gpu"]
                    for k in a.sweep_cuts:
                        key = f"halo-overlap-k{k}"
                        gain = [g/h for g, h in zip(gpu_times, times[key])]
                        print(f"{name} k={k}: paired GPU/Hybrid "
                              f"median={statistics.median(gain):.4f}x range={min(gain):.4f}..{max(gain):.4f}x",
                              flush=True)
                if all(mode in times for mode in HALO_SYNC_PAIR):
                    sync, overlap = (statistics.median(times[mode]) for mode in HALO_SYNC_PAIR)
                    print(f"{name} sync/overlap speedup={sync/overlap:.4f}x", flush=True)
                for first, second in (("halo-overlap", "halo-early"), ("halo-early", "halo-direct"),
                                      ("gpu", "halo-early"), ("gpu", "halo-direct")):
                    if first in times and second in times:
                        gain = [x/y for x,y in zip(times[first], times[second])]
                        print(f"{name} paired {first}/{second}: median={statistics.median(gain):.4f}x "
                              f"range={min(gain):.4f}..{max(gain):.4f}x", flush=True)
    print(f"Saved {a.csv}")


if __name__ == "__main__":
    main()
