#!/usr/bin/env python3
"""Long paired timing of the CPU point and matched GPU controls, after a short FP64 check."""
import argparse
from array import array
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

from run import ALL, POINT_CONTROLS, make_input, np, run


def fp32_compare(reference, output, n):
    """Compare to an independently timed stock GPU trajectory, not to an FP64 reference."""
    worst = 0.0
    with reference.open("rb") as rf, output.open("rb") as of:
        for field in ("U", "V"):
            se = sr = me = mr = 0.0
            for start in range(0, n, 1 << 19):
                m = min(n-start, 1 << 19)
                if np is not None:
                    r = np.fromfile(rf, dtype="<f4", count=m).astype("f8")
                    v = np.fromfile(of, dtype="<f4", count=m).astype("f8")
                    if r.size != m or v.size != m or not (np.isfinite(r).all() and np.isfinite(v).all()):
                        raise ValueError(f"bad size or nonfinite {field}")
                    d = v-r
                    se += float(np.sum(d*d))
                    sr += float(np.sum(r*r))
                    me = max(me, float(np.max(np.abs(d))))
                    mr = max(mr, float(np.max(np.abs(r))))
                else:
                    r, v = array("f", rf.read(4*m)), array("f", of.read(4*m))
                    if len(r) != m or len(v) != m:
                        raise ValueError(f"bad size {field}")
                    for a, b in zip(r, v):
                        if not math.isfinite(a) or not math.isfinite(b):
                            raise ValueError(f"nonfinite {field}")
                        d = abs(a-b)
                        se += d*d
                        sr += a*a
                        me, mr = max(me, d), max(mr, abs(a))
            worst = max(worst, math.sqrt(se/n)/(2e-6+2e-5*math.sqrt(sr/n)), me/(1.5e-4+2e-5*mr))
    return worst


def order_modes(modes, pair):
    if len(modes) == 2:
        return modes if pair % 2 == 0 else modes[::-1]
    # Four-period balanced Latin order, reducing order effects across a block.
    return tuple(modes[(i + pair) % 4] for i in (0, 1, 3, 2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", required=True, type=Path)
    p.add_argument("--case", choices=("R14", "Z128", "Z512", "P512"), action="append")
    p.add_argument("--target-seconds", type=float, default=12)
    p.add_argument("--pairs", type=int, default=3)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--controls", action="store_true")
    p.add_argument("--scratch", type=Path, default=os.environ.get("SLURM_TMPDIR"))
    p.add_argument("--csv", required=True, type=Path)
    a = p.parse_args()
    if not math.isfinite(a.target_seconds) or not .05 <= a.target_seconds <= 120:
        p.error("target-seconds must be in [0.05, 120]")
    if a.pairs < 1 or a.timeout <= a.target_seconds:
        p.error("positive pairs and a timeout greater than target-seconds required")
    if sys.byteorder != "little":
        p.error("little-endian host required")
    a.csv.parent.mkdir(parents=True, exist_ok=True)
    scratch = a.scratch or a.csv.parent
    if not scratch.is_dir():
        p.error(f"scratch directory not found: {scratch}")
    modes = ("gpu", "gpu-point-batched", "gpu-point-matched", "hybrid-point") if a.controls else ("gpu", "hybrid-point")
    with a.csv.open("w", newline="") as report:
        writer = csv.writer(report)
        writer.writerow(["case","nx","ny","nz","steps","pair","position","mode","solver_ms",
                         "process_ms","status","fp32_crosscheck_err_tol","metrics_json"])
        for case in a.case or ["P512"]:
            nx, ny, nz, _ = ALL[case]
            n = nx*ny*nz
            updates = (nx-2)*(ny-2)*(nz-2)
            with tempfile.TemporaryDirectory(dir=scratch) as tmp:
                src, dst, ref = (Path(tmp)/name for name in ("input.bin","output.bin","gpu-anchor.bin"))
                make_input(case, src, 1)
                exe, env = a.exe.resolve(), os.environ.copy()
                run(exe, "gpu", (nx,ny,nz,32), src,dst,env,a.timeout)
                calib, _ = run(exe, "gpu", (nx,ny,nz,256), src,dst,env,a.timeout)
                calib_ms = float(calib["TIME_MS"])
                if not math.isfinite(calib_ms) or calib_ms <= 0:
                    raise RuntimeError("invalid GPU calibration")
                steps = max(256, min(2_000_000, round(256*a.target_seconds*1000/calib_ms)))
                dims = (nx,ny,nz,steps)
                print(f"{case}: target GPU {a.target_seconds:g}s, calibrated {steps} steps per mode", flush=True)
                # Unscored anchor permits bounded scratch use and cross-checks regardless of launch order.
                dst.unlink(missing_ok=True)
                run(exe, "gpu", dims, src,ref,env,a.timeout)
                if ref.stat().st_size != 8*n:
                    raise ValueError("bad GPU anchor file size")
                timings = {mode: [] for mode in modes}
                for pair in range(a.pairs):
                    for pos, mode in enumerate(order_modes(modes,pair),1):
                        try:
                            metrics, wall = run(exe,mode,dims,src,dst,env,a.timeout)
                            ms = float(metrics["TIME_MS"])
                            if not math.isfinite(ms) or ms <= 0 or dst.stat().st_size != 8*n:
                                raise ValueError("bad time or output size")
                            keys = ("CPU_POINT_UPDATES", "GPU_POINT_UPDATES", "POINT_BYTES")
                            if mode == "hybrid-point":
                                expected = (steps,(updates-1)*steps,56*steps-48)
                            elif mode in POINT_CONTROLS:
                                expected = (0,updates*steps,0)
                            else:
                                expected = None
                            if expected and tuple(int(metrics[k]) for k in keys) != expected:
                                raise ValueError("wrong point ownership or transfer count")
                            ratio = fp32_compare(ref,dst,n)
                        except Exception as exc:
                            writer.writerow([case,*dims,pair,pos,mode,"","","FAILED","",json.dumps(str(exc))])
                            report.flush()
                            raise
                        status = "FP32_CLOSE" if ratio <= 1 else "FP32_DIFF"
                        writer.writerow([case,*dims,pair,pos,mode,ms,wall,status,ratio,json.dumps(metrics)])
                        report.flush()
                        if ratio > 1:
                            raise RuntimeError(f"{case} {mode}: GPU FP32 cross-check err/limit={ratio:.6g}; stopping")
                        timings[mode].append(ms)
                        print(f"{case} pair {pair+1}/{a.pairs} {mode}: {ms/1000:.6f}s "
                              f"FP32 err/limit={ratio:.3g}", flush=True)
                for first, second in (("gpu","gpu-point-batched"),("gpu-point-batched","gpu-point-matched"),
                                      ("gpu-point-matched","hybrid-point"),("gpu","hybrid-point")):
                    if first not in timings or second not in timings:
                        continue
                    gain = [x/y for x,y in zip(timings[first],timings[second])]
                    diff = [x-y for x,y in zip(timings[first],timings[second])]
                    print(f"{case} paired {first}/{second}: median={statistics.median(gain):.6f}x "
                          f"range={min(gain):.6f}..{max(gain):.6f}x; "
                          f"median first minus second={statistics.median(diff):.4f} ms", flush=True)
    print(f"Saved {a.csv} (long numerical check is FP32 GPU-to-GPU/Hybrid, not FP64)", flush=True)


if __name__ == "__main__":
    main()
