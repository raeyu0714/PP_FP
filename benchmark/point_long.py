#!/usr/bin/env python3
"""Alternating paired long timings after short FP64 validation (see bench.sh point)."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

from run import ALL, make_input, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", required=True, type=Path)
    p.add_argument("--case", choices=("R14", "Z128", "Z512", "P512"), action="append")
    p.add_argument("--target-seconds", type=float, default=12)
    p.add_argument("--pairs", type=int, default=3)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--csv", required=True, type=Path)
    a = p.parse_args()
    if not math.isfinite(a.target_seconds) or not .05 <= a.target_seconds <= 120:
        p.error("target-seconds must be in [0.05, 120]")
    if a.pairs < 1 or a.timeout <= a.target_seconds:
        p.error("positive pairs and a timeout greater than target-seconds required")
    if sys.byteorder != "little":
        p.error("little-endian host required")
    a.csv.parent.mkdir(parents=True, exist_ok=True)
    with a.csv.open("w", newline="") as report:
        writer = csv.writer(report)
        writer.writerow(["case", "nx", "ny", "nz", "steps", "pair", "position", "mode",
                         "solver_ms", "process_ms", "status", "metrics_json"])
        for case in a.case or ["P512"]:
            nx, ny, nz, _ = ALL[case]
            expected_size = 8*nx*ny*nz
            with tempfile.TemporaryDirectory(dir=a.csv.parent) as tmp:
                src, dst = (Path(tmp)/name for name in ("input.bin", "output.bin"))
                make_input(case, src, 1)
                env = os.environ.copy()
                exe = a.exe.resolve()
                run(exe, "gpu", (nx, ny, nz, 32), src, dst, env, a.timeout)
                calib, _ = run(exe, "gpu", (nx, ny, nz, 256), src, dst, env, a.timeout)
                calib_ms = float(calib["TIME_MS"])
                if not math.isfinite(calib_ms) or calib_ms <= 0:
                    raise RuntimeError("invalid GPU calibration")
                steps = max(256, min(2_000_000, round(256*a.target_seconds*1000/calib_ms)))
                print(f"{case}: target GPU {a.target_seconds:g}s, calibrated {steps} steps per mode", flush=True)
                gains = []
                abs_deltas = []
                for pair in range(a.pairs):
                    paired = {}
                    order = ("gpu", "hybrid-point") if pair % 2 == 0 else ("hybrid-point", "gpu")
                    for pos, mode in enumerate(order, 1):
                        dimensions = (nx, ny, nz, steps)
                        try:
                            metrics, wall = run(exe, mode, dimensions, src, dst, env, a.timeout)
                            ms = float(metrics["TIME_MS"])
                            if not math.isfinite(ms) or ms <= 0 or dst.stat().st_size != expected_size:
                                raise ValueError("bad time or output size")
                            if mode == "hybrid-point":
                                counts = tuple(int(metrics[k]) for k in
                                               ("CPU_POINT_UPDATES", "GPU_POINT_UPDATES", "POINT_BYTES"))
                                if counts != (steps, ((nx-2)*(ny-2)*(nz-2)-1)*steps, 56*steps-48):
                                    raise ValueError("wrong point ownership or transfer count")
                        except Exception as exc:
                            writer.writerow([case,*dimensions,pair,pos,mode,"","","FAILED",json.dumps(str(exc))])
                            report.flush()
                            raise
                        writer.writerow([case,*dimensions,pair,pos,mode,ms,wall,"TIMED_ONLY",json.dumps(metrics)])
                        report.flush()
                        paired[mode] = ms
                        print(f"{case} pair {pair+1}/{a.pairs} {mode}: {ms/1000:.6f}s", flush=True)
                    gains.append(paired["gpu"]/paired["hybrid-point"])
                    abs_deltas.append(paired["gpu"]-paired["hybrid-point"])
                print(f"{case} paired GPU/Hybrid speedup median={statistics.median(gains):.6f}x "
                      f"range={min(gains):.6f}..{max(gains):.6f}x; "
                      f"median GPU minus Hybrid={statistics.median(abs_deltas):.4f} ms", flush=True)
    print(f"Saved {a.csv} (long runs time and verify work counts, not FP64)", flush=True)


if __name__ == "__main__":
    main()
