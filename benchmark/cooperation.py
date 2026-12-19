"""Frozen solver settings and separate selection / confirmation for PP_FP."""
import argparse
import csv
import hashlib
import json
import tempfile
import time
import sys

import run as fixtures
from pathlib import Path
from statistics import median

from team_sweep import TEN_CAP, GiB

SUITES = ('pilot', 'ratio', 'confirm', 'size', 'cap', 'steps', 'cores', 'large', 'depth', 'focus')
FIXED = ['fixed%d' % i for i in range(0, 101, 10)]
POLICIES = ['tail2', 'fixed30', 'steal', 'guided', 'feedback']
SIZES = (34, 48, 64)


def full_check(exe, mode, env, timeout, deadline=None):
    """Exercise all cells and fixed faces on small asymmetric fixtures."""
    def remaining():
        if deadline is None:
            return timeout
        seconds = min(timeout, deadline - time.monotonic())
        if seconds <= 0:
            raise TimeoutError('no time for full check')
        return seconds
    errors = {}
    with tempfile.TemporaryDirectory() as temp:
        src, ref, dst = (Path(temp)/name for name in ('input', 'reference', 'output'))
        for name in ('odd', 'even'):
            dims = fixtures.SMOKE[name]
            x, y, z, _ = dims
            split = mode in ('gpu-team-tail', 'hybrid-team-dynamic')
            options = dict(env, PPFP_OOC_BYTES=str(16*x*y*(12 if split else z)))
            if mode == 'hybrid-team':
                options['PPFP_CPU_PLANES'] = '4'
            fixtures.make_input(name, src, 4)
            fixtures.run(exe, 'reference', dims, src, ref, options, remaining())
            fixtures.run(exe, mode, dims, src, dst, options, remaining())
            errors[name] = fixtures.check(name, src, ref, dst, 4)
    return errors


def select_static(folder):
    """Require the entire predeclared ratio screen, including the GPU controls."""
    plan = json.loads((folder / 'plan.json').read_text())
    if plan != make_plan('ratio', 1):
        raise ValueError('expected the unmodified one-trial ratio plan')
    with (folder / 'summary.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(plan):
        raise ValueError('incomplete ratio screen')
    times = {}
    for i, (row, expected) in enumerate(zip(rows, plan)):
        if (row['status'] != 'PASS' or int(row['index']) != i or
                row['variant'] != expected['variant'] or row['group'] != expected['group']
                or int(row['cap']) != TEN_CAP or not 0 < float(row['ready_ms']) < float('inf')):
            raise ValueError('invalid ratio screen row %d' % i)
        if row['variant'] in FIXED:
            times.setdefault(expected['gib'], {})[row['variant']] = float(row['ready_ms'])
    return {size: min(t, key=t.get) for size, t in times.items()}


def make_plan(suite, repeats, source=None):
    if suite not in SUITES or not 1 <= repeats <= 5:
        raise ValueError('invalid suite or trial count')
    if suite == 'confirm' and (repeats != 5 or source is None):
        raise ValueError('confirm requires five trials and --source RATIO_DIR')
    if suite == 'ratio' and repeats != 1:
        raise ValueError('ratio is a one-trial selection screen')
    groups = []

    def add(size, variants, steps=12, cap=TEN_CAP, cores=2, depth=2, wide=False, **extra):
        y = 2048 if wide else 1024
        dims = [1024, y, size * GiB // (16 * 1024 * y), steps]
        limit = min(cap, size * GiB)
        tile = 16 if size * GiB > limit else 0
        label = f'coop-{suite}-{size}g-y{y}-s{steps}-b{limit}-c{cores}-t{depth}'
        groups.append([dict(group=label, dims=dims, variant=v, gib=size,
                            cap_bytes=limit, depth=depth, tile=tile, cores=cores,
                            warmup=repeats == 5, **extra) for v in dict.fromkeys(variants)])

    if suite == 'focus':
        if repeats != 5:
            raise ValueError('focus requires five trials')
        for depth in (1, 2):
            add(64, ['tail2', 'fixed30', 'steal'], wide=True, depth=depth,
                selected_static='fixed30')
    elif suite == 'pilot':
        add(64, POLICIES, steps=32, wide=True)
        add(64, POLICIES, cap=8 * GiB, wide=True)
        add(64, POLICIES, wide=True)
    elif suite == 'ratio':
        for size in SIZES:
            add(size, ['tail2'] + FIXED + ['steal', 'guided', 'feedback'], wide=size == 64)
    elif suite == 'confirm':
        selected = select_static(source)
        digest = hashlib.sha256((source / 'summary.csv').read_bytes()).hexdigest()
        for size in SIZES:
            add(size, ['tail'] + POLICIES + [selected[size]], wide=size == 64,
                selected_static=selected[size], selection_sha256=digest)
    elif suite == 'size':
        for size in (2, 16, 28, 32, 34, 40, 48, 64):
            add(size, ['resident', 'resident-hybrid16'] if size <= 28 else POLICIES)
    elif suite == 'cap':
        # Narrow geometry keeps 16 owned planes feasible even at 4 GiB.
        for cap in (4, 8, 12, 16, 24, 30):
            add(64, POLICIES, cap=cap * GiB)
    elif suite == 'steps':
        for steps in (2, 4, 12, 20, 32):
            add(64, POLICIES, steps=steps, wide=True)
    elif suite == 'cores':
        add(64, ['tail'], cores=1, wide=True)
        add(64, ['tail'] + POLICIES, cores=2, wide=True)
    elif suite == 'large':
        add(80, POLICIES)
    elif suite == 'depth':
        for size in (34, 64):
            for depth in (1, 2):
                add(size, POLICIES, depth=depth, wide=size == 64)
    rows = []
    for trial in range(repeats):
        for group in (groups if trial % 2 == 0 else reversed(groups)):
            k = trial % len(group)
            rows.extend(dict(r, trial=trial) for r in group[k:] + group[:k])
    return rows


def report(results, out):
    groups = {}
    for r in results:
        groups.setdefault(r['group'], {}).setdefault(r['trial'], {})[r['variant']] = r
    output = []
    for group, trials in groups.items():
        first = next(iter(trials.values()))
        baseline = next(v for v in ('tail2', 'resident', 'tail') if v in first)
        selected = first[baseline].get('selected_static', '')
        for variant in first:
            rows = [t[variant] for t in trials.values()]
            control = [t[baseline] for t in trials.values()]
            fixed = [t[selected] for t in trials.values()] if selected else []
            item = dict(group=group, variant=variant, baseline=baseline, selected_static=selected,
                        planned=len(rows), passed=sum(r['status']=='PASS' for r in rows))
            output.append(item)
            if any(r['status'] != 'PASS' for r in rows + control + fixed):
                item['status'] = 'INCOMPLETE'
                continue
            times = [float(r['ready_ms']) for r in rows]
            ratios = [float(c['ready_ms']) / t for c, t in zip(control, times)]
            item.update(status='REPEATED' if len(rows)==5 and rows[0]['warmup'] else 'SCREEN',
                        median_ms=median(times), min_ms=min(times), max_ms=max(times),
                        median_gpu_speedup=median(ratios), wins=sum(x>1 for x in ratios),
                        median_pcie_gib=median((int(r['OOC_H2D_BYTES']) + int(r['OOC_D2H_BYTES'])) / GiB for r in rows))
            if fixed:
                item['median_gap_pct'] = median(100*(t/float(f['ready_ms'])-1) for t,f in zip(times,fixed))
    with (out/'cooperation.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(k for r in output for k in r)))
        writer.writeheader()
        writer.writerows(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('suite', choices=SUITES)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--trials', type=int)
    args = parser.parse_args()
    count = args.trials if args.trials is not None else (5 if args.suite in ('confirm', 'focus') else 1)
    from coop_batch import batches
    rows = make_plan(args.suite, count, args.source)
    print(f'{len(rows)} measurements / {len(list(batches(rows)))} planned allocations', file=sys.stderr)
    print(json.dumps(rows, indent=2))
