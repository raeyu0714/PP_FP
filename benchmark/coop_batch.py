"""Serial packing for two CPUs and one GPU, with a five-minute Slurm ceiling."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

BUDGET = 260


def estimate(row):
    # Budget process wall time, including generation, checks and teardown.
    size = row['gib']
    steps = row['dims'][3]
    seconds = next(t for g, t in [(16, 26), (28, 40), (34, 48), (40, 62),
                                  (48, 78), (64, 110), (80, 160)] if size <= g)
    if row['cap_bytes'] < 25 * 2**30 and size == 64:
        seconds = 130 if row['cap_bytes'] >= 8 * 2**30 else 160
    if row['depth'] == 1 or steps > 12:
        seconds = max(seconds, 155 if steps <= 20 else 220)
    if row['variant'].startswith('fixed') and int(row['variant'][5:]) > 40:
        seconds = int(seconds * 1.7)
    return seconds * (2 if row['warmup'] else 1)


def batches(rows):
    batch, used = [], 0
    for i, row in enumerate(rows):
        if row['cores'] not in (1, 2):
            raise ValueError('Slurm allows at most two CPUs')
        cost = estimate(row)
        if batch and (used + cost > BUDGET or row['trial'] != rows[batch[0]]['trial']
                      or row['cores'] != rows[batch[0]]['cores']):
            yield batch
            batch, used = [], 0
        batch.append(i)
        used += cost
    if batch:
        yield batch


def worker(out, exe, indices):
    start = time.monotonic()
    deadline = start + 275
    if os.getenv('SLURM_JOB_END_TIME', '').isdigit():
        deadline = min(deadline, start + int(os.environ['SLURM_JOB_END_TIME']) - time.time() - 10)
    from team_research import run
    rows = json.loads((out/'plan.json').read_text())
    for pos, i in enumerate(indices):
        row = rows[i]
        if pos and deadline - time.monotonic() < estimate(row):
            break
        dest = out/str(i)
        dest.mkdir(exist_ok=True)
        already_warm = (dest/'warmup.json').exists()
        with (dest/'srun.log').open('a') as log:
            print('Job', os.getenv('SLURM_JOB_ID'), 'index', i, file=log, flush=True)
            try:
                run(exe, row, dest, 265, deadline=deadline)
            except (TimeoutError, subprocess.TimeoutExpired):
                traceback.print_exc(file=log)
                if pos or (not already_warm and (dest/'warmup.json').exists()):
                    break  # retry with an entire allocation
                (dest/'failed').write_text('timeout\n')
            except RuntimeError as error:
                traceback.print_exc(file=log)
                if str(error) == 'fixed cap unavailable':
                    (dest/'cap_unavailable').touch()
                else:
                    (dest/'failed').write_text('error\n')
            except Exception:
                traceback.print_exc(file=log)
                (dest/'failed').write_text('error\n')


def dispatch(out, exe, slurm):
    rows = json.loads((out/'plan.json').read_text())
    queue = list(batches(rows))
    print(f'{len(rows)} measurements in {len(queue)} planned allocations', flush=True)
    script = ('if type module >/dev/null 2>&1; then module load "${CUDA_MODULE:-cuda/13.3}" || exit 1; fi; '
              'exec python3 benchmark/coop_batch.py worker "$@"')
    retried = set()
    with (out/'jobs.tsv').open('w') as jobs, (out/'batches.tsv').open('w') as history:
        print('index\tcores\texit', file=jobs)
        print('batch\tindices\texit', file=history)
        for number, indices in enumerate(queue):
            cores = rows[indices[0]]['cores']
            print('Allocation', number, indices, flush=True)
            cmd = ['srun', *slurm, '-c', str(cores), 'bash', '-l', '-c', script,
                   '_', str(out), str(exe), *map(str, indices)]
            with (out/f'batch-{number}.log').open('w') as log:
                rc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT).returncode
            print(number, ','.join(map(str, indices)), rc, sep='\t', file=history, flush=True)
            for i in indices:
                dest = out/str(i)
                if (dest/'result.json').exists():
                    code = 0
                elif (dest/'failed').exists():
                    code = 1
                elif (i not in retried and (len(indices)>1 or (dest/'warmup.json').exists() or (dest/'cap_unavailable').exists())
                      and (rc == 0 or (out/str(indices[0])/'srun.log').exists())):
                    retried.add(i)
                    queue.append([i])  # one bounded retry, never rerun a completed row
                    continue
                else:
                    code = rc or 1
                print(i, cores, code, sep='\t', file=jobs, flush=True)


if __name__ == '__main__':
    action, folder, binary, *rest = sys.argv[1:]
    if action == 'worker':
        worker(Path(folder), Path(binary), list(map(int, rest)))
    elif action == 'dispatch':
        dispatch(Path(folder), Path(binary), rest)
    else:
        raise ValueError(action)
