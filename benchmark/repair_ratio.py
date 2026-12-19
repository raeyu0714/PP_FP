"""Reconstruct the archived ratio screen in a new directory. Never edit raw evidence."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

from cooperation import make_plan, select_static

ARCHIVE = Path('benchmark/results/gpu4-cooperation-report-20261219')
RATIO = ARCHIVE/'20261218_185755_research_lMVqOf'
CORES = ARCHIVE/'20261219_003421_research_egMcYU'


def missing(folder):
    plan = make_plan('ratio', 1)
    if plan != json.loads((folder/'plan.json').read_text()):
        raise ValueError('archived ratio protocol mismatch')
    with (folder/'summary.csv').open(newline='') as stream:
        summary = list(csv.DictReader(stream))
    if len(summary) != len(plan):
        raise ValueError('incomplete archive')
    todo = {}
    for i, (row, spec) in enumerate(zip(summary, plan)):
        if int(row['index']) != i or row['variant'] != spec['variant']:
            raise ValueError('archive index mismatch')
        if row['status'] != 'PASS':
            todo[i] = spec
    return todo


def collect(folder):
    subprocess.run([sys.executable, 'benchmark/team_research.py', 'collect',
                    '--plan-file', str(folder/'plan.json'), '--out', str(folder)], check=True)


def merge(new):
    todo = missing(RATIO)
    if json.loads((new/'plan.json').read_text()) != list(todo.values()):
        raise ValueError('unexpected replacement rows')
    if (RATIO/'upstream-pins.txt').read_text() != (new/'upstream-pins.txt').read_text():
        raise ValueError('upstream versions changed')
    dest = new/'merged-ratio'
    dest.mkdir()
    shutil.copyfile(RATIO/'plan.json', dest/'plan.json')
    provenance = {}
    for i, spec in enumerate(make_plan('ratio', 1)):
        folder, index = (new, list(todo).index(i)) if i in todo else (RATIO, i)
        src = folder/str(index)/'result.json'
        result = json.loads(src.read_text())
        if any(result[k] != v for k, v in spec.items()) or result['cap'] != spec['cap_bytes']:
            raise ValueError(f'protocol mismatch at {src}')
        (dest/str(i)).mkdir()
        shutil.copyfile(src, dest/str(i)/'result.json')
        provenance[i] = [str(src), (folder/'binary.sha256').read_text().split()[0]]
    (dest/'sources.json').write_text(json.dumps(provenance, indent=2))
    collect(dest)
    print('Exploratory fixed choices:', select_static(dest))
    print('Merged screen:', dest)


if __name__ == '__main__':
    if sys.argv[1] == 'plan':
        print(json.dumps(list(missing(RATIO).values()), indent=2))
    elif sys.argv[1] == 'merge':
        merge(Path(sys.argv[2]))
    elif sys.argv[1] == 'cores':
        dest = Path(sys.argv[2])
        shutil.copyfile(CORES/'plan.json', dest/'plan.json')
        for i in range(7):
            (dest/str(i)).mkdir()
            shutil.copyfile(CORES/str(i)/'result.json', dest/str(i)/'result.json')
        collect(dest)
        print('Cores report:', dest/'cooperation.csv')
