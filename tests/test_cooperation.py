"""CPU-only checks for the campaign, including the real CSV collector."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'benchmark'))
import coop_batch as batch
import cooperation as coop
import team_research as runner


class TestCampaign(unittest.TestCase):
    def test_matrix(self):
        counts = dict(pilot=15, ratio=45, size=31, cap=30, steps=25, cores=7, large=5, depth=20)
        for suite, count in counts.items():
            rows = coop.make_plan(suite, 1)
            self.assertEqual(len(rows), count)
            for row in rows:
                env, mode, cap = runner.env_for(row)
                self.assertEqual(cap, row['cap_bytes'])
                self.assertEqual(int(env['PPFP_OOC_BYTES']), cap)
                self.assertEqual(int(env['OMP_NUM_THREADS']), row['cores'])
                if row['tile']:
                    x,y,z,_ = row['dims']
                    self.assertLess(cap, 16*x*y*z)
                    self.assertGreaterEqual(cap//(16*x*y)//16, row['tile'])
                    self.assertEqual(env['PPFP_DYNAMIC_CHUNK'], '16')
        self.assertEqual(len(runner.plan('final-confirm')), 9)

    def test_focus_and_single_core(self):
        rows = coop.make_plan('focus', 5)
        self.assertEqual(len(rows), 30)
        for depth in (1, 2):
            for trial in range(5):
                variants = [r['variant'] for r in rows if r['depth']==depth and r['trial']==trial]
                self.assertCountEqual(variants, ['tail2', 'fixed30', 'steal'])
        row = coop.make_plan('cores', 1)[0]
        row.update(status='PASS', ready_ms=10, OOC_H2D_BYTES=1, OOC_D2H_BYTES=1)
        with tempfile.TemporaryDirectory() as d:
            coop.report([row], Path(d))
            with (Path(d)/'cooperation.csv').open() as stream:
                self.assertEqual(next(csv.DictReader(stream))['baseline'], 'tail')

    def test_packing(self):
        for suite in ('pilot', 'ratio', 'size', 'steps', 'cores', 'depth', 'cap', 'large'):
            rows = coop.make_plan(suite, 1 if suite=='ratio' else 2)
            groups = list(batch.batches(rows))
            self.assertEqual([i for group in groups for i in group], list(range(len(rows))))
            for group in groups:
                self.assertEqual(len({(rows[i]['cores'], rows[i]['trial']) for i in group}), 1)
                self.assertLessEqual(rows[group[0]]['cores'], 2)
                self.assertTrue(len(group)==1 or sum(batch.estimate(rows[i]) for i in group)<=260)
        self.assertEqual(len(list(batch.batches(coop.make_plan('pilot', 1)))), 10)
        with self.assertRaises(ValueError):
            list(batch.batches([dict(rows[0],cores=4)]))

    def test_retry_only_unfinished(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            rows = coop.make_plan('pilot',1)[-2:]
            (folder/'plan.json').write_text(json.dumps(rows))
            calls = []
            def fake_srun(cmd, **kwargs):
                self.assertEqual(cmd[cmd.index('-c')+1], '2')
                indices = cmd[cmd.index('fake_binary')+1:]
                calls.append(indices)
                dest = folder/indices[0]
                dest.mkdir()
                (dest/'result.json').write_text('{}')
                return subprocess.CompletedProcess(cmd,0)
            with patch.object(subprocess,'run',side_effect=fake_srun):
                batch.dispatch(folder,'fake_binary',['-t','00:05:00'])
            self.assertEqual(calls,[['0','1'],['1']])

    def test_warmup(self):
        row = coop.make_plan('pilot', 5)[0]
        calls = []
        def simulate(cmd, env, stdout, **kwargs):
            z, steps = map(int, cmd[4:6])
            calls.append(stdout.name.split('/')[-1])
            print('TIME_MS=0.01 READY_MS=0.02 CPU_PLANE_UPDATES=0',
                  'GPU_PLANE_UPDATES=%d' % ((z-2)*steps),
                  'VALIDATION=' + ('finite_spots' if steps>20 else 'fp64_spots'),
                  'VALIDATION_MAX_RATIO=0 VALIDATION_VALUES=1:2:3:0:0',
                  'CUDA_FREE_BYTES=34359738368 CUDA_TOTAL_BYTES=34359738368',
                  'OOC_CAP_BYTES='+env['PPFP_OOC_BYTES'],
                  'OOC_DEVICE_BYTES=1 OOC_SLAB_PLANES=16 TEAM_T=2 TAIL_COPY_THREADS=2',
                  file=stdout)
        with tempfile.TemporaryDirectory() as d, patch.object(runner, 'available_ram', return_value=2**40), \
                patch.object(runner.os, 'sched_getaffinity', return_value={0,1}), \
                patch.object(subprocess, 'check_output', return_value='fake'), \
                patch.object(subprocess, 'run', side_effect=simulate):
            with patch.object(coop, 'full_check', return_value={}) as gate:
                runner.run(Path('fake'), row, Path(d), 10)
                gate.assert_called_once()
        self.assertEqual(calls[-2:], ['warmup.log','solver.log'])

    def test_select_confirm_and_failure(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            plan = folder/'plan.json'
            rows = coop.make_plan('ratio', 1)
            plan.write_text(json.dumps(rows))
            for i,row in enumerate(rows):
                (folder/str(i)).mkdir()
                m = dict(READY_MS=8 if row['variant']=='fixed20' else 10, TIME_MS=7,
                         CPU_PLANE_UPDATES=1, GPU_PLANE_UPDATES=9, OOC_TAIL_PLANES=1,
                         VALIDATION_VALUES='1:2:3:0:0', OOC_H2D_BYTES=1, OOC_D2H_BYTES=1)
                (folder/str(i)/'result.json').write_text(json.dumps(dict(row, metrics=m,
                    process_ms=100, cap=row['cap_bytes'], physical_overflow=True)))
            cmd = [sys.executable, str(ROOT/'benchmark/team_research.py'), 'collect',
                   '--plan-file',str(plan),'--out',d]
            subprocess.run(cmd,check=True)
            confirm = coop.make_plan('confirm',5,folder)
            self.assertEqual(len(confirm),105)
            self.assertTrue(all(r['warmup'] and r['selected_static']=='fixed20' for r in confirm))
            for r in confirm:
                r.update(status='PASS', ready_ms=10 if r['variant']=='fixed20' else 12,
                         OOC_H2D_BYTES=0, OOC_D2H_BYTES=0)
            coop.report(confirm, folder)
            with (folder/'cooperation.csv').open() as stream:
                self.assertAlmostEqual(float(next(csv.DictReader(stream))['median_gap_pct']),20)
            (folder/'0/result.json').unlink()
            self.assertNotEqual(subprocess.run(cmd).returncode,0)
            with self.assertRaises(ValueError):
                coop.select_static(folder)


if __name__ == '__main__':
    unittest.main()
