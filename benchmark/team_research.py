#!/usr/bin/env python3
"""One allocation per trial; frozen screens, independent confirmation, raw evidence."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
from statistics import median
import time
from team_big import parity
from team_sweep import available_ram, TEN_CAP, TEN_HEADROOM

GIB=1<<30
def shape(gib, wide=False):
    y=2048 if wide else 1024
    return (1024,y,gib*GIB//(16*1024*y))

def plan(suite):
    rows=[]
    def add(group,gib,steps,variants,wide=False,depth=2,tile=0,cores=2):
        for v in variants:
            rows.append(dict(group=group,dims=(*shape(gib,wide),steps),variant=v,depth=depth,tile=tile,cores=cores))
    policies=['tail','tail2','fixed33','steal','guided','feedback']
    if suite in ('all','ratio'):
        for gib,wide in [(34,False),(48,False),(64,True)]:
            add('ratio',gib,12,['tail','tail2']+['fixed'+str(i) for i in range(0,101,10)]+['fixed33','steal','guided','feedback'],wide)
    if suite in ('all','size'):
        for gib in (16,24,28,30,31,32,34,36,40,48,56,64):
            if gib<=30:
                add('size',gib,12,['resident','resident-hybrid1','resident-hybrid16','resident-hybrid64'])
            else: add('size',gib,12,policies)
    if suite in ('all','steps'):
        for gib in (16,34,48,64):
            for steps in ((2,4,8,16,32,64,128) if gib==16 else (2,4,8,12,16,32) if gib==64 else (2,4,8,16,32,64)):
                add('steps',gib,steps,['resident','resident-hybrid16'] if gib==16 else policies)
    if suite in ('all','tile'):
        for gib,wide in [(34,False),(48,False),(64,True)]:
            for tile in (2,4,8,16,32,64):
                add('tile',gib,12,['tail','tail2','steal','feedback'],wide,tile=tile)
    if suite in ('all','depth'):
        for gib in (34,48,64):
            for depth in (1,2):
                add('depth',gib,12,policies,depth=depth)
    if suite in ('all','cores'):
        for gib in (34,48,64):
            add('cores',gib,12,['tail'],cores=1)
            add('cores',gib,12,['tail','tail2','fixed33','steal','feedback'])
    # Freeze the ratio-screen candidates before independent repetitions.
    # Keep both GPU-only controls even if one was slower in the screen.
    candidates=[(34,False,'fixed33'),(48,False,'fixed30'),(64,True,'fixed40')]
    if suite=='confirm':
        for gib,wide,fixed in candidates:
            add('confirm',gib,12,['tail','tail2',fixed,'steal','guided','feedback'],wide)
    if suite=='tile-focus':
        for gib,wide,fixed in candidates:
            for tile in (0,8,16,32):
                add('tile-focus',gib,12,['tail','tail2',fixed,'steal'],wide,tile=tile)
    # Explicit-tile screen after the default-tile candidates lost to tuned
    # GPU-only. Include the original fixed split and a zero-CPU diagnostic.
    if suite in ('joint-focus','joint-focus-wide'):
        selected=[(64,True,'fixed40',(16,32))]
        if suite=='joint-focus':
            selected += [(34,False,'fixed33',(8,16)),(48,False,'fixed30',(16,32))]
        for gib,wide,fixed,tiles in selected:
            for tile in tiles:
                add(suite,gib,12,['tail','tail2','fixed0','fixed10','fixed20',fixed,'steal','guided','feedback'],wide,tile=tile)
    # CPU-local T=2 cache blocking, independent of GPU tile and claim size.
    # Historical steal and both GPU controls are retained in each matched set.
    if suite in ('cpu-batch','cpu-batch-wide'):
        selected=[(64,True,(16,32))]
        if suite=='cpu-batch':
            selected+=[(34,False,(8,16)),(48,False,(16,32))]
        for gib,wide,tiles in selected:
            for tile in tiles:
                add(suite,gib,12,['tail','tail2','steal','steal-b4','steal-b8','steal-b16','steal-c1','steal-b8-c1'],wide,tile=tile)
    # Freeze the strongest tested GPU baselines and plausible genuine CPU
    # candidates before independent repeats; their tiles may differ.
    if suite=='final-confirm':
        for gib,wide,gpu_tile,hybrid_tile,hybrid in [
                (34,False,16,8,'guided'),(48,False,32,32,'guided'),(64,True,16,16,'steal')]:
            add(suite,gib,12,['tail2'],wide,tile=gpu_tile)
            add(suite,gib,12,[hybrid],wide,tile=hybrid_tile)
            add(suite,gib,12,['auto'],wide)
    # Compact held-out diagnostic points rather than the full default-tile
    # campaign. No tuning on these results before reporting them.
    if suite=='report-scale':
        for gib in (16,28):
            add('report-size',gib,12,['resident','resident-hybrid16','auto'])
        for gib,tile,htile in [(32,16,8),(40,32,32),(56,32,32)]:
            add('report-size',gib,12,['tail2'],tile=tile)
            add('report-size',gib,12,['guided'],tile=htile)
            add('report-size',gib,12,['auto'])
        for steps in (4,20,32):
            add('report-steps',64,steps,['tail2','steal'],True,tile=16)
            add('report-steps',64,steps,['auto'],True)
    if suite=='report-mechanisms':
        add(suite,64,12,['tail'],True,tile=16,cores=1)
        add(suite,64,12,['auto'],True,cores=1)
        add(suite,64,12,['tail','tail2','steal'],True,tile=16)
        add(suite,64,12,['auto'],True)
        add(suite,64,12,['tail2','steal'],True,depth=1,tile=16)
        add(suite,64,12,['auto'],True,depth=1)
    return rows

def env_for(row):
    e={k:v for k,v in os.environ.items() if not k.startswith('PPFP_') and k not in ('OMP_PLACES','ST_KERNEL')}
    x,y,z,steps=row['dims']; plane=16*x*y
    cap=min(row.get('cap_bytes',TEN_CAP),plane*z)
    variant=row['variant']; depth=row['depth']; cores=row['cores']
    # Keep the full variant label in plan/CSV, decode only for solver dispatch.
    batch_variant=re.fullmatch(r'(steal)(?:-b(4|8|16))?(?:-c(1))?',variant)
    if batch_variant:
        variant=batch_variant.group(1)
        if batch_variant.group(2): e['PPFP_CPU_BATCH_PLANES']=batch_variant.group(2)
        if batch_variant.group(3): e['PPFP_CPU_CLAIM_TILES']=batch_variant.group(3)
    cut=max(0,z-cap//plane+1)
    e.update(OMP_NUM_THREADS=str(cores),OMP_PROC_BIND='false',PPFP_TEAM_T=str(depth),
             PPFP_OOC_BYTES=str(cap),PPFP_VALIDATION_CUT=str(min(z-3,cut)))
    if row['tile']:
        e.update(PPFP_DYNAMIC_CHUNK=str(row['tile']),PPFP_TAIL_TILE_MIB='1024')
    if variant.startswith('resident-hybrid'):
        mode='hybrid-team'; e['PPFP_CPU_PLANES']=variant.removeprefix('resident-hybrid')
    elif variant=='resident': mode='gpu-team'
    elif variant=='auto': mode='team-auto'
    elif variant in ('tail','tail2'):
        mode='gpu-team-tail'; e['PPFP_TAIL_COPY_THREADS']=str(2 if variant=='tail2' else 1)
    else:
        mode='hybrid-team-dynamic'
        if variant.startswith('fixed'): e['PPFP_DYNAMIC_FIXED_PERCENT']=variant[5:]
        else: e['PPFP_DYNAMIC_POLICY']=variant
    return e,mode,cap

def run(exe,row,out,timeout,deadline=None):
    out.mkdir(parents=True,exist_ok=True)
    e,mode,cap=env_for(row)
    x,y,z,steps=row['dims']
    need=16*x*y*z*5//4+2*GIB
    if available_ram()<need: raise RuntimeError('insufficient host RAM')
    def invoke(name,mode,dims,env):
        start=time.monotonic()
        remaining=timeout if deadline is None else min(timeout,deadline-start)
        if remaining<=0: raise TimeoutError('Slurm allocation budget exhausted')
        with (out/(name+'.log')).open('w') as log:
            subprocess.run([str(exe),mode,*map(str,dims),'@generated','@validate'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=remaining)
        elapsed=(time.monotonic()-start)*1000
        m=dict(re.findall(r'\b([A-Za-z_][A-Za-z_0-9]*)=([^\s]+)',(out/(name+'.log')).read_text()))
        if not 0<float(m['TIME_MS'])<=float(m['READY_MS'])<=elapsed+1: raise ValueError('invalid timers')
        if int(m['CPU_PLANE_UPDATES'])+int(m['GPU_PLANE_UPDATES'])!=(dims[2]-2)*dims[3]: raise ValueError('work coverage')
        if m['VALIDATION']!=('fp64_spots' if dims[3]<=20 else 'finite_spots'): raise ValueError('validation scope')
        if dims[3]<=20 and not 0<=float(m['VALIDATION_MAX_RATIO'])<=1: raise ValueError('FP64 spots failed')
        return m,elapsed
    if 'cap_bytes' in row:
        from cooperation import full_check
        errors=full_check(exe,mode,e,timeout,deadline)
        (out/'full_fp64.json').write_text(json.dumps(errors)+'\n')
    # Odd and even steps: same generated input and common sites; compare
    # against independent resident execution before allocating the large grid.
    for nstep in (3,4):
        small=(33,19,65,nstep); sp=16*33*19
        se=dict(e,PPFP_OOC_BYTES=str(sp*65),PPFP_VALIDATION_CUT='4')
        for k in ('PPFP_DYNAMIC_CHUNK','PPFP_TAIL_TILE_MIB','PPFP_TAIL_COPY_THREADS','PPFP_DYNAMIC_FIXED_PERCENT','PPFP_DYNAMIC_POLICY','PPFP_CPU_PLANES'):
            se.pop(k,None)
        ref,_=invoke('smoke-resident-'+str(nstep),'gpu-team',small,se)
        ve=dict(e,PPFP_VALIDATION_CUT='4',PPFP_OOC_BYTES=str(sp*(40 if mode in ('gpu-team-tail','hybrid-team-dynamic','team-auto') else 65)))
        if mode=='hybrid-team': ve['PPFP_CPU_PLANES']='4'
        probe,_=invoke('smoke-variant-'+str(nstep),mode,small,ve)
        parity(ref,probe,nstep)
    free,total=int(ref['CUDA_FREE_BYTES']),int(ref['CUDA_TOTAL_BYTES'])
    if cap+TEN_HEADROOM>free: raise RuntimeError('fixed cap unavailable')
    warm_job=None
    if row.get('warmup'):
        checkpoint=out/'warmup.json'
        if deadline is not None and checkpoint.exists():
            saved=json.loads(checkpoint.read_text())
            warm,warm_job=saved['metrics'],saved['job']
        else:
            warm,warm_ms=invoke('warmup',mode,row['dims'],e)
            warm_job=os.getenv('SLURM_JOB_ID')
            checkpoint.write_text(json.dumps(dict(metrics=warm,job=warm_job)))
            if deadline is not None and deadline-time.monotonic()<1.08*warm_ms/1000+5:
                raise TimeoutError('defer scored process after warmup')
    m,elapsed=invoke('solver',mode,row['dims'],e)
    if row.get('warmup'):
        parity(warm,m,steps)
    if 'cap_bytes' in row:
        if len(os.sched_getaffinity(0)) < row['cores']:
            raise ValueError('insufficient CPU affinity')
        if mode=='hybrid-team-dynamic' and row['variant']!='fixed0':
            if int(m['DYNAMIC_CPU_THREADS']) != row['cores']-1 or int(m['CPU_PLANE_UPDATES'])<=0:
                raise ValueError('missing requested CPU participation')
    if int(m['OOC_CAP_BYTES'])!=cap or int(m['OOC_DEVICE_BYTES'])>cap: raise ValueError('cap changed')
    if mode=='gpu-team-tail' and (int(m['CPU_PLANE_UPDATES'])!=0 or int(m['TAIL_COPY_THREADS'])!=(2 if row['variant']=='tail2' else 1)): raise ValueError('invalid tail baseline')
    if mode=='team-auto':
        fit=cap//(16*x*y)>=z
        expected='resident' if fit else ('tail2' if min(row['cores'],len(os.sched_getaffinity(0)))>=2 else 'tail')
        if m['AUTO_MODE']!=expected or int(m['CPU_PLANE_UPDATES'])!=0:
            raise ValueError('invalid automatic mode')
        if not fit and (int(m['TAIL_COPY_THREADS'])!=(2 if expected=='tail2' else 1) or not 1<=int(m['OOC_SLAB_PLANES'])<=32):
            raise ValueError('invalid automatic tile or staging allocation')
    if row['tile'] and int(m['OOC_SLAB_PLANES'])!=row['tile']: raise ValueError('requested tile not realized')
    if int(m['TEAM_T'])!=row['depth']: raise ValueError('depth changed')
    if row['variant'].startswith('steal-'):
        claim=int(e.get('PPFP_CPU_CLAIM_TILES','2'))
        batch=min(claim*row['tile'],int(e.get('PPFP_CPU_BATCH_PLANES',str(2*row['tile']))))
        if int(m['CPU_CLAIM_TILES'])!=claim or int(m['CPU_BATCH_PLANES'])!=batch:
            raise ValueError('requested CPU batch or claim not realized')
        if int(m['CPU_PLANE_UPDATES'])<=0: raise ValueError('candidate did no CPU stencil work')
        scratch=8*x*y*min(batch+4,int(m['OOC_TAIL_PLANES'])+1) if row['depth']==2 else 0
        if int(m['CPU_SCRATCH_BYTES'])!=scratch: raise ValueError('CPU scratch size mismatch')
    result=dict(row,warmup_job=warm_job,mode=mode,cap=cap,physical_overflow=16*x*y*z>total,process_ms=elapsed,metrics=m,
                job=os.getenv('SLURM_JOB_ID'),node=os.uname().nodename,
                affinity=sorted(os.sched_getaffinity(0)),revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['plan','run','collect'])
    p.add_argument('--suite',choices=['all','ratio','size','steps','tile','depth','cores','confirm','tile-focus','joint-focus','joint-focus-wide','cpu-batch','cpu-batch-wide','final-confirm','report-scale','report-mechanisms'],default='all')
    p.add_argument('--trials',type=int,default=1)
    p.add_argument('--plan-file',type=Path)
    p.add_argument('--index',type=int)
    p.add_argument('--exe',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--timeout',type=int,default=240)
    a=p.parse_args()
    if a.action=='plan':
        if not 1<=a.trials<=5: p.error('trials must be 1..5')
        base=plan(a.suite)
        rows=[]
        for trial in range(a.trials):
            if a.suite in ('confirm','final-confirm'):
                # Rotate variants within each geometry; reverse geometry
                # order on alternating repetitions. Each row still uses its
                # own allocation, so these are matched sets, not simultaneous.
                groups={}
                for r in base: groups.setdefault(tuple(r['dims']),[]).append(r)
                order=[]
                for g in (list(groups.values()) if trial%2==0 else list(reversed(list(groups.values())))):
                    k=trial%len(g)
                    order.extend(g[k:]+g[:k])
            else:
                order=base if trial%2==0 else list(reversed(base))
            rows.extend(dict(r,trial=trial) for r in order)
        print(json.dumps(rows,indent=2)); return
    rows=json.loads(a.plan_file.read_text())
    if a.action=='run':
        run(a.exe.resolve(),rows[a.index],a.out,a.timeout); return
    results=[]
    # Common-site parity across all variants of a shape and step count.
    refs={}
    for i,row in enumerate(rows):
        f=a.out/str(i)/'result.json'
        if not f.exists():
            results.append(dict(row,index=i,status='MISSING_OR_FAILED')); continue
        r=json.loads(f.read_text()); m=r['metrics']; key=tuple(r['dims'])
        status='PASS'
        try:
            parity_key=(key,row.get('cap_bytes'))
            if parity_key in refs: parity(refs[parity_key],m,key[-1])
            else: refs[parity_key]=m
        except ValueError: status='PARITY_FAIL'
        cpu=int(m['CPU_PLANE_UPDATES']); gpu=int(m['GPU_PLANE_UPDATES'])
        results.append(dict(row,index=i,status=status,job=r.get('job'),warmup_job=r.get('warmup_job'),ready_ms=m['READY_MS'],loop_ms=m['TIME_MS'],
            process_ms=r['process_ms'],cpu_fraction=cpu/(cpu+gpu),cpu_spill_fraction=cpu/max(1,int(m['OOC_TAIL_PLANES'])*key[-1]) if int(m['OOC_TAIL_PLANES']) else '',
            gcells_s=(key[0]-2)*(key[1]-2)*(key[2]-2)*key[-1]/(float(m['READY_MS'])*1e6),
            physical_overflow=r['physical_overflow'],cap=r['cap'],**{k:m.get(k,'') for k in ('TEAM_SETUP_MS','TEAM_GATHER_MS','H2D_MS','D2H_MS','KERNEL_MS','DYNAMIC_CPU_THREADS','OOC_H2D_BYTES','OOC_D2H_BYTES','OOC_DEVICE_BYTES','OOC_SLAB_PLANES','OOC_TAIL_PLANES','PACK_MS','COMMIT_MS','CPU_MS','WAIT_MS','DYNAMIC_CPU_WAIT_MS','FEEDBACK_FIRST_TILES','FEEDBACK_LAST_TILES','FEEDBACK_CHANGES','TAIL_COPY_THREADS','CPU_BATCH_PLANES','CPU_CLAIM_TILES','CPU_SCRATCH_BYTES','AUTO_MODE','SELECT_MS','VALIDATION','VALIDATION_MAX_RATIO')}))
    fields=list(dict.fromkeys(k for r in results for k in r))
    with (a.out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(results)
    summarize(results,a.out)
    summarize_report(results,a.out)
    if rows and rows[0]['group'].startswith('coop-'):
        from cooperation import report
        report(results,a.out)
    print('PASS',sum(r['status']=='PASS' for r in results),'/',len(rows))
    if any(r['status']!='PASS' for r in results): raise SystemExit(1)

def summarize(rows,out):
    """Keep single screens separate from independently repeated matched sets."""
    groups={}
    for r in rows:
        key=(r['group'],tuple(r['dims']),r['depth'],r['tile'],r['cores'])
        groups.setdefault(key,{}).setdefault(r['trial'],[]).append(r)
    comparisons=[]
    aggregates=[]
    for (group,dims,depth,tile,cores),trials in groups.items():
        scope=dict(group=group,dims=list(dims),depth=depth,tile=tile,cores=cores)
        variants=sorted({r['variant'] for rs in trials.values() for r in rs})
        for variant in variants:
            valid=[]; ratios=[]; baseline_ratios=[]
            for trial,rs in sorted(trials.items()):
                by={r['variant']:r for r in rs if r['status']=='PASS'}
                if variant not in by: continue
                r=by[variant]; t=float(r['ready_ms']); valid.append(t)
                if 'tail' not in by or 'tail2' not in by: continue
                a=float(by['tail']['ready_ms']); b=float(by['tail2']['ready_ms'])
                ratio=min(a,b)/t
                ratios.append(ratio); baseline_ratios.append(a/t)
                comparisons.append(dict(scope,trial=trial,variant=variant,ready_ms=t,
                    tail_ms=a,tail2_ms=b,tail_over_variant=a/t,tail2_over_variant=b/t,
                    faster_gpu_control_over_variant=ratio))
            if valid:
                aggregates.append(dict(scope,variant=variant,valid_runs=len(valid),
                    planned_runs=sum(any(r['variant']==variant for r in rs) for rs in trials.values()),
                    ready_median_ms=median(valid),ready_min_ms=min(valid),ready_max_ms=max(valid),
                    matched_sets=len(ratios),median_tail_over_variant=median(baseline_ratios) if ratios else '',
                    median_faster_gpu_control_over_variant=median(ratios) if ratios else '',
                    min_faster_gpu_control_over_variant=min(ratios) if ratios else '',
                    max_faster_gpu_control_over_variant=max(ratios) if ratios else '',
                    wins_vs_both_gpu_controls=sum(x>1 for x in ratios)))
    for name,items in [('aggregate.csv',aggregates),('matched_comparisons.csv',comparisons)]:
        with (out/name).open('w',newline='') as f:
            if items:
                w=csv.DictWriter(f,list(items[0]));w.writeheader();w.writerows(items)

def summarize_report(rows,out):
    """Compare each frozen control and candidate at its own prescribed tile.

    Only the new compact report suites participate. Historical same-tile
    comparisons are unchanged. Failed/missing rows cannot yield a ratio.
    """
    groups={}
    for r in rows:
        if r['group'] not in ('final-confirm','report-size','report-steps','report-mechanisms'):
            continue
        key=(r['group'],tuple(r['dims']),r['depth'],r['cores'])
        groups.setdefault(key,{}).setdefault(r['trial'],[]).append(r)
    comparisons=[]; summaries=[]
    for (group,dims,depth,cores),trials in groups.items():
        scope=dict(group=group,dims=list(dims),depth=depth,cores=cores)
        base_variants={r['variant'] for rs in trials.values() for r in rs}
        control=next(v for v in ('resident','tail2','tail') if v in base_variants)
        variants=sorted(base_variants-{control})
        for v in variants:
            records=[]; planned=0
            for trial,rs in sorted(trials.items()):
                by={r['variant']:r for r in rs}
                if len(by)!=len(rs): raise ValueError('report variants must be unique per matched set')
                if v not in by:continue
                planned+=1
                a=by.get(control); b=by[v]
                if not a or a['status']!='PASS' or b['status']!='PASS':continue
                ratio=float(a['ready_ms'])/float(b['ready_ms'])
                record=dict(scope,trial=trial,control=control,control_tile=a['tile'],
                    candidate=v,candidate_tile=b['tile'],realized_tile=b.get('OOC_SLAB_PLANES',''),
                    auto_mode=b.get('AUTO_MODE',''),control_ready_ms=float(a['ready_ms']),
                    candidate_ready_ms=float(b['ready_ms']),control_over_candidate=ratio)
                comparisons.append(record);records.append(record)
            if records:
                ratios=[r['control_over_candidate'] for r in records]
                summaries.append(dict(scope,control=control,candidate=v,
                    planned_sets=planned,valid_sets=len(records),
                    control_ready_median_ms=median(r['control_ready_ms'] for r in records),
                    candidate_ready_median_ms=median(r['candidate_ready_ms'] for r in records),
                    median_control_over_candidate=median(ratios),
                    min_control_over_candidate=min(ratios),max_control_over_candidate=max(ratios),
                    wins=sum(x>1 for x in ratios)))
    for name,items in [('report_matched.csv',comparisons),('report_aggregate.csv',summaries)]:
        if not groups:continue
        with (out/name).open('w',newline='') as f:
            if items:
                w=csv.DictWriter(f,list(items[0]));w.writeheader();w.writerows(items)

if __name__=='__main__': main()
