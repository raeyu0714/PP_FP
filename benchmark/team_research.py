#!/usr/bin/env python3
"""One allocation per trial; frozen screens, independent confirmation, raw evidence."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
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
    return rows

def env_for(row):
    e={k:v for k,v in os.environ.items() if not k.startswith('PPFP_') and k not in ('OMP_PLACES','ST_KERNEL')}
    x,y,z,steps=row['dims']; plane=16*x*y
    cap=min(TEN_CAP,plane*z)
    variant=row['variant']; depth=row['depth']; cores=row['cores']
    cut=max(0,z-cap//plane+1)
    e.update(OMP_NUM_THREADS=str(cores),OMP_PROC_BIND='false',PPFP_TEAM_T=str(depth),
             PPFP_OOC_BYTES=str(cap),PPFP_VALIDATION_CUT=str(min(z-3,cut)))
    if row['tile']:
        e.update(PPFP_DYNAMIC_CHUNK=str(row['tile']),PPFP_TAIL_TILE_MIB='1024')
    if variant.startswith('resident-hybrid'):
        mode='hybrid-team'; e['PPFP_CPU_PLANES']=variant.removeprefix('resident-hybrid')
    elif variant=='resident': mode='gpu-team'
    elif variant in ('tail','tail2'):
        mode='gpu-team-tail'; e['PPFP_TAIL_COPY_THREADS']=str(2 if variant=='tail2' else 1)
    else:
        mode='hybrid-team-dynamic'
        if variant.startswith('fixed'): e['PPFP_DYNAMIC_FIXED_PERCENT']=variant[5:]
        else: e['PPFP_DYNAMIC_POLICY']=variant
    return e,mode,cap

def run(exe,row,out,timeout):
    out.mkdir(parents=True,exist_ok=True)
    e,mode,cap=env_for(row)
    x,y,z,steps=row['dims']
    need=16*x*y*z*5//4+2*GIB
    if available_ram()<need: raise RuntimeError('insufficient host RAM')
    def invoke(name,mode,dims,env):
        start=time.monotonic()
        with (out/(name+'.log')).open('w') as log:
            subprocess.run([str(exe),mode,*map(str,dims),'@generated','@validate'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=timeout)
        elapsed=(time.monotonic()-start)*1000
        m=dict(re.findall(r'\b([A-Za-z_][A-Za-z_0-9]*)=([^\s]+)',(out/(name+'.log')).read_text()))
        if not 0<float(m['TIME_MS'])<=float(m['READY_MS'])<=elapsed+1: raise ValueError('invalid timers')
        if int(m['CPU_PLANE_UPDATES'])+int(m['GPU_PLANE_UPDATES'])!=(dims[2]-2)*dims[3]: raise ValueError('work coverage')
        if m['VALIDATION']!=('fp64_spots' if dims[3]<=20 else 'finite_spots'): raise ValueError('validation scope')
        if dims[3]<=20 and not 0<=float(m['VALIDATION_MAX_RATIO'])<=1: raise ValueError('FP64 spots failed')
        return m,elapsed
    # Odd and even steps: same generated input and common sites; compare
    # against independent resident execution before allocating the large grid.
    for nstep in (3,4):
        small=(33,19,65,nstep); sp=16*33*19
        se=dict(e,PPFP_OOC_BYTES=str(sp*65),PPFP_VALIDATION_CUT='4')
        for k in ('PPFP_DYNAMIC_CHUNK','PPFP_TAIL_TILE_MIB','PPFP_TAIL_COPY_THREADS','PPFP_DYNAMIC_FIXED_PERCENT','PPFP_DYNAMIC_POLICY','PPFP_CPU_PLANES'):
            se.pop(k,None)
        ref,_=invoke('smoke-resident-'+str(nstep),'gpu-team',small,se)
        ve=dict(e,PPFP_VALIDATION_CUT='4',PPFP_OOC_BYTES=str(sp*(40 if mode in ('gpu-team-tail','hybrid-team-dynamic') else 65)))
        if mode=='hybrid-team': ve['PPFP_CPU_PLANES']='4'
        probe,_=invoke('smoke-variant-'+str(nstep),mode,small,ve)
        parity(ref,probe,nstep)
    free,total=int(ref['CUDA_FREE_BYTES']),int(ref['CUDA_TOTAL_BYTES'])
    if cap+TEN_HEADROOM>free: raise RuntimeError('fixed cap unavailable')
    m,elapsed=invoke('solver',mode,row['dims'],e)
    if int(m['OOC_CAP_BYTES'])!=cap or int(m['OOC_DEVICE_BYTES'])>cap: raise ValueError('cap changed')
    if mode=='gpu-team-tail' and (int(m['CPU_PLANE_UPDATES'])!=0 or int(m['TAIL_COPY_THREADS'])!=(2 if row['variant']=='tail2' else 1)): raise ValueError('invalid tail baseline')
    if row['tile'] and int(m['OOC_SLAB_PLANES'])!=row['tile']: raise ValueError('requested tile not realized')
    if int(m['TEAM_T'])!=row['depth']: raise ValueError('depth changed')
    result=dict(row,mode=mode,cap=cap,physical_overflow=16*x*y*z>total,process_ms=elapsed,metrics=m,
                job=os.getenv('SLURM_JOB_ID'),node=os.uname().nodename,
                affinity=sorted(os.sched_getaffinity(0)),revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['plan','run','collect'])
    p.add_argument('--suite',choices=['all','ratio','size','steps','tile','depth','cores'],default='all')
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
            if key in refs: parity(refs[key],m,key[-1])
            else: refs[key]=m
        except ValueError: status='PARITY_FAIL'
        cpu=int(m['CPU_PLANE_UPDATES']); gpu=int(m['GPU_PLANE_UPDATES'])
        results.append(dict(row,index=i,status=status,ready_ms=m['READY_MS'],loop_ms=m['TIME_MS'],
            process_ms=r['process_ms'],cpu_fraction=cpu/(cpu+gpu),cpu_spill_fraction=cpu/max(1,int(m['OOC_TAIL_PLANES'])*key[-1]) if int(m['OOC_TAIL_PLANES']) else '',
            gcells_s=(key[0]-2)*(key[1]-2)*(key[2]-2)*key[-1]/(float(m['READY_MS'])*1e6),
            physical_overflow=r['physical_overflow'],cap=r['cap'],**{k:m.get(k,'') for k in ('OOC_H2D_BYTES','OOC_D2H_BYTES','OOC_DEVICE_BYTES','OOC_SLAB_PLANES','OOC_TAIL_PLANES','PACK_MS','COMMIT_MS','CPU_MS','WAIT_MS','DYNAMIC_CPU_WAIT_MS','FEEDBACK_FIRST_TILES','FEEDBACK_LAST_TILES','FEEDBACK_CHANGES','TAIL_COPY_THREADS','VALIDATION','VALIDATION_MAX_RATIO')}))
    fields=list(dict.fromkeys(k for r in results for k in r))
    with (a.out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(results)
    print('PASS',sum(r['status']=='PASS' for r in results),'/',len(rows))
    if any(r['status']!='PASS' for r in results): raise SystemExit(1)

if __name__=='__main__': main()
