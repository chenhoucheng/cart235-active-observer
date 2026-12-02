"""Paired frozen baseline versus joint observer; independent held-out seeds."""
import argparse,concurrent.futures,hashlib,json,multiprocessing,os,platform,time
from pathlib import Path
import numpy as np
from batch50 import ROOT,atomic_json,CART,mujoco,cv2
from run_optimized import run_trial
from cart_grasp import CartSimulation,CartPlanner
from joint_observer import JointSimulation,JointPlanner

SHAPES=['cuboid','cube','cylinder','capsule']
REGRESSION={'cuboid':[0,1,8,9,10,12,15,16,23,24],
            'cube':[0,1,16,20,30,33,49],
            'cylinder':[0,1],
            'capsule':[0,1,8,9,10,12,15,16,23,24]}

def sources():
    paths=list(ROOT.glob('*.py'))
    for name in ['models','cart_inputs','s1_inputs']:
        paths += [p for p in (ROOT/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    paths += [ROOT/n for n in ['cart_config.json','cart_model_manifest.json','d405_spec.json','measured_mount_profile.json','calibrated_view_plan.json','observer30_policy.json']]
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}

def spec(seed):
    rng=np.random.default_rng(seed)
    return dict(seed=seed,xy=[float(CART['target_center_xy_m'][0]+rng.uniform(-.020,.020)),float(CART['target_center_xy_m'][1]+rng.uniform(-.020,.020))],yaw=float(rng.uniform(-np.pi/3,np.pi/3)))

def run_group(task):
    group,out,indices=task;out=Path(out)
    plan=json.loads((ROOT/'calibrated_view_plan.json').read_text())
    cfg=plan['views'][0].copy();cfg['observer_opening_mm']=0
    optimized=group['policy']=='optimized'
    sim=(JointSimulation if optimized else CartSimulation)(cfg,group['shape'],group['observer_profile'])
    planner=(JointPlanner if optimized else CartPlanner)(sim,plan['candidates']['e30'])
    rows=[];start=time.perf_counter()
    try:
        for i in indices:
            s=run_trial(sim,planner,group,i,out,True)
            if s.get('failure')=='runtime_error':raise RuntimeError(s.get('traceback',s))
            rows.append(s)
            progress=dict(group_id=group['group_id'],shape=group['shape'],policy=group['policy'],completed=len(rows),total=len(indices),success=sum(r['success'] for r in rows),failures={k:sum(r['failure']==k for r in rows) for k in sorted({r['failure'] for r in rows if r['failure']})})
            atomic_json(out/'progress'/f'g{group["group_id"]:03d}.json',progress)
            print(json.dumps(progress),flush=True)
    finally:sim.close()
    return dict(**group,completed=len(rows),success=sum(s['success'] for s in rows),wall_seconds=time.perf_counter()-start)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='joint_compare_results');p.add_argument('--workers',type=int,default=2)
    p.add_argument('--policy',choices=['baseline','optimized','both'],default='both');p.add_argument('--seed-base',type=int,default=2026113000)
    p.add_argument('--n',type=int,default=50);p.add_argument('--development',action='store_true');p.add_argument('--indices',type=int,nargs='+');p.add_argument('--shapes',nargs='+',choices=SHAPES,default=SHAPES)
    p.add_argument('--regression',action='store_true')
    a=p.parse_args()
    if not a.development and (a.n!=50 or a.indices or a.shapes!=SHAPES):p.error('Formal evaluation requires4shapes x50cases')
    if a.regression and (not a.development or a.seed_base!=2026112800):p.error('Regression requiresdevelopment mode and original2026112800seeds')
    indices=a.indices if a.indices is not None else list(range(a.n))
    policies=['baseline','optimized'] if a.policy=='both' else [a.policy]
    groups=[dict(group_id=i,shape=shape,view='e30',opening_mm=0,worker_profile='t10mm_r3deg',observer_profile='o10mm_r3deg',method='proactive',stage='full',profile='t10mm_r3deg',policy=policy,seed_base=a.seed_base,n=len(indices),experiment='cart235_v17_joint') for i,(shape,policy) in enumerate((s,k) for s in a.shapes for k in policies)]
    for g in groups:
        g['indices']=REGRESSION[g['shape']] if a.regression else indices
        g['n']=len(g['indices'])
    protocol=dict(groups=groups,n=a.n,pilot=a.development,indices=indices,seed_base=a.seed_base,samples=[spec(a.seed_base+i) for i in range(max(indices)+1)],source_sha256=sources(),
        comparison='Same object placement,yaw and injected calibration direction per seed; baseline code path retains v16 controller and planner.',
        physical_protocol='25s,3mm+4stableframes,105mm commanded lift,1s HOLD,>=15HOLD,COM>.085m,bilateral>=80%;15mm mast,5mm cross-arm,235mm mounts;unchanged geometry,markers,sensor,noise,gripper force,object mass/friction.',
        split='Development uses old20261128xx failure seeds; formal20261130xx seeds are held out until code freeze.')
    out=ROOT/a.out;out.mkdir(exist_ok=True);(out/'progress').mkdir(exist_ok=True)
    if (out/'protocol.json').exists():assert json.loads((out/'protocol.json').read_text())==protocol,'Frozen source mismatch; select a new output directory'
    else:atomic_json(out/'protocol.json',protocol)
    atomic_json(out/'runtime.json',dict(python=platform.python_version(),mujoco=mujoco.__version__,numpy=np.__version__,opencv=cv2.__version__,workers=a.workers))
    start=time.perf_counter();completed=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for f in concurrent.futures.as_completed([pool.submit(run_group,(g,str(out),g['indices'])) for g in groups]):
            completed.append(f.result());atomic_json(out/'completed_groups.json',completed)
    atomic_json(out/'completion.json',dict(groups=len(groups),trials=sum(g['completed'] for g in completed),success=sum(g['success'] for g in completed),pilot=a.development,wall_seconds=time.perf_counter()-start))

if __name__=='__main__':main()
