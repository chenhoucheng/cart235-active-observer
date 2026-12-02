"""Frozen 25s / 3mm / physical lift protocol for camera-relative v7 optimization."""
import argparse,concurrent.futures,json,multiprocessing,platform,time,traceback,hashlib
from pathlib import Path
import numpy as np
from batch50 import ROOT,atomic_json,sample,STATE_NAMES,COLS,mujoco,metrics,unsafe,cv2,CART
from recovery_grasp import RecoverySimulation as OptimizedSimulation,RecoveryController as ShapeController
from optimized_planner import RegisteredPlanner
from observer_error import OBSERVER_ERRORS

EXTRA=['rigid_inliers','rigid_rms_m','camera_error_norm_m']

def placement(index,pilot=False):
    if not pilot:return sample(index)
    seed=2026121000+index;rng=np.random.default_rng(seed)
    return dict(seed=seed,xy=[float(CART['target_center_xy_m'][0]+rng.uniform(-.020,.020)),float(CART['target_center_xy_m'][1]+rng.uniform(-.020,.020))],yaw=float(rng.uniform(-np.pi/3,np.pi/3)))

def prepare():
    from proactive_observer import RobotViewPlanner
    from near_view_probe import metrics
    plan=json.loads((ROOT/'batch50_plan.json').read_text());banks={};details={}
    for config in plan['views']:
        sim=OptimizedSimulation(config,'cube','zero')
        try:
            planner=RobotViewPlanner(sim,[]);bank=[];data=[]
            for candidate in plan['candidates'][config['id']]:
                planner.d.qpos[:]=planner.m.qpos0;planner.d.qpos[planner.obs_qpos]=candidate['q_rad']
                mujoco.mj_forward(planner.m,planner.d)
                p=planner.d.cam_xpos[planner.camera];r=planner.d.cam_xmat[planner.camera].reshape(3,3)
                distance=float(np.linalg.norm(p-sim.focus));down=float(np.degrees(np.arcsin(np.clip(r[2,2],-1,1))))
                if .27<=distance<=.33 and 24<=down<=51:
                    bank.append(candidate);data.append(dict(distance_m=distance,optical_down_deg=down))
            assert len(bank)>=8
            banks[config['id']]=bank;details[config['id']]=data
        finally:sim.close()
    atomic_json(ROOT/'optimized_candidates.json',dict(candidates=banks,measured=details,definition='30cm local candidates; azimuth25..65; initial optical down30/40/45; no far45.7cm candidates'))
    print({k:len(v) for k,v in banks.items()})

def run_trial(sim,planner,group,index,out,pilot=False):
    ident=f'{group["shape"]}_{group["view"]}_{group["observer_profile"]}_{group["method"]}_{group["stage"]}_{index:02d}'
    if 'opening_mm' in group:ident+=f'_jaw{group["opening_mm"]}'
    if 'worker_profile' in group:ident+=f'_worker_{group["worker_profile"]}'
    if 'policy' in group:ident+=f'_{group["policy"]}'
    folder=out/'trials'/ident;folder.mkdir(parents=True,exist_ok=True);path=folder/'summary.json'
    if path.exists():return json.loads(path.read_text())
    spec=placement(index,pilot)
    if 'seed_base' in group:
        seed=group['seed_base']+index;rng=np.random.default_rng(seed)
        spec=dict(seed=seed,xy=[float(CART['target_center_xy_m'][0]+rng.uniform(-.020,.020)),float(CART['target_center_xy_m'][1]+rng.uniform(-.020,.020))],yaw=float(rng.uniform(-np.pi/3,np.pi/3)))
    started=time.perf_counter();rows=[];states=[];holds=[]
    result=dict(id=ident,**group,index=index,**spec,success=False);close_error=None;collision=None
    try:
        sim.reset_trial(spec,group.get('worker_profile',group.get('profile','t20mm_r5deg')))
        if planner:
            planner.last_target=None;planner.last_seen=-1e9;planner.last_check=-1e9;planner.last_move=-1e9
            planner.events=[];planner.trace={};planner.pending=None;planner.valid_after_move=0;planner.verification=[]
            sim.configure_planning_camera(planner.m,planner.camera)
            if hasattr(planner,'reset_trial'):planner.reset_trial(sim)
        controller=getattr(sim,'controller_class',ShapeController)(group['shape']);init=metrics(sim,sim.focus)
        for step in range(500):
            mujoco.mj_forward(sim.model,sim.data)
            visual=controller.state not in ('CLOSE','LIFT','HOLD','DONE','FAILED')
            if visual:ob=sim.observe_pose()
            else:
                tool,rotation,_,_=sim.encoder_frames()
                ob=dict(time=float(sim.data.time),error=None,confidence=0.,target_confidence=0.,yaw_confidence=0.,
                    tool=tool,tool_yaw=float(np.arctan2(rotation[1,0],rotation[0,0])),view_moving=sim.moving_view,
                    rigid_inliers=0,rigid_rms_m=None,gripper_confidence=0.)
            command=controller.update(ob,sim)
            if planner and visual:planner.update(sim,ob,controller,command)
            evaluation=sim.evaluate();bad=unsafe(sim) or evaluation['unsafe_contacts'] or evaluation['cross_arm_contacts']
            if bad:
                collision=bad;controller.transition('FAILED',ob['time']);command['enabled']=False;command['velocity'][:]=0.
            view=metrics(sim,sim.focus)
            camera_error=np.nan if not visual or ob['target_camera'] is None else float(np.linalg.norm(ob['target_camera']-ob['gripper_camera']))
            rows.append([ob['time'],STATE_NAMES.index(controller.state),ob['target_confidence'] if visual else np.nan,
                ob['gripper_confidence'] if visual else np.nan,ob['yaw_confidence'],np.nan if ob['error'] is None else np.linalg.norm(ob['error']),
                evaluation['object_height'],int(evaluation['bilateral_contact']),int(sim.moving_view),int(command['enabled']),
                view['optical_down_tilt_deg'],view['azimuth_deg'],evaluation['truth_reference_error'],len(planner.events) if planner else 0,int(visual),
                ob['rigid_inliers'],np.nan if ob['rigid_rms_m'] is None else ob['rigid_rms_m'],camera_error])
            states.append(sim.data.qpos.copy())
            if controller.state=='HOLD':holds.append(evaluation)
            if controller.state=='CLOSE' and close_error is None:close_error=1000*evaluation['truth_reference_error']
            if controller.state in ('DONE','FAILED'):break
            sim.advance_pose(command)
        else:controller.transition('FAILED',float(sim.data.time))
        success=controller.state=='DONE' and len(holds)>=15 and all(e['object_height']>.085 for e in holds) and sum(e['bilateral_contact'] for e in holds)>=.8*len(holds)
        margin_only=bool(collision) and all(isinstance(c,dict) and 'cart_clearance' in c and not c['cart_clearance']['contacts'] for c in collision)
        failure=None if success else ('clearance_limit' if margin_only else 'collision' if collision else 'miss_or_slip' if controller.state=='DONE' else 'visibility_timeout' if controller.events and controller.events[-1]['from']=='RECOVER' else 'motion_timeout')
        a=np.array(rows);assert not np.any((a[:,8]>0)&(a[:,9]>0))
        result.update(success=bool(success),failure=failure,final_state=controller.state,hold_samples=len(holds),close_position_error_mm=close_error,
            collision=collision,initial_view=init,final_view=metrics(sim,sim.focus),events=controller.events,
            observer_events=planner.events if planner else [],view_verification=planner.verification if planner else [],
            sim_seconds=float(sim.data.time-sim.start_time),calibration_rotation=sim.calibration.rotation.tolist(),calibration_translation_m=sim.calibration.translation.tolist())
        if planner and hasattr(planner,'metadata'):result['recovery_diagnostics']=planner.metadata()
    except Exception as exc:result.update(failure='runtime_error',exception=repr(exc),traceback=traceback.format_exc())
    if rows:np.savez_compressed(folder/'trace.npz',columns=np.array(COLS+EXTRA),trace=np.array(rows),qpos=np.array(states),dt=.05)
    result['wall_seconds']=time.perf_counter()-started;result.update(sim.experiment_metadata());atomic_json(path,result)
    return result

def group_run(task):
    group,out,limit,pilot=task;out=Path(out);plan=json.loads((ROOT/'batch50_plan.json').read_text())
    config=next(c for c in plan['views'] if c['id']==group['view']);sim=OptimizedSimulation(config,group['shape'],group['observer_profile'],stage=group['stage'])
    bank=json.loads((ROOT/'optimized_candidates.json').read_text())['candidates'][group['view']]
    planner=RegisteredPlanner(sim,bank,group['stage']) if group['method']=='proactive' else None
    results=[];start=time.perf_counter()
    try:
        for index in range(limit):
            result=run_trial(sim,planner,group,index,out,pilot);results.append(result)
            if result['failure']=='runtime_error':raise RuntimeError(result.get('traceback',result))
    finally:sim.close()
    return dict(**group,completed=len(results),success=sum(r['success'] for r in results),
        failures={f:sum(r['failure']==f for r in results) for f in sorted({r['failure'] for r in results if r['failure']})},wall_seconds=time.perf_counter()-start)

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--pilot',action='store_true')
    p.add_argument('--limit',type=int,default=50);p.add_argument('--workers',type=int,default=8);p.add_argument('--out',default='optimized_results')
    p.add_argument('--stage',choices=['core','full','both'],default='full');p.add_argument('--views',nargs='+',default=['e30','e40','e45'])
    p.add_argument('--errors',nargs='+',default=list(OBSERVER_ERRORS));p.add_argument('--shapes',nargs='+',default=['cuboid','cube','cylinder','capsule'])
    a=p.parse_args()
    if a.prepare:prepare();return
    stages=['core','full'] if a.stage=='both' else [a.stage]
    groups=[dict(shape=k,view=v,observer_profile=o,method=m,stage=st,n=50,profile='t20mm_r5deg')
        for st in stages for o in a.errors for v in a.views for k in a.shapes for m in ['fixed','proactive']]
    out=ROOT/a.out;out.mkdir(exist_ok=True)
    atomic_json(out/'protocol.json',dict(groups=groups,limit=a.limit,pilot=a.pilot,mujoco=mujoco.__version__,numpy=np.__version__,opencv=cv2.__version__,
        platform=platform.platform(),trial_budget_seconds=25,closure_threshold_m=.003,physical_success='DONE, >=15HOLD, all COMz>.085, bilateral>=80%',
        registration='six rigid RGBD markers + known geometry + encoder-only FK; injected errors never supplied to visual registration',
        uncertainty='7 fixed scenarios around visual mount estimate, translation5mm/rotation1.5deg; not continuous worst-case guarantee'))
    start=time.perf_counter();done=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(group_run,(g,str(out),a.limit,a.pilot)) for g in groups]
        for future in concurrent.futures.as_completed(futures):
            result=future.result();done.append(result);atomic_json(out/'completed_groups.json',done);print(json.dumps(result),flush=True)
    atomic_json(out/'completion.json',dict(groups=len(done),trials=sum(r['completed'] for r in done),wall_seconds=time.perf_counter()-start))

if __name__=='__main__':main()
