"""Paired physical trials, full raw logs, no discarded failures."""
import argparse,csv,json,time,traceback
from pathlib import Path
import numpy as np
import cv2
from active_sim import ActiveSimulation
from active_controller import ActiveController,METHODS
from calibration import WorkerCalibration

ROOT=Path(__file__).resolve().parent

def parameters(seed):
    rng=np.random.default_rng(6200+seed)
    return {'xy':[float(.28+rng.uniform(-.020,.020)),float(rng.uniform(-.020,.020))],
            'yaw':float(np.deg2rad([40.,-40.,55.][seed%3]+rng.uniform(-3.,3.)))}

def image_frame(sim,controller,config):
    frame=np.hstack([sim.render('overview'),sim.last_rgb.copy()])
    cv2.rectangle(frame,(0,0),(960,66),(10,17,26),-1)
    o=sim.last_pose
    labels=[f"{config['method']} | {config['object']} | {config['scenario']} | {controller.state}",
            f"Observer {o['view_angle']:.1f}deg (50..70 only) | grip yaw cmd {np.rad2deg(controller.yaw)%180:.1f}deg",
            f"Vision position {o['confidence']:.2f} / angle {o['yaw_confidence']:.2f} | worker error {config['profile']}"]
    for i,s in enumerate(labels):cv2.putText(frame,s,(8,18+i*20),cv2.FONT_HERSHEY_SIMPLEX,.47,(240,240,240),1)
    return cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)

def run(config,result_dir):
    folder=Path(result_dir)/'trials'/config['id']
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'summary.json').exists():return json.loads((folder/'summary.json').read_text())
    spec=parameters(config['seed']);cal=WorkerCalibration.from_seed(config['profile'],config['seed'])
    summary=dict(config,**spec,success=False,observer_calibration_error=0,
                 worker_rotation=cal.rotation.tolist(),worker_translation=cal.translation.tolist())
    sim=None;writer=None;rows=[];states=[];hold=[]
    begin=time.monotonic()
    try:
        sim=ActiveSimulation(kind=config['object'],azimuth=config['angle'],calibration=cal,
                             scenario=config['scenario'],**spec)
        controller=ActiveController(config['method'],config['angle'])
        if config.get('video'):
            writer=cv2.VideoWriter(str(folder/'demo.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),5,(960,360))
            if not writer.isOpened():raise RuntimeError('Video writer failed')
        collision=None
        for step in range(500):
            o=sim.observe_pose()
            command=controller.update(o,sim)
            m=sim.evaluate()
            if m['unsafe_contacts'] or m['cross_arm_contacts']:
                collision='inter_arm_collision' if m['cross_arm_contacts'] else 'arm_environment_collision'
                controller.transition('FAILED',o['time']);command['enabled']=False;command['velocity'][:]=0
            row={'time':o['time'],'state':controller.state,'view_deg':o['view_angle'],
                 'view_moving':int(o['view_moving']),'position_conf':o['confidence'],'angle_conf':o['yaw_confidence'],
                 'pose_source':o['pose_source'],'pose_memory_age':o['pose_memory_age'],
                 'target_yaw_deg':None if o['yaw'] is None else float(np.rad2deg(o['yaw'])),
                 'grip_yaw_cmd_deg':float(np.rad2deg(controller.yaw)),
                 'truth_yaw_error_deg':m['truth_yaw_error_deg'],'truth_position_error_m':m['truth_reference_error'],
                 'servo_error_m':None if o['error'] is None else float(np.linalg.norm(o['error'])),
                 'object_height_m':m['object_height'],'bilateral_contact':int(m['bilateral_contact']),
                 'command_speed':float(np.linalg.norm(command['velocity'])),'worker_enabled':int(command['enabled'])}
            for i,axis in enumerate('xyz'):
                row['command_v'+axis]=float(command['velocity'][i])
                row['observed_target_'+axis]=None if o['target'] is None else float(o['target'][i])
            rows.append(row);states.append(sim.data.qpos.copy())
            if controller.state=='HOLD':hold.append(m)
            if writer and step%4==0:writer.write(image_frame(sim,controller,config))
            if controller.state in ('DONE','FAILED'):break
            sim.advance_pose(command)
        else:controller.transition('FAILED',float(sim.data.time))
        success=controller.state=='DONE' and len(hold)>=15 and all(x['object_height']>.085 for x in hold) and sum(x['bilateral_contact'] for x in hold)>=.8*len(hold)
        failure=None
        if not success:
            if collision:failure=collision
            elif controller.state=='DONE':failure='miss_or_slip'
            elif controller.events and controller.events[-1]['from']=='RECOVER':failure='visibility_timeout'
            elif controller.events and controller.events[-1]['from']=='LIFT':failure='lift_timeout'
            else:failure='approach_timeout'
        close=[r for r in rows if r['state']=='CLOSE']
        summary.update(success=bool(success),failure=failure,final_state=controller.state,hold_samples=len(hold),
                       view_changes=sim.view_events,state_events=controller.events,
                       close_position_error_mm=None if not close else 1000*close[0]['truth_position_error_m'],
                       close_yaw_error_deg=None if not close else close[0]['truth_yaw_error_deg'],
                       actual_view_min=min(r['view_deg'] for r in rows),actual_view_max=max(r['view_deg'] for r in rows),
                       sim_seconds=float(sim.data.time-sim.start_time))
        if any(r['worker_enabled'] for r in rows if r['view_moving'] or r['state']=='RECOVER'):
            raise AssertionError('Worker must hold during uncertain/moving observation')
        sim.observe_pose()
        cv2.imwrite(str(folder/'final.png'),image_frame(sim,controller,config))
        if writer:writer.write(image_frame(sim,controller,config))
    except Exception as e:
        summary.update(success=False,failure='runtime_error',exception=repr(e),traceback=traceback.format_exc())
    finally:
        if writer:writer.release()
        if sim:sim.close()
    if rows:
        with (folder/'trajectory.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        np.savez_compressed(folder/'states.npz',qpos=np.array(states),dt=.05)
    summary['wall_seconds']=time.monotonic()-begin
    (folder/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    return summary

def suite(seeds):
    result=[]
    for scenario,profile in [('clear','zero'),('clear','t20mm_r5deg'),('occluded','t20mm_r5deg')]:
        for kind in ['cuboid','cube','cylinder']:
            for angle in [50,60,70]:
                for seed in range(seeds):
                    for method in METHODS:
                        ident=f'{scenario}_{profile}_{kind}_{angle}_s{seed}_{method}'
                        result.append(dict(id=ident,scenario=scenario,profile=profile,object=kind,angle=angle,seed=seed,method=method))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--results',default='results');p.add_argument('--index',type=int);p.add_argument('--video',action='store_true')
    args=p.parse_args()
    cases=suite(args.seeds)
    if args.pilot:
        cases=[dict(id=f'pilot_{k}_{s}_{m}',scenario=s,profile='t20mm_r5deg',object=k,angle=60,seed=0,method=m,video=True)
               for k in ['cuboid','cube','cylinder'] for s in ['clear','occluded'] for m in METHODS]
    if args.index is not None:cases=[cases[args.index]]
    for case in cases:
        if args.video:case['video']=True
        summary=run(case,ROOT/args.results)
        print(json.dumps({k:summary.get(k) for k in ['id','success','failure','close_position_error_mm','close_yaw_error_deg','view_changes','exception']}),flush=True)
