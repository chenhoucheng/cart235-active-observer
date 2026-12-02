"""Closer/lower camera configurations. Frozen models/controllers are not edited."""
import argparse,concurrent.futures,csv,hashlib,json,multiprocessing,subprocess,time,zipfile
from pathlib import Path
import cv2,numpy as np
from active_sim import ActiveSimulation
from active_controller import ActiveController
from pose_vision import MarkerPoseMemory
from calibration import WorkerCalibration
from simulator import mujoco
from near_view_probe import ROOT,OUT,metrics,unsafe
from relative_geometry import JointFrameGeometry,json_value
from relation_overlay import annotate,scene_context,text
from render_relationships import open_video,scalar_row,write_csv
from run_v3 import parameters

def make_plan():
    probe=json.loads((OUT/'reachability_probe.json').read_text())
    lower=next(x for x in json.loads((OUT/'side30_search.json').read_text()) if x['reachable'])
    forty_five=next(x for x in probe['views'] if x['elevation_deg']==45)['candidates'][0]
    baseline_q=json.loads((ROOT/'observer_path.json').read_text())['60']
    plan=[dict(id='old_e40',label='Original',elevation_deg=40.,azimuth_deg=60.,distance_m=float(probe['baseline']['focus_distance_m']),q_rad=baseline_q),
          dict(id='near_e45',label='Near 45',elevation_deg=45.,azimuth_deg=60.,distance_m=.30,q_rad=forty_five['q_rad']),
          dict(id='near_e30',label='Near 30',elevation_deg=30.,azimuth_deg=float(lower['azimuth_deg']),distance_m=.30,q_rad=lower['q_rad'])]
    (OUT/'view_plan.json').write_text(json.dumps(plan,indent=2))
    return plan

class NearViewSimulation(ActiveSimulation):
    def __init__(self,config,kind='cuboid',xy=(.28,0),yaw=0,calibration=None,initial_condition=True):
        super().__init__(kind=kind,azimuth=60,xy=xy,yaw=yaw,calibration=calibration,scenario='clear')
        self.view_config=config
        self.observer_opening_mm=float(config.get('observer_opening_mm',70.))
        if not 0<=self.observer_opening_mm<=70:raise ValueError('Observer opening must be 0..70 mm')
        self.obs_finger_qpos=np.array([self.model.jnt_qposadr[self.model.joint(f'obs_joint{i}').id] for i in [7,8]])
        self.obs_gripper_actuator=self.model.actuator('obs_gripper').id
        # Common observer tracking gains for EVERY comparison configuration.
        # The old wrist kp=10 could stop short under simulated joint friction.
        # This changes servo tuning only; robot geometry/mount/base stay fixed.
        for actuator in self.obs_actuators:
            self.model.actuator_gainprm[actuator,0]=80.
            self.model.actuator_biasprm[actuator,1]=-80.
            self.model.actuator_biasprm[actuator,2]=-12.
        self.view_waypoints=[]
        self.cache=None
        if initial_condition:
            # Standard episode reset only. No camera or joint teleport during grasp.
            goal=np.array(config['q_rad'])
            self.data.qpos[self.obs_qpos]=goal;self.data.qvel[self.obs_dof]=0.
            self.data.ctrl[self.obs_actuators]=goal;self.obs_command=goal.copy()
            half=self.gripper_target(self.observer_opening_mm)
            self.data.qpos[self.obs_finger_qpos]=[half,-half]
            self.data.ctrl[self.obs_gripper_actuator]=half
            mujoco.mj_forward(self.model,self.data)
            for _ in range(200):mujoco.mj_step(self.model,self.data)
        mujoco.mj_forward(self.model,self.data)
        self.pose_memory=MarkerPoseMemory();self.start_time=float(self.data.time)

    def request_view(self,angle):
        raise RuntimeError('This experiment holds each camera configuration fixed to isolate its effect')

def sensor_frame(sim,record,kind):
    view=metrics(sim,sim.focus)
    frame=annotate(sim.last_rgb,record,sim.spots)
    cv2.rectangle(frame,(0,0),(960,98),(14,22,30),-1)
    text(frame,f"{sim.view_config['label']} | optical down tilt {view['optical_down_tilt_deg']:.1f}deg",(12,25),scale=.65)
    text(frame,f"{kind} | {record['state']} | azimuth {view['azimuth_deg']:.1f}deg | camera height {view['camera_height_m']*100:.1f}cm",(12,51),scale=.54)
    text(frame,f"Focus range {view['focus_distance_m']*100:.1f}cm | G conf {record['gripper_conf']:.2f} | T conf {record['target_conf']:.2f}",(12,78),scale=.54)
    return frame

def whole_frame(sim,record,kind):
    view=metrics(sim,sim.focus)
    frame=scene_context(sim.render('overview'),record,kind)
    cv2.rectangle(frame,(0,0),(960,98),(14,22,30),-1)
    text(frame,f"{sim.view_config['label']}: actual robot pose",(12,27),scale=.65)
    text(frame,f"Down tilt {view['optical_down_tilt_deg']:.1f}deg | azimuth {view['azimuth_deg']:.1f}deg",(12,54),scale=.57)
    text(frame,f"Camera z {view['camera_height_m']*100:.1f}cm | range {view['focus_distance_m']*100:.1f}cm",(12,81),scale=.57)
    return frame

def move_check(config):
    """Actually drive from the old observer pose to the new pose; worker holds."""
    sim=NearViewSimulation(config,initial_condition=False)
    goal=np.array(config['q_rad']);rows=[];bad=[]
    writer=open_video(OUT/(config['id']+'_observer_move.mp4'),960,720,10)
    try:
        for step in range(320):
            sim.obs_command+=np.clip(goal-sim.obs_command,-.35*sim.dt,.35*sim.dt)
            sim.data.ctrl[sim.obs_actuators]=sim.obs_command
            sim.data.ctrl[:6]=sim.q_command;sim.data.ctrl[6]=.035
            for _ in range(25):
                mujoco.mj_step(sim.model,sim.data)
                contacts=unsafe(sim)
                if contacts:bad.extend(contacts);break
            mujoco.mj_forward(sim.model,sim.data)
            view=metrics(sim,sim.focus)
            rows.append(dict(time=float(sim.data.time),**view,max_joint_goal_error=float(np.max(np.abs(sim.data.qpos[sim.obs_qpos]-goal)))))
            if step%2==0:
                frame=cv2.resize(cv2.cvtColor(sim.render('overview'),cv2.COLOR_RGB2BGR),(960,720))
                cv2.rectangle(frame,(0,0),(960,95),(14,22,30),-1)
                text(frame,f"Joint-actuated observer move: {config['label']}",(12,28),scale=.66)
                text(frame,f"Actual down tilt {view['optical_down_tilt_deg']:.1f}deg | z={view['camera_height_m']*100:.1f}cm | range={view['focus_distance_m']*100:.1f}cm",(12,58),scale=.55)
                text(frame,'Worker holds. Bases / camera mount unchanged.',(12,83),scale=.55)
                writer.stdin.write(frame.tobytes())
            settled=(np.max(np.abs(sim.obs_command-goal))<1e-6 and np.max(np.abs(sim.data.qvel[sim.obs_dof]))<.025)
            accurate=(abs(view['optical_down_tilt_deg']-config['elevation_deg'])<1. and abs(view['focus_distance_m']-config['distance_m'])<.006)
            if bad or (settled and accurate and step>20):break
        view=metrics(sim,sim.focus)
        passed=not bad and abs(view['optical_down_tilt_deg']-config['elevation_deg'])<1. and abs(view['focus_distance_m']-config['distance_m'])<.006
        result=dict(passed=passed,requested=config,measured=view,contacts=bad,steps=len(rows),joint_motion_not_teleport=True)
        (OUT/(config['id']+'_motion.json')).write_text(json.dumps(result,indent=2))
        (OUT/(config['id']+'_motion_trace.json')).write_text(json.dumps(rows,indent=2))
        return result
    finally:
        writer.stdin.close()
        if writer.wait()!=0:raise RuntimeError('Motion video encoding failed')
        sim.close()

def run_case(config,kind,seed):
    ident=f"{config['id']}_{kind}_s{seed}";folder=OUT/'trials'/ident;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'summary.json').exists():return json.loads((folder/'summary.json').read_text())
    spec=parameters(seed);sim=None;writer=None;rows=[];states=[];hold=[];started=time.monotonic()
    summary=dict(id=ident,view=config['id'],object=kind,seed=seed,**spec,success=False)
    try:
        sim=NearViewSimulation(config,kind=kind,calibration=WorkerCalibration.from_seed('t20mm_r5deg',seed),**spec)
        controller=ActiveController('pose_fixed',int(config['azimuth_deg']));geometry=JointFrameGeometry(sim)
        initial_view=metrics(sim,sim.focus);summary['initial_view']=initial_view
        if seed==0:writer=open_video(folder/'sensor.mp4',960,720,10)
        captured_cue=False;collision=None;close_error=None
        for step in range(500):
            mujoco.mj_forward(sim.model,sim.data)
            ob=sim.observe_pose();command=controller.update(ob,sim);m=sim.evaluate()
            contacts=unsafe(sim)
            if contacts or m['unsafe_contacts'] or m['cross_arm_contacts']:
                controller.transition('FAILED',ob['time']);command['enabled']=False;command['velocity'][:]=0.;collision=contacts or m['unsafe_contacts'] or m['cross_arm_contacts']
            record=geometry.measure(sim,ob,controller.state,command);row=scalar_row(record)
            row.update(object_height_m=m['object_height'],bilateral_contact=int(m['bilateral_contact']),
                       optical_down_deg=metrics(sim,sim.focus)['optical_down_tilt_deg'],angle_confidence=ob['yaw_confidence'])
            rows.append(row);states.append(sim.data.qpos.copy())
            if controller.state=='HOLD':hold.append(m)
            if writer and step%2==0:writer.stdin.write(sensor_frame(sim,record,kind).tobytes())
            error_norm=None if ob['error'] is None else float(np.linalg.norm(ob['error']))
            if not captured_cue and controller.state=='APPROACH' and error_norm is not None and error_norm<=.055:
                captured_cue=True
                cv2.imwrite(str(folder/'cue.png'),sensor_frame(sim,record,kind));cv2.imwrite(str(folder/'scene.png'),whole_frame(sim,record,kind))
            if controller.state=='CLOSE' and close_error is None:
                close_error=m['truth_reference_error']
                cv2.imwrite(str(folder/'pregrasp.png'),sensor_frame(sim,record,kind))
                (folder/'pregrasp_geometry.json').write_text(json.dumps(json_value(record),indent=2))
            if controller.state in ['DONE','FAILED']:break
            sim.advance_pose(command)
        else:controller.transition('FAILED',float(sim.data.time))
        success=controller.state=='DONE' and len(hold)>=15 and all(m['object_height']>.085 for m in hold) and sum(m['bilateral_contact'] for m in hold)>=.8*len(hold)
        failure=None if success else ('collision' if collision else ('miss_or_slip' if controller.state=='DONE' else ('visibility_timeout' if controller.events and controller.events[-1]['from']=='RECOVER' else 'motion_timeout')))
        summary.update(success=bool(success),failure=failure,final_state=controller.state,hold_samples=len(hold),
                       close_position_error_mm=None if close_error is None else close_error*1000,
                       collision=collision,final_view=metrics(sim,sim.focus),events=controller.events,
                       sim_seconds=float(sim.data.time-sim.start_time))
        final=sensor_frame(sim,record,kind)
        cv2.rectangle(final,(0,98),(960,132),(14,22,30),-1)
        text(final,f"Physical lift + hold success: {success} | {failure or 'verified'}",(12,121),scale=.58)
        cv2.imwrite(str(folder/'final.png'),final)
        if not (folder/'scene.png').exists():cv2.imwrite(str(folder/'scene.png'),whole_frame(sim,record,kind))
        if not (folder/'cue.png').exists():cv2.imwrite(str(folder/'cue.png'),final)
        if not (folder/'pregrasp.png').exists():cv2.imwrite(str(folder/'pregrasp.png'),final)
    except Exception as e:
        import traceback
        summary.update(success=False,failure='runtime_error',exception=repr(e),traceback=traceback.format_exc())
    finally:
        if writer:
            writer.stdin.close()
            if writer.wait()!=0:raise RuntimeError('Trial video encoding failed')
        if sim:sim.close()
    if rows:
        write_csv(folder/'relations_20hz.csv',rows);np.savez_compressed(folder/'states.npz',qpos=np.array(states),dt=.05)
    summary['wall_seconds']=time.monotonic()-started
    (folder/'summary.json').write_text(json.dumps(summary,indent=2))
    return summary

def job(args):return run_case(*args)

def comparison(plan):
    # Same object/seed; same physical clock, with explicit last-frame repetition.
    paths=[OUT/'trials'/f"{c['id']}_cuboid_s0"/'sensor.mp4' for c in plan]
    caps=[cv2.VideoCapture(str(p)) for p in paths]
    writer=open_video(OUT/'view_comparison.mp4',2880,720,10);last=[None]*3;ended=[False]*3
    try:
        while True:
            any_new=False;frames=[]
            for i,cap in enumerate(caps):
                ok,frame=cap.read()
                if ok:last[i]=frame;any_new=True
                else:ended[i]=True
                if last[i] is None:raise RuntimeError('Missing case comparison video')
                frame=last[i].copy()
                if ended[i]:
                    cv2.rectangle(frame,(0,98),(960,130),(14,22,30),-1)
                    text(frame,'Trial ended: final frame repeated for comparison',(12,121),scale=.55)
                frames.append(frame)
            if not any_new:break
            writer.stdin.write(np.hstack(frames).tobytes())
    finally:
        for c in caps:c.release()
        writer.stdin.close()
        if writer.wait()!=0:raise RuntimeError('Comparison video encoding failed')
    top,margin,gap,bottom=100,110,12,55
    figure=np.full((top+3*720+2*gap+bottom,margin+3*960+2*gap,3),255,np.uint8)
    for j,title in enumerate(['Scene / observer pose','Camera relative-position cue','Pre-grasp / final state']):
        cv2.putText(figure,title,(margin+j*(960+gap)+70,67),cv2.FONT_HERSHEY_SIMPLEX,1.,(20,25,30),2,cv2.LINE_AA)
    for i,config in enumerate(plan):
        folder=OUT/'trials'/f"{config['id']}_cuboid_s0"
        for j,name in enumerate(['scene.png','cue.png','pregrasp.png']):
            image=cv2.imread(str(folder/name));x=margin+j*(960+gap);y=top+i*(720+gap)
            figure[y:y+720,x:x+960]=image
        label=np.full((90,720,3),255,np.uint8)
        cv2.putText(label,f"{config['label']} ({config['elevation_deg']:.0f}deg)",(170,55),cv2.FONT_HERSHEY_SIMPLEX,1.,(20,25,30),2,cv2.LINE_AA)
        label=cv2.rotate(label,cv2.ROTATE_90_COUNTERCLOCKWISE)
        y=top+i*(720+gap);figure[y:y+720,5:95]=label
    cv2.putText(figure,'Down tilt and azimuth are different angles. Base poses, camera mount, worker control and objects are unchanged.',(130,figure.shape[0]-18),cv2.FONT_HERSHEY_SIMPLEX,.85,(20,25,30),2,cv2.LINE_AA)
    cv2.imwrite(str(OUT/'near_view_comparison.png'),figure)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');p.add_argument('--report-only',action='store_true');p.add_argument('--seeds',type=int,default=3);a=p.parse_args()
    OUT.mkdir(exist_ok=True);plan=make_plan()
    if not a.report_only:
        for config in plan[1:]:
            motion_path=OUT/(config['id']+'_motion.json')
            previous=json.loads(motion_path.read_text()) if motion_path.exists() else None
            result=previous if previous and previous.get('passed') and previous.get('requested')==config else move_check(config)
            print('motion check',config['id'],result['passed'],result['measured'],flush=True)
            if not result['passed']:raise RuntimeError('Observer setup motion check failed')
        if a.prepare_only:raise SystemExit(0)
        jobs=[(config,kind,seed) for config in plan for kind in ['cuboid','cube','cylinder'] for seed in range(a.seeds)]
        (OUT/'trial_manifest.json').write_text(json.dumps([dict(view=c['id'],object=k,seed=s) for c,k,s in jobs],indent=2))
        summaries=[]
        # Mesa render contexts cannot safely be inherited by forked workers.
        with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
            for summary in pool.map(job,jobs):
                summaries.append(summary);print(json.dumps({k:summary.get(k) for k in ['id','success','failure','close_position_error_mm','exception']}),flush=True)
        (OUT/'all_summaries.json').write_text(json.dumps(summaries,indent=2))
    comparison(plan)
    print('Comparison images and videos generated',flush=True)
