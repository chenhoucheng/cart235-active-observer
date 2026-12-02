"""Paired 4 shape x 3 view x 3 calibration x 2 policy x 50 physics trials."""
import os
os.environ.setdefault('MUJOCO_GL', 'glfw' if os.name == 'nt' else 'egl')
os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE', '0')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse, concurrent.futures, copy, hashlib, json, multiprocessing, platform, time, traceback
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
from d405_sensor import D405DepthProxy,WIDTH,HEIGHT
CART=json.loads((Path(__file__).resolve().parent/'cart_config.json').read_text())
import numpy as np
cv2.setNumThreads(1)
from active_controller import ActiveController
from calibration import WorkerCalibration, PROFILES
from pose_vision import MarkerPoseMemory
from proactive_observer import ProactiveSimulation, RobotViewPlanner
from near_view_probe import metrics, unsafe
from simulator import mujoco
from tracked_detector import TrackedDetector

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'batch50_results'
PROFILES['t10mm_r3deg'] = (10., 3.)
SHAPES = ['cuboid','cube','cylinder','capsule']
ERRORS = ['zero','t10mm_r3deg','t20mm_r5deg']
METHODS = ['fixed','proactive']
STATE_NAMES = ['ALIGN_ABOVE','APPROACH','RECOVER','CLOSE','LIFT','HOLD','DONE','FAILED']
COLS = ['time','state','target_conf','gripper_conf','angle_conf','servo_error_m','object_height_m',
        'bilateral_contact','view_moving','worker_enabled','down_deg','azimuth_deg','truth_error_m','moves','visual_updated']


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temp.replace(path)


def sample(index, pilot=False):
    seed = (88000 if pilot else 2026112800)+index
    rng = np.random.default_rng(seed)
    return dict(seed=seed, xy=[float(CART['target_center_xy_m'][0]+rng.uniform(-.020,.020)), float(CART['target_center_xy_m'][1]+rng.uniform(-.020,.020))],
                yaw=float(rng.uniform(-np.pi/3,np.pi/3)))


def prepare():
    old_plan = json.loads((ROOT/'near_view_delivery/view_plan.json').read_text())
    old_banks = json.loads((ROOT/'observer_candidates.json').read_text())
    plan = []
    for angle in [30,40,45]:
        if angle == 30:
            q = next(c for c in old_plan if c['id']=='near_e30')['q_rad']
        else:
            q = next(c for c in old_banks['near_e45'] if c['azimuth_deg']==45 and c['elevation_deg']==angle and c['focus_z_m']==.09)['q_rad']
        plan.append(dict(id=f'e{angle}',label=f'Initial down {angle} deg',elevation_deg=angle,azimuth_deg=45.,distance_m=.30,q_rad=q))
    banks = {}
    for config in plan:
        pool = [dict(q_rad=config['q_rad'],azimuth_deg=45.,elevation_deg=config['elevation_deg'],focus_z_m=.09)]
        for b in old_banks.values():
            for c in b:
                if not 25 <= c['azimuth_deg'] <= 65:
                    continue
                if np.max(np.abs(np.array(c['q_rad'])-config['q_rad'])) > .9:
                    continue
                if any(np.linalg.norm(np.array(c['q_rad'])-p['q_rad']) < .005 for p in pool):
                    continue
                pool.append(c)
        banks[config['id']] = pool
    model = ET.parse(ROOT/'models/active_cube.xml')
    geom = model.find('.//geom[@name="cube"]')
    geom.set('type','capsule');geom.set('size','.015 .005')
    geom.set('quat','.7071067811865476 0 .7071067811865476 0')
    model.write(ROOT/'models/active_capsule.xml')
    OUT.mkdir(exist_ok=True)
    matrix = [dict(shape=k,view=c['id'],profile=p,method=m,n=50) for k in SHAPES for c in plan for p in ERRORS for m in METHODS]
    atomic_json(ROOT/'batch50_plan.json',dict(views=plan,candidates=banks,matrix=matrix,
        shape_dimensions_mm={'cuboid':[80,30,40],'cube':[40,40,40],'cylinder':[40,40],'capsule':[40,30,30]},
        profiles={p:PROFILES[p] for p in ERRORS},random_samples=[sample(i) for i in range(50)],
        calibration_definition='Common erroneous worker camera-to-base SE3 applied to visual target and gripper; translation cancels in relative error; no observer or true TCP/joint error.',
        protocol='20 Hz RGB-D/control, 500 Hz physics, 25 s trial cap, physical lift + 1 s hold; 50 unique paired placements per condition.'))
    print('Prepared',len(matrix),'groups;',sum(g['n'] for g in matrix),'trials',flush=True)


class BatchSimulation(ProactiveSimulation):
    def __init__(self,config,kind):
        self.cached_depth = None
        self.cached_rgb = None
        self.cached_qpos = None
        self.cached_time = None
        super().__init__(config,kind=kind)
        # Same 480x360 viewport/intrinsics; smaller backing buffer, same pixels.
        self.renderer.close()
        self.model.vis.global_.offwidth=WIDTH;self.model.vis.global_.offheight=HEIGHT
        self.renderer=mujoco.Renderer(self.model,height=HEIGHT,width=WIDTH)
        self.template = dict(qpos=self.data.qpos.copy(),qvel=self.data.qvel.copy(),ctrl=self.data.ctrl.copy(),
            q_command=self.q_command.copy(),obs_command=self.obs_command.copy(),rotation=self.desired_rotation.copy())

    def raw_sensor_view(self,camera):
        self.renderer.disable_depth_rendering();self.renderer.update_scene(self.data,camera=camera,scene_option=self.option)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=False;self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION]=False
        if self.renderer._gl_context:self.renderer._gl_context.make_current()
        rgb=np.empty((HEIGHT,WIDTH,3),np.uint8);raw=np.empty((HEIGHT,WIDTH),np.float32)
        mujoco.mjr_render(self.renderer._rect,self.renderer.scene,self.renderer._mjr_context);mujoco.mjr_readPixels(rgb,raw,self.renderer._rect,self.renderer._mjr_context)
        near=np.float32(self.model.vis.map.znear*self.model.stat.extent);far=np.float32(self.model.vis.map.zfar*self.model.stat.extent)
        cc=np.float32(-.5)*(-(far+near)/(far-near))-np.float32(.5);dd=np.float32(-.5)*(-(np.float32(2)*far*near)/(far-near))
        z=np.flipud((dd/(raw.astype(np.float64)+cc)).astype(np.float32)).copy()
        return np.flipud(rgb).copy(),z

    def render(self,camera='observer',depth=False):
        if camera=='observer':
            if self.cached_time!=self.data.time or self.cached_qpos is None or np.max(np.abs(self.data.qpos-self.cached_qpos))>=1e-7:
                rgb,left=self.raw_sensor_view('observer');_,right=self.raw_sensor_view('observer_right')
                if not hasattr(self,'d405_sensor'):self.d405_sensor=D405DepthProxy(0)
                self.cached_depth=self.d405_sensor.apply(left,right);self.cached_rgb=rgb;self.cached_time=float(self.data.time);self.cached_qpos=self.data.qpos.copy()
            return self.cached_depth if depth else self.cached_rgb
        return super().render(camera,depth)

    def reset_trial(self, spec, profile):
        mujoco.mj_resetData(self.model,self.data)
        self.data.qpos[:]=self.template['qpos'];self.data.qvel[:]=0
        self.data.ctrl[:]=self.template['ctrl']
        q=self.cube_qpos;yaw=spec['yaw']
        self.data.qpos[q:q+7]=[*spec['xy'],.021,np.cos(yaw/2),0,0,np.sin(yaw/2)]
        self.q_command=self.template['q_command'].copy();self.obs_command=self.template['obs_command'].copy()
        self.desired_rotation=self.template['rotation'].copy()
        self.observer_goal=None;self.view_waypoints=[];self.view_events=[]
        self.view_angle=int(self.view_config['azimuth_deg'])
        self.calibration=WorkerCalibration.from_seed(profile,spec['seed'])
        for _ in range(200):mujoco.mj_step(self.model,self.data)
        mujoco.mj_forward(self.model,self.data)
        self.pose_memory=MarkerPoseMemory();self.last_pose=None
        self.start_time=float(self.data.time);self.cached_depth=None;self.cached_time=None;self.cached_qpos=None
        self.pose_detector=TrackedDetector()
        self.d405_sensor=D405DepthProxy(spec["seed"])


def reset_planner(planner):
    planner.last_target=None;planner.last_seen=-1e9;planner.last_check=-1e9;planner.last_move=-1e9
    planner.events=[];planner.trace={}


def run_trial(sim,planner,group,index,out,pilot=False):
    ident=f'{group["shape"]}_{group["view"]}_{group["profile"]}_{group["method"]}_{index:02d}'
    if 'observer_profile' in group:
        ident=f'{group["shape"]}_{group["view"]}_{group["profile"]}_{group["method"]}_{group["observer_profile"]}_{index:02d}'
    folder=out/'trials'/ident;folder.mkdir(parents=True,exist_ok=True)
    path=folder/'summary.json'
    if path.exists():return json.loads(path.read_text())
    spec=sample(index,pilot);started=time.perf_counter();rows=[];states=[];holds=[]
    result=dict(id=ident,**group,index=index,**spec,success=False)
    try:
        sim.reset_trial(spec,group['profile'])
        if planner:reset_planner(planner)
        controller=ActiveController('pose_fixed',45)
        close_error=None;collision=None
        init=metrics(sim,sim.focus)
        for step in range(500):
            mujoco.mj_forward(sim.model,sim.data)
            visual=controller.state not in ('CLOSE','LIFT','HOLD','DONE','FAILED')
            if visual:ob=sim.observe_pose()
            else:
                tool,rotation=sim.grasp_frame()
                ob=dict(time=float(sim.data.time),error=None,confidence=0.,target_confidence=0.,yaw_confidence=0.,
                        tool=tool,tool_yaw=float(np.arctan2(rotation[1,0],rotation[0,0])),view_moving=sim.moving_view)
            command=controller.update(ob,sim)
            if planner:planner.update(sim,ob,controller,command)
            evaluation=sim.evaluate()
            bad=unsafe(sim) or evaluation['unsafe_contacts'] or evaluation['cross_arm_contacts']
            if bad:
                collision=bad;controller.transition('FAILED',ob['time']);command['enabled']=False;command['velocity'][:]=0
            view=metrics(sim,sim.focus)
            # Compact raw telemetry and all robot/object states for independent audit/replay.
            rows.append([ob['time'],STATE_NAMES.index(controller.state),ob['target_confidence'] if visual else np.nan,
                min(1.,max(sim.spots[k].confidence for k in ['green','blue'])) if visual else np.nan,ob['yaw_confidence'],
                np.nan if ob['error'] is None else np.linalg.norm(ob['error']),evaluation['object_height'],
                int(evaluation['bilateral_contact']),int(sim.moving_view),int(command['enabled']),
                view['optical_down_tilt_deg'],view['azimuth_deg'],evaluation['truth_reference_error'],len(planner.events) if planner else 0,int(visual)])
            states.append(sim.data.qpos.copy())
            if controller.state=='HOLD':holds.append(evaluation)
            if controller.state=='CLOSE' and close_error is None:close_error=1000*evaluation['truth_reference_error']
            if controller.state in ('DONE','FAILED'):break
            sim.advance_pose(command)
        else:controller.transition('FAILED',float(sim.data.time))
        success=controller.state=='DONE' and len(holds)>=15 and all(e['object_height']>.085 for e in holds) and sum(e['bilateral_contact'] for e in holds)>=.8*len(holds)
        failure=None if success else ('collision' if collision else 'miss_or_slip' if controller.state=='DONE' else 'visibility_timeout' if controller.events and controller.events[-1]['from']=='RECOVER' else 'motion_timeout')
        a=np.array(rows)
        assert not np.any((a[:,8]>0)&(a[:,9]>0)), 'Worker commanded during observer movement'
        result.update(success=bool(success),failure=failure,final_state=controller.state,
            hold_samples=len(holds),close_position_error_mm=close_error,collision=collision,
            initial_view=init,final_view=metrics(sim,sim.focus),events=controller.events,
            observer_events=planner.events if planner else [],sim_seconds=float(sim.data.time-sim.start_time),
            calibration_rotation=sim.calibration.rotation.tolist(),calibration_translation_m=sim.calibration.translation.tolist())
    except Exception as exc:
        result.update(failure='runtime_error',exception=repr(exc),traceback=traceback.format_exc())
    if rows:np.savez_compressed(folder/'trace.npz',columns=np.array(COLS),trace=np.array(rows),qpos=np.array(states),dt=.05)
    result['wall_seconds']=time.perf_counter()-started
    if hasattr(sim,'experiment_metadata'):
        result.update(sim.experiment_metadata())
    atomic_json(path,result)
    return result


def run_group(task):
    group,out,pilot,limit=task;out=Path(out)
    time.sleep((os.getpid()%8)*.12)
    plan=json.loads((ROOT/'batch50_plan.json').read_text())
    config=next(c for c in plan['views'] if c['id']==group['view'])
    sim=BatchSimulation(config,group['shape'])
    planner=RobotViewPlanner(sim,plan['candidates'][config['id']]) if group['method']=='proactive' else None
    counts=0;failures={};started=time.perf_counter()
    try:
        for index in range(limit):
            r=run_trial(sim,planner,group,index,out,pilot)
            counts+=r['success']
            if not r['success']:failures[r['failure']]=failures.get(r['failure'],0)+1
            atomic_json(out/'progress'/f'{group["shape"]}_{group["view"]}_{group["profile"]}_{group["method"]}.json',dict(**group,completed=index+1,success=counts,failures=failures))
    finally:sim.close()
    return dict(**group,completed=limit,success=counts,failures=failures,wall_seconds=time.perf_counter()-started)


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--pilot',action='store_true')
    p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int,default=50);p.add_argument('--out',default='batch50_results')
    a=p.parse_args()
    if a.prepare:prepare();return
    plan=json.loads((ROOT/'batch50_plan.json').read_text());groups=plan['matrix']
    if a.pilot:groups=[g for g in groups if g['profile']=='t20mm_r5deg' and g['view'] in ['e30','e45']]
    out=ROOT/a.out;out.mkdir(exist_ok=True);(out/'progress').mkdir(exist_ok=True)
    atomic_json(out/'protocol.json',dict(plan=plan,platform=platform.platform(),python=platform.python_version(),mujoco=mujoco.__version__,numpy=np.__version__,opencv=cv2.__version__,workers=a.workers,pilot=a.pilot,limit=a.limit))
    results=[];started=time.perf_counter()
    # Spread shapes/views/policies over workers without letting scheduling alter RNG.
    groups=sorted(groups,key=lambda g:(g['profile'],g['view'],g['method'],g['shape']))
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(run_group,(g,str(out),a.pilot,a.limit)) for g in groups]
        for future in concurrent.futures.as_completed(futures):
            r=future.result();results.append(r);atomic_json(out/'completed_groups.json',results)
            print(json.dumps(r),flush=True)
    atomic_json(out/'completion.json',dict(groups=len(results),trials=sum(r['completed'] for r in results),wall_seconds=time.perf_counter()-started))


if __name__=='__main__':main()
