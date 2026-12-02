"""Reachability and contact probe; base poses and camera mount are unchanged."""
import json
from pathlib import Path
import cv2,numpy as np
from active_sim import ActiveSimulation
from geometry import look_at
from calibration import axis_rotation
from simulator import mujoco
from pose_vision import MarkerPoseMemory

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'near_view_delivery'

def metrics(sim,focus):
    p=sim.data.cam_xpos[sim.camera].copy();R=sim.data.cam_xmat[sim.camera].reshape(3,3)
    delta=p-focus;forward=-R[:,2]
    return dict(camera_xyz_m=p.tolist(),azimuth_deg=float(np.rad2deg(np.arctan2(delta[1],delta[0]))),
                elevation_position_deg=float(np.rad2deg(np.arctan2(delta[2],np.linalg.norm(delta[:2])))),
                optical_down_tilt_deg=float(np.rad2deg(np.arctan2(-forward[2],np.linalg.norm(forward[:2])))),
                focus_distance_m=float(np.linalg.norm(delta)),camera_height_m=float(p[2]))

def unsafe(sim):
    bad=[]
    for contact in sim.data.contact:
        if contact.dist>=-.002:continue
        bodies=[sim.model.body(sim.model.geom_bodyid[g]).name for g in [contact.geom1,contact.geom2]]
        if any(b.startswith('obs_') for b in bodies):
            bad.append(dict(bodies=bodies,penetration_m=float(-contact.dist)))
    return bad

def solve(sim,elevation,distance=.30,azimuth=60):
    focus=sim.focus.copy();phi,theta=np.deg2rad([azimuth,elevation])
    p=focus+distance*np.array([np.cos(theta)*np.cos(phi),np.cos(theta)*np.sin(phi),np.sin(theta)])
    old_q=sim.data.qpos[sim.obs_qpos].copy();saved=sim.data.qpos.copy()
    candidates=[];failures=[]
    for roll in [-60,-75,-90,-45,-105,-30,-120,-15,-135,0,-150,15,-165,30,180,45,60,90,120,150]:
        sim.data.qpos[:]=saved;mujoco.mj_forward(sim.model,sim.data)
        try:q=sim.observer_ik(p,look_at(p,focus)@axis_rotation([0,0,1],roll))
        except RuntimeError as exc:
            failures.append(dict(roll=roll,reason='IK_unreachable',detail=str(exc)));continue
        sim.data.qpos[sim.obs_qpos]=q;mujoco.mj_forward(sim.model,sim.data)
        collisions=unsafe(sim)
        if collisions:
            failures.append(dict(roll=roll,reason='contact',contacts=collisions));continue
        sim.pose_memory=MarkerPoseMemory();ob=sim.observe_pose()
        candidates.append(dict(roll=roll,q_rad=q.tolist(),joint_distance=float(np.linalg.norm(q-old_q)),
                               confidence=float(ob['confidence']),angle_confidence=float(ob['yaw_confidence']),
                               measured=metrics(sim,focus)))
    sim.data.qpos[:]=saved;mujoco.mj_forward(sim.model,sim.data)
    candidates.sort(key=lambda c:c['joint_distance'])
    return dict(elevation_deg=elevation,azimuth_deg=azimuth,distance_to_focus_m=distance,
                desired_camera_xyz_m=p.tolist(),reachable=bool(candidates),candidates=candidates,failed_rolls=failures)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    sim=ActiveSimulation(azimuth=60)
    mujoco.mj_forward(sim.model,sim.data)
    baseline=metrics(sim,sim.focus)
    result={'baseline':baseline,'views':[]}
    for angle in [45,30]:
        view=solve(sim,angle);result['views'].append(view)
        print('probe',angle,'reachable',view['reachable'],'valid rolls',len(view['candidates']),flush=True)
        if view['candidates']:
            sim.data.qpos[sim.obs_qpos]=view['candidates'][0]['q_rad'];mujoco.mj_forward(sim.model,sim.data)
            sim.observe_pose();cv2.imwrite(str(OUT/f'probe_elev_{angle}.png'),cv2.cvtColor(sim.last_rgb,cv2.COLOR_RGB2BGR))
            sim.data.qpos[sim.obs_qpos]=np.array(json.loads((ROOT/'observer_path.json').read_text())['60']);mujoco.mj_forward(sim.model,sim.data)
    (OUT/'reachability_probe.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'baseline':baseline,'summary':[{k:v[k] for k in ['elevation_deg','reachable','desired_camera_xyz_m']} for v in result['views']]},indent=2),flush=True)
    sim.close()
