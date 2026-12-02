"""Worker pose servo + joint-actuated local observer motion, 50..70 degrees."""
import json
from pathlib import Path
import numpy as np
from dual_simulator import DualSimulation
from simulator import mujoco,MARKER_OFFSET
from geometry import look_at
from calibration import axis_rotation
from solver import bounded_velocity
from pose_vision import PoseDetector,MarkerPoseMemory,wrap_axis

ROOT=Path(__file__).resolve().parent

class ActiveSimulation(DualSimulation):
    def __init__(self,kind='cuboid',azimuth=60,xy=(.28,0),yaw=0,calibration=None,scenario='clear'):
        # Base constructor accepts active_* files, with no compiled cache.
        super().__init__(kind='active_'+kind,azimuth=azimuth,xy=xy,yaw=yaw,calibration=calibration)
        self.kind=kind
        self.pose_detector=PoseDetector()
        self.pose_memory=MarkerPoseMemory()
        self.view_angle=int(azimuth)
        self.view_goal=int(azimuth)
        self.obs_command=self.data.qpos[self.obs_qpos].copy()
        self.view_waypoints=[]
        self.view_events=[]
        self.cache=json.loads((ROOT/'observer_path.json').read_text()) if (ROOT/'observer_path.json').exists() else None
        if self.cache and not (ROOT/'measured_mount_profile.json').exists():
            self.obs_command=np.array(self.cache[str(int(azimuth))])
            self.data.qpos[self.obs_qpos]=self.obs_command
            self.data.qvel[self.obs_dof]=0
            self.data.ctrl[self.obs_actuators]=self.obs_command
            mujoco.mj_forward(self.model,self.data)
            for _ in range(200):mujoco.mj_step(self.model,self.data)
            self.start_time=float(self.data.time)
        self.occluder=self.model.body_mocapid[self.model.body('occluder').id]
        if scenario=='occluded':
            self.data.mocap_pos[self.occluder]=[.28+.18*np.cos(np.pi/3),.18*np.sin(np.pi/3),.20]
            self.data.mocap_quat[self.occluder]=[np.cos(-np.pi/12),0,0,np.sin(-np.pi/12)]
        mujoco.mj_forward(self.model,self.data)
        self.last_pose=None

    @property
    def moving_view(self):
        # Position servos may retain a small static error near wrist limits.
        # Wait for low actual motion, not an unnecessarily tight encoder target.
        return bool(self.view_waypoints) or np.max(np.abs(self.data.qvel[self.obs_dof]))>.08

    def request_view(self,angle):
        angle=int(angle)
        if angle not in (50,60,70):raise ValueError('Only 50/60/70 degree observation views allowed')
        if self.cache is None:raise RuntimeError('Build observer_path.json first')
        if self.moving_view:return
        direction=1 if angle>self.view_angle else -1
        self.view_waypoints=list(range(self.view_angle+direction,angle+direction,direction))
        self.view_goal=angle
        self.view_events.append({'time':float(self.data.time),'from':self.view_angle,'to':angle})

    def camera_estimate(self):
        return self.data.cam_xmat[self.camera].reshape(3,3),self.data.cam_xpos[self.camera]

    def observe_pose(self):
        rgb,depth=self.render(),self.render(depth=True)
        spots=self.pose_detector.detect(rgb,depth)
        rc,tc=self.camera_estimate()
        points={k:rc@v.point+tc for k,v in spots.items() if v.point is not None and v.confidence>=.6}
        tool,rt=self.grasp_frame()
        nominal=.060 if self.kind=='cuboid' else .024
        target,target_conf,axis,yaw_conf,pose_source,pose_age=self.pose_memory.update(
            points,{k:v.confidence for k,v in spots.items()},float(self.data.time),nominal)
        direction=None if axis is None else self.calibration.rotation@axis
        grips=[];grip_conf=0.
        offsets={'green':MARKER_OFFSET,'blue':np.array([0.,.065,-.015])}
        for name,offset in offsets.items():
            if name in points:
                grips.append(points[name]-rt@offset)
                grip_conf=max(grip_conf,spots[name].confidence)
        grip=np.mean(grips,axis=0) if grips else None
        relative=None if target is None or grip is None else self.calibration.transform(target)-self.calibration.transform(grip)
        absolute=None if target is None else self.calibration.transform(target)
        yaw=None if direction is None else float(np.arctan2(direction[1],direction[0]))
        camera=self.data.cam_xpos[self.camera]-self.focus
        result={'time':float(self.data.time),'error':relative,'target':absolute,'yaw':yaw,
                'confidence':min(target_conf,grip_conf),'target_confidence':target_conf,
                'yaw_confidence':yaw_conf,'tool':tool,'tool_yaw':float(np.arctan2(rt[1,0],rt[0,0])),
                'pose_source':pose_source,'pose_memory_age':pose_age,
                'view_angle':float(np.rad2deg(np.arctan2(camera[1],camera[0]))),'view_moving':self.moving_view}
        self.last_rgb,self.spots,self.last_pose=rgb,spots,result
        return result

    def advance_pose(self,command):
        if command['enabled']:
            yaw=command['yaw']
            self.desired_rotation=axis_rotation([0,0,1],np.rad2deg(yaw))@np.diag([1.,-1.,-1.])
            _,rotation=self.grasp_frame()
            jp,jr=self.point_jacobian(self.data)
            omega=3*self.rotation_error(rotation)
            omega*=min(1.,.55/max(np.linalg.norm(omega),1e-9))
            weight=command.get('weight',.3)
            jac=np.vstack((jp,weight*jr))
            task=np.r_[command['velocity'],weight*omega]
            low=np.maximum((self.lo-self.q_command)/self.dt,-.65)
            high=np.minimum((self.hi-self.q_command)/self.dt,.65)
            dq=bounded_velocity(jac,task,low,high)
            self.q_command=np.clip(self.q_command+dq*self.dt,self.lo,self.hi)
            self.q_command=np.clip(self.q_command,self.data.qpos[:6]-.08,self.data.qpos[:6]+.08)
        if self.view_waypoints:
            next_angle=self.view_waypoints[0]
            goal=np.array(self.cache[str(next_angle)])
            self.obs_command+=np.clip(goal-self.obs_command,-.35*self.dt,.35*self.dt)
            if np.max(np.abs(goal-self.obs_command))<1e-5:
                self.view_angle=self.view_waypoints.pop(0)
        if hasattr(self,'guard_joint_commands'):self.guard_joint_commands()
        self.data.ctrl[:6]=self.q_command
        self.data.ctrl[6]=self.gripper_target(command['grip'])
        self.data.ctrl[self.obs_actuators]=self.obs_command
        for _ in range(round(self.dt/self.model.opt.timestep)):mujoco.mj_step(self.model,self.data)

    def evaluate(self):
        result=super().evaluate()
        for c in self.data.contact:
            bodies={self.model.body(self.model.geom_bodyid[g]).name for g in [c.geom1,c.geom2]}
            if c.dist<-.002 and 'occluder' in bodies and any(b.startswith('link') for b in bodies):
                result['unsafe_contacts'].append(sorted(bodies))
        rotation=self.data.xmat[self.cube].reshape(3,3)
        obj_yaw=np.arctan2(rotation[1,0],rotation[0,0])
        _,tool_rotation=self.grasp_frame()
        tool_yaw=np.arctan2(tool_rotation[1,0],tool_rotation[0,0])
        result['truth_yaw_error_deg']=float(abs(np.rad2deg(wrap_axis(obj_yaw-tool_yaw))))
        return result

def build_observer_path():
    sim=ActiveSimulation(azimuth=50)
    path={}
    roll=sim.observer_roll
    for angle in range(50,71):
        phi=np.deg2rad(angle)
        pos=sim.focus+[.35*np.cos(phi),.35*np.sin(phi),.35*np.tan(np.deg2rad(40))]
        for offset in [0,-2,2,-4,4,-6,6,-8,8,-10,10]:
            try:
                rotation=look_at(pos,sim.focus)@axis_rotation([0,0,1],roll+offset)
                q=sim.observer_ik(pos,rotation)
                roll+=offset
                break
            except RuntimeError:
                continue
        else:raise RuntimeError(f'No continuous observer posture at {angle} degrees')
        sim.data.qpos[sim.obs_qpos]=q
        mujoco.mj_forward(sim.model,sim.data)
        path[str(angle)]=q.tolist()
        print('view path',angle,'roll',roll,flush=True)
    jumps=max(np.max(np.abs(np.array(path[str(a+1)])-path[str(a)])) for a in range(50,70))
    if jumps>.15:raise RuntimeError(f'Observer IK branch discontinuity: {jumps}')
    (ROOT/'observer_path.json').write_text(json.dumps(path,indent=2))
    print('Continuous observer path, roll',roll,'max joint step rad',jumps)
    sim.close()

if __name__=='__main__':build_observer_path()
