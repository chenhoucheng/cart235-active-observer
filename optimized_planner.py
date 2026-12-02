"""Local observer planning from visual registration and finite uncertainty scenarios."""
import numpy as np
from proactive_observer import RobotViewPlanner
from calibration import axis_rotation
from simulator import mujoco
from rigid_vision import MARKERS


class RegisteredPlanner(RobotViewPlanner):
    def __init__(self,sim,candidates,stage='full'):
        super().__init__(sim,candidates);self.stage=stage;self.verification=[]
        self.pending=None;self.valid_after_move=0;self.previous_good=None

    def observe_target(self,sim,now):
        v=sim.visual_registration
        if v is not None and now-v['time']<.1:
            self.m.cam_pos[self.camera]=v['mount_translation']
            mujoco.mju_mat2Quat(self.m.cam_quat[self.camera],v['mount_rotation'].ravel())
        ob=sim.last_pose
        if ob is not None and ob['target_planning_world'] is not None and ob['target_confidence']>=.7:
            self.last_target=ob['target_planning_world'].copy();self.last_seen=now

    def nominal_score(self,observer_q,poses,target,margin=True):
        self.d.qpos[self.obs_qpos]=observer_q;ts=[];gs=[]
        for worker_q in poses:
            self.d.qpos[:6]=worker_q;mujoco.mj_forward(self.m,self.d)
            ts.append(self.visible(target,margin=margin))
            tool,r=self.tool()
            seen=sum(self.visible(tool+r@np.asarray(offset),radius=.007)>.5 for offset in MARKERS.values())
            gs.append(min(1.,seen/3.))
        return float(.6*min(ts)+.3*np.mean(ts)+.1*min(gs)),float(min(ts)),float(min(gs))

    def score(self,observer_q,poses,target,margin=True):
        nominal=self.nominal_score(observer_q,poses,target,margin)
        if self.stage=='core':return nominal
        mount_t=self.m.cam_pos[self.camera].copy();mount_q=self.m.cam_quat[self.camera].copy()
        r=np.empty((3,3));mujoco.mju_quat2Mat(r.ravel(),mount_q)
        alternatives=[nominal]
        # These are fixed uncertainty assumptions after RGB-D/FK registration,
        # never the injected error direction/magnitude. Finite sampling is not
        # a proof over the continuous uncertainty set.
        try:
            for axis in range(3):
                for sign in [-1.,1.]:
                    delta=np.zeros(3);delta[axis]=sign*.005
                    rotation_axis=np.eye(3)[(axis+1)%3]
                    self.m.cam_pos[self.camera]=mount_t+delta
                    mujoco.mju_mat2Quat(self.m.cam_quat[self.camera],(axis_rotation(rotation_axis,sign*1.5)@r).ravel())
                    alternatives.append(self.nominal_score(observer_q,poses,target,margin))
        finally:
            self.m.cam_pos[self.camera]=mount_t;self.m.cam_quat[self.camera]=mount_q
        worst=np.min(np.array(alternatives),axis=0)
        return tuple((.75*np.array(nominal)+.25*worst).tolist())

    def update(self,sim,o,controller,command):
        now=o['time'];self.observe_target(sim,now)
        if self.pending is not None and not sim.moving_view:
            good=o['confidence']>=.7 and o['rigid_inliers']>=3
            self.valid_after_move=self.valid_after_move+1 if good else 0
            if self.valid_after_move>=3:
                self.verification.append(dict(time=now,accepted=True,confidence=o['confidence'],rigid_inliers=o['rigid_inliers']))
                self.previous_good=sim.data.qpos[sim.obs_qpos].copy();self.pending=None
            elif now-self.pending['started']>5:
                self.verification.append(dict(time=now,accepted=False,confidence=o['confidence'],rigid_inliers=o['rigid_inliers']))
                self.pending=None
        if controller.state not in ('APPROACH','RECOVER') or not controller.yaw_locked:return False
        if sim.moving_view or now-self.last_check<.25 or now-self.last_move<.7:return False
        if self.last_target is None or now-self.last_seen>1.5:return False
        distance=None if o['error'] is None else np.linalg.norm(o['error'])
        freeze=.025 if self.stage=='full' else .010
        if distance is not None and distance<freeze and o['confidence']>=.7 and o['rigid_inliers']>=3:return False
        self.last_check=now;self.sync_robot(sim)
        worker_q=self.d.qpos[:6].copy();observer_q=self.d.qpos[self.obs_qpos].copy()
        tool,_=self.tool();error=o['error'] if o['error'] is not None else self.last_target-tool
        poses=self.future_worker_poses(error)
        current=self.score(observer_q,poses,self.last_target)
        if current[0]>=.96:return False
        ranked=[]
        for candidate in self.candidates:
            q=np.asarray(candidate['q_rad']);movement=float(np.max(np.abs(q-observer_q)))
            if movement>.9:continue
            quality=self.nominal_score(q,poses,self.last_target)
            ranked.append((quality[0]-.025*movement,movement,candidate))
        ranked.sort(key=lambda a:a[0],reverse=True)
        tested=[]
        for _,movement,candidate in ranked[:4]:
            q=np.asarray(candidate['q_rad']);quality=self.score(q,poses,self.last_target)
            tested.append((quality[0]-.025*movement,quality,movement,candidate))
        tested.sort(key=lambda a:a[0],reverse=True)
        for _,quality,movement,candidate in tested:
            target_gain=(quality[0]-.1*quality[2])-(current[0]-.1*current[2])
            if quality[0]<current[0]+.08 or target_gain<.06:continue
            q=np.asarray(candidate['q_rad'])
            if not self.path_safe(observer_q,q,worker_q):continue
            event=dict(time=now,reason='predicted_occlusion' if o['confidence']>=.7 else 'visibility_recovery',
                target_confidence=o['target_confidence'],current_score=current[0],chosen_score=quality[0],
                predicted_target_visibility=quality[1],candidate=candidate,joint_move_rad=movement,
                visual_target_world_m=self.last_target.tolist(),uncertainty_scenarios=7 if self.stage=='full' else 1)
            self.events.append(event);self.last_move=now;self.pending=dict(started=now);self.valid_after_move=0
            sim.request_joint_view(q);sim.on_view_change();command['enabled']=False;command['velocity'][:]=0.
            return True
        return False
