"""Independent object planning observations; worker servo still requires live RGBD."""
import numpy as np
from optimized_grasp import OptimizedSimulation,ShapeController
from rigid_vision import RegisteredObjectTrack

class RecoverySimulation(OptimizedSimulation):
    def __init__(self,*args,**kwargs):
        self.recovery_hold=False;self.planner_motion_waiting=False;self.worker_hold_active=False
        super().__init__(*args,**kwargs)

    def reset_trial(self,spec,profile):
        super().reset_trial(spec,profile)
        self.planning_track=RegisteredObjectTrack();self.planning_history=[]
        self.recovery_hold=False;self.planner_motion_waiting=False;self.worker_hold_active=False

    def planning_camera(self):
        # The static mount can be propagated through CURRENT encoder FK while
        # the camera moves. No true camera/world pose or object state is read.
        v=self.visual_registration
        if v is not None:
            _,_,pe,re=self.encoder_frames()
            return re@v['mount_rotation'],pe+re@v['mount_translation'],'visual_mount_fk'
        r,t=self.camera_estimate();return r,t,'estimated_mount_fk'

    def observe_pose(self):
        o=super().observe_pose();r,t,source=self.planning_camera();now=o['time']
        conf={k:v.confidence for k,v in self.spots.items()}
        points={k:r@v.point+t for k,v in self.spots.items() if k in ['target','plus','minus'] and v.point is not None and v.confidence>=.7}
        center,confidence,axis,axis_conf=self.planning_track.update(points,conf,now,.060 if self.kind=='cuboid' else .024)
        o.update(planning_target=center,planning_target_confidence=confidence,planning_axis=axis,
            planning_axis_confidence=axis_conf,planning_source=source,
            raw_target_confidence=conf.get('target',0.),object_feature_count=len(points),
            raw_target_pixels=sum(self.spots[k].pixels for k in points))
        # Independent planning evidence NEVER substitutes for a missing servo
        # error. super.observe_pose retains the original live shared-frame gate.
        self.planning_history.append(dict(time=now,target_conf=confidence,raw_target_conf=o['raw_target_confidence'],
            gripper_conf=o['gripper_confidence'],rigid_inliers=o['rigid_inliers'],object_features=len(points),
            source=source,servo_available=o['error'] is not None,recovery_hold=bool(self.recovery_hold)))
        self.last_pose=o;return o

    def hold_worker(self):
        if not self.worker_hold_active:
            # A position reference hold, not a joint teleport. Removes the
            # previous forward setpoint while the observer is recovering.
            self.q_command=self.data.qpos[:6].copy();self.worker_hold_active=True

    def advance_pose(self,command):
        if command['enabled']:self.worker_hold_active=False
        super().advance_pose(command)

    def experiment_metadata(self):
        meta=super().experiment_metadata();meta.update(pipeline='active_recovery_s1_d405_v15',robot='S1',planning_observations=self.planning_history,
            planning_definition='Current object RGBD independent of gripper fit; last visual mount propagated by encoder FK. Planning memory never supplies worker servo error.')
        meta['d405_sensor']=self.d405_sensor.metadata()
        return meta

class RecoveryController(ShapeController):
    def __init__(self,kind):super().__init__(kind);self.last_update_time=None

    def update(self,o,sim):
        now=o['time'];dt=0. if self.last_update_time is None else max(0.,now-self.last_update_time);self.last_update_time=now
        o=dict(o)
        if self.state not in ('CLOSE','LIFT','HOLD','DONE','FAILED'):
            intentional_motion=bool(sim.moving_view or sim.planner_motion_waiting)
            # Keep the original 8s stationary visual-loss budget and the global
            # 25s cap; intentional camera motion is not stationary blind waiting.
            if intentional_motion and self.loss_since is not None:self.loss_since+=dt
            if sim.recovery_hold or intentional_motion:o['view_moving']=True
        command=super().update(o,sim)
        if self.state not in ('CLOSE','LIFT','HOLD','DONE','FAILED') and not command['enabled']:sim.hold_worker()
        return command
