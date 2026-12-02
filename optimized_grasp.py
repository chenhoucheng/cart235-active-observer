"""Camera-relative physical grasp-center servo; no object truth input."""
import numpy as np
from observer_error import ObserverErrorSimulation
from batch50 import mujoco
from simulator import GRASP_LOCAL
from active_controller import ActiveController
from pose_vision import wrap_axis
from rigid_vision import RigidDetector,gripper_pose,RegisteredObjectTrack


class OptimizedSimulation(ObserverErrorSimulation):
    def __init__(self,*args,stage='full',**kwargs):
        self.stage=stage;self.visual_registration=None
        super().__init__(*args,**kwargs)
        self.control_fk=mujoco.MjData(self.model)
        self.registration_samples=[];self.view_changes=0

    def reset_trial(self,spec,profile):
        super().reset_trial(spec,profile)
        self.pose_detector=RigidDetector();self.object_track=RegisteredObjectTrack()
        self.visual_registration=None;self.registration_samples=[];self.view_changes=0
        self.last_gripper_fit=None;self.control_state='ALIGN_ABOVE'

    def encoder_frames(self):
        d=self.control_fk;d.qpos[:]=self.model.qpos0;d.qpos[self.robot_qpos]=self.data.qpos[self.robot_qpos]
        mujoco.mj_kinematics(self.model,d)
        r=d.xmat[self.link].reshape(3,3).copy();p=d.xpos[self.link]+r@GRASP_LOCAL
        re=d.xmat[self.mount_body].reshape(3,3).copy();pe=d.xpos[self.mount_body].copy()
        return p,r,pe,re

    def on_view_change(self):
        self.view_changes+=1;self.object_track.change_view()

    def observe_pose(self):
        rgb,depth=self.render(),self.render(depth=True);spots=self.pose_detector.detect(rgb,depth)
        fit=gripper_pose(spots);self.last_gripper_fit=fit
        tool,rt,pe,re=self.encoder_frames();now=float(self.data.time)
        target=axis=None;tc=yawc=gc=0.;relative=None;grip=None;target_c=None
        if fit is not None:
            gc=fit['confidence'];grip=fit['position'];r_cg=fit['rotation']
            # Visual registration uses RGB-D gripper geometry + encoder-only FK.
            # It never reads the true physical camera pose or the object free joint.
            r_wc=rt@r_cg.T;t_wc=tool-r_wc@grip
            mount_r=re.T@r_wc;mount_t=re.T@(t_wc-pe)
            self.visual_registration=dict(rotation=r_wc,position=t_wc,mount_rotation=mount_r,mount_translation=mount_t,
                time=now,rms_m=fit['rms_m'],inliers=len(fit['inliers']))
            points={k:r_wc@v.point+t_wc for k,v in spots.items() if k in ['target','plus','minus'] and v.point is not None and v.confidence>=.7}
            target,tc,axis,yawc=self.object_track.update(points,{k:v.confidence for k,v in spots.items()},now,.060 if self.kind=='cuboid' else .024)
            if target is not None:
                target_c=r_wc.T@(target-t_wc)
                # Differencing happens in ONE camera frame before rotation.
                relative=self.calibration.rotation@self.camera_estimate()[0]@(target_c-grip)
            if len(self.registration_samples)<500:
                self.registration_samples.append(dict(time=now,rms_mm=fit['rms_m']*1000,inliers=len(fit['inliers'])))
        yaw=None if axis is None else float(np.arctan2(axis[1],axis[0]))
        tool_yaw=float(np.arctan2(rt[1,0],rt[0,0]))
        if self.kind=='cylinder':yaw=tool_yaw;yawc=1.
        result=dict(time=now,error=relative,target=target,yaw=yaw,confidence=min(tc,gc),target_confidence=tc,
            gripper_confidence=gc,yaw_confidence=yawc,tool=tool,tool_yaw=tool_yaw,
            pose_source='registered_camera_current',pose_memory_age=0.,view_angle=float(self.view_angle),view_moving=self.moving_view,
            target_camera=target_c,gripper_camera=grip,target_planning_world=target,
            rigid_inliers=0 if fit is None else len(fit['inliers']),rigid_rms_m=None if fit is None else fit['rms_m'])
        self.last_rgb=rgb;self.spots=spots;self.last_pose=result
        return result

    def experiment_metadata(self):
        # Post-trial refresh only: diagnostics use the same encoder time.
        mujoco.mj_forward(self.model,self.data)
        meta=super().experiment_metadata()
        from measured_mount import load_profile
        meta.update(pipeline='measured_mount_self_occlusion_v11_active10_closed50',stage=self.stage,registration_samples=self.registration_samples,
                    observer_opening_mm=self.observer_opening_mm,measured_mount=load_profile(),
                    view_changes=self.view_changes,marker_geometry='six rigid colored spheres, same layout for both policies',
                    registration_definition='RGB-D rigid gripper pose plus encoder-only worker and observer FK; no true camera/object pose')
        if self.visual_registration is not None:
            v=self.visual_registration
            meta['last_visual_mount_estimate']=dict(rotation=v['mount_rotation'].tolist(),translation_m=v['mount_translation'].tolist(),
                rms_mm=v['rms_m']*1000,inliers=v['inliers'],time=v['time'])
        return meta


class ShapeController(ActiveController):
    def __init__(self,kind):
        super().__init__('pose_fixed',45);self.kind=kind;self.started=False

    def update(self,o,sim):
        sim.control_state=self.state;o=dict(o)
        if not self.started:self.yaw=o['tool_yaw'];self.started=True
        if self.kind=='cylinder':o['yaw']=self.yaw;o['yaw_confidence']=1.
        elif self.kind=='cube' and o.get('yaw') is not None:
            delta=(o['yaw']-o['tool_yaw']+np.pi/4)%(np.pi/2)-np.pi/4
            o['yaw']=o['tool_yaw']+delta
        return super().update(o,sim)
