"""Estimated eye-in-hand mount error; rendering mount stays unchanged.

t_hat_EC=t_nom_EC+dt_E; R_hat_EC=dR_E@R_nom_EC. Errors are constant
within a trial. FK copies only encoder joints, never the object state.
"""
import numpy as np
from batch50 import BatchSimulation,mujoco
from calibration import axis_rotation

OBSERVER_ERRORS={'zero':(0.,0.),'o10mm_r3deg':(10.,3.),'o20mm_r5deg':(20.,5.)}

class ObserverErrorSimulation(BatchSimulation):
    def __init__(self,config,kind,observer_profile='zero'):
        self.observer_profile=observer_profile
        self.error_rotation=np.eye(3);self.error_translation=np.zeros(3)
        super().__init__(config,kind)
        self.nominal_mount_t=self.model.cam_pos[self.camera].copy()
        self.mount_body=int(self.model.cam_bodyid[self.camera])
        self.nominal_mount_q=self.model.cam_quat[self.camera].copy()
        self.nominal_mount_R=np.empty((3,3))
        mujoco.mju_quat2Mat(self.nominal_mount_R.ravel(),self.nominal_mount_q)
        self.robot_qpos=[int(self.model.jnt_qposadr[j]) for j in range(self.model.njnt)
                         if (self.model.joint(j).name or '').startswith(('joint','obs_joint'))]
        self.observer_fk=mujoco.MjData(self.model)
        self.estimated_mount_t=self.nominal_mount_t.copy();self.estimated_mount_R=self.nominal_mount_R.copy()

    def reset_trial(self,spec,profile):
        super().reset_trial(spec,profile)
        millimeters,degrees=OBSERVER_ERRORS[self.observer_profile]
        rng=np.random.default_rng(spec['seed']+90173)
        direction=rng.normal(size=3);direction/=np.linalg.norm(direction)
        self.error_translation=direction*millimeters/1000.
        self.error_rotation=axis_rotation(rng.normal(size=3),degrees)
        self.estimated_mount_t=self.nominal_mount_t+self.error_translation
        self.estimated_mount_R=self.error_rotation@self.nominal_mount_R
        self.initial_estimate=self.estimate_diagnostics()

    def camera_estimate(self):
        if self.observer_profile=='zero':return super().camera_estimate()
        d=self.observer_fk;d.qpos[:]=self.model.qpos0
        d.qpos[self.robot_qpos]=self.data.qpos[self.robot_qpos]
        mujoco.mj_kinematics(self.model,d)
        rotation=d.xmat[self.mount_body].reshape(3,3)
        return rotation@self.estimated_mount_R,d.xpos[self.mount_body]+rotation@self.estimated_mount_t

    def configure_planning_camera(self,model,camera):
        if self.observer_profile=='zero':return
        model.cam_pos[camera]=self.estimated_mount_t
        mujoco.mju_mat2Quat(model.cam_quat[camera],self.estimated_mount_R.ravel())

    def estimate_diagnostics(self):
        r,t=self.camera_estimate();true_r=self.data.cam_xmat[self.camera].reshape(3,3);true_t=self.data.cam_xpos[self.camera]
        angle=np.degrees(np.arccos(np.clip((np.trace(r@true_r.T)-1)/2,-1,1)))
        return dict(estimated_position_world_m=t.tolist(),true_position_world_m=true_t.tolist(),
                    position_error_mm=float(np.linalg.norm(t-true_t)*1000),rotation_error_deg=float(angle))

    def experiment_metadata(self):
        assert np.array_equal(self.model.cam_pos[self.camera],self.nominal_mount_t)
        assert np.array_equal(self.model.cam_quat[self.camera],self.nominal_mount_q)
        return dict(observer_profile=self.observer_profile,observer_error_rotation_E=self.error_rotation.tolist(),
            observer_error_translation_E_m=self.error_translation.tolist(),true_mount_translation_E_m=self.nominal_mount_t.tolist(),
            true_mount_quaternion_E=self.nominal_mount_q.tolist(),estimated_mount_translation_E_m=self.estimated_mount_t.tolist(),
            estimated_mount_rotation_E=self.estimated_mount_R.tolist(),observer_camera_estimate_initial=self.initial_estimate,
            observer_camera_estimate_final=self.estimate_diagnostics())
