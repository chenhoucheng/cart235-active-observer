"""Coordinate relations from robot joints and existing visual outputs only.

T_A_B maps B coordinates into A. C uses optical axes: right, down, forward.
The FK data below copies ONLY robot joint positions, never the object's pose.
"""
import numpy as np

OPTICAL_TO_MUJOCO=np.diag([1.,-1.,-1.,1.])

def transform(rotation=np.eye(3),translation=np.zeros(3)):
    result=np.eye(4);result[:3,:3]=rotation;result[:3,3]=translation
    return result

def inverse(matrix):
    result=np.eye(4);result[:3,:3]=matrix[:3,:3].T
    result[:3,3]=-result[:3,:3]@matrix[:3,3]
    return result

def point(matrix,p):
    return matrix[:3,:3]@np.asarray(p)+matrix[:3,3]

def project(p,width=480,height=360,fovy=48):
    """Optical coordinates to pixels. Never project points behind the camera."""
    if p is None:return None
    p=np.asarray(p)
    if not np.isfinite(p).all() or p[2]<=.001:return None
    focal=.5*height/np.tan(np.deg2rad(fovy)/2)
    return np.array([focal*p[0]/p[2]+(width-1)/2,focal*p[1]/p[2]+(height-1)/2])

def relative_cue(T_B_C,target_C,gripper_C):
    delta=np.asarray(target_C)-np.asarray(gripper_C)
    return delta,T_B_C[:3,:3]@delta

def json_value(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,(np.floating,np.integer)):return value.item()
    if isinstance(value,dict):return {k:json_value(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_value(v) for v in value]
    return value

class JointFrameGeometry:
    def __init__(self,sim):
        from simulator import mujoco
        self.mujoco=mujoco
        self.model=sim.model
        self.fk=mujoco.MjData(sim.model)
        self.robot_qpos=[]
        for j in range(sim.model.njnt):
            name=sim.model.joint(j).name
            if name and (name.startswith('joint') or name.startswith('obs_joint')):
                self.robot_qpos.append(int(sim.model.jnt_qposadr[j]))

    def body(self,name):
        idx=self.model.body(name).id
        return transform(self.fk.xmat[idx].reshape(3,3),self.fk.xpos[idx])

    def frames(self,sim):
        self.fk.qpos[:]=self.model.qpos0
        self.fk.qpos[self.robot_qpos]=sim.data.qpos[self.robot_qpos]
        self.mujoco.mj_kinematics(self.model,self.fk)
        W_Bw=self.body('base_link');W_Bo=self.body('obs_base_link')
        Bo_Eo=inverse(W_Bo)@self.body('obs_link6')
        Bw_Ew=inverse(W_Bw)@self.body('link6')
        mount_rotation=np.empty((3,3))
        self.mujoco.mju_quat2Mat(mount_rotation.ravel(),self.model.cam_quat[sim.camera])
        Eo_C=transform(mount_rotation,self.model.cam_pos[sim.camera])@OPTICAL_TO_MUJOCO
        Ew_G=transform(translation=[0.,0.,.09])
        Bw_Bo=inverse(W_Bw)@W_Bo
        Bw_C=Bw_Bo@Bo_Eo@Eo_C
        Bw_G=Bw_Ew@Ew_G
        return {'W_Bw':W_Bw,'W_Bo':W_Bo,'Bw_Bo':Bw_Bo,'Bo_Eo':Bo_Eo,
                'Eo_C':Eo_C,'Bw_C':Bw_C,'Bw_Ew':Bw_Ew,'Ew_G':Ew_G,'Bw_G':Bw_G}

    def measure(self,sim,observation,state,command=None):
        f=self.frames(sim);C_Bw=inverse(f['Bw_C']);Bw_W=inverse(f['W_Bw'])
        g_fk=f['Bw_G'][:3,3]
        # Reconstruct the exact visual outputs already used by ActiveController.
        # No additional detector pass, simulator object coordinates, or state mutation.
        target_W=None;gripper_W=None
        if observation['target'] is not None:
            target_W=sim.calibration.rotation.T@(observation['target']-sim.calibration.translation)
        if target_W is not None and observation['error'] is not None:
            gripper_W=target_W-sim.calibration.rotation.T@observation['error']
        target_B=None if target_W is None else point(Bw_W,target_W)
        gripper_B=None if gripper_W is None else point(Bw_W,gripper_W)
        target_C=None if target_B is None else point(C_Bw,target_B)
        gripper_C=None if gripper_B is None else point(C_Bw,gripper_B)
        delta_C=error_B=control_B=aim_B=phase_B=None
        if target_C is not None and gripper_C is not None:
            delta_C,error_B=relative_cue(f['Bw_C'],target_C,gripper_C)
            # Current project uses Bw == world. The perturbation belongs ONLY
            # to the worker's camera-to-base estimate, as in the frozen trials.
            control_B=sim.calibration.rotation@error_B
            aim_B=g_fk+control_B
            if state in ['ALIGN_ABOVE','APPROACH']:
                phase_B=aim_B+([0,0,.09] if state=='ALIGN_ABOVE' else np.zeros(3))
        A_B=point(Bw_W,point(self.body('link7'),[0.,-.045,0.]))
        B_B=point(Bw_W,point(self.body('link8'),[0.,.045,0.]))
        hint_fk=(A_B+B_B)/2
        jaw_cloud=[]
        for geom in range(self.model.ngeom):
            name=self.model.body(self.model.geom_bodyid[geom]).name
            if name not in ('link7','link8') or self.model.geom_type[geom]!=int(self.mujoco.mjtGeom.mjGEOM_BOX):continue
            matrix=transform(self.fk.geom_xmat[geom].reshape(3,3),self.fk.geom_xpos[geom])
            for sign in np.ndindex(2,2,2):
                corner=(np.array(sign)*2-1)*self.model.geom_size[geom]
                jaw_cloud.append(point(C_Bw,point(Bw_W,point(matrix,corner))))
        grip_conf=max((sim.spots[k].confidence for k in ['green','blue']
                       if sim.spots[k].point is not None and sim.spots[k].confidence>=.6),default=0.)
        measured={'time':observation['time'],'state':state,'view_deg':observation['view_angle'],
                  'q_observer_rad':sim.data.qpos[sim.obs_qpos].copy(),'q_worker_rad':sim.data.qpos[:6].copy(),
                  'target_conf':observation['target_confidence'],'gripper_conf':grip_conf,
                  'pose_source':observation['pose_source'],'frames':f,
                  'pT_C':target_C,'pG_visual_C':gripper_C,'pG_FK_Bw':g_fk,
                  'pG_visual_Bw':gripper_B,'pT_visual_Bw':target_B,
                  'delta_C':delta_C,'error_Bw_nominal':error_B,'error_Bw_control':control_B,
                  'A_FK_C':point(C_Bw,A_B),'B_FK_C':point(C_Bw,B_B),
                  'hint_FK_C':point(C_Bw,hint_fk),'pG_FK_C':point(C_Bw,g_fk),
                  'landing_hint_C':None if aim_B is None else point(C_Bw,aim_B),
                  'landing_hint_Bw':aim_B,'phase_goal_Bw':phase_B,
                  'jaw_cloud_C':jaw_cloud,
                  'uvT':project(target_C),'uvG':project(gripper_C)}
        if command is not None:
            measured['command_velocity_Bw']=command['velocity'].copy()
            measured['next_step_Bw']=g_fk+command['velocity']*sim.dt
            measured['worker_enabled']=bool(command['enabled'])
        # FK chain must agree with camera pose generated by the physics FK.
        W_C_renderer=transform(sim.data.cam_xmat[sim.camera].reshape(3,3),sim.data.cam_xpos[sim.camera])@OPTICAL_TO_MUJOCO
        measured['camera_chain_error']=float(np.max(np.abs(f['W_Bw']@f['Bw_C']-W_C_renderer)))
        measured['grasp_chain_error_m']=float(np.linalg.norm(point(f['W_Bw'],g_fk)-sim.grasp_frame()[0]))
        if control_B is not None:
            measured['controller_error_consistency_m']=float(np.linalg.norm(control_B-observation['error']))
            measured['gripper_fk_visual_difference_mm']=float(np.linalg.norm(g_fk-gripper_B)*1000)
        return measured
