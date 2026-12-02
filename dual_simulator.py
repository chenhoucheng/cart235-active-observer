"""Two SDK-URDF S1 models. Observer calibration is exact; only worker estimates vary."""
from simulator import Simulation, mujoco, K, MARKER_OFFSET, GRASP_LOCAL
from controller import Observation
from geometry import look_at
from calibration import WorkerCalibration, axis_rotation
from vision import RGBDDetector
from pathlib import Path
import json
CART=json.loads((Path(__file__).resolve().parent/'cart_config.json').read_text())
import numpy as np

ROOT = Path(__file__).resolve().parent


class DualSimulation(Simulation):
    def __init__(self, kind='cube', azimuth=60., elevation=40., xy=tuple(CART['target_center_xy_m']), yaw=0.,
                 calibration=None, method='relative'):
        binary = ROOT / f'models/unused_cache_{kind}.mjb'
        self.model = m = (mujoco.MjModel.from_binary_path(str(binary)) if binary.exists()
                          else mujoco.MjModel.from_xml_path(str(ROOT / f'models/{kind}.xml' if kind.startswith('active_') else ROOT / f'models/dual_{kind}.xml')))
        self.data = d = mujoco.MjData(m)
        self.ikdata = mujoco.MjData(m)
        self.dt = .05
        self.link, self.cube = m.body('link6').id, m.body('cuboid').id
        self.cube_qpos = m.jnt_qposadr[m.joint('cube_free').id]
        self.camera = m.camera('observer').id
        self.lo, self.hi = m.jnt_range[:6, 0]+.006, m.jnt_range[:6, 1]-.006
        self.desired_rotation = K.rpy_to_R([179.9, 0., 179.9])
        self.focus = np.array(CART['focus_xyz_m'])
        self.azimuth, self.elevation = float(azimuth), float(elevation)
        self.calibration = calibration or WorkerCalibration.from_seed('zero', 0)
        self.method = method
        self.observer_link = m.body('obs_link6').id
        self.obs_joint_ids = np.array([m.joint(f'obs_joint{i}').id for i in range(1, 7)])
        self.obs_qpos = m.jnt_qposadr[self.obs_joint_ids]
        self.obs_dof = m.jnt_dofadr[self.obs_joint_ids]
        self.obs_actuators = np.array([m.actuator(f'obs_joint{i}').id for i in range(1, 7)])
        d.qpos[self.cube_qpos:self.cube_qpos+7] = [*xy, .021, np.cos(yaw/2), 0., 0., np.sin(yaw/2)]
        q = self.inverse_kinematics(np.array(CART['worker_start_xyz_m']))
        d.qpos[:6], d.qpos[6:8] = q, [self.gripper_target(70), -self.gripper_target(70)]
        d.ctrl[:6], d.ctrl[6] = q, self.gripper_target(70)
        obs_finger_qpos = m.jnt_qposadr[m.joint('obs_joint7').id]
        d.qpos[obs_finger_qpos:obs_finger_qpos+2] = [self.gripper_target(70), -self.gripper_target(70)]
        d.ctrl[m.actuator('obs_gripper').id] = self.gripper_target(70)
        mujoco.mj_forward(m, d)
        phi, theta = np.deg2rad(azimuth), np.deg2rad(elevation)
        desired_camera = self.focus + [.35*np.cos(phi), .35*np.sin(phi), .35*np.tan(theta)]
        desired_camera_rotation = look_at(desired_camera, self.focus)
        import json
        measured_plan=ROOT/'calibrated_view_plan.json'
        measured_q=None
        if measured_plan.exists():
            measured_q=json.loads(measured_plan.read_text())['views'][0]['q_rad']
        errors = []
        for roll in ([-60.] if measured_q is not None else [-60., -45., -30., -75., 0., 90., -90., 180.]):
            try:
                obs_q = np.array(measured_q) if measured_q is not None else self.observer_ik(desired_camera, desired_camera_rotation @ axis_rotation([0,0,1], roll))
                self.observer_roll = roll
                break
            except RuntimeError as error:
                errors.append(str(error))
        else:
            raise RuntimeError('; '.join(errors))
        d.qpos[self.obs_qpos] = obs_q
        d.ctrl[self.obs_actuators] = obs_q
        self.q_command = q.copy()
        mujoco.mj_forward(m, d)
        for _ in range(200):
            mujoco.mj_step(m, d)
        self.start_time = float(d.time)
        self.observer_position_error_mm = float(np.linalg.norm(d.cam_xpos[self.camera]-desired_camera)*1000)
        self.renderer = mujoco.Renderer(m, height=360, width=480)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[3] = 0
        self.option.sitegroup[:] = 0
        self.detector = RGBDDetector()
        self.viewer = None
        self.last_detections = None

    def observer_ik(self, position, camera_rotation):
        m=self.model;rotation=np.empty((3,3));mujoco.mju_quat2Mat(rotation.ravel(),m.cam_quat[self.camera])
        body=int(m.cam_bodyid[self.camera]);desired=camera_rotation@rotation.T
        lo,hi=m.jnt_range[self.obs_joint_ids,0]+.006,m.jnt_range[self.obs_joint_ids,1]-.006
        return K.solve_pose(m,self.ikdata,body,self.obs_qpos,self.obs_dof,lo,hi,np.asarray(position),desired,m.cam_pos[self.camera],seeds=[self.data.qpos[self.obs_qpos].copy()],attempts=80)

    def observe(self):
        rgb, depth = self.render(), self.render(depth=True)
        target, marker = self.detector.detect(rgb, depth)
        confidence = min(target.confidence, marker.confidence)
        error = None
        self.raw_relative_error = None
        if target.point is not None and marker.point is not None:
            grip_encoder, tool_rotation = self.grasp_frame()
            rotation = self.data.cam_xmat[self.camera].reshape(3, 3)
            translation = self.data.cam_xpos[self.camera]
            target_observed = rotation @ target.point + translation
            gripper_observed = rotation @ marker.point + translation - tool_rotation @ MARKER_OFFSET
            self.raw_relative_error = target_observed-gripper_observed
            error = self.calibration.servo_error(target_observed, gripper_observed, grip_encoder, self.method)
        self.last_rgb, self.last_depth = rgb, depth
        self.last_detections = target, marker
        return Observation(float(self.data.time), error, confidence)

    def evaluate(self):
        result = super().evaluate()
        cross = []
        for contact in self.data.contact:
            bodies = [self.model.body(self.model.geom_bodyid[g]).name for g in [contact.geom1, contact.geom2]]
            is_obs = [b.startswith('obs_') for b in bodies]
            is_worker = [b.startswith('link') or b == 'base_link' for b in bodies]
            if contact.dist < -.002 and ((is_obs[0] and is_worker[1]) or (is_obs[1] and is_worker[0])):
                cross.append(bodies)
        result['cross_arm_contacts'] = cross
        return result
