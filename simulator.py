"""S1 dynamics and RGB-D renderer. Contains no real robot/CAN interfaces."""
import os
desktop = bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
os.environ.setdefault('MUJOCO_GL', 'glfw' if desktop else 'osmesa')
if os.environ.get('WAYLAND_DISPLAY'):
    os.environ.setdefault('GLFW_PLATFORM', 'wayland')
os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE', '1')
from pathlib import Path
import mujoco
import numpy as np
import s1_kinematics as K
from geometry import look_at, relative_error
from vision import RGBDDetector
from controller import Observation
from solver import bounded_velocity

ROOT = Path(__file__).resolve().parent
MARKER_OFFSET = np.array([-.05, -.035, -.015])
GRASP_LOCAL = np.array([0., 0., .09])


class Simulation:
    def __init__(self, xy=(.28, 0.), viewer=False):
        self.model = m = mujoco.MjModel.from_xml_path(str(ROOT / 'models/scene.xml'))
        self.data = d = mujoco.MjData(m)
        self.ikdata = mujoco.MjData(m)
        self.dt = .05
        self.link = m.body('link6').id
        self.cube = m.body('cuboid').id
        self.cube_qpos = m.jnt_qposadr[m.joint('cube_free').id]
        self.camera = m.camera('observer').id
        self.occluder = m.body_mocapid[m.body('occluder').id]
        self.lo, self.hi = m.jnt_range[:6, 0] + .006, m.jnt_range[:6, 1] - .006
        self.desired_rotation = K.rpy_to_R([179.9, 0., 179.9])
        self.focus = np.array([.28, 0., .09])
        self.azimuth = -20.
        self.set_camera(self.azimuth)
        d.qpos[self.cube_qpos:self.cube_qpos+7] = [*xy, .021, 1., 0., 0., 0.]
        q = self.inverse_kinematics(np.array([.28, -.055, .15]))
        d.qpos[:6] = q
        d.qpos[6:8] = [.035, -.035]
        d.ctrl[:6] = q
        d.ctrl[6] = .035
        mujoco.mj_forward(m, d)
        self.q_command = q.copy()
        self.renderer = mujoco.Renderer(m, height=360, width=480)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[3] = 0
        self.option.sitegroup[:] = 0
        self.detector = RGBDDetector()
        self.last_rgb = None
        self.last_detections = None
        self.viewer = None
        if viewer:
            import mujoco.viewer as mj_viewer
            self.viewer = mj_viewer.launch_passive(m, d)
        for _ in range(200):
            mujoco.mj_step(m, d)
        self.start_time = float(d.time)

    def grasp_frame(self, data=None):
        data = self.data if data is None else data
        rotation = data.xmat[self.link].reshape(3, 3).copy()
        return data.xpos[self.link] + rotation @ GRASP_LOCAL, rotation

    def point_jacobian(self, data):
        point, _ = self.grasp_frame(data)
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jac(self.model, data, jp, jr, point, self.link)
        return jp[:, :6], jr[:, :6]

    def rotation_error(self, rotation):
        return .5 * sum((np.cross(rotation[:, i], self.desired_rotation[:, i]) for i in range(3)))

    @staticmethod
    def gripper_target(opening_mm):
        # S1 URDF has0..50mm travel per finger and approx0.5mm closed clearance.
        return float(np.clip((float(opening_mm)/1000.-.0005)/2.,0.,.05))

    def inverse_kinematics(self, point):
        seeds=[self.data.qpos[:6].copy()]
        path=ROOT/'calibrated_view_plan.json'
        if path.exists():
            import json
            plan=json.loads(path.read_text())
            if 'worker_initial_q_rad' in plan:seeds.insert(0,np.asarray(plan['worker_initial_q_rad']))
        return K.solve_pose(self.model,self.ikdata,self.link,np.arange(6),np.arange(6),self.lo,self.hi,np.asarray(point),self.desired_rotation,GRASP_LOCAL,seeds,attempts=40)

    def set_camera(self, azimuth):
        self.azimuth = float(azimuth)
        phi = np.deg2rad(azimuth)
        pos = self.focus + [.43 * np.cos(phi), .43 * np.sin(phi), .26]
        rotation = look_at(pos, self.focus)
        self.model.cam_pos[self.camera] = pos
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, rotation.ravel())
        self.model.cam_quat[self.camera] = quat
        mujoco.mj_forward(self.model, self.data)

    def render(self, camera='observer', depth=False):
        if depth:
            self.renderer.enable_depth_rendering()
        else:
            self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera=camera, scene_option=self.option)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        return self.renderer.render().copy()

    def observe(self):
        rgb, depth = self.render(), self.render(depth=True)
        target, marker = self.detector.detect(rgb, depth)
        confidence = min(target.confidence, marker.confidence)
        error = None
        if target.point is not None and marker.point is not None:
            _, tool_rotation = self.grasp_frame()
            rotation = self.data.cam_xmat[self.camera].reshape(3, 3)
            error = relative_error(target.point, marker.point, rotation, tool_rotation, MARKER_OFFSET)
        self.last_rgb, self.last_depth = rgb, depth
        self.last_detections = (target, marker)
        return Observation(float(self.data.time), error, confidence)

    def quality(self):
        a, b = self.last_detections
        if a.point is None or b.point is None:
            return 0.
        return .8 * min(a.confidence, b.confidence) + .2 * min(1., min(a.pixels, b.pixels) / 80.)

    def inject_occluder(self):
        # Scenario generation may use simulator truth; the policy cannot access it.
        target = self.data.xpos[self.cube] + [0., 0., .03]
        cam = self.data.cam_xpos[self.camera]
        self.data.mocap_pos[self.occluder] = target + .46 * (cam - target)
        forward = cam - target
        forward[2] = 0.
        forward /= np.linalg.norm(forward)
        x = np.cross(forward, [0., 0., 1.])
        rotation = np.column_stack((x, forward, [0., 0., 1.]))
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, rotation.ravel())
        self.data.mocap_quat[self.occluder] = quat
        mujoco.mj_forward(self.model, self.data)

    def advance(self, command):
        if np.linalg.norm(command.velocity) > 0:
            _, rotation = self.grasp_frame()
            jp, jr = self.point_jacobian(self.data)
            weight = command.orientation_weight
            jac = np.vstack((jp, weight * jr))
            task = np.r_[command.velocity, weight * 3. * self.rotation_error(rotation)]
            lower = np.maximum((self.lo-self.q_command)/self.dt, -.65)
            upper = np.minimum((self.hi-self.q_command)/self.dt, .65)
            dq = bounded_velocity(jac, task, lower, upper)
            self.q_command = np.clip(self.q_command + dq * self.dt, self.lo, self.hi)
            self.q_command = np.clip(self.q_command, self.data.qpos[:6] - .08, self.data.qpos[:6] + .08)
        self.data.ctrl[:6] = self.q_command
        self.data.ctrl[6] = self.gripper_target(command.grip_mm)
        for _ in range(round(self.dt / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
        if self.viewer:
            self.viewer.sync()

    def evaluate(self):
        # Evaluator-only truth, never passed to the visual controller.
        contacts = set()
        unsafe = []
        for contact in self.data.contact:
            bodies = {self.model.body(self.model.geom_bodyid[g]).name for g in [contact.geom1, contact.geom2]}
            geoms = {self.model.geom(g).name for g in [contact.geom1, contact.geom2]}
            if 'cuboid' in bodies:
                contacts.update(bodies & {'link7', 'link8'})
            if 'table' in geoms and contact.dist < -.002 and any(b.startswith('link') and b not in ['link7','link8'] for b in bodies):
                unsafe.append(sorted(bodies))
        return {'object_height': float(self.data.xpos[self.cube, 2]),
                'bilateral_contact': contacts == {'link7', 'link8'}, 'unsafe_contacts': unsafe,
                'truth_reference_error': float(np.linalg.norm(self.data.geom_xpos[self.model.geom('target_marker').id] - self.grasp_frame()[0]))}

    def close(self):
        self.renderer.close()
        if self.viewer:
            self.viewer.close()
