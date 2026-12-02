"""Anticipatory local camera positioning from RGB-D features and robot FK only.

The planning model never receives object/free-joint state. Its rays include only
known robot visual geometry. Future worker poses are a kinematic prediction,
not a rollout of the simulator's object or contact state.
"""
import json
import copy
from pathlib import Path
import numpy as np
from simulator import mujoco, GRASP_LOCAL, MARKER_OFFSET
from solver import bounded_velocity
from near_view_experiment import NearViewSimulation

ROOT = Path(__file__).resolve().parent


class ProactiveSimulation(NearViewSimulation):
    def __init__(self, *args, **kwargs):
        self.observer_goal = None
        super().__init__(*args, **kwargs)

    @property
    def moving_view(self):
        if self.observer_goal is not None:
            error = np.max(np.abs(self.data.qpos[self.obs_qpos]-self.observer_goal))
            speed = np.max(np.abs(self.data.qvel[self.obs_dof]))
            if error < .008 and speed < .04:
                self.observer_goal = None
            else:
                return True
        return super().moving_view

    def request_joint_view(self, q):
        q = np.asarray(q, float)
        limits = self.model.jnt_range[self.obs_joint_ids]
        if q.shape != (6,) or not np.isfinite(q).all() or np.any(q < limits[:, 0]+.006) or np.any(q > limits[:, 1]-.006):
            raise ValueError('Observer target violates joint limits')
        self.observer_goal = q.copy()

    def advance_pose(self, command):
        if self.observer_goal is not None:
            self.obs_command += np.clip(self.observer_goal-self.obs_command, -.35*self.dt, .35*self.dt)
        super().advance_pose(command)


class RobotViewPlanner:
    def __init__(self, sim, candidates):
        self.m = copy.copy(sim.model)
        self.d = mujoco.MjData(self.m)
        self.robot_qpos = [int(self.m.jnt_qposadr[j]) for j in range(self.m.njnt)
                           if (self.m.joint(j).name or '').startswith(('joint', 'obs_joint'))]
        self.obs_qpos = sim.obs_qpos.copy()
        self.obs_dof = sim.obs_dof.copy()
        self.obs_body = self.m.body('obs_link6').id
        self.link = self.m.body('link6').id
        self.camera = self.m.camera('observer').id
        from measured_mount import intrinsics
        self.K=intrinsics()
        from measured_mount import load_profile
        self.width,self.height=load_profile()['render_resolution']
        self.camera_body_exclude=int(self.m.cam_bodyid[self.camera])
        if hasattr(sim,'configure_planning_camera'):
            sim.configure_planning_camera(self.m,self.camera)
        self.lo, self.hi = sim.lo.copy(), sim.hi.copy()
        self.candidates = candidates
        self.last_target = None
        self.last_seen = -1e9
        self.last_check = -1e9
        self.last_move = -1e9
        self.events = []
        self.trace = {}
        self.ray_groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        for i in range(self.m.ngeom):
            name = self.m.body(int(self.m.geom_bodyid[i])).name or ''
            robot = name.startswith(('link', 'base_link', 'obs_', 'cart_'))
            # Match the renderer: collision-only group 3 is not visible.
            self.m.geom_group[i] = 0 if robot and self.m.geom_group[i] != 3 else 5

    def sync_robot(self, sim):
        self.d.qpos[:] = self.m.qpos0
        self.d.qpos[self.robot_qpos] = sim.data.qpos[self.robot_qpos]
        mujoco.mj_forward(self.m, self.d)

    def tool(self):
        r = self.d.xmat[self.link].reshape(3, 3)
        return self.d.xpos[self.link]+r@GRASP_LOCAL, r

    def observe_target(self, sim, now):
        # Read the detector's current camera-frame measurement, not evaluate().
        spot = sim.spots.get('target')
        if spot is not None and spot.point is not None and spot.confidence >= .7:
            r,t = sim.camera_estimate()
            self.last_target = r@spot.point+t
            self.last_seen = now

    def future_worker_poses(self, error):
        """Preserve measured tool rotation along the remaining descent path."""
        initial = self.d.qpos[:6].copy()
        start, desired_r = self.tool()
        delta = np.asarray(error)
        # Receding horizon: distant unavoidable occlusion must not flatten all
        # candidate scores. Re-evaluate before every next 35 mm of descent.
        delta = delta*min(1., .035/max(np.linalg.norm(delta), 1e-9))
        goal = start+delta
        poses = [initial.copy()]
        for fraction in [.25, .5, .75, 1.]:
            position = start+fraction*(goal-start)
            for _ in range(22):
                point, rotation = self.tool()
                ep = position-point
                er = .5*sum(np.cross(rotation[:, i], desired_r[:, i]) for i in range(3))
                if np.linalg.norm(ep) < .0008 and np.linalg.norm(er) < .01:
                    break
                jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
                mujoco.mj_jac(self.m, self.d, jp, jr, point, self.link)
                jac = np.vstack((jp[:, :6], .3*jr[:, :6]))
                q = self.d.qpos[:6].copy()
                dq = bounded_velocity(jac, np.r_[ep, .3*er], np.maximum(self.lo-q, -.07), np.minimum(self.hi-q, .07))
                self.d.qpos[:6] = q+dq
                mujoco.mj_forward(self.m, self.d)
            poses.append(self.d.qpos[:6].copy())
        self.d.qpos[:6] = initial
        mujoco.mj_forward(self.m, self.d)
        return poses

    def visible(self, point, radius=.006, margin=False):
        camera = self.d.cam_xpos[self.camera]
        r = self.d.cam_xmat[self.camera].reshape(3, 3)
        pc = r.T@(point-camera)
        if pc[2] >= -.025:
            return 0.
        pixel = np.array([self.K[0,0]*pc[0]/(-pc[2])+self.K[0,2], -self.K[1,1]*pc[1]/(-pc[2])+self.K[1,2]])
        if np.any(pixel < [20, 20]) or np.any(pixel > [self.width-21, self.height-21]):
            return 0.
        offsets = [np.zeros(3)]
        if margin:
            offsets += [sign*.004*r[:, axis] for axis in (0, 1) for sign in (-1, 1)]
        clear = []
        for offset in offsets:
            delta = point+offset-camera
            length = np.linalg.norm(delta)
            hit = np.array([-1], dtype=np.int32)
            distance = mujoco.mj_ray(self.m, self.d, camera, delta/length, self.ray_groups, 1, self.camera_body_exclude, hit)
            clear.append(distance < 0 or distance >= length-radius-.0005)
        return float(np.mean(clear))

    def score(self, observer_q, worker_poses, target, margin=False):
        self.d.qpos[self.obs_qpos] = observer_q
        ts, gs = [], []
        for worker_q in worker_poses:
            self.d.qpos[:6] = worker_q
            mujoco.mj_forward(self.m, self.d)
            t = self.visible(target, margin=margin)
            tool, r = self.tool()
            g = max(self.visible(tool+r@offset, radius=.007)
                    for offset in [MARKER_OFFSET, np.array([0., .065, -.015])])
            ts.append(t); gs.append(g)
        return float(.6*min(ts)+.3*np.mean(ts)+.1*min(gs)), float(min(ts)), float(min(gs))

    def path_safe(self, start, goal, worker_q):
        steps = max(4, int(np.max(np.abs(goal-start))/.05)+1)
        for alpha in np.linspace(0, 1, steps):
            self.d.qpos[:6] = worker_q
            self.d.qpos[self.obs_qpos] = start+alpha*(goal-start)
            mujoco.mj_forward(self.m, self.d)
            for contact in self.d.contact:
                if contact.dist >= -.001:
                    continue
                names = [self.m.body(int(self.m.geom_bodyid[g])).name or '' for g in [contact.geom1, contact.geom2]]
                # The planning model's object state is deliberately not copied.
                if any(n.startswith('obs_') for n in names) and all(n == 'world' or n.startswith(('link', 'base_link', 'obs_')) for n in names):
                    return False
        return True

    def update(self, sim, observation, controller, command):
        now = observation['time']
        self.observe_target(sim, now)
        if controller.state not in ('APPROACH', 'RECOVER') or not controller.yaw_locked:
            return False
        # In the final 10 mm, a currently reliable image takes precedence over
        # conservative mesh-ray predictions. Keep live 3 mm worker alignment;
        # do not disturb a good close view with a speculative camera move.
        if observation['error'] is not None and observation['confidence'] >= .7 and np.linalg.norm(observation['error']) < .010:
            return False
        if sim.moving_view or now-self.last_check < .25 or now-self.last_move < .6:
            return False
        if self.last_target is None or now-self.last_seen > 3.:
            return False
        self.last_check = now
        self.sync_robot(sim)
        worker_q = self.d.qpos[:6].copy()
        observer_q = self.d.qpos[self.obs_qpos].copy()
        tool, _ = self.tool()
        error = observation['error']
        if error is None:
            # Used only for observer recovery; never commands blind worker motion.
            error = self.last_target-tool
        poses = self.future_worker_poses(error)
        current = self.score(observer_q, poses, self.last_target, margin=True)
        self.trace = dict(predicted_shared_score=current[0], predicted_target_visibility=current[1],
                          predicted_gripper_visibility=current[2], candidate_count=len(self.candidates))
        if current[0] >= .96:
            return False
        ranked = []
        for candidate in self.candidates:
            q = np.asarray(candidate['q_rad'])
            movement = float(np.max(np.abs(q-observer_q)))
            if movement > .9:
                continue
            quality = self.score(q, poses, self.last_target, margin=True)
            ranked.append((quality[0]-.025*movement, quality, movement, candidate))
        ranked.sort(key=lambda item: item[0], reverse=True)
        for _, quality, movement, candidate in ranked:
            if quality[0] < current[0]+.08:
                break
            # A gripper-only score gain must not trade away target visibility.
            target_gain = (quality[0]-.1*quality[2])-(current[0]-.1*current[2])
            if target_gain < .06:
                continue
            q = np.asarray(candidate['q_rad'])
            if not self.path_safe(observer_q, q, worker_q):
                continue
            event = dict(time=float(now), reason='predicted_occlusion' if observation['confidence'] >= .7 else 'visibility_recovery',
                         target_confidence=float(observation['target_confidence']), current_score=current[0],
                         chosen_score=quality[0], predicted_target_visibility=quality[1],
                         candidate=candidate, joint_move_rad=movement,
                         visual_target_world_m=self.last_target.tolist())
            self.events.append(event)
            self.last_move = now
            sim.request_joint_view(q)
            command['enabled'] = False
            command['velocity'][:] = 0.
            return True
        return False


def camera_ik(sim, position, focus, seed):
    """Five task DOFs, free camera roll, hard observer joint limits."""
    d, m = sim.ikdata, sim.model
    d.qpos[:] = m.qpos0
    d.qpos[:8] = sim.data.qpos[:8]
    lo = m.jnt_range[sim.obs_joint_ids, 0]+.006
    hi = m.jnt_range[sim.obs_joint_ids, 1]-.006
    q = np.clip(seed, lo, hi)
    direction = (focus-position)/np.linalg.norm(focus-position)
    for _ in range(100):
        d.qpos[sim.obs_qpos] = q
        mujoco.mj_forward(m, d)
        p = d.cam_xpos[sim.camera]
        forward = -d.cam_xmat[sim.camera].reshape(3, 3)[:, 2]
        axis = np.cross(forward, direction)
        angle = np.arctan2(np.linalg.norm(axis), np.clip(forward@direction, -1, 1))
        er = axis*angle/max(np.linalg.norm(axis), 1e-12)
        ep = position-p
        if np.linalg.norm(ep) < .0006 and angle < np.deg2rad(.35):
            return q
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jp, jr, p, sim.observer_link)
        jac = np.vstack((jp[:, sim.obs_dof], .2*(np.eye(3)-np.outer(forward, forward))@jr[:, sim.obs_dof]))
        dq = bounded_velocity(jac, np.r_[ep, .2*er], np.maximum(lo-q, -.08), np.minimum(hi-q, .08), damping=2e-5)
        q += dq
        if np.linalg.norm(dq) < 1e-8:
            break
    return None


def build_banks():
    plan = json.loads((ROOT/'near_view_delivery/view_plan.json').read_text())
    result = {}
    for config in plan:
        sim = ProactiveSimulation(config)
        candidates = [dict(q_rad=config['q_rad'], azimuth_deg=config['azimuth_deg'], elevation_deg=config['elevation_deg'], focus_z_m=.09)]
        try:
            seeds = [np.asarray(config['q_rad'])]
            for dz in [0., -.025]:
                focus = sim.focus+np.array([0., 0., dz])
                elevations = list(dict.fromkeys([config['elevation_deg'], max(25., config['elevation_deg']-5), min(50., config['elevation_deg']+5), 40., 45., 50.]))
                for elevation in elevations:
                    de = elevation-config['elevation_deg']
                    for da in [0., -5., 5., -10., 10., -15., 15., -20., 20.]:
                        phi, theta = np.deg2rad([config['azimuth_deg']+da, config['elevation_deg']+de])
                        position = sim.focus+config['distance_m']*np.array([np.cos(theta)*np.cos(phi), np.cos(theta)*np.sin(phi), np.sin(theta)])
                        q = None
                        for seed in seeds[-2:]:
                            q = camera_ik(sim, position, focus, seed)
                            if q is not None:
                                break
                        if q is None or np.max(np.abs(q-np.array(config['q_rad']))) > .9:
                            continue
                        if any(np.linalg.norm(q-np.asarray(c['q_rad'])) < .005 for c in candidates):
                            continue
                        candidates.append(dict(q_rad=q.tolist(), azimuth_deg=config['azimuth_deg']+da,
                                               elevation_deg=config['elevation_deg']+de, focus_z_m=float(focus[2])))
                        seeds.append(q)
            result[config['id']] = candidates
            print('candidate bank', config['id'], len(candidates), flush=True)
        finally:
            sim.close()
    (ROOT/'observer_candidates.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    build_banks()
