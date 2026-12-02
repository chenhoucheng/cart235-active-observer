"""Measured-image feedback, dense descent prediction and joint grasp/view choice.

Planner inputs: encoders, known robot geometry and RGBD observations only.
The object free joint and injected calibration parameters are never queried.
"""
import numpy as np
from cart_grasp import CartSimulation, CartPlanner
from recovery_grasp import RecoveryController
from rigid_vision import MARKERS
from pose_vision import wrap_axis
from calibration import axis_rotation
from simulator import mujoco
from solver import bounded_velocity


class JointController(RecoveryController):
    def __init__(self, kind):
        super().__init__(kind)
        self.joint_yaw = None

    def update(self, o, sim):
        # A cube's chosen 90-degree equivalent must survive the old nearest-axis
        # remapping. All close, loss, lift, hold and confidence gates are inherited.
        kind = self.kind
        if self.joint_yaw is not None and kind != 'cylinder':
            o = dict(o, yaw=self.joint_yaw)
            if kind == 'cube':
                self.kind = 'cuboid'
        try:
            return super().update(o, sim)
        finally:
            self.kind = kind


class JointSimulation(CartSimulation):
    controller_class = JointController

    def experiment_metadata(self):
        m = super().experiment_metadata()
        m['pipeline'] = 'cart235_s1_d405_v17'
        return m


class JointPlanner(CartPlanner):
    dense_terminal_prediction = True

    def candidate_visible(self, quality):
        return quality[1] >= .55-1e-9 and quality[2] >= .55-1e-9

    def reset_trial(self, sim):
        super().reset_trial(sim)
        self.kind = sim.kind
        self.failed_views = []
        self.feedback = []
        self.joint_choices = []
        self.joint_done = False
        self.joint_probes = 0
        self.last_joint_probe = -1e9
        self.current_time = 0.
        self.dense_predictions = []

    def solve_worker(self, p, r, initial, iterations=45):
        q = np.asarray(initial).copy()
        for _ in range(iterations):
            self.d.qpos[:6] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_camlight(self.m, self.d)
            point, rotation = self.tool()
            ep = p - point
            er = .5 * sum(np.cross(rotation[:, i], r[:, i]) for i in range(3))
            if np.linalg.norm(ep) < .0006 and np.linalg.norm(er) < .008:
                return q
            jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
            mujoco.mj_comPos(self.m, self.d)
            mujoco.mj_jac(self.m, self.d, jp, jr, point, self.link)
            jac = np.vstack((jp[:, :6], .3 * jr[:, :6]))
            dq = bounded_velocity(jac, np.r_[ep, .3 * er],
                                  np.maximum(self.lo-q, -.075),
                                  np.minimum(self.hi-q, .075))
            q += dq
        return None

    def descent_poses(self, initial, goal, rotation=None, full=False):
        """No >3mm gap in the final20mm; actual encoder pose is restored."""
        saved = self.d.qpos.copy()
        self.d.qpos[:6] = initial
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)
        start, current_r = self.tool()
        r = current_r.copy() if rotation is None else rotation
        delta = np.asarray(goal)-start
        length = np.linalg.norm(delta)
        if not full:
            delta *= min(1., .035/max(length, 1e-9))
        distance = np.linalg.norm(delta)
        # Larger steps outside the final20mm,3mm or less near closure.
        steps = max(1, int(np.ceil(distance/(.003 if distance <= .022 else .005))))
        poses = [np.asarray(initial).copy()]
        for a in np.linspace(0, 1, steps+1)[1:]:
            q = self.solve_worker(start+a*delta, r, poses[-1], iterations=22)
            if q is None:
                self.d.qpos[:] = saved
                mujoco.mj_kinematics(self.m, self.d)
                mujoco.mj_camlight(self.m, self.d)
                return None
            poses.append(q)
        self.d.qpos[:] = saved
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)
        return poses

    def future_worker_poses(self, error):
        initial = self.d.qpos[:6].copy()
        start, _ = self.tool()
        poses = self.descent_poses(initial, start+np.asarray(error))
        if poses is None:
            return super().future_worker_poses(error)
        if len(self.dense_predictions) < 300:
            self.dense_predictions.append(dict(time=self.current_time,
                samples=len(poses), horizon_m=min(.035, float(np.linalg.norm(error))),
                final_segment_step_m=.003 if np.linalg.norm(error) <= .022 else .005))
        return poses

    def nominal_score(self, q, poses, target, margin=True):
        self.d.qpos[self.obs_qpos] = q
        ts, gs = [], []
        # Cheap center-ray ranking precedes dense surface/stereo evaluation.
        selected = poses if margin else [poses[i] for i in sorted(set([0, len(poses)//2, len(poses)-1]))]
        for worker in selected:
            self.d.qpos[:6] = worker
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_camlight(self.m, self.d)
            features = [(target, .006)]
            if self.axis is not None:
                features += [(target+s*self.spacing/2*self.axis, .004) for s in [-1, 1]]
            visible = sorted([self.feature_visible(p, radius, margin) for p, radius in features], reverse=True)
            # Match the unchanged current-image gate for each shape.
            required = 1 if self.kind == 'cylinder' else 2
            ts.append(visible[required-1] if len(visible) >= required else 0.)
            point, rotation = self.tool()
            local, quality = [], []
            for offset in MARKERS.values():
                v = self.feature_visible(point+rotation@np.asarray(offset), .007, margin)
                if v >= .6:
                    local.append(offset)
                    quality.append(v)
            g = 0.
            if len(local) >= 3 and np.linalg.svd(np.asarray(local)-np.mean(local, axis=0), compute_uv=False)[1] >= .008:
                g = float(np.mean(sorted(quality, reverse=True)[:3]))
            gs.append(g)
        t, g = float(min(ts)), float(min(gs))
        score = .55*min(t, g)+.225*(t+g)
        return score, t, g

    def local_candidates(self, current):
        candidates = super().local_candidates(current)
        self.d.qpos[self.obs_qpos] = current
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)
        p0 = self.d.cam_xpos[self.camera].copy()
        r0 = self.d.cam_xmat[self.camera].reshape(3,3).copy()
        lo = self.m.jnt_range[[self.m.joint(f'obs_joint{i}').id for i in range(1,7)],0]+.006
        hi = self.m.jnt_range[[self.m.joint(f'obs_joint{i}').id for i in range(1,7)],1]-.006
        # Diagonal image-plane translations can clear the observer's fingers
        # while retaining the nominal30deg optical tilt. Same45mm anchor limit.
        translations = [(x*step,y*step,f'diagonal_{x}_{y}_{step}') for step in [.010,.020,.030] for x in [-1,1] for y in [-1,1]]
        translations += [(d,0.,f'shift_0_{d}') for d in [-.040,-.030,.030,.040]]
        translations += [(0.,d,f'shift_1_{d}') for d in [-.040,-.030,.030,.040]]
        for dx,dy,label in translations:
            goal = p0+dx*r0[:,0]+dy*r0[:,1]
            if np.linalg.norm(goal-self.anchor_p)>.045:
                continue
            q = current.copy()
            for _ in range(30):
                self.d.qpos[self.obs_qpos] = q
                mujoco.mj_kinematics(self.m, self.d)
                mujoco.mj_camlight(self.m, self.d)
                ep = goal-self.d.cam_xpos[self.camera]
                rotation = self.d.cam_xmat[self.camera].reshape(3,3)
                er = .5*sum(np.cross(rotation[:,i],r0[:,i]) for i in range(3))
                if np.linalg.norm(ep)<.0006 and np.linalg.norm(er)<.005:
                    if .008<np.max(np.abs(q-current))<.4:
                        candidates.append(dict(q_rad=q.tolist(),type=label,translation_m=float(np.hypot(dx,dy)),rotation_deg=0.))
                    break
                jp,jr = np.zeros((3,self.m.nv)),np.zeros((3,self.m.nv))
                mujoco.mj_comPos(self.m,self.d)
                mujoco.mj_jac(self.m,self.d,jp,jr,self.d.cam_xpos[self.camera],self.obs_body)
                jac = np.vstack((jp[:,self.obs_dof],.15*jr[:,self.obs_dof]))
                dq = np.linalg.solve(jac.T@jac+2e-5*np.eye(6),jac.T@np.r_[ep,.15*er])
                dq *= min(1.,.08/max(np.max(np.abs(dq)),1e-9))
                q = np.clip(q+dq,lo,hi)
        self.d.qpos[self.obs_qpos] = current
        mujoco.mj_kinematics(self.m,self.d)
        mujoco.mj_camlight(self.m,self.d)
        # Rejected images invalidate a neighborhood, not just the exact IK point.
        return [c for c in candidates if not any(
            self.current_time-f['time'] < 8. and
            np.max(np.abs(np.asarray(c['q_rad'])-f['q'])) < .055
            for f in self.failed_views)]

    def worker_path_safe(self, worker_path, observer):
        start = self.d.qpos[self.cart_safety.robot_qpos].copy()
        start[8:14] = observer
        for worker in worker_path:
            goal = start.copy()
            goal[:6] = worker
            if not self.cart_safety.path(start, goal)['safe']:
                self.last_worker_path_rejection = self.cart_safety.check(goal)
                return False
            start = goal
        return True

    def plan_joint(self, sim, o, controller, command):
        """Choose a legal grasp axis and local observer pose before descent."""
        now = o['time']
        self.observe_target(sim, now)
        if self.last_target is None or self.axis is None or o['error'] is None:
            return False
        if controller.state != 'ALIGN_ABOVE' or controller.yaw_locked:
            return False
        if now-self.last_joint_probe < 1.2 or self.joint_probes >= 3 or len(self.events) >= 6:
            return False
        self.last_joint_probe = now
        self.joint_probes += 1
        self.sync_robot(sim)
        worker = self.d.qpos[:6].copy()
        observer = self.d.qpos[self.obs_qpos].copy()
        target = self.last_target.copy()
        point, _ = self.tool()
        axis_yaw = float(np.arctan2(self.axis[1], self.axis[0]))
        base = o['tool_yaw']+wrap_axis(axis_yaw-o['tool_yaw'])
        if self.kind == 'cube':
            base = o['tool_yaw']+(axis_yaw-o['tool_yaw']+np.pi/4)%(np.pi/2)-np.pi/4
            yaws = [base, base+np.pi/2, base-np.pi/2]
        elif self.kind == 'cylinder':
            yaws = [o['tool_yaw']]
        else:
            # Known shape dimensions, not a true object pose. A long cuboid at
            #30deg still needs66mm opening; a40x30mm capsule fits at every yaw.
            offsets = [0, -10, 10, -20, 20, -25, 25, -30, 30, -32, 32]
            if self.kind == 'capsule':
                offsets += [-45, 45, -60, 60, -90, 90]
            yaws = [base+np.deg2rad(a) for a in offsets]
        view_candidates = [dict(q_rad=observer.tolist(), type='keep_view')]+self.local_candidates(observer)
        alternatives = []
        for yaw in yaws:
            self.d.qpos[:6] = worker
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_camlight(self.m, self.d)
            r = axis_rotation([0, 0, 1], np.degrees(yaw))@np.diag([1., -1., -1.])
            # Evaluate at the same pregrasp height used by the controller.
            prepoint = np.r_[target[:2], target[2]+.09]
            aligned = self.solve_worker(prepoint, r, worker)
            if aligned is None:
                continue
            poses = self.descent_poses(aligned, target, r, full=True)
            if poses is None:
                continue
            for c in view_candidates:
                q = np.asarray(c['q_rad'])
                coarse_poses = [poses[i] for i in sorted(set([0, len(poses)//2, len(poses)-1]))]
                quality = self.nominal_score(q, coarse_poses, target, True)
                if quality[1] < .4 or quality[2] < .6:
                    continue
                movement = float(np.max(np.abs(q-observer)))
                turn = abs(float(wrap_axis(yaw-base)))
                alternatives.append((quality[0]-.04*movement-.025*turn, yaw, q.copy(), poses, aligned, c))
        alternatives.sort(key=lambda a: a[0], reverse=True)
        best = None
        tested = []
        # Retain alternatives from every grasp axis, not six almost-identical
        # views of just one axis.
        shortlist = []
        per_yaw = {}
        for row in alternatives:
            key = round(row[1], 5)
            if per_yaw.get(key, 0) < 2:
                shortlist.append(row)
                per_yaw[key] = per_yaw.get(key, 0)+1
        for _, yaw, q, poses, aligned, c in shortlist:
            quality = self.score(q, poses, target)
            diagnostic = dict(yaw_deg=float(np.degrees(wrap_axis(yaw-base))), quality=list(quality), view_type=c['type'])
            tested.append(diagnostic)
            if not self.candidate_visible(quality):
                diagnostic['rejected'] = 'visibility'
                continue
            self.d.qpos[:6] = worker
            if not self.path_safe(observer, q, worker):
                diagnostic['rejected'] = 'observer_path'
                continue
            # Camera moves with the worker held; then worker rotates/translates.
            if not self.worker_path_safe([worker, aligned]+poses[1:], q):
                diagnostic['rejected'] = 'worker_path'
                diagnostic['detail'] = self.last_worker_path_rejection
                continue
            value = quality[0]-.04*np.max(np.abs(q-observer))-.025*abs(wrap_axis(yaw-base))
            if best is None or value > best[0]:
                best = (value, yaw, q, quality, c)
        self.d.qpos[:6] = worker
        self.d.qpos[self.obs_qpos] = observer
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)
        if best is None:
            self.joint_choices.append(dict(time=now, selected=False, candidates=len(alternatives), reason='no_jointly_visible_safe_pair', tested=tested))
            return False
        _, yaw, q, quality, c = best
        self.joint_done = True
        controller.joint_yaw = float(yaw)
        controller.stable = 0
        self.joint_choices.append(dict(time=now, selected=True, candidates=len(alternatives),
            target_from_rgbd_m=target.tolist(), original_yaw_rad=float(base), chosen_yaw_rad=float(yaw),
            yaw_offset_deg=float(np.degrees(wrap_axis(yaw-base))),
            predicted_target_visibility=quality[1], predicted_gripper_visibility=quality[2],
            observer_q_rad=q.tolist(), observer_type=c['type'], tested=tested))
        if np.max(np.abs(q-observer)) > .008:
            self.events.append(dict(time=now, reason='joint_grasp_view', current_score=None,
                chosen_score=quality[0], predicted_target_visibility=quality[1],
                predicted_gripper_visibility=quality[2], candidate=c,
                joint_move_rad=float(np.max(np.abs(q-observer))), visual_target_world_m=target.tolist(), workspace_prior=False))
            self._hold(sim, command)
            self.queued = dict(q=q.copy(), started=now)
            sim.planner_motion_waiting = True
            return True
        return False

    def update(self, sim, o, controller, command):
        self.current_time = o['time']
        if not self.joint_done and not sim.moving_view and self.pending is None and self.queued is None and o['confidence'] >= .7:
            if self.plan_joint(sim, o, controller, command):
                return True
        before = len(self.verification)
        result = super().update(sim, o, controller, command)
        for verdict in self.verification[before:]:
            measured = dict(verdict, current_target_features=int(o.get('object_feature_count', 0)),
                            current_gripper_inliers=int(o['rigid_inliers']))
            self.feedback.append(measured)
            if not verdict['accepted']:
                self.failed_views.append(dict(time=o['time'], q=sim.data.qpos[sim.obs_qpos].copy()))
        return result

    def metadata(self):
        m = super().metadata()
        m.update(joint_grasp_choices=self.joint_choices, measured_view_feedback=self.feedback,
                 dense_predictions=self.dense_predictions,
                 changes=['hard_target_and_gripper_candidate_gates', 'failed_view_neighborhood_memory',
                          'dense_final_descent_and_no6mm_skip', 'pregrasp_joint_yaw_and_local_view_choice'],
                 planner_inputs='RGBD target/axis, encoders, known robot geometry; no object free-joint or injected calibration truth')
        return m
