"""Image-triggered, balanced visibility planning with bounded local view search."""
import numpy as np
from optimized_planner import RegisteredPlanner
from rigid_vision import MARKERS
from calibration import axis_rotation
from simulator import mujoco

class RecoveryPlanner(RegisteredPlanner):
    def __init__(self,sim,candidates):
        super().__init__(sim,candidates,'full');self.reset_trial(sim)

    def reset_trial(self,sim):
        self.pending=None;self.queued=None;self.valid_after_move=0;self.previous_good=None
        self.bad_frames=0;self.good_frames=0;self.tried=[];self.last_probe=-1e9
        self.decisions=[];self.events=[];self.verification=[];self.last_check=-1e9;self.last_move=-1e9
        self.last_target=None;self.last_seen=-1e9;self.axis=None;self.spacing=.060 if sim.kind=='cuboid' else .024
        self.pixel_peak=0;self.anchor_q=sim.data.qpos[sim.obs_qpos].copy();self.anchor_p=None;self.anchor_r=None
        sim.recovery_hold=False;sim.planner_motion_waiting=False

    def observe_target(self,sim,now):
        v=sim.visual_registration
        if v is not None:
            self.m.cam_pos[self.camera]=v['mount_translation']
            mujoco.mju_mat2Quat(self.m.cam_quat[self.camera],v['mount_rotation'].ravel())
        o=sim.last_pose
        if o.get('planning_target') is not None and o['planning_target_confidence']>=.7:
            self.last_target=o['planning_target'].copy();self.last_seen=now
        self.axis=None if o.get('planning_axis') is None else o['planning_axis'].copy()

    def feature_visible(self,point,radius,detailed):
        from d405_sensor import BASELINE,SPEC
        left=self.d.cam_xpos[self.camera];r=self.d.cam_xmat[self.camera].reshape(3,3);right=left+BASELINE*r[:,0]
        minimum,maximum=SPEC['simulation']['depth_working_range_m']
        offsets=[(0.,0.)] if not detailed else [(0.,0.),(.65,0.),(-.65,0.),(0.,.65),(0.,-.65)]
        clear=[]
        for x,y in offsets:
            surface=point+radius*(x*r[:,0]+y*r[:,1]+np.sqrt(max(0.,1-x*x-y*y))*r[:,2]);visible=True
            for camera in [left,right]:
                pc=r.T@(surface-camera)
                if not minimum<=-pc[2]<=maximum:visible=False;break
                uv=np.array([self.K[0,0]*pc[0]/-pc[2]+self.K[0,2],-self.K[1,1]*pc[1]/-pc[2]+self.K[1,2]])
                if np.any(uv<[18,18]) or np.any(uv>[self.width-19,self.height-19]):visible=False;break
                delta=surface-camera;length=np.linalg.norm(delta);hit=np.array([-1],np.int32)
                dist=mujoco.mj_ray(self.m,self.d,camera,delta/max(length,1e-9),self.ray_groups,1,self.camera_body_exclude,hit)
                if dist>=0 and dist<length-.0008:visible=False;break
            clear.append(visible)
        return float(np.mean(clear))

    def nominal_score(self,q,poses,target,margin=True):
        self.d.qpos[self.obs_qpos]=q;ts=[];gs=[]
        selected=[poses[i] for i in sorted(set([0,len(poses)//2,len(poses)-1]))]
        for worker in selected:
            self.d.qpos[:6]=worker;mujoco.mj_forward(self.m,self.d)
            object_features=[(target,.006)]
            if self.axis is not None:object_features += [(target+sign*self.spacing/2*self.axis,.004) for sign in [-1,1]]
            visibility=sorted([self.feature_visible(p,r,margin) for p,r in object_features],reverse=True)
            ts.append(.8*visibility[0]+.2*(visibility[1] if len(visibility)>1 else visibility[0]))
            tool,rotation=self.tool();seen=[];fractions=[]
            for name,offset in MARKERS.items():
                visible=self.feature_visible(tool+rotation@np.asarray(offset),.007,margin)
                if visible>=.55:seen.append(np.asarray(offset));fractions.append(visible)
            if len(seen)<3:quality=0.
            else:
                spread=np.linalg.svd(np.asarray(seen)-np.mean(seen,0),compute_uv=False)[1]
                quality=0. if spread<.008 else min(1.,len(seen)/4.)*float(np.mean(sorted(fractions,reverse=True)[:3]))
            gs.append(quality)
        target_quality=float(min(ts));grip_quality=float(min(gs))
        score=.55*min(target_quality,grip_quality)+.225*(target_quality+grip_quality)
        return float(score),target_quality,grip_quality

    def local_candidates(self,current):
        self.d.qpos[self.obs_qpos]=current;mujoco.mj_forward(self.m,self.d)
        p0=self.d.cam_xpos[self.camera].copy();r0=self.d.cam_xmat[self.camera].reshape(3,3).copy()
        if self.anchor_p is None:self.anchor_p=p0.copy();self.anchor_r=r0.copy()
        lo=self.m.jnt_range[[self.m.joint(f'obs_joint{i}').id for i in range(1,7)],0]+.006
        hi=self.m.jnt_range[[self.m.joint(f'obs_joint{i}').id for i in range(1,7)],1]-.006
        tasks=[]
        for axis in [0,1]:
            for angle in [-3.,3.,-5.,5.]:tasks.append((np.zeros(3),axis_rotation(np.eye(3)[axis],angle),f'look_{axis}_{angle}'))
        for axis in [0,1]:
            for distance in [-.005,.005,-.010,.010,-.020,.020]:tasks.append((distance*r0[:,axis],np.eye(3),f'shift_{axis}_{distance}'))
        for angle in [-5.,5.]:tasks.append((np.zeros(3),axis_rotation([0,0,1],angle),f'roll_{angle}'))
        candidates=[]
        for dp,dr,label in tasks:
            desired_p=p0+dp;desired_r=r0@dr;q=current.copy()
            if np.linalg.norm(desired_p-self.anchor_p)>.045:continue
            if np.degrees(np.arccos(np.clip((np.trace(desired_r@self.anchor_r.T)-1)/2,-1,1)))>20:continue
            for _ in range(30):
                self.d.qpos[self.obs_qpos]=q;mujoco.mj_forward(self.m,self.d)
                point=self.d.cam_xpos[self.camera];rotation=self.d.cam_xmat[self.camera].reshape(3,3)
                ep=desired_p-point;quat=np.empty(4);er=np.empty(3)
                mujoco.mju_mat2Quat(quat,(desired_r@rotation.T).ravel());mujoco.mju_quat2Vel(er,quat,1.)
                if np.linalg.norm(ep)<.0006 and np.linalg.norm(er)<.005:
                    if .008<np.max(np.abs(q-current))<.4 and not any(np.linalg.norm(q-np.array(c['q_rad']))<.005 for c in candidates):
                        candidates.append(dict(q_rad=q.tolist(),type=label,translation_m=float(np.linalg.norm(dp)),rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(dr)-1)/2,-1,1))))))
                    break
                jp,jr=np.zeros((3,self.m.nv)),np.zeros((3,self.m.nv));mujoco.mj_jac(self.m,self.d,jp,jr,point,self.obs_body)
                jac=np.vstack((jp[:,self.obs_dof],.15*jr[:,self.obs_dof]));task=np.r_[ep,.15*er]
                dq=np.linalg.solve(jac.T@jac+2e-5*np.eye(6),jac.T@task);dq*=min(1.,.08/max(np.max(np.abs(dq)),1e-9));q=np.clip(q+dq,lo,hi)
        self.d.qpos[self.obs_qpos]=current;mujoco.mj_forward(self.m,self.d)
        return candidates

    def path_safe(self,start,goal,worker):
        for alpha in np.linspace(0,1,max(5,int(np.max(np.abs(goal-start))/.025)+1)):
            self.d.qpos[:6]=worker;self.d.qpos[self.obs_qpos]=start+alpha*(goal-start);mujoco.mj_forward(self.m,self.d)
            for c in self.d.contact:
                if c.dist>=-.001:continue
                names=[self.m.body(int(self.m.geom_bodyid[g])).name or '' for g in [c.geom1,c.geom2]]
                if any(n.startswith('obs_') for n in names) and all(n=='world' or n.startswith(('link','base_link','obs_')) for n in names):return False
        return True

    def _hold(self,sim,command):
        sim.recovery_hold=True;sim.hold_worker();command['enabled']=False;command['velocity'][:]=0.

    def _launch(self,sim,q,now):
        sim.request_joint_view(q);sim.on_view_change();self.pending=dict(started=now,settled=None);self.valid_after_move=0;self.last_move=now
        self.queued=None;sim.planner_motion_waiting=False

    def metadata(self):
        return dict(decisions=self.decisions,search_attempts=len(self.events),visibility_model='Front-surface samples; target current-marker alternatives + noncollinear gripper markers; balanced bottleneck score.',
            memory='Last object5s for view planning only; no worker motion without fresh shared RGBD; workspace prior only for initial search.',local_limits='Per proposal 3/5deg gaze or10mm translation; joint step<.4rad; camera anchor45mm/20deg; max6moves/trial.')

    def update(self,sim,o,controller,command):
        now=o['time'];self.observe_target(sim,now)
        good=o['error'] is not None and o['confidence']>=.7 and o['rigid_inliers']>=3
        if not controller.yaw_locked:good=good and o.get('yaw') is not None and o['yaw_confidence']>=.7
        self.bad_frames=0 if good else self.bad_frames+1;self.good_frames=self.good_frames+1 if good and not sim.moving_view else 0
        if controller.state not in ('ALIGN_ABOVE','APPROACH','RECOVER'):return False
        if self.queued is not None:
            self._hold(sim,command);sim.planner_motion_waiting=True
            if np.max(np.abs(sim.data.qvel[:6]))<.06 or now-self.queued['started']>.3:
                self._launch(sim,self.queued['q'],now)
            return True
        if self.pending is not None:
            self._hold(sim,command)
            if sim.moving_view:
                if now-self.pending['started']>3.5:
                    sim.observer_goal=None;sim.obs_command=sim.data.qpos[sim.obs_qpos].copy()
                    self.verification.append(dict(time=now,accepted=False,reason='observer_tracking_timeout'));self.pending=None
                return True
            if self.pending['settled'] is None:self.pending['settled']=now
            self.valid_after_move=self.valid_after_move+1 if good else 0
            if self.valid_after_move>=3:
                self.verification.append(dict(time=now,accepted=True,confidence=o['confidence'],rigid_inliers=o['rigid_inliers']))
                self.previous_good=sim.data.qpos[sim.obs_qpos].copy();self.pending=None;sim.recovery_hold=False
            elif now-self.pending['settled']<.8:return True
            else:
                self.verification.append(dict(time=now,accepted=False,reason='image_not_recovered'));self.pending=None
        if good and not sim.moving_view and self.pending is None:sim.recovery_hold=False
        if self.good_frames>=8:
            self.previous_good=sim.data.qpos[sim.obs_qpos].copy();self.tried=[]
        if sim.moving_view or now-self.last_check<.35 or now-self.last_move<.8:return False
        forced=self.bad_frames>=2
        if not good and not forced:return False
        if len(self.events)>=6:return False
        self.last_check=now;self.sync_robot(sim);worker=self.d.qpos[:6].copy();current_q=self.d.qpos[self.obs_qpos].copy()
        memory_age=now-self.last_seen
        bootstrap=self.last_target is None or memory_age>5.
        target=np.array([sim.focus[0],sim.focus[1],.05]) if bootstrap else self.last_target.copy()
        # A fixed workspace search prior is never a per-trial true target.
        tool,_=self.tool();error=o['error'] if good else target-tool
        poses=self.future_worker_poses(error) if good else [worker]
        current=self.score(current_q,poses,target)
        pixels=o.get('raw_target_pixels',0);self.pixel_peak=max(self.pixel_peak,pixels)
        warning=good and self.pixel_peak>40 and pixels<.5*self.pixel_peak
        if good and not warning and np.linalg.norm(o['error'])<.006 and not getattr(self,'dense_terminal_prediction',False):return False
        if good and not warning and current[1]>=.85 and current[2]>=.85:return False
        candidates=self.local_candidates(current_q)
        if forced and self.previous_good is not None and np.max(np.abs(self.previous_good-current_q))>.02:
            candidates.append(dict(q_rad=self.previous_good.tolist(),type='return_last_good',translation_m=None,rotation_deg=None))
        ranked=[]
        for candidate in candidates:
            q=np.asarray(candidate['q_rad']);movement=float(np.max(np.abs(q-current_q)))
            if any(np.max(np.abs(q-tried))<.025 for tried in self.tried):continue
            quality=self.nominal_score(q,poses,target,False);ranked.append((quality[0]-.04*movement,movement,candidate))
        ranked.sort(key=lambda r:r[0],reverse=True);tested=[]
        for _,movement,c in ranked[:4]:
            quality=self.score(np.asarray(c['q_rad']),poses,target);tested.append((quality[0]-.04*movement,quality,movement,c))
        tested.sort(key=lambda r:r[0],reverse=True)
        reason='initial_search' if bootstrap else ('image_loss' if forced else 'predicted_occlusion')
        decision=dict(time=now,reason=reason,actual_good=bool(good),bad_frames=self.bad_frames,current_score=current[0],target_visibility=current[1],gripper_visibility=current[2],memory_age=memory_age if self.last_target is not None else None,candidates=len(candidates),selected=False)
        self.decisions.append(decision)
        for _,quality,movement,candidate in tested:
            if hasattr(self,'candidate_visible') and not self.candidate_visible(quality):continue
            if not forced and (quality[1]<.55 or quality[2]<.55 or quality[0]<current[0]+.035):continue
            q=np.asarray(candidate['q_rad'])
            if not self.path_safe(current_q,q,worker):continue
            self.events.append(dict(time=now,reason=reason,current_score=current[0],chosen_score=quality[0],predicted_target_visibility=quality[1],predicted_gripper_visibility=quality[2],
                candidate=candidate,joint_move_rad=movement,visual_target_world_m=target.tolist() if not bootstrap else None,workspace_prior=bootstrap,actual_target_confidence=o['target_confidence'],raw_target_confidence=o.get('raw_target_confidence',0.)))
            decision['selected']=True;self.tried.append(current_q.copy());self.tried.append(q.copy());self._hold(sim,command)
            self.queued=dict(q=q.copy(),started=now);sim.planner_motion_waiting=True
            return True
        if not good:self._hold(sim,command)
        return False
