"""Cart235 physical visual servo with mast and cross-arm trajectory guards."""
import numpy as np
from recovery_grasp import RecoverySimulation
from recovery_planner import RecoveryPlanner
from cart_safety import CartSafety,CFG,arm_name
from rigid_vision import MARKERS
class CartSimulation(RecoverySimulation):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.cart_safety=CartSafety(self.model);self.guard_events=[];self.minimum_column=1.;self.minimum_cross=1.;self.worker_retreat_goal=None;self.retreat_events=[]
    def reset_trial(self,*a,**kw):
        super().reset_trial(*a,**kw);self.guard_events=[];self.minimum_column=1.;self.minimum_cross=1.;self.worker_retreat_goal=None;self.retreat_events=[]
    def observe_pose(self):
        o=super().observe_pose();required=1 if self.kind=='cylinder' else 2
        o['current_pose_observable']=o['object_feature_count']>=required
        if not o['current_pose_observable']:o['error']=None;o['confidence']=0.
        if self.worker_retreat_goal is not None:o['view_moving']=True
        return o
    def advance_pose(self,command):
        if self.worker_retreat_goal is not None:
            goal=self.worker_retreat_goal
            if np.max(np.abs(self.data.qpos[:6]-goal))<.006 and np.max(np.abs(self.data.qvel[:6]))<.04:
                self.worker_retreat_goal=None;self.retreat_events[-1]['completed_time']=float(self.data.time)
            else:
                self.q_command+=np.clip(goal-self.q_command,-.25*self.dt,.25*self.dt)
                command=dict(command,enabled=False,velocity=np.zeros(3),grip=70.)
        super().advance_pose(command)
    def guard_joint_commands(self):
        adr=self.cart_safety.robot_qpos;start=self.data.qpos[adr].copy();goal=start.copy();goal[:6]=self.q_command;goal[8:14]=self.obs_command
        result=self.cart_safety.path(start,goal)
        if not result['safe']:
            self.guard_events.append(dict(time=float(self.data.time),**result));self.q_command=self.data.qpos[:6].copy();self.obs_command=self.data.qpos[self.obs_qpos].copy();self.observer_goal=None
            if self.worker_retreat_goal is not None:self.worker_retreat_goal=None;self.retreat_events[-1]['interrupted']=result['reason']
    def evaluate(self):
        result=super().evaluate()
        if not hasattr(self,'cart_safety'):return result
        safety=self.cart_safety.check(self.data.qpos[self.cart_safety.robot_qpos]);self.minimum_column=min(self.minimum_column,safety['column_clearance_m']);self.minimum_cross=min(self.minimum_cross,safety['cross_arm_clearance_m'])
        if not safety['safe']:result['unsafe_contacts'].append(dict(cart_clearance=safety))
        return result
    def experiment_metadata(self):
        result=super().experiment_metadata();result.update(pipeline='cart235_s1_d405_v16',robot='S1',cart_config=CFG,worker_side='left',observer_side='right',minimum_column_clearance_m=self.minimum_column,minimum_cross_arm_clearance_m=self.minimum_cross,cart_guard_events=self.guard_events,worker_retreat_events=self.retreat_events,clearance_definition='Certified separating-axis lower bounds: enclosing boxes first, exact collision-hull vertex support near thresholds; capped100mm. Source convex mesh contacts remain active.')
        return result
class CartPlanner(RecoveryPlanner):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.cart_safety=CartSafety(self.m)
    def reset_trial(self,sim):
        super().reset_trial(sim);self.reliable_worker=[];self.loss_started=None
    def nominal_score(self,q,poses,target,margin=True):
        from simulator import mujoco
        self.d.qpos[self.obs_qpos]=q;ts=[];gs=[]
        for worker in [poses[i] for i in sorted(set([0,len(poses)//2,len(poses)-1]))]:
            self.d.qpos[:6]=worker;mujoco.mj_forward(self.m,self.d)
            features=[(target,.006)]
            if self.axis is not None:features += [(target+sign*self.spacing/2*self.axis,.004) for sign in [-1,1]]
            seen=sorted([self.feature_visible(p,r,margin) for p,r in features],reverse=True)
            ts.append(seen[1] if len(seen)>1 else seen[0])
            tool,rotation=self.tool();local=[];fractions=[]
            for offset in MARKERS.values():
                v=self.feature_visible(tool+rotation@np.asarray(offset),.007,margin)
                if v>=.55:local.append(offset);fractions.append(v)
            quality=0.
            if len(local)>=3 and np.linalg.svd(np.asarray(local)-np.mean(local,0),compute_uv=False)[1]>=.008:quality=min(1.,len(local)/4)*float(np.mean(sorted(fractions,reverse=True)[:3]))
            gs.append(quality)
        t=float(min(ts));g=float(min(gs));return .55*min(t,g)+.225*(t+g),t,g
    def update(self,sim,o,controller,command):
        good=o['error'] is not None and o['confidence']>=.7 and o['rigid_inliers']>=3
        if sim.worker_retreat_goal is not None:
            command['enabled']=False;command['velocity'][:]=0.;return False
        if good and not sim.moving_view:
            self.reliable_worker.append((o['time'],sim.data.qpos[:6].copy(),o['tool'].copy()));self.reliable_worker=self.reliable_worker[-180:];self.loss_started=None
        elif self.loss_started is None:self.loss_started=o['time']
        if not good and self.loss_started is not None and o['time']-self.loss_started>1.2 and not sim.moving_view and self.pending is None and self.queued is None and not sim.retreat_events:
            choices=[x for x in self.reliable_worker if .005<=x[2][2]-o['tool'][2]<=.02]
            if choices:
                _,q,point=min(choices,key=lambda x:abs(x[2][2]-o['tool'][2]-.008));start=sim.data.qpos[:16].copy();goal=start.copy();goal[:6]=q
                if sim.cart_safety.path(start,goal)['safe']:
                    sim.hold_worker();sim.worker_retreat_goal=q.copy();sim.retreat_events.append(dict(time=float(o['time']),reason='restore_last_reliable_worker_height',rise_m=float(point[2]-o['tool'][2]),target_q_rad=q.tolist()));command['enabled']=False;command['velocity'][:]=0.;return True
        return super().update(sim,o,controller,command)
    def path_safe(self,start,goal,worker):
        # Only encoders and static cart/table geometry enter this model.
        self.d.qpos[:6]=worker;values=self.d.qpos[self.cart_safety.robot_qpos].copy();values[8:14]=start;end=values.copy();end[8:14]=goal
        return self.cart_safety.path(values,end)['safe']
