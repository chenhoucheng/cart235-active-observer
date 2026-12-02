"""Ablations share all thresholds; only feedback position/yaw/view actions differ."""
import numpy as np
from pose_vision import wrap_axis

METHODS=['snapshot','position','pose_fixed','pose_active']

class ActiveController:
    def __init__(self,method,initial_view):
        assert method in METHODS
        self.method=method
        self.state='ALIGN_ABOVE';self.resume='ALIGN_ABOVE';self.since=0.
        self.stable=0;self.loss_since=None;self.bad_frames=0;self.good_frames=0
        self.filtered=None;self.yaw=np.pi;self.snapshot=None;self.lift_origin=None
        self.tried=[initial_view];self.events=[]
        self.yaw_locked=False

    def transition(self,state,now):
        self.events.append({'time':float(now),'from':self.state,'to':state})
        self.state,self.since,self.stable=state,now,0

    def update(self,o,sim):
        now=o['time'];zero=np.zeros(3)
        c={'velocity':zero.copy(),'grip':70.,'yaw':self.yaw,'enabled':False,'weight':.3}
        if self.state in ('DONE','FAILED'):
            c['grip']=26. if self.state=='DONE' else 70.;return c
        if self.state=='CLOSE':
            c['grip']=26.
            if now-self.since>=.8:
                self.lift_origin=o['tool'].copy();self.transition('LIFT',now)
            return c
        if self.state=='LIFT':
            delta=self.lift_origin+[0,0,.105]-o['tool']
            c.update(velocity=2*delta,grip=26.,enabled=True,weight=.03)
            c['velocity']*=min(1.,.04/max(np.linalg.norm(c['velocity']),1e-9))
            if np.linalg.norm(delta)<.003:self.transition('HOLD',now)
            elif now-self.since>6:self.transition('FAILED',now)
            return c
        if self.state=='HOLD':
            c['grip']=26.
            if now-self.since>=1:self.transition('DONE',now)
            return c
        full=self.method in ('pose_fixed','pose_active')
        if full and self.state=='APPROACH' and o['error'] is not None and np.linalg.norm(o['error'])<.030:
            self.yaw_locked=True
        valid=o['error'] is not None and o['confidence']>=.7
        if full and not self.yaw_locked:valid=valid and o['yaw'] is not None and o['yaw_confidence']>=.7
        if self.method=='snapshot' and self.snapshot is not None:valid=True
        valid=valid and not o['view_moving']
        if not valid:
            self.good_frames=0;self.filtered=None;self.stable=0;self.bad_frames+=1
            if self.loss_since is None:self.loss_since=now
            if self.state!='RECOVER':
                self.resume=self.state;self.transition('RECOVER',now)
            if self.method=='pose_active' and not o['view_moving'] and self.bad_frames>=3:
                candidates=[v for v in [50,60,70] if v not in self.tried]
                if candidates:
                    view=min(candidates,key=lambda a:(abs(a-sim.view_angle),a))
                    self.tried.append(view);sim.request_view(view);self.bad_frames=0
            if now-self.loss_since>8:self.transition('FAILED',now)
            return c
        self.bad_frames=0;self.good_frames+=1
        if self.state=='RECOVER':
            if self.good_frames>=3:
                self.loss_since=None;self.tried=[sim.view_angle];self.transition(self.resume,now)
            return c
        if self.method=='snapshot':
            if self.snapshot is None:self.snapshot=o['target'].copy()
            error=self.snapshot-o['tool']
        else:error=o['error'].copy()
        if full and not self.yaw_locked:
            desired=np.pi+wrap_axis(o['yaw']-np.pi)
            self.yaw+=.35*wrap_axis(desired-self.yaw)
            c['yaw']=self.yaw
        if self.state=='ALIGN_ABOVE':error+=np.array([0,0,.09])
        self.filtered=error if self.filtered is None else .6*error+.4*self.filtered
        target_angle=self.yaw if self.yaw_locked else o['yaw']
        angle_ok=not full or abs(wrap_axis(target_angle-o['tool_yaw']))<np.deg2rad(5)
        self.stable=self.stable+1 if np.linalg.norm(error)<.003 and angle_ok else 0
        if self.stable>=4:
            if self.state=='ALIGN_ABOVE':
                self.filtered=None;self.yaw_locked=full;self.transition('APPROACH',now)
            else:
                self.transition('CLOSE',now);c['grip']=26.
            return c
        c['velocity']=1.8*self.filtered
        c['velocity']*=min(1.,.045/max(np.linalg.norm(c['velocity']),1e-9))
        c['enabled']=True
        return c
