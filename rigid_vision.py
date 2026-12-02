"""RGB-D rigid gripper pose and object tracking, independent of camera extrinsics."""
import itertools
import numpy as np
from tracked_detector import TrackedDetector

# All positions relative to the physical grasp reference, in the rigid link6 axes.
MARKERS = {'green':[.045,-.045,-.055], 'blue':[.045,.045,-.055],
           'red':[-.047,-.03,-.085], 'yellow':[-.047,.03,-.085],
           'lime':[0.,-.093,-.075], 'pink':[0.,.093,-.075]}
COLORS = {'red':[1.,.03,.03,1.], 'yellow':[1.,1.,.03,1.],
          'lime':[.75,1.,.03,1.], 'pink':[1.,.03,.48,1.]}


class RigidDetector(TrackedDetector):
    @staticmethod
    def color(rgb,name):
        if name not in COLORS:return TrackedDetector.color(rgb,name)
        r,g,b=rgb.astype(float).transpose(2,0,1)
        if name=='red':return (r>140)&(g<.15*r)&(b<.15*r)
        if name=='yellow':return (r>140)&(g>140)&(b<.2*np.minimum(r,g))&(r>.8*g)&(g>.8*r)
        if name=='lime':return (g>140)&(r>.66*g)&(r<.83*g)&(b<.18*g)
        return (r>140)&(b>.35*r)&(b<.62*r)&(g<.2*r)

    def detect(self,rgb,depth):
        if rgb is self.last_rgb and depth is self.last_depth:return self.last_result
        result={};radii={'target':.006,'plus':.004,'minus':.004,**{k:.007 for k in MARKERS}}
        for name,radius in radii.items():
            box=self.previous.get(name);spot=None
            if box is not None:
                x,y,w,h=box;x0=max(0,x-22);x1=min(self.w,x+w+22);y0=max(0,y-22);y1=min(self.h,y+h+22)
                mask=np.zeros((self.h,self.w),bool);mask[y0:y1,x0:x1]=self.color(rgb[y0:y1,x0:x1],name)
                candidate=self.spot(mask,depth,radius)
                if candidate.box and candidate.confidence>=.6:
                    bx,by,bw,bh=candidate.box
                    if bx>x0+2 and by>y0+2 and bx+bw<x1-2 and by+bh<y1-2:spot=candidate
            if spot is None:spot=self.spot(self.color(rgb,name),depth,radius)
            result[name]=spot;self.previous[name]=spot.box if spot.point is not None and spot.confidence>=.6 else None
        self.last_rgb=rgb;self.last_depth=depth;self.last_result=result
        return result


def fit_rigid(local,measured):
    a=np.asarray(local);b=np.asarray(measured);ac=a-a.mean(0);bc=b-b.mean(0)
    if np.linalg.svd(ac,compute_uv=False)[1]<.008:return None
    u,s,vt=np.linalg.svd(ac.T@bc)
    r=vt.T@np.diag([1.,1.,np.linalg.det(vt.T@u.T)])@u.T
    return r,b.mean(0)-r@a.mean(0)


def gripper_pose(spots):
    keys=[k for k in MARKERS if k in spots and spots[k].point is not None and spots[k].confidence>=.7]
    if len(keys)<3:return None
    local=np.array([MARKERS[k] for k in keys]);measured=np.array([spots[k].point for k in keys]);best=None
    for indices in itertools.combinations(range(len(keys)),3):
        fit=fit_rigid(local[list(indices)],measured[list(indices)])
        if fit is None:continue
        r,t=fit;res=np.linalg.norm(local@r.T+t-measured,axis=1);inside=res<.002
        if inside.sum()<3:continue
        quality=(int(inside.sum()),-float(np.mean(res[inside]**2)))
        if best is None or quality>best[0]:best=(quality,inside)
    if best is None:return None
    inside=best[1];r,t=fit_rigid(local[inside],measured[inside]);res=np.linalg.norm(local[inside]@r.T+t-measured[inside],axis=1)
    rms=float(np.sqrt(np.mean(res**2)))
    return dict(rotation=r,position=t,confidence=float(min(spots[k].confidence for k,ok in zip(keys,inside) if ok)),
                inliers=[k for k,ok in zip(keys,inside) if ok],rms_m=rms)


class RegisteredObjectTrack:
    """Fuse only visually registered observations; current object evidence required."""
    def __init__(self):
        self.axis=None;self.axis_conf=0.;self.axis_time=-1e9;self.center=None;self.new_view=False

    def change_view(self):self.new_view=True

    def update(self,points,conf,now,spacing):
        center=points.get('target');a=points.get('plus');b=points.get('minus')
        if center is not None and self.center is not None and np.linalg.norm(center-self.center)>.006:
            self.axis=None;self.axis_conf=0.
        vector=None;score=0.
        if a is not None and b is not None and abs(np.linalg.norm(a-b)-spacing)<.003:
            vector=a-b;score=min(conf['plus'],conf['minus'])
            if center is None:center=(a+b)/2
        elif center is not None:
            for key,p,sign in [('plus',a,1),('minus',b,-1)]:
                if p is not None and abs(np.linalg.norm(p-center)-spacing/2)<.002:
                    vector=sign*(p-center);score=min(conf['target'],conf[key]);break
        if vector is not None and np.linalg.norm(vector)>.004:
            direction=vector/np.linalg.norm(vector)
            if self.axis is None or abs(direction@self.axis)>.9:
                self.axis=direction;self.axis_conf=score;self.axis_time=now
        if now-self.axis_time>5:self.axis=None
        if center is None and self.axis is not None:
            candidates=[];scores=[]
            for key,p,sign in [('plus',a,1),('minus',b,-1)]:
                if p is not None:
                    candidates.append(p-sign*spacing/2*self.axis);scores.append(min(conf[key],self.axis_conf))
            if candidates:center=np.mean(candidates,0);position_conf=max(scores)
            else:position_conf=0.
        else:position_conf=conf.get('target',0.) if 'target' in points else min(conf.get('plus',0.),conf.get('minus',0.))
        if center is not None:self.center=center.copy()
        self.new_view=False
        return center,float(position_conf),self.axis,self.axis_conf if self.axis is not None else 0.
