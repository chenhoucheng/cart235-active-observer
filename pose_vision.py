"""RGB-D colored fiducial pose sensing. No simulator truth/segmentation input."""
from dataclasses import dataclass
import cv2
import numpy as np

@dataclass
class Spot:
    point: object=None
    confidence: float=0.
    pixels: int=0
    box: object=None

def sphere_center(cloud,radius):
    """Known-radius least squares corrects visible surface bias, even in oblique views."""
    p=np.asarray(cloud,float)
    c=np.median(p,axis=0)
    c=c+radius*c/max(np.linalg.norm(c),1e-9)
    for _ in range(12):
        diff=c-p
        length=np.linalg.norm(diff,axis=1)
        jac=diff/np.maximum(length[:,None],1e-9)
        residual=length-radius
        step=np.linalg.solve(jac.T@jac+1e-6*np.eye(3),jac.T@residual)
        step*=min(1.,.004/max(np.linalg.norm(step),1e-9))
        c-=step
        if np.linalg.norm(step)<1e-7:break
    rms=float(np.sqrt(np.mean((np.linalg.norm(p-c,axis=1)-radius)**2)))
    return c,rms

class PoseDetector:
    def __init__(self,w=480,h=360,fovy=48):
        self.w,self.h=w,h
        self.f=.5*h/np.tan(np.deg2rad(fovy)/2)
        self.fx=self.fy=self.f;self.cx=(w-1)/2;self.cy=(h-1)/2
        from measured_mount import PROFILE,intrinsics
        if PROFILE.exists():
            k=intrinsics();self.fx,self.fy,self.cx,self.cy=k[0,0],k[1,1],k[0,2],k[1,2]
            from measured_mount import load_profile
            self.w,self.h=load_profile()['render_resolution']

    def spot(self,mask,depth,radius):
        n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
        if n<=1:return Spot()
        # Reject color fragments smaller than a usable projected marker.
        idx=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
        component=(labels==idx).astype('uint8')
        interior=cv2.erode(component,np.ones((3,3),np.uint8))
        y,x=np.where(interior if interior.sum()>=8 else component)
        z=depth[y,x]
        valid=np.isfinite(z)&(z>.03)&(z<2)
        x,y,z=x[valid],y[valid],z[valid]
        if len(z)<8:return Spot(pixels=len(z))
        valid=np.abs(z-np.median(z))<radius*1.8
        x,y,z=x[valid],y[valid],z[valid]
        if len(z)<8:return Spot(pixels=len(z))
        cloud=np.column_stack(((x-self.cx)*z/self.fx,-(y-self.cy)*z/self.fy,-z))
        center,rms=sphere_center(cloud,radius)
        conf=min(1.,len(z)/8.)*max(0.,1-rms/.0015)
        return Spot(center,float(conf),len(z),tuple(map(int,stats[idx,:4])))

    def detect(self,rgb,depth):
        r,g,b=rgb.astype(float).transpose(2,0,1)
        masks={'target':(r>95)&(b>95)&(r>1.6*g)&(b>1.6*g)&(r>.75*b)&(b>.75*r),
               'plus':(b>95)&(r>.25*b)&(r<.7*b)&(r>2*g)&(b>2*g),
               'minus':(g>95)&(b>95)&(g>1.7*r)&(b>1.7*r)&(g<1.35*b)&(b<1.35*g),
               'green':(g>95)&(g>1.6*r)&(g>1.35*b),
               'blue':(b>95)&(r<.25*b)&(g<.25*b)}
        radii={'target':.006,'plus':.004,'minus':.004,'green':.007,'blue':.007}
        return {name:self.spot(mask,depth,radii[name]) for name,mask in masks.items()}

def wrap_axis(angle):
    return (angle+np.pi/2)%np.pi-np.pi/2

class MarkerPoseMemory:
    """Short static-object pose track fuses endpoints seen from different views.

    Requires at least one CURRENT object marker for position. No blind target
    position propagation. Orientation may persist <=5s while its center agrees.
    """
    def __init__(self):
        self.points={};self.axis=None;self.axis_time=-1e9;self.axis_conf=0.
        self.last_center=None

    def update(self,points,confidences,now,spacing):
        current=points.get('target')
        if current is not None and self.last_center is not None and np.linalg.norm(current-self.last_center)>.006:
            self.points.clear();self.axis=None
        for k in ['plus','minus']:
            if k in points and confidences[k]>=.7:self.points[k]=(points[k].copy(),now,confidences[k])
        self.points={k:v for k,v in self.points.items() if now-v[1]<=4.5}
        if 'plus' in self.points and 'minus' in self.points:
            a,b=self.points['plus'],self.points['minus']
            vector=a[0]-b[0];mid=(a[0]+b[0])/2
            if abs(np.linalg.norm(vector)-spacing)<.003 and (current is None or np.linalg.norm(current-mid)<.006):
                self.axis=vector/np.linalg.norm(vector);self.axis_time=max(a[1],b[1])
                self.axis_conf=min(a[2],b[2])
        if now-self.axis_time>5:self.axis=None
        centers=[];scores=[]
        if current is not None:centers.append(current);scores.append(confidences['target'])
        if self.axis is not None:
            for name,sign in [('plus',1),('minus',-1)]:
                if name in points:
                    centers.append(points[name]-sign*.5*spacing*self.axis)
                    scores.append(min(confidences[name],self.axis_conf))
        center=np.mean(centers,axis=0) if centers else None
        if center is not None:self.last_center=center.copy()
        source='none' if self.axis is None else ('current_pair' if 'plus' in points and 'minus' in points else 'multi_view_memory')
        return center,max(scores,default=0.),self.axis,self.axis_conf if self.axis is not None else 0.,source,float(now-self.axis_time)
