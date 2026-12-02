"""Image-only marker ROI tracking; reacquire globally on loss/border clipping."""
import numpy as np
from pose_vision import PoseDetector


class TrackedDetector(PoseDetector):
    def __init__(self):
        super().__init__();self.previous={};self.last_rgb=None;self.last_depth=None;self.last_result=None

    @staticmethod
    def color(rgb,name):
        r,g,b=rgb.astype(float).transpose(2,0,1)
        if name=='target':return (r>95)&(b>95)&(r>1.6*g)&(b>1.6*g)&(r>.75*b)&(b>.75*r)
        if name=='plus':return (b>95)&(r>.25*b)&(r<.7*b)&(r>2*g)&(b>2*g)
        if name=='minus':return (g>95)&(b>95)&(g>1.7*r)&(b>1.7*r)&(g<1.35*b)&(b<1.35*g)
        if name=='green':return (g>95)&(g>1.6*r)&(g>1.35*b)
        return (b>95)&(r<.25*b)&(g<.25*b)

    def detect(self,rgb,depth):
        if rgb is self.last_rgb and depth is self.last_depth:return self.last_result
        result={};radii={'target':.006,'plus':.004,'minus':.004,'green':.007,'blue':.007}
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
            result[name]=spot
            self.previous[name]=spot.box if spot.point is not None and spot.confidence>=.6 else None
        self.last_rgb=rgb;self.last_depth=depth;self.last_result=result
        return result
