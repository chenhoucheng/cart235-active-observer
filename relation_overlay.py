"""Paper-style data annotations. Bboxes are RGB / FK-guided regions, not learned detections."""
import cv2
import numpy as np
from relative_geometry import project

G=(235,35,235);T=(45,235,70);Y=(0,235,255);A=(0,150,255);H=(255,220,20)

def text(img,value,xy,color=(245,245,245),scale=.53):
    xy=tuple(map(int,xy))
    cv2.putText(img,value,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,(8,12,15),3,cv2.LINE_AA)
    cv2.putText(img,value,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)

def box_from_points(points,padding=4):
    points=[p for p in points if p is not None and np.isfinite(p).all()]
    if not points:return None
    points=np.asarray(points)
    lo=np.maximum(points.min(axis=0)-padding,[0,0]);hi=np.minimum(points.max(axis=0)+padding,[479,359])
    if np.any(hi<=lo):return None
    return tuple(np.r_[lo,hi].astype(int))

def object_box(rgb,record,spots):
    if record['uvT'] is None:return None
    r,g,b=rgb.astype(float).transpose(2,0,1)
    maximum=np.maximum(np.maximum(r,g),b);minimum=np.minimum(np.minimum(r,g),b)
    mask=(r>100)&(r>1.10*g)&(g>.5*b)&((maximum-minimum)>.55*maximum)
    center=record['uvT'];radius=int(np.clip(30/(record['pT_C'][2]+1e-9),35,100))
    xx,yy=np.meshgrid(np.arange(480),np.arange(360))
    mask&=(np.abs(xx-center[0])<radius)&(np.abs(yy-center[1])<radius)
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
    candidates=[]
    for s in stats[1:]:
        x,y,w,h,area=map(int,s)
        if area>=10:candidates.append((area,(x,y,x+w,y+h)))
    points=[]
    if candidates:
        _,bounds=max(candidates);points.extend([bounds[:2],bounds[2:]])
    for name in ['target','plus','minus']:
        spot=spots[name]
        if spot.box and spot.confidence>=.6:
            x,y,w,h=spot.box;points.extend([(x,y),(x+w,y+h)])
    return box_from_points(points,3)

def gripper_box(rgb,record):
    raw=box_from_points([project(p) for p in record['jaw_cloud_C']],6)
    if raw is None:return None
    x0,y0,x1,y1=raw
    crop=rgb[y0:y1+1,x0:x1+1].astype(float)
    maximum=crop.max(axis=2);minimum=crop.min(axis=2)
    gray=(maximum-minimum<38)&(maximum>55)
    y,x=np.where(gray)
    if len(x)>20:
        return box_from_points([(x.min()+x0,y.min()+y0),(x.max()+x0,y.max()+y0),project(record['pG_FK_C'])],4)
    return raw

def draw_point(img,uv,label,color,offset=(12,-12),kind='circle'):
    if uv is None or np.max(np.abs(uv))>4000:return
    p=tuple(np.round(uv*2).astype(int))
    if kind=='cross':cv2.drawMarker(img,p,color,cv2.MARKER_CROSS,15,2,cv2.LINE_AA)
    elif kind=='diamond':cv2.drawMarker(img,p,color,cv2.MARKER_DIAMOND,11,2,cv2.LINE_AA)
    else:cv2.circle(img,p,5,color,2,cv2.LINE_AA)
    target=(int(np.clip(p[0]+offset[0],5,830)),int(np.clip(p[1]+offset[1],117,548)))
    cv2.line(img,p,target,color,1,cv2.LINE_AA)
    text(img,label,target,color)

def vec(value):return 'unavailable' if value is None else '['+', '.join(f'{v*1000:+.1f}' for v in value)+']'

def annotate(rgb,record,spots,caption=''):
    frame=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),(960,720),interpolation=cv2.INTER_CUBIC)
    for bounds,color,label in [(gripper_box(rgb,record),G,'G (FK/RGB)'),(object_box(rgb,record,spots),T,'T (RGB)')]:
        if bounds:
            x0,y0,x1,y1=np.asarray(bounds)*2
            cv2.rectangle(frame,(x0,y0),(x1,y1),color,2,cv2.LINE_AA)
            text(frame,label,(x0,max(120,y0-9)),color,.45)
    uvA,uvB=project(record['A_FK_C']),project(record['B_FK_C'])
    if uvA is not None and uvB is not None:
        cv2.line(frame,tuple((uvA*2).astype(int)),tuple((uvB*2).astype(int)),A,2,cv2.LINE_AA)
    draw_point(frame,uvA,'A',A,(-22,28));draw_point(frame,uvB,'B',A,(10,-18))
    draw_point(frame,project(record['hint_FK_C']),'hint_FK',A,(220,-120),'diamond')
    if record['uvG'] is not None and record['uvT'] is not None:
        first=tuple(np.round(record['uvG']*2).astype(int));last=tuple(np.round(record['uvT']*2).astype(int))
        if np.linalg.norm(record['uvT']-record['uvG'])>.5:cv2.arrowedLine(frame,first,last,Y,2,cv2.LINE_AA,tipLength=.2)
        else:cv2.circle(frame,first,9,Y,1,cv2.LINE_AA)
    draw_point(frame,record['uvG'],'g_pt (vision)',Y,(-170,-20))
    draw_point(frame,record['uvT'],'t_pt (vision)',T,(14,31))
    if record['state'] in ['ALIGN_ABOVE','APPROACH','CLOSE']:
        draw_point(frame,project(record['landing_hint_C']),'h_grasp',H,(16,64),'cross')
    cv2.rectangle(frame,(0,0),(960,98),(14,22,30),-1)
    text(frame,caption or 'Observer-frame target / gripper relation',(12,24),scale=.64)
    text(frame,f"{record['state']} | observer {record['view_deg']:.1f}deg | G marker conf {record['gripper_conf']:.2f} | T marker conf {record['target_conf']:.2f}",(12,49),scale=.55)
    text(frame,'A/B: FK jaw inner points | orange hint: FK midpoint | yellow: visual relative cue',(12,76),scale=.49)
    cv2.rectangle(frame,(0,563),(960,720),(14,22,30),-1)
    text(frame,'pG_C '+vec(record['pG_visual_C'])+' mm',(12,586),Y,.53)
    text(frame,'pT_C '+vec(record['pT_C'])+' mm',(12,610),T,.53)
    dist='--' if record['delta_C'] is None else f"{np.linalg.norm(record['delta_C'])*1000:.2f}"
    text(frame,'delta_C '+vec(record['delta_C'])+f' mm | distance {dist} mm',(12,634),Y,.53)
    text(frame,'visual error_Bw '+vec(record['error_Bw_control'])+' mm',(12,658),H,.53)
    text(frame,'Pixel arrow != metric distance. C: right/down/forward. Boxes are not neural detections.',(12,683),scale=.49)
    mode=('No object truth. CLOSE/LIFT/HOLD: timed/FK control; visual error is diagnostic.'
          if record['state'] in ['CLOSE','LIFT','HOLD','DONE'] else
          'No object truth. Cyan h_grasp is a rolling aim; worker uses gated visual correction.')
    text(frame,mode,(12,708),scale=.48)
    return frame

def scene_context(rgb,record,kind):
    frame=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),(960,720),interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(frame,(0,0),(960,92),(14,22,30),-1)
    text(frame,f'{kind}: two robot bases + observer wrist camera',(12,27),scale=.65)
    text(frame,f"Measured robot joints -> FK camera + gripper | view {record['view_deg']:.1f}deg",(12,55),scale=.55)
    text(frame,'Target / gripper visual measurements are formed in the observer image.',(12,80),scale=.53)
    return frame
