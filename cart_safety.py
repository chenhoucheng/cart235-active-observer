"""Known robot/cart geometry only. No object state enters clearance checks."""
import json
from pathlib import Path
import numpy as np,mujoco
ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'cart_config.json').read_text())
def arm_name(n):return n=='base_link' or n.startswith(('link','obs_'))
class CartSafety:
    def __init__(self,m):
        self.m=m;self.d=mujoco.MjData(m)
        self.robot_qpos=np.array([int(m.jnt_qposadr[j]) for j in range(m.njnt) if (m.joint(j).name or '').startswith(('joint','obs_joint'))])
        self.worker=[];self.observer=[];self.columns=[]
        for g in range(m.ngeom):
            if not m.geom_contype[g]:continue
            n=m.body(int(m.geom_bodyid[g])).name or ''
            if n=='cart_lift_column':self.columns.append(g)
            elif n.startswith('obs_'):self.observer.append(g)
            elif n=='base_link' or n.startswith('link'):self.worker.append(g)
        assert self.columns and self.worker and self.observer
        self.vertices={}
        for g in self.worker+self.observer+self.columns:
            if m.geom_type[g]==int(mujoco.mjtGeom.mjGEOM_MESH):
                mid=int(m.geom_dataid[g]);adr=int(m.mesh_graphadr[mid]);assert adr>=0
                count=int(m.mesh_graph[adr]);ids=m.mesh_graph[adr+2+count:adr+2+2*count]
                assert np.all((ids>=0)&(ids<m.mesh_vertnum[mid]))
                self.vertices[g]=m.mesh_vert[int(m.mesh_vertadr[mid])+ids].astype(float)
            elif m.geom_type[g]==int(mujoco.mjtGeom.mjGEOM_BOX):
                self.vertices[g]=np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-1,1]],float)*m.geom_size[g]
            else:raise ValueError('Unsupported guard collision geometry')
    def distance(self,a,b,margin):
        d=self.d;m=self.m
        ra=d.geom_xmat[a].reshape(3,3);rb=d.geom_xmat[b].reshape(3,3)
        aa=m.geom_aabb[a];bb=m.geom_aabb[b]
        ca=d.geom_xpos[a]+ra@aa[:3];cb=d.geom_xpos[b]+rb@bb[:3]
        half=np.abs(ra)@aa[3:]+np.abs(rb)@bb[3:]
        lower=float(np.linalg.norm(np.maximum(np.abs(ca-cb)-half,0)))
        if lower>=margin:return min(lower,.1)
        axes=np.vstack([np.eye(3),ra.T,rb.T,np.cross(ra.T[:,None,:],rb.T[None,:,:]).reshape(-1,3),(ca-cb)[None,:]])
        norm=np.linalg.norm(axes,axis=1);axes=axes[norm>1e-9]/norm[norm>1e-9,None]
        gaps=np.abs(axes@(ca-cb))-np.abs(axes@ra)@aa[3:]-np.abs(axes@rb)@bb[3:]
        # Separating-axis support gaps between enclosing oriented boxes are
        # conservative lower bounds. No potentially ambiguous GJK zero is used.
        lower=max(lower,0.,float(np.max(gaps)))
        if lower>=margin:return min(.1,lower)
        # Exact support of the collision convex hull, using the engine's hull
        # vertex IDs. Any positive projected gap is a certified lower bound.
        pa=self.vertices[a]@(axes@ra).T;pb=self.vertices[b]@(axes@rb).T
        delta=axes@(d.geom_xpos[a]-d.geom_xpos[b])
        support=np.maximum(delta+pa.min(0)-pb.max(0),-delta+pb.min(0)-pa.max(0))
        return min(.1,max(lower,0.,float(np.max(support))))
    def check(self,robot_values,clearance=True,ignore_observer=False):
        d=self.d;m=self.m;d.qpos[:]=m.qpos0;d.qpos[self.robot_qpos]=np.asarray(robot_values);mujoco.mj_forward(m,d)
        col=1.;cross=1.;reason=None
        if clearance:
            for a in self.worker+([] if ignore_observer else self.observer):
                for b in self.columns:col=min(col,self.distance(a,b,CFG['column_clearance_m']))
            for a in ([] if ignore_observer else self.worker):
                for b in self.observer:cross=min(cross,self.distance(a,b,CFG['cross_arm_clearance_m']))
            if col<CFG['column_clearance_m']:reason='column_clearance'
            elif cross<CFG['cross_arm_clearance_m']:reason='cross_arm_clearance'
        contacts=[]
        for c in d.contact:
            if c.dist>=-.0005:continue
            names=[m.body(int(m.geom_bodyid[g])).name or '' for g in [c.geom1,c.geom2]]
            if ignore_observer and any(n.startswith('obs_') for n in names):continue
            geoms=[m.geom(g).name or '' for g in [c.geom1,c.geom2]]
            if all(arm_name(n) or n.startswith('cart_') or n=='world' for n in names) and any(arm_name(n) for n in names):
                contacts.append(dict(bodies=names,geoms=geoms,penetration_m=float(-c.dist)));reason=reason or 'robot_cart_table_contact'
        return dict(safe=reason is None,reason=reason,column_clearance_m=col,cross_arm_clearance_m=cross,contacts=contacts)
    def path(self,start,goal,steps=None):
        start=np.asarray(start);goal=np.asarray(goal);steps=steps or max(3,int(np.max(np.abs(goal-start))/.02)+1)
        for a in np.linspace(0,1,steps):
            result=self.check(start+a*(goal-start))
            if not result['safe']:return result
        return result
