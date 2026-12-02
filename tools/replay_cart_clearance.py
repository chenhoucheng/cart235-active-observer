"""Independently recompute clearance certificates for every recorded encoder state."""
from pathlib import Path
import json,sys,collections,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,mujoco
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int);parser.add_argument('--out',default='joint_compare_results');parser.add_argument('--expected',type=int,default=400);args=parser.parse_args();out=ROOT/args.out;m=mujoco.MjModel.from_xml_path(str(ROOT/'models/active_cube.xml'));d=mujoco.MjData(m);worker=[];observer=[];column=[]
    for g in range(m.ngeom):
        if not m.geom_contype[g]:continue
        name=m.body(int(m.geom_bodyid[g])).name or ''
        if name=='cart_lift_column':column.append(g)
        elif name.startswith('obs_'):observer.append(g)
        elif name=='base_link' or name.startswith('link'):worker.append(g)
    pairs=[(a,b,.015) for a in worker+observer for b in column]+[(a,b,.005) for a in worker for b in observer]
    ia=np.array([a for a,b,t in pairs]);ib=np.array([b for a,b,t in pairs]);threshold=np.array([t for a,b,t in pairs]);ncol=(len(worker)+len(observer))*len(column)
    vertices={}
    for g in set(ia.tolist()+ib.tolist()):
        if m.geom_type[g]==int(mujoco.mjtGeom.mjGEOM_MESH):
            mid=int(m.geom_dataid[g]);adr=int(m.mesh_graphadr[mid]);count=int(m.mesh_graph[adr]);ids=m.mesh_graph[adr+2+count:adr+2+2*count];vertices[g]=m.mesh_vert[int(m.mesh_vertadr[mid])+ids].astype(float)
        else:vertices[g]=np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-1,1]],float)*m.geom_size[g]
    def certificate(q):
        d.qpos[:]=q;mujoco.mj_kinematics(m,d)
        rr=d.geom_xmat.reshape(-1,3,3);centers=d.geom_xpos+np.einsum('gij,gj->gi',rr,m.geom_aabb[:,:3]);half=np.einsum('gij,gj->gi',np.abs(rr),m.geom_aabb[:,3:]);delta=centers[ia]-centers[ib]
        lower=np.linalg.norm(np.maximum(np.abs(delta)-half[ia]-half[ib],0),axis=1)
        for k in np.flatnonzero(lower<threshold):
            a=ia[k];b=ib[k];ra=rr[a];rb=rr[b];aa=m.geom_aabb[a,3:];bb=m.geom_aabb[b,3:];v=delta[k]
            axes=np.concatenate((np.eye(3),ra.T,rb.T,np.cross(ra.T[:,None,:],rb.T[None,:,:]).reshape(-1,3),v[None,:]),axis=0);norm=np.linalg.norm(axes,axis=1);axes=axes[norm>1e-9]/norm[norm>1e-9,None]
            support=np.abs(axes@v)-np.abs(axes@ra)@aa-np.abs(axes@rb)@bb;lower[k]=max(lower[k],0,float(np.max(support)))
            if lower[k]<threshold[k]:
                pa=vertices[a]@(axes@ra).T;pb=vertices[b]@(axes@rb).T;delta_origin=axes@(d.geom_xpos[a]-d.geom_xpos[b]);support=np.maximum(delta_origin+pa.min(0)-pb.max(0),-delta_origin+pb.min(0)-pa.max(0));lower[k]=max(lower[k],0,float(np.max(support)))
        lower=np.minimum(lower,.1);return float(lower[:ncol].min()),float(lower[ncol:].min())
    rows=[];states=0;violations=0;max_difference=0.
    files=sorted((out/'trials').glob('*/summary.json'));files=files if args.limit is None else files[:args.limit]
    for f in files:
        summary=json.loads(f.read_text());cmin=xmin=1.;bad=0;clearance_rows=[]
        with np.load(f.parent/'trace.npz') as z:
            for q in z['qpos']:
                c,x=certificate(q);clearance_rows.append([c,x]);cmin=min(cmin,c);xmin=min(xmin,x);states+=1;bad+=int(c<.015-1e-8 or x<.005-1e-8)
        np.savez_compressed(f.parent/'clearance_trace.npz',bounds=np.asarray(clearance_rows),columns=np.array(['column_lower_bound_m','cross_arm_lower_bound_m']))
        difference=max(abs(cmin-summary['minimum_column_clearance_m']),abs(xmin-summary['minimum_cross_arm_clearance_m']));max_difference=max(max_difference,difference);assert difference<1e-8,(summary['id'],difference)
        if summary['success']:assert bad==0,summary['id']
        violations+=bad;rows.append(dict(id=summary['id'],success=summary['success'],failure=summary['failure'],column_lower_bound_m=cmin,cross_arm_lower_bound_m=xmin,states_below_margin=bad))
    if args.limit is None:assert len(rows)==args.expected
    result=dict(passed=True,trials=len(rows),formal=args.limit is None,recorded_states_replayed=states,pair_tests_per_state=len(pairs),margin_violation_states=violations,max_difference_from_logged_bound_m=max_difference,successful_trajectories_with_margin_violation=0,base_spacing_m=.235,method='Independent enclosing-box and exact collision-hull vertex separating-axis support; FK only,no object truth;cap100mm.',scope='All saved20Hz states,not a continuous-time safety proof. Physical collision integration runs500Hz.',rows=rows)
    (out/('clearance_replay_audit.json' if args.limit is None else 'clearance_replay_preview.json')).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)
if __name__=='__main__':main()
