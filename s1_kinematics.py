"""S1 numerical kinematics. No Piper DH or hardware SDK imports."""
import numpy as np

def rpy_to_R(degrees):
    r,p,y=np.radians(degrees);cr,sr=np.cos(r),np.sin(r);cp,sp=np.cos(p),np.sin(p);cy,sy=np.cos(y),np.sin(y)
    return np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],[sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]])

def R_to_rpy(r):
    return np.degrees([np.arctan2(r[2,1],r[2,2]),np.arctan2(-r[2,0],np.hypot(r[0,0],r[1,0])),np.arctan2(r[1,0],r[0,0])])

def solve_pose(m,d,body,qpos,dof,lo,hi,position,rotation,local_point=None,seeds=None,attempts=48,accept=None):
    import mujoco
    qpos=np.asarray(qpos);dof=np.asarray(dof);local_point=np.zeros(3) if local_point is None else np.asarray(local_point)
    seeds=[] if seeds is None else [np.asarray(q).copy() for q in seeds]
    seeds += [np.array([0,1.8,1.7,1.4,0,0]),np.array([.7,1.8,2.,.8,0,0]),np.array([-.7,2.2,2.2,1.,0,0]),(lo+hi)/2]
    rng=np.random.default_rng(14001)
    while len(seeds)<attempts:seeds.append(rng.uniform(lo+.02,hi-.02))
    best=(float('inf'),None,None,None)
    for seed in seeds[:attempts]:
        q=np.clip(seed,lo,hi);previous=float('inf');stuck=0
        for _ in range(180):
            d.qpos[qpos]=q;mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d)
            r=d.xmat[body].reshape(3,3);point=d.xpos[body]+r@local_point;ep=np.asarray(position)-point
            quat=np.empty(4);er=np.empty(3);mujoco.mju_mat2Quat(quat,(rotation@r.T).ravel());mujoco.mju_quat2Vel(er,quat,1.)
            score=float(np.linalg.norm(ep)+.12*np.linalg.norm(er))
            if score<best[0]:best=(score,q.copy(),float(np.linalg.norm(ep)),float(np.linalg.norm(er)))
            if np.linalg.norm(ep)<.00035 and np.linalg.norm(er)<.004:
                if accept is None or accept(q):return q
                break
            stuck=stuck+1 if abs(previous-score)<1e-8 else 0;previous=score
            if stuck>15:break
            jp,jr=np.zeros((3,m.nv)),np.zeros((3,m.nv));mujoco.mj_jac(m,d,jp,jr,point,body)
            j=np.vstack((jp[:,dof],.16*jr[:,dof]));error=np.r_[ep,.16*er]
            dq=np.linalg.solve(j.T@j+2e-5*np.eye(6),j.T@error);dq*=min(1.,.14/max(np.max(np.abs(dq)),1e-9));q=np.clip(q+dq,lo,hi)
    raise RuntimeError(f'S1 pose IK unreachable:score={best[0]:.5f},pos={best[2]:.5f}m,rot={best[3]:.5f}rad,best_q={best[1].tolist()}')
