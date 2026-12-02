"""Independent camera FK and dense Cartesian-path checks for v17."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,mujoco
from joint_observer import JointSimulation,JointPlanner,JointController
from run_joint_benchmark import spec

def main():
    cfg=json.loads((ROOT/'calibrated_view_plan.json').read_text())['views'][0]
    sim=JointSimulation(cfg,'cube','o10mm_r3deg')
    try:
        sim.reset_trial(spec(2026112809),'t10mm_r3deg')
        p=JointPlanner(sim,[]);reference=mujoco.MjData(p.m);rng=np.random.default_rng(1730)
        largest=0.;movement=[]
        for i in range(100):
            q=sim.data.qpos.copy();q[:6]+=rng.uniform(-.015,.015,6);q[p.obs_qpos]+=rng.uniform(-.03,.03,6)
            p.d.qpos[:]=q;mujoco.mj_kinematics(p.m,p.d);mujoco.mj_camlight(p.m,p.d)
            reference.qpos[:]=q;mujoco.mj_forward(p.m,reference)
            largest=max(largest,float(np.max(np.abs(p.d.cam_xpos-reference.cam_xpos))),float(np.max(np.abs(p.d.cam_xmat-reference.cam_xmat))))
            np.testing.assert_allclose(p.d.cam_xpos,reference.cam_xpos,atol=1e-12)
            np.testing.assert_allclose(p.d.cam_xmat,reference.cam_xmat,atol=1e-12)
            movement.append(p.d.cam_xpos[p.camera].copy())
        assert np.linalg.norm(np.ptp(movement,axis=0))>.005
        p.sync_robot(sim);initial=p.d.qpos[:6].copy();start,rotation=p.tool();goal=start+[0,0,-.020]
        poses=p.descent_poses(initial,goal);assert poses is not None and len(poses)>=8
        xyz=[]
        for q in poses:
            reference.qpos[:]=sim.data.qpos;reference.qpos[:6]=q;mujoco.mj_forward(p.m,reference)
            from simulator import GRASP_LOCAL
            xyz.append(reference.xpos[p.link]+reference.xmat[p.link].reshape(3,3)@GRASP_LOCAL)
        xyz=np.asarray(xyz);assert np.linalg.norm(xyz[-1]-goal)<.0007
        max_step=float(np.max(np.linalg.norm(np.diff(xyz,axis=0),axis=1)));assert max_step<.004
        np.testing.assert_array_equal(p.d.qpos[:6],initial)
        # Final closure remains fail-closed for insufficient live-image quality.
        c=JointController('cube');c.state='APPROACH';c.yaw_locked=True;c.joint_yaw=.2
        o=dict(time=1.,tool=start,tool_yaw=.2,error=np.array([.001,0,0]),confidence=.69,yaw=.2,yaw_confidence=1.,view_moving=False)
        sim.recovery_hold=False;sim.planner_motion_waiting=False
        cmd=c.update(o,sim);assert not cmd['enabled'] and c.state=='RECOVER' and cmd['grip']==70.
        result=dict(passed=True,camera_fk_poses_checked=100,max_camera_frame_difference=largest,dense_final20mm_samples=len(poses),max_actual_cartesian_sample_gap_m=max_step,final_cartesian_error_m=float(np.linalg.norm(xyz[-1]-goal)),low_confidence_prevents_closure=True)
        (ROOT/'joint_planner_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
    finally:sim.close()

if __name__=='__main__':main()
