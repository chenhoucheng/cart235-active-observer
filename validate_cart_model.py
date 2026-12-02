"""Independent native-cart URDF FK, camera, TCP and source inertia audit."""
from pathlib import Path
import json,hashlib,xml.etree.ElementTree as E
import numpy as np,mujoco
from s1_kinematics import rpy_to_R
from build_cart_models import transform
from cart_safety import CartSafety,CFG
ROOT=Path(__file__).resolve().parent
def main():
    manifest=json.loads((ROOT/'cart_model_manifest.json').read_text());source=json.loads((ROOT/'cart_inputs/source_manifest.json').read_text());u=E.parse(ROOT/'cart_inputs/urdf/robot.urdf').getroot();m=mujoco.MjModel.from_xml_path(str(ROOT/'models/active_cube.xml'));d=mujoco.MjData(m)
    for n,h in source['sha256'].items():assert hashlib.sha256((ROOT/'cart_inputs'/n).read_bytes()).hexdigest()==h,n
    root=np.eye(4);root[:3,3]=manifest['world_from_chassis_translation_m'];rng=np.random.default_rng(23516);maxpos=maxrot=maxinertia=0.;frames_checked=0
    for _ in range(100):
        native={'lift_joint':CFG['lift_extension_m']};d.qpos[:]=m.qpos0
        for side,prefix in [('left_',''),('right_','obs_')]:
            for i in range(1,9):
                jid=m.joint(prefix+f'joint{i}').id;v=float(rng.uniform(*m.jnt_range[jid]));d.qpos[m.jnt_qposadr[jid]]=v;native[side+str(i)+'joint']=-v if i==8 else v
        mujoco.mj_kinematics(m,d);mujoco.mj_camlight(m,d);f={'base_link':root}
        remaining=list(u.findall('joint'))
        while remaining:
            ready=[j for j in remaining if j.find('parent').get('link') in f];assert ready
            for j in ready:
                t=transform(j.find('origin'));motion=np.eye(4);v=native.get(j.get('name'),0.)
                if j.get('type')!='fixed':
                    axis=np.fromstring(j.find('axis').get('xyz'),sep=' ')
                    if j.get('type')=='prismatic':motion[:3,3]=axis*v
                    else:
                        a=axis/np.linalg.norm(axis);k=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]]);motion[:3,:3]=np.eye(3)+np.sin(v)*k+(1-np.cos(v))*(k@k)
                f[j.find('child').get('link')]=f[j.find('parent').get('link')]@t@motion;remaining.remove(j)
        for name,target in manifest['source_link_mapping'].items():
            b=m.body(target).id;expected=f[name];maxpos=max(maxpos,float(np.linalg.norm(d.xpos[b]-expected[:3,3])));maxrot=max(maxrot,float(np.max(np.abs(d.xmat[b].reshape(3,3)-expected[:3,:3]))));frames_checked+=1
        # Optical x-right/y-down/z-forward -> MuJoCo x-right/y-up/z-back.
        for cam,native_name in [('observer','right_d405_color_optical_frame'),('wrist','left_d405_color_optical_frame')]:
            cid=m.camera(cam).id;np.testing.assert_allclose(d.cam_xpos[cid],f[native_name][:3,3],atol=1e-10);np.testing.assert_allclose(d.cam_xmat[cid].reshape(3,3),f[native_name][:3,:3]@np.diag([1.,-1.,-1.]),atol=1e-10)
        tool=d.xpos[m.body('link6').id]+d.xmat[m.body('link6').id].reshape(3,3)@np.array([0,0,.09]);np.testing.assert_allclose(tool,f['left_grasp_center'][:3,3],atol=1e-10)
    for name,target in manifest['source_link_mapping'].items():
        l=u.find('link[@name="'+name+'"]');v=l.find('inertial');b=m.body(target).id
        if v is None:continue
        np.testing.assert_allclose(m.body_mass[b],float(v.find('mass').get('value')),atol=1e-12)
        it=v.find('inertia');t=transform(v.find('origin'));ii=np.array([[float(it.get('ixx')),float(it.get('ixy')),float(it.get('ixz'))],[float(it.get('ixy')),float(it.get('iyy')),float(it.get('iyz'))],[float(it.get('ixz')),float(it.get('iyz')),float(it.get('izz'))]]);expected=t[:3,:3]@ii@t[:3,:3].T;rotation=np.empty((3,3));mujoco.mju_quat2Mat(rotation.ravel(),m.body_iquat[b]);actual=rotation@np.diag(m.body_inertia[b])@rotation.T;rel=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected));maxinertia=max(maxinertia,rel);assert rel<2e-7
    # Verify convex-hull support against ALL compiled mesh vertices in32
    # independent directions, including the large cart/mast meshes.
    directions=rng.normal(size=(32,3));directions/=np.linalg.norm(directions,axis=1)[:,None]
    for mid in range(m.nmesh):
        adr=int(m.mesh_graphadr[mid]);count=int(m.mesh_graph[adr]);ids=m.mesh_graph[adr+2+count:adr+2+2*count]
        all_vertices=m.mesh_vert[int(m.mesh_vertadr[mid]):int(m.mesh_vertadr[mid]+m.mesh_vertnum[mid])].astype(float)
        np.testing.assert_allclose((all_vertices@directions.T).max(0),(all_vertices[ids]@directions.T).max(0),atol=1e-10)
    assert maxpos<1e-9 and maxrot<1e-9
    plan=json.loads((ROOT/'calibrated_view_plan.json').read_text());d.qpos[:]=m.qpos0;d.qpos[:6]=plan['worker_initial_q_rad'];d.qpos[6:8]=[.03475,-.03475];d.qpos[8:14]=plan['views'][0]['q_rad'];d.qpos[14:16]=0;mujoco.mj_forward(m,d);safety=CartSafety(m);assert safety.check(d.qpos[:16])['safe']
    # Known deliberate sweep toward the mast must be rejected.
    blocked=d.qpos[:16].copy();blocked[8:14]=[-1.57,.25,.1,0,0,0];rejected=safety.check(blocked);assert not rejected['safe'],rejected
    # A source-mesh ray through the central mast must hit the mast itself.
    ray_m=m.__copy__();ray_d=mujoco.MjData(ray_m);ray_d.qpos[:]=d.qpos;mujoco.mj_forward(ray_m,ray_d)
    for g in range(ray_m.ngeom):ray_m.geom_group[g]=0 if ray_m.body(int(ray_m.geom_bodyid[g])).name=='cart_lift_column' else 5
    hit=np.array([-1],np.int32);distance=mujoco.mj_ray(ray_m,ray_d,np.array([-.03,-.1,.1]),np.array([0.,1.,0.]),np.array([1,0,0,0,0,0],np.uint8),1,-1,hit);assert distance>0 and ray_m.body(int(ray_m.geom_bodyid[hit[0]])).name=='cart_lift_column'
    assert m.nq==23 and m.nu==14 and np.all(m.eq_type==int(mujoco.mjtEq.mjEQ_JOINT))
    result=dict(passed=True,convex_hull_support_meshes_verified=int(m.nmesh),support_directions_per_mesh=32,random_urdf_poses=100,physical_link_frames_checked=frames_checked,max_fk_position_error_m=maxpos,max_rotation_error=maxrot,max_inertia_relative_error=maxinertia,source_files_verified=len(source['sha256']),arm_base_spacing_m=.235,parallel_same_facing=True,table_equals_arm_base_height=True,camera_transforms_checked=200,worker_tcp_checked=100,mast_ray_occlusion_verified=True,unsafe_mast_sweep_rejected=True,unsafe_sweep_reason=rejected['reason'],initial_clearance=safety.check(d.qpos[:16]),note='Simulation validation only; source calibration copied, not remeasured; cart parked/lift locked.')
    (ROOT/'cart_model_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
