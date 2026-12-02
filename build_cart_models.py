"""Read-only cart snapshot -> dual S1 MJCF with actual mounts, cameras and mast."""
from pathlib import Path
import json,hashlib,struct,xml.etree.ElementTree as E
import numpy as np,mujoco
from s1_kinematics import rpy_to_R
from d405_sensor import SPEC,WIDTH,HEIGHT,K,BASELINE
ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'cart_config.json').read_text())
TASK_R=rpy_to_R([0,90,0]);TASK_Q=np.empty(4);mujoco.mju_mat2Quat(TASK_Q,TASK_R.ravel())
NATIVE={'base_link':'base_link',**{f'{i}_Link':f'link{i}' for i in range(1,6)},'6_Link':'link6_flange','7_1_Link':'link7','7_2_Link':'link8'}
def fmt(a):return ' '.join(f'{x:.15g}' for x in np.asarray(a).ravel())
def transform(o):
    t=np.eye(4)
    if o is not None:t[:3,3]=np.fromstring(o.get('xyz','0 0 0'),sep=' ');t[:3,:3]=rpy_to_R(np.degrees(np.fromstring(o.get('rpy','0 0 0'),sep=' ')))
    return t
def quat(r):q=np.empty(4);mujoco.mju_mat2Quat(q,r.ravel());return q
def main():
    snapshot=ROOT/'cart_inputs';meta=json.loads((snapshot/'source_manifest.json').read_text())
    for n,h in meta['sha256'].items():assert hashlib.sha256((snapshot/n).read_bytes()).hexdigest()==h,n
    u=E.parse(snapshot/'urdf/robot.urdf').getroot();links={l.get('name'):l for l in u.findall('link')};js={j.get('name'):j for j in u.findall('joint')};children={}
    for j in js.values():children.setdefault(j.find('parent').get('link'),[]).append(j)
    # Resolve fixed physical attachments from the cart snapshot, not old Piper offsets.
    t_g0=transform(js['left_sdk_g0_mount_joint'].find('origin'))
    t_tcp=t_g0@transform(js['left_tcp_joint'].find('origin'))@transform(js['left_grasp_center_joint'].find('origin'))
    task_t=t_tcp[:3,3]-TASK_R@np.array([0.,0.,.09])
    left_cam=t_g0@transform(js['left_d405_color_optical_frame_mount_joint'].find('origin'))
    right_cam=transform(js['right_d405_color_optical_frame_mount_joint'].find('origin'))
    cam_mounts={p:dict(t=TASK_R.T@(t[:3,3]-task_t),r=TASK_R.T@t[:3,:3]@np.diag([1.,-1.,-1.])) for p,t in [('',left_cam),('obs_',right_cam)]}
    lift_t=transform(js['lift_column_joint'].find('origin'))@transform(js['lift_joint'].find('origin'));lift_t[2,3]+=CFG['lift_extension_m']
    left=lift_t@transform(js['left_arm_mount_joint'].find('origin'));right=lift_t@transform(js['right_arm_mount_joint'].find('origin'));mid=(left[:3,3]+right[:3,3])/2;root_t=-mid
    assert abs(np.linalg.norm(left[:3,3]-right[:3,3])-.235)<1e-12
    mj=E.Element('mujoco',model='cart235_actual_urdf');E.SubElement(mj,'compiler',angle='radian',meshdir='../cart_inputs/meshes',fusestatic='false',inertiafromgeom='auto')
    E.SubElement(mj,'option',timestep='.002',integrator='implicitfast',cone='elliptic',impratio='10')
    asset=E.SubElement(mj,'asset');world=E.SubElement(mj,'worldbody');act=E.SubElement(mj,'actuator');tend=E.SubElement(mj,'tendon');eq=E.SubElement(mj,'equality');contact=E.SubElement(mj,'contact');meshes={};mapping={};exclusions=[]
    def geom(b,l,prefix):
        for kind in ['visual','collision']:
            e=l.find(kind)
            if e is None:continue
            src=e.find('geometry/mesh')
            if src is None:continue
            f=src.get('filename').split('/meshes/')[1]
            if f not in meshes:
                meshes[f]='mesh_'+str(len(meshes));meshfile=f
                raw=(snapshot/'meshes'/f).read_bytes();count=struct.unpack_from('<I',raw,80)[0]
                if count>200000:
                    target=ROOT/'models/cart_assets'/Path(f).with_suffix('.obj').name;target.parent.mkdir(exist_ok=True)
                    dt=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')]);vertices=np.frombuffer(raw,dt,count=count,offset=84)['v'].reshape(-1,3);unique,indices=np.unique(vertices,axis=0,return_inverse=True)
                    with target.open('w') as out:
                        for v in unique:out.write('v '+' '.join(format(float(x),'.9g') for x in v)+'\n')
                        for face in indices.reshape(-1,3)+1:out.write('f '+' '.join(str(x) for x in face)+'\n')
                    meshfile='../../models/cart_assets/'+target.name
                    print('Exact STL-to-OBJ conversion',f,count,'faces; no simplification',flush=True)
                E.SubElement(asset,'mesh',name=meshes[f],file=meshfile)
            t=transform(e.find('origin'));color=e.find('material/color');rgba=color.get('rgba') if color is not None else '.8 .82 .85 1'
            E.SubElement(b,'geom',name=prefix+'_'+kind,type='mesh',mesh=meshes[f],pos=fmt(t[:3,3]),quat=fmt(quat(t[:3,:3])),group='2' if kind=='visual' else '3',contype='0' if kind=='visual' else '1',conaffinity='0' if kind=='visual' else '1',density='0',rgba=rgba,friction='1.2 .02 .01',condim='4')
    def inertia(b,l):
        inert=l.find('inertial')
        if inert is None:return
        t=transform(inert.find('origin'));v=inert.find('inertia');ii=np.array([[float(v.get('ixx')),float(v.get('ixy')),float(v.get('ixz'))],[float(v.get('ixy')),float(v.get('iyy')),float(v.get('iyz'))],[float(v.get('ixz')),float(v.get('iyz')),float(v.get('izz'))]])
        ii=t[:3,:3]@ii@t[:3,:3].T;E.SubElement(b,'inertial',pos=fmt(t[:3,3]),mass=inert.find('mass').get('value'),fullinertia=fmt([ii[0,0],ii[1,1],ii[2,2],ii[0,1],ii[0,2],ii[1,2]]))
    def add_cart(parent,name,j=None):
        t=transform(j.find('origin') if j is not None else None)
        if j is None:t[:3,3]=root_t
        if j is not None and j.get('name')=='lift_joint':t[2,3]+=CFG['lift_extension_m']
        b=E.SubElement(parent,'body',name='cart_'+name,pos=fmt(t[:3,3]),quat=fmt(quat(t[:3,:3])));mapping[name]='cart_'+name;geom(b,links[name],'cart_'+name);inertia(b,links[name])
        for child in children.get(name,[]):
            ch=child.find('child').get('link')
            if ch.startswith(('left_','right_')) or 'optical' in ch:continue
            if ch in links:add_cart(b,ch,child)
        return b
    cart=add_cart(world,'base_link')
    # Arms remain top-level fixed mounts to retain the original joint vector layout.
    markers={'green':[.045,-.045,-.055],'blue':[.045,.045,-.055],'red':[-.047,-.03,-.085],'yellow':[-.047,.03,-.085],'lime':[0,-.093,-.075],'pink':[0,.093,-.075]}
    colors={'green':[.05,1,.12,1],'blue':[.08,.1,1,1],'red':[1,.03,.03,1],'yellow':[1,1,.03,1],'lime':[.75,1,.03,1],'pink':[1,.03,.48,1]}
    def arm(parent,native,side,prefix,j=None):
        suffix=native[len(side):];name=prefix+NATIVE[suffix];t=transform(j.find('origin') if j is not None else None)
        if j is None:t[:3,3]=(left if side=='left_' else right)[:3,3]-mid
        b=E.SubElement(parent,'body',name=name,pos=fmt(t[:3,3]),quat=fmt(quat(t[:3,:3])),gravcomp='1');mapping[native]=name;inertia(b,links[native]);geom(b,links[native],prefix+'s1_'+suffix)
        if j is not None and j.get('type')!='fixed':
            number=int(j.get('name')[len(side):].replace('joint',''));axis=np.fromstring(j.find('axis').get('xyz'),sep=' ');limit=j.find('limit');lo,hi=float(limit.get('lower')),float(limit.get('upper'))
            if number==8:axis=-axis;lo,hi=-hi,-lo
            E.SubElement(b,'joint',name=prefix+f'joint{number}',type='hinge' if number<=6 else 'slide',axis=fmt(axis),range=fmt([lo,hi]),limited='true',armature='.002' if number<=6 else '.0001',damping='.03',frictionloss='.02' if number<=6 else '0')
            if number<=6:
                force=float(limit.get('effort'));E.SubElement(act,'position',name=prefix+f'joint{number}',joint=prefix+f'joint{number}',kp='120' if number<=3 else '60',kv='10' if number<=3 else '5',ctrlrange=fmt([lo,hi]),ctrllimited='true',forcerange=fmt([-force,force]),forcelimited='true')
        if suffix=='6_Link':
            task=E.SubElement(b,'body',name=prefix+'link6',pos=fmt(task_t),quat=fmt(TASK_Q));c=cam_mounts[prefix];camera='observer' if prefix else 'wrist'
            for cname,dt in [(camera,np.zeros(3)),(camera+'_right',c['r'][:,0]*BASELINE)]:
                E.SubElement(task,'camera',name=cname,pos=fmt(c['t']+dt),quat=fmt(quat(c['r'])),resolution=f'{WIDTH} {HEIGHT}',sensorsize=fmt([WIDTH*1e-5,HEIGHT*1e-5]),focalpixel=fmt([K[0,0],K[1,1]]),principalpixel='0 0')
            E.SubElement(task,'geom',name=prefix+'d405_housing',type='box',size='.021 .021 .0115',pos=fmt(c['t']+c['r']@np.array([.009,0,.0078])),quat=fmt(quat(c['r'])),rgba='.15 .17 .20 1',mass='.06',group='0')
            if not prefix:
                for key,offset in markers.items():
                    gn='gripper_marker' if key=='green' else 'gripper_marker_blue' if key=='blue' else 'rigid_marker_'+key
                    E.SubElement(task,'geom',name=gn,type='sphere',pos=fmt(np.array([0,0,.09])+offset),size='.007',rgba=fmt(colors[key]),contype='0',conaffinity='0',density='0')
        for child in children.get(native,[]):
            ch=child.find('child').get('link')
            if ch[len(side):] in NATIVE:arm(b,ch,side,prefix,child)
    for side,prefix in [('left_',''),('right_','obs_')]:
        arm(world,side+'base_link',side,prefix)
        tn=E.SubElement(tend,'fixed',name=prefix+'split');E.SubElement(tn,'joint',joint=prefix+'joint7',coef='.5');E.SubElement(tn,'joint',joint=prefix+'joint8',coef='-.5')
        E.SubElement(eq,'joint',joint1=prefix+'joint7',joint2=prefix+'joint8',polycoef='0 -1 0 0 0',solref='.004 1')
        E.SubElement(act,'position',name=prefix+'gripper',tendon=prefix+'split',kp='600',kv='5',ctrlrange='0 .05',ctrllimited='true',forcerange='-6 6',forcelimited='true')
        # Permanent mechanical attachment only; the mast remains an obstacle.
        for a in [prefix+'base_link',prefix+'link1']:
            E.SubElement(contact,'exclude',body1=a,body2='cart_lift_carriage');exclusions.append([a,'cart_lift_carriage'])
        native_map={**NATIVE,'gripper_base':'link6_flange'}
        for x in E.parse(ROOT/'s1_inputs/urdf/S1_urdf.srdf').getroot().findall('disable_collisions'):
            a,c=prefix+native_map[x.get('link1')],prefix+native_map[x.get('link2')]
            if a!=c:E.SubElement(contact,'exclude',body1=a,body2=c)
    order=[f'{p}joint{i}' for p in ['', 'obs_'] for i in range(1,7)]
    order=[f'joint{i}' for i in range(1,7)]+['gripper']+[f'obs_joint{i}' for i in range(1,7)]+['obs_gripper'];aa={a.get('name'):a for a in list(act)}
    for a in list(act):act.remove(a)
    for name in order:act.append(aa[name])
    E.indent(mj);E.ElementTree(mj).write(ROOT/'models/s1_robot.xml',encoding='utf-8',xml_declaration=True)
    for shape in ['cuboid','cube','cylinder','capsule']:
        p=ROOT/f'models/active_{shape}.xml';tree=E.parse(p);scene=tree.getroot();scene.set('model','cart235_'+shape)
        table=scene.find('.//geom[@name="table"]');table.set('pos',fmt([CFG['table_front_edge_x_m']+.35,0,-.025]));table.set('size','.35 .45 .025')
        obj=scene.find('.//body[@name="cuboid"]');obj.set('pos',fmt([*CFG['target_center_xy_m'],.021]))

        for old_map in list(scene.find('visual').findall('map')):scene.find('visual').remove(old_map)
        E.SubElement(scene.find('visual'),'map',znear=str(.0065/1.4));scene.find('statistic').set('extent','1.4');scene.find('statistic').set('center','.1 0 -.05')
        # Background floor is below the wheels, computed from source CAD wheel bottom.

        for old_floor in list(scene.find('worldbody').findall('geom[@name="floor"]')):scene.find('worldbody').remove(old_floor)
        floor_z=root_t[2]-.087032-.076;E.SubElement(scene.find('worldbody'),'geom',name='floor',type='plane',pos=fmt([0,0,floor_z]),size='2 2 .01',rgba='.16 .19 .22 1')
        E.indent(scene);tree.write(p,encoding='utf-8',xml_declaration=True);m=mujoco.MjModel.from_xml_path(str(p));assert m.nq==23 and m.nu==14
    obs=cam_mounts['obs_'];profile=dict(robot='S1',camera_model='D405',K_render=K.tolist(),K_undistorted_native=K.tolist(),native_resolution=[WIDTH,HEIGHT],render_resolution=[WIDTH,HEIGHT],camera_link6_translation_m=obs['t'].tolist(),camera_link6_rotation_mujoco=obs['r'].tolist(),camera_link6_quaternion_wxyz=quat(obs['r']).tolist(),camera_housing_size_m=[.042,.042,.023],selection='Cart integrated URDF right D405 optical transform; copied without recalibration',assumption='Integrated cart calibration,not independently remeasured in this task',d405_specification=SPEC,source_urdf='cart_inputs/urdf/robot.urdf',task_translation_native_m=task_t.tolist(),task_rotation_native=TASK_R.tolist(),worker_grasp_point_native_m=t_tcp[:3,3].tolist(),base_spacing_m=.235)
    (ROOT/'measured_mount_profile.json').write_text(json.dumps(profile,indent=2))
    manifest=dict(source=meta,config=CFG,source_link_mapping=mapping,world_from_chassis_translation_m=root_t.tolist(),arm_bases_world_m={'left':(left[:3,3]-mid).tolist(),'right':(right[:3,3]-mid).tolist()},task_translation_native_m=task_t.tolist(),task_rotation_native=TASK_R.tolist(),worker_grasp_point_native_m=t_tcp[:3,3].tolist(),camera_mounts={p:dict(translation_task_m=c['t'].tolist(),rotation_task=c['r'].tolist()) for p,c in cam_mounts.items()},attachment_collision_exclusions=exclusions,collision_note='Source meshes rendered unchanged; MuJoCo convex hulls used for physical collision. Cart parked; lift locked at scenario height.')
    manifest['virtual_gripper_features_task_m']=markers
    manifest['visual_features_note']='Synthetic rigid colored features; green/blue moved to observer-facing palm side. Not source hardware fixtures.'
    (ROOT/'cart_model_manifest.json').write_text(json.dumps(manifest,indent=2));print('BUILT cart235; native TCP',t_tcp[:3,3].tolist(),'bases',manifest['arm_bases_world_m'],flush=True)
if __name__=='__main__':main()
