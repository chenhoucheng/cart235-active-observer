"""Generate measured relative-cue figures, saved-state replay and a fresh online run.

The 156-trial controller/model files are never edited. Camera images feed the
same observe_pose/update calls; annotations read those outputs without re-detecting.
"""
import argparse,csv,hashlib,json,os,subprocess,zipfile
from pathlib import Path
import cv2,numpy as np
from active_sim import ActiveSimulation
from active_controller import ActiveController
from calibration import WorkerCalibration
from relative_geometry import JointFrameGeometry,json_value
from relation_overlay import annotate,scene_context,text
from simulator import mujoco

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'relationship_delivery'

def open_video(path,width,height,fps=10):
    return subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24',
                             '-s',f'{width}x{height}','-r',str(fps),'-i','-','-an','-c:v','libx264',
                             '-threads','1','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)

def video_frame(sim,record,caption):
    frame=np.zeros((720,1600,3),dtype=np.uint8);frame[:]=[30,22,14]
    frame[:480,:640]=cv2.resize(scene_context(sim.render('overview'),record,sim.kind),(640,480))
    frame[:,640:]=annotate(sim.last_rgb,record,sim.spots,caption)
    f=record['frames']
    lines=['Known base poses + measured robot joints',
           'Bo -> Eo -> C: observer forward kinematics',
           'Bw -> Ew -> G: worker forward kinematics',
           'Visual pT_C - pG_C -> rotate into Bw',
           'gFK_Bw (mm): '+str(np.round(record['pG_FK_Bw']*1000,1).tolist()),
           'h_grasp_Bw: '+('unavailable' if record['landing_hint_Bw'] is None else str(np.round(record['landing_hint_Bw']*1000,1).tolist())),
           f"Camera FK consistency: {record['camera_chain_error']:.1e}",
           'C axes: right / down / forward']
    for i,line in enumerate(lines):text(frame,line,(12,507+27*i),scale=.47)
    return frame

def scalar_row(record):
    row={k:record[k] for k in ['time','state','view_deg','target_conf','gripper_conf','pose_source','camera_chain_error','grasp_chain_error_m']}
    for key in ['pT_C','pG_visual_C','pG_FK_Bw','pT_visual_Bw','pG_visual_Bw','delta_C','error_Bw_nominal','error_Bw_control','landing_hint_Bw','phase_goal_Bw','command_velocity_Bw','next_step_Bw']:
        values=record.get(key)
        suffix='_mps' if key=='command_velocity_Bw' else '_m'
        for j,axis in enumerate('xyz'):row[key+'_'+axis+suffix]=None if values is None else float(values[j])
    row['distance_mm']=None if record['delta_C'] is None else float(np.linalg.norm(record['delta_C'])*1000)
    for key in ['uvT','uvG']:
        for j,axis in enumerate('uv'):row[key+'_'+axis]=None if record[key] is None else float(record[key][j])
    return row

def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def saved_case(kind,scenario='clear',angle=60,video=False):
    ident=f'{scenario}_t20mm_r5deg_{kind}_{angle}_s0_pose_active'
    folder=ROOT/'formal_v2/trials'/ident
    summary=json.loads((folder/'summary.json').read_text())
    rows=list(csv.DictReader((folder/'trajectory.csv').open()))
    states=np.load(folder/'states.npz')['qpos']
    close=next(i for i,r in enumerate(rows) if r['state']=='CLOSE')
    cue=next(i for i,r in enumerate(rows) if r['state']=='APPROACH' and r['servo_error_m'] and .025<=float(r['servo_error_m'])<=.055)
    sim=ActiveSimulation(kind=kind,azimuth=angle,xy=summary['xy'],yaw=summary['yaw'],scenario=scenario,
                         calibration=WorkerCalibration.from_seed(summary['profile'],0))
    geometry=JointFrameGeometry(sim);pictures={};snapshots={};records=[];max_error=0.;writer=None
    if video:writer=open_video(OUT/'relationship_occlusion_replay.mp4',1600,720)
    try:
        for i,row in enumerate(rows if video else rows[:close+1]):
            # Saved-state replay is visualization, never a new physics trial.
            sim.data.qpos[:]=states[i];sim.data.time=float(row['time'])
            mujoco.mj_forward(sim.model,sim.data)
            ob=sim.observe_pose()
            command={'velocity':np.array([float(row['command_v'+axis]) for axis in 'xyz']),
                     'enabled':row['worker_enabled']=='1'}
            record=geometry.measure(sim,ob,row['state'],command)
            records.append(scalar_row(record))
            if ob['error'] is not None and row['servo_error_m']:
                max_error=max(max_error,abs(np.linalg.norm(ob['error'])-float(row['servo_error_m'])))
            if i in [cue,close]:
                name='cue' if i==cue else 'pregrasp'
                pictures[name]=annotate(sim.last_rgb,record,sim.spots,f"{kind} | {'Observer-frame cue' if i==cue else 'Pre-grasp: first CLOSE frame'}")
                prefix=kind if scenario=='clear' else f'{kind}_{scenario}_{angle}'
                cv2.imwrite(str(OUT/f'{prefix}_{name}.png'),pictures[name])
                snapshots[name]=json_value(record)
                if i==cue:pictures['scene']=scene_context(sim.render('overview'),record,kind)
            if writer and i%2==0:
                writer.stdin.write(video_frame(sim,record,'Saved-state re-render | synchronized visual/FK relations').tobytes())
        # Legacy snapshots pair post-integration qpos with the previous 2ms
        # pose cache. Report the re-render difference rather than claim equality.
    finally:
        if writer:
            writer.stdin.close()
            if writer.wait()!=0:raise RuntimeError('Replay video encoding failed')
        sim.close()
    write_csv(OUT/f'{kind}_{scenario}_{angle}_relations.csv',records)
    (OUT/f'{kind}_{scenario}_{angle}_keyframes.json').write_text(json.dumps(snapshots,indent=2))
    return pictures,dict(id=ident,max_replayed_servo_difference_m=float(max_error),original_physical_success=summary['success'])

def gallery():
    # Lossless image grid; no plotting-library dependency in the simulation venv.
    margin,gap,top,bottom=80,12,145,105
    width=margin+3*960+2*gap
    height=top+3*720+2*gap+bottom
    figure=np.full((height,width,3),255,dtype=np.uint8)
    def centered(label,y,center,scale):
        size=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,scale,2)[0]
        cv2.putText(figure,label,(int(center-size[0]/2),y),cv2.FONT_HERSHEY_SIMPLEX,scale,(25,30,35),2,cv2.LINE_AA)
    centered('Observer-guided grasp: gripper / target relative geometry',45,width/2,1.35)
    for j,title in enumerate(['Scene context','Observer-frame cue','Pre-grasp state']):
        centered(title,115,margin+j*(960+gap)+480,1.2)
    checks=[]
    for i,kind in enumerate(['cuboid','cube','cylinder']):
        pictures,check=saved_case(kind);checks.append(check)
        for j,name in enumerate(['scene','cue','pregrasp']):
            x,y=margin+j*(960+gap),top+i*(720+gap)
            figure[y:y+720,x:x+960]=pictures[name]
        label=np.full((70,720,3),255,dtype=np.uint8)
        size=cv2.getTextSize(kind.capitalize(),cv2.FONT_HERSHEY_SIMPLEX,1.25,2)[0]
        cv2.putText(label,kind.capitalize(),((720-size[0])//2,45),cv2.FONT_HERSHEY_SIMPLEX,1.25,(25,30,35),2,cv2.LINE_AA)
        label=cv2.rotate(label,cv2.ROTATE_90_COUNTERCLOCKWISE)
        y=top+i*(720+gap);figure[y:y+720,3:73]=label
    centered('Yellow: visual gripper-to-target cue. Orange A/B: FK jaw points and midpoint. Cyan: updated grasp aim.',height-65,width/2,.76)
    centered('Known base poses + wrist camera mount + joint angles. RGB-D marker sensing; no object truth used for annotations.',height-28,width/2,.72)
    cv2.imwrite(str(OUT/'paper_style_relationships.png'),figure)
    return checks

def live():
    """Same initial conditions/control law, with image and FK caches synchronized."""
    ident='clear_t20mm_r5deg_cuboid_60_s0_pose_active'
    ref=ROOT/'formal_v2/trials'/ident
    summary=json.loads((ref/'summary.json').read_text())
    reference=np.load(ref/'states.npz')['qpos']
    ref_rows=list(csv.DictReader((ref/'trajectory.csv').open()))
    sim=ActiveSimulation(kind='cuboid',azimuth=60,xy=summary['xy'],yaw=summary['yaw'],scenario='clear',
                         calibration=WorkerCalibration.from_seed('t20mm_r5deg',0))
    controller=ActiveController('pose_active',60);geometry=JointFrameGeometry(sim)
    writer=open_video(OUT/'relationship_online_control.mp4',1600,720)
    records=[];hold=[];states=[];max_q=0.;max_v=0.;chain_errors=[];grasp_errors=[];control_errors=[]
    try:
        for i in range(500):
            # A normal mj_step integrates qpos after updating position caches.
            # Refresh without integrating time, so image and encoder FK agree.
            mujoco.mj_forward(sim.model,sim.data)
            ob=sim.observe_pose();command=controller.update(ob,sim);metrics=sim.evaluate()
            if metrics['unsafe_contacts'] or metrics['cross_arm_contacts']:
                controller.transition('FAILED',ob['time']);command['enabled']=False;command['velocity'][:]=0
            record=geometry.measure(sim,ob,controller.state,command)
            chain_errors.append(record['camera_chain_error'])
            grasp_errors.append(record['grasp_chain_error_m'])
            if 'controller_error_consistency_m' in record:control_errors.append(record['controller_error_consistency_m'])
            records.append(scalar_row(record));states.append(sim.data.qpos.copy())
            if i<len(reference):
                max_q=max(max_q,float(np.max(np.abs(sim.data.qpos-reference[i]))))
                oldv=np.array([float(ref_rows[i]['command_v'+a]) for a in 'xyz'])
                max_v=max(max_v,float(np.max(np.abs(command['velocity']-oldv))))
            if controller.state=='HOLD':hold.append(metrics)
            if i%2==0:writer.stdin.write(video_frame(sim,record,'Online simulation | same 20 Hz visual controller').tobytes())
            if controller.state in ['DONE','FAILED']:break
            sim.advance_pose(command)
        success=controller.state=='DONE' and len(hold)>=15 and all(m['object_height']>.085 for m in hold) and sum(m['bilateral_contact'] for m in hold)>=.8*len(hold)
        assert max(chain_errors)<1e-10 and max(grasp_errors)<1e-10 and max(control_errors)<1e-10
        assert success,'Fresh physical grasp did not pass original lift-and-hold criterion'
    finally:
        writer.stdin.close()
        if writer.wait()!=0:raise RuntimeError('Online video encoding failed')
        sim.close()
    write_csv(OUT/'online_relations_20hz.csv',records)
    np.savez_compressed(OUT/'online_physics_states.npz',qpos=np.array(states),dt=.05)
    return dict(physical_success=bool(success),hold_samples=len(hold),samples=len(states),
                max_joint_state_difference_from_legacy_async_run=max_q,max_command_velocity_difference_from_legacy_async_run=max_v,
                max_camera_fk_chain_error=max(chain_errors),max_grasp_fk_chain_error_m=max(grasp_errors),
                max_controller_error_consistency_m=max(control_errors),image_and_joint_fk_synchronized=True,
                legacy_trial_for_comparison=ident)

def rerender_online():
    """Update labels using saved SYNCHRONIZED online data; no repeat physics run."""
    rows=list(csv.DictReader((OUT/'online_relations_20hz.csv').open()))
    states=np.load(OUT/'online_physics_states.npz')['qpos']
    s=json.loads((ROOT/'formal_v2/trials/clear_t20mm_r5deg_cuboid_60_s0_pose_active/summary.json').read_text())
    sim=ActiveSimulation(kind='cuboid',azimuth=60,xy=s['xy'],yaw=s['yaw'],scenario='clear',
                         calibration=WorkerCalibration.from_seed('t20mm_r5deg',0))
    geometry=JointFrameGeometry(sim);writer=open_video(OUT/'relationship_online_control.mp4',1600,720);difference=0.
    try:
        for i,row in enumerate(rows):
            sim.data.qpos[:]=states[i];sim.data.time=float(row['time']);mujoco.mj_forward(sim.model,sim.data)
            ob=sim.observe_pose()
            command={'velocity':np.array([float(row.get('command_velocity_Bw_'+a+'_mps',row.get('command_velocity_Bw_'+a+'_m'))) for a in 'xyz']),'enabled':True}
            record=geometry.measure(sim,ob,row['state'],command)
            assert (record['delta_C'] is None)==(not row['delta_C_x_m']),'Replay visibility differs'
            if record['delta_C'] is not None and row['delta_C_x_m']:
                previous=np.array([float(row['delta_C_'+a+'_m']) for a in 'xyz'])
                difference=max(difference,float(np.linalg.norm(record['delta_C']-previous)))
            if i%2==0:writer.stdin.write(video_frame(sim,record,'Recorded online run | synchronized 20 Hz measurements').tobytes())
        assert difference<1e-8,difference
    finally:
        writer.stdin.close()
        if writer.wait()!=0:raise RuntimeError('Online replay encoding failed')
        sim.close()
    for row in rows:
        for axis in 'xyz':
            old='command_velocity_Bw_'+axis+'_m'
            if old in row:row['command_velocity_Bw_'+axis+'_mps']=row.pop(old)
        if row['state'] not in ['ALIGN_ABOVE','APPROACH']:
            for axis in 'xyz':row['phase_goal_Bw_'+axis+'_m']=''
    write_csv(OUT/'online_relations_20hz.csv',rows)
    return difference

def package():
    archive=OUT/'complete_project_with_relations.zip'
    old=ROOT/'formal_v2/delivery/active_observer_grasp_v3_full.zip'
    import shutil
    shutil.copy2(old,archive)
    with zipfile.ZipFile(archive,'a',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in ['relative_geometry.py','relation_overlay.py','render_relationships.py','test_relationships.py','check_fk_timing.py','audit_relationships.py','夹爪目标关系说明.md']:
            z.write(ROOT/name,'active_observer_grasp_v3/'+name)
        for file in OUT.iterdir():
            if file.is_file() and file.name not in ['complete_project_with_relations.zip','MANIFEST.json']:
                z.write(file,'active_observer_grasp_v3/relationship_delivery/'+file.name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        count=len(z.namelist())
    manifest=[dict(file=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
              for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='MANIFEST.json']
    (OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
    print('Archive CRC passed',count,'members',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--package-only',action='store_true');p.add_argument('--skip-package',action='store_true');p.add_argument('--rerender-only',action='store_true');args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    import shutil
    shutil.copy2(ROOT/'夹爪目标关系说明.md',OUT/'夹爪目标关系说明.md')
    if not args.package_only:
        validation=json.loads((OUT/'validation.json').read_text()) if args.rerender_only else {}
        validation['gallery_replay']=gallery()
        _,replay_check=saved_case('cuboid','occluded',50,True)
        validation['occluded_replay']=replay_check
        if args.rerender_only:validation['online_replay_max_visual_difference_m']=rerender_online()
        else:validation['fresh_online_control']=live()
        for video in OUT.glob('*.mp4'):subprocess.run(['ffmpeg','-v','error','-i',str(video),'-f','null','-'],check=True)
        validation['video_decode_passed']=True
        (OUT/'validation.json').write_text(json.dumps(validation,indent=2))
        print(json.dumps(validation,indent=2),flush=True)
    if not args.skip_package:package()
