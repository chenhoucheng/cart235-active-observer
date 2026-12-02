"""Recount physical outcomes and paired inputs without importing the simulator."""
from pathlib import Path
import argparse,collections,hashlib,json,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def wilson(k,n):
    z=1.959963984540054;den=1+z*z/n;mid=(k/n+z*z/(2*n))/den
    half=z*math.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/den
    return [mid-half,mid+half]

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='joint_compare_results');p.add_argument('--formal',action='store_true');a=p.parse_args()
    out=ROOT/a.out;protocol=json.loads((out/'protocol.json').read_text());rows=[]
    for n,h in protocol['source_sha256'].items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h,n
    if a.formal:assert not protocol['pilot'] and protocol['n']==50 and protocol['seed_base']==2026113000 and len(protocol['groups'])==8
    for f in sorted((out/'trials').glob('*/summary.json')):
        s=json.loads(f.read_text());assert s['failure']!='runtime_error' and s['view']=='e30' and s['opening_mm']==0
        assert s['cart_config']['base_spacing_m']==.235 and s['cart_config']['table_height_relative_to_arm_base_m']==0
        assert s['pipeline']==('cart235_s1_d405_v17' if s['policy']=='optimized' else 'cart235_s1_d405_v16')
        with np.load(f.parent/'trace.npz') as z:
            trace=z['trace'];q=z['qpos'];ix={v:i for i,v in enumerate(z['columns'].tolist())}
            assert 0<len(trace)<=500 and q.shape==(len(trace),23) and np.isfinite(q).all()
            np.testing.assert_allclose(trace[:,ix['object_height_m']],q[:,18],atol=1e-12)
            hold=trace[trace[:,ix['state']]==5]
            passed=int(trace[-1,ix['state']])==6 and len(hold)>=15 and np.all(hold[:,ix['object_height_m']]>.085) and np.mean(hold[:,ix['bilateral_contact']])>=.8 and not s['collision']
            assert bool(passed)==s['success'],s['id']
            assert not np.any((trace[:,ix['view_moving']]>0)&(trace[:,ix['worker_enabled']]>0))
            assert np.max(np.abs(q[:,14]-q[:,15]))<.0002
        sample=protocol['samples'][s['index']]
        assert s['seed']==sample['seed'] and s['xy']==sample['xy'] and s['yaw']==sample['yaw']
        assert len(s['observer_events'])<=6
        for tr,r in [(s['calibration_translation_m'],s['calibration_rotation']),(s['observer_error_translation_E_m'],s['observer_error_rotation_E'])]:
            angle=np.degrees(np.arccos(np.clip((np.trace(r)-1)/2,-1,1)))
            np.testing.assert_allclose([np.linalg.norm(tr)*1000,angle],[10,3],atol=3e-6)
        if s['success']:assert s['minimum_column_clearance_m']>=.015-1e-8 and s['minimum_cross_arm_clearance_m']>=.005-1e-8
        rows.append(s)
    expected=sum(g['n'] for g in protocol['groups']);assert len(rows)==expected
    assert len({s['id'] for s in rows})==expected
    policies={}
    for policy in sorted({s['policy'] for s in rows}):
        v=[s for s in rows if s['policy']==policy];k=sum(s['success'] for s in v);byshape={}
        for shape in ['cuboid','cube','cylinder','capsule']:
            w=[s for s in v if s['shape']==shape];success=sum(s['success'] for s in w)
            if a.formal:assert len(w)==50 and {s['index'] for s in w}==set(range(50))
            byshape[shape]=dict(n=len(w),success=success,rate=success/len(w),wilson95=wilson(success,len(w)),failures=dict(collections.Counter(s['failure'] for s in w if s['failure'])))
        policies[policy]=dict(n=len(v),success=k,rate=k/len(v),per_shape=byshape,
            failures=dict(collections.Counter(s['failure'] for s in v if s['failure'])),mean_sim_seconds=float(np.mean([s['sim_seconds'] for s in v])),
            mean_view_requests=float(np.mean([len(s['observer_events']) for s in v])),min_success_mast_bound_m=min(s['minimum_column_clearance_m'] for s in v if s['success']),min_success_cross_bound_m=min(s['minimum_cross_arm_clearance_m'] for s in v if s['success']))
    pairs=[]
    if set(policies)=={'baseline','optimized'}:
        mapping={(s['shape'],s['index'],s['policy']):s for s in rows}
        for key,b in mapping.items():
            shape,i,policy=key
            if policy!='baseline':continue
            o=mapping[shape,i,'optimized']
            for k in ['seed','xy','yaw','calibration_translation_m','calibration_rotation','observer_error_translation_E_m','observer_error_rotation_E']:
                np.testing.assert_array_equal(b[k],o[k])
            pairs.append(dict(shape=shape,index=i,baseline=b['success'],optimized=o['success']))
        rescue=sum(not r['baseline'] and r['optimized'] for r in pairs);loss=sum(r['baseline'] and not r['optimized'] for r in pairs);discord=rescue+loss
        exact=min(1.,2*sum(math.comb(discord,k) for k in range(min(rescue,loss)+1))/2**discord) if discord else 1.
        paired=dict(n=len(pairs),rescued=rescue,regressed=loss,net_gain=rescue-loss,percentage_point_gain=100*(rescue-loss)/len(pairs),mcnemar_exact_two_sided_p=exact,mcnemar_caveat='Pooled pairs share seeds across shapes; independence assumption may fail. Use seed-cluster gain interval.',pairs=pairs)
        indices=sorted({r['index'] for r in pairs})
        gains=np.array([np.mean([int(r['optimized'])-int(r['baseline']) for r in pairs if r['index']==i]) for i in indices])
        rng=np.random.default_rng(173030);boot=rng.choice(gains,size=(20000,len(gains)),replace=True).mean(1)*100
        paired['seed_cluster_bootstrap_gain_pp95']=np.percentile(boot,[2.5,97.5]).tolist()
        paired['bootstrap_definition']='20000 resamples of seed clusters,all4shapes kept together; RNG173030; approximate percentile interval.'
    else:paired=None
    report=dict(passed=True,formal=a.formal,trials=len(rows),policies=policies,paired=paired,frozen_source_files_checked=len(protocol['source_sha256']),criteria='25s;3mm/4liveframes;105mm lift command;1sHOLD;>=15HOLD;COM>.085m;bilateral>=80%;15mm mast/5mm cross-arm.',physical_success_independently_recounted=True)
    (out/'physical_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
