"""Paired held-out success comparison and transparent physical failure report."""
from pathlib import Path
import json,html,collections,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'joint_compare_results'
NAMES={'cuboid':'长方体','cube':'正方体','cylinder':'圆柱体','capsule':'胶囊体'}

def main():
    a=json.loads((OUT/'physical_audit.json').read_text());r=json.loads((OUT/'clearance_replay_audit.json').read_text())
    assert a['passed'] and a['formal'] and a['trials']==400 and r['passed'] and r['trials']==400
    b=a['policies']['baseline'];o=a['policies']['optimized'];pair=a['paired'];media=OUT/'media';media.mkdir(exist_ok=True)
    if (ROOT/'joint_before_after.png').exists():shutil.copy2(ROOT/'joint_before_after.png',media/'joint_before_after.png')
    font=FontProperties(fname='/usr/share/fonts/truetype/arphic/ukai.ttc');x=np.arange(4);fig,ax=plt.subplots(figsize=(10,5.4))
    for shift,key,color,label in [(-.19,'baseline','#8c9ca4','Baseline v16'),(.19,'optimized','#248e87','Joint observer v17')]:
        vals=a['policies'][key]['per_shape'];rates=np.array([vals[s]['rate']*100 for s in NAMES]);ci=np.array([vals[s]['wilson95'] for s in NAMES])*100
        ax.bar(x+shift,rates,.36,color=color,label=label);ax.errorbar(x+shift,rates,yerr=np.maximum(0,np.vstack([rates-ci[:,0],ci[:,1]-rates])),fmt='none',ecolor='#263b46',capsize=4)
        for i,s in enumerate(NAMES):ax.text(x[i]+shift,max(rates[i],ci[i,1])+2,f'{vals[s]["success"]}/50',ha='center',fontsize=10)
    ax.set_xticks(x,[NAMES[s] for s in NAMES],fontproperties=font,fontsize=13);ax.set_ylim(0,116);ax.set_yticks(range(0,101,20));ax.set_ylabel('Physical success (%)');ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2);ax.legend(loc='lower right')
    ax.set_title(f'Paired held-out trials: baseline {b["success"]}/200 vs optimized {o["success"]}/200\n235mm mounts; mast included; both10mm/3deg;25s cap; Wilson95% intervals',fontsize=11);fig.tight_layout();fig.savefig(media/'joint_success_comparison.png',dpi=160);plt.close(fig)
    summaries=[json.loads(f.read_text()) for f in (OUT/'trials').glob('*/summary.json')]
    failures=[]
    for s in summaries:
        if s['success']:continue
        with np.load(OUT/'trials'/s['id']/'trace.npz') as z:
            t=z['trace'];ix={v:i for i,v in enumerate(z['columns'].tolist())};close=np.flatnonzero(t[:,ix['state']]==3)
            recover=float(np.sum(t[:,ix['state']]==2)*.05)
        failures.append(dict(id=s['id'],policy=s['policy'],shape=s['shape'],index=s['index'],failure=s['failure'],close_elapsed_s=float(t[close[0],0]-t[0,0]) if len(close) else None,recover_seconds=recover,view_requests=len(s['observer_events']),joint_choices=s.get('recovery_diagnostics',{}).get('joint_grasp_choices',[]),guard_events=s['cart_guard_events'],column_bound_mm=1000*s['minimum_column_clearance_m'],cross_bound_mm=1000*s['minimum_cross_arm_clearance_m']))
    selected=[c for s in summaries if s['policy']=='optimized' for c in s['recovery_diagnostics'].get('joint_grasp_choices',[]) if c['selected']]
    changed=sum(abs(c['yaw_offset_deg'])>5 for c in selected)
    lines=['小车235mm双S1联合观察/抓取方向优化（v17，2026-11-30）','',
        '正式独立新样本：4种形状×50种子×2策略，共400次新物理仿真；开发回归另计。',
        f'旧策略{b["success"]}/200（{b["rate"]*100:.1f}%），新策略{o["success"]}/200（{o["rate"]*100:.1f}%），差值{pair["percentage_point_gain"]:+.1f}个百分点。',
        f'配对救回{pair["rescued"]}次、退化{pair["regressed"]}次，净增加{pair["net_gain"]}次；按50个种子分组bootstrap的提升95%近似区间为[{pair["seed_cluster_bootstrap_gain_pp95"][0]:.1f},{pair["seed_cluster_bootstrap_gain_pp95"][1]:.1f}]个百分点。',
        '两策略使用相同的2026113000至2026113049种子、物体XY/偏航、两臂标定误差方向；这批种子未用于开发调参。原v16的179/200（89.5%）来自另一批样本，只作历史参考。','']
    for s in NAMES:lines.append(f'{NAMES[s]}：旧{b["per_shape"][s]["success"]}/50（{b["per_shape"][s]["rate"]*100:.1f}%）→新{o["per_shape"][s]["success"]}/50（{o["per_shape"][s]["rate"]*100:.1f}%）。')
    lines += ['', '实现与保持条件：',
        '1. 候选同时检查目标及夹爪可定位性；换位后连续3帧实际图像验证，失败位置及附近暂时排除。',
        '2. 末段按3mm以内名义间隔预测，详细评分覆盖全部姿态；取消接近6mm时跳过观察调整。',
        '3. 在下降前联合选择抓取方向和局部观察位。正方体比较90°等价方向；长方体最大32°偏转仍适配70mm开口；胶囊体允许更多可夹持方向；圆柱体沿用原方向。',
        f'正式新策略中，联合选择成功生成{len(selected)}次，选择偏转超过5°的有{changed}次。这里只统计决策，不等同于物理抓取成功次数。',
        '左抓取、右观察；同向并排235mm；桌面与臂基座原点等高；初始俯视30°，观察爪闭合；两臂误差各10mm/3°。',
        '整车几何、目标形状/质量/摩擦、夹爪力、相机、视觉特征、25s预算、6次换位限制及物理成功判据保持相同。',
        '闭爪门槛为视觉3mm/连续4帧，抬升指令105mm，保持1s；成功需DONE、>=15个HOLD记录、质心始终>85mm、双侧夹持接触>=80%，没有对象绑定。',
        '观察位保持初始位置45mm/旋转20°局部范围；相机运动时抓取臂暂停，继续下降需当前图像支持。',
        '', '独立复核：',
        f'400条轨迹的物理成功均已从原始记录重新判断；另重放{r["recorded_states_replayed"]}个已保存状态，成功轨迹间隙违规为{r["successful_trajectories_with_margin_violation"]}。',
        f'新策略成功轨迹最小柱体间隙下界{o["min_success_mast_bound_m"]*1000:.3f}mm、双臂间隙下界{o["min_success_cross_bound_m"]*1000:.3f}mm；门槛为15mm和5mm。',
        '间隙下界不是精确最近距离。独立回放覆盖20Hz保存状态，物理接触按500Hz积分；离散检查不是连续时间安全证明。',
        '相机候选FK另有100组与完整MuJoCo正运动学对照，最后20mm采样和低置信度禁止闭爪检查通过。',
        '',f'旧策略失败：{b["failures"]}。',f'新策略失败：{o["failures"]}。','']
    for f in failures:
        if f['policy']=='optimized':lines.append(f'{NAMES[f["shape"]]} #{f["index"]}：{f["failure"]}；恢复{f["recover_seconds"]:.2f}s，换位请求{f["view_requests"]}次；柱/双臂间隙下界{f["column_bound_mm"]:.3f}/{f["cross_bound_mm"]:.3f}mm。')
    diagnostic_path=OUT/'optimized_failure_diagnostics.json'
    if diagnostic_path.exists():
        lines += ['', '剩余失败的具体诊断：']
        for f in json.loads(diagnostic_path.read_text()):
            err=f['last_pregrasp_visual_error_vector_m'];millimeters=None if err is None else float(np.linalg.norm(err)*1000)
            lines.append(f'{NAMES[f["shape"]]} #{f["index"]}：原始{f["recorded_visual_frames"]}帧中，目标特征不足{f["recorded_frames_with_insufficient_target_features"]}帧、夹爪刚性特征不足{f["recorded_frames_with_insufficient_gripper_inliers"]}帧；预抓取对位状态{f["state_seconds"]["0"]:.2f}s，恢复状态{f["state_seconds"]["2"]:.2f}s；最紧的关节为第{f["limiting_worker_joint"]}关节，末帧距控制器关节边界{f["last_min_joint_limit_margin_rad"]:.7f}rad。')
            if millimeters is not None:lines.append(f'末帧保存姿态的诊断重渲染给出的预抓取视觉残差约{millimeters:.1f}mm，轴向误差约{f["last_axis_error_deg"]:.1f}°；重渲染噪声与原始帧不同，不作为原始误差精确值。')
        lines.append('这些记录提示：可见性较好的抓取方向仍可能把腕部推近关节边界，影响对位收敛或夹爪特征稳定性。后续优先在联合评分加入关节余量和实际有界伺服收敛检查；本轮保持冻结算法，将这类案例如实计为失败。')
    lines += ['', '结果范围与后续：',
        '这是同一仿真模型下两种策略的配对比较，不能据此分离三项改动各自的贡献；需要单项消融才能归因。圆柱体当前只要求一个目标特征，其他形状至少两个，因此形状间成功率还受观测条件影响。',
        '若仍有视觉超时，优先检查目标与夹爪特征的实际可观测性及恢复后再丢失的位置；若有保持失败，检查偏转抓取的接触分布。不能通过放宽成功判据把失败计成功。',
        '本轮为离线仿真，没有向真机发送动作。升降量400.4404mm来自缓存，手眼采用整车已集成结果，未重新实测；合成RGBD特征、理想重力补偿和接触摩擦均有简化。',
        '标定误差施加于估计变换，共同平移可在同相机相对位置作差中抵消，不代表真实TCP/关节零偏的全部影响。20Hz是仿真步频，规划同步计算，未证明真机实时性。',
        '真机前需实测升降/桌面/手眼和装配，补齐线缆与夹具，并核对时延、实际间隙和低速轨迹。',
        '', '工程、400次原始轨迹、回放、审计和视频均随本报告交付；复现入口见README。']
    (OUT/'联合优化仿真报告.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
    (OUT/'failure_analysis.json').write_text(json.dumps(dict(failures=failures,paired=pair),ensure_ascii=False,indent=2))
    page='<meta charset="utf-8"><title>235mm双S1联合优化</title><style>body{font:17px system-ui;line-height:1.65;max-width:1200px;margin:28px auto;padding:0 20px;color:#183f48}img,video{max-width:100%}table{border-collapse:collapse}td,th{padding:10px;border:1px solid #bbc}</style><h1>小车235mm双S1联合观察与抓取方向优化</h1>'
    for line in lines[:7]:page+='<p>'+html.escape(line)+'</p>'
    page+='<table><tr><th>物体</th><th>旧策略</th><th>新策略</th></tr>'
    for shape in NAMES:page+=f'<tr><td>{NAMES[shape]}</td><td>{b["per_shape"][shape]["success"]}/50</td><td>{o["per_shape"][shape]["success"]}/50</td></tr>'
    page+='</table><img src="media/joint_success_comparison.png">'
    if (media/'joint_before_after.png').exists():page+='<h2>开发回归示例：同一种子优化前后</h2><p>这是原旧失败样本的诊断重渲染，不计入上方正式新样本成功率。</p><img src="media/joint_before_after.png">'
    page+='<h2>整车布局</h2><img src="media/cart235_layout.png"><h2>新策略实际轨迹回放</h2><video controls preload="metadata" src="media/cart235_four_shapes_success.mp4"></video><img src="media/cart235_four_shapes.png">'
    if any(f['policy']=='optimized' for f in failures):page+='<h2>新策略失败案例</h2><video controls preload="metadata" src="media/cart235_failure.mp4"></video>'
    for line in lines[12:]:
        if line:page+='<p>'+html.escape(line)+'</p>'
    (OUT/'联合优化仿真报告.html').write_text(page,encoding='utf-8');print(json.dumps(dict(baseline=b['success'],optimized=o['success'],paired_gain=pair['percentage_point_gain']),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
