"""Publish the verified release experiment to the existing reports and learning path."""
from pathlib import Path
import json
from analyze_getup_release_turn import ROOT,OUT,read,sha

def section(path, title, body, prepend=True):
    text=path.read_text(encoding='utf-8-sig')
    tag='## '+title+'\n'
    if tag in text:
        start=text.index(tag)
        end=text.find('\n## ',start+len(tag))
        text=text[:start]+(text[end+1:] if end>=0 else '')
    block=tag+'\n'+body.strip()+'\n'
    if prepend:
        heading,rest=text.split('\n',1)
        text=heading+'\n\n'+block+'\n'+rest.lstrip()
    else:text=text.rstrip()+'\n\n'+block
    path.write_text(text,encoding='utf8')

def publish():
    v=read(OUT/'verification.json')
    projectpath=ROOT/'project.json';project=read(projectpath)
    node=project['goal_execution']['getup_release_turn']
    roles=('original-first','original-repeat','release-head-roll')
    verdict=f"固定8例共同恢复{len(v['recovered'])}例，按请求姿态与实际落地姿态统计的四项通过率"+('均保持。' if v['maintained'] else '有分项下降。')
    decision='符合续训准入。' if v['eligible'] else '本阶段PPO更新0次。'
    summary=f"第100步恢复同一快照，三组各896例。本轮只将释放首步的头横滚目标增加0.04rad、持续20ms。候选在{v['exposed_world_count']}例中实际施加，覆盖固定案例中的{len(v['exposed_fixed'])}例。"+verdict+decision
    lines=['| 场景 | 分支 | 首步目标(rad) | 20ms实测头横滚(rad) | 240ms转正速度(°/s) | 第122步倾角(°) |','| --- | --- | ---: | ---: | ---: | ---: |']
    for w in ('297','677'):
        for role,name in zip(roles,('原控制一','原控制二','候选')):
            a=v['series'][role][w]
            lines.append(f"| {w} | {name} | {a['release_target']:.5f} | {a['head_roll_20ms']:.5f} | {a['240']['turn_deg_s']:.2f} | {a['tilt_control122']:.2f} |")
    lines+=['','| 统计口径 | 姿态 | 原控制一 | 原控制二 | 候选 |','| --- | --- | ---: | ---: | ---: |']
    for k,label in [('requested','请求姿态'),('actual','实际落地姿态')]:
        for pose,name in zip(('prone','supine','left-side','right-side'),('俯卧','仰卧','左侧卧','右侧卧')):
            values=v['rates'][k][pose]
            lines.append('| '+' | '.join([label,name]+[f'{n}/{d}' for n,d in values])+' |')
    changes=[]
    for w in ('297','677'):
        x,y,c=[v['series'][r][w] for r in roles]
        delta=c['tilt_control122']-x['tilt_control122']
        spread=abs(x['tilt_control122']-y['tilt_control122'])
        changes.append(f"第122步，案例{w}的候选倾角相对第一遍原控制变化{delta:+.2f}°，两遍原控制相差{spread:.2f}°")
    mechanism='；'.join(changes)+'。倾角减小表示该时刻更接近直立。'
    body=summary+' 固定8例中的实际触发编号为'+ '、'.join(map(str,v['exposed_fixed']))+'。下表通过数为在规定时间内完成持续站稳的场景数。\n\n'+'\n'.join(lines)
    body+='\n\n'+mechanism+'\n\n[逐2ms关键动作慢放](support-at-release.mp4) · [从释放到转正的完整对照](getup-comparison.mp4) · [核验数据](verification.json) · [逐例评分](analysis.json)'
    body+='\n\n**继续追踪转正前的反向倾倒**\n\n再检查倾角优势首次连续20ms超过1°的时刻，297与798在140ms、677与344在208ms达到该条件，两遍原控制均复现。当时两对成功例也还在远离直立，但向外倾倒得较慢。第一遍原控制中，140ms的速度为−99.4与−75.8°/s，208ms为−116.5与−78.6°/s。下一轮优先核对140ms与208ms之前，接触点相对质心的位置、接触力方向和躯干角动量，区分支点改变与关节动作的贡献。[连续倾角优势的逐项读数](tilt-lead.json) · [复查代码](../../../scripts/validation/audit_getup_release_tilt_lead.py)'
    section(OUT/'README.md','同快照对照结果',body,False)
    head='释放首步的头部支撑与转正'
    intro='以第100步释放为零点，两对成功例在34–40ms出现短时转正速度优势，头部受力，双脚载荷为零。228–240ms才出现持续20ms的速度优势，此时头部和左脚共同承重。提高速度差阈值会改变344的短时事件，持续20ms的结论在三档阈值下均复现。'
    rootrel='records/reports/getup-release-turn/'
    section(ROOT/'docs/reports/development_report.md',head,intro+'\n\n'+summary+f' [阶段结果与分姿态评分](../../{rootrel}README.md) · [复查步骤](../training/getup_learning_path.md)\n\n![释放后240ms的支撑](../../{rootrel}support-at-release.jpg)\n\n<video controls preload="none" src="../../{rootrel}support-at-release.mp4"></video>\n\n<video controls preload="none" src="../../{rootrel}getup-comparison.mp4"></video>')
    section(ROOT/'records/training-current.md',head,summary+' [关键慢放](reports/getup-release-turn/support-at-release.mp4) · [修改、效果与评分](reports/getup-release-turn/README.md)')
    section(ROOT/'docs/current_goal.md','起身释放后的头部支撑与持续转正',summary+f' 下一阶段复查140ms与208ms前向外倾倒逐渐减慢的原因。[阶段证据](../{rootrel}README.md)')
    section(ROOT/'docs/training/getup_learning_path.md','自己复查释放时的支撑',f'''在[关键动作慢放](../../{rootrel}support-at-release.mp4)中，最右列是同姿态成功例，上排看297与798，下排看677与344。先停在34ms和40ms，读出头、左脚和右脚的载荷，再跳到230ms和240ms，看哪只脚开始共同承重。单位为倍体重。短片将两个时间窗分段并排播放，底部显示各帧的实际时刻。

在XGO-Duck目录打开VS Code终端，运行以下PowerShell命令。第一次读数来自改动前的配对轨迹，第二次比较来自第100步快照的两个原控制与候选。

```powershell
$d = 'records/reports/getup-release-turn'
$a = Get-Content "$d/alignment.json" -Raw | ConvertFrom-Json
$a.roles.'original-first'.'297'.events.early_10
$a.roles.'original-first'.'677'.events.sustained_10
$v = Get-Content "$d/verification.json" -Raw | ConvertFrom-Json
$v.series.'original-first'.'297'
$v.series.'original-repeat'.'297'
$v.series.'release-head-roll'.'297'
$v.rates.requested
$v.rates.actual
```

用20ms实测关节角检查指令是否转化为动作，用第122步倾角检查动作是否改善了转正，再看固定8例和双口径通过数。对照表和复查结论见[阶段报告](../../{rootrel}README.md)。''')
    node.update(stage_report=rootrel+'README.md',video=rootrel+'support-at-release.mp4',verification=rootrel+'verification.json',common_recovered=v['recovered'])
    if not v['eligible']:node['ppo_updates']=0
    projectpath.write_text(json.dumps(project,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
if __name__=='__main__':publish()

