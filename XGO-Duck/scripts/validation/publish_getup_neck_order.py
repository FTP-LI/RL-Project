"""Publish verified neck-response numbers and one reproducible beginner exercise."""
import json
from analyze_getup_neck_order import KEY,ROOT,OUT,read
from publish_getup_release_turn import section

def publish():
    v=read(OUT/'verification.json');p=ROOT/'project.json';project=read(p)
    node=project['goal_execution'][KEY];base='records/reports/getup-neck-order/'
    summary=f"从第100步同一快照运行三组，各896例。候选在60ms将颈部俯仰目标提高0.10rad，维持20ms。{v['exposed']}例收到改动，固定8例中触发{len(v['fixed_exposed'])}例、共同恢复{len(v['recovered'])}例。"
    summary+='两种统计口径下的四姿态通过率'+('均保持。' if v['maintained'] else '有分项低于原控制。')
    summary+=('已达到续训门槛。' if v['eligible'] else 'PPO更新0次。')
    table=['| 场景 | 分支 | 60ms目标(rad) | 80ms颈速(rad/s) | 终点躯干转正速度(°/s) | 左脚累计外倾角冲量(N·m·s) |','| --- | --- | ---: | ---: | ---: | ---: |']
    mom=read(OUT/'formal-momentum.json')
    for w,row in v['cases'].items():
        for j,(r,label) in enumerate(zip(('original-first','original-repeat','neck-pitch-candidate'),('原控制一','原控制二','候选'))):
            table.append(f"| {w} | {label} | {row['target60'][j]:.4f} | {row['speed80'][j]:+.3f} | {mom[r][w]['speed_deg_s'][0][0]:+.2f} | {row['outward_impulse'][j]:.5f} |")
    body=summary+' 累计外倾角冲量逐2ms累加左脚的外倾分量，297累计到140ms，677累计到208ms；正向转正的力矩不计入此列。表中躯干转速的负号表示仍在向外倒。\n\n'+'\n'.join(table)+'\n\n'
    for w,c in v['cases'].items():
        def explain(evt,up,down):
            if evt is None:return '观察窗内未连续3帧越过两遍原控制'
            return f"{evt['ms']}ms开始"+(up if evt['sign']>0 else down)
        body+=f"案例{w}的候选颈速{explain(c['speed_onset'],'高于两遍原控制','低于两遍原控制')}；左脚外倾力矩{explain(c['left_outward_onset'],'比两遍原控制大','比两遍原控制小')}。\n\n"
    lines=['| 口径 | 姿态 | 原控制一 | 原控制二 | 候选 |','| --- | --- | ---: | ---: | ---: |']
    for basis,label in [('requested','请求姿态'),('actual','实际落地姿态')]:
        for pose,name in zip(('prone','supine','left-side','right-side'),('俯卧','仰卧','左侧卧','右侧卧')):
            lines.append('| '+' | '.join([label,name]+[f'{n}/{d}' for n,d in v['rates'][basis][pose]])+' |')
    body+='各格为规定时间内站稳数／该姿态场景数。固定案例须在两遍原控制均未恢复而在候选中恢复。\n\n'+'\n'.join(lines)+'\n\n[正式逐例核验](verification.json) · [正式逐2ms轨迹](formal-series.json) · [关键慢放](neck-order.mp4) · [角动量与转速分解](formal-momentum.json)'
    body+='\n\n297的候选在82ms已经出现−1.178N·m左脚力矩，两遍原控制此帧均为0。随后从84ms开始，候选虽短暂减轻外倾力矩，累计到140ms仍比两遍原控制多0.00074、0.00101N·m·s。677在208ms累计外倾角冲量略小，届时躯干仍较两遍原控制更快外倒。因此两个场景各自的局部减载都不足以解释最终站稳。下一处可复查297在80–84ms的左脚间隙、落地速度及接触力臂，解释候选为何提前接地。[逐时刻累计差](impulse-followup.json)'
    section(OUT/'README.md','同快照对照结果',body,False)
    effect='297与677的候选颈速分别从72、74ms开始高于两遍原控制。297提前至82ms出现左脚外倾力矩，到140ms的外倒速度增至120.01°/s；677累计左脚外倾角冲量略小，但到208ms仍以115.18°/s外倒。'
    title='颈部指令、颈速与左脚外倾力矩'
    section(ROOT/'docs/current_goal.md',title,summary+' 接续点是297在80–84ms提前出现的左脚接触。 [阶段报告](../'+base+'README.md)')
    section(ROOT/'records/training-current.md',title,summary+effect+' [修改与效果](reports/getup-neck-order/README.md) · [慢放](reports/getup-neck-order/neck-order.mp4)')
    section(ROOT/'docs/reports/development_report.md',title,'释放时成功例的颈部目标先降低，297配对在14ms、677配对在12ms出现实际颈速差，左脚外倾力矩的差异分别在84ms和86–100ms出现。60ms时，两对成功例同时请求更大的颈部目标。\n\n'+summary+effect+' [正式对照结果](../../'+base+'README.md) · [动手复查](../training/getup_learning_path.md)\n\n![颈速与左脚外倾力矩](../../'+base+'neck-order.jpg)\n\n<video controls preload="none" src="../../'+base+'neck-order.mp4"></video>')
    guide=ROOT/'docs/training/getup_learning_path.md';old=guide.read_text(encoding='utf-8-sig')
    ev=read(OUT/'formal-events.json')['original-first']['297']['1.0']
    t1=ev['neck_slower_signed'];t2=ev['left_outward_smaller']
    both=read(OUT/'formal-intervals.json')['original-first']['297']['left_first_both_outward_ms']
    rows=read(OUT/'formal-series.json')['original-first']['297'];one=rows[t1//2-1];two=rows[t2//2-1]
    guide.write_text(old.split('\n',1)[0]+f'''

## 动手看一例：颈部先动，还是左脚先变？

在Windows上用VS Code打开XGO-Duck文件夹。这次只看视频上排的两个机器人：最左边是困难例297，最右边是成功例798。中间两列留到最后再看。

**第一步，先猜。** 打开[颈部与左脚的50倍慢放](../../{base}neck-order.mp4)。视频底部的毫秒数是仿真时钟。在{t1}ms附近暂停，看两端“颈转速”的读数，再看左脚力矩。颈转速的单位是rad/s；左脚力矩的负号表示地面的作用使机身向外倒。

**第二步，自己查同一遍数据。** 在VS Code选择“终端→新建终端”，选PowerShell，复制以下三行。每对数字先读297，再读798。`target`是策略希望颈部达到的角度，`speed`是关节实际转速，`left_moment`是左脚相对整机质心产生的力矩。

```powershell
$t = Get-Content 'records/reports/getup-neck-order/formal-series.json' -Raw | ConvertFrom-Json
$pair = $t.'original-first'.'297'
$pair | Where-Object {{ $_.ms -in 2,{t1},{t2} }} | Format-Table ms,command_ms,target,speed,left_moment -AutoSize
```

**第三步，核对答案。** 2ms那一行的`command_ms=0`，表示目标在释放时就已发出。到{t1}ms，两者的颈速分别为{one['speed'][0]:.3f}、{one['speed'][1]:.3f}rad/s。到{t2}ms，两者的左脚力矩分别为{two['left_moment'][0]:+.3f}、{two['left_moment'][1]:+.3f}N·m。正式判据要求差异持续3帧；想复查，就在命令里再加上相应时刻之后的2ms和4ms。你现在可以从数字独立判断哪个先变了。如果还想排除“一边的左脚刚好没有产生外倾力矩”的情况，再看{both}ms：这是两边左脚力矩都为负且差异持续3帧的首次读数。

**最后看候选。** 回到视频第三列，看60ms之后颈部目标和实际速度。再打开[对照评分表](../../{base}README.md)，核对这一次有没有新增站稳的固定案例。局部动作和最终站稳各有自己的读数。

'''+old[old.index('## 想自己训练时'):],encoding='utf8')
    node.update(stage_report=base+'README.md',video=base+'neck-order.mp4',verification=base+'verification.json',common_recovered=v['recovered'])
    if not v['eligible']:node['ppo_updates']=0
    p.write_text(json.dumps(project,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    home=ROOT/'README.md';text=home.read_text(encoding='utf8')
    i=text.index('| 了解当前做到哪里');j=text.index('| 找官方模型',i)
    home.write_text(text[:i]+'| 了解当前做到哪里 | '+summary+' [当前目标与验收条件](docs/current_goal.md) |\n| 看修改产生了什么效果 | [颈部指令、颈速与左脚外倾力矩的先后]('+base+'README.md) · [关键慢放]('+base+'neck-order.mp4) · [动手复查](docs/training/getup_learning_path.md) |\n'+text[j:],encoding='utf8')
if __name__=='__main__':publish()

