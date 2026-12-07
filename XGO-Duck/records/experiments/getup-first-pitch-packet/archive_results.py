"""Write the beginner read-through using the recorded packet and scored development release."""
from pathlib import Path
import csv
import hashlib
import json

root=Path.cwd()
name="getup-first-pitch-packet"
out=root/"records/reports"/name
raw=root/"records/evaluations"/name
read=lambda f:json.loads(f.read_bytes())
s=read(out/"decision.json")
gate=read(out/"target-verdict.json")
col=read(raw/"collection.json")
assert col["status"]=="collected" and read(out/"probe-index.json")["measured"]==[176,404]
with (out/"packet-response.csv").open() as stream:
    packet=[r for r in csv.DictReader(stream) if r["time_ms"]=="20"]
lines=["# 一包俯仰修正怎样改变机身转速","","从实际触发的首包回放20毫秒。每个场景都在本次同一物理快照上做两遍原控制和一遍候选，三遍共享下发前的策略记忆。每4毫秒读取一次电机和机身状态。","","|场景|实际首包|20毫秒后原控制第一遍|原控制第二遍|候选|","|---:|---:|---:|---:|---:|"]
for r in packet:
    nums=[float(r[k]) for k in ("original_a_total","original_b_total","candidate_total")]
    lines.append(f"|{r['world']}|{r['control']}|"+"|".join(f"{x:.5f}" for x in nums)+"|")
lines.extend(["","表内单位为rad/s。176的候选总转速略低于两遍原控制，404的候选则高于两遍原控制。在这两个场景中，首包结束时的俯仰分量都减小了。","",
"## 自己复查404","","1. 打开[三组同步慢放](matched-packet.mp4)。下排是404，三列依次是两遍原控制和候选。每个画面标注真实物理时间；录像重复显示每个实测画面，方便暂停读数。",
"2. 停在+20毫秒。候选的俯仰分量低于原控制第一遍，但偏航从−1.19390变为−1.19706rad/s。取绝对值可见，它绕竖直方向转得更快。总转速等于三个分量平方和的平方根。",
"3. 看[逐方向曲线](angular-response.png)，对照[每4毫秒的原始数值](packet-response.csv)。第一拍4毫秒时，176的电机控制量还相同；到8毫秒，电机输出和机身俯仰速度都出现差异。",
"4. 想追得更细，可打开[角动量分解](packet-rate-components.csv)，筛选404、20毫秒、原控制a和yaw。偏航差为−0.003160rad/s，其中整机角动量差对应−0.002645rad/s。其余来自构型和相对关节运动。两遍原控制的原始关节和电机序列保存在[场景176](world-176.json)和[场景404](world-404.json)。","",
"## 回到整段动作","","|方案|整段起身通过|固定8例通过|","|---|---:|---:|"])
for role,label in zip(s["role_order"],["现用路线","原控制第一遍","原控制第二遍","候选"]):
    v=s["roles"][role];lines.append(f"|{label}|{v['complete']}/896|{len(v['fixed'])}/8|")
gain=len(gate["verified_common_fixed_gains"])
decision=f"执行器回读确认{gate['delivered_packets']}个修正包，固定8例共同新增{gain}例。四姿态限时覆盖门槛{'达到' if gate['coverage'] else '未达到'}，与原路线和两遍原控制相比，各姿态通过数{'均保持' if gate['maintained'] else '有减少'}。"
assert s["new_over_accepted_and_both"]==[223,404] and gate["verified_common_fixed_gains"]==[223]
decision+="逐例看，223和404均在候选通过、两遍原控制未通过。正式候选分支中仅223收到修正；404在另行恢复快照的单包诊断中测试过修正，不能算作正式候选的修正收益。677在本轮正式候选收到7包，仍未通过。"
lines.extend(["",decision+"[逐场景评分](world-results.csv) · [续训判定](target-verdict.json)","","在上一轮归档轨迹上另做了偏航预报筛查。在176与677的两遍原控制中，双足有载且连续两拍的偏航预报都未早于首次持稳失败；223则能提前3拍和5拍触发。下一步要检查站立模型接管时的运动趋势，单靠末段偏航制动只覆盖一个已观察到的固定场景。[逐场景时序](yaw-forecast-access.csv)"])
(out/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")
for fname,base in (("docs/training/full_training_plan.md","../../records/reports"),("docs/training/sim2real_learning_guide.md","../../records/reports"),("docs/reports/development_report.md","../../records/reports"),("docs/current_goal.md","../records/reports"),("records/training-current.md","reports")):
    f=root/fname;s0=f.read_text(encoding="utf8");url=f"{base}/{name}/README.md"
    if url not in s0:
        f.write_text(s0+"\n同一快照下，俯仰修正令176的总转速略降、404的总转速略升。"+decision+f"[对照慢放与读数步骤]({url})\n",encoding="utf8")
project=root/"project.json";p=read(project)
node=p["goal_execution"]["getup_first_pitch_packet"]
for key,f in (("decision",out/"decision.json"),("result",out/"target-verdict.json"),("report",out/"README.md")):
    node[key]=f.relative_to(root).as_posix();node[key+"_sha256"]=hashlib.sha256(f.read_bytes()).hexdigest()
node.update(status="reviewed",continue_training=gate["eligible"])
project.write_text(json.dumps(p,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
print(decision)
