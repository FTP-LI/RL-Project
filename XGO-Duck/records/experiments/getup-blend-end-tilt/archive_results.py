from pathlib import Path
import csv
import hashlib
import json

root=Path.cwd()
name="getup-blend-end-tilt"
out=root/"records/reports"/name
read=lambda p:json.loads(p.read_bytes())
gate=read(out/"target-verdict.json")
score=read(out/"decision.json")
video=read(out/"video-index.json")
with (out/"entry-timing.csv").open() as f: entries=list(csv.DictReader(f))
candidate=score["role_order"][-1]
delayed=[r for r in entries if r["role"]==candidate and int(r["withheld"])>0]
lines=["# 延后站立接管能否改善起身","","场景先满足原来的双脚承重、站高、转速和倾角要求，候选再用当前重力观测与三轴角速度外推0.50秒。预测接管结束时倾角超过15°，就暂时保持起身控制。所有场景遵循同一条规则。","",
"|方案|整段通过|固定8例通过|固定通过编号|","|---|---:|---:|---|"]
for role,label in zip(score["role_order"],["现用路线","原控制第一遍","原控制第二遍","候选"]):
    item=score["roles"][role]
    lines.append(f"|{label}|{item['complete']}/896|{len(item['fixed'])}/8|"+", ".join(map(str,item['fixed']))+"|")
gain=gate["verified_common_fixed_gains"]
decision=f"共延后{gate['delayed_packets']}个控制包，{len(gate['changed_worlds'])}个场景的目标发生可回读的改变。固定8例共同新增{len(gain)}例"+("（"+", ".join(map(str,gain))+"）" if gain else "")+"。"
decision+="请求姿态与实际落地姿态的限时通过率"+("均达到95%。" if gate["coverage"] else "存在低于95%的姿态。")
decision+=("各姿态限时通过数保持。" if gate["maintained"] else "有姿态的限时通过数低于对照。")
lines.extend(["",decision,"","## 逐例复查","",
"1. 打开[同步慢放](handoff.mp4)。每一行对应一个场景，每一列对应一个控制分支。状态编号相同表示同一控制时刻。Standing handoff started从0变1表示开始切换。",
"2. 在[接管时序表](entry-timing.csv)按world和role筛选。first_eligible是首次满足原条件的控制拍，first_handoff是实际开始切换的控制拍。相减再乘20毫秒，可得到该分支的等待时间。",
"3. 在[执行器目标差](withheld-targets.csv)找到同一拍。target_change_rad比较继续起身时的实际下发值和按原规则当场立刻接管会下发的值。再到[逐场景评分](world-results.csv)查看限时起身、末段持稳和滚翻准入。",
"4. 打开[实测倾角和转速曲线](entry-response.png)。竖点线标出每组接管时刻，横虚线是原有倾角或角速度上限。先读实际动作，再与当时的预报相比。","",
"|延后场景|首次可接管|实际接管|等待时间（毫秒）|最大目标改变量（rad）|候选整段通过|","|---:|---:|---:|---:|---:|---:|"])
for r in delayed:
    lines.append(f"|{r['world']}|{r['first_eligible']}|{r['first_handoff'] or '窗口内未接管'}|{r['delay_ms'] or '—'}|{float(r['max_change_rad']):.5f}|{r['complete']}|")
lines.extend(["","## 四姿态限时起身","","|口径|姿态|候选|原控制第一遍|原控制第二遍|现用路线|","|---|---|---:|---:|---:|---:|"])
a,b,c,e=score["role_order"]
for basis,label in (("requested","请求"),("actual","实际落地")):
    for pose,rate in score["roles"][e]["rates"][basis].items():
        counts=[score["roles"][r]["rates"][basis][pose]["timely"] for r in (e,b,c,a)]
        lines.append("|"+label+"|"+pose+"|"+"|".join(str(n)+"/"+str(rate["total"]) for n in counts)+"|")
lines.extend(["","[正式评分和续训判定](target-verdict.json)。首轮在读取参考路径时因变量重名中断；修正后从同一协议完整重跑，表内数据均取自完成的采样。"])
if not delayed:
    maximum=max(float(r["first_predicted_tilt_deg"]) for r in entries if r["role"]==candidate and r["first_predicted_tilt_deg"])
    lines.extend(["",f"候选首次接管时最大的预测倾角为{maximum:.3f}°，低于15°。本轮没有一次接管被延后，下列录像用于核对原规则在这些状态下何时接管，本次不能据此判断延后接管本身有没有用。"])
lines.extend(["","## 起身通过以后还要观察什么","","按连续路线的实际分组重算，候选在站立指令分组有127/128例已完成起身并获准进入滚翻，在左平移分组有126/128例。对应的后续指令门槛均为122/128。这些是滚翻前的数据；下一次在线连续路线要从真实跌倒释放起步，接着计分滚翻、落地和指令执行。[按场景与指令复算](route-entry-headroom.csv)","",
"在三组开发释放的58条首拍交接记录中，将相对继续起身控制的关节目标差乘以当前关节速度、逐关节求和，只有3条记录为正，均来自677。这是指令方向的指标，实际机械功率还需要电机力矩。它只圈出了一个固定场景。[首拍方向与后续速度](first-target-direction.csv)"])
(out/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")
for fname,base in (("docs/training/full_training_plan.md","../../records/reports"),("docs/training/sim2real_learning_guide.md","../../records/reports"),("docs/reports/development_report.md","../../records/reports"),("docs/current_goal.md","../records/reports"),("records/training-current.md","reports")):
    p=root/fname;text=p.read_text(encoding="utf8");url=f"{base}/{name}/README.md"
    if url not in text:
        p.write_text(text+"\n站立接管末端倾角复验完成。"+decision+f"[观察接管时刻与动作结果]({url})\n",encoding="utf8")
p=root/"project.json";v=read(p);node=v["goal_execution"]["getup_blend_end_tilt"]
for key,file in (("decision",out/"decision.json"),("result",out/"target-verdict.json"),("report",out/"README.md")):
    node[key]=file.relative_to(root).as_posix()
    node[key+"_sha256"]=hashlib.sha256(file.read_bytes()).hexdigest()
node.update(status="reviewed",continue_training=gate["eligible"])
p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
print(decision)
