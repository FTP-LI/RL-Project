"""Build the beginner example from scored world rows and independently decoded video."""
from pathlib import Path
import csv
import hashlib
import json
import shutil

root = Path(__file__).absolute().parents[3]
stage = "getup-pitch-hold-development"
out = root/"records/reports"/stage
raw = root/"records/evaluations"/stage
read = lambda p: json.loads(p.read_bytes())
score = read(out/"decision.json")
gate = read(out/"target-verdict.json")
video = read(out/"video-check.json")
assert hashlib.sha256((out/"same-start.mp4").read_bytes()).hexdigest() == video["sha256"]
assert hashlib.sha256((raw/"pitch-warnings.json").read_bytes()).hexdigest() == read(raw/"collection.json")["pitch_warnings_sha256"]
shutil.copyfile(raw/"pitch-warnings.json", out/"pitch-warnings.json")
roles = score["role_order"]
labels = ["现用路线","原控制第一遍","原控制第二遍","俯仰修正"]
with (out/"world-results.csv").open() as f:
    worlds = list(csv.DictReader(f))
assert len(worlds)==4*896
fixed = [152,176,223,297,404,428,439,677]
lines = ["# 双脚已着地时，怎样判断起身是否站稳","",
"开发种子1257，896个场景。现用路线独立计分，两遍原控制与候选从相同的第365拍快照出发。候选只增加一项控制：双足有载时，预测俯仰转速将超限就调整双脚的竖向载荷分布。四组权重相同。","",
"|组别|整段通过|固定8例通过|固定8例通过编号|","|---|---:|---:|---|"]
for role,label in zip(roles,labels):
    valid=[int(r["world"]) for r in worlds if r["role"]==role and r["complete"]=="1"]
    subset=sorted(set(valid)&set(fixed))
    assert len(valid)==score["roles"][role]["complete"] and subset==score["roles"][role]["fixed"]
    lines.append(f"|{label}|{len(valid)}/896|{len(subset)}/8|{', '.join(map(str,subset)) or '无'}|")
gains=len(gate["verified_common_fixed_gains"])
change=f"有{gate['delivered_packets']}个控制包通过执行器目标回读，固定8例共同新增{gains}例。"
decision="达到本阶段续训门槛。" if gate["eligible"] else "本阶段保留现有权重，继续分析首次失稳时刻。"
lines.extend(["",change+decision,"","## 自己复查一例","","1. 打开[同步慢放](same-start.mp4)。上排是176，下排是677。四列按表中顺序排列。第401拍开始考核连续3秒持稳。",
"2. 查看[角速度曲线](angular-speed.png)。横轴是每20毫秒一次的控制状态，水平虚线标出角速度上限。录像中的Feet表示接触的脚数。观察双脚着地时转速是否仍然超线。",
"3. 在[曲线原始数值](angular-speed.csv)筛选世界编号176和原控制第一遍（first-support-a），再切换预测组（predictive-pitch）。总转速使用三个方向，pitch列只表示俯仰。corrected_previous_packet为1表示进入该状态前确实改变了关节目标。",
"4. 在[逐场景结果](world-results.csv)筛选同一编号。timely是按时起身，terminal是末段持续站稳，roll_entry是随后进入滚翻；三列均为1才计入整段通过。按requested和actual两列分别分组选取四姿态。",
"","## 四姿态限时起身","","|统计口径|姿态|候选通过/总数|原控制第一遍|原控制第二遍|现用路线|","|---|---|---:|---:|---:|---:|"])
for basis,title in (("requested","请求姿态"),("actual","实际落地姿态")):
    for pose,s in score["roles"][roles[-1]]["rates"][basis].items():
        counts=[score["roles"][r]["rates"][basis][pose]["timely"] for r in (roles[1],roles[2],roles[0])]
        lines.append(f"|{title}|{pose}|{s['timely']}/{s['total']}|"+"|".join(map(str,counts))+"|")
lines.extend(["","## 两个重点场景的超速时刻","", "下表从第401拍追到第450拍。记录总角速度首次超过正式协议上限的状态，以及此前已回读的修正包数。","", "|场景|组别|首次超速状态|该拍总转速（rad/s）|此前修正包数|","|---:|---|---:|---:|---:|"])
limit=read(raw/"protocol.json")["environment"]["criteria"]["angular_speed_max_rad_s"]
with (out/"angular-speed.csv").open() as stream:
    angular=list(csv.DictReader(stream))
warnings=read(out/"pitch-warnings.json")
for world in (176,677):
    for role,label in zip(roles,labels):
        miss=next((v for v in angular if v["role"]==role and int(v["world"])==world and int(v["state"])>=401 and float(v["speed_rad_s"])>limit),None)
        state=int(miss["state"]) if miss else 451
        sent=sum(r["control"]<state and r["world"]==world and r["role"]==role for r in warnings) if role==roles[-1] else 0
        value=f'{float(miss["speed_rad_s"]):.3f}' if miss else '—'
        lines.append(f"|{world}|{label}|{state if miss else '窗口内未超限'}|{value}|{sent}|")
assert score["roles"][roles[-1]]["rates"]["actual"]["supine"]["timely"]==529
lines.extend(["","本次请求仰卧的限时通过数由两遍原控制的221例降至220例，按实际落地为仰卧统计则由530例降至529例。逐场查看404：两遍原控制三项均通过；候选仍进入滚翻，但限时起身和末段持稳均未通过。","",
"176收到8个修正包，677收到0个。复查176时从第399拍第一条实际修正开始，向后比对三轴总转速。复查677时首先检查控制触发条件；本次结果只能说明它未收到修正。"])
at401=[float(v["speed_rad_s"]) for v in angular if int(v["world"])==677 and int(v["state"])==401 and v["role"] in roles[1:3]]
lines.append(f"677在第401拍的两遍原控制总角速度为{at401[0]:.3f}和{at401[1]:.3f}rad/s，两遍均已超限。相同快照下仍观察到轨迹差异。诊断时保留两遍原控制，并将是否收到修正与动作是否通过分别核对。")
(out/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")
for file,link in [("docs/training/sim2real_learning_guide.md","../../records/reports"),("docs/reports/development_report.md","../../records/reports"),("docs/training/full_training_plan.md","../../records/reports"),("docs/current_goal.md","../records/reports"),("records/training-current.md","reports")]:
    path=root/file
    text=path.read_text(encoding="utf8")
    url=f"{link}/{stage}/README.md"
    if url not in text:
        path.write_text(text+"\n### 双脚着地后的转速检查\n\n"+change+decision+f"[逐例复查、曲线和慢放]({url})\n",encoding="utf8")
print(change+decision)
