import csv
import json
from pathlib import Path

stage = "getup-standing-foot-bearing"
out = Path("records/reports") / stage
def read(name):
    return json.loads((out / name).read_bytes())
def rows(name):
    with (out / name).open() as f:
        return list(csv.DictReader(f))
d, v, clip = map(read, ("decision.json","target-verdict.json","clip.json"))
roles = d["role_order"]
labels = ("现用路线","俯仰阻尼第一遍","俯仰阻尼第二遍","俯仰阻尼加位置补偿")
candidate = d["roles"][roles[-1]]
gains = v["verified_common_fixed_gains"]
result = f"在开发种子1257的896个场景中，右髋位置补偿实际改变{len(v['changed_worlds'])}例，完整起身并进入滚翻{candidate['complete']}/896。固定8例通过{len(candidate['fixed'])}例，相对现用路线和两遍原控制共同新增且收到修正的有{len(gains)}例。"
s = ["# 质心移到右脚前方时，调整右髋能否帮助站稳","",result,"","## 从脚的位置读懂控制指令","",
"在站立接管的第一拍，仿真器记录从右脚中心看向整机质心的前倾角。之后，若头部离地、左右脚各承担至少10%机重，候选就把增大的前倾角从右髋目标中扣除，单拍最多扣0.04rad。两遍原控制与候选都使用同一套右髋转速阻尼，从第365步同一模拟器快照出发。候选仅增加上述位置补偿。",
"","|控制组|完整起身并进入滚翻|固定8例通过编号|","|---|---:|---|"]
for role, label in zip(roles,labels):
    r = d["roles"][role]
    s.append(f"|{label}|{r['complete']}/896|"+ "、".join(map(str,r["fixed"]))+"|")
s += ["","|姿态|按请求姿态限时通过|按实际落地姿态限时通过|","|---|---:|---:|"]
for pose, label in zip(("prone","supine","left-side","right-side"),("俯卧","仰卧","左侧","右侧")):
    counts = [candidate["rates"][key][pose] for key in ("requested","actual")]
    s.append("|"+label+"|"+"|".join(f"{r['timely']}/{r['total']}" for r in counts)+"|")
s += ["","## 跟着176号逐步复查","",
"1. 打开[同步慢放](matched-pitch.mp4)。从上到下为176、223和677号，从左到右为两遍原控制和候选。每行按各自站立接管时刻对齐。先观察整段，再看前800ms的慢放。",
"2. 打开[几何变化](bearing-components.csv)，筛选world为176和候选组。fore_change_mm表示质心相对右脚向前移动的距离，height_change_mm表示高度变化。两者都能改变前倾角，分别对应fore_angle_rad与height_angle_rad。",
"3. 执行下面的命令。first_changed_step是电机首次收到额外指令的步号。peak_change_rad是最大的实际目标差，longest_stable_ms按末段连续站稳计算。",
"","~~~powershell","Import-Csv records/reports/getup-standing-foot-bearing/fixed-response.csv | Where-Object world -eq 176 | Format-Table role,first_changed_step,peak_change_rad,longest_stable_ms","~~~","",
"|场景|原控制首遍连续站稳|原控制复遍连续站稳|候选连续站稳|候选实际改动拍数|","|---|---:|---:|---:|---:|"]
for w in ("176","223","677"):
    group=[next(r for r in rows("fixed-response.csv") if r["world"]==w and r["role"]==role) for role in roles[1:]]
    s.append("|"+w+"|"+"|".join(r["longest_stable_ms"]+"ms" for r in group)+"|"+group[-1]["changed_controls"]+"|")
s+=["","![俯仰转速与右髋实测角](pitch-and-hip.png)","",
f"独立复算核对了{v['verified_transfer_packets']}个交接控制包。四姿态两种口径均达到95%：{v['coverage']}。逐姿态保持：{v['maintained']}。固定8例共同新增要求为2例，本轮实测{len(gains)}例，续训门槛"+("通过。" if v["eligible"] else "尚未达到。"),
"","[指令与实际分歧时刻](intervention-timing.csv) · [电机目标逐拍核验](corrected-targets.csv) · [续训判定](target-verdict.json)"]
s += ["","## 为什么没有继续训练","","176号在第374步接管，候选直到第489步才实际改到右髋，此前第401步已因机身转速超限而失分。第392步时质心前倾角比接管时小0.0585rad，第401步虽已往前转，仍比接管时小0.0256rad。以接管首拍为基准，会漏掉这段方向反转。677号在第393步确实收到−0.00717rad；接触在两遍对照与候选之间均早在第372步就出现差异，单次比较不足以把后续站稳时间归因给这一拍。","",
"还用两遍原控制的记录预演了一个改法：把参照改为接管以来的最低前倾角。176号在首个失分步前分别能提早改变23和14个控制包；677号与当前算法相比两遍都改变0个控制包，同时六个已经站稳的交接场景都会受到影响。该改法保留为离线筛查结果。[逐场预演](reference-screen.csv)。","",
"在接管前600ms至接管当拍，另按20ms对齐两遍原控制，以同为仰卧且成功的145、218、223和404号作为范围。两例在两遍中均同向超出成功范围的单项信号，在本次31个对齐时刻中未达到筛查幅度：俯仰转速0.15rad/s、高度2mm、姿态与关节角0.02rad或接触标志相差1。该时间分辨率和这组幅度适用于本例。[接管前逐项复查](before-handoff-peers.csv) · [失稳前100ms的运动分解](../getup-standing-rotation-axes/README.md) · [另外两个训练种子的25个入口](../getup-portable-entry-bank/README.md)"]
(out/"README.md").write_text("\n".join(s)+"\n",encoding="utf8")
for path,base in (("docs/current_goal.md","../records/reports"),("docs/training/full_training_plan.md","../../records/reports"),("docs/reports/development_report.md","../../records/reports"),("records/training-current.md","reports")):
    p=Path(path)
    text=p.read_text(encoding="utf8")
    link=f"[质心前移、右髋补偿与站稳时长]({base}/{stage}/README.md)"
    if link not in text:
        heading,body=text.split("\n",1)
        p.write_text(heading+"\n\n"+result+link+"\n"+body,encoding="utf8")
p=Path("docs/training/sim2real_learning_guide.md")
text=p.read_text(encoding="utf8")
marker="|我想弄懂什么|可以自己做的检查|\n|---|---|"
entry="|如何判断一条指令确实送到了电机，最后又站了多久？|跟着176号，对照实际目标、前倾角和站稳时长。[质心前移与右髋补偿](../../records/reports/getup-standing-foot-bearing/README.md)|"
if entry not in text:
    assert marker in text
    p.write_text(text.replace(marker,marker+"\n"+entry),encoding="utf8")
print(result)
