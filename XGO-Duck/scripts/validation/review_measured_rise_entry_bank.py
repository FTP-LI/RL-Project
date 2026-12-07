"""Summarize a complete training-entry bank by calculating every outcome from 4-ms physical samples."""
import csv
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[2]/"records/reports"
bank=root/"getup-portable-entry-bank"
fields=["seed","world","actual_pose","entry","planned","anchor","end_tilt_deg","support_ms","slow_support_ms","longest_slow_ms","best_start_control","best_end_control","end_of_best_interval","outcome"]
records=[]
def trailing(mask):
    misses=np.flatnonzero(~mask)
    return (len(mask)-1-misses[-1] if len(misses) else len(mask))*4
protocol=json.loads((bank/"protocol.json").read_bytes())
bundle=bank/"physical-signals.npz"
packed=np.load(bundle) if bundle.exists() else None
def raw_packet(meta,seed,w):
    native=meta.with_suffix(".npz")
    if native.exists():
        with np.load(native) as z:
            return z["measurements"],z["qpos"][:,3:7]
    if packed is None:raise FileNotFoundError(native)
    i=np.flatnonzero((packed["seed"]==seed)&(packed["world"]==w)).item()
    return packed["measurements"][i],packed["quaternion"][i]

for seed in (1262,1263):
    with (root/"getup-training-entry-screen"/f"seed-{seed}.csv").open() as f:
        poses={int(r["world"]):r["actual_pose"] for r in csv.DictReader(f) if int(r["eligible"])}
    assert set(poses)==set(protocol["seeds"][str(seed)]["expected_worlds"])
    folder=bank/f"seed-{seed}"
    for w,pose in sorted(poses.items()):
        meta=folder/f"world-{w}.json"
        if not meta.exists():continue
        record=json.loads(meta.read_bytes())
        m,quaternion=raw_packet(meta,seed,w)
        assert m.shape==(1880,9) and quaternion.shape==(1880,4)
        assert record["source"]==protocol["seeds"][str(seed)]["source_collection_sha256"]
        assert (record["seed"],record["world"])==(seed,w)
        np.testing.assert_array_equal(m[:,1],np.arange(1,1881))
        np.testing.assert_array_equal(m[:,0],np.repeat(np.arange(175,551),5))
        support=(m[:,3]<=.01)&(m[:,4:6].min(axis=1)>=.1)&(abs(m[:,6]-.139158)<=.02)&(m[:,7]<=15)
        quat=quaternion.astype(float);quat/=np.linalg.norm(quat,axis=1,keepdims=True)
        speed=np.r_[np.nan,2*np.arccos(abs((quat[1:]*quat[:-1]).sum(axis=1)).clip(0,1))/.004]
        slow=support&(speed<=1)
        transitions=np.diff(np.r_[False,slow,False].astype(int))
        starts=np.flatnonzero(transitions==1);ends=np.flatnonzero(transitions==-1)
        durations=(ends-starts)*4
        longest=int(durations.max()) if len(durations) else 0
        best=int(np.argmax(durations)) if longest else None
        end=int(ends[best]) if longest else None
        first=last=None;loss=""
        if end is not None:
            first=int(m[starts[best],0]);last=int(m[end-1,0])
            if end==len(m):loss="end-of-record"
            else:
                a=m[end]
                loss="+".join(k for k,failed in (
                    ("head-loaded",a[3]>.01),("left-foot-light",a[4]<.1),("right-foot-light",a[5]<.1),
                    ("height",abs(a[6]-.139158)>.02),("tilt",a[7]>15),("speed",speed[end]>1)) if failed)
                assert loss
        outcome=("no-plan" if record["entry"] is None else "held-to-end" if trailing(slow)>=500
                 else "stood-then-lost" if longest>=500 else "brief-stance" if longest else "never-met-all-criteria")
        assert trailing(support)==record["terminal_support_ms"]
        records.append(dict(seed=seed,world=w,actual_pose=pose,entry=record["entry"],
            planned=int(record["entry"] is not None),anchor=record["attempts"][-1].get("anchor",""),end_tilt_deg=m[-1,7],support_ms=trailing(support),
            slow_support_ms=trailing(slow),longest_slow_ms=longest,best_start_control=first,best_end_control=last,end_of_best_interval=loss,outcome=outcome))
bank.mkdir(exist_ok=True)
with (bank/"coverage.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(records)
for seed,total in ((1262,10),(1263,15)):
    rows=[r for r in records if r["seed"]==seed]
    print(seed,len(rows),"/",total,"observed;",sum(r["planned"] for r in rows),"planned;",
          sum(r["slow_support_ms"]>=500 for r in rows),"terminal slow stance >= 500 ms")

lines=["# 在线起身的入口覆盖","",
       "从两个训练种子各896个场景中，复验入口筛查选出的25个几何可行场景。每个场景根据当前机身姿态和地面载荷在线规划。第175拍起用归档姿态和速度初始化单场景，电机历史重新开始。本表统计这25个入口的表现。完整连续路线另从实际跌倒开始评分。","",
       "|训练种子|已读取/应复验|找到路径|末段站稳至少3000毫秒|末段站稳至少500毫秒|曾站稳500毫秒后失稳|仅短暂站稳|全程未满足稳态条件|未接管|","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for seed,total in ((1262,10),(1263,15)):
    group=[r for r in records if r["seed"]==seed]
    counts=[sum(r["outcome"]==key for r in group) for key in ("held-to-end","stood-then-lost","brief-stance","never-met-all-criteria","no-plan")]
    assert sum(counts)==len(group)
    vals=[str(seed),f"{len(group)}/{total}",str(sum(r["planned"] for r in group)),str(sum(r["slow_support_ms"]>=3000 for r in group)),*map(str,counts)]
    lines.append("|"+"|".join(vals)+"|")
lines+=["","|入口落地姿态|已复验入口数|末段站稳至少500毫秒|末段站稳至少3000毫秒|","|---|---:|---:|---:|"]
pose_names={"supine":"仰卧","prone":"俯卧","right-side":"右侧卧","left-side":"左侧卧"}
for pose in sorted({r["actual_pose"] for r in records}):
    group=[r for r in records if r["actual_pose"]==pose]
    lines.append(f"|{pose_names[pose]}|{len(group)}|{sum(r['slow_support_ms']>=500 for r in group)}|{sum(r['slow_support_ms']>=3000 for r in group)}|")
lines+=["","## 如何判断站稳","","每4毫秒检查一次：头部受力≤0.01倍体重、双脚各≥0.10倍体重、机身与标称站高相差≤20毫米、倾角≤15°、相邻姿态计算的转速≤1弧度/秒。125次连续满足即为500毫秒，750次连续满足即为3000毫秒。3000毫秒列是500毫秒列的子集。完整路线的正式准入还要核验模拟传感器、模式切换和滚翻入口。判定标准和场景清单见[复验方案](protocol.json)。","","## 自己复查","",
        "1. 打开[两组同姿态慢放](entry-pairs.mp4)。上排是仰卧起身，下排是右侧卧起身。画面按相同控制拍同步，站起和交接附近逐拍播放。H、L、R依次是头部、左脚和右脚的支撑力，单位是一倍体重。",
        "2. 在[逐场结果](coverage.csv)中查47与109。slow_support_ms是录像结束前连续站稳的时长，longest_slow_ms是整段最长时长。end_of_best_interval记录打断最长时段的全部条件。例如right-foot-light+speed表示同一个物理步既发生右脚减载，又发生转速超限。",
        "3. 查看[载荷和倾角曲线](entry-pairs.png)。如需比较接手先后，打开[按首次连续双足承重对齐的逐帧数据](aligned-support.csv)，按种子筛选并找到relative_ms等于0的行。零点是第300拍之后连续20毫秒头部卸载、双脚各承重至少0.10倍体重的起点。此处只按接触定义零点。",
        "4. 在[差异发生时间](aligned-support.json)核对阈值读数。持续20毫秒的差异按偏航转速0.5弧度/秒、倾角3°、单脚载荷0.15倍体重分别判断。47与109是倾角先达到阈值（+304毫秒），174与121是左脚载荷先达到阈值（+44毫秒）。两个样本对显示的先后顺序不同，单靠其中一项无法解释全部失稳。"]
lines+=["","## 从下载的工程重算","","在VS Code打开XGO-Duck目录后，在已安装NumPy的Python环境中运行：","","    python scripts/validation/review_measured_rise_entry_bank.py","","终端应依次打印种子1262的10/10和种子1263的15/15。末段连续站稳至少500毫秒的场景数分别为3和4。脚本优先读取本机已有的物理轨迹，其余场景从[轻量物理信号包](physical-signals.npz)读取。"]
(bank/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")
