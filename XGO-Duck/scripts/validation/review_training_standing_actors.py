"""Independently score matched 4 ms support traces after the first standing command."""
import csv
import json
from pathlib import Path

import numpy as np

REPORT = Path(__file__).resolve().parents[2] / "records/reports/getup-training-standing-actors"
ARMS = {"trained-first":"自训练第一遍","trained-repeat":"自训练第二遍","official":"官方参考"}


def first_run(mask, length):
    hits = np.flatnonzero(np.convolve(mask.astype(int),np.ones(length,dtype=int),"valid")==length)
    return int((hits[0]+1)*4) if len(hits) else None


def longest_run(mask):
    ends=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    return int(max(ends[1::2]-ends[::2],default=0)*4)


def read_run(seed):
    meta=json.loads((REPORT/f"seed-{seed}.json").read_bytes())
    rows=[]
    for arm,label in ARMS.items():
        r=np.genfromtxt(REPORT/f"seed-{seed}-{arm}.csv",names=True,delimiter=",")
        end=meta["runs"][arm]
        k=meta["first_stand_command"]
        np.testing.assert_array_equal(r["control"],np.repeat(np.arange(k,551),5))
        assert len(r)==end["physics_samples"] and np.isclose(r["tilt_deg"][-1],end["end_tilt_deg"])
        assert int((r["head_bw"]>.01).sum())==end["head_loaded_samples"]
        row=dict(seed=seed,arm=arm,first_control=k,end_tilt_deg=r["tilt_deg"][-1])
        for field in ("left","right"):
            row[field+"_underload_ms"]=first_run(r[field+"_bw"]<.10,3)
        row["head_reload_ms"]=first_run(r["head_bw"]>.01,3)
        row["longest_supported_ms"]=longest_run((r["head_bw"]<=.01)&(r["left_bw"]>=.10)&(r["right_bw"]>=.10))
        rows.append(row)
    return rows


def main():
    rows=read_run(1262)+read_run(1263)
    with (REPORT/"support-events.csv").open("w",newline="",encoding="utf8") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    lines=["# 同一交接姿态下比较官方和自训练策略","","两组训练场景在首次满足站立交接条件时保存物理状态、电机状态、延迟观测、控制历史和随机状态。每次从该场景同一快照开始，用相同的25拍交接过程和零运动指令。只替换策略权重及其配套关节零位。时间从交接指令发出算起，每4毫秒读一次仿真接触力。","","|训练场景|策略|交接拍|左脚减载（毫秒）|右脚减载（毫秒）|头部重新受力（毫秒）|连续双脚支撑最长时间（毫秒）|末端倾角|","|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        val=lambda key:r[key] if r[key] is not None else "未出现"
        lines.append(f"|{150 if r['seed']==1262 else 852}|{ARMS[r['arm']]}|{r['first_control']}|{val('left_underload_ms')}|{val('right_underload_ms')}|{val('head_reload_ms')}|{r['longest_supported_ms']}|{r['end_tilt_deg']:.1f}°|")
    lines+=["","## 自己复查接手后的第一步","","1. 打开[场景852官方参考逐步载荷](seed-1263-official.csv)。同一control出现5行，是一拍20毫秒内的5次物理求解。第一个数据行对应交接后的4毫秒。","2. 从第一行向下找连续3行left_bw低于0.10的位置，记录第一行的时间，再对right_bw重复。head_bw连续3行大于0.01表示头部持续受力。BW表示机器人自身重量。表中4毫秒表示第一条物理采样已满足条件，可能延续自交接之前。","3. 用[两遍自训练与官方的事件表](support-events.csv)核对。最长双脚支撑要求双脚各至少承受0.10倍体重且头部至多0.01倍体重，每个物理步都要满足。","4. 在XGO-Duck目录运行以下命令从CSV独立生成上表。","","```powershell","python scripts/validation/review_training_standing_actors.py","```"]
    lines+=["","## 对照结果","","两例的三组轨迹都依次出现左脚减载、头部重新受力、右脚减载。场景150换用官方参考后末端倾角较低；场景852的官方参考末端倾角略高于两遍自训练。两例均需继续解决交接中的支撑问题。","", "[场景852三组同步慢放](scene852-handoff.mp4) · [交接前后的连续路线对照](../getup-training-standing-transfer/README.md)"]
    (REPORT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
