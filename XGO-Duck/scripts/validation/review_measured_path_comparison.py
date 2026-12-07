"""Independently measure terminal support from the native physical samples of each training fork."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def trailing(mask):
    misses=np.flatnonzero(~mask)
    return len(mask)-int(misses[-1])-1 if len(misses) else len(mask)


def main(variant):
    integral=variant=="integral"
    folder=ROOT/"records/reports"/("getup-measured-path-integral" if integral else "getup-measured-entry-continuity")
    arms=("no-integral-first","no-integral-repeat","leg-integral") if integral else ("original-first","original-repeat","limit-entry")
    labels=("原控制第一遍","原控制第二遍","腿部误差积分" if integral else "入口连续限幅")
    ankle=variant=="standing-ankle"
    if ankle:
        folder=ROOT/"records/reports/getup-training-standing-ankle"
        arms=("existing-first","existing-repeat","standing-ankle")
        labels=("原控制第一遍","原控制第二遍","站立时保留踝部制动")
    first=variant=="first-supported"
    if first:
        folder=ROOT/"records/reports/getup-training-first-supported"
        arms=("two-first","two-repeat","first-supported")
        labels=("连续两拍第一遍","连续两拍第二遍","首次满足即接管")
    scores=[];signals=[]
    for seed in (1262,1263):
        meta=json.loads((folder/f"seed-{seed}.json").read_bytes())
        compare=meta["comparison"];fork=compare["fork_control"]
        for arm,label in zip(arms,labels):
            with np.load(folder/f"seed-{seed}-{arm}.npz") as z:
                a=z["measurements"];q=z["qpos"]
                magnitude=None if first else float(abs(z["integral"]).max()) if integral or ankle else float(z["increments_rad"].max())
            np.testing.assert_array_equal(a[:,0],np.repeat(np.arange(fork,551),5))
            assert meta["physics_dt"]==.004 and np.isfinite(q).all() and np.isfinite(a).all()
            quaternion=q[:,3:7].astype(float)
            quaternion/=np.linalg.norm(quaternion,axis=1,keepdims=True)
            # Mean physical rotation rate over consecutive 4-ms quaternion samples.
            dot=np.abs(np.sum(quaternion[1:]*quaternion[:-1],axis=1)).clip(0,1)
            speed=np.r_[np.nan,2*np.arccos(dot)/.004]
            stance=(a[:,2]<=.01)&(a[:,3:5].min(axis=1)>=.1)&(abs(a[:,5]-.139158)<=.02)&(a[:,6]<=15)
            stable=stance&(speed<=1)
            finite_end=float(a[-1,6])
            assert abs(finite_end-compare["arms"][arm]["end_tilt_deg"])<1e-5
            scores.append(dict(seed=seed,arm=arm,world=meta["training_world"],fork=fork,standing_entry=compare["arms"][arm].get("entry"),
                terminal_support_ms=4*trailing(stance),terminal_slow_support_ms=4*trailing(stable),
                end_tilt_deg=finite_end,head_final_bw=a[-1,2],max_correction_or_increment_rad=magnitude))
            for i in range(4,len(a),5):
                sl=a[i-4:i+1]
                signals.append(dict(seed=seed,arm=arm,control=int(a[i,0]),head_bw=sl[:,2].mean(),left_bw=sl[:,3].mean(),
                    right_bw=sl[:,4].mean(),height_mm=1000*a[i,5],tilt_deg=a[i,6],angular_speed_rad_s=speed[i]))
    for file,rows in (("summary.csv",scores),("control-signals.csv",signals)):
        with (folder/file).open("w",newline="",encoding="utf8") as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    title="支撑时累积腿部跟踪误差" if integral else "实测路径入口的连续限幅"
    scope=("候选在双脚各承受至少0.01倍体重、机身高度至少110毫米且倾角至多25°时，将腿部目标与实测角之差的十分之一累加到下一次投影前的目标，补偿限幅为±0.12弧度。两遍原控制关闭这项积分；三组使用同一套踝部反馈、站立策略、交接条件和关节限幅。"
           if integral else "两遍原控制直接发送规划路径。候选只在发送关节目标时，将相对上一拍已发目标的变化限制在±0.04弧度内。")
    if ankle:
        title="站立接管后的踝部制动"
        scope="三组均启用腿部误差积分。候选将同一项踝部制动也用于站立目标，使它在站立策略的混合比例达到1之后仍能影响发给电机的指令。"
    if first:
        title="从首个有效支撑采样比较交接时间"
        scope="每组从对应训练场景首次满足全部交接条件的真实物理快照恢复。两遍原控制要求连续两拍满足，候选在首个满足拍开始25拍混合。"
    lines=["# "+title,"",scope+"每组均从各场景同一快照恢复物理、电机、延迟观测和上一指令。","",
        "|场景|控制|共用快照拍|末拍倾角|末段连续支撑（毫秒）|加上转速条件（毫秒）|","|---|---|---:|---:|---:|---:|"]
    for row in scores:
        lines.append(f"|{row['world']}|{labels[arms.index(row['arm'])]}|{row['fork']}|{row['end_tilt_deg']:.2f}°|{row['terminal_support_ms']}|{row['terminal_slow_support_ms']}|")
    lines+=["","这里的连续支撑要求每4毫秒头部载荷不超过0.01倍体重、双脚各至少0.10倍体重、机身高度在119.158至159.158毫米内且倾角至多15°。最后一列还要求相邻实测四元数计算的角速度至多1弧度/秒。正式固定8例与四姿态评估使用原训练种子之外的独立场景、正式传感器和完整评分。","",
            "## 自己复查","","在[按控制拍排列的载荷与机身姿态](control-signals.csv)里筛选同一seed，对照三组的head_bw和tilt_deg。载荷取拍内5次求解的平均值，连续时长按逐物理步原始值重算。[独立汇总](summary.csv)","","```powershell",
            "python scripts/validation/review_measured_path_comparison.py "+variant,"```"]
    if integral or ankle or first:
        lines.extend(["","[同拍慢放](matched-feedback.mp4) · [头部、双脚载荷与倾角曲线](matched-feedback.png)"])
    (folder/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print([(r["seed"],r["arm"],r["terminal_slow_support_ms"]) for r in scores])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("variant",choices=("integral","continuity","standing-ankle","first-supported"))
    main(p.parse_args().variant)
