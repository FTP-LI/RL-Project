"""Compare left-knee effort, joint constraint and joint travel from raw 4-ms samples."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
FOLDER=ROOT/"records/reports/getup-training-standing-motor"


def main():
    table=[]
    samples=[]
    coords=json.loads((FOLDER/"joint-map.json").read_bytes())
    for seed in (1262,1263):
        meta=json.loads((FOLDER/f"seed-{seed}.json").read_bytes())
        for arm in ("trained-first","trained-repeat","twelve-control"):
            with np.load(FOLDER/f"seed-{seed}-{arm}-motor.npz") as z, np.load(FOLDER/f"seed-{seed}-{arm}.npz") as q:
                assert z["names"].tolist()==coords["names"]
                j=coords["names"].index("left_knee")
                addr=coords["addresses"][j]
                channels={name:z["values"][:,i,j] for i,name in enumerate(z["channels"])}
                cap=z["force_range"][j]
                assert z["force_limited"][j] and np.allclose(cap[0],-cap[1])
                r=channels["actuator_force"]
                assert np.max(np.abs(r))<=cap[1]+1e-6
                np.testing.assert_allclose(r,channels["actuator_joint"],atol=1e-5)
                for i in range(125):
                    cmd=i//5
                    samples.append(dict(seed=seed,arm=arm,elapsed_ms=(i+1)*4,command=meta["first_stand_command"]+cmd,
                        requested_rad=q["actor_requested_rad"][cmd,j],delivered_rad=q["delivered_rad"][cmd,j],
                        measured_rad=q["qpos"][i,addr],velocity_rad_s=channels["velocity"][i],
                        actuator_nm=r[i],constraint_nm=channels["constraint"][i],force_cap_nm=cap[1]))
                part=slice(25,30)
                table.append(dict(seed=seed,arm=arm,request=float(q["actor_requested_rad"][5,j]),
                    target=float(q["delivered_rad"][5,j]),actual=float(q["qpos"][29,addr]),
                    target_change=float(np.diff(q["delivered_rad"][4:6,j])[0]),
                    motor_nm=float(r[part].mean()),constraint_nm=float(channels["constraint"][part].mean()),
                    peak_motor_fraction=float(abs(r[part]).max()/cap[1]),
                    movement_rad=float(q["qpos"][29,addr]-q["qpos"][24,addr])))
    for name,rows in (("left-knee-samples.csv",samples),("sixth-command.csv",table)):
        with (FOLDER/name).open("w",encoding="utf8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    lines=[(FOLDER/"protocol.md").read_text(encoding="utf8").strip(),"","## 交接后的第6拍","","表内关节角取该拍末，电机力矩与约束广义力取该拍5次物理求解的均值。峰值占比是该拍电机最大力矩绝对值除以模型的力矩限幅。","","|种子|控制|发送目标（弧度）|实测角（弧度）|本拍实测行程（弧度）|电机力矩（牛米）|约束广义力（牛米）|力矩峰值占比|","|---|---|---:|---:|---:|---:|---:|---:|"]
    labels={"trained-first":"25拍第一遍","trained-repeat":"25拍第二遍","twelve-control":"12拍交接"}
    for r in table:
        lines.append(f"|{r['seed']}|{labels[r['arm']]}|{r['target']:.3f}|{r['actual']:.3f}|{r['movement_rad']:.3f}|{r['motor_nm']:.3f}|{r['constraint_nm']:.3f}|{100*r['peak_motor_fraction']:.1f}%|")
    lines+=["","## 自己复查","","打开[左膝逐物理步记录](left-knee-samples.csv)，筛选seed为1263、arm为trained-first、elapsed_ms为104至120。负的实测速度表示左膝正在朝角度减小的方向运动。比较电机力矩和约束广义力的符号，再用[第6拍汇总](sixth-command.csv)核对结果。约束广义力汇总了该关节上的约束作用；单凭这一列不能把力矩全部归到左脚地面接触。","","```powershell","python scripts/validation/review_training_standing_motor.py","```"]
    lines+=["","[左膝角度与受力曲线](left-knee-response.png)。阴影标出交接后的第6拍。两组原控制下，电机力矩方向均与约束广义力相反，关节也在朝目标方向运动。该拍力矩峰值低于模型限幅的一半，仍有明显角度误差。"]
    (FOLDER/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
