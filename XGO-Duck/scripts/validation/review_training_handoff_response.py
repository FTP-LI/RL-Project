"""Read physical events, motor requests, sent targets and joint response from matched forks."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import review_training_standing_actors as shared


def main(variant):
    reports=Path(__file__).resolve().parents[2]/"records/reports"
    root=reports/("getup-training-standing-"+variant)
    candidate={"blend":"twelve-control","history":"previous-target"}[variant]
    labels={"trained-first":"原控制第一遍","trained-repeat":"原控制第二遍",candidate:"12拍混合" if variant=="blend" else "首次回填上一目标"}
    shared.REPORT=root
    shared.ARMS=labels
    coordinates=json.loads((root/"joint-map.json").read_bytes())
    trace=[]
    events=[]
    for seed in (1262,1263):
        rows=shared.read_run(seed)
        events.extend(rows)
        for r in rows:
            meta=json.loads((root/f"seed-{seed}.json").read_bytes())["runs"][r["arm"]]
            ref=json.loads((root/f"seed-{seed}.json").read_bytes())["runs"]["trained-first"]
            assert meta["sha256"]==ref["sha256"]
            with np.load(root/f"seed-{seed}-{r['arm']}.npz") as z:
                sent=z["delivered_rad"];requested=z["actor_requested_rad"];observed=z["qpos"][4::5,coordinates["addresses"]]
            assert sent.shape==requested.shape==observed.shape and sent.shape[1]==len(coordinates["names"])
            assert np.max(abs(np.diff(sent,axis=0)))<.04001
            for i in range(min(25,len(sent))):
                for j,name in enumerate(coordinates["names"]):
                    trace.append(dict(seed=seed,arm=r["arm"],after_control=i+1,joint=name,requested_rad=requested[i,j],
                                      delivered_rad=sent[i,j],measured_rad=observed[i,j],request_minus_delivered_rad=requested[i,j]-sent[i,j],
                                      delivered_minus_measured_rad=sent[i,j]-observed[i,j]))
    for path,data in (("joint-response.csv",trace),("support-events.csv",events)):
        with (root/path).open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    lines=[(root/"protocol.md").read_text(encoding="utf8").strip(),"","## 实测结果","","|场景|组别|交接拍|左脚减载（毫秒）|头部受力（毫秒）|最长双脚支撑且头部卸载（毫秒）|末端倾角|","|---|---|---:|---:|---:|---:|---:|"]
    for r in events:
        lines.append(f"|{150 if r['seed']==1262 else 852}|{labels[r['arm']]}|{r['first_control']}|{r['left_underload_ms']}|{r['head_reload_ms']}|{r['longest_supported_ms']}|{r['end_tilt_deg']:.1f}°|")
    if variant=="blend":
        lines+=["","两例的末端倾角都减小，但左脚都更早持续减载。场景852的连续双脚支撑时间也缩短了。"]
    if variant=="history":
        lines+=["","两例的左脚都更早持续减载，头部重新受力的时刻与各自的两遍原控制一致。场景150末端倾角较小，场景852略大。"]
    lines+=["","[场景852同步慢放](scene852-handoff.mp4)","","## 自己复查","","打开[关节指令与实测角度](joint-response.csv)，选seed为1263、joint为left_knee，按after_control看交接后前25拍。requested_rad是策略希望的角度，delivered_rad是混合并限幅后发送的角度，measured_rad是这一拍结束时电机实际达到的关节角度。再打开[支撑事件表](support-events.csv)，把交接拍号和左脚减载时间对应到同一时间线上。","","从XGO-Duck目录重新生成两张表。","","```powershell","python scripts/validation/review_training_handoff_response.py "+variant,"```"]
    (root/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("variant",choices=("blend","history"))
    main(parser.parse_args().variant)
