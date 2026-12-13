"""How far is the previous policy request from what was delivered during handoff?"""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from check_getup_early_blend_timing import checked, ROOT, STAGE


def inspect(stage):
    key = stage.replace("-", "_")
    node = json.loads((ROOT/"project.json").read_bytes())["goal_execution"][key]
    path = checked(ROOT/node["collection"], node["collection_sha256"])
    meta = json.loads(path.read_bytes())
    cfg = json.loads(checked(ROOT/node["protocol"], node["protocol_sha256"]).read_bytes())
    journal = json.loads(checked(path.parent/"standing-transfer.json", meta["standing_transfer_sha256"]).read_bytes())
    legs = [i for i, joint in enumerate(cfg["walking"]["joint_names"]) if joint.startswith(("right_", "left_"))]
    assert len(legs) == 10
    limits = np.array(cfg["environment"]["joint_limits"])
    report = ROOT/"records/reports"/stage
    with (report/"terminal-components.csv").open() as f:
        scores = {(r["role"],int(r["world"])):r for r in csv.DictReader(f)}
    rows = []
    for (role,w),score in scores.items():
        history = [r for r in journal if r["role"]==role and r["world"]==w and r["control"]<=400]
        assert history and history[-1]["control"]==400
        start = history[0]["first"]
        np.testing.assert_array_equal([p["control"] for p in history],np.arange(start,401))
        target = np.array([p["standing_target"] for p in history])
        sent = np.array([p["actual"] for p in history])
        np.testing.assert_allclose(sent[:-1], [p["previous"] for p in history[1:]], atol=3e-5,rtol=0)
        gap = np.abs(target - sent)
        clipped = np.abs(target.clip(*limits.T) - sent)
        for i,p in enumerate(history):
            peak = legs[np.argmax(gap[i,legs])]
            rows.append(dict(role=role,world=w,control=p["control"],blend_start=start,
                terminal=int(score["terminal"]),alpha=p["alpha"],speed_rad_s=p["observed_speed"],
                peak_joint=cfg["walking"]["joint_names"][peak],peak_raw_gap_rad=gap[i,peak],
                peak_joint_limited_gap_rad=np.max(clipped[i,legs]),left_knee_gap_rad=gap[i,3],
                right_knee_gap_rad=gap[i,12],leg_rms_gap_rad=np.sqrt(np.mean(gap[i,legs]**2))))
        print(role,w,score["terminal"],start,rows[-1]["peak_joint"],round(rows[-1]["peak_raw_gap_rad"],3))
    if stage==STAGE:
        with (report/"leg-history.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    inspect(sys.argv[1] if len(sys.argv)>1 else STAGE)
