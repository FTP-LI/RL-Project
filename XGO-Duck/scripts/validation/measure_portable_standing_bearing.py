"""Measure COM-to-foot bearing at fixed elapsed times from a common supported stance."""
import csv
from pathlib import Path
import mujoco
import numpy as np
from screen_training_support_edge import read, geometry
from classify_online_roll_failures import ROOT

BANK = ROOT / "records/reports/getup-portable-entry-bank"

def main():
    node = read(ROOT / "project.json")["goal_execution"]["getup_dwell_timing"]
    cfg = read(ROOT / node["protocol"], node["protocol_sha256"])
    model = geometry.Scene(geometry.configured(cfg).scene, device="cpu").compile()
    data = mujoco.MjData(model)
    trunk = model.body("robot/trunk_base").id
    foot = model.geom("robot/right_foot_collision").id
    with (BANK / "coverage.csv").open() as stream:
        cases = list(csv.DictReader(stream))
    rows = []
    for case in cases:
        folder = BANK / ("seed-" + case["seed"])
        with np.load(folder / ("world-" + case["world"] + ".npz")) as archive:
            q, a = archive["qpos"], archive["measurements"]
        supported = ((a[:,0]>=300) & (a[:,3]<=.01) & (a[:,4:6].min(1)>=.1)
                     & (abs(a[:,6]-.139158)<=.02) & (a[:,7]<=15))
        starts = np.flatnonzero(np.convolve(supported.astype(int), np.ones(5,int),"valid")==5)
        row = {k:case[k] for k in ("seed","world","actual_pose","slow_support_ms")}
        row["first_control"] = int(a[starts[0],0]) if len(starts) else ""
        angles = {}
        for ms in (0,80,160,320):
            key = f"bearing_{ms}ms_rad"
            row[key] = ""
            if not len(starts):
                continue
            i = int(starts[0])+ms//4
            if i >= len(q):
                continue
            data.qpos[:] = q[i]
            mujoco.mj_kinematics(model,data)
            mujoco.mj_comPos(model,data)
            forward = data.xmat[trunk].reshape(3,3)[:2,0].copy()
            forward /= np.linalg.norm(forward)
            delta = data.subtree_com[trunk]-data.geom_xpos[foot]
            angles[ms] = float(np.arctan2(forward @ delta[:2],delta[2]))
            row[key] = angles[ms]
        row["growth_320ms_rad"] = angles[320]-angles[0] if 320 in angles else ""
        rows.append(row)
    assert len(rows)==len(cases)==25
    with (BANK/"right-foot-bearing.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for pose in ("supine","right-side"):
        for held in (True,False):
            group=[r for r in rows if r["actual_pose"]==pose and (float(r["slow_support_ms"])>=500)==held]
            values=[r["growth_320ms_rad"] for r in group if r["growth_320ms_rad"]!=""]
            print(pose,held,len(values),len(group),np.round(np.quantile(values,[0,.5,1]),4) if values else "-")

if __name__=="__main__":
    main()
