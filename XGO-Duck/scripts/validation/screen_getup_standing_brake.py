"""On stored handoff states, measure whether keeping the existing ankle feedback would change the motor packet."""
from pathlib import Path
import csv
import json
import numpy as np

root=Path(__file__).resolve().parents[2]
folder=root/"records/evaluations/getup-settled-head-load"
report=root/"records/reports/getup-settled-head-load"
cfg=json.loads((folder/"protocol.json").read_bytes())
names=cfg["walking"]["joint_names"]
ankles=[names.index(n+"_ankle") for n in ("left","right")]
lo,hi=np.array(cfg["environment"]["joint_limits"]).T
data=json.loads((folder/"settled-leg-adjustment.json").read_bytes())
brakes={(r["role"],r["world"],r["control"]):r["braking"] for r in data}
rows=[]
for r in json.loads((folder/"standing-transfer.json").read_bytes()):
    k,w,role=r["control"],r["world"],r["role"]
    if role not in ("early-first","early-repeat"):continue
    brake=brakes[role,w,k]
    prev=np.asarray(r["previous"]);path=np.asarray(r["original_target"])
    stand=np.asarray(r["standing_target"]);alpha=r["alpha"]
    def deliver(actor):
        goal=(1-alpha)*path+alpha*actor
        return prev+np.clip(np.clip(goal,lo,hi)-prev,-.04,.04)
    native=deliver(stand)
    np.testing.assert_allclose(native,r["actual"],atol=3e-6,rtol=0)
    candidate=stand.copy();candidate[ankles]-=brake["offset_rad"]
    diff=deliver(candidate)-native
    rows.append(dict(role=role,world=w,control=k,elapsed=k-r["first"],alpha=alpha,
        left_bw=r["feet_bw"][0],right_bw=r["feet_bw"][1],tilt_deg=r["observed_tilt_deg"],
        speed_rad_s=r["observed_speed"],left_raw_offset=brake["offset_rad"][0],right_raw_offset=brake["offset_rad"][1],
        left_deliverable_rad=diff[ankles[0]],right_deliverable_rad=diff[ankles[1]]))
with (report/"standing-brake-screen.csv").open("w",newline="") as stream:
    writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
for world in (176,223):
    group=[r for r in rows if r["world"]==world and r["role"]=="early-repeat"]
    first=next(r for r in group if max(abs(r["left_deliverable_rad"]),abs(r["right_deliverable_rad"]))>.01)
    print(world,first)
