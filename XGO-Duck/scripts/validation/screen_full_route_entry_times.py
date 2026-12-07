"""Find native contact-and-pose windows around the fixed planning instant on two archived releases."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[2]
archive=root/"records/evaluations/neck-contact-full-route"
col=json.loads((archive/"collection.json").read_bytes())
cfg=json.loads((archive/"protocol.json").read_bytes())
groups=cfg["seven_command"]["groups"]
command={int(w):name for name,worlds in groups.items() for w in worlds}
rows=[]
for role,branch in col["branches"].items():
    part=next(x for x in branch["chunks"] if x["first"]<=160 and x["last"]>=200)
    path=archive/role/part["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==part["sha256"]
    with np.load(path) as z:
        controls=np.arange(160,201);sl=controls-part["first"]
        q=z["qpos"][sl];mode=z["mode"][sl];head=z["head_contact"][sl];feet=z["original_feet"][sl]
    tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[:,:,4]**2+q[:,:,5]**2),-1,1)))
    crit=cfg["environment"]["criteria"]
    geometry=(mode==0)&(tilt>=25)&(tilt<=40)&(abs(q[:,:,2]-crit["nominal_height_m"])<=crit["height_tolerance_m"])
    active=geometry & head.astype(bool) & feet.astype(bool).all(axis=2)
    for w in range(active.shape[1]):
        hits=controls[active[:,w]]
        after=hits[hits>=175]
        rows.append(dict(role=role,world=w,command=command[w],geometric_at_175=int(geometry[15,w]),
            contact_and_pose_at_175=int(active[15,w]),first_contact_and_pose=int(hits[0]) if len(hits) else "",
            first_from_175=int(after[0]) if len(after) else "",eligible_ticks_175_to_190=int(active[15:31,w].sum())))
out=root/"records/reports/measured-rise-live-planning-route"
with (out/"archived-entry-times.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
for role in col["branches"]:
    rr=[r for r in rows if r["role"]==role]
    print(role,"at 175",sum(r["contact_and_pose_at_175"] for r in rr),"any 175..190",sum(r["eligible_ticks_175_to_190"]>0 for r in rr))
    print([(r["world"],r["contact_and_pose_at_175"],r["first_from_175"]) for r in rr if r["world"] in (176,223,404,428,677)])
