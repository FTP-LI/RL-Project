"""Verify the common source pose and find the first changed joint target of each planned path."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[2]
src=root/"records/reports/getup-measured-fork-plans"
out=root/"records/reports/getup-measured-fork-paths"
out.mkdir(exist_ok=True)
old=root/"records/evaluations/getup-settled-head-load"
col=json.loads((old/"collection.json").read_bytes())
addr=np.asarray(col["qpos_joint_addresses"])
cfg=json.loads((old/"protocol.json").read_bytes())
names=cfg["walking"]["joint_names"]
rows=[]
with np.load(src/"entry.npz") as entry:
    for i,w in enumerate(entry["world"]):
        p=src/f"world-{w}.json"
        meta=json.loads(p.read_bytes())
        row=dict(world=w,plan=meta["status"],anchor=meta.get("anchor"),first_changed_control=None,first_joint=None,
                 first_delta_rad=None,first_mm_height_difference=None,maximum_joint_difference_rad=None)
        if meta["status"]=="planned":
            p=src/f"world-{w}.npz"
            assert hashlib.sha256(p.read_bytes()).hexdigest()==meta["path_sha256"]
            with np.load(p) as z:new=z["planned_qpos"]
            with np.load(old/"early-first/pivot-journal"/f"supported-rise-{w}.npz") as z:base=z["planned_qpos"]
            for path in (new,base):np.testing.assert_allclose(path[0],entry["qpos"][i],atol=1e-7,rtol=0)
            steps=np.arange(max(len(new),len(base)))
            a,b=new[np.minimum(steps,len(new)-1)],base[np.minimum(steps,len(base)-1)]
            diff=a[:,addr]-b[:,addr]
            where=np.flatnonzero(abs(diff).max(axis=1)>3e-5)
            if len(where):
                first=where[0];j=abs(diff[first]).argmax()
                row.update(first_changed_control=175+first,first_joint=names[j],first_delta_rad=diff[first,j],
                           first_mm_height_difference=1000*(a[first,2]-b[first,2]))
            row["maximum_joint_difference_rad"]=abs(diff).max()
        rows.append(row)
with (out/"planned-targets.csv").open("w",newline="") as handle:
    writer=csv.DictWriter(handle,fieldnames=rows[0].keys())
    writer.writeheader();writer.writerows(rows)
print([(int(r["world"]),r["first_changed_control"],r["first_joint"]) for r in rows])
