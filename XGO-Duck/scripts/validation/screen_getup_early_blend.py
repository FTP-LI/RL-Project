"""Screen a change to the start of the blend. The terminal score retains its 15 degree criterion."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "records/reports/getup-standing-early-blend"

def checked(path, digest):
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == digest, path
    return path

def main():
    node = json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_standing_foot_bearing"]
    src = checked(ROOT/node["collection"], node["collection_sha256"])
    raw = json.loads(src.read_bytes())
    cfg = json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    gate = cfg["upright_transfer"]
    journal = json.loads(checked(src.parent/"settled-leg-adjustment.json",raw["adjustment_sha256"]).read_bytes())
    entries = json.loads(checked(src.parent/"standing-transfer.json",raw["standing_transfer_sha256"]).read_bytes())
    first = {(e["role"],e["world"]):e["first"] for e in entries}
    rows = []
    for role in ("first-support-a","first-support-b"):
        branch = raw["branches"][role]
        folder = src.parent/role
        with np.load(checked(folder/"pre-roll-standing.npz",branch["standing_sha256"])) as z:
            sensor=z["actor_input"][:,:,:6]
        states={}
        for part in branch["chunks"]:
            if part["last"]<365 or part["first"]>420:continue
            with np.load(checked(folder/part["file"],part["sha256"])) as z:
                states.update({int(k):(h,head) for k,h,head in zip(z["control"],z["height"],z["head_contact"])})
        # At k365 the second branch restores the first branch after its previous frame was recorded.
        if role=="first-support-a":
            common_state=states[raw["late_control"]]
        else:
            states[raw["late_control"]]=common_state
        for arm,w in first:
            if arm!=role:continue
            section=[r for r in journal if r["role"]==role and r["world"]==w and r["path_control"]>=400 and r["control"]<=first[role,w]]
            valid=[]
            for r in section:
                k=r["control"]
                angle=sensor[k-100,w,3:6]
                tilt=float(np.degrees(np.arccos(np.clip(-angle[2]/np.linalg.norm(angle),-1,1))))
                speed=float(np.linalg.norm(sensor[k-100,w,:3]))
                height,head=states[k]
                if head[w] or min(r["foot_load_bw"])<gate["min_foot_bw"] or height[w]<gate["min_height_m"] or speed>gate["speed_rad_s"]:continue
                valid.append((k,tilt,speed,r["path_control"]))
            old = next((k for k,a,*_ in valid if a<=gate["tilt_deg"]),None)
            assert old==first[role,w],(w,old,first[role,w])
            k,tilt,speed,clock=next(row for row in valid if row[1]<=19)
            rows.append(dict(role=role,world=w,original_control=old,screened_control=k,earlier_ms=20*(old-k),path_control=clock,
                observed_tilt_deg=tilt,speed_rad_s=speed,head_next_bw=next(r["head_bw"] for r in journal if r["role"]==role and r["world"]==w and r["control"]==k+1)))
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"entry-screen.csv").open("w",newline="") as stream:
        wr=csv.DictWriter(stream,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
    print("verified",len(rows),"original handoffs")
    for r in rows:
        if r["world"] in (176,677):print(r)
if __name__=="__main__":main()
