"""Read the last standing target, first roll target at the same boundary."""
from pathlib import Path
import csv
import numpy as np
from review_nominal_skill_composition_handoff import read, sha
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/measured-rise-live-planning-route"

def main():
    cur=ROOT/"records/evaluations/measured-rise-live-planning-route"
    old=(ROOT/read(ROOT/"project.json")["goal_execution"]["neck_contact_full_route"]["collection"]).parent
    with (OUT/"forward-missed-worlds.csv").open() as f:
        cases=[int(r["world"]) for r in csv.DictReader(f) if int(r["entered_roll"])]
    rows=[]
    for arm,folder,role in (("current",cur,"selected-first"),("previous_a",old,"selected-first"),("previous_b",old,"selected-repeat")):
        ledger=read(folder/"collection.json"); cfg=read(folder/"protocol.json",ledger["protocol_sha256"])
        names=cfg["walking"]["joint_names"];branch=ledger["branches"][role]
        k=cfg["composition"]["roll_start_control"];folder=folder/role
        path=folder/f"first-target-{k:04}.npz"
        part=next(p for p in branch["chunks"] if p["last"]==k)
        trace=folder/part["file"];assert sha(trace)==part["sha256"]
        assert sha(path)==next(b["sha256"] for b in branch["boundaries"] if b["control"]==k)
        with np.load(path) as z,np.load(trace) as tr:
            target=z["actual_target"];prev=z["previous_target"];expected=z["expected_articulation_target"]
            q=tr["qpos"][-1];vel=tr["qvel"][-1];feet=tr["foot_positions"][-1]
            for w in cases:
                for j,n in enumerate(names):
                    assert target[w,j]==expected[w,j]
                    adr=ledger["qpos_joint_addresses"][j]
                    rows.append(dict(release=arm,world=w,joint=n,angle=q[w,adr],angular_velocity=vel[w,adr-1],
                        previous_target=prev[w,j],first_target=target[w,j],
                        left_foot_reference_height_m=feet[w,0,2],right_foot_reference_height_m=feet[w,1,2]))
    with (OUT/"roll-first-packet.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(len(rows),"joint launch rows verified")
if __name__=="__main__":
    main()
