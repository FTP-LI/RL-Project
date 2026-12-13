"""Quantify drift before the first candidate packet and compare its effect with repeat spread."""
import csv
import json
import numpy as np
from check_getup_early_blend_timing import ROOT,checked


def main():
    stage="getup-second-dwell"
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_second_dwell"]
    path=checked(ROOT/node["collection"],node["collection_sha256"])
    meta=json.loads(path.read_bytes())
    out=ROOT/"records/reports"/stage
    with (out/"dwell-delivery.csv").open() as f:
        events={int(r["world"]):r for r in csv.DictReader(f) if r["first_changed"]}
    roles=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())["standing_pair"]["roles"][1:]
    worlds=sorted(events)
    fork=meta["late_control"]
    assert fork==317
    data=[]
    for role in roles:
        br=meta["branches"][role]
        folder=path.parent/role
        chunk=next(c for c in br["chunks"] if c["first"]==301)
        with np.load(checked(folder/chunk["file"],chunk["sha256"])) as z:
            def state(key):return z[key][17:][:,worlds]
            flags=np.concatenate([state("head_contact")[:,:,None],state("original_feet")],axis=2)
            angles=state("joint_positions")
            rate=state("angular_velocity")
        with np.load(checked(folder/"pre-roll-standing.npz",br["standing_sha256"])) as z:
            motor=z["actual_target"][217:300,worlds]
        data.append((flags,angles,rate,motor))
    timing=[]
    for i,w in enumerate(worlds):
        t=int(events[w]["first_changed"])
        for x,y in ((0,1),(0,2),(1,2)):
            diffs=[np.max(abs(a[:,i].astype(float)-b[:,i].astype(float)),axis=-1)
                   for a,b in zip(data[x],data[y])]
            row=dict(world=w,reference=roles[x],other=roles[y],verified_change=t)
            for key,gap,threshold,base in zip(("contact","angle","rate","packet"),diffs,(0,.01,.1,3e-5),(318,318,318,317)):
                hits=np.flatnonzero(gap>threshold)
                row[key+"_first_difference"]=int(hits[0])+base if len(hits) else ""
                row[key+"_early_peak"]=float(gap[:max(t-base+int(base==318),0)].max(initial=0))
            timing.append(row)
    with (out/"timing.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=timing[0])
        writer.writeheader()
        writer.writerows(timing)
    for r in timing:
        if r["world"] in [176,223,677]:
            print(r["world"],r["reference"],r["other"],r["verified_change"],r["contact_first_difference"],r["packet_first_difference"])

if __name__=="__main__":main()
