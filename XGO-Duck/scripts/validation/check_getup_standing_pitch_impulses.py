"""Resolve the 100 ms pre-miss pitch impulse into fore-aft friction and vertical loading."""
import csv
import json
from pathlib import Path

import numpy as np
from classify_online_roll_failures import ROOT,checked
from roll_metrics import rotation

STAGE="getup-standing-yaw-wrench"
OUT=ROOT/"records/reports/getup-standing-rotation-axes"


def main():
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][STAGE.replace("-","_")]
    col=checked(ROOT/node["collection"],node["collection_sha256"])
    data=json.loads(col.read_bytes())
    with (ROOT/"records/reports"/STAGE/"matched-before-miss.csv").open() as f:
        events=list(csv.DictReader(f))
    rows=[]
    for arm,br in data["branches"].items():
        if "standing_wrench_sha256" not in br:continue
        with np.load(checked(col.parent/arm/"standing-wrench.npz",br["standing_wrench_sha256"])) as z:
            control=z["control"];ids=z["worlds"].tolist()
            c,com,dt,qpos,count=[z[key] for key in ("contacts","com","dt","qpos","count")]
            for ref in (176,677):
                for peer in (ref,404,428):
                    aligned=[r for r in events if r["role"]==arm and int(r["reference"])==ref and int(r["peer"])==peer]
                    if len(aligned)!=5 or (ref!=peer and aligned[0]["complete"]!="1"):continue
                    j=ids.index(peer);mask=np.isin(control,[int(r["control"]) for r in aligned]);assert mask.sum()==25
                    # Hold the heading axis fixed for the integral over this short interval.
                    axis=rotation(qpos[mask,j,3:7][0])[:2,0]
                    axis=axis/np.linalg.norm(axis)
                    lateral=np.array([-axis[1],axis[0],0.])
                    ct=c[mask,j].astype(float);rel=ct[:,:,1:4]-com[mask,j,None,:];force=ct[:,:,4:7]
                    valid=np.arange(ct.shape[1])[None,:]<count[mask,j,None]
                    all_terms=np.cross(rel,force)@lateral+ct[:,:,7:]@lateral
                    fore=rel[:,:,2]*(force[:,:,:2]@axis)
                    vertical=-(rel[:,:,:2]@axis)*force[:,:,2]
                    couple=ct[:,:,7:]@lateral
                    np.testing.assert_allclose(all_terms,fore+vertical+couple,atol=1e-8)
                    for label,group in enumerate(("other","head","left","right")):
                        weights=1000*dt[mask,j,None]*(valid&(ct[:,:,0]==label))
                        vals=[(v*weights).sum() for v in (fore,vertical,couple,all_terms)]
                        rows.append(dict(role=arm,reference=ref,world=peer,successful_reference=int(ref!=peer),
                                         group=group,fore_force_mNms=vals[0],vertical_force_mNms=vals[1],
                                         contact_couple_mNms=vals[2],pitch_impulse_mNms=vals[3]))
    with (OUT/"pitch-ground-impulses.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    for ref in (176,677):
        for g in ("head","left","right"):
            pairs=[]
            for fail in [r for r in rows if r["reference"]==r["world"]==ref and r["group"]==g]:
                peers=[r for r in rows if r["reference"]==ref and r["role"]==fail["role"] and r["group"]==g and r["successful_reference"]]
                pairs.extend(fail["pitch_impulse_mNms"]-p["pitch_impulse_mNms"] for p in peers)
            print(ref,g,"pairs",len(pairs),"median excess",np.median(pairs),"positive",sum(v>0 for v in pairs))


if __name__=="__main__":
    main()
