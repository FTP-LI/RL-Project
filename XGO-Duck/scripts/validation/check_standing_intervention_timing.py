"""Check motor exposure against earlier physical divergence from a restored standing snapshot."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from classify_online_roll_failures import ROOT,checked
from roll_metrics import rotation


def main(stage):
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    src=checked(ROOT/node["collection"],node["collection_sha256"]);col=json.loads(src.read_bytes())
    roles=list(col["late_fork"]);first=col["late_control"]
    assert len(roles)==3 and roles[:2]==["first-support-a","first-support-b"]
    out=ROOT/"records/reports"/stage
    with (out/"corrected-targets.csv").open() as f:
        changed=list(csv.DictReader(f))
    with (out/"world-results.csv").open() as f:worlds=list(csv.DictReader(f))
    rows=[]
    for w in (176,223,677):
        traces=[]
        for role in roles:
            d={}
            for c in col["branches"][role]["chunks"]:
                if c["last"]<=first or c["first"]>550:continue
                with np.load(checked(src.parent/role/c["file"],c["sha256"])) as z:
                    for k,angles,flags in zip(z["control"],z["joint_positions"][:,w],np.column_stack((z["head_contact"][:,w],z["foot_contact"][:,w]))):
                        if first<k<=550:d[int(k)]=(angles,flags)
            traces.append(d)
        for ix,role in enumerate(roles[:2]):
            sent=[int(r["control"]) for r in changed if int(r["world"])==w and float(r["target_change_rad"])>3e-5]
            if not sent:continue
            first_change=min(sent)
            angles=[k for k in sorted(traces[ix]) if np.max(abs(traces[ix][k][0]-traces[2][k][0]))>.01]
            contacts=[k for k in sorted(traces[ix]) if not np.array_equal(traces[ix][k][1],traces[2][k][1])]
            rows.append(dict(world=w,original=role,first_delivered_control=first_change,
                first_affected_state=first_change+1,first_joint_difference_over_0p01=next(iter(angles),""),
                first_contact_difference=next(iter(contacts),""),original_complete=next(r["complete"] for r in worlds if r["role"]==role and int(r["world"])==w),
                candidate_complete=next(r["complete"] for r in worlds if r["role"]==roles[2] and int(r["world"])==w)))
    with (out/"intervention-timing.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    print(rows)


if __name__=="__main__":main(sys.argv[1])
