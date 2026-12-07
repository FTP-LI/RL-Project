"""Verify native 896-world fork receipts and the archived foot-contact endpoint for world 216."""
import csv,json
from compare_world216_entry import ROOT,REPORT,verified
import numpy as np


def main():
    nodes=json.loads((ROOT/"project.json").read_bytes())["goal_execution"];rows=[]
    for k in ("roll_entry_knee_pulse","roll_midpoint_neck_contact"):
        node=nodes[k];f=verified(ROOT/node["collection"],node["collection_sha256"])
        c=json.loads(f.read_bytes());assert c["status"]=="collected"
        refs=c["roll_fork"];a=refs["selected-first"];assert all(p==a for p in refs.values())
        assert a["physical"]["counters"]==[600,3000]
        for role,b in c["branches"].items():
            sub=f.parent/role
            assert json.loads((sub/"roll-snapshot.json").read_bytes())==a
            p,=[p for p in b["chunks"] if p["first"]<=615<=p["last"]]
            with np.load(verified(sub/p["file"],p["sha256"])) as z:
                i=615-p["first"];left,right=z["foot_contact"][i,216];head=z["head_contact"][i,216]
            rows.append(dict(experiment=k,arm=role,physical_sha256=a["physical"]["state_sha256"],
                controller_sha256=a["controller_sha256"],restored_fields=a["physical"]["fields"],step=615,
                left=int(left),right=int(right),head=int(head),command_admitted=int(216 in b["command_entry_worlds"])))
    with (REPORT/"world216-native-fork-check.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for r in rows:print(r["experiment"],r["arm"],r["right"],r["head"],r["command_admitted"])


if __name__=="__main__":main()
