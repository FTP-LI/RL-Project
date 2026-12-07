"""Compare delivered targets and resulting joint angles at the standing handoff."""
import argparse
import csv
import numpy as np
from review_ground_reaction import read,ROOT
from review_path_window import OUT


def pair(folder, candidate, names, addr):
    paths=[folder/(r+".npz") for r in ("original-a",candidate)]
    arms=[]
    for path in paths:
        with np.load(path) as z:
            arms.append((z["targets"],z["qpos"]))
    steps=min(40,len(arms[0][0]),len(arms[1][0]))
    rows=[]
    for k in range(steps):
        # Commands precede five 4ms physical samples. Compare the resulting end-of-packet angles.
        idx=5*k+4
        a,q=arms[0];b,p=arms[1]
        for j,name in enumerate(names):
            rows.append(dict(role=candidate,world=int(folder.name.split("-")[-1]),ms=20*(k+1),joint=name,
                             control_delta_rad=float(b[k,j]-a[k,j]),measured_delta_rad=float(p[idx,addr[j]]-q[idx,addr[j]])))
    return rows


def main(partial):
    nodes=read(ROOT/"project.json")["goal_execution"]
    cfg=nodes["getup_dwell_timing"];names=read(ROOT/cfg["protocol"],cfg["protocol_sha256"])["walking"]["joint_names"]
    cases=sorted(OUT.glob("seed-*/receipt.json"))
    if not partial and len(cases)!=6:raise ValueError("Expected six completed cases")
    rows=[]
    for path in cases:
        seed=read(path)["seed"]
        node=nodes[f"nominal_low_friction_roll_multi_entry_bank_s{seed}"]
        addr=read(ROOT/node["collection"],node["collection_sha256"])["qpos_joint_addresses"]
        for role in ("original-b","path-window"):rows.extend(pair(path.parent,role,names,addr))
    if rows:
        with (OUT/("joint-response-partial.csv" if partial else "joint-response.csv")).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(len(rows),"joint/time/branch comparisons")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--partial",action="store_true")
    main(parser.parse_args().partial)
