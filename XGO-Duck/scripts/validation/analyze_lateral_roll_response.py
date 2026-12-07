"""Track how a changed roll input travels through targets, joints and contacts in paired replays."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
STAGE="roll-entry-lateral-response"
ARMS=("original-a","original-b","lateral-median")


def two_outside(a,b,c,threshold):
    excess=np.maximum(c-np.maximum(a,b),np.minimum(a,b)-c)
    both=(excess[:-1]>threshold)&(excess[1:]>threshold)&((c[:-1]-a[:-1])*(c[1:]-a[1:])>0)
    return np.flatnonzero(both)


def write(folder,name,rows):
    with (folder/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def main():
    out=ROOT/"records/reports"/STAGE;out.mkdir(exist_ok=True,parents=True)
    source=ROOT/"records/evaluations"/STAGE/"selected-repeat"
    prior=ROOT/"records/evaluations/roll-entry-lateral-median/selected-repeat"
    protocol=json.loads((ROOT/"configs/experiments/online_route_with_entry_receipts.json").read_bytes())
    collection=json.loads((ROOT/"records/evaluations/online-route-with-entry-receipts/collection.json").read_bytes())
    names=protocol["walking"]["joint_names"];addr=collection["qpos_joint_addresses"]
    traces=[];results=[];old=[]
    for arm in ARMS:
        results.append(json.loads((source/arm/"result.json").read_bytes()))
        old.append(json.loads((prior/arm/"result.json").read_bytes()))
        assert results[-1]["snapshot_sha256"]==old[-1]["snapshot_sha256"]
        assert results[-1]["guard"] is None and results[-1]["steps"]==525
        with np.load(source/arm/"paired-motion.npz") as z:
            traces.append(dict(z))
        assert len(traces[-1]["state"])==160
    a,b,c=traces
    np.testing.assert_array_equal(a["worlds"],b["worlds"])
    np.testing.assert_array_equal(a["worlds"],c["worlds"])
    summary=[];joints=[];contacts=[]
    for j,world in enumerate(a["worlds"]):
        first=[]
        for h,name in enumerate(names):
            target=c["policy_target"][0,j,h]-a["policy_target"][0,j,h]
            assert abs(a["policy_target"][0,j,h]-b["policy_target"][0,j,h])<3e-5
            values=[t["qpos"][:,j,addr[h]] for t in traces]
            sep=two_outside(*values,.01)
            if len(sep):first.append((int(sep[0]),name))
            joints.append(dict(world=world,joint=name,initial_target_change_rad=target,
                               first_two_pose_steps_outside_both=int(c["state"][sep[0]]) if len(sep) else "",
                               qpos_a_40ms=values[0][1],qpos_b_40ms=values[1][1],qpos_c_40ms=values[2][1]))
        contact_first=None
        for i,state in enumerate(c["state"]):
            patterns=[tuple(np.r_[t["head_contact"][i,j],t["foot_contact"][i,j]].astype(int)) for t in traces]
            outside=patterns[2] not in patterns[:2]
            if outside and contact_first is None:contact_first=int(state)
            contacts.append(dict(world=world,state=state,elapsed_ms=int(state-600)*20,
                                 **{arm:"".join(map(str,cols)) for arm,cols in zip(ARMS,patterns)}))
        earliest=min((v[0] for v in first),default=None)
        summary.append(dict(world=world,first_joint_state=int(c["state"][earliest]) if earliest is not None else "",
                            earliest_joints=" ".join(name for i,name in first if i==earliest),first_contact_state=contact_first,
                            prior_results="".join(str(int(world in r["admitted"])) for r in old),
                            current_results="".join(str(int(world in r["admitted"])) for r in results),
                            first_head_steps=" ".join(str(next((s for s,h in zip(t["state"],t["head_contact"][:,j]) if h),"-")) for t in traces)))
    write(out,"per-scene.csv",summary);write(out,"joint-response.csv",joints);write(out,"contact-order.csv",contacts)
    print(summary)


if __name__=="__main__":
    main()
