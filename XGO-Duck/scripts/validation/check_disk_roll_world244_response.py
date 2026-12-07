"""Trace a changed first joint target through measured motion before world 244's roll landing."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
STAGE="roll-entry-lateral-median"


def main():
    folder=ROOT/"records/evaluations"/STAGE
    out=ROOT/"records/reports"/STAGE
    out.mkdir(exist_ok=True)
    source=ROOT/"records/evaluations/online-route-with-entry-receipts/collection.json"
    model=json.loads(source.read_bytes())
    names=json.loads((ROOT/"configs/experiments/online_route_with_entry_receipts.json").read_bytes())["walking"]["joint_names"]
    ix=names.index("head_yaw");address=model["qpos_joint_addresses"][ix]
    rows=[];comparisons=[]
    for role in ("selected-first","selected-repeat"):
        trace={}
        for arm in ("original-a","original-b","lateral-median"):
            path=folder/role/arm
            with np.load(path/"entry.npz") as z:
                i=np.flatnonzero(z["worlds"]==244).item()
                target=z["target"][i];reference=z["original"][i]
            with np.load(path/"world-244-poses.npz") as z:
                q=z["qpos"].copy()
            with (path/"disk-continuation.csv").open() as f:
                metrics=list(csv.DictReader(f))
            assert len(q)==len(metrics)==525
            first_head=next((int(r["step"]) for r in metrics if r["head"]=="1"),None)
            result=json.loads((path/"result.json").read_bytes())
            trace[arm]=q[:,address]
            for step in (601,602,603,605,610,614,620,654,700,757,1125):
                j=step-601
                rows.append(dict(snapshot=role,arm=arm,control=step,elapsed_ms=(step-600)*20,
                                 first_head_contact=first_head,head_contact=int(metrics[j]["head"]),
                                 first_head_target_rad=target[ix],first_target_delta_rad=target[ix]-reference[ix],
                                 max_first_target_change_rad=np.max(abs(target-reference)),
                                 head_yaw_measured_rad=q[j,address],trunk_height_m=q[j,2],
                                 landed=int(244 in result["landed"]),admitted=int(244 in result["admitted"])))
        a,b,c=[trace[k] for k in ("original-a","original-b","lateral-median")]
        sep=np.maximum(c-np.maximum(a,b),np.minimum(a,b)-c)
        # Keep the case independent of absolute rotation direction; compare with BOTH controls.
        win=next((j for j in range(54) if min(sep[j:j+2])>.01),None)
        comparisons.append(dict(snapshot=role,first_two_steps_outside_both_by_0p01rad="" if win is None else 601+win,
                                candidate_at_40ms=c[1],original_a_at_40ms=a[1],original_b_at_40ms=b[1]))
    for name,data in (("world244-response.csv",rows),("world244-separation.csv",comparisons)):
        with (out/name).open("w",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=data[0]);wr.writeheader();wr.writerows(data)
    print(comparisons)


if __name__=="__main__":
    main()
