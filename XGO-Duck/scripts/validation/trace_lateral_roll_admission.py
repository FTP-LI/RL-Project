"""Classify command misses before/after roll and inspect observable input histories."""
import csv,json
from pathlib import Path
import numpy as np
from compare_world216_entry import ROOT,verified

def main():
    name="roll-entry-lateral-median";out=ROOT/"records/reports"/name
    n=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["online_route_with_entry_receipts"]
    p=verified(ROOT/n["collection"],n["collection_sha256"]);col=json.loads(p.read_bytes())
    cfg=json.loads(verified(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes())
    groups={w:k for k,ids in cfg["seven_command"]["groups"].items() for w in ids}
    allrows=[];counts=[]
    for role in ("selected-first","selected-repeat"):
        folder=ROOT/"records/evaluations"/name/role
        ra,rb,rc=[json.loads((folder/arm/"result.json").read_bytes()) for arm in ("original-a","original-b","lateral-median")]
        a,b,c=[set(r["admitted"]) for r in (ra,rb,rc)];entered=set(rc["entered"])
        branch=col["branches"][role];entry,=(r for r in branch["boundaries"] if r["control"]==600)
        with np.load(verified(p.parent/role/entry["file"],entry["sha256"])) as z:
            current=z["actor_input"][:,4]
        with np.load(verified(p.parent/role/"pre-roll-standing.npz",branch["standing_sha256"])) as z:
            history=z["actor_input"][-20:,:,4];median=np.median(history,axis=0)
            mad=np.median(abs(history-median),axis=0)
        with np.load(folder/"lateral-median/entry.npz") as z:
            targets=dict(zip(z["worlds"],z["target"]-z["original"]))
        for w in range(896):
            delta=targets.get(w)
            allrows.append(dict(snapshot=role,world=w,command=groups[w],entered=int(w in entered),
                                original_a=int(w in a),original_b=int(w in b),candidate=int(w in c),
                                current_y=current[w],median_y=median[w],delta_y=median[w]-current[w],
                                median_abs_deviation=mad[w],head_yaw_target_change_rad=delta[7] if delta is not None else "",
                                largest_target_change_rad=max(abs(delta)) if delta is not None else ""))
        for cmd,ids in cfg["seven_command"]["groups"].items():
            worlds=set(ids)
            counts.append(dict(snapshot=role,command=cmd,admitted=len(worlds&c),before_roll=len(worlds-entered),
                               during_or_after_roll=len((worlds&entered)-c),new_vs_both=len((worlds&c)-(a|b)),
                               lost_vs_both=len((worlds&a&b)-c),lost_ids=" ".join(map(str,sorted((worlds&a&b)-c)))))
    for name,data in (("admission-stages.csv",counts),("lateral-observation-and-outcomes.csv",allrows)):
        with (out/name).open("w",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=data[0]);wr.writeheader();wr.writerows(data)
    for r in allrows:
        if r["snapshot"]=="selected-repeat" and (r["world"]==244 or r["command"]=="forward" and r["entered"] and not r["candidate"]):
            print(r["world"],*[round(float(r[k]),4) for k in ("delta_y","median_abs_deviation","head_yaw_target_change_rad","largest_target_change_rad")])

if __name__=="__main__":
    main()
