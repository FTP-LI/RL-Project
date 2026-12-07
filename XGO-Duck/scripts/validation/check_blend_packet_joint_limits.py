"""Explain per-joint clipping at each actual one-packet intervention."""
import csv
import json
import numpy as np
from compare_world216_entry import ROOT,verified


def main():
    key="getup_blend_one_packet"
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][key]
    path=verified(ROOT/node["collection"],node["collection_sha256"])
    col=json.loads(path.read_bytes());cfg=json.loads(verified(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    events=json.loads(verified(path.parent/"blend-pause.json",col["blend_pause_sha256"]).read_bytes())
    transfers=json.loads(verified(path.parent/"standing-transfer.json",col["standing_transfer_sha256"]).read_bytes())
    tr={(t["role"],t["world"],t["control"]):t for t in transfers}
    limits=np.array(cfg["environment"]["joint_limits"]);rows=[]
    for e in events:
        if not e["applied"]:continue
        t=tr[e["role"],e["world"],e["control"]]
        origin,stand,previous=map(np.array,(t["original_target"],t["standing_target"],t["previous"]))
        delta=stand-origin
        usual=origin+delta*t["alpha"]
        pause=origin+delta*(t["alpha"]-1/cfg["upright_transfer"]["blend_controls"])
        def deliver(target):return previous+np.clip(np.clip(target,*limits.T)-previous,-.04,.04)
        np.testing.assert_allclose(deliver(usual),e["usual_target"],atol=3e-6,rtol=0)
        np.testing.assert_allclose(deliver(pause),e["paused_target"],atol=3e-6,rtol=0)
        for j,name in enumerate(cfg["walking"]["joint_names"]):
            rows.append(dict(world=e["world"],control=e["control"],joint=name,before_limits_rad=pause[j]-usual[j],
                after_angle_limits_rad=np.clip(pause,*limits.T)[j]-np.clip(usual,*limits.T)[j],
                delivered_difference_rad=e["paused_target"][j]-e["usual_target"][j]))
    p=ROOT/"records/reports/getup-blend-one-packet/limits-by-joint.csv"
    with p.open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    for w in sorted({r["world"] for r in rows}):
        group=[r for r in rows if r["world"]==w]
        print(w,[(k,max(abs(r[k]) for r in group)) for k in ("before_limits_rad","after_angle_limits_rad","delivered_difference_rad")])


if __name__=="__main__":main()
