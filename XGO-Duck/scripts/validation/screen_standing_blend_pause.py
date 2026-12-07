"""Check exposure before a same-snapshot experiment on the standing blend clock."""
import csv
import json
from collections import defaultdict
import numpy as np
from compare_world216_entry import ROOT, verified


def main():
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_outward_rate"]
    src=verified(ROOT/node["collection"],node["collection_sha256"])
    col=json.loads(src.read_bytes())
    cfg=json.loads(verified(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    gate=cfg["upright_transfer"]
    limits=np.asarray(cfg["environment"]["joint_limits"])
    points=defaultdict(list)
    for e in json.loads(verified(src.parent/"standing-transfer.json",col["standing_transfer_sha256"]).read_bytes()):
        if e["role"] in ("first-support-a","first-support-b"):
            points[e["role"],e["world"]].append(e)
    rows=[]
    for (role,w),series in points.items():
        count=0;longest=0;first=None
        for e in series:
            if e["alpha"]>=1:
                break
            elevated=e["observed_tilt_deg"]>gate["tilt_deg"]
            count=count+1 if elevated else 0
            longest=max(count,longest)
            if count<2 or e["head"] or min(e["feet_bw"])<gate["min_foot_bw"] or first is not None:
                continue
            alpha=e["alpha"]
            before=np.asarray(e["previous"])
            origin=np.asarray(e["original_target"])
            standing=np.asarray(e["standing_target"])
            def deliver(a):
                request=np.clip(origin+(standing-origin)*a,*limits.T)
                return before+np.clip(request-before,-.04,.04)
            np.testing.assert_allclose(deliver(alpha),e["actual"],atol=2e-6,rtol=0)
            delta=abs(deliver(alpha-1/gate["blend_controls"])-e["actual"])
            first=dict(step=e["control"],ms=(e["control"]-e["first"])*20,peak_rad=float(delta.max()),
                       joint=cfg["walking"]["joint_names"][int(np.argmax(delta))])
        rows.append(dict(role=role,world=w,longest_above_15_ms=20*longest,
                         **(first or dict(step="",ms="",peak_rad=0,joint=""))))
    p=ROOT/"records/reports/getup-outward-rate/next-blend-screen.csv"
    with p.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for row in rows:
        if row["world"] in (176,223,677):
            print(row)


if __name__=="__main__":
    main()
