"""Measure the first commanded travel against actual stance duration for each entry."""
import json
import math
import numpy as np
from check_getup_neck_target_handoff import ROOT, checked, write_rows


def main():
    key="getup_transfer_tilt"
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][key]
    src=checked(ROOT/node["collection"],node["collection_sha256"]);col=json.loads(src.read_bytes())
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    folder=src.parent
    packets=json.loads(checked(folder/"standing-transfer.json",col["standing_transfer_sha256"]).read_bytes())
    out=ROOT/"records/reports/getup-transfer-tilt"
    rows=[]
    for role in cfg["standing_pair"]["roles"][1:]:
        by_world={}
        for e in packets:
            if e["role"]==role:by_world.setdefault(e["world"],[]).append(e)
        for w,entries in by_world.items():
            e=entries[0];k=e["first"]
            previous=np.array(e["previous"])
            gap=np.array(e["standing_target"])-previous
            limits=np.array(cfg["environment"]["joint_limits"])
            available=np.clip(e["standing_target"],limits[:,0],limits[:,1])-previous
            joint=int(np.argmax(abs(available)))
            ticks=math.ceil(abs(available[joint])/.04)
            earliest_light=None
            for i in range(1,len(entries)):
                if all(min(v["feet_bw"])<.1 for v in entries[i-1:i+1]):
                    earliest_light=20*(entries[i-1]["control"]-k);break
            first_head=next((20*(r["control"]-k) for r in entries if r["head"]),None)
            first_ten=entries[:10];index=cfg["walking"]["joint_names"].index("head_yaw")
            head_rate_cap=sum(abs(r["actual"][index]-r["previous"][index])>=.03999 for r in first_ten)
            rows.append(dict(role=role,world=w,first_control=k,largest_projected_gap_joint=cfg["walking"]["joint_names"][joint],
                raw_gap_rad=gap[joint],projected_gap_rad=available[joint],min_travel_ms_to_initial_projected_goal=20*ticks,
                first_two_light_foot_ms=earliest_light,first_new_head_contact_ms=first_head,
                head_yaw_at_rate_limit_in_first_ten=head_rate_cap,observed_controls=len(first_ten)))
    write_rows(out/"handoff-travel.csv",rows)
    print([r for r in rows if r["world"] in (223,428)])


if __name__=="__main__":
    main()
