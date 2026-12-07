"""Check one-packet causal yaw prediction and actuator headroom before another native trial."""
import csv,json
from collections import defaultdict
import numpy as np
from compare_world216_entry import ROOT,verified
from standing_yaw_damping import correction


def main():
    stage="getup-supported-yaw-damping";out=ROOT/"records/reports"/stage
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    src=verified(ROOT/node["collection"],node["collection_sha256"]);col=json.loads(src.read_bytes())
    cfg=json.loads(verified(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    ts=json.loads(verified(src.parent/"standing-transfer.json",col["standing_transfer_sha256"]).read_bytes())
    joint=cfg["walking"]["joint_names"].index("right_hip_yaw");limits=cfg["environment"]["joint_limits"][joint];records=[]
    for role in col["late_fork"]:
        br=col["branches"][role];sub=src.parent/role
        with np.load(verified(sub/"pre-roll-standing.npz",br["standing_sha256"])) as z:
            observed=z["actor_input"][:,:,2]
        events=[t for t in ts if t["role"]==role and t["control"]<=410 and not t["head"] and min(t["feet_bw"])>=.10]
        ids=sorted({t["world"] for t in events});state={}
        for c in br["chunks"]:
            if c["last"]<365 or c["first"]>411:continue
            with np.load(verified(sub/c["file"],c["sha256"])) as z:state.update(zip(z["control"],z["angular_velocity"][:,ids,2]))
        for t in events:
            w=t["world"];k=t["control"];v=float(observed[k-100,w]);last=float(observed[k-101,w])
            if abs(v)<=.3 or v*last<=0 or abs(v)<=abs(last):continue
            forecast=v+(v-last)
            usual=np.clip(t["original_target"][joint]+t["alpha"]*(t["standing_target"][joint]-t["original_target"][joint]),*limits)
            prev=t["previous"][joint]
            usual=prev+np.clip(usual-prev,-.04,.04)
            def deliver(yaw):
                return prev+np.clip(np.clip(usual+correction(yaw,.02),*limits)-prev,-.04,.04)
            next_yaw=float(state[k+1][ids.index(w)])
            records.append(dict(role=role,world=w,step=k,measured=v,prior=last,forecast=forecast,next_physical=next_yaw,
                current_abs_error=abs(v-next_yaw),forecast_abs_error=abs(forecast-next_yaw),
                delivered_difference_rad=deliver(forecast)-deliver(v)))
    with (out/"one-packet-forecast-screen.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=records[0]);wr.writeheader();wr.writerows(records)
    for w in (176,223,677):
        for role in col["late_fork"]:
            rs=[r for r in records if r["world"]==w and r["role"]==role and r["step"]<=400]
            if rs:print(w,role,len(rs),*[round(float(np.mean([r[k] for r in rs])),3) for k in ("current_abs_error","forecast_abs_error")],sum(abs(r["delivered_difference_rad"])>3e-5 for r in rs))


if __name__=="__main__":main()
