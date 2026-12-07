"""Compare measured tilt growth, foot contacts and joint tracking across all online handoffs."""
import csv,json
from pathlib import Path
import numpy as np
from compare_world216_entry import ROOT,verified

SRC="online_route_with_entry_receipts"
OUT=ROOT/"records/reports/standing-handoff-motion"


def rate(g,omega):
    horizontal=np.linalg.norm(g[:2])
    return np.degrees((g[0]*omega[1]-g[1]*omega[0])/horizontal) if horizontal>1e-6 else np.nan


def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def main():
    nodes=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    n=nodes[SRC];file=verified(ROOT/n["collection"],n["collection_sha256"])
    data=json.loads(file.read_bytes());p=json.loads(verified(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes())
    names=p["walking"]["joint_names"];addresses=data["qpos_joint_addresses"];OUT.mkdir(exist_ok=True)
    summary=[];rows=[];joint_rows=[]
    for arm,br in data["branches"].items():
        sub=file.parent/arm
        events=json.loads(verified(sub/"pivot-journal/live-standing-handoffs.json",br["handoff_sha256"]).read_bytes())
        start={r["world"]:r["control"] for r in events};ids=sorted(start)
        with np.load(verified(sub/"pre-roll-standing.npz",br["standing_sha256"])) as z:
            x=z["actor_input"][:,ids,:6];targets=z["actual_target"][:,ids];standing=z["mode"][450,ids]==1
        frames={};keys=("qpos","qvel","foot_contact","head_contact","angular_velocity")
        for part in br["chunks"]:
            if part["last"]<min(start.values())-10 or part["first"]>550:continue
            with np.load(verified(sub/part["file"],part["sha256"])) as z:
                frames.update((int(k),vs) for k,*vs in zip(z["control"],*(z[key][:,ids] for key in keys)))
        for i,w in enumerate(ids):
            series=[]
            for k in range(start[w]-10,551):
                q,v,feet,head,omega=(f[i] for f in frames[k]);a,b,c,d=q[3:7].astype(float)/np.linalg.norm(q[3:7].astype(float))
                g=np.array([-2*(b*d-a*c),-2*(c*d+a*b),-(1-2*(b*b+c*c))]);obs=x[k-100,i]
                r=dict(arm=arm,world=w,standing=int(standing[i]),ms=20*(k-start[w]),step=k,tilt=float(np.degrees(np.arccos(np.clip(-g[2],-1,1)))),
                    tilt_rate=rate(g,omega),observed_rate=rate(obs[3:6],obs[:3]),observed_tilt=float(np.degrees(np.arccos(-obs[5]/np.linalg.norm(obs[3:6])))),
                    left=int(feet[0]),right=int(feet[1]),head=int(head),z=float(q[2]),speed=float(np.linalg.norm(omega)))
                rows.append(r);series.append(r)
                if w in (404,672,677) and -100<=r["ms"]<=200:
                    for j,name in enumerate(names):
                        joint_rows.append(dict(arm=arm,world=w,ms=r["ms"],name=name,command_rad=float(targets[k-100,i,j]),
                            measured_rad=float(q[addresses[j]]),velocity_rad_s=float(v[addresses[j]-1])))
            entry=series[10];post=series[10:]
            def first(pred):return next((v["ms"] for v in post if pred(v)),"")
            summary.append(dict(arm=arm,world=w,standing=int(standing[i]),entry=start[w],tilt=entry["tilt"],tilt_rate=entry["tilt_rate"],
                observed_rate=entry["observed_rate"],first_foot_loss_ms=first(lambda v:not(v["left"] and v["right"])),
                first_head_ms=first(lambda v:v["head"]),tilt_change_first_100ms=post[5]["tilt"]-entry["tilt"],tilt_change_first_200ms=post[10]["tilt"]-entry["tilt"]))
    save("all-handoffs.csv",summary);save("physical-timeline.csv",rows);save("joint-tracking.csv",joint_rows)
    for r in summary:
        if r["world"] in (404,672,677):print(r)


if __name__=="__main__":main()
