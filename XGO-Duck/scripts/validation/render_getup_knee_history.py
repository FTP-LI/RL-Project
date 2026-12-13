"""Measure response delay and show knee history alongside the physical hold criteria."""
import csv
from unittest.mock import patch
import numpy as np
import render_getup_early_blend as video

STAGE="getup-standing-knee-history"
OUT=video.ROOT/"records/reports"/STAGE
LABELS=["19 deg A","19 deg B","Knee history"]


def main():
    with patch.multiple(video,STAGE=STAGE,OUT=OUT,LABELS=LABELS):
        cfg,roles,onset,traces,series=video.collect()
        video.draw(roles,series)
        with (OUT/"history-delivery.csv").open() as f:
            rows=list(csv.DictReader(f))
        with (OUT/"terminal-components.csv").open() as f:
            final={(r["role"],int(r["world"])):r for r in csv.DictReader(f)}
        cand=roles[-1]
        timing=[]
        delivery={}
        for i,w in enumerate(video.WORLDS):
            sent=[r for r in rows if r["role"]==cand and int(r["world"])==w and int(r["delivered"])]
            first=int(sent[0]["control"]) if sent else None
            delivery[w]=first
            delivery[w,"ticks"]={int(r["control"]) for r in sent}
            for role in roles[:2]:
                def extract(key,r):
                    return traces[r][key][392-175:,i]
                def earliest(mask):
                    idx=np.flatnonzero(mask)
                    return int(392+idx[0]) if len(idx) else None
                contact=earliest((extract("head_contact",role)!=extract("head_contact",cand))|
                         (extract("original_feet",role)!=extract("original_feet",cand)).any(axis=1))
                speed=earliest(np.linalg.norm(extract("angular_velocity",role)-extract("angular_velocity",cand),axis=1)>.1)
                joints=earliest(np.max(np.abs(extract("qpos",role)[:,7:]-extract("qpos",cand)[:,7:]),axis=1)>.01)
                timing.append(dict(world=w,reference=role,first_delivered=first,first_speed_difference_over_0p1=speed,
                    first_contact_difference=contact,first_joint_difference_over_0p01=joints,
                    original_first_failed_step=final[role,w]["first_failed_step"],
                    candidate_first_failed_step=final[cand,w]["first_failed_step"],
                    first_joint=sent[0]["peak_joint"] if sent else "",first_delta_rad=sent[0]["delta_rad"] if sent else ""))
        with (OUT/"response-timing.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=timing[0])
            writer.writeheader()
            writer.writerows(timing)
        print(timing,flush=True)
        video.render(cfg,roles,onset,traces,delivery)


if __name__=="__main__":
    main()
