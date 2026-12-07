"""Replay an alternative sagittal reference on recorded observations without changing the physics."""
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np

stage="getup-standing-foot-bearing"
root=Path(__file__).resolve().parents[2]
out=root/"records/reports"/stage
def rows(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))

def main():
    src=root/"records/evaluations"/stage
    cfg=json.loads((root/"configs/experiments/getup_standing_foot_bearing.json").read_bytes())
    joint=cfg["walking"]["joint_names"].index("right_hip_pitch")
    lo,hi=cfg["environment"]["joint_limits"][joint]
    packets={(r["role"],r["world"],r["control"]):r for r in json.loads((src/"standing-transfer.json").read_bytes())}
    terminal={(r["role"],int(r["world"])):r for r in rows("terminal-components.csv")}
    groups=defaultdict(list)
    for r in rows("bearing-components.csv"):
        if r["role"] in ("first-support-a","first-support-b"):
            groups[r["role"],int(r["world"])].append(r)
    summary=[]
    for (role,w),trace in groups.items():
        lowest=0.
        stop=int(terminal[role,w]["first_failed_step"] or 551)
        old=[];new=[];differences=[]
        for r in trace:
            k=int(r["control"]);delta=float(r["total_angle_rad"])
            lowest=min(lowest,delta)
            if r["loaded"]=="0" or k>=stop:
                continue
            p=packets[role,w,k]
            old_target=p["actual"][joint];previous=p["previous"][joint]
            def dose(growth):
                request=old_target-min(.04,max(0.,growth))
                return float(np.clip(np.clip(request,lo,hi),previous-.04,previous+.04)-old_target)
            old_offset=dose(delta);new_offset=dose(delta-lowest)
            if abs(new_offset-old_offset)>3e-5:differences.append(abs(new_offset-old_offset))
            if abs(old_offset)>3e-5:old.append(k)
            if abs(new_offset)>3e-5:new.append(k)
        summary.append(dict(role=role,world=w,terminal=terminal[role,w]["terminal"],first_failed_step=stop if stop<551 else "",
                   current_first=old[0] if old else "",current_controls=len(old),
                   running_min_first=new[0] if new else "",running_min_controls=len(new),changed_vs_current=len(differences),peak_difference_rad=max(differences,default=0.)))
    with (out/"reference-screen.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=summary[0]);writer.writeheader();writer.writerows(summary)
    print(*[r for r in summary if r["world"] in (176,677)],sep="\n")

if __name__=="__main__":main()
