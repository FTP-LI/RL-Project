"""Check cross-branch divergence relative to the first verified right-hip correction."""
import csv,json
import numpy as np
from compare_world216_entry import ROOT,verified

def main():
    stage="getup-supported-yaw-damping";out=ROOT/"records/reports"/stage
    n=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    path=verified(ROOT/n["collection"],n["collection_sha256"]);col=json.loads(path.read_bytes())
    cfg=json.loads(verified(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes())
    roles=cfg["standing_pair"]["roles"][1:];j=cfg["walking"]["joint_names"].index("right_hip_yaw")
    with (out/"corrected-targets.csv").open() as f:doses=list(csv.DictReader(f))
    ids=sorted({int(r["world"]) for r in doses if float(r["target_change_rad"])>3e-5})
    states={};targets={}
    for role in roles:
        br=col["branches"][role];sub=path.parent/role
        with np.load(verified(sub/"pre-roll-standing.npz",br["standing_sha256"])) as z:targets[role]=z["actual_target"][:,ids,j]
        states[role]={}
        for c in br["chunks"]:
            if c["last"]<366 or c["first"]>550:continue
            with np.load(verified(sub/c["file"],c["sha256"])) as z:
                states[role].update(zip(z["control"],z["angular_velocity"][:,ids,2]))
    rows=[]
    for i,w in enumerate(ids):
        first=min(int(r["control"]) for r in doses if int(r["world"])==w and float(r["target_change_rad"])>3e-5)
        for role in roles[:2]:
            a=states[role];b=states[roles[-1]]
            keys=[k for k in sorted(a) if 366<=k<=first and k in b]
            differences=[k for k in keys if abs(a[k][i]-b[k][i])>.01]
            near=range(first+1,first+6)
            rows.append(dict(world=w,reference=role,first_actual_correction=first,first_pre_yaw_difference_above_0_01=differences[0] if differences else "",
                yaw_difference_at_correction_rad_s=float(b[first][i]-a[first][i]) if first in b else "",
                mean_abs_yaw_change_next_100ms=float(np.mean([abs(b[k][i])-abs(a[k][i]) for k in near])),
                hip_target_difference_at_correction_rad=float(targets[roles[-1]][first-100,i]-targets[role][first-100,i])))
    with (out/"before-and-after-first-correction.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    print([r for r in rows if r["world"] in (176,223,677)])


if __name__=="__main__":main()
