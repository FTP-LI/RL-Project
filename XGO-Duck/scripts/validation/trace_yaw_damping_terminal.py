"""Count terminal misses per control and compare them to the first kinematic recovery."""
import csv,json
import numpy as np
from compare_world216_entry import ROOT,verified

def main():
    stage="getup-supported-yaw-damping";out=ROOT/"records/reports"/stage
    n=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    src=verified(ROOT/n["collection"],n["collection_sha256"]);col=json.loads(src.read_bytes())
    cfg=json.loads(verified(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes());crit=cfg["environment"]["criteria"]
    rows=[];ids=[176,223,677]
    for role in col["late_fork"]:
        br=col["branches"][role];sub=src.parent/role
        for c in br["chunks"]:
            if c["last"]<390 or c["first"]>550:continue
            with np.load(verified(sub/c["file"],c["sha256"])) as z:
                take=(z["control"]>=390)&(z["control"]<=550)
                keys=("quaternion","height","angular_velocity","original_feet","joint_envelope_ok","active")
                for k,*data in zip(z["control"][take],*(z[key][take][:,ids] for key in keys)):
                    for j,w in enumerate(ids):
                        q,h,v,feet,joint,active=(a[j] for a in data)
                        tilt=np.degrees(np.arccos(np.clip(1-2*(float(q[1])**2+float(q[2])**2),-1,1)));speed=np.linalg.norm(v)
                        reasons=[key for key,ok in (("tilt",tilt<=crit["tilt_max_deg"]),("height",abs(h-crit["nominal_height_m"])<=crit["height_tolerance_m"]),("speed",speed<=crit["angular_speed_max_rad_s"]),("feet",feet.all()),("joint",joint),("active",active)) if not ok]
                        rows.append(dict(role=role,world=w,step=k,stable=int(not reasons),failed=" ".join(reasons),
                            roll=v[0],pitch=v[1],yaw=v[2],speed=speed,tilt_deg=tilt,left_contact=int(feet[0]),right_contact=int(feet[1])))
    with (out/"terminal-timeline.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    missed=[r for r in rows if r["world"]==223 and r["role"]=="supported-yaw-damping" and r["step"]>=401 and not r["stable"]]
    print([(r["step"],r["failed"],round(r["speed"],3)) for r in missed])


if __name__=="__main__":main()
