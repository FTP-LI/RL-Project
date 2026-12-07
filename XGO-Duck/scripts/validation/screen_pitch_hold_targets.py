"""Check exact 20ms motor target authority for a pitch-rate warning on native force/velocity recordings."""
import csv
import numpy as np
from review_ground_reaction import ROOT,geometry,read,OUT as SOURCES
from getup_pitch_rate_hold import PitchRateHold

OUT=ROOT/"records/reports/getup-braking-moment"


def main():
    node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/node["protocol"],node["protocol_sha256"]);crit=cfg["environment"]["criteria"]
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    config=dict(model=model,names=cfg["walking"]["joint_names"],limits=np.asarray(cfg["environment"]["joint_limits"]),
                control_dt=crit["step_dt"],angular_limit=crit["angular_speed_max_rad_s"],
                hold_first_state=550-round(crit["hold_seconds"]/crit["step_dt"])+1)
    out=[];summary=[]
    for path in sorted(SOURCES.glob("original-*/seed-*/receipt.json")):
        info=read(path);folder=path.parent;policy=PitchRateHold(config)
        with np.load(folder/"transfer.npz") as z:
            a=z["measurements"];sel=a[:,0]>=300;q=z["qpos"][sel];a=a[sel]
            commands=dict(zip(z["control"],z["delivered"]))
        with np.load(folder/"solved-points.npz") as z:
            off=z["offsets"];pts=z["points"];v=z["qvel"];np.testing.assert_array_equal(z["control"],a[:,0])
        local=[]
        for i,row in enumerate(a):
            k=int(row[0])
            policy.observe(k,row[3:6],row[6],row[7])
            if i%5!=4 or k+1 not in commands:continue
            cmd=commands[k+1].copy()
            event=policy.adjust(k+1,q[i],v[i],commands[k],cmd,pts[off[i]:off[i+1]],True)
            if event:
                local.append(dict(world=info["world"],role=path.parents[1].name,control=k+1,
                    first_hold_state=config["hold_first_state"],predicted_pitch=event[1],torque_Nm=event[2],
                    feasible_shift_mm=event[3]*1000,joint=config["names"][event[0]],target_delta_rad=event[4]))
        out.extend(local)
        summary.append(dict(world=info["world"],role=path.parents[1].name,packets=len(local),
                            first_control=local[0]["control"] if local else "",first_hold_state=config["hold_first_state"]))
    assert len(summary)==8
    for name,rows in (("predictive-pitch-exposure",summary),("predictive-pitch-authority",out)):
        if rows:
            with (OUT/(name+".csv")).open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(summary)


if __name__=="__main__":main()
