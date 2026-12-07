"""Screen archived endpoint load and yaw forecasts before the first official failed hold state."""
import csv
import json
from pathlib import Path
import numpy as np
import mujoco
from render_getup_self_contact_physical import Scene,configured
from review_roll_landing_net_progress import read_window


def main():
    src=Path("records/evaluations/getup-pitch-hold-development")
    out=Path("records/reports/getup-first-pitch-packet")
    data=json.loads((src/"collection.json").read_bytes())
    cfg=json.loads((src/"protocol.json").read_bytes())
    crit=cfg["environment"]["criteria"]
    arms=("first-support-a","first-support-b","predictive-pitch")
    loads=json.loads((src/"settled-leg-adjustment.json").read_bytes())
    worlds=sorted(set(r["world"] for r in loads))
    force={(r["role"],r["world"],r["control"]):r for r in loads}
    model=Scene(configured(cfg).scene,device="cpu").compile()
    sim=mujoco.MjData(model);trunk=model.body("robot/trunk_base").id
    rows=[];start,end=366,550
    for role in arms:
        obs=read_window(src,dict(prefix=data["prefix"],role=role,branch=data["branches"][role]),worlds,start,end,
            ("qpos","qvel","quaternion","height","original_feet","active","joint_envelope_ok","angular_velocity"))
        for j,w in enumerate(worlds):
            valid_yaw=[];streak=0;miss=None
            for k in range(start+1,end+1):
                i=k-start
                q=obs["qpos"][i,j];rates=obs["qvel"][i,j,3:6];prior=obs["qvel"][i-1,j,3:6]
                tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1)))
                if k>=401 and miss is None:
                    ok=(obs["active"][i,j] and obs["joint_envelope_ok"][i,j] and obs["original_feet"][i,j].all() and
                        abs(q[2]-crit["nominal_height_m"])<=crit["height_tolerance_m"] and tilt<=crit["tilt_max_deg"] and np.linalg.norm(obs["angular_velocity"][i,j])<=crit["angular_speed_max_rad_s"])
                    if not ok:miss=k
                load=force.get((role,w,k))
                if load is None or load["head_bw"]>.01 or min(load["foot_load_bw"])<.1 or tilt>15 or abs(q[2]-.139158)>.02:
                    streak=0;continue
                sim.qpos[:]=q;mujoco.mj_forward(model,sim)
                horizon=np.sqrt(sim.subtree_com[trunk,2]/abs(model.opt.gravity[2]))
                forecast=rates+horizon*(rates-prior)/crit["step_dt"]
                active=(abs(forecast[2])>abs(rates[2]) and forecast[2]*rates[2]>0 and
                        np.linalg.norm([rates[0],rates[1],forecast[2]])>crit["angular_speed_max_rad_s"])
                streak=streak+1 if active else 0
                if streak>=2 and k+np.ceil(horizon/crit["step_dt"])>=401:
                    valid_yaw.append(k)
            first=valid_yaw[0] if valid_yaw else None
            rows.append(dict(role=role,world=w,first_failed_hold_state=miss,first_endpoint_yaw_forecast=first,
                             packets_before_failure=sum(k<miss for k in valid_yaw) if miss else "",all_packets=len(valid_yaw)))
    with (out/"yaw-forecast-access.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for r in rows:
        if r["world"] in (176,223,677):print(r)


if __name__=="__main__":
    main()
