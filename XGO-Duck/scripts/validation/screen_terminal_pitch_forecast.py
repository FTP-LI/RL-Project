"""Test a causal pitch-rate warning against the protected standing interval in archived developing routes."""
import csv
import numpy as np
import mujoco
from check_development_support_polygon import ROOT,OUT,geometry,read_window,read
from measure_first_support_balance import write


def main():
    node=read(ROOT/"project.json")["goal_execution"]["getup_first_supported_handoff"]
    src=ROOT/node["collection"];raw=read(src,node["collection_sha256"]);cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(m);root=m.body("robot/trunk_base").id
    with (OUT/"actual-target-change.csv").open() as f:ids=sorted({int(r["world"]) for r in csv.DictReader(f)})
    with (OUT/"braking-deadline.csv").open() as f:
        miss={(r["role"],int(r["world"])):int(r["first_invalid_state"]) for r in csv.DictReader(f) if r["first_invalid_state"]}
    with (OUT/"world-results.csv").open() as f:
        passed={(r["role"],int(r["world"])):int(r["complete"]) for r in csv.DictReader(f)}
    crit=cfg["environment"]["criteria"];dt=float(crit["step_dt"]);limit=crit["angular_speed_max_rad_s"]
    rows=[];summary=[]
    protected=550-round(crit["hold_seconds"]/dt)+1
    for role in ("early-first","early-repeat","first-supported"):
        lo,hi=349,440
        tr=read_window(src.parent,dict(prefix=raw["prefix"],role=role,branch=raw["branches"][role]),ids,lo,hi,
                       ("qpos","qvel","head_contact","original_feet","angular_velocity"))
        for j,w in enumerate(ids):
            findings=[]
            for tick in range(lo+1,hi-7):
                i=tick-lo;q=tr["qpos"][i,j]
                if tr["head_contact"][i,j] or not tr["original_feet"][i,j].all():continue
                tilt=np.degrees(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1)))
                if abs(q[2]-crit["nominal_height_m"])>crit["height_tolerance_m"] or tilt>crit["tilt_max_deg"]:continue
                d.qpos[:]=q;mujoco.mj_forward(m,d)
                horizon=np.sqrt(d.subtree_com[root,2]/abs(m.opt.gravity[2]))
                omega=tr["qvel"][i,j,3:6].astype(float);prev=tr["qvel"][i-1,j,3:6]
                pitch=omega[1];pred=pitch+horizon*(pitch-prev[1])/dt
                if pred*pitch<=0 or abs(pred)<=abs(pitch):continue
                spare=np.sqrt(max(0.,limit**2-omega[0]**2-omega[2]**2))
                if abs(pred)<=spare:continue
                future=tr["angular_velocity"][i+1:i+1+int(np.ceil(horizon/dt)),j]
                hits=np.linalg.norm(future,axis=1)>limit
                clocks=np.arange(tick+1,tick+1+len(future))
                protected_horizon=clocks>=protected
                rows.append(dict(role=role,world=w,complete=passed[role,w],control=tick,angular_speed=np.linalg.norm(omega),
                    pitch_rad_s=pitch,predicted_pitch_rad_s=pred,available_pitch_rad_s=spare,
                    horizon_ms=1000*horizon,observed_excess_within_horizon=int(hits.any()),protected_horizon=int(protected_horizon.any()),
                    observed_excess_in_protected_horizon=int((hits & protected_horizon).any())))
                findings.append(tick)
            earliest=findings[0] if findings else None
            intersect=[r["control"] for r in rows if r["role"]==role and r["world"]==w and r["protected_horizon"]]
            first_protected=min(intersect) if intersect else None
            summary.append(dict(role=role,world=w,complete=passed[role,w],first_packet=earliest,total_packets=len(findings),first_protected_forecast=first_protected,
                protected_lead_ms=round(1000*dt*(miss[role,w]-first_protected)) if first_protected and (role,w) in miss else None,
                lead_to_first_terminal_miss_ms=round(1000*dt*(miss[(role,w)]-earliest)) if earliest and (role,w) in miss else None))
    write("pitch-forecast-screen.csv",summary);write("pitch-forecast-packets.csv",rows)
    print([r for r in summary if r["world"] in (176,677)])


if __name__=="__main__":main()
