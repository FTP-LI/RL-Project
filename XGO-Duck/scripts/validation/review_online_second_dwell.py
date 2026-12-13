"""Align the two focus cases by the native motor clock and separate release, motor and route evidence."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
STAGE="online-second-dwell-route"
OUT=ROOT/"records/reports"/STAGE
FOCUS=[176,677]
def verified(path,h):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==h,path
    return path
def read(path):return json.loads(path.read_bytes())
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def table(path,items):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=items[0])
        w.writeheader()
        w.writerows(items)

def collect(stage,role):
    node=read(ROOT/"project.json")["goal_execution"][stage.replace("-","_")]
    src=verified(ROOT/node["collection"],node["collection_sha256"])
    meta=read(src)
    branch=meta["branches"][role]
    path=src.parent/role
    cfg=read(verified(ROOT/node["protocol"],node["protocol_sha256"]))
    data={}
    for part in branch["chunks"]:
        if part["first"]>600:break
        with np.load(verified(path/part["file"],part["sha256"])) as z:
            for k in ("control","qpos","angular_velocity","height","original_feet","joint_envelope_ok","active","head_contact","mode","roll_phase"):
                data.setdefault(k,[]).append(z[k] if k=="control" else z[k][:,FOCUS])
    a={k:np.concatenate(v) for k,v in data.items()}
    np.testing.assert_array_equal(a["control"],np.arange(101,601))
    tilt=np.degrees(np.arccos((1-2*(a["qpos"][:,:,4:6].astype(float)**2).sum(2)).clip(-1,1)))
    speed=np.linalg.norm(a["angular_velocity"],axis=2)
    ok=(tilt<=15)&(speed<=1)&(abs(a["height"]-.139158)<=.02)&a["original_feet"].all(-1)&a["active"]&a["joint_envelope_ok"]
    if stage==STAGE:
        folder=path/"pivot-journal"
        events=read(verified(folder/"dwell-events.json",branch["dwell_events_sha256"]))
        with np.load(verified(folder/"measured-entry.npz",branch["measured-entry.npz"])) as z:
            selected=set(z["worlds"].tolist())
            entry_loads=dict(zip(z["worlds"].tolist(),z["loads"].tolist()))
            for i,w in enumerate(FOCUS):
                if w in selected:np.testing.assert_array_equal(z["qpos"][z["worlds"]==w][0],a["qpos"][74,i])
        admitted=set(branch["command_entry_worlds"])
    else:
        frozen={int(r["world"]):r for r in rows(OUT.parent/stage/"dwell-delivery.csv")}
        selected=set(frozen)
    summary=[];trace=[]
    for i,w in enumerate(FOCUS):
        if stage==STAGE:
            logs=events.get(str(w),[])
            skip=sum(e["skip"] for e in logs)
            start=next((e["control"] for e in logs if e["entry"]),None)
            tick=next((e["control"] for e in logs if e["skip"]),None)
        else:
            skip=int(frozen[w]["skipped_ms"])//20
            start=int(frozen[w]["candidate"])
            tick=int(frozen[w]["step"])
        bad=np.flatnonzero(~ok[:450,i])
        count=449-int(bad[-1]) if len(bad) else 450
        def first(mask,lo,hi):
            idx=np.flatnonzero(mask&(a["control"]>=lo)&(a["control"]<=hi))
            return int(a["control"][idx[0]]) if len(idx) else None
        feet=a["original_feet"][:,i].all(1)
        head=a["head_contact"][:,i].astype(bool)
        after=start if start else 350
        loads=entry_loads.get(w,[None]*3) if stage==STAGE else [None]*3
        summary.append(dict(role=role,world=w,command=next(k for k,g in cfg["seven_command"]["groups"].items() if w in g),
            tilt_at_175_deg=float(tilt[74,i]),selected=int(w in selected),skip_control=tick,skip_ms=skip*20,
            head_bw_175=loads[0],left_bw_175=loads[1],right_bw_175=loads[2],
            first_speed_above_1=first(speed[:,i]>1,after,550),first_foot_gap=first(~feet,after,550),
            head_return=first(head,after,550),standing_start=start,stable_through_550_ms=count*20,hold150=int(count>=150),
            roll600=int(a["mode"][-1,i]==1 and a["roll_phase"][-1,i]==1),
            command1125=int(w in admitted) if stage==STAGE else None))
        for j,k in enumerate(a["control"]):
            trace.append(dict(role=role,world=w,control=k,tilt_deg=tilt[j,i],speed_rad_s=speed[j,i],
                height_m=a["height"][j,i],two_feet=int(a["original_feet"][j,i].all()),head=int(a["head_contact"][j,i]),stable=int(ok[j,i])))
    return summary,trace,a["qpos"]
def main():
    summaries=[];traces=[];poses=[]
    for stage,role in [("getup-second-dwell","second-dwell"),(STAGE,"selected-first"),(STAGE,"selected-repeat")]:
        results,trace,q=collect(stage,role)
        summaries.extend(results);traces.extend(trace);poses.append(q)
    assert [i["stable_through_550_ms"] for i in summaries[:2]]==[3220,3160]
    table(OUT/"focus.csv",summaries)
    table(OUT/"focus-trace.csv",traces)
    np.savez_compressed(ROOT/"records/experiments"/STAGE/"focus.npz",poses=np.stack(poses))
    node=read(ROOT/"project.json")["goal_execution"][STAGE.replace("-","_")]
    result=read(verified(ROOT/node["result"],node["result_sha256"]))
    plan=read(verified(ROOT/node["protocol"],node["protocol_sha256"]))
    commands=[]
    for role,item in result["results"].items():
        if not item["commands"]:continue
        assert sum(v["complete"] for v in item["commands"].values())==item["complete"]
        for name,v in item["commands"].items():
            c=v["original_command_score"]
            scores=c["episode_scores"]
            assert c["successes"]==sum(r["success"] for r in scores)
            assert len(scores)==item["command_admission"][name]==v["entered"]
            assert abs(np.mean([r["signed_speed"] for r in scores])-c["signed_speed"])<1e-5
            cmd=plan["seven_command"]["commands"][name]
            commands.append(dict(role=role,command=name,entered=v["entered"],complete=v["complete"],
                speed_unit="rad/s" if cmd[2] else "m/s",target_magnitude=max(map(abs,cmd)),mean_along_command=c["signed_speed"],
                mean_yaw_error_rad_s=c["yaw_error"],mean_slip_m_s=c["contact_slip"],standing_drift_median_m=c["median_displacement"] if name=="stand" else "",
                survivors=c["survivors"],original_functional_pass=c["functional_development_pass"]))
    if commands:table(OUT/"command-performance.csv",commands)
    print((OUT/"focus.csv").read_text())
if __name__=="__main__":main()
