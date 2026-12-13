"""Rejoin the actual k330 prefix and review every measured command and posture."""
import json
import numpy as np
from review_online_second_dwell import ROOT,table,verified,read
STAGE="standing-transfer-repeatability"
OUT=ROOT/"records/reports"/STAGE
EXP=ROOT/"records/experiments"/STAGE
FOCUS=[316,672,677]
FIXED={152,176,223,297,404,428,439,677}
KEYS=("control","qpos","qvel","angular_velocity","height","original_feet","active","joint_envelope_ok","mode","roll_phase","head_contact")

def source(stage):
    node=read(ROOT/"project.json")["goal_execution"][stage.replace("-","_")]
    src=verified(ROOT/node["collection"],node["collection_sha256"])
    c=read(src)
    cfg=read(verified(ROOT/node["protocol"],node["protocol_sha256"]))
    assert c["learning_updates"]==0 and cfg["environment"]["seed"]==1257 and not c["reserved_seed_used"]
    proof=read(verified(src.parent/"handoff.json",c["handoff_sha256"]))
    assert proof["proof"]["physical"]["counters"]==[330,1650]
    return src.parent,c,cfg,proof

def window(folder,b,lo,hi):
    parts={k:[] for k in KEYS}
    for f in b["chunks"]:
        if f["last"]<lo or f["first"]>hi:continue
        with np.load(verified(folder/f["file"],f["sha256"])) as z:
            keep=(z["control"]>=lo)&(z["control"]<=hi)
            for k in KEYS:parts[k].append(z[k][keep])
    a={k:np.concatenate(v) for k,v in parts.items()}
    np.testing.assert_array_equal(a["control"],np.arange(lo,hi+1))
    return a

def motor(folder,b):
    with np.load(verified(folder/"pre-roll-standing.npz",b["standing_sha256"])) as z:
        return z["actual_target"],z["actor_input"]

def main():
    old,meta,_,saved=source("online-handoff-snapshot")
    d,c,cfg,proof=source(STAGE)
    assert proof==saved and c["actor_weights_unchanged"]
    with np.load(verified(old/"initial.npz",meta["initial_sha256"])) as z:req=z["requested_pose"]
    with np.load(verified(old/"release-poses.npz",meta["release_sha256"])) as z:actual=z["poses"]
    onset=[]
    for label,b in meta["branches"].items():
        folder=old/label
        z=window(folder,b,301,422)
        events=read(verified(folder/"pivot-journal/dwell-events.json",b["dwell-events.json"]))
        t,_=motor(folder,b)
        for w in sorted(saved["worlds"]):
            k=next(e["control"] for e in events[str(w)] if e["entry"])
            j=k-301
            onset.append(dict(role=label,world=w,entry=k,target_rad=float(t[k-101,w,5]),angle_rad=float(z["qpos"][j,w,12]),
                lead_rad=float(t[k-101,w,5]-z["qpos"][j,w,12]),neck_speed=float(z["qvel"][j,w,11]),
                pitch_rate_420ms=float(z["qvel"][j+21,w,4])))
    table(OUT/"onset.csv",onset)
    b0=meta["branches"]["selected-first"]
    pre=window(old/"selected-first",b0,101,330)
    prior,original=motor(old/"selected-first",b0)
    groups={w:name for name,ids in cfg["seven_command"]["groups"].items() for w in ids}
    roles=cfg["standing_pair"]["roles"]
    stats=[];summary=[];traces=[];deliveries=[];poses=[];pop=[];sets=[];changed=set()
    i=cfg["walking"]["joint_names"].index("neck_pitch");addr=c["qpos_joint_addresses"][i]
    cr=cfg["environment"]["criteria"]
    assert (cr["step_dt"],cr["freeze_seconds"],cr["deadline_seconds"],cr["hold_seconds"])==(.02,2,8,3)
    for role in roles:
        b=c["branches"][role];folder=d/role
        assert c["early_restore"][role]==dict(physical=proof["proof"],planner=proof["memory"])
        late=window(folder,b,331,600)
        a={k:np.concatenate((pre[k],late[k])) for k in KEYS}
        sent,obs=motor(folder,b)
        np.testing.assert_array_equal(obs[230],original[230])
        np.testing.assert_array_equal(sent[230],prior[230])
        q=a["qpos"]
        poses.append(q[229:,FOCUS])
        tilt=np.degrees(np.arccos((1-2*(q[:,:,4:6].astype(float)**2).sum(2)).clip(-1,1)))
        speed=np.linalg.norm(a["angular_velocity"],axis=2)
        stable=((tilt<=cr["tilt_max_deg"])&(speed<=cr["angular_speed_max_rad_s"])&
            (abs(a["height"]-cr["nominal_height_m"])<=cr["height_tolerance_m"])&
            a["original_feet"].all(-1)&a["active"]&a["joint_envelope_ok"])
        sums=np.vstack([np.zeros(896,int),np.cumsum(stable[:450],axis=0)])
        timely=((sums[150:]-sums[:-150])==150).any(0)
        terminal=stable[300:450].all(0)
        roll=(a["mode"][-1]==1)&(a["roll_phase"][-1]==1)
        ok=timely&terminal&roll
        sets.append(set(np.flatnonzero(ok).tolist()))
        for basis,labels in (("requested",req),("actual",actual)):
            assert len(np.unique(labels))==4
            for pose in np.unique(labels):
                take=labels==pose
                stats.append(dict(role=role,basis=basis,pose=pose,total=int(take.sum()),timely=int(timely[take].sum()),
                    terminal=int(terminal[take].sum()),roll=int(roll[take].sum()),complete=int(ok[take].sum())))
        logs=read(verified(folder/"pivot-journal/dwell-events.json",b["dwell-events.json"]))
        with np.load(verified(folder/"pivot-journal/measured-targets.npz",b["measured-targets.npz"])) as z:
            np.testing.assert_allclose(sent[z["control"]-100,z["world"]],z["target"],rtol=0,atol=2e-5)
        for w in range(896):
            events=logs.get(str(w),[])
            entry=next((r["control"] for r in events if r["entry"]),None)
            held=[r for r in events if "held" in r]
            if held:
                assert role==roles[-1] and 1<=len(held)<=8
                changed.add(w)
                for e in held:
                    k=e["control"];got=float(sent[k-100,w,i])
                    assert (entry is None or k<entry) and abs(got-e["held"])<=2e-5 and e["proposed"]-got>1e-5
                    assert abs(sent[k-101,w,i]-got)<2e-5 and abs(q[k-101,w,addr]-e["angle"])<2e-5
                    deliveries.append(dict(world=w,command=k,proposed_rad=e["proposed"],actual_rad=got,measured_rad=e["angle"]))
            pop.append(dict(role=role,world=w,command=groups[w],requested=req[w],actual=actual[w],timely=int(timely[w]),
                terminal=int(terminal[w]),roll=int(roll[w]),complete=int(ok[w]),packets=len(held)))
            if w not in proof["worlds"]:continue
            off=entry-101 if entry else None
            def first(mask):
                idx=np.flatnonzero(mask[(off or 229):450])
                return int(idx[0]+(off or 229)+101) if len(idx) else None
            def sustained(mask):
                # Report runs of at least 60ms separately from single missed contact samples.
                three=np.convolve(mask[:450].astype(int),np.ones(3,int),mode="valid")==3
                return first(three)
            summary.append(dict(role=role,world=w,entry=entry,packets=len(held),
                lead_rad=float(sent[off,w,i]-q[off,w,addr]) if entry else None,
                pitch_rate_420ms=float(a["qvel"][off+21,w,4]) if entry else None,
                first_gap=first(~a["original_feet"][:,w].all(1)),head_return=first(a["head_contact"][:,w]),
                gap_60ms=sustained(~a["original_feet"][:,w].all(1)),head_60ms=sustained(a["head_contact"][:,w]),
                end_hold_ms=20*(449-max(np.flatnonzero(~stable[:450,w]),default=-1)),
                terminal=int(terminal[w]),roll=int(roll[w])))
            if w in FOCUS:
                for k in range(330,551):
                    j=k-101
                    traces.append(dict(role=role,world=w,step=k,previous_target_rad=sent[j,w,i] if k>330 else prior[j,w,i],
                        angle_rad=q[j,w,addr],roll_rate=a["qvel"][j,w,3],pitch_rate=a["qvel"][j,w,4],yaw_rate=a["qvel"][j,w,5],tilt_deg=tilt[j,w],speed=speed[j,w],
                        foot0=int(a["original_feet"][j,w,0]),foot1=int(a["original_feet"][j,w,1]),feet=int(a["original_feet"][j,w].all()),head=int(a["head_contact"][j,w]),stable=int(stable[j,w])))
    a,b,t=sets
    gains=t-(a|b);losses=(a&b)-t
    keep=all(z["timely"]>=max(x["timely"],y["timely"]) for x,y,z in zip(stats[:8],stats[8:16],stats[16:]))
    coverage=all(r["timely"]*100>=95*r["total"] for r in stats[16:])
    result=dict(roles=roles,source=proof["proof"]["physical"]["state_sha256"],complete=[len(s) for s in sets],
        left_turn_group=[sum(groups[w]=="turn-left" for w in s) for s in sets],fixed=[sorted(s&FIXED) for s in sets],
        common_losses=sorted(losses),gains=sorted(gains),original_disagreement=sorted(a^b),
        exposed=sorted(changed),exposed_gains=sorted(gains&changed),exposed_losses=sorted(losses&changed),
        fixed_exposed_gains=sorted(gains&changed&FIXED),postures_95=coverage,postures_retained=keep,
        packets=len(deliveries),learning_updates=0,reserved_seed_used=False,scope="Diagnostic replay through control 600")
    for name,rows in (("postures",stats),("summary",summary),("trace",traces),("delivery",deliveries),("worlds",pop)):
        table(OUT/(name+".csv"),rows)
    (OUT/"comparison.json").write_text(json.dumps(result,indent=2))
    np.savez_compressed(EXP/"poses.npz",poses=np.stack(poses))
    print(result)

if __name__=="__main__":main()
