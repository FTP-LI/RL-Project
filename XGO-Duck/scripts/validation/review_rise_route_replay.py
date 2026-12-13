"""Verify both unchanged repetitions using the only scored prefix."""
import json

import numpy as np
from review_standing_transfer_repeatability import FIXED,KEYS,motor,source,window,table,verified,read,ROOT
STAGE="rise-route-replay"
OUT=ROOT/"records/reports"/STAGE
EXP=ROOT/"records/experiments"/STAGE
FOCUS=[404,439,672,677,531]

def main():

    d,c,cfg,proof=source(STAGE)
    old,meta=d,c
    assert c["actor_weights_unchanged"] and c["controls"]==1100 and c["physics_substeps"]==5500
    with np.load(verified(old/"initial.npz",meta["initial_sha256"])) as z:req=z["requested_pose"]
    with np.load(verified(old/"release-poses.npz",meta["release_sha256"])) as z:actual=z["poses"]
    b0=meta["branches"]["selected-first"]
    pre=window(old/"selected-first",b0,101,330)
    prior,original=motor(old/"selected-first",b0)
    groups={w:name for name,ids in cfg["seven_command"]["groups"].items() for w in ids}
    roles=cfg["standing_pair"]["roles"]
    stats=[];summary=[];traces=[];poses=[];pop=[];sets=[]
    i=cfg["walking"]["joint_names"].index("left_hip_yaw");addr=c["qpos_joint_addresses"][i]
    cr=cfg["environment"]["criteria"]
    assert (cr["step_dt"],cr["freeze_seconds"],cr["deadline_seconds"],cr["hold_seconds"])==(.02,2,8,3)
    close=[]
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
        with np.load(verified(folder/'endpoint-contact.npz',b['contact_sha256'])) as z:
            n=z['constraint_points'][:,:,1]
        for w in FOCUS:
            for k in range(331,361):
                x=obs[k-100,w]
                ang=np.degrees(np.arccos(np.clip(-x[5]/np.linalg.norm(x[3:6]),-1,1)))
                assert (n[k,w]>0)==a['head_contact'][k-101,w]
                events=logs.get(str(w),[])
                close.append(dict(role=role,world=w,k=k,points=int(n[k,w]),tilt_observed=round(float(ang),5),
                    neck_target=sent[k-100,w,5],held=int(any(t['control']==k and 'held' in t for t in events)),
                    start=int(any(t['control']==k and t['entry'] for t in events))))
        for w in range(896):
            events=logs.get(str(w),[])
            entry=next((r["control"] for r in events if r["entry"]),None)
            neck=[r for r in events if "held" in r]
            for e in neck:
                k=e["control"]
                assert abs(float(sent[k-100,w,5])-e["held"])<=2e-5
            pop.append(dict(role=role,world=w,requested=req[w],actual=actual[w],planned=int(w in proof["worlds"]),entry=entry,
                held=len(neck),timely=int(timely[w]),terminal=int(terminal[w]),roll=int(roll[w]),complete=int(ok[w])))
            if w in FIXED or w in FOCUS:
                for j in range(229,450):
                    traces.append(dict(role=role,world=w,k=j+101,planned=int(w in proof["worlds"]),entry=entry,tilt=round(float(tilt[j,w]),6),
                            height=a["height"][j,w],gyro=speed[j,w],head=int(a["head_contact"][j,w]),left=int(a["original_feet"][j,w,0]),
                            right=int(a["original_feet"][j,w,1]),stable=int(stable[j,w])))
        summary.append(dict(role=role,timely=int(timely.sum()),terminal=int(terminal.sum()),roll=int(roll.sum()),complete=int(ok.sum()),
                            missing=sorted(FIXED-sets[-1])))
    np.savez_compressed(EXP/"poses.npz",poses=np.stack(poses))
    table(OUT/'contact.csv',close)
    table(OUT/'worlds.csv',pop)
    table(OUT/'postures.csv',stats)
    table(OUT/'timing.csv',traces)
    decision=dict(arms=summary,shared_omissions=sorted(FIXED-sets[0]-sets[1]),discordant=sorted(sets[0]^sets[1]),
        planned=proof["worlds"],entry_state=proof['proof']['physical']['state_sha256'],memory=proof['memory'],
        control=330,same_observation_and_target=True,learning_updates=0,hardware_io=False)
    (OUT/"comparison.json").write_text(json.dumps(decision,indent=2)+"\n")
    print(decision)
if __name__=="__main__":main()
