"""Verify same-state recovery, neck timing and paired ankle target receipts."""
import json
from itertools import groupby
import numpy as np
from review_standing_transfer_repeatability import FIXED,KEYS,motor,source,window,table,verified,read,ROOT
STAGE="standing-pitch-brake"
OUT=ROOT/"records/reports"/STAGE
EXP=ROOT/"records/experiments"/STAGE
FOCUS=[439,672,677,531]

def main():
    old,meta,_,saved=source("online-handoff-snapshot")
    d,c,cfg,proof=source(STAGE)
    assert proof==saved and c["actor_weights_unchanged"]
    with np.load(verified(old/"initial.npz",meta["initial_sha256"])) as z:req=z["requested_pose"]
    with np.load(verified(old/"release-poses.npz",meta["release_sha256"])) as z:actual=z["poses"]
    b0=meta["branches"]["selected-first"]
    pre=window(old/"selected-first",b0,101,330)
    prior,original=motor(old/"selected-first",b0)
    groups={w:name for name,ids in cfg["seven_command"]["groups"].items() for w in ids}
    roles=cfg["standing_pair"]["roles"]
    stats=[];summary=[];traces=[];deliveries=[];poses=[];pop=[];sets=[];changed=set()
    i=cfg["walking"]["joint_names"].index("left_ankle");addr=c["qpos_joint_addresses"][i]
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
            neck=[r for r in events if "held" in r]
            for e in neck:
                k=e["control"]
                assert abs(float(sent[k-100,w,5])-e["held"])<=2e-5
            held=[]
            for ev in events:
                if "delivered" not in ev:continue
                k=ev["control"];jj=k-101
                assert role==roles[-1] and entry is not None and 24<=k-entry<40 and not ev["head"] and min(ev["feet"])>=.10
                w0,x0,y0,z0=map(float,q[jj,w,3:7])
                assert 2*(w0*y0-x0*z0)>0 and ev["rate"]>.30 and abs(ev['rate']-a["qvel"][jj,w,4])<2e-5
                ids=[4,13];lo,hi=np.array(cfg["environment"]["joint_limits"])[ids].T
                np.testing.assert_allclose(sent[k-101,w,ids],ev['prior'],atol=2e-5,rtol=0)
                prev=np.asarray(ev['prior']);raw=np.asarray(ev['original'])
                delta=min(.04,.02*ev['rate'])
                desired=np.clip(raw+[delta,-delta],lo,hi)
                expected=prev+np.clip(desired-prev,-.04,.04)
                command_pair=sent[k-100,w,ids]
                np.testing.assert_allclose(command_pair,ev["delivered"],atol=2e-5,rtol=0)
                np.testing.assert_allclose(command_pair,expected,atol=2e-5,rtol=0)
                applied=abs(command_pair-raw).max()>1e-5
                if applied:
                    held.append(ev);changed.add(w)
                deliveries.append(dict(world=w,command=k,entry=entry,rate=ev['rate'],pitch_sin=ev['pitch_sin'],applied=int(applied),
                    proposed_rad=raw[0],actual_rad=command_pair[0],prior_rad=prev[0],measured_rad=q[jj,w,addr],
                    right_proposed=raw[1],right_actual=command_pair[1],right_prior=prev[1],left_bw=ev['feet'][0],right_bw=ev['feet'][1],head=int(ev['head'])))
            pop.append(dict(role=role,world=w,command=groups[w],requested=req[w],actual=actual[w],timely=int(timely[w]),
                terminal=int(terminal[w]),roll=int(roll[w]),complete=int(ok[w]),neck_packets=len(neck),packets=len(held)))
            if w not in proof["worlds"]:continue
            off=entry-101 if entry else None
            def first(mask):
                idx=np.flatnonzero(mask[(off or 229):450])
                return int(idx[0]+(off or 229)+101) if len(idx) else None
            def sustained(mask):
                # Report runs of at least 60ms separately from single missed contact samples.
                three=np.convolve(mask[:450].astype(int),np.ones(3,int),mode="valid")==3
                return first(three)
            contact=a["original_feet"][269:350,w].all(1)
            cut=next((j for j in range(len(contact)-2) if not contact[j:j+3].any()),len(contact))
            yaw=a["qvel"][269:269+cut,w,5]
            run=max((len(list(v)) for flag,v in groupby(yaw < -1.) if flag),default=0)
            summary.append(dict(negative_yaw_ms=run*20,role=role,world=w,entry=entry,neck_packets=len(neck),packets=len(held),
                lead_rad=float(sent[off,w,i]-q[off,w,addr]) if entry else None,
                yaw_at401=float(a["qvel"][300,w,5]),
                first_gap=first(~a["original_feet"][:,w].all(1)),head_return=first(a["head_contact"][:,w]),
                gap_60ms=sustained(~a["original_feet"][:,w].all(1)),head_60ms=sustained(a["head_contact"][:,w]),
                end_hold_ms=20*(449-max(np.flatnonzero(~stable[:450,w]),default=-1)),
                terminal=int(terminal[w]),roll=int(roll[w])))
            if w in FOCUS:
                for k in range(330,551):
                    j=k-101
                    traces.append(dict(role=role,world=w,step=k,previous_target_rad=sent[j,w,i] if k>330 else prior[j,w,i],
                        angle_rad=q[j,w,addr],ankle_rate=a["qvel"][j,w,addr-1],roll_rate=a["qvel"][j,w,3],pitch_rate=a["qvel"][j,w,4],yaw_rate=a["qvel"][j,w,5],tilt_deg=tilt[j,w],speed=speed[j,w],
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
        eligible_packets=len(deliveries),packets=sum(r["applied"] for r in deliveries),learning_updates=0,reserved_seed_used=False,scope="Diagnostic replay through control 600")
    for name,rows in (("postures",stats),("summary",summary),("trace",traces),("delivery",deliveries),("worlds",pop)):
        if rows:table(OUT/(name+".csv"),rows)
        else:
            assert name=="delivery"
            (OUT/"delivery.csv").write_text("world,command,proposed_rad,actual_rad,measured_rad,prior_rad,right_prior,rate,applied,left_bw,right_bw,head\n")
    (OUT/"comparison.json").write_text(json.dumps(result,indent=2))
    np.savez_compressed(EXP/"poses.npz",poses=np.stack(poses))
    print(result)

if __name__=="__main__":main()
