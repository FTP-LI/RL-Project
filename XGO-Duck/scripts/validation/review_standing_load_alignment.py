"""Verify same-state recovery, neck timing and foot load time."""
import json
from itertools import groupby
import numpy as np
from review_standing_transfer_repeatability import FIXED,KEYS,motor,source,window,table,verified,read,ROOT
STAGE="standing-load-alignment"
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
    comparisons=[];overview=[];stats=[];summary=[];traces=[];deliveries=[];poses=[];pop=[];sets=[];changed=set()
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
        with np.load(verified(folder/'clock.npz',b['clock_sha256'])) as z:
            clock=dict(z)
        xx=clock['world'];kk=clock['k']
        assert len(xx)==len(set(zip(xx,kk)))
        np.testing.assert_array_equal(clock['input'],clock['before' if role=='aligned' else 'after'])
        np.testing.assert_array_equal(clock['contact'],a['original_feet'][kk-101,xx])
        np.testing.assert_allclose(clock['sent'],sent[kk-100,xx],atol=2e-5,rtol=0)
        affected=abs(clock['sent']-clock['other']).max(1)>1e-5
        changed=set(map(int,xx[affected]))
        gate=(clock['before']>=.10).all(1)!=(clock['after']>=.10).all(1)
        nchange=np.bincount(xx[affected],minlength=896)
        names=cfg['walking']['joint_names']
        jj=names.index('right_ankle')
        diffs=[]
        for zidx,(w,k) in enumerate(zip(xx,kk)):
            if w not in FOCUS and not affected[zidx] and not gate[zidx]:continue
            l,r=clock['before'][zidx];hl,hr=clock['after'][zidx]
            delta=clock['sent'][zidx]-clock['other'][zidx]
            imax=int(abs(delta).argmax())
            diffs.append(dict(role=role,world=w,k=k,left=int(clock['contact'][zidx,0]),right=int(clock['contact'][zidx,1]),
                left_solved=l,right_solved=r,left_refresh=hl,right_refresh=hr,
                changed_gate=int(gate[zidx]),changed_target=int(affected[zidx]),joint=names[imax],
                sent=clock['sent'][zidx,imax],alternative=clock['other'][zidx,imax],delta=delta[imax],
                yaw=a['qvel'][k-101,w,5],entry=clock['entry'][zidx],other_entry=clock['other_entry'][zidx]))
        comparisons.extend(diffs)
        overview.append(dict(role=role,plans=len(set(xx)),packets=len(xx),foot_gate_changes=int(gate.sum()),
            changed_worlds=sorted(changed),target_changes=int(affected.sum()),handoff_changes=int((clock['entry']!=clock['other_entry']).sum()),
            complete=int(ok.sum()),fixed=sorted(sets[-1]&FIXED)))
        for w in range(896):
            pop.append(dict(role=role,world=w,command=groups[w],requested=req[w],actual=actual[w],timely=int(timely[w]),
                terminal=int(terminal[w]),roll=int(roll[w]),complete=int(ok[w]),changed=int(nchange[w])))
            if w not in FOCUS:continue
            for k in range(330,551):
                j=k-101;vel=a["qvel"][j,w]
                traces.append(dict(role=role,world=w,step=k,tilt_deg=tilt[j,w],speed=speed[j,w],yaw_rate=vel[5],pitch_rate=vel[4],
                    left=int(a["original_feet"][j,w,0]),right=int(a["original_feet"][j,w,1]),feet=int(a["original_feet"][j,w].all()),
                    head=int(a["head_contact"][j,w]),stable=int(stable[j,w]),right_angle=q[j,w,c['qpos_joint_addresses'][jj]],
                    right_prior=sent[j,w,jj] if k>330 else prior[j,w,jj]))
            events=logs.get(str(w),[])
            entry=next((r["control"] for r in events if r["entry"]),None)
            summary.append(dict(role=role,world=w,entry=entry,packets=int(nchange[w]),terminal=int(terminal[w]),roll=int(roll[w])))
    a,b,t=sets
    exposed=set(overview[-1]["changed_worlds"])
    import csv
    reference=read(ROOT/"project.json")["goal_execution"]["online_standing_transfer"]
    src=verified(ROOT/reference["collection"],reference["collection_sha256"])
    meta=read(src);current=[]
    with (OUT.parent/"walk-stance-route/rise.csv").open() as stream:
        prior_list=list(csv.DictReader(stream))
    for role in roles[:2]:
        subset=[r for r in prior_list if r["source"]=="online_standing_transfer" and r["role"]==role]
        assert len(subset)==896
        v=window(src.parent/role,meta["branches"][role],600,600)
        prior={int(r['world']) for r in subset if int(r['passed'])}
        current.append(prior&set(np.flatnonzero((v['mode'][0]==1)&(v['roll_phase'][0]==1)).tolist())&FIXED)
    eligible=FIXED-(a|b|current[0]|current[1])
    gains=t-(a|b)
    retained=all(z["timely"]>=max(x["timely"],y["timely"]) for x,y,z in zip(stats[:8],stats[8:16],stats[16:],strict=True))
    coverage=all(r["timely"]*100>=95*r["total"] for r in stats[16:])
    result=dict(roles=roles,source=proof["proof"]["physical"]["state_sha256"],overview=overview,
        current_fixed=[sorted(x) for x in current],fixed_available=sorted(eligible),fixed_gains=sorted(gains&eligible&exposed),gains=sorted(gains),losses=sorted((a&b)-t),
        exposed_gains=sorted(exposed&gains),exposed_losses=sorted(exposed&(a&b)-t),
        original_disagreement=sorted(a^b),retained=retained,coverage=coverage,learning_updates=0,hardware_io=False,
        diagnostic_gate=bool(retained and coverage and len(gains&eligible&exposed)>=2))
    for name,rows in (("postures",stats),("summary",summary),("trace",traces),("differences",comparisons),("worlds",pop)):
        table(OUT/(name+".csv"),rows)
    (OUT/"comparison.json").write_text(json.dumps(result,indent=2))
    np.savez_compressed(EXP/"poses.npz",poses=np.stack(poses))
    print(result)

if __name__=="__main__":main()
