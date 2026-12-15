"""Recompute rise, terminal hold and roll eligibility after a shared control-175 restore."""
import csv
import json
import numpy as np
from review_standing_transfer_repeatability import FIXED,KEYS,motor,window,verified,read,ROOT

stage='rise-before-unload'
out=ROOT/'records/reports'/stage
node=read(ROOT/'project.json')['goal_execution']['rise_before_unload']
coll=verified(ROOT/node['collection'],node['collection_sha256'])
d=coll.parent
c=read(coll)
cfg=read(verified(ROOT/node['protocol'],node['protocol_sha256']))
proof=read(verified(d/'handoff.json',c['handoff_sha256']))
assert proof['proof']['physical']['counters']==[175,875]
assert c['actor_weights_unchanged'] and not c['learning_updates'] and not c['reserved_seed_used']
assert c['controls']==2100 and c['physics_substeps']==10500
old=d.parent/'rise-nominal-reserve'
prior_node=read(ROOT/'project.json')['goal_execution']['rise_nominal_reserve']
prior_meta=read(verified(old/'collection.json',prior_node['collection_sha256']))
assert read(old/'handoff.json')==proof
with np.load(verified(old/'initial.npz',prior_meta['initial_sha256'])) as z:req=z['requested_pose']
with np.load(verified(old/'release-poses.npz',prior_meta['release_sha256'])) as z:actual=z['poses']
roles=cfg['standing_pair']['roles']
pre=window(old/roles[0],prior_meta['branches'][roles[0]],101,175)
cr=cfg['environment']['criteria']
assert (cr['step_dt'],cr['freeze_seconds'],cr['deadline_seconds'],cr['hold_seconds'])==(.02,2,8,3)
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

commands=[];stats=[]
pop=[]
summary=[]
focus=[]
traces=[]
meters=[]
saved={}
sets=[]
changed=set()
flags=[];admitted=[]
seen={}
for role in roles:
    b=c['branches'][role]
    folder=d/role
    path=folder/'pivot-journal'
    assert c['early_restore'][role]==dict(physical=proof['proof'],planner=proof['memory'])
    late=window(folder,b,176,600)
    a={k:np.concatenate([pre[k],late[k]]) for k in KEYS}
    sent,obs=motor(folder,b)
    # Keep the original scoring flags; take visual contact markers from the refreshed endpoint.
    with np.load(verified(folder/'endpoint-contact.npz',b['contact_sha256'])) as z:
        np.testing.assert_array_equal(z['control'],np.arange(601))
        live=z['fresh']
    with np.load(verified(path/'measured-entry.npz',b['measured-entry.npz'])) as z:
        with np.load(old/roles[0]/'pivot-journal/measured-entry.npz') as frozen:
            for k in z.files:
                if k=='loads':
                    np.testing.assert_array_max_ulp(z[k],frozen[k],maxulp=8)
                    np.testing.assert_array_equal(z[k]>=.01,frozen[k]>=.01)
                    np.testing.assert_array_equal(z[k][:,1:].argmin(axis=1),frozen[k][:,1:].argmin(axis=1))
                else:
                    np.testing.assert_array_equal(z[k],frozen[k])
                    seen.setdefault(k,z[k])
    np.testing.assert_array_equal(obs[75],seen.setdefault('obs',obs[75]))
    selection=read(verified(path/'measured-selection.json',b['measured-selection.json']))
    assert set(int(i) for i in seen['worlds'])==set(r['world'] for r in selection)
    planned={r['world'] for r in selection if r['status']=='planned'}
    logs=read(verified(path/'dwell-events.json',b['dwell-events.json']))
    with np.load(verified(path/'measured-targets.npz',b['measured-targets.npz'])) as z:
        np.testing.assert_allclose(sent[z['control']-100,z['world']],z['target'],rtol=0,atol=2e-5)
        delivered=set(z['world'].tolist())
    if role==roles[0]:
        original={r['world']:r['status'] for r in selection}
        prior=sent.copy()
    elif role==roles[1]:
        assert {r['world']:r['status'] for r in selection}==original
        np.testing.assert_array_equal(prior[75],sent[75])
    else:
        assert {r['world']:r['status'] for r in selection}==original
    contact_log=read(verified(path/'support.json',b['support.json']))
    events_by_id=read(verified(path/'wait-event.json',b['wait-event.json']))
    assert set(map(int,events_by_id))==planned==delivered
    for label,seq in contact_log['traces'].items():
        w=int(label)
        assert len(seq)==101
        for t in seq:
            k=t['k'];j=k-101;idx=k-100
            g=obs[idx,w,3:6].astype(float)
            assert abs(np.degrees(np.arctan2(g[0],-g[2]))-t['pitch'])<1e-4
            goal=sent[idx,w]
            np.testing.assert_allclose(t['sent'],goal,rtol=0,atol=2e-5)
            np.testing.assert_allclose(t['previous'],sent[idx-1,w],rtol=0,atol=2e-5)
            np.testing.assert_array_equal(np.delete(t['sent'],2),np.delete(t['normal'],2))
            commands.append(dict(role=role,world=w,k=k,pitch=t['pitch'],side=np.degrees(np.arctan2(-g[1],-g[2])),
                age=int(t['age']),first=int(t['first']),active=int(t['active']),risk=int(t['risk']),eligible=int(t['eligible']),head=int(t['head']),left=t['feet'][0],right=t['feet'][1],
                previous=t['previous'][2],normal=t['normal'][2],sent=t['sent'][2],received=goal[2],
                angle=a['qpos'][j,w,9],velocity=a['qvel'][j,w,8],gyro_y=obs[idx,w,1],gyro_z=obs[idx,w,2],
                actual_y=a['qvel'][j,w,4],actual_z=a['qvel'][j,w,5],left_hip=a['qpos'][j,w,9],right_hip=a['qpos'][j,w,18]))
    for label,packets in events_by_id.items():
        w=int(label)
        item=next(x for x in selection if x['world']==w)
        with np.load(verified(path/f'measured-path-{w}.npz',item['path_sha256'])) as z:
            pathq=z['planned_qpos']
        with np.load(old/'sole-pairs'/f'{w}.npz') as z:np.testing.assert_array_equal(z['original'],pathq)
        assert len(packets)<=1
        entry=next((v['control'] for v in logs[label] if v['entry']),None)
        if not packets:
            assert entry is None
            continue
        event=packets[0];k=event['k']
        expected=np.degrees(np.arccos(np.clip(1-2*np.square(a['qpos'][k-101,w,4:6].astype(float)).sum(),-1,1)))
        np.testing.assert_allclose(event['tilt'],expected,rtol=0,atol=1e-5)
        five=[p for p in contact_log['traces'][label] if k-4<=p['k']<=k]
        assert [p['k'] for p in five]==list(range(k-4,k+1))
        minimum=min(float(v) for state in five for v in state['feet'])
        gravity3=obs[k-102:k-99,w,3:6].astype(float)
        angles=np.degrees(np.arccos(np.clip(-gravity3[:,2]/np.linalg.norm(gravity3,axis=1),-1,1)))
        assert len(angles)==3
        previous=np.asarray(five[-1]['previous'])
        phase=float(np.rad2deg(np.abs(previous[[3,12]]).mean()))
        test=False  # handoff is unchanged in both arms
        deferred=event['deferred']
        assert deferred==bool(test and phase<36)
        wait=entry-k if entry is not None else ''
        if entry is not None:
            assert (entry>k if deferred else entry==k)
            angle=np.degrees(np.arccos(np.clip(1-2*np.square(a['qpos'][entry-101,w,4:6].astype(float)).sum(),-1,1)))
        else:angle=''
        received=sent[k-100,w]
        np.testing.assert_allclose(received,event['sent'],atol=2e-5,rtol=0)
        delta=abs(np.array(event['normal'])-received)
        i=int(delta.argmax())
        effective=bool(delta.max()>2e-5 and np.max(abs(np.array(event['normal'])-event['sent']))>2e-5)
        if effective:
            assert deferred
            changed.add(w)
        gravity=obs[k-100,w,3:6].astype(float)
        sensed_deg=float(np.degrees(np.arccos(np.clip(-gravity[2]/np.linalg.norm(gravity),-1,1))))
        assert sensed_deg<=19.0001 and np.linalg.norm(obs[k-100,w,:3])<=1.00001
        meters.append(dict(role=role,world=w,eligible=k,minimum=minimum,delay=wait,phase=phase,angle=expected,deferred=int(deferred),entry=entry,entry_angle=angle,
            observed_deg=sensed_deg,prior2=angles[0],prior1=angles[1],outside=int(min(angles)>15),
            joint=cfg['walking']['joint_names'][i],normal=event['normal'][i],command=event['sent'][i],received=received[i],effective=int(effective)))
    q=a['qpos']
    tilt=np.degrees(np.arccos((1-2*(q[:,:,4:6].astype(float)**2).sum(2)).clip(-1,1)))
    speed=np.linalg.norm(a['angular_velocity'],axis=2)
    stable=((tilt<=cr['tilt_max_deg'])&(speed<=cr['angular_speed_max_rad_s'])&
            (abs(a['height']-cr['nominal_height_m'])<=cr['height_tolerance_m'])&
            a['original_feet'].all(-1)&a['active']&a['joint_envelope_ok'])
    sums=np.vstack([np.zeros(896,int),np.cumsum(stable[:450],axis=0)])
    timely=((sums[150:]-sums[:-150])==150).any(0)
    terminal=stable[300:450].all(0)
    roll=(a['mode'][-1]==1)&(a['roll_phase'][-1]==1)
    ok=timely&terminal&roll
    # One bit per failed requirement. A zero byte denotes a fully qualifying control step.
    tests=dict(tilt=tilt<=15,speed=speed<=1,height=abs(a['height']-.139158)<=.02,
               left=a['original_feet'][:,:,0],right=a['original_feet'][:,:,1],
               active=a['active'],joint=a['joint_envelope_ok'])
    mask=sum((1<<i)*(~v[:450].astype(bool)).astype(np.uint8) for i,v in enumerate(tests.values()))
    np.testing.assert_array_equal(mask==0,stable[:450])
    flags.append(mask);admitted.append(roll)
    sets.append(set(np.flatnonzero(ok).tolist()))
    for basis,labels in [('requested',req),('actual',actual)]:
        assert len(np.unique(labels))==4
        for pose in np.unique(labels):
            take=labels==pose
            stats.append(dict(role=role,basis=basis,pose=pose,total=int(take.sum()),timely=int(timely[take].sum()),
              terminal=int(terminal[take].sum()),roll=int(roll[take].sum()),complete=int(ok[take].sum())))
    ids=sorted(set(seen['worlds'].tolist())|{316,595}|FIXED)
    saved[role]=q[:,ids]
    for w in range(896):
        events=logs.get(str(w),[])
        entry=next((r['control'] for r in events if r['entry']),None)
        row=dict(role=role,world=w,requested=req[w],actual=actual[w],fixed=int(w in FIXED),base=original.get(w,'outside'),
            planned=int(w in planned),delivered=int(w in delivered),entry=entry,timely=int(timely[w]),
            terminal=int(terminal[w]),roll=int(roll[w]),complete=int(ok[w]))
        pop.append(row)
        if w in ids:
            diff=np.abs(sent[75:,w]-prior[75:,w]).max(axis=1)
            mismatch=np.flatnonzero(diff>2e-5)
            hold=stable[300:450,w]
            focus.append(dict(**row,first_target_difference=int(mismatch[0]+175) if len(mismatch) else '',
                stable_controls=int(hold.sum()),head_controls=int(a['head_contact'][300:450,w].sum())))
            if w in (297,677,223,439,176,167,465,346,352):
                for k in range(176,551):
                    j=k-101
                    traces.append(dict(role=role,world=w,k=k,tilt_deg=tilt[j,w],speed_rad_s=speed[j,w],
                      height_mm=1000*a['height'][j,w],head=int(a['head_contact'][j,w]),left=int(a['original_feet'][j,w,0]),
                      right=int(a['original_feet'][j,w,1]),
                      left_fresh=int(live[k,w,2]),right_fresh=int(live[k,w,3]),head_fresh=int(live[k,w,1]),stable=int(stable[j,w]),max_target_delta=diff[k-175]))
    summary.append(dict(role=role,max_load_difference=max(item['load_difference'] for item in selection),planned=len(planned),delivered=len(delivered),timely=int(timely.sum()),
        terminal=int(terminal.sum()),roll=int(roll.sum()),complete=int(ok.sum()),missing=sorted(FIXED-sets[-1])))
np.savez_compressed(ROOT/'records/experiments'/stage/'poses.npz',ids=ids,**saved)
for name,data in [('commands.csv',commands),('handoff.csv',meters),('worlds.csv',pop),('focus.csv',focus),('postures.csv',stats),('motion.csv',traces)]:
    save(name,data)
assert FIXED==set(cfg['floor']['fixed'])
assert len(roles)==4 and len(sets)==4
proofs=dict(arms=summary,physical=proof['proof']['physical']['state_sha256'],
            controller=proof['proof']['controller_sha256'],memory=proof['memory'],
            learning_updates=0,hardware_io=False,weights_unchanged=True)
(out/'restores.json').write_text(json.dumps(proofs,indent=2)+'\n')
np.savez_compressed(out/'conditions.npz',flags=np.stack(flags),roll=np.stack(admitted),arms=roles,conditions=list(tests))
print(summary)

import hashlib
roster=sorted(planned)
assert roster==[167,223,235,297,346,352,439,465,677,836]
ix=[ids.index(w) for w in roster]
f=out/'poses.npz'
np.savez_compressed(f,worlds=roster,q=np.stack([saved[role][229:330,ix] for role in roles]))
packet=dict(pose_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),collection=node['collection_sha256'],
            stable={role:{str(w):int((flags[i][-150:,w]==0).sum()) for w in roster} for i,role in enumerate(roles)},
            sources={role:{key:c['branches'][role][key] for key in ['standing_sha256','support.json','measured-targets.npz']} for role in roles})
(out/'packet.json').write_bytes((json.dumps(packet,indent=2)+'\n').encode())
