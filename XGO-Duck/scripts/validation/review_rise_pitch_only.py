"""Recompute rise, terminal hold and roll eligibility from the shared control-342 decision."""
import csv
import json
import numpy as np
from review_standing_transfer_repeatability import FIXED,KEYS,motor,window,verified,read,ROOT

stage='rise-pitch-only'
out=ROOT/'records/reports'/stage
node=read(ROOT/'project.json')['goal_execution']['rise_pitch_only']
coll=verified(ROOT/node['collection'],node['collection_sha256'])
d=coll.parent
c=read(coll)
cfg=read(verified(ROOT/node['protocol'],node['protocol_sha256']))
proof=read(verified(d/'handoff.json',c['handoff_sha256']))
assert proof['proof']['physical']['counters']==[175,875]
assert c['actor_weights_unchanged'] and not c['learning_updates'] and not c['reserved_seed_used']
assert c['controls']==1600 and c['physics_substeps']==8000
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

jump=read(verified(d/'decision.json',c['decision_sha256']))
assert jump['proof']['physical']['counters']==[342,1710] and len(jump['worlds'])==10
archive=d.parent/'rise-pitch-memory'
meta=read(verified(archive/'collection.json',cfg['references']['records/evaluations/rise-pitch-memory/collection.json']))
assert c['decision_sha256']==meta['decision_sha256'] and jump==read(verified(archive/'decision.json',meta['decision_sha256']))
original_branch=meta['branches'][roles[0]]
server=window(archive/roles[0],original_branch,176,342)
arch_sent,arch_obs=motor(archive/roles[0],original_branch)
with np.load(verified(archive/roles[0]/'endpoint-contact.npz',original_branch['contact_sha256'])) as z:shared_live=z['fresh'][:343].copy()
common={k:np.concatenate([pre[k],server[k]]) for k in KEYS}
details=[];pack=[];inputs=[];gate=dict(cfg["upright_transfer"],tilt_deg=19.)
stats=[]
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
    assert c['decision_restore'][role]==dict(physical=jump['proof'],planner=jump['memory'])
    late=window(folder,b,343,600)
    a={k:np.concatenate([common[k],late[k]]) for k in KEYS}
    sent,obs=motor(folder,b)
    # Keep the original scoring flags; take visual contact markers from the refreshed endpoint.
    with np.load(verified(folder/'endpoint-contact.npz',b['contact_sha256'])) as z:
        np.testing.assert_array_equal(z['control'],np.arange(601))
        live=z['fresh']
        live[:343]=shared_live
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
    np.testing.assert_array_equal(obs[242],seen.setdefault('decision_obs',obs[242]))
    np.testing.assert_array_equal(obs[242],arch_obs[242])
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
        prior[241]=arch_sent[241]
    elif role==roles[1]:
        assert {r['world']:r['status'] for r in selection}==original
        np.testing.assert_array_equal(prior[75],sent[75])
    else:
        assert {r['world']:r['status'] for r in selection}==original
    records=read(verified(path/'confirmation.json',b['confirmation.json']))
    support=read(verified(path/'support.json',b['support.json']))['loads']
    assert set(map(int,records))==planned==delivered
    for label,packets in records.items():
        w=int(label);item=next(x for x in selection if x['world']==w)
        with np.load(verified(path/f'measured-path-{w}.npz',item['path_sha256'])) as z:
            pathq=z['planned_qpos']
        with np.load(old/'sole-pairs'/f'{w}.npz') as z:np.testing.assert_array_equal(z['original'],pathq)
        entry=next((x['control'] for x in logs[label] if x['entry']),None)
        changes=[]
        neck={e['control']:e for e in logs[label] if 'held' in e}
        first_lift=min(neck) if neck else None
        assert [r['k'] for r in packets]==list(range(342,431))
        for row in packets:
            k=row['k'];idx=k-342
            j=support[idx];bw=j['loads'][j['ids'].index(w)]
            np.testing.assert_allclose(bw[1:],row['feet'],atol=1e-6)
            u=sent[k-100,w]
            np.testing.assert_allclose(u,row['sent'],rtol=0,atol=2e-5)
            prev=sent[k-101,w] if k>342 else prior[241,w]
            np.testing.assert_allclose(prev,row['prev'],rtol=0,atol=2e-5)
            raw=row['reference']
            base_entry=row['base_entry']
            delta=0.
            assert ('packet' in row)==(entry is not None and 1<=k-entry<=24)
            if base_entry is not None:
                np.testing.assert_array_equal(row['packet'][:6],obs[k-100,w,:6])
                assert base_entry==k and raw is not None
                delta=float(abs(u.astype(float)-raw).max())
                np.testing.assert_allclose(np.delete(u,2),np.delete(np.asarray(raw),2),atol=2e-5,rtol=0)
                if delta>2e-5:
                    assert role==roles[-1] and 1<=k-entry<=24
                    changes.append(k);changed.add(w)
            elif raw is not None:np.testing.assert_array_equal(row['sent'],raw)
            assert (row['entry'] is not None)==('alpha' in row)
            assert row['entry']==(entry if entry and k>=entry else None)
            zero=[0.]*14
            pack.append([row['prev'],row['sent'],u,raw or zero,row.get('base_path',zero),row.get('base_stand',zero),row.get('path',zero),row.get('stand',zero)])
            inputs.append([*obs[k-100,w,:6],*row['feet'],float(row['head'])])
            details.append(dict(role=role,world=w,k=k,clock=row['clock'],free=row['free'],left=bw[1],right=bw[2],head=bw[0],
                contact=int(row['head']),neck_first=first_lift,neck_proposed=neck.get(k,{}).get('proposed'),neck_held=neck.get(k,{}).get('held'),base_entry=base_entry,entry=row['entry'],alpha=row.get('alpha',0.),delta=delta))
        meters.append(dict(role=role,world=w,entry=entry,first_effect=changes[0] if changes else None))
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
            diff=np.abs(sent[75:,w]-prior[75:,w]).max(axis=1);diff[:167]=0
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
np.savez_compressed(out/'blend.npz',pack=np.array(pack,dtype=np.float32),inputs=np.asarray(inputs),
    limits=np.array(cfg['walking']['joint_limits']),names=cfg['walking']['joint_names'])
np.savez_compressed(ROOT/'records/experiments'/stage/'poses.npz',ids=ids,**saved)
for name,data in [('gate.csv',details),('handoff.csv',meters),('worlds.csv',pop),('focus.csv',focus),('postures.csv',stats),('motion.csv',traces)]:
    save(name,data)
shared=FIXED-sets[0]-sets[1]
failures=[]
for x in stats:
    if x['role']!=roles[-1]:continue
    pair=[r for r in stats if r['basis']==x['basis'] and r['pose']==x['pose'] and r['role']!=roles[-1]]
    assert len(pair)==2 and all(y['total']==x['total'] for y in pair)
    if x['timely']<max(y['timely'] for y in pair) or x['timely']<.95*x['total']:failures.append([x['basis'],str(x['pose'])])
gains=shared&sets[-1]&changed
decision=dict(arms=summary,gate=gate,shared_omissions=sorted(shared),physical=jump['proof']['physical']['state_sha256'],
    changed=sorted(changed),gains=sorted(gains),lost=sorted((sets[0]&sets[1])-sets[-1]),posture_losses=failures,
    pass_screen=len(gains)>=2 and not failures and len(sets[-1])>=max(map(len,sets[:2])),
    controller=jump['proof']['controller_sha256'],memory=jump['memory'],learning_updates=0,hardware_io=False)
(out/'comparison.json').write_text(json.dumps(decision,indent=2)+'\n')
np.savez_compressed(out/'conditions.npz',flags=np.stack(flags),roll=np.stack(admitted),arms=roles,conditions=list(tests))
print(decision)
