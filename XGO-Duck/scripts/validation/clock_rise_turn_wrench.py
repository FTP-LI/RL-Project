"""Recover the dwell advance from recorded events and compare clock time with control steps."""
from force_rise_turn_wrench import *
paths=[out.parent/'rise-knee-batch',out]
packet=out/'dwell.npz'
if '--export' in sys.argv:
    from review_standing_transfer_repeatability import window,verified,motor
    samples=[];jumps=[];commands=[];profiles=[]
    for folder in paths:
        raw=src.parent/folder.name
        node=read(base/'project.json')['goal_execution'][folder.name.replace('-','_')]
        ledger=read(verified(raw/'collection.json',node['collection_sha256']))
        for arm in roles:
            b=ledger['branches'][arm];loc=raw/arm
            j=loc/'pivot-journal'
            actions,_=motor(loc,b)
            signals=window(loc,b,316,358)
            events=read(verified(j/'dwell-events.json',b['dwell-events.json']))
            candidates=read(verified(j/'measured-selection.json',b['measured-selection.json']))
            for w in [297,677]:
                jump=[(x['control'],x['skip']) for x in events[str(w)] if x['skip']]
                assert len(jump)==1
                jumps.append(jump[0])
                samples.append(signals['qvel'][:,w,6:])
                commands.append(actions[216:259,w])
                entry=next(x for x in candidates if x['world']==w)
                with np.load(verified(j/f'measured-path-{w}.npz',entry['path_sha256'])) as u:
                    profiles.append(u['planned_qpos'][160:200,7:])
    np.savez_compressed(packet,jumps=jumps,vel=samples,sent=commands,profiles=profiles)
with np.load(packet) as z:
    jumps=z['jumps'];speeds=z['vel'];sent=z['sent'];profiles=z['profiles']
assert speeds.shape==sent.shape==(8,43,14)
assert np.max(abs(np.diff(sent,axis=1)))<=.040002
names=read(out.parent/'rise-contact-pair/receipt.json')['names']
cases=rows(out/'cases.csv');info=[];samples=[]
for i,(tick,skip) in enumerate(jumps):
    series=['prior','observed'][i//4];role=roles[(i//2)%2];world=[297,677][i%2]
    item=next(r for r in cases if r['role']==role and r['series']==series and int(r['world'])==world)
    a0=int(375-skip-tick);entry=int(item['entry'])
    assert 352<=tick+a0<375 and 0<skip<=23
    assert np.max(abs(speeds[i,tick-316]))<=.10
    path=profiles[i]
    assert np.max(abs(path[tick+a0-340:]-path[-1]))<1e-7
    k=321 if world==297 else 322
    v=np.abs(speeds[i,k-316]);index=int(v.argmax())
    info.append(dict(**item,jump=tick,skip=skip,advance_before=a0,entry_clock=entry+a0+skip,
                     check_step=k,fastest=names[index],max_speed=v[index],speed_gate=int(v[index]<=.10)))
    for k in range(316,358):
        n=k-316
        v=np.abs(speeds[i,n]);index=int(v.argmax())
        samples.append(dict(series=series,role=role,world=world,k=k,fastest=names[index],max_speed=v[index],
            speed_gate=int(v[index]<=.10),right_ankle_rad_s=speeds[i,n,13],left_hip_pitch_rad_s=speeds[i,n,2],
            avg_knee_target_deg=np.degrees(np.abs(sent[i,n,[3,12]].astype(float)).mean())))
check(out/'clock.csv',info);check(out/'approach.csv',samples)
print('Verified 8 recorded dwell changes and',len(samples),'velocity samples')
