"""Verify restores, full control packets and end-of-step scoring independently of the simulator."""
from pathlib import Path
import hashlib,sys,json,io,csv
import numpy as np
from force_rise_turn_wrench import solve

root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-ankle-677-repeats'
src=out.parent/'rise-load-timing'
raw=root/'records/evaluations'/out.name
spec=json.loads((root/'configs/experiments/rise_ankle_677_repeats.json').read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def load(file,h):
    assert sha(file)==h,file
    with np.load(file) as z:return dict(z)
def emit(name,rows):
    f=out/(name+'.csv')
    buf=io.StringIO();wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    wr.writeheader()
    for row in rows:wr.writerow({k:round(float(v),8) if isinstance(v,(np.floating,float)) else v for k,v in row.items()})
    if '--export' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue(),f
assert sha(src/'receipt.json')==spec['parent_hash']
parent=json.loads((src/'receipt.json').read_bytes())
def original(tag):return load(src/(tag+'.npz'),parent['traces'][tag])
def archive(meta,tag):
    snap=meta['snapshots'][tag];records=[];loc=meta['worlds'].index(677)
    for arm in meta['order']:
        key=tag+'-'+arm;info=meta['arms'][key]
        packet=load(raw/(key+'.npz'),info['sha256'])
        tail=load(raw/(key+'-550.npz'),info['tail'])
        np.testing.assert_array_equal(packet['k'],np.arange(snap['clock'],550))
        x={}
        for field in ['q','v','prev','head','feet','obs','loads','ages','policy','received','target','offset','motor']:
            val=packet[field];x['initial_'+field]=val[0]
            if field in tail:val=np.concatenate([val,tail[field][None]])
            x[field]=val[:,loc]
        for field in ['sub','ticks','load_newton','weight']:x[field]=tail[field]
        for field in ['contacts','count','constraint','com']:x[field]=tail[field]
        for field in ['q','v','prev','obs','loads','ages','received','target','policy','motor']:
            x['fork_'+field]=packet[field][info['fork']-snap['clock']]
        records.append(x)
    cap=max(u['contacts'].shape[1] for u in records)
    for u in records:
        t=u['contacts'];u['contacts']=np.pad(t,((0,0),(0,cap-t.shape[1]),(0,0)))
    return {k:np.stack([a[k] for a in records]) for k in records[0]}
def inclination(obs):
    gravity=obs[...,3:6].astype(float)
    return np.degrees(np.arccos(np.clip(-gravity[...,2]/np.linalg.norm(gravity,axis=-1),-1,1)))
def verify(tag,z,meta):
    snap=meta['snapshots'][tag];start=snap['clock'];loc=meta['worlds'].index(677)
    assert snap==dict(parent['snapshots']['677'],order=spec['order'],wait=0)
    assert snap['proof']['physical']['counters']==[start,5*start]
    old=original('677')
    for f in ['q','v','prev','head','feet','obs','loads','ages']:
        expected=old['initial_'+f][0]
        np.testing.assert_array_equal(z['initial_'+f],np.stack([expected]*4))
        np.testing.assert_array_equal(z[f][:,0],z['initial_'+f][:,loc])
    np.testing.assert_allclose(z['prev'][:,1:],z['received'],atol=2e-5,rtol=0)
    np.testing.assert_allclose(z['received'],z['target'],atol=2e-5,rtol=0)
    assert np.max(abs(z['received']-z['prev'][:,:-1]))<=.040002
    assert all(np.isfinite(a).all() for a in z.values())
    last=inclination(np.vstack([old['pre_obs'][-2:],z['obs'][0,0]]))
    floor=min(old['pre_loads'][-4:,1:].min(),z['loads'][0,0,1:].min())
    assert abs(floor-snap['minimum'])<1e-8 and snap['eligible']==bool((last>15).all())
    trigger=bool((last>15).all() and floor<.4)
    phase=np.rad2deg(abs(z['prev'][...,[3,12]].astype(float)).mean(-1))
    lo,hi=np.array(parent['limits'],np.float32).T;tol=np.deg2rad(2.)
    summary=[];rows=[];curves=[]
    origin,=[o for o in meta['starts'] if o['tag']==tag]
    split=origin['k'];ix=split-start
    assert origin['entry']+9==split and origin['physical']['counters']==[split,split*5]
    assert origin['origin']['physical']==snap['proof']['physical']
    assert all(len(origin[k])==64 for k in ['controller','input_hash'])
    assert len({meta['arms'][tag+'-'+r]['command_hash'] for r in meta['order']})==1
    for name in ['q','v','prev','obs','loads','ages','head','feet']:
        np.testing.assert_array_equal(z[name][:,:ix+1],np.repeat(z[name][:1,:ix+1],4,0))
    for name in ['q','v','prev','obs','loads','ages','policy','received','target','motor']:
        batch=z['fork_'+name];sample=z[name][:,ix]
        np.testing.assert_array_equal(batch[:,loc],sample)
        if name=='motor':continue  # End-of-step actuator output follows the solve.
        if name in ('target','received'):
            batch=batch.copy();batch[:,loc,13]=0
        np.testing.assert_array_equal(batch,np.repeat(batch[:1],4,0),err_msg=name)
    for name in ['target','received','motor','policy']:
        np.testing.assert_array_equal(z[name][:,:ix],np.repeat(z[name][:1,:ix],4,0))
    previous=float(z['prev'][0,ix,13]);proposal=float(z['target'][0,ix,13])
    deferred=bool(trigger and phase[0,0]<spec['degrees'])
    assert origin['deferred']==deferred==bool(origin['entry']>start)
    possible=bool(deferred and proposal>previous)
    assert np.all(z['target']>=lo-2e-5) and np.all(z['target']<=hi+2e-5)
    for j,role in enumerate(meta['order']):
        info=meta['arms'][tag+'-'+role];applied=bool(possible and role.startswith('alternate'))
        assert info['applied']==applied and info['eligible']==trigger
        assert info['restore']['physical']==snap['proof']['physical'] and info['restore']['motion']==snap['motion']
        assert info['first']==start and info['last']==549
        for f in ['received','policy','target']:
            send=z['initial_'+f][j];ref=old['initial_'+f][0]
            np.testing.assert_array_equal(np.delete(send,loc,0),np.delete(ref,loc,0))
            if not trigger:np.testing.assert_array_equal(send,ref)
        step=np.arange(start,551);ticks=z['ticks'][j]
        np.testing.assert_array_equal(ticks,np.repeat(np.arange(split,split+spec['samples']),5))
        a=z['sub'][j];ix=ticks[::5]-start
        q=z['q'][j];v=z['v'][j];obs=z['obs'][j];loads=z['loads'][j]
        np.testing.assert_array_equal(a[::5,:21],q[ix]);np.testing.assert_array_equal(a[::5,21:41],v[ix])
        np.testing.assert_array_equal(a[4::5,45],q[ix+1,19]);np.testing.assert_array_equal(a[4::5,55],v[ix+1,9])
        np.testing.assert_allclose(a[:,47:50],z['load_newton'][j,:,1:]/z['weight'][j],atol=2e-6)
        measured=inclination(obs)
        true=np.degrees(np.arccos(np.clip(1-2*np.square(q[:,4:6].astype(float)).sum(1),-1,1)))
        speed=np.linalg.norm(v[:,3:6],axis=1)
        angular=np.linalg.norm(obs[:,:3],axis=-1)
        guards=dict(head=~z['head'][j].astype(bool),load=loads[:,1:].min(1)>=.10,
                    height=q[:,2]>=.11916,angle=measured<=19.,gyro=angular<=1)
        live=np.logical_and.reduce(list(guards.values()))
        assert live[0] and info['fork']==split
        extra=((phase[j]>=spec['degrees'])|(step>=start+spec['max_wait'])) if trigger else np.ones(len(step),bool)
        passed=np.flatnonzero(live&extra)
        entry=int(step[passed[0]]) if passed.size and step[passed[0]]<550 else None
        assert info['entry']==entry==origin['entry']
        np.testing.assert_array_equal(z['offset'][j],np.maximum(-1,step[:-1]-entry) if entry else -np.ones(len(step)-1))
        tests=dict(tilt=true<=15.,speed=speed<=1,height=abs(q[:,2]-.139158)<=.02,left=z['feet'][j,:,0],right=z['feet'][j,:,1],
                   joint=((q[:,7:]>=lo-tol)&(q[:,7:]<=hi+tol)).all(1))
        ok=np.logical_and.reduce(list(tests.values()))
        lost=np.flatnonzero(~ok[-150:])
        age=entry-start if entry else None
        missed=step[-150:][lost]
        key=dict(tag=tag,arm=role)
        n=split-start
        requested=(previous+proposal)/2 if applied else proposal
        actual=z['received'][j,n,13]
        assert (info['prior'],info['proposal'])==(previous,proposal)
        assert abs(info['requested']-requested)<1e-6 and abs(actual-requested)<2e-5
        assert np.isfinite(z['motor'][j,n]).all()
        delta=float(actual-z['received'][0,n,13])
        assert bool(abs(delta)>2e-5)==applied
        resolved=solve(dict(q=a[:,:21],contacts=z['contacts'][j],count=z['count'][j],
            constraint=z['constraint'][j],com=z['com'][j],normal=z['load_newton'][j]))
        def by_step(name):return resolved[name].reshape(-1,5).mean(1)
        right=by_step('right_Nm')*1000
        for l in range(spec['samples']):
            curves.append(dict(**key,k=split+l,age=9+l,ms=l*20,prev=z['prev'][j,n+l,13],
                target=z['received'][j,n+l,13],angle=q[n+l,20],rate=v[n+l,19],
                right_mNm=right[l],left_mNm=1000*by_step('left_Nm')[l],total_mNm=1000*by_step('total_Nm')[l],
                right_N=by_step('right_N')[l],left_N=by_step('left_N')[l],body_speed=speed[n+l]))
        summary.append(dict(**key,trigger=int(applied),changed=int(abs(delta)>2e-5),start=start,entry=entry,
             deferred=int(deferred),fork=split,previous=previous,proposal=proposal,increment=proposal-previous,
             actual=actual,delta=delta,rate10=v[n+1,19],right12_mNm=right[3],speed14=speed[n+5],
             stable=150-len(lost),
             first_miss=missed[0] if len(lost) else '',last_miss=missed[-1] if len(lost) else '',
             **{name:int(np.count_nonzero(~test[-150:].astype(bool))) for name,test in tests.items()}))
        for i,k in enumerate(step):
            rows.append(dict(**key,k=k,entry=entry,phase=phase[j,i],head=int(z['head'][j,i]),head_bw=loads[i,0],left=loads[i,1],right=loads[i,2],
                observed=measured[i],tilt=true[i],speed=speed[i],height=q[i,2],ready=int(live[i]),phase_ok=int(extra[i]),
                blocks=' '.join(n for n,t in guards.items() if not t[i]),good=int(ok[i]),miss=' '.join(n for n,t in tests.items() if not t[i])))
    return summary,rows,curves

def main():
    file=out/'receipt.json'
    if '--export' in sys.argv:
        meta=json.loads((raw/'results.json').read_bytes());meta['traces']={}
        for tag in spec['tags']:
            z=archive(meta,tag);verify(tag,z,meta)
            p=out/(tag+'.npz');np.savez_compressed(p,**z);meta['traces'][tag]=sha(p)
        file.write_text(json.dumps(meta,indent=2)+'\n',newline='\n')
    meta=json.loads(file.read_bytes())
    assert not meta['learning_updates'] and not meta['hardware_io'] and meta['seed']==1257
    assert meta['worlds']==parent['worlds'] and meta['simulated']==896 and meta['other_playback']==886
    assert meta['order']==spec['order']==['original-a','alternate-a','alternate-b','original-b']
    common=sum(f['k']-meta['snapshots'][f['tag']]['clock'] for f in meta['starts'])
    assert len(meta['arms'])==16 and meta['elapsed_controls']==3248-3*common and meta['physics_steps']==5*meta['elapsed_controls']
    assert sum(x['last']-x['first']+1 for x in meta['arms'].values())==3248
    summary=[];curves=[];impulses=[];pairs=[];n=0
    fixed=[152,176,223,297,404,428,439,677]
    for tag in spec['tags']:
        z=load(out/(tag+'.npz'),meta['traces'][tag])
        u,v,t=verify(tag,z,meta);impulses+=t;summary+=u;curves+=v;n+=z['sub'].shape[0]*z['sub'].shape[1]
        base=[u[0],u[3]];cand=[u[1],u[2]]
        gain=int(677 in fixed and all(y['changed'] and x['stable']<150 and y['stable']==150 for x,y in zip(base,cand)))
        lost=int(any(x['stable']==150 and y['stable']<150 for x,y in zip(base,cand)))
        assert z['q'].shape[0]==4 and z['q'].shape[1]==204
        assert u[0]['start']==347 and meta['snapshots'][tag]['world']==677
        assert len({x['fork'] for x in u})==1
        origin,=[b for b in meta['starts'] if b['tag']==tag]
        pairs.append(dict(tag=tag,head350=int(z['head'][0,3]),head_bw350=z['loads'][0,3,0],
                          right_bw350=z['loads'][0,3,2],ankle_speed350=z['v'][0,3,19],
                          shared=origin['physical']['state_sha256'],fork=u[0]['fork'],changed=int(u[1]['changed'] and u[2]['changed']),
                          proposal=u[0]['proposal'],prior=u[0]['previous'],sent=u[1]['actual'],original_a=u[0]['stable'],original_b=u[3]['stable'],candidate_a=u[1]['stable'],candidate_b=u[2]['stable'],
                          entry_a=u[1]['entry'],entry_b=u[2]['entry'],gain=gain,lost=lost))
    assert n==1920
    for name,data in [('scores',summary),('motion',curves),('pairs',pairs),('ankle',impulses)]:emit(name,data)
    gains=[a['tag'] for a in pairs if a['gain']];losses=[a['tag'] for a in pairs if a['lost']]
    levels=sorted(set(x['head350'] for x in pairs))
    strata=[]
    for flag in levels:
        sample=[v for v in pairs if v['head350']==flag]
        strata.append(dict(head350=flag,starts=len(sample),commands=sum(v['changed'] for v in sample),
            originals=sum(v['original_a']==150 for v in sample)+sum(v['original_b']==150 for v in sample),
            alternates=sum(v['candidate_a']==150 for v in sample)+sum(v['candidate_b']==150 for v in sample),
            denominator=2*len(sample),gains=sum(v['gain'] for v in sample),losses=sum(v['lost'] for v in sample)))
    emit('strata',strata)
    all_hold=all(x['candidate_a']==x['candidate_b']==150 for x in pairs)
    decision=dict(gained_prefixes=gains,lost_prefixes=losses,starts=len(pairs),different_physical_hashes=len({x['shared'] for x in pairs}),
            head_contact_states_seen=levels,all_candidate_holds=all_hold,eligible_for_full_recheck=False,fixed=fixed,
            selected=spec['focus'],formal_gate_scored=False,adopted=False,learning_updates=0,hardware_io=False)
    f=out/'decision.json'
    if '--export' in sys.argv:f.write_text(json.dumps(decision,indent=2)+'\n',newline='\n')
    assert decision==json.loads(f.read_bytes())
    print('Verified 16 restored arms, 1920 sampled solves, 2400 scored states. Gained prefixes',gains,'lost prefixes',losses)
if __name__=='__main__':main()
