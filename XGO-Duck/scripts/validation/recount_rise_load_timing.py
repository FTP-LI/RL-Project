"""Verify restored boundaries and re-score the measured wait trials offline."""
import hashlib,sys,json,csv,io
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parents[2]
stage='rise-load-timing'
raw=base/'records/evaluations'/stage
out=base/'records/reports'/stage
cfg=json.loads((base/'configs/experiments/rise_load_timing.json').read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p,h):
    assert sha(p)==h,p
    with np.load(p) as z:return dict(z)
def emit(name,rows):
    buf=io.StringIO()
    wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
    if '--write' in sys.argv:(out/name).write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert (out/name).read_text(encoding='utf8')==buf.getvalue()
states=['q','v','loads','head','feet','prev','obs','ages']
commands=['first_ready','delay','target','received','policy','offset']
if '--export' in sys.argv:
    meta=json.loads((raw/'results.json').read_bytes())
    src=base/cfg['source_plan']
    assert sha(src)==cfg['sources'][cfg['source_plan']]
    plan=json.loads(src.read_bytes())
    meta['limits']=plan['environment']['joint_limits']
    meta['names']=plan['walking']['joint_names']
    meta['stand']=plan['policy_home']['stand-and-base']
    meta['traces']={}
    for tag,snap in meta['snapshots'].items():
        h=meta['worlds'].index(snap['world'])
        attempt=snap['attempt']
        info=meta['starts'][attempt-1]
        assert info['playback']==snap['playback']
        before=load(raw/f'prefix-{attempt}.npz',info['sha256'])
        length=snap['clock']-175
        prefix={key:before[key][:length,h] for key in states+commands}
        assert np.array_equal(before['k'][:length],np.arange(175,snap['clock']))
        assert int(before['offset'][length,h])==snap['original']
        rows=[]
        for role in snap['order']:
            key=tag+'-'+role
            info=meta['arms'][key]
            packet=load(raw/(key+'.npz'),info['sha256'])
            end=load(raw/(key+'-550.npz'),info['tail'])
            assert np.array_equal(packet['k'],np.arange(snap['clock'],550))
            for field in ('q','v','prev','obs','loads','head','feet','ages'):
                if rows:np.testing.assert_array_equal(packet[field][0],rows[0][field][0])
                packet[field]=np.concatenate((packet[field],end[field][None]))
            np.testing.assert_allclose(packet['target'],packet['received'],atol=2e-5,rtol=0)
            np.testing.assert_allclose(packet['prev'][1:],packet['received'],atol=2e-5,rtol=0)
            assert abs(packet['target']-packet['prev'][:-1]).max()<=.040002
            for key in ('sub','ticks'):packet[key]=end[key]
            rows.append(packet)
        # Keep the focal trace and the ten initial closed-loop packets. Full controls remain local.
        z={key:np.stack([r[key][:,h] for r in rows]) for key in states+commands}
        for key in ['sub','ticks']:z[key]=np.stack([r[key] for r in rows])
        for key in states+commands:z['pre_'+key]=prefix[key][:length]
        for key in states+['received','target','delay','first_ready','policy']:
            z['initial_'+key]=np.stack([r[key][0] for r in rows])
        for key in ('target','received','policy'):z['prefix_'+key]=before[key][length]
        z['motor']=np.stack([r['motor'][:,h] for r in rows])
        f=out/(tag+'.npz')
        np.savez_compressed(f,**z)
        meta['traces'][tag]=sha(f)
    (out/'receipt.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf8',newline='\n')
meta=json.loads((out/'receipt.json').read_bytes())
assert not meta['learning_updates'] and not meta['hardware_io'] and meta['seed']==1257
assert meta['order']==cfg['order']==['original-a','alternate-a','alternate-b','original-b']
assert meta['simulated']==896 and len(meta['worlds'])==10 and meta['other_playback']==886
assert len(meta['starts'])==cfg['prefixes']==1 and len(meta['arms'])==sum(len(x['order']) for x in meta['snapshots'].values())
assert sum(a['last_control']-174 for a in meta['starts'])+sum(a['last']-a['first']+1 for a in meta['arms'].values())==meta['elapsed_controls']<=cfg['max_controls']
assert meta['physics_steps']==5*meta['elapsed_controls']
lo,hi=np.asarray(meta['limits'],np.float32).T
tol=np.deg2rad(2.)
def checkmask(z):
    tilt=np.rad2deg(np.arccos(np.clip(1-2*(z['q'][...,4:6].astype(float)**2).sum(-1),-1,1)))
    speed=np.linalg.norm(z['v'][...,3:6],axis=-1)
    joint=((z['q'][...,7:]>=lo-tol)&(z['q'][...,7:]<=hi+tol)).all(-1)
    return tilt,speed,dict(tilt=tilt<=15,speed=speed<=1,height=abs(z['q'][...,2]-.139158)<=.02,
            left=z['feet'][...,0],right=z['feet'][...,1],joint=joint)
def ready(data):
    o=data['obs']
    norm=np.linalg.norm(o[...,3:6],axis=-1)
    return (~data['head'].astype(bool))&(data['loads'][...,1:].min(-1)>=.10)&(data['q'][...,2]>=.11916)&(norm>0)&(-o[...,5]>=norm*np.cos(np.deg2rad(19)))&(np.linalg.norm(o[...,:3],axis=-1)<=1.)
assert set(meta['snapshots'])==set(cfg['tags']) and meta['names'][12]=='right_knee'
assert cfg['wait']==dict(original=0,legacy_low=1,new_low=3,high=4,threshold=.4,cycles=5,tilt=15,tilt_cycles=3)
divergence=[];summary=[];trace=[];signals=[];pairs=[];phase=[]
fixed=[152,176,223,297,404,428,439,677]
for tag in cfg['tags']:
    snap=meta['snapshots'][tag]
    z=load(out/(tag+'.npz'),meta['traces'][tag])
    start=snap['clock'];loc=meta['worlds'].index(int(tag));order=snap['order'];m=len(order)
    assert snap['proof']['physical']['counters']==[start,5*start]
    assert 300<=start==snap['first']<391 and (z['pre_offset']<0).all()
    minimum=float(min(z['pre_loads'][-4:,1:].min(),z['loads'][0,0,1:].min()))
    v=np.vstack((z['pre_obs'][-2:,3:6],z['obs'][0,0,3:6])).astype(float)
    trigger=bool(np.all(-v[:,2]<np.linalg.norm(v,axis=1)*np.cos(np.deg2rad(15))))
    wait=(4 if minimum>=.4 else 3) if trigger else 0
    assert snap['wait']==wait and snap['eligible']==trigger and minimum==snap['minimum']
    assert order==cfg['low_order' if wait==3 else 'order']
    for key in states:
        for j in range(m):
            np.testing.assert_array_equal(z['initial_'+key][j],z['initial_'+key][0])
            np.testing.assert_array_equal(z[key][j,0],z['initial_'+key][j,loc])
    np.testing.assert_allclose(z['prev'][:,0],np.stack([z['pre_received'][-1]]*m),atol=2e-5,rtol=0)
    np.testing.assert_allclose(z['prev'][:,1:],z['received'],atol=2e-5,rtol=0)
    np.testing.assert_allclose(z['target'],z['received'],atol=2e-5,rtol=0)
    assert np.max(abs(z['received']-z['prev'][:,:-1]))<=.040002
    assert z['sub'].shape==(m,165,50)
    tilt,speed,tests=checkmask(z)
    ok=np.logical_and.reduce(list(tests.values()))
    w,x,y,u=z['q'][:,:,3:7].astype(float).transpose(2,0,1)
    up=np.stack([2*(x*u-w*y),2*(y*u+w*x),1-2*(x*x+y*y)],-1)
    up/=np.linalg.norm(up,axis=-1,keepdims=True)
    elev=np.degrees(np.arcsin(up[...,0]))
    rate=np.degrees(np.cross(up,z['v'][:,:,3:6])[...,0]/np.sqrt(1-up[...,0]**2))
    scores={};all_first={};steps=np.arange(start,551)
    for j,arm in enumerate(order):
        info=meta['arms'][tag+'-'+arm]
        assert info['restore']['motion']==snap['motion'] and info['restore']['physical']==snap['proof']['physical']
        delay=0 if arm.startswith('original') else 1 if arm.startswith('legacy') else wait
        assert delay==info['wait'] and start==info['first'] and info['last']==549
        assert (z['delay'][j]==(delay or -1)).all() and (z['first_ready'][j]==(start if delay else -1)).all()
        live=ready({k:z[k][j] for k in states})
        assert live[0]
        possible=steps[:-1][live[:-1]&(steps[:-1]>=start+delay)]
        entry=int(possible[0]) if len(possible) else None
        assert info['entry']==entry,(arm,tag,info['entry'],entry)
        assert np.array_equal(z['offset'][j],np.maximum(-1,steps[:-1]-(entry or 551)))
        others=np.arange(10)!=loc if delay else np.ones(10,bool)
        for field in ('received','target','policy'):
            np.testing.assert_array_equal(z['initial_'+field][j,others],z['prefix_'+field][others])
        delta=float(abs(z['received'][j,0]-z['prefix_received'][loc]).max())
        if not delay:assert delta==0
        else:all_first[arm]=delta
        a=z['sub'][j];ticks=z['ticks'][j]
        assert np.array_equal(ticks,np.repeat(np.r_[start:start+10,400:423],5))
        sample=ticks[::5]-start
        np.testing.assert_array_equal(a[::5,:21],z['q'][j,sample])
        np.testing.assert_array_equal(a[::5,21:41],z['v'][j,sample])
        np.testing.assert_array_equal(a[4::5,45],z['q'][j,sample+1,19])
        np.testing.assert_array_equal(a[4::5,46],z['v'][j,sample+1,18])
        np.testing.assert_array_equal(a[4::5,41],z['motor'][j,sample,12])
        assert np.isfinite(a).all()
        keys=dict(tag=tag,arm=arm)
        for t,b in enumerate(a):
            k=ticks[t]
            signals.append(dict(**keys,k=k,ms_end=4*(t%5+1),target=z['received'][j,k-start,12],
                knee_before=b[19],v_before=b[39],motor=b[41],actuator=b[42],constraint=b[43],
                accel=b[44],knee_after=b[45],v_after=b[46],head=b[47],left=b[48],right=b[49]))
            if t%5==4:
                i=k+1-start
                for foot,n in [('left',0),('right',1)]:
                    phase.append(dict(**keys,k=k+1,side=foot,last_solve=b[48+n],next_load=z['loads'][j,i,1+n],
                            contact=int(z['feet'][j,i,n]),window=int(k>=400)))
        o=z['obs'][j].astype(float);norm=np.linalg.norm(o[:,3:6],axis=1)
        guards=dict(head=~z['head'][j].astype(bool),feet=z['loads'][j,:,1:].min(-1)>=.1,
                    height=z['q'][j,:,2]>=.11916,angle=(norm>0)&(-o[:,5]>=norm*np.cos(np.deg2rad(19))),
                    gyro=np.linalg.norm(o[:,:3],axis=1)<=1.)
        np.testing.assert_array_equal(np.logical_and.reduce(list(guards.values())),live)
        for i,k in enumerate(steps):
            trace.append(dict(**keys,k=k,age=k-start,ready=int(live[i]),blocked=' '.join(n for n,mask in guards.items() if not mask[i]),entry=entry,tilt=tilt[j,i],speed=speed[j,i],
                elevation=elev[j,i],rate=rate[j,i],left=z['loads'][j,i,1],right=z['loads'][j,i,2],
                knee=z['q'][j,i,19],velocity=z['v'][j,i,18],good=int(ok[j,i]),
                miss=' '.join(n for n,mask in tests.items() if not mask[j,i])))
        score=int(ok[j,-150:].sum());scores[arm]=score
        lost=steps[-150:][~ok[j,-150:]]
        summary.append(dict(**keys,first=start,minimum=minimum,wait=delay,entry=entry,elapsed=entry-start if entry else '',
            command_delta=delta,knee_error=z['received'][j,0,12]-z['q'][j,0,19],torque=a[0,42],
            impulse20=a[:5,42].astype(float).sum()*.004,v1=a[4,46],right1=z['loads'][j,1,2],
            rate2=rate[j,2],angle10=elev[j,10],stable=score,first_miss=lost[0] if len(lost) else ''))
    for trial in 'ab':
        for other in ['original']+(['legacy'] if wait==3 else []):
            ref=order.index(other+'-'+trial);cand=order.index('alternate-'+trial)
            def first_cross(a,b,limit):
                steps=np.flatnonzero(abs(a-b)>limit)
                return int(steps[0]) if steps.size else -1
            gap=abs(z['received'][ref]-z['received'][cand])
            sep=first_cross(gap.max(1),0,2e-5)
            b=z['sub']
            torque=first_cross(b[ref,:50,42],b[cand,:50,42],1e-4)
            motion=first_cross(b[ref,:50,46],b[cand,:50,46],1e-3)
            divergence.append(dict(tag=tag,trial=trial,reference=other,requested=wait,
                first_command=start+sep if sep>=0 else '',largest_joint=meta['names'][int(gap[sep].argmax())] if sep>=0 else '',
                max_delta=gap[sep].max() if sep>=0 else '',first_torque_end_ms=4*(1+torque) if torque>=0 else '',
                first_velocity_end_ms=4*(1+motion) if motion>=0 else ''))
    def both(name):return [scores[name+'-'+a] for a in 'ab']
    orig=both('original');alt=both('alternate')
    if wait==3:
        for trial in 'ab':
            np.testing.assert_array_equal(z['received'][order.index('legacy-'+trial),0],z['received'][order.index('alternate-'+trial),0])
    changed=bool(trigger and min(all_first['alternate-'+a] for a in 'ab')>2e-5)
    pairs.append(dict(tag=tag,fixed=int(int(tag) in fixed),trigger=int(trigger),changed=int(changed),
        original_a=orig[0],original_b=orig[1],alternate_a=alt[0],alternate_b=alt[1],
        legacy_a=scores.get('legacy-a',''),legacy_b=scores.get('legacy-b',''),
        gain=int(changed and max(orig)<150 and min(alt)==150 and int(tag) in fixed),
        lost=int(any(a==150 and b<150 for a,b in zip(orig,alt)))))
for name,rows in [('divergence.csv',divergence),('summary.csv',summary),('pairs.csv',pairs),('motion.csv',trace),('substeps.csv',signals),('phases.csv',phase)]:emit(name,rows)
gains=[int(r['tag']) for r in pairs if r['gain']]
losses=[int(r['tag']) for r in pairs if r['lost']]
decision=dict(fixed=fixed,sampled=cfg['focus'],gains=gains,losses=losses,eligible_for_full_recheck=len(gains)>=2 and not losses,
    formal_gate_scored=False,learning_updates=0,hardware_io=False,scored=len(summary)*150,solves_observed=len(signals))
file=out/'decision.json'
if '--write' in sys.argv:file.write_text(json.dumps(decision,indent=2)+'\n',newline='\n')
assert decision==json.loads(file.read_bytes())
print('Recounted',len(summary),'arms,',len(signals),'solver steps,',len(summary)*150,'scored ticks. Gains',gains,'losses',losses)
