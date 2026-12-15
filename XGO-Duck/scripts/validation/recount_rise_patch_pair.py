"""Verify restored boundaries and re-score the measured wait trials offline."""
import hashlib,sys,json,csv,io
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parents[2]
stage='rise-patch-pair'
raw=base/'records/evaluations'/stage
out=base/'records/reports'/stage
cfg=json.loads((base/'configs/experiments/rise_patch_pair.json').read_bytes())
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
        before=load(raw.parent/cfg['reuse_stage']/f'prefix-{attempt}.npz',info['sha256'])
        length=snap['clock']-175
        prefix={key:before[key][:length,h] for key in states+commands}
        assert np.array_equal(before['k'][:length],np.arange(175,snap['clock']))
        assert int(before['offset'][length,h])==snap['original']
        rows=[]
        for role in meta['order']:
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
            for key in ('joints','sub','count','contacts','com','rot','load_newton'):packet[key]=end[key]
            rows.append(packet)
        # Keep the focal trace and the ten initial closed-loop packets. Full controls remain local.
        z={key:np.stack([r[key][:,h] for r in rows]) for key in states+commands}
        for key in ['normal','joints','sub','count','contacts','com','rot','load_newton']:z[key]=np.stack([r[key] for r in rows])
        for key in states+commands:z['pre_'+key]=prefix[key][:length]
        for key in states+['received','target','delay','first_ready','policy']:
            z['initial_'+key]=np.stack([r[key][0] for r in rows])
        f=out/(tag+'.npz')
        np.savez_compressed(f,**z)
        meta['traces'][tag]=sha(f)
    (out/'receipt.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf8',newline='\n')
meta=json.loads((out/'receipt.json').read_bytes())
assert not meta['learning_updates'] and not meta['hardware_io'] and meta['seed']==1257
assert meta['order']==cfg['order']==['original-a','alternate-a','alternate-b','original-b']
assert meta['simulated']==896 and len(meta['worlds'])==10 and meta['other_playback']==886
assert 1<=len(meta['starts'])<=cfg['prefixes'] and len(meta['arms'])==len(meta['snapshots'])*4
prior=out.parent/cfg["reuse_stage"]/"receipt.json"
assert sha(prior)==cfg['sources'][prior.relative_to(base).as_posix()]
old=json.loads(prior.read_bytes())
assert old['snapshots']==meta['snapshots'] and old['starts']==meta['starts']
assert sum(a['last']-a['first']+1 for a in meta['arms'].values())==meta['elapsed_controls']==cfg['max_controls']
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
assert set(meta['snapshots'])==set(cfg['tags']) and cfg['cap']==.02
summary=[];trace=[];signals=[];pairs=[]
for tag,snap in meta['snapshots'].items():
    z=load(out/(tag+'.npz'),meta['traces'][tag])
    start=snap['clock'];first=snap['first'];loc=meta['worlds'].index(int(tag))
    assert snap['proof']['physical']['counters']==[start,5*start]
    assert 300<=start<=400 and z['pre_q'].shape==(start-175,21)
    # Reconstruct the guard on the recorded measurements *before* sending commands.
    pre={key:z['pre_'+key] for key in states+commands}
    assert ready(pre)[first-175]
    assert np.array_equal(pre['offset'][first-175:],np.arange(start-first)) and (pre['offset'][:first-175]<0).all()
    age=snap['original']
    assert 0<=age<=6 and age==start-first
    def rule(x,n,normal):
        o=x['obs'][n].astype(float)
        rate=-o[:3]@o[3:6]/max(np.linalg.norm(o[3:6]),1e-6)
        change=float(normal[11]-x['prev'][n,11])
        return (0<=x['offset'][n]<=6 and not x['head'][n] and min(x['loads'][n,1:])>=.10
                and abs(rate)>.30 and abs(change)>=.04-2e-6 and rate*change<0. and normal[13]-x['prev'][n,13]<=-.04+2e-6)
    assert not any(rule(pre,n,pre['target'][n]) for n in range(first-175,start-175))
    eligible=snap['eligible']
    assert eligible or age==6
    for key in states:
        for j in range(4):
            np.testing.assert_array_equal(z['initial_'+key][j],z['initial_'+key][0])
            np.testing.assert_array_equal(z[key][j,0],z['initial_'+key][j,loc])
    np.testing.assert_allclose(z['prev'][:,0],np.stack([pre['received'][-1]]*4),atol=2e-5,rtol=0)
    np.testing.assert_allclose(z['prev'][:,1:],z['received'],atol=2e-5,rtol=0)
    np.testing.assert_allclose(z['target'],z['received'],atol=2e-5,rtol=0)
    assert np.max(abs(z['received']-z['prev'][:,:-1]))<=.040002
    assert meta['names'][13]=='right_ankle'
    np.testing.assert_array_equal(z['joints'][:,::5],z['q'][:,:10])
    np.testing.assert_array_equal(z['joints'][:,:,:7],z['sub'][:,:,:7])
    original=load(prior.parent/(tag+'.npz'),old['traces'][tag])
    for key in states+commands:np.testing.assert_array_equal(z['pre_'+key],original['pre_'+key])
    for key in states+['target','policy']:np.testing.assert_array_equal(z['initial_'+key][0],original['initial_'+key][0])
    assert z['sub'].shape==(4,50,16)
    np.testing.assert_array_equal(z['sub'][:,4::5,13],z['q'][:,1:11,20])
    np.testing.assert_array_equal(z['sub'][:,4::5,14],z['v'][:,1:11,19])
    np.testing.assert_array_equal(z['sub'][:,::5,:7],z['q'][:,:10,:7])
    tilt,speed,tests=checkmask(z)
    q=z['q'][:,:,3:7].astype(float)
    w,x,y,u=q.transpose(2,0,1)
    rot=np.stack([2*(x*u-w*y),2*(y*u+w*x),1-2*(x*x+y*y)],-1)
    spin=(rot*z['v'][:,:,3:6]).sum(-1)
    ok=np.logical_and.reduce(list(tests.values()))
    steps=np.arange(start,551)
    for j,arm in enumerate(meta['order']):
        info=meta['arms'][tag+'-'+arm]
        assert info['restore']['motion']==snap['motion'] and info['restore']['physical']==snap['proof']['physical']
        assert info['entry']==first and np.array_equal(z['offset'][j],np.arange(age,550-first))
        local={key:z[key][j] for key in states+commands}
        basecmd=z['normal'][j]
        assert rule(local,0,basecmd[0])==eligible
        applied=[n for n in range(550-start) if arm.startswith('alternate') and rule(local,n,basecmd[n])]
        assert info['applied']==[start+n for n in applied]
        expected=basecmd.copy()
        for n in applied:
            prev=z['prev'][j,n,13]
            expected[n,13]=prev-cfg['cap']
        np.testing.assert_array_equal(expected,z['target'][j])
        np.testing.assert_array_equal(basecmd[0],z['target'][0,0])
        np.testing.assert_array_equal(z['initial_policy'][0],z['initial_policy'][j])
        for field in ['target','received']:
            a=z['initial_'+field]
            np.testing.assert_array_equal(np.delete(a[j],loc,axis=0),np.delete(a[0],loc,axis=0))
        fire=bool(applied)
        changed=np.flatnonzero(abs(z['received'][j,0]-z['received'][0,0])>2e-6)
        assert changed.tolist()==([13] if fire else [])
        fired=bool(changed.size)
        ankle=z['received'][j,0,13]-z['prev'][j,0,13]
        def event(test,length=1):
            for t in range(0,402-start-length+1):
                if test[t:t+length].all():return start+t
            return ''
        lost=np.flatnonzero(~ok[j,-150:])
        summary.append(dict(tag=tag,arm=arm,age=age,trigger=int(fire),changed=int(fired),entry=first,control=start,
            ankle=float(ankle),applications=len(applied),steps_changed=" ".join(map(str,info["applied"])),spin7=float(spin[j,7-age]),spin10=float(spin[j,10-age]),spin3=event(abs(spin[j])>1,3),
            left_off=event(~z['feet'][j,:,0].astype(bool)),right_off=event(~z['feet'][j,:,1].astype(bool)),
            peak_spin=float(abs(spin[j,:402-start]).max()),tilt401=float(tilt[j,401-start]),stable=int(ok[j,-150:].sum()),
            first_miss=int(lost[0])+401 if len(lost) else '',peak_rate=round(float(speed[j,-150:].max()),6),
            **{k:int((~v[j,-150:].astype(bool)).sum()) for k,v in tests.items()}))
        for i,k in enumerate(steps):
            trace.append(dict(tag=tag,arm=arm,k=k,age=age,spin=float(spin[j,i]),ms=i*20,
                speed=round(float(speed[j,i]),6),tilt=round(float(tilt[j,i]),6),
                left=int(z['feet'][j,i,0]),right=int(z['feet'][j,i,1]),head=int(z['head'][j,i]),
                left_bw=round(float(z['loads'][j,i,1]),7),right_bw=round(float(z['loads'][j,i,2]),7),
                ankle=float(z['q'][j,i,20]),yaw=float(z['q'][j,i,16]),good=int(ok[j,i])))
        for i,values in enumerate(z['sub'][j]):
            signals.append(dict(tag=tag,arm=arm,ms=(i+1)*4,angle=float(values[13]),velocity=float(values[14]),ctrl=float(values[15])))
    for a,b in [(0,1),(3,2)]:
        def gap(field,idx,n):return float(z[field][b,n,idx]-z[field][a,n,idx])
        pairs.append(dict(tag=tag,rep=meta['order'][a][-1],trigger=int(eligible),command=gap('received',13,0),
             next_command=gap('received',13,1),old_good=int(ok[a,-150:].sum()),new_good=int(ok[b,-150:].sum()),
             **{key+str(n*20):gap(group,col,n) for key,group,col in [('right','loads',2),('left','loads',1),('ankle','q',20),('yaw','q',16)] for n in [1,2,3,4,5]}))
assert len(summary)==16 and len(signals)==800 and len(pairs)==8
for name,rows in [('summary',summary),('motion',trace),('signals',signals),('pairs',pairs)]:emit(name+'.csv',rows)
print('Verified four snapshots, 16 holds,',len(trace),'states, 800 actuator records and eight paired comparisons')
