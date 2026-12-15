"""Verify restored boundaries and re-score the measured wait trials offline."""
import hashlib,sys,json,csv,io
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parents[2]
stage='rise-entry-ankle'
raw=base/'records/evaluations'/stage
out=base/'records/reports'/stage
cfg=json.loads((base/'configs/experiments/rise_entry_ankle.json').read_bytes())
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
        assert bool(before['offset'][length,h]==0)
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
            packet['sub']=end['sub']
            rows.append(packet)
        # Keep the focal trace and the ten initial closed-loop packets. Full controls remain local.
        z={key:np.stack([r[key][:,h] for r in rows]) for key in states+commands}
        for key in ['base_ankle','sub']:z[key]=np.stack([r[key] for r in rows])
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
assert set(meta['snapshots'])==set(cfg['tags']) and cfg['fraction']==.5
summary=[];trace=[];signals=[];pairs=[]
for tag,snap in meta['snapshots'].items():
    z=load(out/(tag+'.npz'),meta['traces'][tag])
    start=snap['clock'];first=snap['first'];loc=meta['worlds'].index(int(tag))
    assert snap['proof']['physical']['counters']==[start,5*start]
    assert 300<=start<385 and z['pre_q'].shape==(start-175,21)
    # Reconstruct the guard on the recorded measurements *before* sending commands.
    pre={key:z['pre_'+key] for key in states+commands}
    assert pre['first_ready'][-1]==first and not np.any(pre['offset']>=0)
    assert ready(pre)[first-175]
    minimum=float(pre['loads'][first-179:first-174,1:].min())
    delay=snap['original']
    assert delay==(4 if minimum>=.4 else 1) and start>=first+delay
    assert not ready(pre)[first+delay-175:].any()
    assert np.all(ready(z)[:,0])
    for key in states:
        for j in range(4):
            np.testing.assert_array_equal(z['initial_'+key][j],z['initial_'+key][0])
            np.testing.assert_array_equal(z[key][j,0],z['initial_'+key][j,loc])
    np.testing.assert_allclose(z['prev'][:,0],np.stack([pre['received'][-1]]*4),atol=2e-5,rtol=0)
    np.testing.assert_allclose(z['prev'][:,1:],z['received'],atol=2e-5,rtol=0)
    np.testing.assert_allclose(z['target'],z['received'],atol=2e-5,rtol=0)
    assert np.max(abs(z['received']-z['prev'][:,:-1]))<=.040002
    assert meta['names'][12:14]==['right_knee','right_ankle'] and z['sub'].shape==(4,25,6)
    np.testing.assert_array_equal(z['sub'][:,4::5,:2],z['q'][:,1:6,19:21])
    np.testing.assert_array_equal(z['sub'][:,4::5,2:4],z['v'][:,1:6,18:20])
    for field in ['policy','first_ready','delay']:
        for j in range(1,4):np.testing.assert_array_equal(z['initial_'+field][0],z['initial_'+field][j])
    delta=z['target'][0,0]-z['prev'][0,0]
    eligible=bool(abs(delta[12]-.04)<=2e-6 and abs(delta[13]+.04)<=2e-6)
    assert eligible==snap['eligible']
    tilt,speed,tests=checkmask(z)
    ok=np.logical_and.reduce(list(tests.values()))
    steps=np.arange(start,551)
    for j,arm in enumerate(meta['order']):
        info=meta['arms'][tag+'-'+arm]
        assert info['restore']['motion']==snap['motion'] and info['restore']['physical']==snap['proof']['physical']
        assert info['entry']==start and np.array_equal(z['offset'][j],np.arange(550-start))
        fire=eligible and arm.startswith('alternate')
        assert info['applied']==([start] if fire else [])
        expected=z['initial_target'][0].copy()
        if fire:expected[loc,13]=z['prev'][j,0,13]+delta[13]*.5
        np.testing.assert_allclose(z['initial_target'][j],expected,rtol=0,atol=2e-7)
        change=np.argwhere(z['initial_received'][j]!=z['initial_received'][0])
        assert change.tolist()==([[loc,13]] if fire else [])
        np.testing.assert_allclose(z['target'][j,1:,13],z['base_ankle'][j,1:],atol=1e-7,rtol=0)
        assert z['base_ankle'][j,0]==z['target'][0,0,13]
        lost=np.flatnonzero(~ok[j,-150:])
        summary.append(dict(tag=tag,arm=arm,wait=delay,trigger=int(fire),first=first,entry=start,
            delta_ankle=float(z['received'][j,0,13]-z['prev'][j,0,13]),stable=int(ok[j,-150:].sum()),
            first_miss=int(lost[0])+401 if len(lost) else '',peak_rate=round(float(speed[j,-150:].max()),6),
            **{k:int((~v[j,-150:].astype(bool)).sum()) for k,v in tests.items()}))
        for i,k in enumerate(steps):
            trace.append(dict(tag=tag,arm=arm,k=k,wait=delay,active=1,ms=i*20,
                speed=round(float(speed[j,i]),6),tilt=round(float(tilt[j,i]),6),
                left=int(z['feet'][j,i,0]),right=int(z['feet'][j,i,1]),head=int(z['head'][j,i]),
                left_bw=round(float(z['loads'][j,i,1]),7),right_bw=round(float(z['loads'][j,i,2]),7),
                knee=float(z['q'][j,i,19]),ankle=float(z['q'][j,i,20]),good=int(ok[j,i])))
        for i,values in enumerate(z['sub'][j]):
            signals.append(dict(tag=tag,arm=arm,ms=(i+1)*4,**dict(zip(['knee','ankle','knee_speed','ankle_speed','knee_ctrl','ankle_ctrl'],map(float,values)))))
    for a,b in [(0,1),(3,2)]:
        def gap(field,idx,n):return float(z[field][b,n,idx]-z[field][a,n,idx])
        pairs.append(dict(tag=tag,rep=meta['order'][a][-1],trigger=int(eligible),command=gap('received',13,0),
             next_command=gap('received',13,1),old_good=int(ok[a,-150:].sum()),new_good=int(ok[b,-150:].sum()),
             **{key+str(n*20):gap(group,col,n) for key,group,col in [('right','loads',2),('left','loads',1),('knee','q',19),('ankle','q',20)] for n in [1,2,3,4,5]}))
assert len(summary)==16 and len(signals)==400 and len(pairs)==8
for name,rows in [('summary',summary),('motion',trace),('signals',signals),('pairs',pairs)]:emit(name+'.csv',rows)
print('Verified four snapshots, 16 holds,',len(trace),'states, 400 actuator records and eight paired comparisons')
