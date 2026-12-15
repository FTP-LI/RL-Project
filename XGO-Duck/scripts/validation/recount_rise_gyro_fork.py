"""Rebuild the pre-action match and rise window from recorded state, with no simulator."""
from pathlib import Path
import io,json,csv,hashlib,sys
import numpy as np
from filter_rise_prediction_axes import correct
from filter_rise_gyro_fork import selective

base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-gyro-fork'
raw=base/'records/evaluations'/out.name
stage=base/'configs/experiments/rise_gyro_fork.json'
packet=out/'states.npz'
proof=out/'receipt.json'
roles=['original-a','original-b','half','selective']
prior=out.parent/'rise-pitch-fork'
first=json.loads((prior/'receipt.json').read_bytes())
def check(path,h):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==h,path
    return path
def read(f):return json.loads(f.read_bytes())
def emit(name,rows):
    buf=io.StringIO()
    wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
    if '--write' in sys.argv:(out/name).write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert (out/name).read_text(encoding='utf8')==buf.getvalue()
if '--export' in sys.argv:
    meta=read(raw/'results.json')
    cfg=read(stage)
    plan=read(check(base/cfg['source_plan'],cfg['sources'][cfg['source_plan']]))
    assert len(meta['arms'])==4 and meta['elapsed_controls']==cfg['max_controls']==792 and cfg['order']==roles
    assert meta['snapshot']==first['snapshot']
    t0=meta['snapshot']['clock']
    data={}
    states=['q','v','prev','feet','head','loads','obs']
    controls=['target','received','policy','offset','motor','ages','sensed','used','ready']
    with np.load(check(raw/'prefix.npz',meta['fork']['prefix_sha256'])) as z:
        front=dict(z)
    np.testing.assert_array_equal(front['k'],np.arange(349,353))
    for role in roles:
        with np.load(check(raw/(role+'.npz'),meta['arms'][role]['sha256'])) as z, np.load(check(raw/(role+'-550.npz'),meta['restores'][role]['tail'])) as tail:
            assert np.array_equal(z['k'],np.arange(353,550))
            for key in states+controls:
                a=np.concatenate((z[key],tail[key][None])) if key in states else z[key]
                data.setdefault(key,[]).append(np.concatenate((front[key],a)))
    idx=meta['worlds'].index(297)
    with np.load(check(prior/'states.npz',first['packet_hash'])) as z:
        np.savez_compressed(packet,**{key:np.stack(val) for key,val in data.items()},
            prefix=z['prefix'],entry_target=z['entry_target'],limits=z['limits'])
    meta['selective_sha256']=cfg['sources']['scripts/validation/filter_rise_gyro_fork.py']
    meta['filter_sha256']=cfg['sources']['scripts/validation/filter_rise_prediction_axes.py']
    meta['packet_hash']=hashlib.sha256(packet.read_bytes()).hexdigest()
    proof.write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8',newline='\n')
meta=read(proof)
with np.load(check(packet,meta['packet_hash'])) as z:data=dict(z)
assert not meta['hardware_io'] and not meta['learning_updates'] and meta['seed']==1257
assert meta['simulated']==896 and meta['other_playback']==886 and len(meta['worlds'])==10
i=meta['worlds'].index(297)
snap=meta['snapshot'];start=snap['clock']
assert snap['proof']['physical']['counters']==[start,start*5]
assert len({v['motion'] for v in meta['restores'].values()})==1
for r in roles:
    assert meta['restores'][r]['physical']==meta['fork']['proof']['physical']
    assert meta['arms'][r]['first']==353 and meta['arms'][r]['last']==549
for key in ('q','v','obs','prev','loads','head','feet','policy','offset'):
    with np.load(check(prior/'states.npz',first['packet_hash'])) as previous:
        for a in range(4):np.testing.assert_array_equal(previous[key][0,0],data[key][a,0])
assert np.all(np.isfinite(data['v'])) and np.all(np.isfinite(data['q']))
assert meta['order']==roles and snap==first['snapshot']
for x in ('target','received'):
    with np.load(prior/'states.npz') as previous:
        for j,r in enumerate(roles):
            np.testing.assert_array_equal(data[x][j,0],previous[x][0,0])
assert meta['fork']['proof']['physical']['counters']==[353,1765]
assert len({v['window'] for v in meta['restores'].values()})==1
assert not data['used'][:,:4].any()
for key in ('q','v','prev','obs','ages','loads','head','feet','offset'):
    for j in range(1,4):np.testing.assert_array_equal(data[key][0,:5],data[key][j,:5])
for key in ('target','sensed','policy','received'):
    np.testing.assert_array_equal(data[key][0,4],data[key][1,4])
ix=meta['worlds'].index(677)
for j in [2,3]:
    assert data['used'][j,4,ix] and max(abs(data['received'][j,4,ix]-data['received'][0,4,ix]))>2e-5
np.testing.assert_array_equal(data['received'][2,4,ix],data['received'][3,4,ix])
np.testing.assert_allclose(data['received'],data['target'],rtol=0,atol=2e-5)
np.testing.assert_allclose(data['prev'][:,1:],data['received'],rtol=0,atol=2e-5)
assert np.max(np.abs(data['target']-data['prev'][:,:-1]))<=.040002
# All ten closed-loop rise paths completed the window without reset or termination.
# k550 is the final sensor packet; no command was sent there.
q=data['q'];v=data['v']
tilt=np.degrees(np.arccos(np.clip(1-2*np.square(q[...,4:6].astype(float)).sum(-1),-1.,1.)))
speed=np.linalg.norm(v[...,3:6],axis=-1)
lo,hi=data['limits'].T
tol=np.deg2rad(2.)
joint=((q[...,7:]>=lo-tol)&(q[...,7:]<=hi+tol)).all(-1)
tests=dict(tilt=tilt<=15,speed=speed<=1,height=abs(q[...,2]-.139158)<=.02,
           left=data['feet'][...,0],right=data['feet'][...,1],joint=joint)
ok=np.logical_and.reduce(list(tests.values()))
steps=np.arange(start,551)
assert ok.shape==(4,len(steps),10)
summary=[];trace=[]
for j,role in enumerate(roles):
    for h,w in enumerate(meta['worlds']):
        good=ok[j,-150:,h]
        lost=np.flatnonzero(~good)
        summary.append(dict(role=role,world=w,stable=int(good.sum()),first_miss=int(lost[0]+401) if len(lost) else '',
            speed_peak=float(speed[j,-150:,h].max()),**{key:int((~val[j,-150:,h]).sum()) for key,val in tests.items()}))

        eligible=[];applied=[]
        for t,k in enumerate(steps):
            if k<550:
                obs=data['obs'][j,t,h]
                alt,ready=obs,False
                if t>=2 and data['offset'][j,t,h]>=3:
                    alt,ready=(selective if role=='selective' and t>=4 else correct)(data['obs'][j,t-2:t+1,h],data['ages'][j,t-2:t+1,h])
                use=role in ('half','selective') and t>=4 and ready
                assert ready==data['ready'][j,t,h] and use==data['used'][j,t,h]
                np.testing.assert_array_equal(data['sensed'][j,t,h],alt if use else obs)
                if ready:eligible.append(k)
                if use:applied.append(k)
            if w in (465,677,346,352,297,439):
                trace.append(dict(role=role,world=w,k=k,tilt=tilt[j,t,h],speed=speed[j,t,h],stable=int(ok[j,t,h]),
                    left_bw=data['loads'][j,t,h,1],right_bw=data['loads'][j,t,h,2],head_bw=data['loads'][j,t,h,0],
                    applied=int(k<550 and use),eligible=int(k<550 and ready)))
        summary[-1].update(eligible=len(eligible),applied=len(applied),first=applied[0] if applied else '',last=applied[-1] if applied else '')
assert hashlib.sha256((base/'scripts/validation/filter_rise_prediction_axes.py').read_bytes().replace(b'\r\n',b'\n')).hexdigest()==meta['filter_sha256']
emit('summary.csv',summary);emit('motion.csv',trace)
# Diagnostic paths only. Read rise-roster-audit/coverage.csv for the formal roster.
print("Local observation group only. This is not the fixed rise acceptance test.")
tracked=[167,223,297,346,352,439,465,677]
assert hashlib.sha256((base/'scripts/validation/filter_rise_gyro_fork.py').read_bytes().replace(b'\r\n',b'\n')).hexdigest()==meta['selective_sha256']
comparison=[]
for w in tracked:
    a,b,c1,c2=[r for r in summary if r['world']==w]
    for c in [c1,c2]:
        gain=c['applied']>0 and c['stable']==150 and max(a['stable'],b['stable'])<150
        loss=c['stable']<150 and max(a['stable'],b['stable'])==150
        comparison.append(dict(world=w,candidate=c['role'],original_a=a['stable'],original_b=b['stable'],stable=c['stable'],
            applied=c['applied'],first=c['first'],last=c['last'],gain=int(gain),loss=int(loss)))
emit('comparison.csv',comparison)
first=[]
for h,w in enumerate(meta['worlds']):
    if w not in tracked:continue
    for j in [2,3]:
        delta=data['received'][j,4,h]-data['received'][0,4,h]
        first.append(dict(world=w,role=roles[j],k=353,applied=int(data['used'][j,4,h]),
                      max_delta=float(max(abs(delta))),left_knee=float(delta[3]),changed=int((abs(delta)>2e-5).sum())))
emit('first.csv',first)
print('Verified 4 exact control 353 restores, 792 controls, 40 windows. Gains',
      [(r['world'],r['candidate']) for r in comparison if r['gain']])
