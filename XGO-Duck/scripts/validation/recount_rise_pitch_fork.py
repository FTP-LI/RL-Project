"""Rebuild the pre-action match and rise window from recorded state, with no simulator."""
from pathlib import Path
import io,json,csv,hashlib,sys
import numpy as np

base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-pitch-fork'
raw=base/'records/evaluations'/out.name
stage=base/'configs/experiments/rise_pitch_fork.json'
packet=out/'states.npz'
proof=out/'receipt.json'
roles=['original-a','original-b','pitch']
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
    assert len(meta['arms'])==3 and meta['elapsed_controls']<=cfg['max_controls']
    assert meta['snapshot']==read(raw/'snapshot.json')
    t0=meta['snapshot']['clock']
    assert t0<401 and meta['starts'][-1]['trigger']==t0 and len(meta['starts'])<=cfg['prefixes']
    assert all(x['trigger'] is None for x in meta['starts'][:-1])
    for x in meta['starts']:check(raw/f"prefix-{x['attempt']}.npz",x['trace'])
    data={}
    states=['q','v','prev','feet','head','loads','obs']
    controls=['target','proposed','received','policy','offset','motor']
    for role in roles:
        with np.load(check(raw/(role+'.npz'),meta['arms'][role]['sha256'])) as z, np.load(check(raw/(role+'-550.npz'),meta['restores'][role]['tail'])) as tail:
            assert np.array_equal(z['k'],np.arange(t0,550))
            for key in states+controls:
                a=np.concatenate((z[key],tail[key][None])) if key in states else z[key]
                data.setdefault(key,[]).append(a)
    idx=meta['worlds'].index(297)
    with np.load(raw/f"prefix-{len(meta['starts'])}.npz") as z:
        assert np.array_equal(z['k'][-2:],[t0-2,t0-1])
        assert z['offset'][-2:,idx].tolist()==[0,1]
        np.savez_compressed(packet,**{key:np.stack(val) for key,val in data.items()},
            prefix=z['received'][-2:],entry_target=z['target'][-2:],limits=plan['environment']['joint_limits'])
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
    assert meta['restores'][r]['physical']==snap['proof']['physical']
    assert meta['arms'][r]['first']==start and meta['arms'][r]['last']==549
for key in ('q','v','obs','prev','loads','head','feet','policy','proposed','offset'):
    for a in [1,2]:np.testing.assert_array_equal(data[key][0,0],data[key][a,0])
assert np.all(np.isfinite(data['v'])) and np.all(np.isfinite(data['q']))
for x in ('target','received'):
    assert np.argwhere(data[x][0,0]!=data[x][2,0]).tolist()==[[i,2]]
    np.testing.assert_array_equal(data[x][0,0],data[x][1,0])
np.testing.assert_allclose(data['received'],data['target'],rtol=0,atol=2e-5)
np.testing.assert_allclose(data['prev'][:,1:],data['received'],rtol=0,atol=2e-5)
assert np.max(np.abs(data['target']-data['prev'][:,:-1]))<=.040002
assert np.argwhere(data['target']!=data['proposed']).tolist()==[[2,0,i,2]]
t0=float(data['entry_target'][0,i,2]);t1=float(data['prev'][0,0,i,2])
np.testing.assert_allclose(data['prefix'][1],data['prev'][0,0],atol=2e-5,rtol=0)
assert t1<t0 and data['proposed'][0,0,i,2]>t1+2e-5
assert abs(data['target'][2,0,i,2]-np.clip(t1+max(t1-t0,-.04),*data['limits'][2]))<2e-6
assert np.all(data['offset'][:,0,i]==2)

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
assert ok.shape==(3,len(steps),10)
summary=[];trace=[]
for j,role in enumerate(roles):
    for h,w in enumerate(meta['worlds']):
        good=ok[j,-150:,h]
        lost=np.flatnonzero(~good)
        summary.append(dict(role=role,world=w,stable=int(good.sum()),first_miss=int(lost[0]+401) if len(lost) else '',
            speed_peak=float(speed[j,-150:,h].max()),**{key:int((~val[j,-150:,h]).sum()) for key,val in tests.items()}))
    for t,k in enumerate(steps):
        trace.append(dict(role=role,k=k,elapsed_ms=20*t,previous=data['prev'][j,t,i,2],nominal=data['proposed'][j,t,i,2] if k<550 else '',
            received=data['received'][j,t,i,2] if k<550 else '',angle=q[j,t,i,9],rate=v[j,t,i,8],speed=speed[j,t,i],tilt=tilt[j,t,i],
            height=q[j,t,i,2],head=int(data['head'][j,t,i]),left=int(data['feet'][j,t,i,0]),right=int(data['feet'][j,t,i,1]),
            head_bw=data['loads'][j,t,i,0],left_bw=data['loads'][j,t,i,1],right_bw=data['loads'][j,t,i,2],stable=int(ok[j,t,i])))
emit('summary.csv',summary);emit('motion.csv',trace)
# Use maxima over coordinates for vector fields. Keep both controls as comparators.
delta=[]
for left,right in ((0,1),(0,2),(1,2)):
    for label,x,threshold in [('angle_rad',q[:,:,i,9],.001),('rate_rad_s',v[:,:,i,8],.01),
            ('command_rad',data['received'][:,:,i,2],2e-5),('body_rad_s',speed[:,:,i],.01),
            ('loads_bw',data['loads'][:,:,i],.01),('head',data['head'][:,:,i],0),
            ('feet',data['feet'][:,:,i],0),('rotation_rad_s',v[:,:,i,3:6],.01),
            ('motors',data['motor'][:,:,i],0),('policy',data['policy'][:,:,i],0)]:
        diff=np.abs(x[left].astype(float)-x[right].astype(float)).reshape(x.shape[1],-1).max(-1)
        def first(limit):
            ids=np.flatnonzero(diff>limit)
            return int(steps[ids[0]]) if len(ids) else ''
        delta.append(dict(a=roles[left],b=roles[right],field=label,first=first(0),threshold=threshold,exceeds=first(threshold),
            max_100ms=diff[:6].max(),peak=diff.max(),peak_step=steps[diff.argmax()] if diff.max() else ''))
emit('differences.csv',delta)
print('Verified k',start,'pre-action match, one target change and 30 local score windows. 297 stable counts',ok[:,-150:,i].sum(1).tolist())
