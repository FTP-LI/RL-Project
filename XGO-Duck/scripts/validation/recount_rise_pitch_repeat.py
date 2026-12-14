"""Rebuild the pre-action match and rise window from recorded state, with no simulator."""
from pathlib import Path
import io,json,csv,hashlib,sys
import numpy as np

base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-pitch-repeat'
raw=base/'records/evaluations'/out.name
stage=base/'configs/experiments/rise_pitch_repeat.json'
packet=out/'states.npz'
proof=out/'receipt.json'
roles=['original-1','pitch-1','pitch-2','original-2','pitch-3','original-3','original-4','pitch-4']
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
    assert len(meta['arms'])==8 and meta['elapsed_controls']==cfg['max_controls']==1608 and cfg['order']==roles
    assert meta['snapshot']==first['snapshot']
    t0=meta['snapshot']['clock']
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
    with np.load(check(prior/'states.npz',first['packet_hash'])) as z:
        np.savez_compressed(packet,**{key:np.stack(val) for key,val in data.items()},
            prefix=z['prefix'],entry_target=z['entry_target'],limits=z['limits'])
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
    with np.load(check(prior/'states.npz',first['packet_hash'])) as previous:
        for a in range(8):np.testing.assert_array_equal(previous[key][0,0],data[key][a,0])
assert np.all(np.isfinite(data['v'])) and np.all(np.isfinite(data['q']))
assert meta['order']==roles and snap==first['snapshot']
for x in ('target','received'):
    with np.load(prior/'states.npz') as previous:
        for j,r in enumerate(roles):
            np.testing.assert_array_equal(data[x][j,0],previous[x][2 if r.startswith('pitch') else 0,0])
np.testing.assert_allclose(data['received'],data['target'],rtol=0,atol=2e-5)
np.testing.assert_allclose(data['prev'][:,1:],data['received'],rtol=0,atol=2e-5)
assert np.max(np.abs(data['target']-data['prev'][:,:-1]))<=.040002
assert np.argwhere(data['target']!=data['proposed']).tolist()==[[j,0,i,2] for j in [1,2,4,7]]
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
assert ok.shape==(8,len(steps),10)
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
pairs=[]
for pair in range(1,5):
    l=roles.index('original-'+str(pair));r=roles.index('pitch-'+str(pair))
    def count(n):return int(ok[n,-150:,i].sum())
    def streak(n):
        fail=np.flatnonzero(~ok[n,-150:,i])
        return 150 if len(fail)==0 else 149-int(fail[-1])
    pairs.append(dict(pair=pair,first=roles[min(l,r)],control=count(l),pitch=count(r),gain=count(r)-count(l),
        control_end=streak(l),pitch_end=streak(r),angle_delta_20=q[r,1,i,9]-q[l,1,i,9],
        angle_delta_100=q[r,5,i,9]-q[l,5,i,9],speed_delta_100=speed[r,5,i]-speed[l,5,i]))
emit('pairs.csv',pairs)
print('Verified',len(roles),'fork restores and 80 local score windows. 297 paired differences',[v['gain'] for v in pairs])
