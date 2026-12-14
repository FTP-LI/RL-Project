"""Check restores, exact one-action contrasts and world-axis angular rates."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from preview_rise_right_pitch_response import rate,room,support
out=Path(__file__).resolve().parents[2]/"records/reports/rise-turn-clock"
raw=out.parents[1]/'evaluations'/out.name
packet=out/'states.npz'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
states=['q','v','prev','loads','head','feet','obs']
controls=['target','received','proposed','policy','motor']
receipt=out/'receipt.json'
if '--export' in sys.argv:
    m=read(raw/'results.json')
    info={}
    def copy(src,h,name):
        assert sha(src)==h
        with np.load(src) as z:
            for k in states+controls:info[name+'_'+k]=z[k]
            info[name+'_k']=z['k']
    for a in m['starts']:copy(raw/f"prefix-{a['n']}.npz",a['sha256'],f"p{a['n']}")
    for r,b in m['scenes'].items():copy(raw/(r+'.npz'),b['sha256'],r)
    np.savez_compressed(packet,**info)
    m['packet_hash']=sha(packet)
    receipt.write_text(json.dumps(m,indent=2)+'\n',encoding='utf8',newline='\n')
m=read(receipt)
assert m['packet_hash']==sha(packet) and m['seed']==1257 and not m['hardware_io'] and not m['learning_updates']
ref=out.parent/'rise-pitch-fork'
original=read(ref/'receipt.json')
assert m['snapshot']==original['snapshot'] and m['worlds']==original['worlds']
assert sha(ref/'states.npz')==original['packet_hash']
assert [a['n'] for a in m['starts']]==[1,2,3,4]
assert m['elapsed_controls']==704==4*36+35*len(m['scenes']) and m['physics_steps']==5*m['elapsed_controls']
i=m['worlds'].index(297)
with np.load(packet) as z:data=dict(z)
with np.load(ref/'states.npz') as z:
    initial={name:z[name][2,0] for name in states+['target','received','proposed','policy']}
    limits=z['limits']
def get(r):return {a:data[r+'_'+a] for a in states+controls+['k']}
def validate(f,first,n):
    np.testing.assert_array_equal(f['k'],np.arange(first,first+n))
    for a in states+controls:assert np.isfinite(f[a]).all() and f[a].shape[1]==10
    np.testing.assert_allclose(f['target'],f['received'],rtol=0,atol=2e-5)
    np.testing.assert_allclose(f['prev'][1:],f['received'][:len(f['prev'])-1],rtol=0,atol=2e-5)
    assert abs(f['target']-f['prev'][:n]).max()<=.040002
    assert ((f['target']>=limits[:,0]-2e-6)&(f['target']<=limits[:,1]+2e-6)).all()
def row(f,t):
    a,b,c,d=f['q'][t,i,3:7].astype(float)
    norm=a*a+b*b+c*c+d*d
    assert abs(norm-1)<3e-6
    up=np.array([2*(b*d-a*c),2*(c*d+a*b),a*a-b*b-c*c+d*d])/norm
    vel=f['v'][t,i,3:6].astype(float)
    return dict(yaw=float(up@vel),speed=float(np.linalg.norm(vel)),horizontal=float(np.linalg.norm(np.cross(up,vel))),
        angle=float(f['q'][t,i,18]),hip_rate=float(f['v'][t,i,17]),head=int(f['head'][t,i]),
        left_bw=f['loads'][t,i,1],right_bw=f['loads'][t,i,2],head_bw=f['loads'][t,i,0],
        tilt=float(np.degrees(np.arccos(np.clip(up[2],-1,1)))))

import csv
def emit(name,rows):
    path=out/(name+'.csv')
    if '--write' in sys.argv:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator=chr(10))
            w.writeheader();w.writerows(rows)
    with path.open() as f:
        for x,y in zip(rows,csv.DictReader(f),strict=True):
            assert x.keys()==y.keys()
            for k,a in x.items():
                if a is None:assert not y[k]
                elif isinstance(a,str):assert a==y[k]
                else:assert abs(a-float(y[k]))<1e-6
assert len(m['triggers'])==4 and len(m['scenes'])==16
summary=[];trace=[];compare=[]
for n,event in enumerate(m['triggers'],1):
    tag=f'p{n}'
    assert event['tag']==tag and event['k']==385 and event['proof']['physical']['counters']==[385,1925]
    prefix=get(tag);validate(prefix,349,36)
    for field in initial:np.testing.assert_array_equal(prefix[field][0],initial[field])
    assert np.argwhere(prefix['target']!=prefix['proposed']).tolist()==[[0,i,2]]
    a=get(tag+'-a')
    np.testing.assert_allclose(a['prev'][0],prefix['received'][-1],atol=2e-5,rtol=0)
    results={}
    for arm in ['a','b','standard','advance']:
        name=tag+'-'+arm;z=get(name);validate(z,385,35)
        record=m['scenes'][name]
        assert record['proof']==event['proof'] and record['motion']==event['motion']
        for field in states+['proposed','policy']:
            np.testing.assert_array_equal(a[field][0],z[field][0])
        level={'standard':-.6,'advance':.3}.get(arm)
        armed=False;crossed=None;fired=None
        for j in range(35):
            est=rate(z['obs'][j,i]);armed|=est>1
            if level is None or not armed or est>=level or not support(z['head'][j,i],z['loads'][j,i]):continue
            crossed=385+j
            if room(float(z['prev'][j,i,11]),float(z['proposed'][j,i,11]),limits[11])[0]>=.02:fired=crossed
            break
        assert record['fired']==fired and record['crossed']==crossed
        expected=np.zeros_like(z['target'])
        if fired is not None:expected[fired-385,i,11]=-.02
        np.testing.assert_allclose(z['target']-z['proposed'],expected,atol=2e-6,rtol=0)
        q=z['q'];v=z['v']
        tilt=np.degrees(np.arccos(np.clip(1-2*np.square(q[...,4:6].astype(float)).sum(-1),-1.,1.)))
        speed=np.linalg.norm(v[...,3:6],axis=-1)
        lo,hi=limits.T;tol=np.deg2rad(2.)
        tests=dict(tilt=tilt<=15,speed=speed<=1,height=abs(q[...,2]-.139158)<=.02,left=z['feet'][...,0],
           right=z['feet'][...,1],joint=((q[...,7:]>=lo-tol)&(q[...,7:]<=hi+tol)).all(-1))
        ok=np.logical_and.reduce(list(tests.values()))
        assert ok.shape==(36,10)
        for j,k in enumerate(range(385,421)):
            t=row(z,j)
            trace.append(dict(scene=name,k=k,estimated=rate(z['obs'][j,i]),proposed=z['proposed'][j,i,11] if k<420 else None,
                  target=z['received'][j,i,11] if k<420 else None,trigger=int(k==fired),ok=int(ok[j,i]),**t))
        window=ok[16:,i];lost=np.flatnonzero(~window)
        rec=dict(scene=name,crossed=crossed,fired=fired,good=int(window.sum()),first_miss=int(401+lost[0]) if len(lost) else None,
            peak=float(speed[16:,i].max()),peak_k=int(401+speed[16:,i].argmax()),
            **{k+'_miss':int((~x[16:,i].astype(bool)).sum()) for k,x in tests.items()})
        summary.append(rec);results[arm]=rec
    A,B,S,C=[results[k] for k in ['a','b','standard','advance']]
    compare.append(dict(tag=tag,control_a=A['good'],control_b=B['good'],standard=S['good'],advance=C['good'],
        standard_step=S['fired'],advance_step=C['fired'],control_peak_spread=abs(A['peak']-B['peak']),
        peak_delta=C['peak']-S['peak'],qualifies=int(C['fired'] is not None and C['good']==20 and C['peak']<=S['peak'])))
emit('motion',trace);emit('summary',summary);emit('comparison',compare)
print('Verified 4 restores,',len(trace),'timestamped readings and',sum(v['qualifies'] for v in compare),'of 4 qualifying windows')
