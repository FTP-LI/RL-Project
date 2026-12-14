"""Audit the 4 ms replay against its original trigger states. Requires NumPy only."""
from pathlib import Path
import hashlib,json,csv,sys
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-right-pitch-drive'
ref=out.parent/'rise-right-pitch-response'
def load(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def table(f):
    with f.open(encoding='utf8') as h:return list(csv.DictReader(h))
def emit(name,rows):
    path=out/(name+'.csv')
    if '--write' in sys.argv:
        with path.open('w',newline='',encoding='utf8') as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    for r,s in zip(rows,table(path),strict=True):
        assert r.keys()==s.keys()
        for k,x in r.items():
            if isinstance(x,str):assert x==s[k]
            else:assert abs(x-float(s[k]))<1e-7
m=load(out/'receipt.json');r=load(ref/'receipt.json')
cfg=load(base/'configs/experiments/rise_right_pitch_drive.json')
assert sha(ref/'receipt.json')==cfg['sources']['records/reports/rise-right-pitch-response/receipt.json']
assert m['packet_hash']==sha(out/'solver.npz') and r['packet_hash']==sha(ref/'states.npz')
for key in ['triggers','worlds','snapshot','seed','hardware_io','learning_updates']:assert m[key]==r[key]
assert m['elapsed_controls']==240 and m['physics_steps']==1200 and not m['hardware_io'] and not m['learning_updates']
with np.load(out/'solver.npz') as src:z=dict(src)
keys=list(z['keys']);ix=m['worlds'].index(297)
assert keys==sorted(m['scenes'])==sorted(r['scenes']) and len(keys)==24
with np.load(ref/'states.npz') as src:
    for i,key in enumerate(keys):
        tag,arm=key.rsplit('-',1)
        ev=next(x for x in m['triggers'] if x['tag']==tag)
        for t in ['motion','proof']:assert m['scenes'][key][t]==ev[t]
        np.testing.assert_array_equal(z['ctl_k'][i],np.arange(ev['k'],ev['k']+10))
        # motor is sampled AFTER five physics steps. Compare these outputs separately.
        assert np.isfinite(z['ctl_motor'][i]).all()
        for t in ['q','v','head','feet','loads','prev','obs','target','received','proposed','policy']:
            np.testing.assert_array_equal(z['ctl_'+t][i,0],src[key+'_'+t][0])
        diff=np.zeros_like(z['ctl_target'][i])
        if arm=='minus':diff[0,ix,11]=-.02
        np.testing.assert_allclose(z['ctl_target'][i]-z['ctl_proposed'][i],diff,atol=1e-6)
for key in ('q','v'):
    np.testing.assert_array_equal(z[key][:,::5],z['ctl_'+key][:,:,ix])
np.testing.assert_allclose(z['ctl_received'],z['ctl_target'],rtol=0,atol=2e-5)
np.testing.assert_allclose(z['ctl_prev'][:,1:],z['ctl_received'],rtol=0,atol=2e-5)
assert abs(z['ctl_target']-z['ctl_prev'][:,:-1]).max()<=.040002
np.testing.assert_allclose(z['dt'],.004,atol=1e-10)
np.testing.assert_allclose(z['center'][:,:-1],z['com'],atol=5e-6,rtol=0)
np.testing.assert_allclose((z['Az']*z['v']).sum(-1),z['Hz'],atol=1e-10)
f=z['contacts'].astype(float)
assert np.isfinite(f).all()
np.testing.assert_array_equal((f[...,6]>0).sum(-1),z['count'])
assert set(f[...,0].ravel())=={0,2,3} and not (f[...,4:][f[...,0]==0]).any()
rel=f[...,1:4]-z['center'][:,:-1,None,:]
mom=np.cross(rel,f[...,4:7])[...,2]+f[...,9]
H=z['Hz']*1000
T=[]
for group in [2,3]:
    active=f[...,0]==group
    np.testing.assert_allclose((f[...,6]*active).sum(-1),z['normal'][...,group],atol=2e-6)
    T.append((mom*active).sum(-1))
T=np.stack(T,axis=-1)
J=np.pad(np.cumsum(T*4,axis=1),((0,0),(1,0),(0,0)))
a,b,c,d=np.moveaxis(z['q'][...,3:7].astype(float),-1,0)
up=np.stack([2*(b*d-a*c),2*(c*d+a*b),a*a-b*b-c*c+d*d],axis=-1)/(a*a+b*b+c*c+d*d)[...,None]
omega=(up*z['v'][...,3:6]).sum(-1)
prior=out.parent/'rise-right-pitch-impulse'
for name in ['comparison.csv','solver.npz','geometry.npz','receipt.json']:
    assert sha(prior/name)==cfg['sources']['records/reports/rise-right-pitch-impulse/'+name]
with np.load(prior/'geometry.npz') as geo:verts=geo['vertices']
with np.load(prior/'solver.npz') as other:
    np.testing.assert_array_equal(other['keys'],z['keys'])
    for key in ['q','v','ctl_obs','ctl_prev','ctl_received','ctl_loads','ctl_head']:
        np.testing.assert_array_equal(z[key][:,0],other[key][:,0])
layout=m['layout']
h=layout['names'].index('right_hip_pitch')
assert h==11 and sorted(layout['motors'])==list(range(14))
assert not any(not np.isfinite(z[key]).all() for key in z if key!='keys')
np.testing.assert_allclose(z['source'],z['ctl_received'][:,:,ix].repeat(5,axis=1),atol=1e-7,rtol=0)
np.testing.assert_allclose(z['delayed'][:,1:],z['source'][:,:-1],atol=1e-7,rtol=0)
np.testing.assert_allclose(z['delayed'][:,0],z['ctl_prev'][:,0,ix],atol=2e-5,rtol=0)
limit=layout['step_limit'];prev=z['filtered'][:,:-1]
np.testing.assert_allclose(z['filtered'][:,1:],np.clip(z['delayed'][:,1:],prev-limit,prev+limit),atol=2e-6,rtol=0)
np.testing.assert_allclose(z['ctrl'][:,4::5],z['ctl_motor'][:,:,ix][:,:,layout['motors']],atol=1e-6,rtol=0)
np.testing.assert_allclose(z['force'],z['torque'],atol=1e-6,rtol=0)
np.testing.assert_allclose(z['ctrl'],z['force'],atol=1e-6,rtol=0)
# Positive values mean the far vertex is higher than the near one.
gap=(z['foot_R'][:,:,2]@(verts[215]-verts[219]))*1000
speed=np.linalg.norm(z['v'][:,:,3:6].astype(float),axis=-1)
data={name:z[name][:,:,h].astype(float) for name in ['source','delayed','filtered','ctrl','torque','constraint']}
data.update(vin=z['vin'].reshape(24,50).astype(float),rate=z['v'][:,1:,17].astype(float),
    q=z['q'][:,1:,18].astype(float),height_mm=gap[:,1:],left_N=z['normal'][:,:,2].astype(float),
    right_N=z['normal'][:,:,3].astype(float),yaw=omega[:,1:],speed=speed[:,1:])
reference={(r['tag'],int(r['ms'])):r for r in table(prior/'comparison.csv')}
rows=[];events=[];paired=[];checks=[]
for ev in m['triggers']:
    tag=ev['tag'];ia,ib,ic=[keys.index(tag+'-'+arm) for arm in ('a','b','minus')]
    def dx(x):return x[ic]-(x[ia]+x[ib])/2
    def noise(x):return abs(x[ia]-x[ib])
    for i in [ia,ib,ic]:
        for j in range(50):
            rows.append(dict(scene=keys[i],k=ev['k']+j//5,start_ms=j*4,end_ms=j*4+4,
                        **{name:x[i,j] for name,x in data.items()}))
    for j in range(50):
        paired.append(dict(tag=tag,start_ms=j*4,end_ms=j*4+4,**{name:dx(x)[j] for name,x in data.items()},
                          **{name+'_spread':noise(x)[j] for name,x in data.items()}))
    def onset(name,eps):
        x=data[name]
        at=np.flatnonzero(abs(dx(x))>noise(x)+eps)
        return int(at[0])*4+(4 if name in ['q','rate','height_mm'] else 0) if len(at) else ''
    y=data['source']
    hold=np.flatnonzero(abs(dx(y)[::5]+.02)>2e-5)
    times=dict(tag=tag,k=ev['k'],target_ms=onset('source',2e-5),delayed_ms=onset('delayed',2e-5),torque_ms=onset('torque',1e-5),
        velocity_ms=onset('rate',1e-4),angle_ms=onset('q',1e-5),height_ms=onset('height_mm',.001),
        retained_steps=int(hold[0]) if len(hold) else 10,torque_impulse_mNms=4*dx(data['torque'])[:15].sum(),
        constraint_impulse_mNms=4*dx(data['constraint'])[:15].sum(),angle60=dx(data['q'])[14],height60=dx(gap)[15],
        height60_spread=noise(gap)[15])
    for j in [5,15,25,50]:
        ms=j*4
        x=abs(omega[:,j]);trial=x[ic];a0=x[ia];b0=x[ib]
        grade='slower' if min(a0,b0)-trial>noise(x) else 'faster' if trial-max(a0,b0)>noise(x) else 'overlap'
        old=reference[tag,ms]
        checks.append(dict(tag=tag,ms=ms,a=a0,b=b0,trial=trial,delta=dx(x),spread=noise(x),result=grade,
             original=old['original_class'],previous=old['result'],total_delta=dx(speed[:,j])))
        if ms in [60,200]:times['yaw_abs'+str(ms)]=dx(x);times['result'+str(ms)]=grade
    events.append(times)
emit('steps',rows);emit('paired',paired);emit('response',events);emit('repeat',checks)
print('Verified',len(rows),'solver actions,',len(paired),'paired steps,',len(checks),'clock comparisons.')
