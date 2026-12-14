"""Separate orientation latency, encoder latency, and angle quantization on saved states."""
import sys,csv,json,hashlib
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/stand-contact-timing'
cfg=json.loads((base/'configs/experiments/stand_contact_timing.json').read_bytes())
for f,h in cfg['files'].items():
    raw=(base/f).read_bytes()
    assert hashlib.sha256(raw if f.endswith('.npz') else raw.replace(b'\r\n',b'\n')).hexdigest()==h
source=out.parent/cfg['source']
def read(f):
    with f.open() as h:return list(csv.DictReader(h))
timeline=read(source/'timeline.csv')
with np.load(source/'mesh.npz') as z:xyz=z['vertices'];poses=z['projections']
with np.load(out.parent/'rise-turn-at-428/turn.npz') as z:q=z['q']
scale=json.loads((base/'configs/experiments/stand_servo_resolution.json').read_bytes())['M_N']
assert scale==4095
step=2*np.pi/scale
entry={(r['role'],int(r['world'])):int(r['entry']) for r in read(out.parent/'rise-head-free-streak/handoff.csv') if r['entry']}
time=np.arange(5,440,5)
assert len(time)==87
modes=cfg['modes']
project='--compensate' in sys.argv
if project:
    ext=json.loads((base/'records/experiments/stand-contact-timing/projection.json').read_bytes())
    assert hashlib.sha256((out/'comparison.csv').read_bytes().replace(b'\r\n',b'\n')).hexdigest()==ext['prior_results']
    modes=['ideal']+['imu_lag'+str(t) for t in ext['lag_ms']]+['imu_predict'+str(t) for t in ext['lag_ms']]
    with np.load(out.parent/'rise-turn-at-428/turn.npz') as z:velocity=z['v']
    def predict(lag):
        # MuJoCo free-joint angular velocity is in the trunk frame. Use the
        # stale sample only. No access to intermediate velocities or new orientation.
        old=q[:,:,time-lag,3:7].astype(float)
        old/=np.linalg.norm(old,axis=-1,keepdims=True)
        dtheta=velocity[:,:,time-lag,3:6].astype(float)*(.004*lag)
        half=np.linalg.norm(dtheta,axis=-1,keepdims=True)/2
        a,b=old[...,:1],old[...,1:]
        c,d=np.cos(half),.5*np.sinc(half/np.pi)*dtheta
        return np.concatenate((a*c-(b*d).sum(-1,keepdims=True),a*d+b*c+np.cross(b,d)),axis=-1)
dest=out/('prediction.npz' if project else 'projection.npz')
def state(mode):
    values=q[:,:,time,:].copy().astype(float)
    if mode=='nearest_count':values[...,7:]=np.rint(values[...,7:]/step)*step
    if 'predict' in mode:values[...,3:7]=predict(int(mode.split('predict')[-1])//4)
    if '_lag' in mode:
        lag=int(mode.split('_lag')[-1])//4
        chan=slice(3,7) if mode.startswith('imu') else slice(7,None)
        values[...,chan]=q[:,:,time-lag,chan]
    return values.reshape(-1,21)
if '--geometry' in sys.argv:
    import mujoco as mj
    file=base/'records/evaluations/rise-head-free-streak/selected-first/pivot-journal/native-planner.mjb'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==cfg['model_sha256']
    model=mj.MjModel.from_binary_path(str(file));d=mj.MjData(model)
    g=model.geom('robot/head_collision').id
    mats=[]
    for mode in modes:
        states=state(mode)
        if 'predict' in mode:
            lag=int(mode.split('predict')[-1])//4
            for value,previous,v in zip(states,q[:,:,time-lag].reshape(-1,21),velocity[:,:,time-lag].reshape(-1,20)):
                quat=previous[3:7].astype(float)
                quat/=np.linalg.norm(quat)
                mj.mju_quatIntegrate(quat,v[3:6].astype(float),lag*.004)
                np.testing.assert_allclose(quat,value[3:7],atol=1e-10,rtol=0)
        for value in states:
            d.qpos[:]=value
            mj.mj_normalizeQuat(model,d.qpos)
            mj.mj_fwdPosition(model,d)
            mats.append(np.r_[d.geom_xpos[g,2],d.geom_xmat[g,6:]])
    np.savez_compressed(dest,mat=np.asarray(mats).reshape(len(modes),-1,4),inputs=[state(mode) for mode in modes])
with np.load(dest) as z:mat=z['mat'];inputs=z['inputs']
for actual,mode in zip(inputs,modes,strict=True):
    expected=state(mode)
    if 'predict' in mode:
        # WSL and Windows libm can round sin/cos differently by one last bit.
        np.testing.assert_array_max_ulp(actual[:,3:7],expected[:,3:7],maxulp=2)
        np.testing.assert_array_equal(actual[:,:3],expected[:,:3])
        np.testing.assert_array_equal(actual[:,7:],expected[:,7:])
    else:np.testing.assert_array_equal(actual,expected)
np.testing.assert_allclose(mat[0],poses[:,:,time,:].reshape(783,4),atol=1e-10,rtol=0)
np.testing.assert_allclose(np.linalg.norm(mat[:,:,1:],axis=2),1.,atol=1e-9)
gap=1e6*(mat[:,:,0]+np.array([(xyz@n).min() for n in mat[:,:,1:].reshape(-1,3)]).reshape(len(modes),-1))
truth=np.array([int(r['flag']) for r in timeline],bool)
np.testing.assert_allclose(gap[0],[float(r['at_um']) for r in timeline],atol=1e-7)
np.testing.assert_array_equal(gap[0]<0,truth)
active=np.array([int(r['clock'])>=400 and int(r['k'])<=entry[r['role'],int(r['world'])] for r in timeline])
first=np.array([int(r['k'])==entry[r['role'],int(r['world'])] for r in timeline])
assert first.sum()==9 and not truth[first].any()
results=[];rows=[]
for h,mode in enumerate(modes):
    predicted=gap[h]<0
    for tag,f in [('all',np.ones_like(truth)),('through_entry',active),('entry',first)]:
        results.append(dict(mode=mode,scope=tag,total=int(f.sum()),contact=int(truth[f].sum()),
          missed=int((f&truth&~predicted).sum()),extra=int((f&~truth&predicted).sum()),
          max_um=float(abs(gap[h]-gap[0])[f].max())))
for n,r in enumerate(timeline):
    rows.append(dict(role=r['role'],world=int(r['world']),k=int(r['k']),clock=int(r['clock']),contact=int(truth[n]),
        through_entry=int(active[n]),entry=int(first[n]),**{mode:float(gap[h,n]) for h,mode in enumerate(modes)}))
def save(file,rows):
    f=out/file
    if '--write' in sys.argv:
        with f.open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    prev=read(f)
    assert len(prev)==len(rows)
    for a,b in zip(prev,rows):
        for key,x in b.items():
            if isinstance(x,str):assert a[key]==x
            else:assert abs(float(a[key])-x)<1.e-7
save('forecast.csv' if project else 'timing.csv',rows)
save('compensated.csv' if project else 'comparison.csv',results)
print('Verified',len(rows),'timestamps,',len(modes)*len(rows),'clearances and',len(results),'summary rows')
