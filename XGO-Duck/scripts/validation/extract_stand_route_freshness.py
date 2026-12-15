"""Local export from the two complete route logs. No simulator or board connection."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import numpy as np, json, hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/stand-route-freshness'
spec=json.loads((root/'configs/experiments/stand_route_freshness.json').read_bytes())
raw=root/'records/evaluations/online-standing-transfer'
def checked(path,digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,path
    return path
batch=root/'configs/experiments/stand_foot_batch.json'
cfg=json.loads(checked(batch,spec['batch']).read_bytes())
log=json.loads(checked(raw/'collection.json',spec['collection']).read_bytes())
assert log['actual_slide_friction']==0.8
ref=out.parent/cfg['reference']
checked(ref/'states.npz',cfg['ref_sha'])
ids=json.loads((ref/'receipt.json').read_bytes())['worlds']
legs=[i for i,n in enumerate(cfg['joint_names']) if n.startswith(('left_','right_'))]
assert legs==[0,1,2,3,4,9,10,11,12,13]
def features(q,v,p):
    step=2*np.pi/cfg['ticks']
    a=np.rint(q[...,7:][...,legs].astype(float)/step)*step
    return np.concatenate([a,v[...,6:][...,legs].astype(float)*.02,p[...,legs]-a],axis=-1)
with np.load(ref/'states.npz') as z:
    src=features(z['q'][:,52:],z['v'][:,52:],z['prev'][:,52:])
assert src.shape==(6,150,10,30)
def export(role):
    folder=raw/role
    m=log['branches'][role]
    data=[]; samples={}; bounds={}
    for item in m['chunks']:
        if item['last']<399 or (item['first']>600 and not any(item['first']<=k<=item['last'] for k in spec['checks'])):continue
        with np.load(checked(folder/item['file'],item['sha256'])) as z:
            steps=z['control']
            keep=(steps>=399)&(steps<=600)
            if keep.any():
                data.append({k:z[k][keep] for k in ('control','qpos','qvel','quaternion','angular_velocity','foot_contact')})
            for k in spec['checks']:
                if k in steps:
                    j=np.flatnonzero(steps==k).item()
                    samples[k]=(z['qpos'][j,:,7:],z['qvel'][j,:,6:])
    d={k:np.concatenate([z[k] for z in data]) for k in data[0]}
    np.testing.assert_array_equal(d['control'],np.arange(399,601))
    for item in m['boundaries']:
        k=item['control']
        if k in spec['checks']:
            with np.load(checked(folder/item['file'],item['sha256'])) as z:
                bounds[k]={i:z[i] for i in ('observed','previous_target','mode','bridge')}
    with np.load(checked(folder/'pre-roll-standing.npz',m['standing_sha256'])) as z:
        prev=z['actual_target'][298:500]
        imu=np.concatenate((z['actor_input'][301:500,:,:6],bounds[600]['observed'][None,:,:6])).astype(float)
    for k in [550,600]:
        np.testing.assert_array_equal(bounds[k]['observed'][:,:6],imu[k-401])
        np.testing.assert_array_equal(bounds[k]['previous_target'],prev[k-399])
    assert imu.shape==(200,896,6) and np.isfinite(imu).all()
    q=d['quaternion'][2:].astype(float)
    q/=np.linalg.norm(q,axis=-1,keepdims=True)
    np.testing.assert_allclose(d['angular_velocity'],d['qvel'][:,:,3:6],atol=1e-4,rtol=1e-5)
    tilt=1-2*(q[:,:,1]**2+q[:,:,2]**2)>=np.cos(np.deg2rad(15.))
    speed=np.linalg.norm(d['angular_velocity'][2:].astype(float),axis=-1)<=1.
    flags=tilt.astype('uint8')+2*speed.astype('uint8')+4*d['foot_contact'][2:,:,0].astype('uint8')+8*d['foot_contact'][2:,:,1].astype('uint8')
    g=imu[:,:,3:]
    gn=np.linalg.norm(g,axis=-1)
    gate=(gn>0)&(-g[:,:,2]>=gn*np.cos(np.deg2rad(15.)))&(np.linalg.norm(imu[:,:,:3],axis=-1)<=1)
    x=np.ascontiguousarray(features(d['qpos'],d['qvel'],prev).reshape(-1,30))
    assert np.isfinite(x).all()
    best=np.empty((len(x),10))
    nearest=np.empty((len(x),10),np.uint16)
    for j,w in enumerate(ids):
        y=np.ascontiguousarray(src[:,:,j].reshape(900,30))
        norm=(y*y).sum(1)
        for st in range(0,len(x),1024):
            end=min(st+1024,len(x))
            # The query squared norm is constant across all peers. Ignore it for ranking.
            dist=x[st:end]@y.T
            dist*=-2
            dist+=norm
            take=dist.argmin(1)
            best[st:end,j]=dist[np.arange(len(take)),take]
            nearest[st:end,j]=j*900+take
        best[w::896,j]=np.inf
    top=np.argsort(best,axis=1,kind='stable')[:,:4]
    with np.load(ref/'states.npz') as book:
        contact=book['feet'][:,52:].transpose(2,0,1,3).reshape(9000,2).all(-1)
    dissent=((~contact[nearest])&np.isfinite(best)).sum(1).reshape(202,896).astype('uint8')
    ix=np.take_along_axis(nearest,top,axis=1).reshape(202,896,4)

    fields={f:np.stack([bounds[k][f] for k in spec['checks']]) for f in ('mode','bridge','previous_target')}
    for i,f in enumerate(['angles','velocities']):
        fields[f]=np.stack([samples[k][i] for k in spec['checks']])
    np.savez_compressed(out/(role+'.npz'),neighbors=ix[:,:,:3],fourth=ix[:,:,3],dissent=dissent,gate=gate,flags=flags,worlds=ids,**fields)
    print(role,'standing truth',int((flags[:150]==15).all(0).sum()),flush=True)
for name in spec['roles']:export(name)
