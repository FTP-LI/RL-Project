"""Export closest distinct-world neighbors from local trajectory chunks, with no policy evaluation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import numpy as np, json, hashlib, sys, time
from pathlib import Path
root=Path(__file__).resolve().parents[2]
cfg=json.loads((root/'configs/experiments/stand_foot_batch.json').read_bytes())
out=root/'records/reports/stand-foot-batch'
work=root/'records/experiments'/out.name
raw=root/'records/evaluations'/cfg['query']
ref=out.parent/cfg['reference']
hashfile=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert hashfile(ref/'states.npz')==cfg['ref_sha']
assert hashfile(root/'configs/experiments/rise_wait_floor.json')==cfg['query_plan']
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
    t=time.monotonic()
    folder=raw/role
    names=['trace-0301-0400.npz','trace-0401-0500.npz','trace-0501-0600.npz']
    data=[]
    for name in names:
        with np.load(folder/name) as z:
            keep=(z['control']>=399)&(z['control']<=550)
            data.append({k:z[k][keep] for k in ('control','qpos','qvel')})
    d={k:np.concatenate([z[k] for z in data]) for k in data[0]}
    np.testing.assert_array_equal(d['control'],np.arange(399,551))
    with np.load(folder/'pre-roll-standing.npz') as z:
        prev=z['actual_target'][298:450]
        imu=z['actor_input'][301:451,:,:6].astype(float)
    with np.load(folder/'first-target-0550.npz') as z:
        np.testing.assert_array_equal(z['observed'][:,:6],imu[-1])
    assert imu.shape==(150,896,6) and np.isfinite(imu).all()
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
    top=np.argsort(best,axis=1,kind='stable')[:,:3]
    ix=np.take_along_axis(nearest,top,axis=1).reshape(152,896,3)
    np.savez_compressed(work/(role+'.npz'),neighbors=ix,gate=gate)
    files={name:hashfile(folder/name) for name in names+['pre-roll-standing.npz']}
    (work/(role+'.json')).write_text(json.dumps(files,indent=2),encoding='utf8')
    print(role,'checked',len(x),'samples',round(time.monotonic()-t,1),'s',flush=True)

if __name__=='__main__':
    for role in sys.argv[1:]:
        if role=='--combine':
            node=json.loads((root/'project.json').read_bytes())['goal_execution']['rise_wait_floor']
            assert hashfile(raw/'collection.json')==node['collection_sha256']
            meta=json.loads((raw/'collection.json').read_bytes())
            results=[];age=[]
            for arm in cfg['roles']:
                rec=json.loads((work/(arm+'.json')).read_bytes())
                b=meta['branches'][arm]
                for item in b['chunks']:
                    if item['first']>=301:assert item['sha256']==rec[item['file']]
                assert b['standing_sha256']==rec['pre-roll-standing.npz']
                with np.load(work/(arm+'.npz')) as z:
                    results.append(z['neighbors']);age.append(z['gate'])
            np.savez_compressed(out/'peers.npz',neighbors=np.stack(results),gate=np.stack(age),worlds=ids,roles=cfg['roles'])
            print('Verified source chunks and standing control logs')
        else:
            assert role in cfg['roles']
            export(role)
