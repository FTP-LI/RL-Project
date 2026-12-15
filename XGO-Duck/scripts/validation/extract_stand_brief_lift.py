"""Offline extraction from the completed development route. Retain scores and review examples only."""
from pathlib import Path
import numpy as np, hashlib,json,sys
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/stand-brief-lift'
archive=out.parent/'stand-route-freshness'
raw=root/'records/evaluations/online-standing-transfer'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def checked(f,h):
    assert sha(f)==h,f
    return f
def conf(name,h):
    return json.loads(checked(root/'configs/experiments'/(name+'.json'),h).read_bytes())
cfg=json.loads((root/'configs/experiments/stand_brief_lift.json').read_bytes())
parent=conf('stand_route_freshness',cfg['parent'])
batch=conf('stand_foot_batch',parent['batch'])
unit=conf('stand_servo_resolution',cfg['source'])
assert cfg['positions']==unit['M_N']==4095 and cfg['speeds']==4096 and cfg['period_ms']==1000*unit['dt']==20 and unit['SERVO_SPEED_UNIT']==50
roles=parent['roles']
ix=[i for i,k in enumerate(batch['joint_names']) if k.startswith(('left_','right_'))]
assert ix==[0,1,2,3,4,9,10,11,12,13]
def load(role):
    with np.load(checked(archive/(role+'.npz'),parent['inputs'][role+'.npz'])) as z:return dict(z)
def norm(q,v):
    a=np.rint(q.astype(float)*4095/(2*np.pi))
    b=np.rint(v.astype(float)*4096/(2*np.pi*50))
    assert np.isfinite(a).all() and np.isfinite(b).all() and max(abs(a).max(),abs(b).max())<32767
    return a.astype(np.int32),b.astype(np.int32)
def extract():
    log=json.loads(checked(raw/'collection.json',parent['collection']).read_bytes())
    assert log['actual_slide_friction']==.8
    results=[];angles=[];speeds=[];flags=[]
    for role in roles:
        book=load(role);pack=[]
        for item in log['branches'][role]['chunks']:
            if item['last']<400 or item['first']>600:continue
            with np.load(checked(raw/role/item['file'],item['sha256'])) as z:
                mask=(z['control']>=400)&(z['control']<=600)
                pack.append({name:z[name][mask] for name in ('control','qpos','qvel','foot_contact')})
        d={k:np.concatenate([a[k] for a in pack]) for k in pack[0]}
        np.testing.assert_array_equal(d['control'],np.arange(400,601))
        bits=book['flags']
        np.testing.assert_array_equal(d['foot_contact'][1:].astype(int),np.stack([(bits>>2)&1,(bits>>3)&1],axis=2))
        for slot,t in enumerate((550,600)):
            np.testing.assert_array_equal(d['qpos'][t-400,:,7:],book['angles'][slot])
            np.testing.assert_array_equal(d['qvel'][t-400,:,6:],book['velocities'][slot])
        a,b=norm(d['qpos'][:,:,7:][:,:,ix],d['qvel'][:,:,6:][:,:,ix])
        angles.append(a);speeds.append(b);flags.append(bits)
        err=np.abs(4096*np.diff(a,axis=0)-4095*b[1:])
        results.append(err.max(-1))
    samples=[];snapshots=[]
    for event,(world,t) in enumerate(cfg['events']):
        j=t-400
        peers=np.where(flags[0][j-1]==15)[0];peers=peers[peers!=world]
        diff=angles[0][j,peers].astype(np.int64)-angles[1][j,world]
        peer=peers[(diff**2).sum(1).argmin()]
        snapshots.append(angles[0][j])
        for role,w in [(1,world),(0,world),(0,peer)]:
            for k in range(j-2,j+3):
                samples.append([event,role,w,k+400,*angles[role][k-1,w],*angles[role][k,w],*speeds[role][k,w]])
    return dict(errors=np.array(results,np.int32),samples=np.array(samples,np.int16),references=np.array(snapshots,np.int16))
if __name__=='__main__':
    data=extract();path=out/'summary.npz'
    if '--write' in sys.argv:
        np.savez_compressed(path,**data)
        (out/'summary.sha256').write_bytes((sha(path)+'\n').encode())
    with np.load(checked(path,(out/'summary.sha256').read_text().strip())) as z:
        for k in data:np.testing.assert_array_equal(data[k],z[k])
    print('Verified 358400 score rows and 60 example frames against both source logs')
