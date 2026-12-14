"""Compare two fixed-target traces without loading a controller or a simulator."""
from pathlib import Path
import csv,hashlib,io,json,sys
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-fixed-input'
ids=[152,176,223,297,404,428,439,677]
fields=['begin_qvel','begin_qpos','begin_bw','pre_qvel','pre_qpos','pre_ctrl','post_qvel','post_qpos','post_bw','qfrc_constraint','qfrc_actuator','target','full']
file=out/'sample.npz'
if '--export' in sys.argv:
    src=base/'records/evaluations'/out.name
    data=[]
    source=src.parent/'rise-knee-clock'
    ref=source/'selected-first/pre-roll-standing.npz'
    h=json.loads((source/'collection.json').read_bytes())['branches']['selected-first']['standing_sha256']
    assert hashlib.sha256(ref.read_bytes()).hexdigest()==h
    with np.load(ref) as z:keys=[hashlib.sha256(x.tobytes()).hexdigest() for x in z['actual_target'][75:106]]
    for role in ('first','repeat'):
        p=src/(role+'.npz')
        assert hashlib.sha256(p.read_bytes()).hexdigest() in (base/'records/experiments'/out.name/'run.log').read_text(encoding='utf8')
        with np.load(p) as z:
            np.testing.assert_array_equal(z['ids'],ids)
            np.testing.assert_array_equal(z['full'],keys)
            data.append({n:z[n] for n in fields})
    np.savez_compressed(file,ids=ids,**{n:np.stack([x[n] for x in data]) for n in fields})
with np.load(file) as z:d=dict(z)
np.testing.assert_array_equal(d['ids'],ids)
assert d['full'].shape==(2,31) and d['target'].shape==(2,155,8,14)
for n in ('target','full'):
    np.testing.assert_array_equal(*d[n])
for n in ('qvel','qpos'):
    np.testing.assert_array_equal(*d['begin_'+n][:,0])
    np.testing.assert_array_equal(d['pre_'+n][:,::5],d['begin_'+n][:,:-1])
    np.testing.assert_array_equal(d['post_'+n][:,4::5],d['begin_'+n][:,1:])
    np.testing.assert_array_equal(d['pre_'+n][:,1:],d['post_'+n][:,:-1])
with np.load(out.parent/'rise-knee-clock/paired.npz') as z:
    for j,w in enumerate(z['worlds']):
        np.testing.assert_array_equal(z['target'][0,:31,j],d['target'][0,::5,ids.index(w)])
def emit(name,data):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(data[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(data)
    f=out/name
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='')
    assert f.read_text(encoding='utf8')==buf.getvalue(),f
def diff(n,j,cols=slice(None)):
    m=d[n][:,:,j,cols].astype(float)
    return np.abs(m[0]-m[1]).max(axis=-1)
def onset(x):
    k=np.flatnonzero(x)
    return int(k[0]+1)*4 if len(k) else ''
details=[]
summary=[]
for j,w in enumerate(ids):
    delta=diff('post_qvel',j,slice(3,6))
    act=diff('qfrc_actuator',j)
    constraint=diff('qfrc_constraint',j)
    ctrl=diff('pre_ctrl',j)
    # This model puts actuator effort in ctrl. The fixed position input is target.
    np.testing.assert_array_equal(d['pre_ctrl'][:,:,j],d['qfrc_actuator'][:,:,j,6:])
    np.testing.assert_array_equal(ctrl,act)
    assert ctrl[0]==act[0]==0
    a,b=d['post_bw'][:,:,j,:]
    fa,fb=d['begin_bw'][:,:,j,:]
    left=(a[:,2]>=.1)!=(b[:,2]>=.1)
    right=(a[:,3]>=.1)!=(b[:,3]>=.1)
    for i in range(155):
        k=176+i//5
        row=dict(world=w,step=k,sub=i%5+1,start_ms=i*4,end_ms=i*4+4,ctrl_delta=ctrl[i],torque_delta=act[i],
                 constraint_delta=constraint[i],angular_delta=delta[i])
        for label,loads,fresh in [('a',a,fa),('b',b,fb)]:
            for col,n in enumerate(['head','left','right'],1):
                row[n+'_'+label]=loads[i,col]
                row['fresh_'+n+'_'+label]=fresh[i//5+1,col] if i%5==4 else ''
        details.append(row)
    summary.append(dict(world=w,constraint_ms=onset(constraint),actuator_ms=onset(act),spin_ms=onset(delta),
        spin_001_ms=onset(delta>.01),left_ms=onset(left),right_ms=onset(right),
        left_total=int(left.sum()),right_total=int(right.sum()),max_spin=float(delta.max())))
emit('onsets.csv',summary)
emit('samples.csv',details)
print('Verified 31 pairs of full target hashes, 155 integration steps and',len(details),'paired observations')
