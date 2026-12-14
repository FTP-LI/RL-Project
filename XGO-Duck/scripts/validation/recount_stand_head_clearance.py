"""Check a fixed zero-clearance gate on predecision frames. No simulator advance."""
from pathlib import Path
import json,csv,hashlib,sys,numpy as np
base=Path(__file__).resolve().parents[2];out=base/'records/reports/stand-head-clearance'
cfg=json.loads((base/'configs/experiments/stand_head_clearance.json').read_bytes())
obs=out.parent/'stand-package-rise/observations.npz';frames=out.parent/'stand-observed-gates/frames.csv'
assert hashlib.sha256(obs.read_bytes()).hexdigest()==cfg['observations']
assert hashlib.sha256(frames.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==cfg['frames']
with frames.open() as f:rows=[x for x in csv.DictReader(f) if x['stage']=='stand']
with np.load(obs) as z:d=dict(z)
pairs=list(zip(d['role'],d['world']))
assert len(rows)==187 and len(set(pairs))==20
ix=[(pairs.index((r['role'],int(r['world']))),int(r['k'])-300) for r in rows]
i,j=np.array(ix).T
poses=d['q'][i,j].astype(float);signals=d['sensed'][i,j].astype(float)
a,b,c,e=(poses[:,3:7]/np.linalg.norm(poses[:,3:7],axis=-1,keepdims=True)).T
up=np.stack([2*(b*e-a*c),2*(a*b+c*e),1-2*(b*b+c*c)],axis=-1)
imu=-signals[:,3:6]/np.linalg.norm(signals[:,3:6],axis=-1,keepdims=True)
axes=np.stack([up,imu,imu])
angles=np.stack([poses[:,7:],poses[:,7:],signals[:,6:20]+cfg['home']])
fp=out/'points.npz'
if '--geometry' in sys.argv:
    import mujoco as mj
    file=base/'records/evaluations/rise-restore-steps/selected-first/pivot-journal/native-planner.mjb'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==cfg['model']
    m=mj.MjModel.from_binary_path(str(file));x=mj.MjData(m)
    ids=[m.geom('robot/'+key+'_collision').id for key in ('head','left_foot','right_foot')]
    assert m.geom_bodyid[ids[0]]==m.body('robot/jaw_soft').id
    points=np.empty((3,len(rows),3,3))
    for phase in range(3):
        for n,q in enumerate(angles[phase]):
            x.qpos[:7]=[0,0,0,1,0,0,0];x.qpos[7:]=q
            mj.mj_fwdPosition(m,x)
            for gix,g in enumerate(ids):
                mesh=m.geom_dataid[g];start=m.mesh_vertadr[mesh];size=m.mesh_vertnum[mesh]
                assert mesh>=0 and size>0
                verts=m.mesh_vert[start:start+size];R=x.geom_xmat[g].reshape(3,3)
                h=int(np.argmin(verts@(R.T@axes[phase,n])))
                points[phase,n,gix]=x.geom_xpos[g]+R@verts[h]
    np.savez_compressed(fp,points=points)
with np.load(fp) as z:points=z['points']
z=np.einsum('stgc,stc->stg',points,axes)*1000
clear=z[:,:,0]-z[:,:,1:].min(-1)
assert cfg['threshold_mm']==0.
truth=np.array([int(r['actual']) for r in rows],bool)
inertial=np.array([int(r['imu_only']) for r in rows],bool)
assert np.array_equal(inertial,np.array([int(r['no_head']) for r in rows],bool))
heads=np.array([int(r['head']) for r in rows],bool)
assert np.array_equal(truth,inertial&~heads)
absolute=z[0]+poses[:,2,None]*1000
assert np.allclose(clear[0],absolute[:,0]-absolute[:,1:].min(-1))
# Absolute floor is an oracle diagnostic only. It is not an input to the estimated gate.
print('True-floor sign matches',int(np.sum((absolute[:,0]<=0)==heads)),'of',len(rows))
np.testing.assert_array_equal(absolute[:,0]<=0,heads)
checks=[]
for n,r in enumerate(rows):
    checks.append(dict(role=r['role'],world=r['world'],k=r['k'],head=int(heads[n]),imu=int(inertial[n]),
        head_mm=absolute[n,0],left_mm=absolute[n,1],right_mm=absolute[n,2],gap_mm=clear[0,n]))
results=[];ticks=[];paths=[]
for variant,gap in zip(['ideal','observed_gravity','observed_both'],clear):
    pred=inertial&(gap>0.)
    count=dict(exact=0,early=0,missed=0,false_alarm=0,silent=0)
    for case,(role,w) in enumerate(pairs):
        ref=j[(i==case)&truth]+300;active=j[(i==case)&pred]+300
        t=ref[0] if len(ref) else '';u=active[0] if len(active) else ''
        name=('false_alarm' if u!='' else 'silent') if t=='' else ('missed' if u=='' else 'early' if u<t else 'exact')
        count[name]+=1
        paths.append(dict(variant=variant,role=role,world=w,actual=t,predicted=u,result=name))
    for n,r in enumerate(rows):
        ticks.append(dict(variant=variant,role=r['role'],world=r['world'],k=r['k'],gap_mm=gap[n],
                        head=int(heads[n]),imu=int(inertial[n]),actual=int(truth[n]),predicted=int(pred[n])))
    results.append(dict(variant=variant,frames=len(rows),tp=sum(truth&pred),fp=sum(~truth&pred),fn=sum(truth&~pred),
                        tn=sum(~truth&~pred),**count))
for name,data in [('floor.csv',checks),('summary.csv',results),('ticks.csv',ticks),('paths.csv',paths)]:
    file=out/name
    if '--write' in sys.argv:
        with file.open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');wr.writeheader();wr.writerows(data)
    with file.open() as f:expected=list(csv.DictReader(f))
    assert len(expected)==len(data)
    for r,s in zip(data,expected):
        for k,v in r.items():
            if k.endswith('_mm'):assert abs(float(s[k])-v)<1e-6
            else:assert s[k]==str(v)
print('Verified',len(ticks),'geometry and IMU comparisons across',len(paths),'path checks')
