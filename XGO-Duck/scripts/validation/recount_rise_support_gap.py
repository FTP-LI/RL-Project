"""Compare identical joint readings projected onto exact or observed up vectors. CPU only."""
from pathlib import Path
import json,hashlib,csv,sys,numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-support-gap'
cfg=json.loads((base/'configs/experiments/rise_support_gap.json').read_bytes())
src=out.parent/cfg['source']
for f,digest in cfg['sources'].items():
    x=(base/f).read_bytes()
    assert hashlib.sha256(x if f.endswith('.npz') else x.replace(b'\r\n',b'\n')).hexdigest()==digest
with np.load(src/'paths.npz') as z:
    q=z['qpos'][-4:].astype(float);obs=z['obs'][-4:,...,3:6].astype(float);load=z['loads'][-4:,...,1:]
if '--extract' in sys.argv:
    import mujoco as mj
    f=base/'records/evaluations/rise-hip-slew/entry-wait/pivot-journal/native-planner.mjb'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((base/'configs/experiments/rise_yaw_momentum.json').read_bytes())['model_sha256']
    m=mj.MjModel.from_binary_path(str(f));d=mj.MjData(m)
    feet=[m.geom('robot/'+side+'_foot_collision').id for side in ['left','right']]
    meshes=[]
    for g in feet:
        idx=m.geom_dataid[g];start=m.mesh_vertadr[idx]
        meshes.append(m.mesh_vert[start:start+m.mesh_vertnum[idx]].copy())
    X=[];R=[];truth=[]
    for pos in q.reshape(-1,m.nq):
        d.qpos[:]=pos;mj.mj_normalizeQuat(m,d.qpos);mj.mj_forward(m,d)
        truth.append([(mesh@d.geom_xmat[g].reshape(3,3)[2]+d.geom_xpos[g,2]).min() for g,mesh in zip(feet,meshes)])
        d.qpos[:7]=[0,0,0,1,0,0,0];mj.mj_forward(m,d)
        X.append(d.geom_xpos[feet].copy());R.append(d.geom_xmat[feet].reshape(2,3,3).copy())
    np.savez_compressed(out/'sole.npz',X=X,R=R,left=meshes[0],right=meshes[1],truth=truth)
with np.load(out/'sole.npz') as z:geom=dict(z)
w,x,y,z=np.moveaxis(q[...,3:7]/np.linalg.norm(q[...,3:7],axis=-1,keepdims=True),-1,0)
up=np.stack([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],axis=-1)
good=(load>=cfg['minimum_bw']).all(-1)
rows=[];example=[]
for name,normal in [('ideal',up),('observed',-obs/np.linalg.norm(obs,axis=-1,keepdims=True))]:
    normal=normal.reshape(-1,3)
    height=[]
    for idx,side in enumerate(['left','right']):
        local=np.einsum('ni,nij->nj',normal,geom['R'][:,idx])
        height.append(np.einsum('ij,kj->ik',local,geom[side]).min(-1)+(geom['X'][:,idx]*normal).sum(-1))
    gap=np.abs(height[0]-height[1])*1000
    if name=='ideal':np.testing.assert_allclose(gap,abs(np.diff(geom['truth'],axis=-1)[:,0])*1000,atol=1e-7)
    gap=gap.reshape(good.shape)
    pred=gap<=cfg['limit_mm']
    for j in range(4):
        actual=good[j];guess=pred[j]
        rows.append(dict(method=name,stage=['rise-entry-wait','rise-hip-slew'][j//2],role=['selected-first','selected-repeat'][j%2],
          true_positive=int((actual&guess).sum()),false_positive=int((~actual&guess).sum()),
          false_negative=int((actual&~guess).sum()),true_negative=int((~actual&~guess).sum())))
    for k in range(388,421):
        ix=k-330
        example.append(dict(method=name,k=k,left_bw=load[-1,ix,2,0],right_bw=load[-1,ix,2,1],
               gap_mm=gap[-1,ix,2],estimate=int(pred[-1,ix,2]),actual=int(good[-1,ix,2])))
    print(name,'TP FP FN TN',int((good&pred).sum()),int((~good&pred).sum()),int((good&~pred).sum()),int((~good&~pred).sum()),'415 gap',gap[-1,85,2])
for file,items in [('summary.csv',rows),('example.csv',example)]:
    f=out/file
    if '--extract' in sys.argv:
        with f.open('w',newline='') as h:
            wr=csv.DictWriter(h,fieldnames=list(items[0]),lineterminator='\n');wr.writeheader();wr.writerows(items)
    with f.open() as h:seen=list(csv.DictReader(h))
    assert len(items)==len(seen)
    for a,b in zip(items,seen):
        for k,t in a.items():
            if isinstance(t,str):assert b[k]==t
            else:assert abs(t-float(b[k]))<1e-6
print('Verified',good.size,'samples for each gravity input')
