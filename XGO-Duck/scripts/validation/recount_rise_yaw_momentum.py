"""Reconstruct world-frame trunk yaw rate from total momentum and the 14 relative joint rates."""
from pathlib import Path
import numpy as np,csv,json,hashlib,sys
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-yaw-momentum'
cfg=json.loads((base/'configs/experiments/rise_yaw_momentum.json').read_bytes())
with np.load(out/'maps.npz') as z:A=z['mat'];R=z['rotation'];H=z['total'];names=z['names'].tolist()
vel=[];labels=[]
for stage in ['rise-slew-fork','rise-yaw-fork']:
    path=out.parent/stage/'states.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg['sources'][path.relative_to(base).as_posix()]
    with np.load(path) as z:
        for role,k,v in zip(z['roles'],z['k'],z['v']):
            np.testing.assert_array_equal(k,np.arange(388,438))
            labels.append((stage,role));vel.extend(v)
v=np.asarray(vel,float);assert v.shape==(300,20)
mul=lambda a,b:np.einsum('bij,bj->bi',a,b)
np.testing.assert_allclose(mul(A,v),H,atol=1e-9)
np.testing.assert_allclose(A[:,:,:3],0,atol=1e-9)
I=A[:,:,3:6]@R.transpose(0,2,1)
np.testing.assert_allclose(I,I.transpose(0,2,1),atol=1e-9)
assert np.linalg.eigvalsh(I).min()>0
G=np.linalg.inv(I)
equiv=mul(G,H)[:,2]
joint=-(G@A[:,:,6:])[:,2,:]*v[:,6:]
omega=mul(R,v[:,3:6])[:,2]
np.testing.assert_allclose(equiv+joint.sum(1),omega,atol=1e-8)
x=np.column_stack([omega,H[:,2]*1000,equiv,joint[:,:5].sum(1),joint[:,5:9].sum(1),joint[:,9:].sum(1),joint])
keys=['world_z','H_z_mNms','whole_equiv','left','head','right',*names]
rows=[];totals=[]
for (stage,role),a in zip(labels,x.reshape(6,50,-1)):
    for j,line in enumerate(a):rows.append(dict(stage=stage,role=role,k=388+j,**dict(zip(keys,line))))
    for first,last in cfg['windows']:
        delta=a[last-388]-a[first-388]
        totals.append(dict(stage=stage,role=role,first=first,last=last,**dict(zip(keys,delta))))
        print(stage,role,first,np.round(delta[:6],4),'largest joint',names[np.argmax(abs(delta[6:]))],round(delta[6+np.argmax(abs(delta[6:]))],4))
for name,records in [('frames.csv',rows),('windows.csv',totals)]:
    file=out/name
    if '--write' in sys.argv:
        with file.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
            w.writeheader();w.writerows(records)
    with file.open() as f:other=list(csv.DictReader(f))
    assert len(other)==len(records)
    for a,b in zip(records,other):
        for k,x in a.items():
            if isinstance(x,str):assert b[k]==x
            else:assert abs(float(b[k])-x)<1e-7
print('Verified 300 momentum balances and 12 intervals')
