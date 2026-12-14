"""Separate momentum, locked inertia and internal motion contributions to signed yaw."""
from pathlib import Path
import csv,io,json,hashlib,sys
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-right-pitch-momentum'
src=out.parent/'rise-right-pitch-response'
cfg=json.loads((base/'configs/experiments/rise_right_pitch_momentum.json').read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(src/'states.npz')==cfg['packet_hash'] and sha(src/'motion.csv')==cfg['summary_hash']
meta=json.loads((src/'receipt.json').read_bytes())
idx=meta['worlds'].index(297)
with np.load(out/'maps.npz') as z:
    A=z['mat'];R=z['rotation'];H=z['total'];names=z['names'].tolist();keys=z['keys'].tolist()
with np.load(src/'states.npz') as z:
    v=np.concatenate([z[key+'_v'][:,idx] for key in keys]).astype(float)
    q=np.concatenate([z[key+'_q'][:,idx] for key in keys]).astype(float)
assert keys==sorted(meta['scenes']) and len(q)==264
mul=lambda a,b:np.einsum('bij,bj->bi',a,b)
np.testing.assert_allclose(mul(A,v),H,atol=1e-9,rtol=0)
np.testing.assert_allclose(A[:,:,:3],0,atol=1e-9)
I=A[:,:,3:6]@R.transpose(0,2,1)
np.testing.assert_allclose(I,I.transpose(0,2,1),atol=1e-9)
assert np.linalg.eigvalsh(I).min()>0
G=np.linalg.inv(I)
equiv=mul(G,H)[:,2]
joint=-(G@A[:,:,6:])[:,2,:]*v[:,6:]
omega=mul(R,v[:,3:6])[:,2]
np.testing.assert_allclose(equiv+joint.sum(1),omega,atol=1e-8,rtol=0)
with (src/'motion.csv').open() as f:ref={(x['tag']+'-'+x['arm'],int(x['ms'])):x for x in csv.DictReader(f)}
def write(name,rows):
    b=io.StringIO();wr=csv.DictWriter(b,fieldnames=list(rows[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
    if '--write' in sys.argv:(out/name).write_text(b.getvalue(),encoding='utf8',newline='\n')
    assert (out/name).read_text(encoding='utf8')==b.getvalue()
frames=[];miss=[]
for u,key in enumerate(keys):
    bad=[]
    for j in range(11):
        t=u*11+j;orig=ref[key,j*20]
        assert abs(float(orig['yaw'])-omega[t])<1e-8
        frames.append(dict(scene=key,k=orig['k'],ms=j*20,yaw=omega[t],hz_mNms=1000*H[t,2],whole=equiv[t],
                     left=joint[t,:5].sum(),head=joint[t,5:9].sum(),right=joint[t,9:].sum(),**dict(zip(names,joint[t]))))
        if int(orig['k'])>=401 and float(orig['speed'])>1:bad.append(orig['k'])
    miss.append(dict(scene=key,first_sample=ref[key,0]['k'],last_sample=ref[key,200]['k'],first_over=bad[0] if bad else '',count=len(bad)))
def diff(i,j):
    # Symmetric product split, exact even when inertia changes between trajectories.
    change=(G[i,2]+G[j,2])*.5*(H[i]-H[j])
    inertia=(G[i,2]-G[j,2])*.5@(H[i]+H[j])
    rel=joint[i]-joint[j]
    total=omega[i]-omega[j]
    assert abs(change.sum()+inertia+rel.sum()-total)<1e-8
    return np.array([total,change.sum(),change[2],change[:2].sum(),inertia,rel[:5].sum(),rel[5:9].sum(),
                     rel[9:].sum(),rel[11],1000*(H[i,2]-H[j,2])])
labels=['yaw','momentum','momentum_z','momentum_xy','inertia','left','head','right','hip_pitch','hz_mNms']
pairs=[];changes=[]
for event in meta['triggers']:
    tag=event['tag']
    a,b,c=[11*keys.index(tag+'-'+r) for r in ('a','b','minus')]
    for off in [b,c]:
        np.testing.assert_array_equal(q[a],q[off])
        np.testing.assert_array_equal(v[a],v[off])
    def paired(j):return (diff(c+j,a+j)+diff(c+j,b+j))*.5
    for j in [1,3,5,10]:
        vals=paired(j)
        pairs.append(dict(tag=tag,k=event['k']+j,ms=j*20,spread=abs(omega[a+j]-omega[b+j]),
            absolute=abs(omega[c+j])-(abs(omega[a+j])+abs(omega[b+j]))/2,**dict(zip(labels,vals))))
    delta=paired(10)-paired(3)
    changes.append(dict(tag=tag,spread_change=abs((omega[a+10]-omega[b+10])-(omega[a+3]-omega[b+3])),
                    **dict(zip(labels,delta))))
write('frames.csv',frames);write('paired.csv',pairs);write('changes.csv',changes);write('exceedances.csv',miss)
print('Verified',len(frames),'signed rates and',len(pairs),'paired momentum decompositions')
