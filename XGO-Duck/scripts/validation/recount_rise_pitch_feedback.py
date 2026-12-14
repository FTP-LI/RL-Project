"""Audit single-input standing-policy replay and reconstruct the command before any new dynamics."""
from pathlib import Path
import csv,json,numpy as np,sys,hashlib
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-pitch-feedback'
cfg=json.loads((root/'configs/experiments/rise_pitch_feedback.json').read_bytes())
prior=out.parent/cfg['source']
for f,h in cfg['files'].items():
    p=root/f
    assert hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n') if p.suffix=='.csv' else p.read_bytes()).hexdigest()==h
def rows(f):
    with f.open() as h:return list(csv.DictReader(h))
gate=rows(prior/'gate.csv')
cases=[r for r in rows(prior/'timing.csv') if r['entry']]
with np.load(prior/'blend.npz') as z:p=z['pack'];limits=z['limits'];names=z['names'].tolist()
with np.load(out/'replay.npz') as z:i=z['i'];x=z['x'];y=z['y'];test=z['test'];y1=z['y1'];stand=z['stand']
assert i.shape==(600,) and x.shape==test.shape==(600,61) and y1.shape==y.shape==(600,14)
assert len(set(i))==600 and np.isfinite(y1).all() and names[2]=='left_hip_pitch'
np.testing.assert_allclose(y,p[i,7],atol=2e-5,rtol=0)
raw=p[i];prev=raw[:,0];sent=raw[:,1];path=raw[:,6]
assert cfg['joint']==2 and cfg['history_index']==36 and cfg['length']==25
offset=np.arange(600)%25
np.testing.assert_array_equal(x[offset==0,34:48],0.)
np.testing.assert_allclose(x[offset>0,34:48],(y-stand)[offset!=24],atol=1e-6,rtol=0)
copy=x.copy();copy[offset>0,36]=prev[offset>0,2]-stand[2]
np.testing.assert_array_equal(copy,test)
np.testing.assert_array_equal(y[offset==0],y1[offset==0])
alpha=(offset[:,None]+1)/25
def project(model):
    blend=path+alpha*(model-path)
    out=prev+np.clip(np.clip(blend,*limits.T)-prev,-.04,.04)
    # Existing post-blend corrections can affect the right hip. Exclude it from
    # comparisons outside the target joint rather than treating this as a full replay.
    return out
baseline=project(y);changed=project(y1)
np.testing.assert_allclose(baseline[:,2],sent[:,2],rtol=0,atol=2e-5)
gap=abs(y[:,2]-baseline[:,2]);newgap=abs(y1[:,2]-changed[:,2])
difference=changed[:,2]-baseline[:,2]
output=[];groups=[]
for j,r in enumerate(cases):
    start=j*25;end=start+25
    for t in range(start,end):
        a=gate[i[t]]
        assert r['role']==a['role'] and r['world']==a['world'] and int(a['k'])==int(r['entry'])+offset[t]
        output.append(dict(role=a['role'],world=int(a['world']),offset=offset[t],k=int(a['k']),
            memory=x[t,36],substitute=test[t,36],request=y[t,2],sent=sent[t,2],projected=baseline[t,2],
            revised_request=y1[t,2],revised_projected=changed[t,2],delta=difference[t],
            gap=gap[t],revised_gap=newgap[t]))
    h=slice(start,end);affect=np.flatnonzero(abs(difference[h])>cfg['tolerance'])
    groups.append(dict(role=r['role'],world=int(r['world']),entry=int(r['entry']),original_pass=int(r['passed']),
        first=int(affect[0]) if len(affect) else -1,count=len(affect),original_gap=gap[h].mean(),revised_gap=newgap[h].mean(),
        largest_delta=abs(difference[h]).max(),cross_joint_request=abs(y1[h]-y[h])[:,np.arange(14)!=2].max()))
def save(file,rows):
    f=out/file
    if '--write' in sys.argv:
        with f.open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    with f.open() as stream:prev=list(csv.DictReader(stream))
    assert len(prev)==len(rows)
    for a,b in zip(prev,rows):
        for key,x in b.items():
            if isinstance(x,str):assert a[key]==x
            else:assert abs(float(a[key])-x)<1.e-7
save('packets.csv',output)
save('paths.csv',groups)
print('Verified',len(i),'packets; mean absolute request discrepancy',gap.mean(),newgap.mean(),'commands affected',int(sum(abs(difference)>2e-5)))
print('Lower mean gap',sum(r['original_gap']>r['revised_gap'] for r in groups),'of',len(groups))
