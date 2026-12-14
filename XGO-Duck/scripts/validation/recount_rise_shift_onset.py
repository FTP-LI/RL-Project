"""Use replicated envelopes for event timing. Resolve trunk rotation with the measured quaternion."""
from pathlib import Path
import numpy as np,sys,hashlib,csv,json
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-shift-onset'
cfg=json.loads((base/'configs/experiments/rise_shift_onset.json').read_bytes())
src=out.parent/cfg['source'];f=src/'measurements.npz'
assert hashlib.sha256(f.read_bytes()).hexdigest()==cfg['hash']
with np.load(f) as z:d=dict(z)
def write(name,data):
    if '--write' in sys.argv:
        with (out/name).open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=data[0],lineterminator='\n');w.writeheader();w.writerows(data)
    with (out/name).open() as h:
        for a,b in zip(csv.DictReader(h),data,strict=True):
            for k,v in b.items():
                if isinstance(v,float):assert abs(float(a[k])-v)<1.e-6
                else:assert a[k]==str(v)
with (src/'standing.csv').open() as h:
    checks={(int(r['trial']),int(r['world'])):r for r in csv.DictReader(h)}
q=d['q'][...,3:7].astype(float)
q/=np.linalg.norm(q,axis=-1,keepdims=True)
a,b,c,e=np.moveaxis(q,-1,0)
up=np.stack([2*(b*e-a*c),2*(c*e+a*b),1-2*(b*b+c*c)],axis=-1)
np.testing.assert_allclose(np.linalg.norm(up,axis=-1),1,atol=1e-10,rtol=0)
v=d['v'][...,3:6].astype(float)
speed=np.linalg.norm(v,axis=-1)
yaw=(v*up).sum(-1)
tip=np.linalg.norm(v-yaw[...,None]*up,axis=-1)
np.testing.assert_allclose(speed**2,yaw**2+tip**2,atol=1e-10,rtol=0)
before=np.arange(342,550);after=before+1
fields={}
for j,name in enumerate(['head_bw','left_bw','right_bw']):fields[name]=(d['load'][...,j],before,'bw')
for j,name in [(2,'left_hip_pitch'),(3,'left_knee'),(4,'left_ankle'),(11,'right_hip_pitch'),(12,'right_knee'),(13,'right_ankle')]:
    fields[name]=(d['issued'][...,j],before,'angle')
for name,t in [('yaw',yaw),('tip',tip),('speed',speed)]:fields[name]=(t,after,'speed')
gaps=[];rates=[];signals=[];breakdown=[]
for w in cfg['worlds']:
    j=d['worlds'][0].tolist().index(w)
    for name,(values,clock,kind) in dict(head=(d['head'],before,'flag'),**fields).items():
        x=values[:,:,j].astype(float)
        aa,bb=x[[0,3]],x[[1,2]]
        width=np.maximum(np.abs(aa[0]-aa[1]),np.abs(bb[0]-bb[1]))
        distance=np.maximum(aa.min(0)-bb.max(0),bb.min(0)-aa.max(0))
        threshold=1 if kind=='flag' else cfg['minima'][kind]
        match=np.flatnonzero((distance>width)&(distance>=threshold))
        r=dict(world=w,signal=name,k='',original_a='',original_b='',xy_a='',xy_b='',separation='',width='')
        if len(match):
            h=match[0]
            r.update(k=int(clock[h]),original_a=float(aa[0,h]),original_b=float(aa[1,h]),xy_a=float(bb[0,h]),xy_b=float(bb[1,h]),separation=float(distance[h]),width=float(width[h]))
        gaps.append(r)
    for i in [0,3,1,2]:
        for h in range(208):
            signals.append(dict(world=w,trial=i+1,input_step=int(before[h]),head=int(d['head'][i,h,j]),
               **{k:float(val[0][i,h,j]) for k,val in fields.items() if val[2]!='speed'},
               response_step=int(after[h]),yaw=float(yaw[i,h,j]),tip=float(tip[i,h,j]),speed=float(speed[i,h,j])))
        mask=(after>=401)&(speed[i,:,j]>1.)
        assert int(mask.sum())==int(checks[i+1,w]['rate'])
        vertical=np.abs(yaw[i,:,j])>1
        horizontal=tip[i,:,j]>1
        rates.append(dict(world=w,trial=i+1,total=int(mask.sum()),vertical_only=int((mask&vertical&~horizontal).sum()),
          horizontal_only=int((mask&horizontal&~vertical).sum()),both=int((mask&vertical&horizontal).sum()),
          combined=int((mask&~vertical&~horizontal).sum()),first=int(after[np.argmax(mask)]) if mask.any() else ''))
        for h in np.flatnonzero(mask):
            breakdown.append(dict(world=w,trial=i+1,k=int(after[h]),yaw=float(yaw[i,h,j]),tip=float(tip[i,h,j]),speed=float(speed[i,h,j]),
                                    left=int(d['feet'][i,h,j,0]),right=int(d['feet'][i,h,j,1])))
write('onset.csv',gaps);write('rates.csv',rates);write('excess.csv',breakdown);write('signals.csv',signals)
print('Verified',len(gaps),'onsets,',len(signals),'paired input-response samples and',len(breakdown),'rate violations')
