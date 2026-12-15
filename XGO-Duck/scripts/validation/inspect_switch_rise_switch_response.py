"""Compare synchronized pre-action states, previous motor targets and consecutive gyro increments."""
from pathlib import Path
import numpy as np
import sys, json, csv, hashlib, io
from filter_rise_gyro_fork import selective
from filter_rise_prediction_axes import correct
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-switch-response'
src=out.parent/'rise-gyro-fork'
meta=json.loads((src/'receipt.json').read_bytes())
assert hashlib.sha256((src/'states.npz').read_bytes()).hexdigest()==meta['packet_hash']
names=json.loads((base/'configs/experiments/rise_policy_input.json').read_bytes())['names']
def emit(fn,rows):
    buf=io.StringIO()
    wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
    if '--write' in sys.argv:(out/fn).write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert (out/fn).read_text(encoding='utf8')==buf.getvalue()
with np.load(src/'states.npz') as z:d=dict(z)
pairs=[];samples=[];joints=[]
for w in [677,346]:
    i=meta['worlds'].index(w)
    for k in [*range(353,366),*range(401,412)]:
        n=k-349
        key=dict(world=w,k=k)
        row=dict(**key)
        for field in ['loads','obs','received','motor','q','v']:
            x=d[field][2:4,n,i].astype(float)
            if field=='q':x=x[:,7:]
            if field=='v':x=x[:,6:]
            gap=abs(x[0]-x[1])
            row[field]=float(gap.max())
            if field in ('received','q','v'):row[field+'_joint']=names[gap.argmax()]
        pairs.append(row)
        for j,label in [(2,'half'),(3,'selective')]:
            seq=d['obs'][j,n-2:n+1,i]
            diff=np.diff(seq[:,:3].astype(float),axis=0)
            gaps=np.where(diff[0]*diff[1]>0,abs(diff).min(0),0)
            axis=gaps.argmax()
            ages=d['ages'][j,n-2:n+1,i]
            x,fired=(correct if j==2 else selective)(seq,ages)
            assert fired==d['used'][j,n,i]
            np.testing.assert_array_equal(x,d['sensed'][j,n,i])
            head,left,right=d['loads'][j,n,i]
            pitch=d['v'][j,n,i,4]
            samples.append(dict(**key,role=label,age_w=ages[-1,0],age_g=ages[-1,1],
              axis='xyz'[axis],delta1=diff[0,axis],delta2=diff[1,axis],margin=gaps[axis]-.12,
              used=int(fired),corrected_w=np.linalg.norm(x[:3]-seq[-1,:3]),head=head,left=left,right=right,
              left_touch=int(d['feet'][j,n,i,0]),right_touch=int(d['feet'][j,n,i,1]),
              speed=np.linalg.norm(d['v'][j,n,i,3:6]),pitch_rate=pitch))
            for u,name in enumerate(names):
                joints.append(dict(**key,role=label,joint=name,target=d['received'][j,n,i,u],
                    previous=d['prev'][j,n,i,u],motor=d['motor'][j,n,i,u],q=d['q'][j,n,i,7+u],
                    v=d['v'][j,n,i,6+u],after_q=d['q'][j,n+1,i,7+u],after_v=d['v'][j,n+1,i,6+u]))
assert (len(samples),len(joints))==(96,1344)
emit('before.csv',samples);emit('differences.csv',pairs);emit('joints.csv',joints)
print('Recounted 96 switch and support readings and 1344 joint responses')
