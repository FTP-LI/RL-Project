"""Read the six development trials from the previously checked packet archive."""
from pathlib import Path
import csv,json,sys,numpy as np,hashlib
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-knee-height'
inputs=json.loads((base/'configs/experiments/rise_knee_height.json').read_bytes())['inputs']
for name,h in inputs.items():
    data=(base/name).read_bytes()
    assert hashlib.sha256(data if name.endswith('.npz') else data.replace(b'\r\n',b'\n')).hexdigest()==h,name
def rows(filename):
    with filename.open() as f:return list(csv.DictReader(f))
def check(file,items):
    if '--write' in sys.argv:
        with (out/file).open('w',newline='') as h:
            wr=csv.DictWriter(h,fieldnames=list(items[0]),lineterminator='\n')
            wr.writeheader();wr.writerows(items)
    assert rows(out/file)==[{k:str(v) for k,v in row.items()} for row in items]
def scan(target):
    # Positive means a deeper bend. The right knee has the opposite encoder sign.
    changes=np.diff(target,axis=0)
    direction=0;streak=0;first='';max_run=0;leg=''
    for n in range(8,25):
        x,y=changes[n-1]
        mark=1 if x>=.03998 and y<=-.03998 else -1 if x<=-.03998 and y>=.03998 else 0
        streak=streak+1 if mark and mark==direction else int(bool(mark))
        direction=mark
        if streak==3 and first=='':
            first=n;leg='left' if mark==1 else 'right'
        max_run=max(max_run,streak)
    return first,leg,max_run
hist=[]
old=out.parent/'rise-return-axes'
conf=json.loads((base/'configs/experiments/rise_return_axes.json').read_bytes())
assert [conf['joint_names'][i] for i in (3,12)]==['left_knee','right_knee']
with np.load(old/'paths.npz') as z:
    for row in rows(old/'screen.csv'):
        i=conf['stages'].index(row['stage'])*2+conf['branches'].index(row['role'])
        j=conf['worlds'].index(int(row['world']));t=int(row['entry'])-329
        u=z['actual'][i,t:t+25,j][:,[3,12]]*[1.,-1.]
        assert u.shape==(25,2)
        h,leg,longest=scan(u)
        hist.append({k:row[k] for k in ('stage','role','world','entry','complete')}|dict(first_three=h,bending=leg,longest=longest))
assert len(hist)==36
check('history.csv',hist)
for status in ('0','1'):
    subset=[x for x in hist if x['complete']==status]
    print('Complete',status,'with 3 consecutive offsets',sum(x['first_three']!='' for x in subset),'/',len(subset))
src=out.parent/'rise-blend-ramp'
summary=[];ticks=[]
with np.load(src/'handoff-traces.npz') as z:
    for event in rows(src/'events.csv'):
        i=z['roles'].tolist().index(event['role']);j=z['worlds'].tolist().index(int(event['world']))
        k=int(event['entry']);t=k-341
        q=z['q'][i,:,j].astype(float);v=z['v'][i,:,j].astype(float)
        u=z['u'][i,:,j][:,[3,12]]*[1.,-1.];b=z['bw'][i,:,j]
        theta=q[:,[10,19]]*[1.,-1.]
        hit,leg,longest=scan(u[t:t+25])
        r=dict(role=event['role'],world=event['world'],entry=k)
        summary.append(dict(**r,first_three=hit,bending=leg,longest=longest,
             bend_40=round(float(sum(theta[t+2]-theta[t])),6),
             height_40=round(float(1000*(q[t+2,2]-q[t,2])),6),
             head_40=int(b[t+1:t+3,0].max()>0),stable=event['good'],complete=event['complete']))
        for h in range(-2,51):
            n=t+h
            values=[*u[n],sum(u[n]),*theta[n],sum(theta[n]),(q[n,2]-q[t,2])*1000,*b[n],*v[n,3:6]]
            keys='target_l target_r target_sum measured_l measured_r measured_sum dz_mm head left right wx wy wz'.split()
            ticks.append(dict(**r,k=k+h,h=h,**{key:round(float(val),6) for key,val in zip(keys,values,strict=True)}))
assert len(summary)==24
check('events.csv',summary);check('ticks.csv',ticks)
print('Verified',len(hist),'historical controls,',len(summary),'transfers and',len(ticks),'aligned steps')
