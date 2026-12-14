"""Verify the six original traces and recompute the 18 entry windows."""
import csv,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-hold-alignment'
cfg=json.loads((root/'configs/experiments/rise_hold_alignment.json').read_bytes())
with np.load(out/'excerpt.npz') as z:x=dict(z)
vel=x['angular_velocity']
tilt=np.degrees(np.arccos((1-2*(x['qpos'][...,4:6].astype(float)**2).sum(-1)).clip(-1,1)))
rate=np.linalg.norm(vel,axis=-1)
valid=(tilt<=15)&(rate<=1)&x['original_feet'].all(-1)&x['joint_envelope_ok']&x['active']&(abs(x['height']-.139158)<=.02)
terminal=valid[:,225:375].all(1)
roll=(x['mode'][:,-1]==1)&(x['roll_phase'][:,-1]==1)
assert np.array_equal(x['terminal'],terminal) and np.array_equal(x['roll'],roll)
assert np.array_equal(x['complete'],terminal&roll&x['timely'].astype(bool))
def make(name,rows):
    import sys,io
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    if '--generate' in sys.argv:(out/name).write_bytes(buf.getvalue().encode())
    else:assert (out/name).read_text()==buf.getvalue()
a=[];b=[]
for j,w in enumerate(cfg['focus']):
    for i,name in enumerate(cfg['groups']):
        m=2*i
        d=np.abs(vel[m,:125,j]-vel[m+1,:125,j]).max(1)
        t=int(d.argmax())
        feet=x['fresh'][m:m+2,t,j,2:4]
        head=x['fresh'][m:m+2,t,j,1]
        cmd=x['command'][m:m+2,:,j]
        when=175+int(np.flatnonzero(abs(cmd[0]-cmd[1]).max(1)>2e-5)[0])
        b.append(dict(world=w,group=name,first_command_over=when,k=t+176,peak=float(d[t]),head_a=int(head[0]),head_b=int(head[1]),feet_a=int(feet[0].sum()),feet_b=int(feet[1].sum())))
    for key in ['original_rate','ordered_rate']:
        d=x[key][:,j]
        b.append(dict(world=w,group=key,k=176+int(d.argmax()),peak=float(d.max()),head_a='',head_b='',feet_a='',feet_b=''))
    for u in range(6):
        k=int(x['entry'][u,j]);t=k-176
        v=tilt[u,t:t+25,j]
        ix=np.flatnonzero(v<=15)
        bad=np.flatnonzero(~valid[u,225:375,j])
        a.append(dict(world=w,group=cfg['groups'][u//2],role=cfg['arms'][u%2],entry=k,angle=round(v[0],5),
             increase=round(v.max()-v[0],5),first_in_15=int(ix[0]) if ix.size else '',bad=len(bad),
             bad_rate=int((rate[u,225:375,j]>1).sum()),first_bad=int(bad[0]+401) if bad.size else '',
             complete=x['complete'][u,j]))
make('entry.csv',a);make('peaks.csv',b)
print('Verified',len(a),'entry windows and',len(b),'peaks, passes',int(x['complete'].sum()))
