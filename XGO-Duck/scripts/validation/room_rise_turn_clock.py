"""Find the first feasible command from archived feedback without changing physics."""
from pathlib import Path
import csv,json,hashlib,sys
import numpy as np
from preview_rise_right_pitch_response import room,support,rate
out=Path(__file__).resolve().parents[2]/'records/reports/rise-turn-clock'
meta=json.loads((out/'receipt.json').read_bytes())
assert meta['packet_hash']==hashlib.sha256((out/'states.npz').read_bytes()).hexdigest()
i=meta['worlds'].index(297)
with np.load(out.parent/'rise-pitch-fork'/'states.npz') as z:limits=z['limits'][11]
with np.load(out/'states.npz') as z:data=dict(z)
rows=[]
for key,trial in meta['scenes'].items():
    level=-.6 if key.endswith('standard') else .3
    armed=False;first=None;feasible=None;last=None
    for j in range(35):
        est=rate(data[key+'_obs'][j,i]);armed|=est>1.
        if not (armed and est<level and support(data[key+'_head'][j,i],data[key+'_loads'][j,i])):continue
        old=float(data[key+'_prev'][j,i,11]);cmd=float(data[key+'_proposed'][j,i,11])
        slack=room(old,cmd,limits)[0]
        if first is None:first=j+385
        if slack>=.02:feasible=j+385
        sent=float(data[key+'_received'][j,i,11])
        rows.append(dict(scene=key,k=j+385,estimated=est,previous=old,proposed=cmd,room=slack,actual=sent,changed=int(abs(sent-cmd)>2e-5)))
        if feasible is not None:break
    if key.endswith(('standard','advance')):
        assert first==trial['crossed'] and trial['fired']==(first if first==feasible else None)
    if key.endswith('advance'):print(key,first,trial['fired'],feasible)
p=out/'room.csv'
if '--write' in sys.argv:
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
with p.open() as f:
    for x,y in zip(rows,csv.DictReader(f),strict=True):
        for k,v in x.items():
            if isinstance(v,str):assert v==y[k]
            else:assert abs(v-float(y[k]))<1e-7
print('Verified',len(rows),'eligible observations including limited commands')
