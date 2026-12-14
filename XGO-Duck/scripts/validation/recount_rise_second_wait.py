"""Find the limiting gate at each second wait using the unchanged native trajectories."""
from pathlib import Path
import json,hashlib,csv,sys,numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-second-wait'
cfg=json.loads((base/'configs/experiments/rise_second_wait.json').read_bytes())
for p,h in cfg['sources'].items():
    data=(base/p).read_bytes()
    assert hashlib.sha256(data if p.endswith('.npz') else data.replace(b'\r\n',b'\n')).hexdigest()==h
with np.load(out.parent/'stand-package-rise/observations.npz') as z:d=dict(z)
with (out.parent/'rise-restore-steps/focus.csv').open() as f:
    score={(x['role'],int(x['world'])):x for x in csv.DictReader(f)}
rows=[];summary=[]
for i,w in enumerate(d['world']):
    role=d['role'][i];r=score[role,w]
    clock=d['clock'][i];v=abs(d['v'][i,:,6:])
    start=next(t for t in range(1,len(clock)) if clock[t-1]+1>=352)
    end=next(t for t in range(start,len(clock)) if clock[t]>=375)
    hits=[];path=d['path'][i]
    for t in range(start,end+3):
        c=clock[t-1]+1
        peak=int(v[t].argmax());speed=v[t,peak];L,R=d['feet'][i,t]
        flat=c<375 and abs(path[c-180:200]-path[199]).max()<1e-7
        ready=bool(flat and speed<=.10 and min(L,R)>=.10)
        if ready:hits.append(t)
        rows.append(dict(role=role,world=w,step=t+300,prior_clock=c,flat=int(flat),left=L,right=R,
            fastest=cfg['names'][peak],speed=speed,ready=int(ready),clock=clock[t],offset=t-end))
    assert clock[end]==375 and (hits==[end] or (not hits and clock[end-1]==374))
    if not hits:continue
    summary.append(dict(role=role,world=w,first=start+300,release=end+300,held=end-start,prior=clock[end-1]+1,
           last_joint=cfg['names'][int(v[end-1].argmax())] if end!=start else '',
           last_speed=v[end-1].max() if end!=start else '',speed=v[end].max(),next_speed=v[end+1].max(),
           next_over=int(v[end+1].max()>.10),entry=d['entry'][i],hold=r['stable_controls'],complete=r['complete']))
for name,items in [('gates.csv',rows),('summary.csv',summary)]:
    dest=out/name
    if '--write' in sys.argv:
        with dest.open('w',newline='') as f:
            a=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n');a.writeheader();a.writerows(items)
    with dest.open() as f:
        seen=list(csv.DictReader(f))
    assert seen==[{k:str(v) for k,v in r.items()} for r in items]
valid=[r for r in rows if r['offset']<=0 and r['prior_clock']<375]
print('At gate',len(valid),'not flat',sum(not r['flat'] for r in valid),'unloaded',sum(min(r['left'],r['right'])<.10 for r in valid),'fast',sum(r['speed']>.10 for r in valid))
for n in range(2):
    group=[r for r in summary if r['next_over']==n]
    print('Next above',n,'completed',sum(int(r['complete']) for r in group),'of',len(group))
print('Verified',len(summary),'releases and',len(valid),'eligible-window observations')
