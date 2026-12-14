"""Rebuild the original 150-step score and distinguish post-entry rebounds."""
from pathlib import Path
import numpy as np
import hashlib,csv,json,sys
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-late-window'
cfg=json.loads((base/'configs/experiments/rise_late_window.json').read_bytes())
for f,h in cfg['sources'].items():
    assert hashlib.sha256((base/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h,f
with np.load(out/'fixed.npz') as z:data=dict(z)
def table(f):
    with f.open() as h:return list(csv.DictReader(h))
aligned=[];rows=[];proofs=set();labels=set()
for idx,(stage,role) in enumerate((x,y) for x in cfg['stages'] for y in cfg['branches']):
    a={k:v[idx] for k,v in data.items()}
    k=a['k'];np.testing.assert_array_equal(k,np.arange(101,601))
    folder=out.parent/stage
    meta=json.loads((folder/'comparison.json').read_bytes())
    proofs.add(tuple(meta[t] for t in ['physical','controller','memory']))
    refs={int(r['world']):r for r in table(folder/'worlds.csv') if r['role']==role and int(r['fixed'])==1}
    labels.add(tuple((w,refs[w]['requested'],refs[w]['actual']) for w in sorted(refs)))
    assert sorted(refs)==cfg['worlds']
    tilt=np.degrees(np.arccos((1-2*(a['quat'][:,:,1:3].astype(float)**2).sum(2)).clip(-1,1)))
    vel=np.linalg.norm(a['rate'],axis=2)
    ok=dict(tilt=tilt<=15,speed=vel<=1,height=abs(a['height']-.139158)<=.02,
            left=a['feet'][:,:,0],right=a['feet'][:,:,1],active=a['active'],joint=a['joint'])
    good=np.logical_and.reduce(list(ok.values()))
    hold=(k>=401)&(k<=550)
    scores=np.vstack([np.zeros(len(refs),int),np.cumsum(good[:450],axis=0)])
    timely=((scores[150:]-scores[:-150])==150).any(0)
    terminal=good[hold].all(0)
    roll=(a['mode'][-1]==1)&(a['phase'][-1]==1)
    complete=timely&terminal&roll
    for i,w in enumerate(cfg['worlds']):
        record=refs[w]
        result=dict(timely=int(timely[i]),terminal=int(terminal[i]),roll=int(roll[i]),complete=int(complete[i]))
        for name,x in result.items():assert x==int(record[name]),(stage,role,w,name)
        entry=int(record['entry']) if record['entry'] else None
        first=entry or 335
        span=(k>=first)&(k<=550)
        speed=vel[:,i]
        late=k[span&(speed>1)]
        # Descriptive only. Mark renewed overspeed after at least ten consecutive qualifying speed samples.
        runs=0;bounce=[]
        for step,v in zip(k[span],speed[span]):
            if v<=1:runs+=1
            else:
                if runs>=10:bounce.append(int(step))
                runs=0
        peak=np.argmax(np.where(span,speed,-np.inf))
        bad=k[hold&~good[:,i]]
        row=dict(stage=stage,role=role,world=w,requested=record['requested'],actual=record['actual'],
             entry=entry,available=401-entry if entry is not None else None,**result,
             scored_misses=len(bad),first_miss=int(bad[0]) if len(bad) else None,last_miss=int(bad[-1]) if len(bad) else None,
             speed_401=float(speed[300]),speed_402=float(speed[301]),
             peak_k=int(k[peak]),peak=float(speed[peak]),first_rebound=bounce[0] if bounce else None,
             last_fast=int(late[-1]) if len(late) else None,after_entry=int(late[-1]-entry) if entry and len(late) else None,
             **{'miss_'+name:int(np.sum(hold&~x[:,i].astype(bool))) for name,x in ok.items()})
        row.update(first_tilt_miss=next((int(z) for z in k[hold&~ok['tilt'][:,i]]),None),
            first_left_miss=next((int(z) for z in k[hold&~ok['left'][:,i]]),None),
            first_right_miss=next((int(z) for z in k[hold&~ok['right'][:,i]]),None),
            tilt_at_entry=float(tilt[entry-101,i]) if entry else None,
            tilt_300ms=float(tilt[entry-101+15,i]) if entry else None,
            within_15_by_100ms=int(tilt[entry-101:entry-101+6,i].min()<=15) if entry else None)
        rows.append(row)
        if stage=='rise-hip-slew' and w==677:
            for u,step in enumerate(k):
                if 335<=step<=550:
                    aligned.append(dict(role=role,k=int(step),ms_from_entry=int(step-entry)*20,tilt_deg=float(tilt[u,i]),
                        speed=float(speed[u]),height_mm=float(a['height'][u,i])*1000,left=int(ok['left'][u,i]),
                        right=int(ok['right'][u,i]),all_conditions=int(good[u,i]),in_score=int(hold[u])))
assert len(proofs)==len(labels)==1 and len(rows)==96
for file,items in [(out/'windows.csv',rows),(out/'pair-677.csv',aligned)]:
    if '--write' in sys.argv:
        with file.open('w',newline='') as h:
            wr=csv.DictWriter(h,fieldnames=list(items[0]),lineterminator='\n');wr.writeheader();wr.writerows(items)
    seen=table(file)
    assert len(seen)==len(items)
    for x,y in zip(items,seen):
        for key,u in x.items():
            if u is None:assert y[key]==''
            elif isinstance(u,str):assert y[key]==u
            else:assert abs(float(y[key])-u)<1e-5
for w in cfg['worlds']:
    s=[x for x in rows if x['world']==w]
    print(w,'complete',sum(x['complete'] for x in s),'of 12, missed controls',sum(x['scored_misses'] for x in s))
print('Verified 96 fixed traces, 14400 terminal samples and 96 roll admission decisions')

for key in ('passed','tilt','other'):
    subset=[x for x in rows if x['entry'] and ('passed' if x['complete'] else 'tilt' if x['miss_tilt'] else 'other')==key]
    print(key,len(subset),'within 15 deg by 100 ms',sum(x['within_15_by_100ms'] for x in subset),'roll',sum(x['roll'] for x in subset),
          'median inclination, 300 ms',round(float(np.median([x['tilt_300ms'] for x in subset])),3))
