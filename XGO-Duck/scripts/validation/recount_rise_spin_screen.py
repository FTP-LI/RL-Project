"""Predeclared 3-sample confirmation using only the prefix up to each decision."""
from pathlib import Path
import json,csv,sys,numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-spin-screen'
cfg=json.loads((base/'configs/experiments/rise_spin_screen.json').read_bytes())
def rows(f):
    with f.open() as v:return list(csv.DictReader(v))
def check(file,data):
    if '--write' in sys.argv:
        with (out/file).open('w',newline='') as f:
            a=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
            a.writeheader();a.writerows(data)
    assert rows(out/file)==[{k:str(v) for k,v in r.items()} for r in data]
result=[];groups=[]
late="--late" in sys.argv
for stage,start in cfg['sources'].items():
    if '--prior' in sys.argv and stage=='stand-velocity-counts':continue
    src=out.parent/stage
    with np.load(src/'handoff-traces.npz') as z:a=dict(z)
    scores={(r['role'],int(r['world'])):int(r['complete']) for r in rows(src/'focus.csv')}
    events=rows(src/'handoff.csv')
    assert len(events)==30
    for event in events:
        if not event['entry']:continue
        k=int(event['entry']);role=event['role'];w=int(event['world'])
        i=a['roles'].tolist().index(role);j=a['worlds'].tolist().index(w)
        t=k-start;beg=cfg['start'];end=cfg['end']
        assert 0<=t and t+end<len(a['q'][i])
        v=a['v'][i,t:,j,3:6].astype(float)
        q=a['q'][i,t:,j,3:7].astype(float)
        loads=a['bw'][i,t:,j]
        imu=a['sensors'][i,t:,j].astype(float)
        r,x,y,z=(q/np.linalg.norm(q,axis=1)[:,None]).T
        up=np.stack([2*(x*z-r*y),2*(y*z+r*x),1-2*(x*x+y*y)],axis=1)
        assert np.all(np.linalg.norm(imu[:,3:6],axis=1)>.01)
        ground=(up*v).sum(1)
        observed=-(imu[:,3:6]*imu[:,:3]).sum(1)/np.linalg.norm(imu[:,3:6],axis=1)
        head=next((h for h in range(beg,len(loads)) if loads[h,0]>0),None)
        row=dict(stage=stage,role=role,world=w,entry=k,complete=scores[role,w],first_head=k+head if head is not None else '',end=k+len(loads)-1)
        for name,speed in [('truth',ground),('sensed',observed)]:
            for suffix,direction in [('neg',-1),('pos',1)]:
                field=name+'_'+suffix
                hit=None;streak=0
                for h in range(beg,end+1):
                    if loads[h,0]>0:break
                    if late and h<25:continue
                    streak=streak+1 if direction*speed[h]>cfg['threshold'] else 0
                    if streak>=cfg['count'] and min(loads[h,1:])>=cfg['min_load']:
                        hit=h;break
                row[field]=k+hit if hit is not None else ''
                row[field+'_lead_ms']=(head-hit)*20 if hit is not None and head is not None else ''
        result.append(row)
    for field in ('truth_neg','sensed_neg','truth_pos','sensed_pos'):
        for role in ['all',*a['roles'].tolist()]:
            sub=[r for r in result if r['stage']==stage and (role=='all' or role==r['role'])]
            missed=[r for r in sub if not r['complete']]
            passed=[r for r in sub if r['complete']]
            leads=[r[field+'_lead_ms'] for r in missed if r[field+'_lead_ms']!='']
            assert all(y>0 for y in leads)
            item=dict(stage=stage,role=role,signal=field,n=len(sub),failed=len(missed),
                warned=sum(r[field]!='' for r in missed),passed=len(passed),false_alarms=sum(r[field]!='' for r in passed),
                lead_count=len(leads),min_ms=min(leads) if leads else '',median_ms=int(np.median(leads)) if leads else '')
            groups.append(item)
            if role=='all':print(stage,field,item['warned'],'/',len(missed),'false',item['false_alarms'],'/',len(passed),'lead',item['min_ms'],item['median_ms'])
if '--prior' not in sys.argv:
    prefix='late-' if late else ''
    check(prefix+'signals.csv',result);check(prefix+'groups.csv',groups)
    print('Checked',len(result),'transfers in',len(cfg['sources']),'samples,',len(groups),'summaries')
