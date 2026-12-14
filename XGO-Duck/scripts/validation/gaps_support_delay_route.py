"""Recount all losses before the turn command and decompose each sampled roll peak."""
from pathlib import Path
import numpy as np
import csv,sys
out=Path(__file__).resolve().parents[2]/'records/reports/support-delay-route'
def rows(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
def emit(name,items):
    if '--write' in sys.argv:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
            w.writeheader();w.writerows(items)
    for a,b in zip(rows(name),items,strict=True):
        for k,v in b.items():assert a[k]==str(v),(a,b)
world=rows('worlds.csv');roll=rows('roll.csv');angles=rows('angles.csv')
orig=[x for x in rows('../accepted-route-nominal/worlds.csv') if float(x['friction'])==1]
assert len(world)==len(roll)==len(orig)==1792
peaks=[];cases=[];gates=[]
for role in ['selected-first','selected-repeat']:
    def subset(data):return {int(x['world']):x for x in data if x['role']==role}
    pool=subset(world);history=subset(orig);details=subset(roll)
    assert set(pool)==set(history)==set(details)==set(range(896))
    for w,z in pool.items():
        old=history[w]
        assert all(z[k]==old[k] for k in ['command','requested'])
        if z['command']!='turn-left':continue
        y=details[w]
        if y['stage']!='ready' or z['eligible']!='1' or old['eligible']!='1' or z['complete']=='0':
            cases.append(dict(role=role,world=w,actual=z['actual'],original_actual=old['actual'],original_admitted=old['admitted'],original_eligible=old['eligible'],original_complete=old['complete'],
              stable=z['stable_frames'],roll_stage=y['stage'],peak=y['peak_deg'],admitted=z['admitted'],eligible=z['eligible'],command_ok=z['command_ok'],complete=z['complete']))
    for name in sorted({z['command'] for z in pool.values()}):
        ids=[w for w,z in pool.items() if z['command']==name]
        counts={k:sum(int(pool[w][k]) for w in ids) for k in ['rise','roll_entry','admitted','eligible']}
        stages={k:sum(details[w]['stage']==k for w in ids) for k in ('rise','angle','head-or-orientation','landing','return','ready')}
        assert sum(stages.values())==len(ids)==128 and counts['admitted']<=stages['ready']
        row=dict(role=role,command=name,hold=counts['rise'],roll_entry=counts['roll_entry'],**stages,admitted=counts['admitted'],eligible=counts['eligible'],
          full=sum(int(pool[w]['complete']) for w in ids) if pool[ids[0]]['complete'] else '')
        gates.append(row)
        if name=='turn-left':print(*row.values())
    for w in sorted({int(z['world']) for z in angles if z['role']==role}):
        path=[x for x in angles if x['role']==role and int(x['world'])==w]
        p=path[-1]
        gap=sum(float(x['no_contact']) for x in path)
        side=sum(float(x['side']) for x in path)
        assert abs(float(p['angle'])-gap-side-float(p['effective']))<1e-4
        peaks.append(dict(role=role,world=w,peak=p['k'],geometric=p['angle'],effective=p['effective'],air=round(gap,5),side=round(side,5),
          missing=' '.join(x['k'] for x in path if float(x['no_contact'])>0),stage=details[w]['stage']))
emit('admission.csv',gates);emit('left.csv',cases);emit('peaks.csv',peaks)
print('Verified 14 group admissions and',len(peaks),'angle decompositions')
