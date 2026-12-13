"""Recompute tilt return and the signed position error from the archived rows."""
from pathlib import Path
import csv
out=Path(__file__).resolve().parents[2]/'records/reports/rise-outward-turn'
def rows(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
seq=rows('motion.csv')
events=rows('turn.csv')
changes=rows('changes.csv')
assert len(events)==30 and len(seq)==24*81
passed=0;hit=0
for e in events:
    pts=[x for x in seq if (x['role'],x['world'])==(e['role'],e['world'])]
    if not e['entry']:
        assert not pts
        continue
    assert len(pts)==81 and [int(x['offset']) for x in pts]==list(range(81))
    i=next((j for j in range(1,81) if float(pts[j-1]['tilt'])<=15<float(pts[j]['tilt'])),None)
    assert (pts[i]['k'] if i else '')==e['cross']
    if i:
        hit+=1
        assert e['complete']=='0'
        lo=i-1
        while lo>0 and float(pts[lo-1]['tilt'])<=float(pts[lo]['tilt']):lo-=1
        assert pts[lo]['k']==e['low']
        assert int(all(x['left']==x['right']=='1' for x in pts[lo:i+1]))==int(e['both_feet'])
    passed+=int(e['complete'])
for r in changes:
    a,b=[next(x for x in seq if (x['role'],x['world'],x['k'])==(r['role'],r['world'],k)) for k in (r['start'],r['end'])]
    for key in list(r)[5:]:
        assert abs(float(b[key])-float(a[key])-float(r[key]))<1e-6
    if r['world']=='465':
        print(r['role'],'goal change',round(float(r['right_ankle_goal']),4),'actual change',round(float(r['right_ankle_q']),4),
              'final goal minus angle',round(float(b['right_ankle_goal'])-float(b['right_ankle_q']),4))
hits=[]
for e in events:
    if e['cross']:
        x=next(r for r in seq if r['role']==e['role'] and r['world']==e['world'] and r['k']==e['cross'])
        hits.append(float(x['right_ankle_goal'])-float(x['right_ankle_q']))
print('Target below right ankle at crossing',sum(v<0 for v in hits),'of',len(hits))
print('Planned',len(events),'handoffs',len(seq)//81,'crossed',hit,'joint passes',passed)
