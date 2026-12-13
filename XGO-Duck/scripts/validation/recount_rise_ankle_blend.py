"""Verify the ankle limiter, output intervals and aligned handoffs with Python alone."""
from pathlib import Path
import csv,math
from collections import defaultdict
out=Path(__file__).resolve().parents[2]/'records/reports/rise-ankle-blend'
groups=defaultdict(list)
with (out/'ankle.csv').open(encoding='utf-8') as f:
    for row in csv.DictReader(f):
        groups[int(row['world']),row.pop('role')].append({k:float(v) for k,v in row.items()})
eps=2e-5
full=mixed=0
assert len(groups)==24
for key,rows in groups.items():
    assert len(rows)==61
    for t,r in enumerate(rows):
        assert t==r['offset']==r['k']-rows[0]['entry']
        raw,prev,now=r['raw'],r['previous'],r['target']
        if t:assert abs(prev-rows[t-1]['target'])<eps
        lim=math.pi/2
        def limit(y):
            return min(prev+.04,max(prev-.04,min(lim,max(-lim,y))))
        a=min(1,(t+1)/25)
        assert abs(a-r['weight'])<eps and abs(limit(raw)-r['stand_only'])<eps
        for field,x in [('low',-lim),('high',lim)]:
            assert abs(limit((1-a)*limit(x)+a*raw)-r[field])<eps
        assert r['low']-eps<=now<=r['high']+eps
        assert abs(now-prev)<=.04+eps
        changed=abs(limit(raw)-now)>eps
        assert changed==bool(r['mixed_difference'])
        if a==1:
            full+=1
            assert not changed
        mixed+=changed
assert full==888 and mixed==100
print('24 handoffs | 1464 samples | 888 full-weight matches | 100/576 mixed commands differ')
for w,t in [(465,14),(465,17),(167,31),(167,32)]:
    for role in ('selected-first','selected-repeat','early-integral'):
        r=groups[w,role][t]
        print(w,role,'t',t,'k',int(r['k']),'raw, previous, limited, sent, angle:',*(round(r[k],4) for k in ('raw','previous','stand_only','target','angle')))
