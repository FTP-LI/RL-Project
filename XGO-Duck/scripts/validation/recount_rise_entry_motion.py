"""Independent checks of event times and angular velocities, standard library only."""
from pathlib import Path
import csv,math
out=Path(__file__).resolve().parents[2]/'records/reports/rise-entry-motion'
def rows(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
timing,frames,start=[rows(k+'.csv') for k in ['timing','motion','initial']]
assert (len(timing),len(frames),len(start))==(24,2664,30)
assert len({(x['world'],x['role']) for x in timing})==24
for x in timing:
    take=lambda r:r['role']==x['role'] and r['world']==x['world']
    group=list(filter(take,frames))
    assert [int(r['offset']) for r in group]==list(range(-10,101))
    assert int(x['budget'])==401-int(x['entry'])
    for r in group:
        assert int(r['k'])==int(x['entry'])+int(r['offset'])
        assert abs(math.hypot(*(float(r[k]) for k in ['wx','wy','wz']))-float(r['speed']))<1e-6
    a=[float(r['speed']) for r in group[10:]]
    assert str(next((j for j in range(100,-1,-1) if a[j]>1),''))==x['last']
    assert str(next((j for j in range(92) if max(a[j:j+10])<=1),''))==x['first_ten']
    assert int(x['excess'])>=sum(v>1 for v in a[int(x['budget']):])
    if x['complete']=='1':assert x['excess']=='0'
    if x['role']=='early-integral' and x['world'] in ('297','677','465','167'):
        print(x['world'],'entry',x['entry'],'budget',x['budget'],'first ten',x['first_ten'],'last in 0..100',x['last'],'over 401..550',x['excess'])
print('24 handoffs, 2664 frames checked')
