"""Check every lost degree and the first contact mismatch from the public tables."""
from pathlib import Path
import csv
from collections import Counter

folder=Path(__file__).resolve().parents[2]/'records/reports/roll-nominal-pair'
with (folder/'left-turn.csv').open() as fp:
    allcases=list(csv.DictReader(fp))
with (folder/'contacts.csv').open() as fp:
    rows=list(csv.DictReader(fp))
assert len(allcases)==248
for p in allcases:
    lost=sum(float(p[x]) for x in ['window_loss','outside_loss','side_loss'])
    assert abs(float(p['angle'])-lost-float(p['effective']))<1e-6
    assert (float(p['effective'])<330)==(p['stage']=='angle')
times=[]
for w in ['85','140','450','649']:
    a,b=[[r for r in rows if r['world']==w and r['role']==role] for role in ['selected-first','selected-repeat']]
    for seq in (a,b):
        score=0.
        for k,r in enumerate(seq,600):
            assert int(r['k'])==k
            delta=float(r['pitch_delta_deg'])
            loss=max(0,delta)*(1-int(r['ground']))
            assert abs(loss-float(r['missed_deg']))<1e-6
            score+=delta-loss-float(r['side_deg'])
            assert abs(score-float(r['effective_deg']))<1e-6
        p=next(p for p in allcases if p['world']==w and p['role']==seq[0]['role'])
        assert abs(score-float(p['effective']))<1e-6
    i=next(i for i,(x,y) in enumerate(zip(a,b)) if x['ground']!=y['ground'])
    assert a[i]['ground']=='0' and b[i]['head']=='1' and b[i]['left']==b[i]['right']=='0'
    times.append(600+i)
    print(w,600+i,*(round(float(v[-1]['effective_deg']),3) for v in (a,b)))
assert times==[625,623,624,624]
print('First differences',times,'left-turn entries',len(allcases),Counter(t['stage'] for t in allcases))
