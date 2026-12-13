"""Public, standard-library replay of the geometric and static checks from the export."""
import csv
from pathlib import Path
from collections import Counter

folder=Path(__file__).resolve().parents[2]/'records/reports/rise-tail-balance'
with (folder/'tail.csv').open() as f:
    rows=list(csv.DictReader(f))
with (folder/'plans.csv').open() as f:
    plans=list(csv.DictReader(f))
assert len(plans)==21 and len(rows)==2445
totals=Counter()
same={}
for p in plans:
    key=(p['role'],p['world'])
    group=p['group']
    subset=[r for r in rows if (r['role'],r['world'])==key and r['group']==group]
    assert [int(r['control']) for r in subset]==list(range(375,375+int(p['tail_controls'])))
    if group=='original':
        same[key]=subset
    if group=='repeat' or not int(p['changed']):
        assert [dict(r,group='original') for r in subset]==same[key]
    good=0
    for r in subset:
        heights=[float(r[k+'_floor_mm']) for k in ['left','right','head']]
        geometry=min(heights)>=-.5 and float(r['margin_mm'])>=0
        # All recorded poses have a feasible unconstrained LP solution.
        torque=float(r['peak_fraction'])<=1+1e-7
        assert geometry==int(r['support_ok']) and torque==int(r['static_ok'])
        good+=int(geometry and torque)
        totals[group,'below_right']+=int(heights[1]<-.5)
        totals[group,'below_left']+=int(heights[0]<-.5)
        totals[group,'static']+=int(torque)
    assert good==int(p['static_and_supported_tail'])
    ok=good==len(subset) and float(p['max_joint_step_rad'])<=.040001
    assert ok==(p['status']=='planned')
    totals[group,'plans']+=int(ok)
assert len(same)==7
for group in ['original','repeat','reserve']:
    print(group, {k:v for (g,k),v in totals.items() if g==group})
