"""Recompute matched population counts, response and gates from public rows."""
from pathlib import Path
import csv
import json
from statistics import mean

root=Path(__file__).resolve().parents[2]
folder=root/'records/reports/roll-nominal-hip'
control=folder.with_name('roll-nominal-load')
def rows(parent,name):
    with (parent/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
plan=json.loads((root/'configs/experiments/roll_nominal_hip.json').read_bytes())
groups=['stand','forward','backward','turn-left','turn-right','strafe-left','strafe-right']
all_results=[]
same=None
for parent in (control,folder):
    arms=rows(parent,'admission')
    paired=[]
    for arm in arms:
        seq=[r for r in rows(parent,'hip') if r['arm']==arm['arm']]
        ids={int(r['world']) for r in seq}
        if same is None:same=ids
        assert len(seq)==len(ids)==int(arm['entered'])==890 and ids==same
        ready={int(r['world']) for r in seq if int(r['ready'])}
        assert len(ready)==int(arm['ready'])
        for group in groups:
            assert sum(int(r['ready']) for r in seq if r['command']==group)==int(arm[group])
        paired.append(ready)
        values=(mean(float(r['hip622']) for r in seq),mean(int(r['weak_ms']) for r in seq),
            sum(int(r['missing']) for r in seq))
        print(arm['arm'],round(values[0],6),round(values[1],4),values[2],len(ready),min(int(arm[k]) for k in groups))
        all_results.append(values)
    total=sum(map(len,paired))
    delta=len(paired[0]^paired[1])
    print('both',len(paired[0]&paired[1]),'total',total,'different',delta)
    if parent==control:
        assert total==plan['min_paired_ready'] and delta==plan['max_discordant']
gate=total>=plan['min_paired_ready'] and delta<=plan['max_discordant'] and all(
    int(arm['landed'])>=plan['minimum_roll'] and min(int(arm[g]) for g in groups)>=plan['minimum_group'] for arm in arms)
path=all(c[0]>b[0] and c[1]<b[1] and c[2]<b[2] for b,c in zip(all_results[:2],all_results[2:]))
print('Admission gate',gate,'hip / load / missing improvements in both',path)
