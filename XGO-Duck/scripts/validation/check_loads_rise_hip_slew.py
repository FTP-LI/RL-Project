"""Check the four-step rule and foot loads from the public records, using the original readiness flag."""
from pathlib import Path
import csv
from collections import defaultdict
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-hip-slew'
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
by=defaultdict(list)
for r in read('loads.csv'):by[r['role'],int(r['world'])].append(r)
checks=read('entry_check.csv')
assert len(by)==len(checks)
for r in checks:
    w=int(r['world']);role=r['role']
    data=by[role,w];steps=[int(z['k']) for z in data]
    assert len(steps)==int(r['n']) and steps==list(range(steps[0],steps[-1]+1))
    assert all(min(float(z[k]) for k in ['head_bw','left_bw','right_bw'])>=-1e-6 for z in data)
    if r['first']:
        first=int(r['first'])
        valid=[int(z['k']) for z in data if int(z['ready'])]
        assert first in valid
        ready=next((k for k in valid if k>=first+(4 if role in ['entry-wait','hip-slew'] else 0)),None)
        entry=int(r['entry']) if r['entry'] else None
        assert ready==entry
        if entry is not None:
            row=data[steps.index(entry)]
            assert min(float(row[j]) for j in ['left_bw','right_bw'])>=.1
            assert row['head_contact']=='0' and float(row['observed_tilt'])<=19.0001
            assert float(row['height_m'])>=.11916 and float(row['observed_speed'])<=1.00001
            if w in [297,439,677]:print(role,w,first,entry,'wait_ms',(entry-first)*20)
print('Verified',len(by),'paths and',sum(map(len,by.values())),'load readings')
