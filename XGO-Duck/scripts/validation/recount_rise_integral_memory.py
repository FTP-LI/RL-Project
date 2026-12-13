"""Recount hit times in the fixed-history leg integral replay."""
from pathlib import Path
import csv
out=Path(__file__).resolve().parents[2]/'records/reports/rise-integral-memory'
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
rows=read(out/'history.csv')
cases=read(out/'summary.csv')
source=read(out.parent/'rise-early-integral/early.csv')
assert len(cases)==30 and len(rows)==len(source)==755
index={(x['role'],x['world'],x['k']):x for x in source}
for case in cases:
    role,w=case['role'],case['world']
    events=[x for x in rows if x['role']==role and x['world']==w]
    assert len(events)==int(case['controls'])
    assert [int(x['clock']) for x in events]==list(range(335,335+len(events)))
    if role!='early-integral':assert float(events[0]['delta'])<=2e-7
    for x in events:
        assert abs(float(index[role,w,x['k']]['peak'])-float(x['measured_peak']))<2e-6
        for key,flag in [('measured_peak','original_hit'),('retained_peak','retained_hit')]:
            v=float(x[key])
            assert 0<=v<=.1200001 and (v>=.1199999)==bool(int(x[flag]))
    for key,flag in [('observed_hit','original_hit'),('replay_hit','retained_hit')]:
        assert next((x['clock'] for x in events if int(x[flag])),'')==case[key]
    assert abs(max(float(x['retained_peak']) for x in events[:17])-float(case['peak_before_352']))<2e-6
    if w in ('297','677'):
        print(role,w,'observed',case['observed_hit'] or '-', 'replay',case['replay_hit'] or '-', 'peak through 351',case['peak_before_352'])
print(len(cases),'paths',len(rows),'samples')
