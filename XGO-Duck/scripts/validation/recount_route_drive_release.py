"""Recount release timings and outcomes from the public evidence."""
from pathlib import Path
import csv
from collections import Counter
out=Path(__file__).resolve().parents[2]/'records/reports/route-drive-release'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
table=read('summary.csv')
trace=read('trace.csv')
release=read('releases.csv')
assert len(table)==3 and len(trace)==75 and len(release)==2688
base={r['world']:r['pose'] for r in release if r['arm']=='reference'}
assert len(base)==896
for s in table:
    arm=s['arm']
    t=[r for r in trace if r['arm']==arm]
    assert [int(r['interval']) for r in t]==list(range(496,521))
    lag=int(s['delay_ms'])//4
    assert lag==(2 if arm=='lag' else 1)
    assert int(s['samples'])==(25-lag)*896*14
    for u,v in zip(t,t[lag:]):
        assert u['command']==v['received']
        if u['changed_requests']:assert u['changed_requests']==v['changed_outputs']
    assert all(int(r['changed_outputs'])==0 for r in t[5:5+lag])
    assert int(t[5+lag]['changed_outputs'])==int(t[5]['changed_requests'])==12544
    assert int(t[5+lag]['interval'])==int(s['observed_first_interval'])
    assert max(float(r['max_residual']) for r in t)<1e-6
    worlds=[r for r in release if r['arm']==arm]
    assert set(base)=={r['world'] for r in worlds} and len(worlds)==896
    counts=Counter(r['pose'] for r in worlds)
    for p,n in counts.items():assert n==int(s[p])
    print(arm,'delay',4*lag,'ms','different releases',sum(r['pose']!=base[r['world']] for r in worlds),
          'at 7V',sum(float(r['min_supply'])==7 for r in worlds))
print('Checked',len(trace),'interval summaries and',len(release),'release rows')
