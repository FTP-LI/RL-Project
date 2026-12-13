"""Recount paired numeric differences. Never combine runs across experiments."""
import csv,statistics
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/rise-matched-graph'
def read(k):
    with (out/(k+'.csv')).open() as f:return list(csv.DictReader(f))
allrows=read('rotation');order=read('order');stats=read('summary')
assert len(stats)==10 and len(allrows)==896*10 and len(order)==32
for mode in ['original','ordered']:
    data=[x for x in order if x['mode']==mode]
    assert sum(int(x['count']) for x in data)==492
    print(mode,'contact and other changed',*[sum(int(x['changed']) for x in data if x['kind']==kind) for kind in ('contact','other')])
for ms in (4,8,12,16,20):
    misses=[]
    for mode in ('original','ordered'):
        sample=[x for x in allrows if x['mode']==mode and int(x['ms'])==ms]
        d={int(x['world']):float(x['delta']) for x in sample}
        assert len(sample)==896 and set(d)==set(range(896))
        row,=[x for x in stats if x['mode']==mode and int(x['ms'])==ms]
        cases={w for w,v in d.items() if v>2e-5}
        assert len(cases)==int(row['over']) and sum(v>0 for v in d.values())==int(row['any'])
        assert max(d.values())==float(row['max_delta']) and statistics.median(d.values())==float(row['median'])
        misses.append(cases)
    a,b=misses
    print(ms,'ms',len(a),'->',len(b),'removed',len(a-b),'added',len(b-a),'focus',sorted(a & {297,677,439}),sorted(b & {297,677,439}))
