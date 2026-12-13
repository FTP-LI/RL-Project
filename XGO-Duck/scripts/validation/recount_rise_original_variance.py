"""Check the six original passes and transition evidence with standard Python."""
import csv,json
from pathlib import Path
from collections import Counter
out=Path(__file__).resolve().parents[2]/'records/reports/rise-original-variance'
cfg=json.loads((out.parents[2]/'configs/experiments/rise_original_variance.json').read_bytes())
def read(f):
    with f.open() as src:return list(csv.DictReader(src))
fixed=cfg['fixed'];total=Counter()
proofs=set();assignments=set()
for name in cfg['groups']:
    base=out.parent/name
    info=json.loads((base/'comparison.json').read_bytes())
    proofs.add(tuple(info[k] for k in ['physical','controller','memory']))
    rows=read(base/'worlds.csv')
    failures=[]
    for role in cfg['arms']:
        arm=sorted((r for r in rows if r['role']==role),key=lambda x:int(x['world']))
        assert len(arm)==896 and [int(x['world']) for x in arm]==list(range(896))
        assignments.add(tuple((x['requested'],x['actual']) for x in arm))
        assert [i for i,x in enumerate(arm) if int(x['fixed'])]==fixed
        assert all(int(x['complete'])==int(x['timely'])*int(x['terminal'])*int(x['roll']) for x in arm)
        failures.append({w for w in fixed if arm[w]['complete']=='0'})
        total.update(set(fixed)-failures[-1])
    shared=sorted(set.intersection(*failures))
    assert shared==info['shared_omissions']
    print(name,sorted(failures[0]),sorted(failures[1]),'maximum recoverable',shared)
assert len(proofs)==len(assignments)==1
print('passes / 6:',[(w,total[w]) for w in fixed])
events=read(out/'first.csv');samples=read(out/'samples.csv')
assert len(events)==len({(x['group'],x['world'],x['signal']) for x in events})==120
for x in events:
    a=[v for v in samples if all(v[k]==x[k] for k in ['group','world','signal'])]
    for k,v in [('first',0),('over',cfg['tolerance'])]:
        assert next((y['k'] for y in a if float(y['delta'])>v),'')==x[k]
    if x['group']=='rise-memory-pair' and x['world'] in ['297','677']:
        print(x['world'],x['signal'],x['first'],x['over'])
print('Same state, controller, path memory and assignments in all three pairs')
