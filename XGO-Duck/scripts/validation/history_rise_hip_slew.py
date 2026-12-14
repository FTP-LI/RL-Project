"""Keep every stage's two original controls paired. Cross-stage counts only measure repeatability."""
from pathlib import Path
import csv,json,sys
base=Path(__file__).resolve().parents[2]/'records/reports'
out=base/'rise-hip-slew'
stages=['rise-nominal-resume','rise-early-integral','rise-memory-pair','rise-entry-tilt','rise-entry-wait',out.name]
pairs=[];proofs=set();labels=set();fixed={152,176,223,297,404,428,439,677}
for stage in stages:
    folder=base/stage
    evidence=json.loads((folder/'comparison.json').read_bytes())
    proofs.add(tuple(evidence[k] for k in ('physical','controller','memory')))
    with (folder/'worlds.csv').open() as f:data=list(csv.DictReader(f))
    seen=[]
    for role in ['selected-first','selected-repeat']:
        rows=sorted((r for r in data if r['role']==role),key=lambda v:int(v['world']))
        labels.add(tuple((r['world'],r['requested'],r['actual']) for r in rows))
        assert [int(r['world']) for r in rows]==list(range(896))
        assert {int(r['world']) for r in rows if int(r['fixed'])}==fixed
        for r in rows:
            assert int(r['complete'])==int(r['timely'])*int(r['terminal'])*int(r['roll'])
        seen.append([int(r['complete']) for r in rows])
    assert sorted(w for w in fixed if not any(s[w] for s in seen))==evidence['shared_omissions']
    print(stage,[sum(s) for s in seen],evidence['shared_omissions'])
    for w in sorted(fixed):pairs.append(dict(stage=stage,world=w,first=seen[0][w],repeat=seen[1][w],both_missed=int(not any(s[w] for s in seen))))
assert len(labels)==len(proofs)==1
for w in sorted(fixed):
    ww=[r for r in pairs if r['world']==w]
    print('world',w,'passed',sum(r['first']+r['repeat'] for r in ww),'of 12, jointly missed in',sum(r['both_missed'] for r in ww),'of 6 pairs')
if '--write' in sys.argv:
    with (out/'pairs.csv').open('w',newline='') as f:
        z=csv.DictWriter(f,fieldnames=list(pairs[0]),lineterminator='\n')
        z.writeheader();z.writerows(pairs)
with (out/'pairs.csv').open() as f:assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in pairs]
print('Verified six original pairs with a common physical, controller, path and posture record')
