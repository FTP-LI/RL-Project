"""Recount individual progress and the original four-pose gates with standard Python."""
from pathlib import Path
import csv,json
from collections import Counter

root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-memory-pair'
def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))

proof=json.loads((out/'comparison.json').read_bytes())
rows=read('worlds.csv')
groups=read('postures.csv')
fixed={152,176,223,297,404,428,439,677}
arms=['selected-first','selected-repeat','memory-90']
assert len(rows)==896*3 and len(groups)==24
passed=[]
changed=set()
early=read('early.csv')
for row in early:
    assert abs(float(row['received'])-float(row['command']))<2e-5
    if int(row['effective']):
        assert row['role']==arms[-1] and int(row['enabled']) and float(row['gain'])==.10 and float(row['retain'])==.9 and int(row['clock'])>335
        assert abs(float(row['normal'])-float(row['received']))>2e-5 and float(row['delta'])>2e-5
        changed.add(int(row['world']))
for w in ('297','677'):
    for role in arms:
        seq=[r for r in early if r['world']==w and r['role']==role]
        print(w,role,'max integral',round(max(float(r['peak']) for r in seq),5),'capped steps',sum(int(r['cap']) for r in seq))
assert all(float(r['gain'])==.1 and float(r['retain'])==(.9 if r['role']==arms[-1] else 1.) for r in early)
assert all(float(r['delta'])<=2e-7 for r in early if r['clock']=='335')
for arm in arms:
    sample=[r for r in rows if r['role']==arm]
    assert len(sample)==896 and {int(r['world']) for r in sample}==set(range(896))
    assert {int(r['world']) for r in sample if int(r['fixed'])}==fixed
    for r in sample:
        assert int(r['complete'])==int(r['timely'])*int(r['terminal'])*int(r['roll'])
    passed.append({int(r['world']) for r in sample if int(r['complete'])})
    for g in [g for g in groups if g['role']==arm]:
        subset=[r for r in sample if r[g['basis']]==g['pose']]
        assert len(subset)==int(g['total'])
        for key in ['timely','terminal','roll','complete']:
            assert sum(int(r[key]) for r in subset)==int(g[key])
    print(arm,len(passed[-1]),'missed fixed',sorted(fixed-passed[-1]))
loss=[]
for row in groups:
    if row['role']!=arms[-1]:continue
    e=[int(r['timely']) for r in groups if (r['pose'],r['basis'])==(row['pose'],row['basis'])]
    if e[-1]<max(e) or e[-1]<.95*int(row['total']):
        loss.append([row['basis'],row['pose']])
gain=(fixed-passed[0]-passed[1])&passed[2]&changed
others=(passed[2]-passed[0]-passed[1]-fixed)&changed
ok=len(gain)>=2 and not loss and len(passed[2])>=max(map(len,passed))
assert sorted(gain)==proof['gains'] and sorted(others)==proof['other_gains'] and sorted(changed)==proof['changed']
assert loss==proof['posture_losses'] and ok==proof['pass_screen']
print('Triggered',sorted(changed),'fixed recoveries',sorted(gain),'other recoveries',sorted(others),'pose losses',loss,'pass',ok)
