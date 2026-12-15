"""Recount individual progress and the original four-pose gates with standard Python."""
from pathlib import Path
import csv,json
from collections import Counter

root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-before-unload'
def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))

import sys
rows=read('worlds.csv')
groups=read('postures.csv')
fixed={152,176,223,297,404,428,439,677}
arms=['selected-first','selected-repeat','phase-a','phase-b']
assert sorted(fixed)==json.loads((root/'configs/experiments/rise_original_variance.json').read_bytes())['fixed']
assert sorted(fixed)==json.loads((root/'records/experiments/rise-before-unload/parameters.json').read_bytes())['floor']['fixed']
assert len(rows)==896*4 and len(groups)==32
passed=[]
changed={role:set() for role in arms}
deferred={role:set() for role in arms}
# Reconstruct every decision from the input available at the time.
events=read('commands.csv')
index={(r['role'],int(r['world'])):r for r in rows}
assert len(events)==40*101
for role in arms:
    for w in sorted(int(r['world']) for r in rows if r['role']==role and int(r['planned'])):
        entry=index[role,w]['entry']
        samples=[r for r in events if r['role']==role and int(r['world'])==w]
        assert [int(r['k']) for r in samples]==list(range(330,431))
        start=None;last=False
        for r in samples:
            k=int(r['k']);x=float(r['pitch']);assert int(r['active'])==int(bool(entry) and k>=int(entry))
            age=k-int(entry) if entry and k>=int(entry) else -1
            assert age==int(r['age'])
            change=float(r['normal'])-float(r['previous'])
            first=12<=age<=33 and last and change< -2e-5 and start is None
            if first:start=k
            assert int(r['first'])==int(first)
            last=change>2e-5
            risk=first and age>=30 and x>=5.
            assert int(r['risk'])==int(risk)
            eligible=risk and not int(r['head']) and min(float(r['left']),float(r['right']))>=.1
            assert int(r['eligible'])==int(eligible)
            before,normal,sent,received=(float(r[name]) for name in ('previous','normal','sent','received'))
            expected=before if role in arms[2:] and eligible else normal
            assert abs(expected-sent)<1e-6 and abs(sent-received)<=2e-5 and abs(before-sent)<=.040001
            if abs(received-normal)>2e-5:
                assert eligible and role in arms[2:]
                changed[role].add(w)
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
for basis in ('requested','actual'):
    poses={r['pose'] for r in groups if r['basis']==basis}
    assert len(poses)==4
    for arm in arms:
        assert {r['pose'] for r in groups if r['basis']==basis and r['role']==arm}==poses
for arm in arms[1:]:
    for x,y in zip(sorted((r for r in rows if r['role']==arms[0]),key=lambda x:int(x['world'])),
                   sorted((r for r in rows if r['role']==arm),key=lambda x:int(x['world'])),strict=True):
        assert all(x[key]==y[key] for key in ('world','requested','actual','planned','delivered'))
result=dict(shared_omissions=sorted(fixed-passed[0]-passed[1]),groups={})
for name,indices in [('hip',(2,3))]:
    common=fixed-passed[0]-passed[1]
    tests={}
    for i in indices:
        arm=arms[i]
        loss=[]
        for row in groups:
            if row['role']!=arm:continue
            for metric in ['timely','complete']:
                orig=[int(x[metric]) for x in groups if x['role'] in arms[:2] and
                      (x['pose'],x['basis'])==(row['pose'],row['basis'])]
                assert len(orig)==2
                if int(row[metric])<max(orig) or int(row[metric])<.95*int(row['total']):
                    loss.append([row['basis'],row['pose'],metric])
        gain=(fixed-passed[0]-passed[1])&passed[i]&changed[arm]
        common=common&gain
        tests[arm]=dict(count=len(passed[i]),changed=sorted(changed[arm]),
            gains=sorted(gain),lost_both=sorted((passed[0]&passed[1])-passed[i]),
            lost_either=sorted((passed[0]|passed[1])-passed[i]),pose_losses=loss)
    # Report both retention bases explicitly. Require all previously passing cases for promotion.
    clear=len(common)>=2 and all(not r['pose_losses'] and not r['lost_either'] for r in tests.values())
    result['groups'][name]=dict(arms=tests,common=sorted(common),eligible=clear)
    print(name,'common',sorted(common),'eligible',clear)
target=out/'comparison.json'
if '--write' in sys.argv:target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8',newline='\n')
assert result==json.loads(target.read_bytes())
print('Verified 3584 outcomes, actual commands, both pose bases and paired recovery sets')
