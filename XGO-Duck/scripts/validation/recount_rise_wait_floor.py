"""Recount individual progress and the original four-pose gates with standard Python."""
from pathlib import Path
import csv,json
from collections import Counter

root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-wait-floor'
def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))

import sys
rows=read('worlds.csv')
groups=read('postures.csv')
fixed={152,176,223,297,404,428,439,677}
arms=['selected-first','selected-repeat','support-a','floor-a','floor-b','support-b']
assert sorted(fixed)==json.loads((root/'configs/experiments/rise_original_variance.json').read_bytes())['fixed']
assert sorted(fixed)==json.loads((root/'records/experiments/rise-wait-floor/parameters.json').read_bytes())['floor']['fixed']
assert len(rows)==896*6 and len(groups)==48
passed=[]
changed={role:set() for role in arms}
conditional={role:[] for role in arms}
details=read('loads.csv')
inputs={(r['role'],r['world'],int(r['k'])):r for r in details}
assert len(inputs)==len(details)
for row in details:
    # This is the original sensed handoff gate, independent of the 15-degree scoring threshold.
    ready=(not int(row['head_contact']) and min(float(row['left_bw']),float(row['right_bw']))>=.1 and
           float(row['height_m'])>=.11916 and float(row['observed_tilt'])<=19 and float(row['observed_speed'])<=1.)
    assert ready==bool(int(row['ready']))
for r in read('handoff.csv'):
    first=int(r['eligible'])
    key=r['role'],r['world']
    seq=[inputs[(*key,k)] for k in range(first-4,first+1)]
    minimum=min(float(p[side]) for p in seq for side in ('left_bw','right_bw'))
    outside=all(float(p['observed_tilt'])>15 for p in seq[-3:])
    assert int(outside)==int(r['outside'])
    assert all(int(p['gyro_lag']) in (0,1) and int(p['gravity_lag']) in (0,1) for p in seq)
    decision=r['role'].startswith('support-') or (r['role'].startswith('floor-') and outside)
    if not outside:conditional[r['role']].append(int(r['world']))
    delay=(4 if minimum>=.40 else 1) if decision else 0
    assert abs(minimum-float(r['minimum']))<1e-6 and delay==int(r['delay'])
    assert int(seq[-1]['ready'])
    at=next((k for k in range(first+delay,431) if int(inputs[(*key,k)]['ready'])),None)
    assert str(at or '')==r['entry']
    assert abs(float(r['received'])-float(r['command']))<=2e-5
    assert int(r['deferred'])==int(decision)
    if r['entry']:
        assert (int(r['entry'])>int(r['eligible']))==bool(int(r['deferred']))
        if decision:assert int(r['entry'])>=int(r['eligible'])+delay
    if int(r['effective']):
        assert int(r['deferred']) and abs(float(r['received'])-float(r['normal']))>2e-5
        changed[r['role']].add(int(r['world']))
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
for name,indices in [('support',(2,5)),('floor',(3,4))]:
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
        tests[arm]=dict(count=len(passed[i]),changed=sorted(changed[arm]),would_skip=sorted(conditional[arm]),
            gains=sorted(gain),lost_both=sorted((passed[0]&passed[1])-passed[i]),
            lost_either=sorted((passed[0]|passed[1])-passed[i]),pose_losses=loss)
    # Report both retention bases explicitly. Require all previously passing cases for promotion.
    clear=len(common)>=2 and all(not r['pose_losses'] and not r['lost_either'] for r in tests.values())
    result['groups'][name]=dict(arms=tests,common=sorted(common),eligible=clear)
    print(name,'common',sorted(common),'eligible',clear)
target=out/'comparison.json'
if '--write' in sys.argv:target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8',newline='\n')
assert result==json.loads(target.read_bytes())
print('Verified 5376 outcomes, actual commands, both pose bases and paired recovery sets')
