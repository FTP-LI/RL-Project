"""Recount individual progress and the original four-pose gates with standard Python."""
from pathlib import Path
import csv,json
from collections import Counter

root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-pitch-guard'
def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))

proof=json.loads((out/'comparison.json').read_bytes())
rows=read('worlds.csv')
groups=read('postures.csv')
fixed={152,176,223,297,404,428,439,677}
arms=['selected-first','selected-repeat','pitch-guard']
assert len(rows)==896*3 and len(groups)==24
passed=[]
changed=set()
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
    delay=0
    assert abs(minimum-float(r['minimum']))<1e-6 and delay==int(r['delay'])
    assert int(seq[-1]['ready'])
    at=next((k for k in range(first+delay,431) if int(inputs[(*key,k)]['ready'])),None)
    assert str(at or '')==r['entry']
    assert abs(float(r['received'])-float(r['command']))<=2e-5
    assert int(r['deferred'])==0 and int(r['entry'])==first
    assert r['joint']=='left_hip_pitch' and int(r['test_k'])==first+2
    t0,t1,issued=[float(inputs[(*key,first+j)]['pitch_sent']) for j in (0,1,2)]
    u=float(r['normal'])
    assert max(abs(t0-float(r['t0'])),abs(t1-float(r['t1'])),abs(issued-float(r['received'])))<2e-5
    enabled=r['role']==arms[-1] and t1<t0 and u>t1+2e-5
    wanted=max(-1.5707963268,t1+max(-.04,t1-t0)) if enabled else u
    assert abs(wanted-issued)<2e-5 and abs(issued-t1)<=.040002
    assert bool(int(r['effective']))==(enabled and abs(u-issued)>2e-5)
    if int(r['effective']):changed.add(int(r['world']))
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
    for name in ['timely','complete']:
        e=[int(r[name]) for r in groups if (r['pose'],r['basis'])==(row['pose'],row['basis'])]
        assert len(e)==3
        if e[-1]<max(e) or e[-1]<.95*int(row['total']):
            loss.append([row['basis'],row['pose'],name])
gain=(fixed-passed[0]-passed[1])&passed[2]&changed
others=(passed[2]-passed[0]-passed[1]-fixed)&changed
ok=len(gain)>=2 and not loss and len(passed[2])>=max(map(len,passed))
assert sorted(fixed-passed[0]-passed[1])==proof['shared_omissions']
assert sorted((passed[0]&passed[1])-passed[2])==proof['lost']
assert sorted(gain)==proof['gains'] and sorted(others)==proof['other_gains'] and sorted(changed)==proof['changed']
assert loss==proof['posture_losses'] and ok==proof['pass_screen']
print('Triggered',sorted(changed),'fixed recoveries',sorted(gain),'other recoveries',sorted(others),'pose losses',loss,'pass',ok)
