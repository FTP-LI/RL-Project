"""Recount individual progress and the original four-pose gates with standard Python."""
from pathlib import Path
import csv,json
from collections import Counter

root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-hip-slew'
def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))

proof=json.loads((out/'comparison.json').read_bytes())
rows=read('worlds.csv')
groups=read('postures.csv')
fixed={152,176,223,297,404,428,439,677}
arms=['selected-first','selected-repeat','entry-wait','hip-slew']
assert len(rows)==896*4 and len(groups)==32
passed=[]
changed=set()
for r in read('handoff.csv'):
    assert abs(float(r['received'])-float(r['command']))<=2e-5
    assert int(r['deferred'])==int(r['role'] in arms[2:])
    if r['entry']:
        assert (int(r['entry'])>int(r['eligible']))==bool(int(r['deferred']))
        if r['role'] in arms[2:]:assert int(r['entry'])>=int(r['eligible'])+4
    if int(r['effective']):
        assert int(r['deferred']) and abs(float(r['received'])-float(r['normal']))>2e-5
        if r['role']==arms[-1]:changed.add(int(r['world']))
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
    if e[-1]<max(e[:2]) or e[-1]<.95*int(row['total']):
        loss.append([row['basis'],row['pose']])
gain=(fixed-passed[0]-passed[1])&passed[-1]&changed
others=(passed[-1]-passed[0]-passed[1]-fixed)&changed
ok=len(gain)>=2 and not loss and len(passed[-1])>=max(map(len,passed[:2]))
assert sorted(gain)==proof['gains'] and sorted(others)==proof['other_gains'] and sorted(changed)==proof['changed']
assert loss==proof['posture_losses'] and ok==proof['pass_screen']
print('Triggered',sorted(changed),'fixed recoveries',sorted(gain),'other recoveries',sorted(others),'pose losses',loss,'pass',ok)

# Apply mechanical bounds before the per-step limiter, exactly as in deliver().
limits=json.loads((root/'records/experiments/rise-hip-slew/parameters.json').read_bytes())['environment']['joint_limits'][1]
seen={}
loads={(int(r['world']),int(r['k'])):r for r in read('loads.csv') if r['role']==arms[-1]}
for r in read('slew.csv'):
    w,k=int(r['world']),int(r['k'])
    assert 28<=int(r['offset'])<=48 and k-int(loads[w,k]['entry'])==int(r['offset'])
    raw=float(r['before'])
    old=float(loads[w,k-4]['hip_target'])
    prev=float(loads[w,k-1]['hip_target'])
    req=float(loads[w,k]['hip_request'])
    req=min(limits[1],max(limits[0],req))
    assert abs(raw-(prev+min(.04,max(-.04,req-prev))))<2e-5
    value=min(raw,max(.04,old+.12,prev-.04))
    assert abs(float(r['received'])-value)<2e-5 and abs(value-float(loads[w,k]['hip_target']))<2e-5
    if abs(value-raw)>2e-5:seen.setdefault(w,[]).append(k)
assert sorted(seen)==proof['limited']
assert sorted(set(seen)&(passed[-1]-passed[2]))==proof['limited_added']
assert sorted(set(seen)&(passed[2]-passed[-1]))==proof['limited_lost']
print('Limited controls',seen,'added',proof['limited_added'],'lost',proof['limited_lost'])
