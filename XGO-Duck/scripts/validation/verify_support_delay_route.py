"""Recompute alignment and direct-axis tracking on public evidence, including incomplete routes."""
from pathlib import Path
import csv,json,hashlib,sys
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/support-delay-route'
def rows(path):
    with (out/path).open() as f:return list(csv.DictReader(f))
def emit(name,items):
    if '--write' in sys.argv:
        with (out/name).open('w',newline='') as f:
            a=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
            a.writeheader();a.writerows(items)
    for r,b in zip(rows(name),items,strict=True):
        for k,v in b.items():
            if isinstance(v,(float,np.floating)):assert abs(float(r[k])-v)<1e-7
            else:assert str(v)==r[k]
with np.load(out/'excerpt.npz') as z:
    q=z['qpos'];roles=z['roles'].tolist();worlds=z['worlds'].tolist()
    np.testing.assert_array_equal(z['control'],np.arange(101,601))
assert q.shape==(3,500,4,21)
assert roles==['screen','selected-first','selected-repeat'] and worlds==[677,439,297,346]
starts={(x['role'],int(x['world'])):x for x in rows('switch.csv')}
motion=rows('motion.csv')
assert len(motion)==4500
plans=rows('plans.csv')
inputs=rows('inputs.csv')
align=[]
for i,role in enumerate(roles):
    for j,w in enumerate(worlds):
        x=starts[role,w]
        def take(items,r=role):
            return [a for a in items if a['role']==r and int(a['world'])==w]
        seq=take(motion)
        assert [int(z['k']) for z in seq]==list(range(176,551))
        assert int(x['stable'])==sum(int(z['stable']) for z in seq[-150:])
        angle=np.degrees(np.arccos(np.clip(1-2*(q[i,75:450,j,4:6].astype(float)**2).sum(1),-1,1)))
        np.testing.assert_allclose(angle,[float(z['tilt_deg']) for z in seq],atol=1e-6)
        if x['eligible']:
            k=int(x['eligible'])
            data=take(inputs)
            hist=[z for z in data if k-4<=int(z['k'])<=k]
            assert len(hist)==5
            smallest=min(min(float(z['left_bw']),float(z['right_bw'])) for z in hist)
            assert abs(smallest-float(x['minimum']))<1e-6
            delay=4 if smallest>=.4 else 1
            assert delay==int(x['delay'])
            assert next((z['k'] for z in data if int(z['k'])>=k+delay and z['ready']=='1'),'')==x['entry']
        if i==0:continue
        diff=abs(q[0,:,j,7:].astype(float)-q[i,:,j,7:]).max(1)
        def arr(r):
            return np.array([[float(z[f'j{l}']) for l in range(1,15)] for z in take(plans,r)])
        a,b=arr('screen'),arr(role)
        if len(b):np.testing.assert_allclose(b[0],q[i,74,j,7:],atol=1e-7,rtol=0)
        pre=take(inputs,'screen');post=take(inputs)
        def first(field):
            return next((z['k'] for z,u in zip(post,pre) if z[field]!=u[field]),'')
        align.append(dict(role=role,world=w,actual=x['actual'],**{f'joint_k{k}':float(diff[k-101]) for k in [101,175,250,330,350,360,390,401]},
           path_max=float(abs(a-b).max()) if len(b) else '',first_head_330=first('head_contact'),first_ready_330=first('ready'),first_active_330=first('active')))
emit('alignment.csv',align)
groups=rows('commands.csv')
samples=rows('speeds.csv')
summaries=[]
for key in ['accepted_route_nominal','support_delay_route']:
    commands=groups if key=='support_delay_route' else [x for x in rows('../accepted-route-nominal/commands.csv') if float(x['friction'])==1]
    for r in commands:
        name=r['command']
        if name not in ('forward','strafe-left','strafe-right'):continue
        subset=[x for x in samples if (x['arm'],x['role'],x['command'])==(key,r['role'],name)]
        if not r['complete']:
            assert not subset
            continue
        assert 0<len(subset)<=int(r['admitted'])
        assert len({v['world'] for v in subset})==len(subset)
        target=.15 if name=='forward' else .08
        assert all(float(z['target'])==target for z in subset)
        b=np.array([[float(x[f's{t:02}']) for t in range(1,21)] for x in subset])
        gap=abs(b-target)
        summaries.append(dict(arm=key,role=r['role'],command=name,n=len(b),target=target,first=b[:,0].mean(),
          full=b.mean(),steady=b[:,5:].mean(),full_mae=gap.mean(),steady_mae=gap[:,5:].mean(),planar_2_20=np.mean([float(x['planar_2_20']) for x in subset])))
emit('tracking.csv',summaries)
if '--video' in sys.argv:
    c=json.loads((out/'clip.json').read_bytes())
    assert len(c['steps'])==203 and c['worlds']==worlds and c['fps']==12
    assert hashlib.sha256((out/'rise.mp4').read_bytes()).hexdigest()==c['sha256']
    assert [x for x in c['steps'] if 300<=x<=430]==list(range(300,431))
print('Verified 4500 poses, 12 transfers,',len(samples),'complete speed traces,',len(summaries),'observed groups')
# Condition on the intersection of IDs, without treating a repeated ID as a restored physical state.
common=[]
for direction in ('forward','strafe-left','strafe-right'):
    arms=[{int(x['world']):x for x in samples if x['command']==direction and x['arm']==arm} for arm in ['accepted_route_nominal','support_delay_route']]
    ids=sorted(arms[0].keys()&arms[1].keys())
    if not ids:continue
    for pool in arms:
        a=np.array([[float(pool[i][f's{j:02}']) for j in range(1,21)] for i in ids])
        e=abs(a-float(pool[ids[0]]['target']))
        common.append(dict(command=direction,arm=pool[ids[0]]['arm'],n=len(ids),mean=a.mean(),steady=a[:,5:].mean(),mae=e.mean(),steady_mae=e[:,5:].mean()))
emit('shared-ids.csv',common)
