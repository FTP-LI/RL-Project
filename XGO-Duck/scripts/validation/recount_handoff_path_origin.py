"""Rebuild state-aligned and handoff-aligned evidence without loading a policy."""
import csv,json,sys,hashlib
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/handoff-path-origin'
cfg=json.loads((base/'configs/experiments/handoff_path_origin.json').read_bytes())
for path,h in cfg['sources'].items():
    raw=(base/path).read_bytes()
    if path.endswith('.csv'):
        raw=raw.replace(b'\r\n',b'\n')
        if Path(path).stem in ['plans','inputs','switch','loads','angles','motion']:
            raw=raw.replace(b'\n',b'\r\n')
    assert hashlib.sha256(raw).hexdigest()==h,path
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def emit(name,a):
    if '--write' in sys.argv:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(a[0]),lineterminator='\n')
            w.writeheader();w.writerows(a)
    for x,y in zip(rows(out/name),a,strict=True):
        for k,v in y.items():
            if isinstance(v,(np.floating,float)):assert abs(float(x[k])-v)<1e-6,(name,k)
            else:assert str(v)==x[k],(k,x[k],v)
with np.load(out/'signals.npz') as z:signals=dict(z)
parent=out.parent/'support-delay-route'
with np.load(parent/'excerpt.npz') as z:
    np.testing.assert_array_equal(z['qpos'][:,:330,:3],signals['qpos'])
    assert z['worlds'].tolist()[:3]==cfg['rise_worlds']==signals['worlds'].tolist()
    assert z['roles'].tolist()==cfg['roles']==signals['roles'].tolist()
assert signals['command'].shape==(3,256,3,14)
assert np.abs(np.diff(signals['command'],axis=1)).max()<=.040002
raw=rows(parent/'switch.csv')
seq=rows(parent/'inputs.csv')
plans=rows(parent/'plans.csv')
results=[];frames=[];compare=[]
for j,w in enumerate(cfg['rise_worlds']):
    for i,role in enumerate(cfg['roles']):
        def select(items):return [x for x in items if x['role']==role and int(x['world'])==w]
        item,=select(raw)
        ready=int(item['eligible']);entered=int(item['entry'])
        x=signals['qpos'][i,:,j];cmd=signals['command'][i,:,j]
        path=signals['path'][i,:,j]
        np.testing.assert_allclose(path[0],x[74],atol=1e-7,rtol=0)
        np.testing.assert_allclose(path[:,7:],[[float(v[f'j{h}']) for h in range(1,15)] for v in select(plans)],atol=1e-7,rtol=0)
        inp={int(z['k']):z for z in select(seq)}
        for k in range(ready-10,entered+1):
            u=inp[k]
            t=k-101
            assert abs(float(cmd[k-175,1])-float(u['hip_target']))<2e-5
            assert abs(float(x[t,8])-float(u['hip_position']))<2e-6
            speed=signals['angular_velocity'][i,t,j]
            assert abs(float(np.linalg.norm(speed))-float(u['body_speed']))<1e-5
            angle=np.degrees(np.arccos(np.clip(1-2*np.square(x[t,4:6].astype(float)).sum(),-1,1)))
            frames.append(dict(role=role,world=w,k=k,relative=k-ready,entry_offset=k-entered,
                head=u['head_contact'],left=u['left_bw'],right=u['right_bw'],tilt=angle,speed=np.linalg.norm(speed),
                left_knee=x[t,10],knee_previous=cmd[k-176,3],knee_sent=cmd[k-175,3],knee_rate=signals['qvel'][i,t,j,9],
                left_ankle=x[t,11],right_knee=x[t,19],neck=x[t,12],ready=u['ready'],active=u['active']))
        head=sum(int(inp[k]['head_contact']) for k in range(ready-10,ready))
        results.append(dict(role=role,world=w,start_knee=x[74,10],start_right_knee=x[74,19],ready=ready,at_ready=x[ready-101,10],
          preceding_head=head,entry=entered,at_entry=x[entered-101,10],at_entry_rate=signals['qvel'][i,entered-101,j,9],stable=item['stable']))
        if not i:continue
        def first(a):
            ix=np.flatnonzero((a[i,:75,j]!=a[0,:75,j]).reshape(75,-1).any(1))
            return int(ix[0]+101) if len(ix) else ''
        compare.append(dict(role=role,world=w,feet=first(signals['original_feet']),head=first(signals['head_contact']),
                 joint_delta=np.abs(x[74,7:]-signals['qpos'][0,74,j,7:]).max(),
                 path_delta=np.abs(path[:,7:]-signals['path'][0,:,j,7:]).max()))
emit('aligned.csv',frames);emit('knees.csv',results);emit('prefix.csv',compare)
hist=[]
for name in ['rise-blend-ramp', 'rise-early-integral', 'rise-entry-tilt', 'rise-entry-wait', 'rise-head-free-streak', 'rise-hip-slew', 'rise-knee-balance', 'rise-pitch-memory', 'rise-pitch-only', 'rise-pitch-sum', 'rise-restore-steps', 'rise-wait-confirm']:
    folder=out.parent/name
    status={(x['role'],int(x['world'])):x for x in rows(folder/'worlds.csv')}
    with np.load(folder/'excerpt.npz') as z:
        for i,role in enumerate(z['roles']):
            for j,w in enumerate(z['worlds']):
                row=status[role,w]
                if w not in cfg['rise_worlds'] or not row['entry']:continue
                k=int(row['entry']);assert z['control'][k-101]==k
                hist.append(dict(source=name,role=role,world=w,k=k,knee=z['qpos'][i,k-101,j,10],passed=row['complete'],
                    track=hashlib.sha256(z['qpos'][i,:,j].tobytes()).hexdigest()))
assert len(hist)==len({x['track'] for x in hist})==101
emit('history.csv',hist)
original=[x for x in hist if x['role'].startswith('selected-')]
ok=[x['knee'] for x in original if int(x['passed'])]
assert len(original)==68 and len(ok)==12 and round(float(np.median(ok)),3)==.705
print('Verified',len(frames),'aligned observations,',len(hist),'historical paths and',len(original),'controls. Median',float(np.median(ok)))
for w in [677,439,297]:
    for flag in [0,1]:
        a=[r for r in original if r['world']==w and int(r['passed'])==flag]
        print(w,flag,len(a),sum(.7<=r['knee']<=.72 for r in a))
