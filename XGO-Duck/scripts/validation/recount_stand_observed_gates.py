"""Use only the pre-decision part of each archived path. No board I/O, no extrapolation."""
from pathlib import Path
import csv,sys,hashlib,json
import numpy as np
base=Path(__file__).resolve().parents[2];out=base/'records/reports/stand-observed-gates'
cfg=json.loads((base/'configs/experiments/stand_observed_gates.json').read_bytes())
for src,h in cfg['sources'].items():
    b=(base/src).read_bytes()
    assert hashlib.sha256(b if src.endswith('.npz') else b.replace(b'\r\n',b'\n')).hexdigest()==h
with np.load(out.parent/cfg['program']/'observations.npz') as z:d=dict(z)
with (out.parent/'rise-second-wait/gates.csv').open() as f:
    wait={(r['role'],int(r['world']),int(r['step'])):r for r in csv.DictReader(f) if int(r['prior_clock'])<375 and int(r['offset'])<=0}
x=d['sensed'];v=d['v'];gate=cfg['entry_gate']
frames=[];paths=[];stats=[]
for i,w in enumerate(d['world']):
    role=d['role'][i]
    for stage in ['wait','stand']:
        segment=[]
        for j in range(131):
            k=j+300;clock=d['clock'][i,j]
            feet=d['feet'][i,j].min()
            a=x[i,j]
            if stage=='wait':
                row=wait.get((role,w,k))
                if row is None:continue
                flat=bool(int(row['flat']))
                assert flat
                loaded=feet>=cfg['hold_load']
                speed=abs(v[i,j,6:]).max();observed=abs(a[20:34]).max()
                calm=speed<=cfg['hold_speed'];quiet=observed<=cfg['hold_speed']
                flag=bool(loaded and calm)
                assert flag==bool(int(row['ready']))
                predictions={'measured_velocity_only':calm,'observed_plus_load':quiet and loaded,'observed_only':quiet}
            else:
                if clock<400:continue
                norm=np.linalg.norm(a[3:6]);tilt=norm>0 and -a[5]>=norm*np.cos(np.deg2rad(gate['tilt_deg']))
                imu=tilt and np.linalg.norm(a[:3])<=gate['speed_rad_s']
                high=d['q'][i,j,2]>=gate['min_height_m']
                clear=not d['head'][i,j]
                loaded=feet>=gate['min_foot_bw']
                flag=bool(imu and high and clear and loaded)
                predictions={'imu_only':imu,'no_height':imu and clear and loaded,'no_head':imu and high and loaded,'no_load':imu and clear and high}
            r=dict(stage=stage,role=role,world=w,k=k,clock=clock,actual=int(flag),min_foot_bw=feet,
                   head=int(d['head'][i,j]),height=d['q'][i,j,2],joint_speed=abs(v[i,j,6:]).max(),observed_speed=abs(a[20:34]).max(),
                   body_rate=np.linalg.norm(a[:3]),gravity_z=a[5]/np.linalg.norm(a[3:6]),**{p:int(y) for p,y in predictions.items()})
            segment.append(r)
            if flag:break
        assert segment
        if stage=='stand':assert (segment[-1]['k'] if segment[-1]['actual'] else -1)==d['entry'][i]
        frames.extend(segment)
        a=next((r['k'] for r in segment if r['actual']),None)
        for method in predictions:
            b=next((r['k'] for r in segment if r[method]),None)
            result=('silent' if b is None else 'false_alarm') if a is None else ('missed' if b is None else 'exact' if a==b else 'early')
            paths.append(dict(stage=stage,role=role,world=w,method=method,start=segment[0]['k'],end=segment[-1]['k'],
                actual=a or '',predicted=b or '',result=result,lead_ms=(a-b)*20 if a and b else ''))
for stage,method in sorted({(r['stage'],r['method']) for r in paths}):
    group=[r for r in paths if r['stage']==stage and r['method']==method]
    sample=[r for r in frames if r['stage']==stage]
    assert len(group)==20
    s=dict(stage=stage,method=method,frames=len(sample))
    for k,(ref,pred) in zip(['tp','fp','fn','tn'],[(1,1),(0,1),(1,0),(0,0)]):
        s[k]=sum(r['actual']==ref and r[method]==pred for r in sample)
    for k in ('exact','early','missed','false_alarm','silent'):s[k]=sum(r['result']==k for r in group)
    stats.append(s)
for name,items in [('frames.csv',frames),('paths.csv',paths),('summary.csv',stats)]:
    path=out/name
    keys=list(dict.fromkeys(k for row in items for k in row))
    if '--write' in sys.argv:
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');writer.writeheader();writer.writerows(items)
    with path.open() as f:seen=list(csv.DictReader(f))
    assert len(seen)==len(items)
    for src,row in zip(items,seen):
        for k,x in src.items():
            if isinstance(x,str):assert row[k]==x
            else:assert abs(float(x)-float(row[k]))<1e-6
print('Verified',len(frames),'pre-decision samples and',len(paths),'path comparisons')
