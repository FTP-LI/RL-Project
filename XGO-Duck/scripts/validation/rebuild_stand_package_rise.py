"""Replay inverse-free support geometry and integral with no saved offsets or teacher commands."""
import csv,sys,hashlib,json
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/stand-package-rise'
cfg=json.loads((base/'configs/experiments/stand_package_rise.json').read_bytes())
with np.load(out/'observations.npz') as z:d=dict(z)
with np.load(out.parent/'stand-package-blend/samples.npz') as z:ref=dict(z)
# Advance only while the planned path is flat, the joints are still and both feet are loaded.
clockwork=np.zeros_like(d['clock']);trajectory=np.zeros_like(d['plan']);jumps=[]
for i,path in enumerate(d['path']):
    advance=0
    for j,k in enumerate(range(300,431)):
        clock=k+advance
        ready=abs(d['v'][i,j,6:]).max()<=.10 and min(d['feet'][i,j])>=.10
        old=advance
        if ready and 352<=clock<375 and abs(path[clock-180:200]-path[199]).max()<1e-7:advance+=375-clock
        if ready and k<335 and advance==0 and abs(path[k-180:160]-path[159]).max()<1e-7:advance=335-k
        if advance!=old:jumps.append(dict(role=d['role'][i],world=d['world'][i],k=k,old_clock=clock,new_clock=k+advance,advance=advance))
        clockwork[i,j]=k+advance
        trajectory[i,j]=path[min(k+advance-175,len(path)-1)]
np.testing.assert_array_equal(clockwork,d['clock'])
np.testing.assert_array_equal(trajectory,d['plan'])
jf=out/'advances.csv'
if '--write' in sys.argv:
    with jf.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(jumps[0]),lineterminator='\n');wr.writeheader();wr.writerows(jumps)
with jf.open() as f:assert list(csv.DictReader(f))==[{k:str(v) for k,v in row.items()} for row in jumps]
print('Rebuilt',clockwork.size,'path indices;',len(jumps),'advances')
geometry=out/'geometry.npz'
if '--geometry' in sys.argv:
    import mujoco
    from getup_forward_support_feedback import ForwardSupportFeedback
    model=base/'records/evaluations'/cfg['source']/'selected-first/pivot-journal/native-planner.mjb'
    assert hashlib.sha256(model.read_bytes()).hexdigest()==cfg['model_sha256']
    m=mujoco.MjModel.from_binary_path(str(model))
    addr=np.arange(7,21)
    names=[m.joint(int(np.flatnonzero(m.jnt_qposadr==i)[0])).name.split('/')[-1] for i in addr]
    assert names[4]=='left_ankle' and names[13]=='right_ankle'
    values=np.zeros((*d['clock'].shape,5),float)
    for i,world in enumerate(d['world']):
        law=ForwardSupportFeedback(m,addr,names)
        for j,clock in enumerate(clockwork[i]):
            if clock<400:continue
            s=law.measure(int(world),int(clock),d['q'][i,j],d['v'][i,j],d['feet'][i,j])
            values[i,j]=[np.nan if s['margin_m'] is None else s['margin_m'],s['forward_speed_m_s'],s['horizon_s'],*s['lever_m_rad']]
    np.savez_compressed(geometry,values=values)
with np.load(geometry) as z:values=z['values']
integral=np.zeros_like(d['plan']);brake=np.zeros_like(integral)
rows=[];indices=[];legs=[0,1,2,3,4,9,10,11,12,13]
for i,w in enumerate(d['world']):
    start=None;entry=-1;mem=np.zeros(14,np.float32)
    for j,clock in enumerate(clockwork[i]):
        q=d['q'][i,j];feet=d['feet'][i,j]
        upright=1-2*(q[4]**2+q[5]**2)>=np.cos(np.deg2rad(25))
        enabled=bool(min(feet)>=.01 and q[2]>=.110 and upright)
        if clock>=335 and enabled:
            mem[legs]=np.clip(mem[legs]+.1*(trajectory[i,j,legs]-q[7:][legs]),-.12,.12)
        integral[i,j]=mem
        if clock<400:continue
        margin,vel,horizon,L,R=values[i,j]
        if clock==400:start=margin
        assert start is not None
        if enabled and np.isfinite(start+margin) and min(abs(L),abs(R))>=.025:
            shortage=max(0.,start-margin+horizon*vel)
            brake[i,j,[4,13]]=np.clip(-shortage/np.array([L,R]),-.12,.12)
        x=d['sensed'][i,j];norm=np.linalg.norm(x[3:6])
        if entry<0 and not d['head'][i,j] and min(feet)>=.1 and q[2]>=.11916 and norm>0 and -x[5]>=norm*np.cos(np.deg2rad(19)) and np.linalg.norm(x[:3])<=1:
            entry=j+300
    if entry>=0:indices.append((i,entry))
    rows.append(dict(role=d['role'][i],world=w,entry=entry,recorded=d['entry'][i],
        integral_max=np.max(abs(integral[i]-d['integral'][i])),brake_max=np.max(abs(brake[i]-d['brake'][i]))))
errors=[max(float(r[k]) for r in rows) for k in ['integral_max','brake_max']]
print('Paths',len(rows),'handoffs',len(indices),'max integral and brake errors',errors,'entry mismatches',[r for r in rows if r['entry']!=r['recorded']])
assert len(indices)==len(ref['cmd']) and all(r['entry']==r['recorded'] for r in rows)
assert max(errors)<=cfg['tolerance_rad']
inputs={k:np.stack([x[i,t-300:t-275] for i,t in indices]) for k,x in [('integral',integral),('brake',brake),('plan',trajectory)]}
for k in ('sensed','feet','head'):
    inputs[k]=np.stack([d[k][i,t-300:t-275] for i,t in indices])
    np.testing.assert_array_equal(inputs[k],ref[k])
assert [(d['role'][i],d['world'][i],t) for i,t in indices]==list(zip(ref['role'],ref['world'],ref['entry']))
for k in ('limits','home','stand','role','world','entry','cmd','output'):inputs[k]=ref[k]
inputs['previous']=ref['previous'][:,:1]
if '--write' in sys.argv:
    with (out/'reconstruction.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');writer.writeheader();writer.writerows(rows)
    np.savez_compressed(out/'samples.npz',**inputs)
with np.load(out/'samples.npz') as z:
    for k in inputs:np.testing.assert_array_equal(z[k],inputs[k])
with (out/'reconstruction.csv').open() as f:assert list(csv.DictReader(f))==[{k:str(v) for k,v in row.items()} for row in rows]
print('Verified',len(rows)*131,'recorded states and independently rebuilt handoff packets')
