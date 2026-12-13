"""Fit the first leg feedback packet at the original clock using measured postures."""
from pathlib import Path
import csv,json
import numpy as np

root=Path(__file__).resolve().parents[2]
spec=json.loads((root/'configs/experiments/rise_feedback_start.json').read_bytes())
cfg=json.loads((root/'configs/experiments/rise_nominal_resume.json').read_bytes())
out=root/'records/reports/rise-feedback-start'
raw=root/'records/evaluations'
names=cfg['walking']['joint_names']
limits=np.array(cfg['environment']['joint_limits'],np.float32)
legs=[j for j,n in enumerate(names) if n.startswith(('left_','right_'))]
data=[dict(np.load(raw/out.name/(role+'.npz'))) for role in spec['roles']]
def table(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

summ=[]
feedback=[]
diffs=[]
timeline=[]
def first(mask):
    return int(np.flatnonzero(mask)[0])+176 if mask.any() else ''
for i,w in enumerate(data[0]['worlds']):
    if w!=863:
        x,y=data[:2]
        for u in data[1:]:
            np.testing.assert_array_equal(x[f'path{w}'],u[f'path{w}'])
        for key,pick in [('obs',slice(None)),('qpos',slice(7,None)),('qvel',slice(6,None)),
                         ('contact',slice(1,None)),('original_feet',slice(None)),('head_contact',None),('target',slice(None))]:
            signal=x[key][:,i].astype(float)-y[key][:,i].astype(float)
            if pick is not None:signal=signal[:,pick]
            maximum=np.abs(signal.reshape(len(signal),-1)).max(1)
            diffs.append(dict(world=w,signal=key,first=first(maximum>0),over_0001=first(maximum>.0001),
                 over_001=first(maximum>.001),over_01=first(maximum>.01)))
    for r,(role,b) in enumerate(zip(spec['roles'],data)):
        if f'path{w}' not in b:continue
        path=b[f'path{w}'][:,7:].astype(np.float32)
        target=b['target'][:,i]
        pos=b['qpos'][:,i]
        speed=b['qvel'][:,i,6:]
        events=json.loads((raw/'rise-nominal-resume'/role/'pivot-journal/dwell-events.json').read_bytes())[str(w)]
        second=next(ev for ev in events if ev['skip'])
        # The recorded second skip implies the first advance, independently of motor targets.
        offset=375-second['control']-second['skip']
        start=335-offset
        assert 300<=start<=335
        assert abs(path[start-180:160]-path[159]).max()<1e-7
        assert abs(speed[start-176]).max()<=.1
        entry=next(ev['control'] for ev in events if ev['entry'])
        integral=np.zeros(14,np.float32)
        maxdiff=0.
        for k in range(300,second['control']+25):
            t=k-176
            clock=k+(offset if k>=start else 0)+(second['skip'] if k>=second['control'] else 0)
            assert clock<400
            goal=path[clock-175].copy()
            resid=goal-pos[t,7:]
            if clock>=335:
                integral[legs]=np.clip(integral[legs]+.1*resid[legs],-.12,.12)
            pred=target[t-1]+np.clip(np.clip(goal+integral,*limits.T)-target[t-1],-.04,.04)
            error=abs(pred-target[t])
            maxdiff=max(maxdiff,float(error.max()))
            if k==start:
                for idx in legs:
                    feedback.append(dict(world=w,role=role,k=k,clock=clock,joint=names[idx],plan=goal[idx],
                        actual=pos[t,idx+7],increment=integral[idx],previous=target[t-1,idx],predicted=pred[idx],sent=target[t,idx]))
            timeline.append(dict(world=w,role=role,k=k,clock=clock,position_error=float(abs(resid[legs]).max()),
               max_integral=float(abs(integral).max()),max_reconstruction_error=float(error.max()),
               left_knee_pos=pos[t,10],left_knee_goal=goal[3],left_knee_integral=integral[3],left_knee_sent=target[t,3],
               yaw_pos=pos[t,7],yaw_goal=goal[0],yaw_integral=integral[0],yaw_sent=target[t,0],
               foot_points=int(b['contact'][t,i,2:].sum()),head_points=int(b['contact'][t,i,1])))
        summ.append(dict(world=w,role=role,start=start,skip=second['control'],entry=entry,max_error=maxdiff,
            min_foot_points=int(b['contact'][start-176:second['control']+25-176,i,2:].min())))
        print(w,role,start,second['control'],entry,round(maxdiff,7))
table('first.csv',diffs)
table('onset.csv',feedback)
table('timeline.csv',timeline)
table('check.csv',summ)

# Static sensitivity uses exactly the same observed angles, no physics is advanced.
projection=[]
for i,w in enumerate(data[0]['worlds'][:4]):
    for role,b in zip(spec['roles'][:2],data[:2]):
        t=next(x for x in summ if x['world']==w and x['role']==role)
        a,z=t['start'],t['skip']
        q=b['qpos'][a-176:z-176,i,7:]
        ref=b[f'path{w}'][160:160+len(q),7:].astype(np.float32)
        cumulative=(ref-q)[:,legs].cumsum(0)
        cap=int(np.flatnonzero(abs(cumulative).max(axis=1)>=1.2)[0])
        projection.append(dict(world=w,role=role,start=a,end=z-1,first_cap=a+cap,
            joint=names[legs[abs(cumulative[cap]).argmax()]],raw_max_010=float(abs(cumulative).max()*.1),
            raw_max_005=float(abs(cumulative).max()*.05)))
table('projection.csv',projection)
motion=list(csv.DictReader((out.parent/'rise-nominal-resume/motion.csv').open()))
cross=[]
for w in (218,316,863):
    row=next(r for r in csv.DictReader((out.parent/'rise-nominal-resume/focus.csv').open())
             if r['world']==str(w) and r['role']==spec['roles'][2])
    for r in motion:
        if r['world']==str(w) and r['role']==row['role'] and 0<=int(r['k'])-int(row['entry'])<=20:
            cross.append(dict(world=w,offset=int(r['k'])-int(row['entry']),
                    **{k:r[k] for k in ['k','tilt_deg','speed_rad_s','height_mm','head','left','right']}))
assert len(cross)==63
table('handoff.csv',cross)
