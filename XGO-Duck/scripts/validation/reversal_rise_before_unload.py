"""Independent check of a single left hip reversal, without the ankle cap."""
from screen_rise_before_unload import *
z=dataset()
cases=[];pairs=[]
assert cfg['reversal']['age']==21
assert cfg["window"]==[12,33]
for age in range(12,34):
    for i,(source,role) in enumerate(runs):
        if i%2==0:
            upper=set(cfg['screen']['fixed']).intersection(ids);known=upper.copy()
        for j,w in enumerate(ids):
            e=int(z['entry'][i,j]);score=int(z['stable'][i,j])
            t=dict(age=age,source=source,role=role,world=w,entry=e,stable=score)
            if e<0:
                known.discard(w);upper.discard(w);continue
            n=e+age-342
            u=z['target'][i,n-2:n+1,j,2].astype(float)
            prev,delta=np.diff(u)
            a=z['qpos'][i,n,j,9].item()
            speed=z['qvel'][i,n,j,8].item()
            feet=min(z['loads'][i,n,j,1:].astype(float))
            head=int(z['head'][i,n,j])
            raw=prev>2e-5 and delta< -2e-5
            yes=raw and feet>=.1 and head==0
            could=raw and (np.isnan(feet) or feet>=.1) and head!=1
            if score==150 or not yes:known.discard(w)
            if score==150 or not could:upper.discard(w)
            cases.append(dict(**t,k=e+age,before=prev,delta=delta,normal=u[2],angle=a,gap=u[2]-a,
                previous_error=u[1]-a,sensed_error=u[1]-float(z["obs"][i,n,j,8])-float(common.home[2]),
                rate=speed,motion=z['qpos'][i,n+3,j,9].item()-a if n+3<len(step) else "",feet=feet,head=head,
                raw=int(raw),possible=int(could),known=int(yes)))
        if i%2==1:pairs.append(dict(age=age,source=source,arm='original' if i<32 else 'previous_probe',
            known=fmt(known),possible=fmt(upper),known_count=len(known),max_count=len(upper)))
common.emit('reversals',[t for t in cases if 20<=t['age']<=22])
common.emit('reversal-pairs',pairs)
events=[];total=[];coverage=[]
for mode in ('20','21','22','first','any'):
    for i,(source,role) in enumerate(runs):
        if i%2==0:known=set(ids)&set(cfg['screen']['fixed']);upper=known.copy()
        for j,w in enumerate(ids):
            if z['entry'][i,j]<0:continue
            a=[r for r in cases if r['source']==source and r['role']==role and r['world']==w and r['raw']]
            if mode=='first':events.extend(dict(**r,rank=x+1) for x,r in enumerate(a));a=a[:1]
            if mode.isdigit():a=[r for r in a if r['age']==int(mode)]
            score=int(z['stable'][i,j])
            t=dict(mode=mode,source=source,role=role,world=w,stable=score)
            for key in ('raw','possible','known'):
                t[key]=next((r['age'] for r in a if r[key]),'')
            if score==150 or not t['known']:known.discard(w)
            if score==150 or not t['possible']:upper.discard(w)
            total.append(t)
        if i%2:
            if mode.isdigit():
                check=pairs[(int(mode)-12)*17+i//2]
                assert (fmt(known),fmt(upper))==(check['known'],check['possible'])
            coverage.append(dict(mode=mode,source=source,arm='original' if i<32 else 'previous_probe',
                known=fmt(known),possible=fmt(upper),known_count=len(known),max_count=len(upper)))
    a=[r for r in total if r['mode']==mode and r['source']!=prior.name]
    assert len(a)==240
    print(mode,len(a),*[sum(bool(r[k]) for r in a if not passed or r['stable']==150) for k in ('raw','possible','known') for passed in (False,True)],
        *[sum(r[k]>=2 for r in coverage if r['mode']==mode and r['source']!=prior.name) for k in ('known_count','max_count')])
common.emit('turns',events);common.emit('coverage',coverage);common.emit('turn-cases',total)
