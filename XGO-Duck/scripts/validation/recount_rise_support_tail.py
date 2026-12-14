"""Reconstruct late support and check prospective cues from archived development trajectories."""
import csv,hashlib,io,json,sys
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-support-tail'
plan=json.loads((base/'configs/experiments/rise_support_tail.json').read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(base/'records/experiments/rise-support-tail/protocol.md')==plan['protocol_sha256']
def save(file,rows):
    stream=io.StringIO()
    w=csv.DictWriter(stream,list(rows[0]),lineterminator=chr(10))
    w.writeheader()
    for row in rows:
        w.writerow({k:f'{v:.8f}' if isinstance(v,float) else v for k,v in row.items()})
    if '--write' in sys.argv:(out/file).write_text(stream.getvalue(),encoding='utf8',newline='')
    assert (out/file).read_text(encoding='utf8')==stream.getvalue()

def rank(x):
    x=np.array(x)
    return (x[:,None]>x).sum(1)+.5*(x[:,None]==x).sum(1)
def rho(x,y):
    u,v=rank(x),rank(y)
    if not np.ptp(u) or not np.ptp(v):return None
    return float(np.corrcoef(u,v)[0,1])

def bands(mask):
    edges=np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)
    return [(int(a),int(b)) for a,b in edges if b-a>=5]

weigh=out.parent/'rise-hip-order/order.npz'
assert sha(weigh)==plan['weight_source']
with np.load(weigh) as z:
    assert np.ptp(z['weight'])==0
    weight=float(z['weight'][0])
cues=['gyro','vertical','horizontal','tilt','deficit','low']
signals=[];events=[];scores=[];speed={};starts={};features={}
focus='rise-hip-trial'
for dataset,h in plan['sources'].items():
    src=out.parent/dataset
    meta=json.loads((src/'receipt.json').read_bytes())
    assert sha(src/'states.npz')==meta['packet_hash']==h and meta['seed']==plan['seed']
    i=meta['worlds'].index(plan['world'])
    with np.load(src/'states.npz') as z:data=dict(z)
    if 'scenes' in meta:
        arms=sorted(meta['scenes'])
    else:
        arms=meta.get('order',['original-a','original-b','pitch'])
        assert set(arms)==set(meta['arms'])
    rows=[]
    for j,name in enumerate(arms):
        if 'scenes' in meta:
            get=lambda key:data[name+'_'+key]
            first=int(get('k')[0])
            np.testing.assert_array_equal(get('k'),np.arange(first,420))
        else:
            get=lambda key:data[key][j]
            first=meta['arms'][name]['first']
            assert first==349
        # Predictor ends a full control period before the first score.
        obs=get('obs')[396-first:401-first,i].astype(float)
        loads=get('loads')[396-first:401-first,i,1:].astype(float)
        assert obs.shape==(5,61) and loads.shape==(5,2)
        gyro=obs[:,:3]
        up=-obs[:,3:6]/np.linalg.norm(obs[:,3:6],axis=1,keepdims=True)
        y=np.abs((up*gyro).sum(-1))
        hspeed=np.linalg.norm(np.cross(up,gyro),axis=1)
        truth=get('v')[401-first:421-first,i,3:6]
        rate=np.linalg.norm(truth,axis=-1)
        assert rate.shape==(20,)
        row=dict(dataset=dataset,scene=name,gyro=np.linalg.norm(gyro,axis=1).mean(),
                 vertical=y.mean(),horizontal=hspeed.mean(),tilt=np.degrees(np.arccos(np.clip(up[:,2],-1,1))).mean(),
                 deficit=-loads.min(),low=int((loads.min(1)<.1).sum()),peak=float(rate.max()),over=int((rate>1).sum()))
        rows.append(row);signals.append(row)
        if dataset!=focus:continue
        features[name]=row
        sub=get('sub_v')
        np.testing.assert_array_equal(sub[::5],get('v')[:-1,i])
        speed[name]=np.linalg.norm(np.vstack([sub[:,3:6],truth[-1]]).astype(float),axis=1)
        l,r=get('sub_normal')[:195,2:4].astype(float).T
        assert len(l)==195
        for rule,mask in [('positive',np.minimum(l,r)>0),('tenth',np.minimum(l,r)>=.1*weight)]:
            ranges=bands(mask)
            a,b=ranges[-1]
            starts[rule,name]=a
            events.append(dict(scene=name,rule=rule,start_step=362+a//5,offset_ms=a%5*4,
                 before_ms=4*(195-a),duration_ms=4*(b-a),gap_ms=4*(195-b),
                 left_min_N=l[a:b].min(),right_min_N=r[a:b].min(),peak=row['peak'],over=row['over']))
    for cue in cues:
        x=[r[cue] for r in rows]
        scores.append(dict(dataset=dataset,paths=len(rows),cue=cue,
                           peak_rho=rho(x,[r['peak'] for r in rows]),over_rho=rho(x,[r['over'] for r in rows])))
assert len(signals)==51 and len(events)==24
with (out.parent/focus/'summary.csv').open() as fp:
    for r in csv.DictReader(fp):
        ref=features[r['scene']]
        assert abs(ref['peak']-float(r['peak']))<1e-6 and ref['over']==int(r['speed_miss'])
save('features.csv',signals);save('events.csv',events);save('correlations.csv',scores)

def direction(a,b,c):
    return int(c>max(a,b))-int(c<min(a,b))
groups=[[f'p{n}-{arm}' for arm in ('a','b','cap')] for n in range(1,5)]
def order(key):
    return [direction(*[features[name][key] for name in group]) for group in groups]
goal=order('peak')
assert goal==[-1,1,-1,1]
tests=[]
for cue in cues:
    match=order(cue)
    same=sum(x==y for x,y in zip(match,goal))
    positive=sum(int((r['peak_rho'] or 0)>0 and (r['over_rho'] or 0)>0) for r in scores if r['cue']==cue)
    tests.append(dict(cue=cue,**dict(zip(['p1','p2','p3','p4'],match)),matches=same,positive_sets=positive,
                      qualified=int(same==4 and positive==5)))
save('screen.csv',tests)
trace=[];intervals=[]
for clock in ('step','positive','tenth'):
    origin={name:(195 if clock=='step' else starts[clock,name]) for name in speed}
    times=range(-min(origin.values()),291-max(origin.values()))
    dirs=[]
    for t in times:
        row=dict(clock=clock,relative_ms=4*t)
        vector=[]
        for i,group in enumerate(groups,1):
            a,b,c=[speed[name][origin[name]+t] for name in group]
            vector.append(direction(a,b,c))
            row.update({f'p{i}_a':a,f'p{i}_b':b,f'p{i}_cap':c,f'p{i}_change':c-.5*(a+b),f'p{i}_dir':vector[-1]})
        trace.append(row);dirs.append(vector)
    matches=np.array(dirs)==goal
    for n in range(5):
        mask=matches.all(1) if n==4 else matches[:,n]
        # All clocks start sampling on their own boundary every 20ms.
        for spacing,minimum in [(1,15),(5,3)]:
            at=np.array(times);sel=at%spacing==0
            valid=mask[sel];ticks=at[sel]
            runs=np.flatnonzero(np.diff(np.r_[0,valid,0])).reshape(-1,2)
            hits=[(ticks[a],ticks[b-1]) for a,b in runs if b-a>=minimum]
            intervals.append(dict(clock=clock,group=n+1 if n<4 else 'all',sample_ms=spacing*4,
                start_ms=4*hits[0][0] if hits else None,last_ms=4*hits[0][1] if hits else None,
                longest_samples=max([int(b-a) for a,b in runs],default=0),all_runs=' '.join(f'{a*4}..{b*4}' for a,b in hits)))
save('aligned.csv',trace);save('intervals.csv',intervals)
print('Verified',len(signals),'traces,',len(events),'support events,',len(trace),'aligned instants and',sum(t['qualified'] for t in tests),'eligible cues')

# Supplementary check, after identifying the third pair's contradictory tilt.
def tilt_and_rate(u,w):
    tilt=np.arccos(np.clip(u[:,2],-1,1))
    # World up in the trunk frame evolves as u x angular velocity.
    du=np.cross(u,w)
    rate=-du[:,2]/np.maximum(1e-10,np.linalg.norm(u[:,:2],axis=1))
    angle=np.linalg.norm(w,axis=1,keepdims=True)*.1
    axis=w/np.maximum(1e-10,np.linalg.norm(w,axis=1,keepdims=True))
    pred=u*np.cos(angle)+np.cross(u,axis)*np.sin(angle)+axis*(u*axis).sum(1,keepdims=True)*(1-np.cos(angle))
    np.testing.assert_allclose(np.linalg.norm(pred,axis=1),1,atol=1e-9)
    return np.degrees(tilt),np.degrees(rate),np.degrees(np.arccos(np.clip(pred[:,2],-1,1)))

def world_up(q):
    a,b,c,d=(q/np.linalg.norm(q,axis=1,keepdims=True)).T
    return np.stack([2*(b*d-a*c),2*(c*d+a*b),1-2*(b*b+c*c)],axis=-1)

trend=[];extra=[];detail=[]
for dataset in plan['sources']:
    src=out.parent/dataset
    meta=json.loads((src/'receipt.json').read_bytes())
    with np.load(src/'states.npz') as z:data=dict(z)
    arms=sorted(meta['scenes']) if 'scenes' in meta else meta.get('order',['original-a','original-b','pitch'])
    check=[297]+([167,223,465,439,677] if dataset=='rise-pitch-repeat' else [])
    for world in check:
        i=meta['worlds'].index(world)
        rows=[]
        for j,name in enumerate(arms):
            if 'scenes' in meta:
                get=lambda key:data[name+'_'+key]
                first=int(get('k')[0])
            else:
                get=lambda key:data[key][j]
                first=349
            window=slice(396-first,401-first)
            obs=get('obs')[window,i].astype(float)
            up=-obs[:,3:6]/np.linalg.norm(obs[:,3:6],axis=1,keepdims=True)
            measured,estimated,forecast=tilt_and_rate(up,obs[:,:3])
            actual=world_up(get('q')[396-first:406-first,i,3:7].astype(float))
            truth,rate,ideal=tilt_and_rate(actual[:5],get('v')[window,i,3:6].astype(float))
            future=np.degrees(np.arccos(np.clip(actual[5:,2],-1,1)))
            speed=np.linalg.norm(get('v')[401-first:421-first,i,3:6],axis=-1)
            row=dict(dataset=dataset,world=world,scene=name,tilt=measured.mean(),rate=estimated.mean(),
                     actual_rate=rate.mean(),forecast=forecast.mean(),actual=future.mean(),
                     mae=np.abs(forecast-future).mean(),persistence_mae=np.abs(measured-future).mean(),
                     pitch_true=truth.mean(),peak=float(speed.max()),over=int((speed>1).sum()))
            rows.append(row);trend.append(row)
            if world==297 and dataset==focus:
                for n in range(5):
                    detail.append(dict(scene=name,k=n+396,measured=measured[n],truth=truth[n],rate=estimated[n],
                                       actual_rate=rate[n],prediction=forecast[n],later=future[n]))
        for cue in ('tilt','rate','forecast'):
            x=[r[cue] for r in rows]
            extra.append(dict(dataset=dataset,world=world,paths=len(rows),cue=cue,
                    peak_rho=rho(x,[r['peak'] for r in rows]),over_rho=rho(x,[r['over'] for r in rows]),
                    forecast_mae=np.mean([r['mae'] for r in rows]),persistence_mae=np.mean([r['persistence_mae'] for r in rows])))
save('trend.csv',trend);save('readings.csv',detail);save('review.csv',extra)
print('Checked 91 tilt traces including five other scenes and 60 timestamped samples')
