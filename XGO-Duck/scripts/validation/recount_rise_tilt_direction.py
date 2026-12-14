import csv,hashlib,io,json,sys
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-tilt-direction'
plan=json.loads((base/'configs/experiments/rise_tilt_direction.json').read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(base/'records/experiments/rise-tilt-direction/protocol.md')==plan['protocol_sha256']
def save(file,rows):
    stream=io.StringIO()
    w=csv.DictWriter(stream,list(rows[0]),lineterminator=chr(10))
    w.writeheader()
    for row in rows:
        w.writerow({k:f'{v:.8f}' if isinstance(v,float) else v for k,v in row.items()})
    if '--write' in sys.argv:(out/file).write_text(stream.getvalue(),encoding='utf8',newline='')
    assert (out/file).read_text(encoding='utf8')==stream.getvalue()

def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def up(q):
    a,b,c,d=unit(q).T
    return np.stack([2*(b*d-a*c),2*(c*d+a*b),1-2*(b*b+c*c)],axis=-1)
def rotate(q,x):
    a,*r=unit(q)
    return x+2*np.cross(r,a*x+np.cross(r,x))
def angle(u):return np.degrees(np.arctan2(np.linalg.norm(u[:,:2],axis=1),u[:,2]))
def rate(u,w):
    assert np.linalg.norm(u[:,:2],axis=1).min()>1e-9
    return np.degrees(-np.cross(u,w)[:,2]/np.linalg.norm(u[:,:2],axis=1))

assert sha(out/'mount.json')==plan['mount_sha256']
from filter_rise_tilt_direction import vertical_from_five
# Test the sign of propagation against a known constant rotation.
t=np.arange(5)*.02
synthetic=np.column_stack([np.zeros(5),np.ones(5),np.zeros(5),np.sin(t),np.zeros(5),-np.cos(t)])
np.testing.assert_allclose(vertical_from_five(synthetic),-synthetic[-1,3:],atol=1e-12)
try:
    vertical_from_five(np.zeros((5,6)))
except ValueError:
    pass
else:
    raise AssertionError('Invalid sample accepted')
filtered=[]
rot=json.loads((out/'mount.json').read_bytes())
source=out.parent/'rise-support-tail/readings.csv'
assert hashlib.sha256(source.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==plan['original_sha256']
with source.open() as fp:prior={(r['scene'],int(r['k'])):r for r in csv.DictReader(fp)}
focus='rise-hip-trial'
assert sha(out/'lags.json')==plan['lags_sha256']
lags=json.loads((out/'lags.json').read_bytes())
assert sha(out/'clocks.json')==plan['clocks_sha256']
clocks=json.loads((out/'clocks.json').read_bytes())
periods=[]
rows=[];sub=[];raw=[];lag_rows=[];sequence=[]
for dataset,h in plan['sources'].items():
    src=out.parent/dataset
    meta=json.loads((src/'receipt.json').read_bytes())
    assert sha(src/'states.npz')==meta['packet_hash']==h and meta['seed']==plan['seed']
    assert meta['snapshot']['physical_sha256']==plan['physical_sha256']
    with np.load(src/'states.npz') as z:data=dict(z)
    arms=sorted(meta['scenes']) if 'scenes' in meta else meta.get('order',['original-a','original-b','pitch'])
    for world in plan['worlds'] if dataset=='rise-pitch-repeat' else [297]:
        i=meta['worlds'].index(world)
        mount=np.array(rot[str(world)])
        inv=mount*[1,-1,-1,-1]
        for j,name in enumerate(arms):
            if 'scenes' in meta:
                get=lambda key:data[name+'_'+key]
                first=int(get('k')[0])
            else:
                get=lambda key:data[key][j]
                first=349
            for label,start,stop in [('score_lead',396,401),('earlier',376,396)]:
                # Only include histories covering the entire requested interval.
                if first>start-4:continue
                z=get('obs')[start-first-4:stop-first,i,:6].astype(float)
                uhat=np.stack([vertical_from_five(z[t:t+5]) for t in range(stop-start)])
                actual=up(get('q')[start-first:stop-first,i,3:7].astype(float))
                sensed=unit(-z[4:,3:])
                angular=z[4:,:3]
                orig=rate(sensed,angular);changed=rate(uhat,angular)
                truth=rate(actual,get('v')[start-first:stop-first,i,3:6].astype(float))
                for n in range(stop-start):
                    filtered.append(dict(dataset=dataset,world=world,scene=name,window=label,k=start+n,
                        actual=truth[n],observed=orig[n],filtered=changed[n],
                        tilt=angle(actual)[n],raw_tilt=angle(sensed)[n],filtered_tilt=angle(uhat)[n]))
            win=slice(396-first,401-first)
            obs=get('obs')[win,i].astype(float)
            u=up(get('q')[win,i,3:7].astype(float))
            v=get('v')[win,i,3:6].astype(float)
            g=-obs[:,3:6];w=obs[:,:3]
            um=rotate(mount,u);vm=rotate(mount,v)
            ur=rotate(inv,g);wr=rotate(inv,w)
            np.testing.assert_allclose(rotate(inv,um),u,atol=1e-10)
            calc=dict(actual=rate(u,v),observed=rate(g,w),true_up=rate(u,w),true_gyro=rate(g,v),
                      mount_only=rate(um,vm),unrotate=rate(ur,wr),up_unrotate=rate(ur,w),gyro_unrotate=rate(g,wr))
            # Snapshot lags are a hypothesis. Verify values before assigning a source time.
            delay=lambda label:lags['obs-delay.actor.'+label+'._current_lags'][str(world)]
            errors=[]
            for age in (0,1,2):
                t=slice(396-first-age,401-first-age)
                G=rotate(mount,up(get('q')[t,i,3:7].astype(float)))
                W=rotate(mount,get('v')[t,i,3:6].astype(float))
                errors.append((G,W))
                for n in range(5):
                    lag_rows.append(dict(dataset=dataset,world=world,scene=name,k=396+n,age=age*20,
                          g_at_snapshot=delay('projected_gravity')*20,w_at_snapshot=delay('base_ang_vel')*20,
                          g_err=np.max(abs(G[n]-g[n])),w_err=np.max(abs(W[n]-w[n]))))
            def identify(label,frame):
                key='obs-delay.actor.'+label+'.'
                assert clocks[key+'_step_count'][str(world)]==350
                phase=clocks[key+'_phase_offsets'][str(world)]
                origin=frame-((frame+phase)%64)
                start=max(first+1,origin)
                stop=min(first+len(get('obs')),origin+64)
                assert start<=frame<stop
                pick=np.arange(start,stop)-first
                scores=[]
                for offset in (0,1):
                    n=pick-offset
                    if label=='projected_gravity':
                        ideal=up(get('q')[n,i,3:7].astype(float))
                        measured=-get('obs')[pick,i,3:6].astype(float);limit=.03
                    else:
                        ideal=get('v')[n,i,3:6].astype(float)
                        measured=get('obs')[pick,i,:3].astype(float);limit=.06
                    residual=np.max(abs(rotate(mount,ideal)-measured),axis=1)
                    scores.append(int((residual>limit+1e-5).sum()))
                options=[j for j,x in enumerate(scores) if x==0]
                if origin<=349:
                    assert delay(label) in options
                    options=[delay(label)]
                resolved=options[0] if len(options)==1 else None
                periods.append(dict(dataset=dataset,world=world,scene=name,signal=label,phase=phase,
                         refresh=origin,start=start,last=stop-1,initial_ms=20*delay(label),
                         current_out=scores[0],previous_out=scores[1],age_ms=20*resolved if resolved is not None else None))
                return resolved
            def window_age(label):
                phase=clocks['obs-delay.actor.'+label+'._phase_offsets'][str(world)]
                selected=identify(label,396)
                for frame in range(397,401):
                    if (frame+phase)%64==0:
                        assert world not in (297,677)
                        identify(label,frame)
                return selected
            gravity_age=window_age('projected_gravity')
            gyro_age=window_age('base_ang_vel')
            if world in (297,677):
                assert gravity_age is not None and gyro_age is not None
                stale_g=errors[gravity_age][0]
                stale_w=errors[gyro_age][1]
            for n in range(5):
                if world in (297,677):
                    sequence.append(dict(dataset=dataset,world=world,scene=name,k=396+n,
                        truth=calc['actual'][n],mount=calc['mount_only'][n],
                        delayed=rate(stale_g,stale_w)[n],add_g=rate(g,stale_w)[n],add_w=calc['observed'][n],
                        true_x=u[n,0],true_y=u[n,1],mount_x=stale_g[n,0],mount_y=stale_g[n,1],
                        seen_x=g[n,0],seen_y=g[n,1]))
            if dataset==focus:
                for n in range(5):
                    old=prior[name,396+n]
                    assert abs(float(old['rate'])-calc['observed'][n])<1e-7
                    assert abs(float(old['actual_rate'])-calc['actual'][n])<1e-7
                t=5*(397-first)
                ix=np.arange(t-6,t+7)
                us=up(get('sub_q')[ix,3:7].astype(float));vs=get('sub_v')[ix,3:6].astype(float)
                np.testing.assert_allclose(us[6],u[1],atol=1e-10)
                np.testing.assert_array_equal(vs[6],v[1])
                for offset,theta,omega in zip((ix-t)*4,angle(us),rate(us,vs)):
                    sub.append(dict(scene=name,relative_ms=offset,angle=theta,rate=omega))
                for lag in range(0,21,4):
                    ix=np.arange(396-first,401-first)*5-lag//4
                    U=rotate(mount,up(get('sub_q')[ix,3:7].astype(float)))
                    V=rotate(mount,get('sub_v')[ix,3:6].astype(float))
                    for n in range(5):
                        raw.append(dict(scene=name,k=n+396,lag_ms=lag,g_max=np.max(np.abs(g[n]-U[n])),w_max=np.max(np.abs(w[n]-V[n]))))
            for n in range(5):
                row=dict(dataset=dataset,world=world,scene=name,k=396+n,tilt=angle(u)[n],seen=angle(g)[n],
                    rotation_deg=np.degrees(2*np.arccos(unit(mount)[0])),g_residual=np.max(abs(g[n]-um[n])),
                    gyro_residual=np.max(abs(w[n]-vm[n])),**{k:x[n] for k,x in calc.items()})
                rows.append(row)
assert len(rows)==455 and len(sub)==156
save('directions.csv',rows);save('substeps.csv',sub);save('clock.csv',raw)

stats=[]
for scope in ['all','others',*map(str,plan['worlds'])]:
    pool=[x for x in rows if scope=='all' or (scope=='others' and x['world']!=297) or scope==str(x['world'])]
    for group in ['all','under3','atleast3','rate5']:
        cases=[x for x in pool if group=='all' or (group=='under3' and x['tilt']<3) or (group=='atleast3' and x['tilt']>=3) or (group=='rate5' and abs(x['actual'])>=5)]
        if not cases:continue
        for key in list(calc)[1:]:
            y=np.array([x['actual'] for x in cases]);z=np.array([x[key] for x in cases])
            stats.append(dict(scope=scope,group=group,mode=key,n=len(cases),wrong=int((np.sign(y)!=np.sign(z)).sum()),
                mae=np.abs(y-z).mean(),tilt_mae=np.mean([abs(x['tilt']-x['seen']) for x in cases])))
save('summary.csv',stats)
print('Verified 455 rate comparisons, 156 solver states and 360 observation time comparisons')

save('delay.csv',lag_rows);save('sequence.csv',sequence)
checks=[]
for world in plan['worlds']:
    for age in (0,20,40):
        matched=[r for r in lag_rows if r['world']==world and r['age']==age]
        a=np.array([x['g_err'] for x in matched])
        b=np.array([x['w_err'] for x in matched])
        checks.append(dict(world=world,age=age,count=len(a),gravity_out=int((a>.03001).sum()),gyro_out=int((b>.06001).sum()),
                     gravity_max=a.max(),gyro_max=b.max(),g_snapshot=matched[0]['g_at_snapshot'],w_snapshot=matched[0]['w_at_snapshot']))
save('delays.csv',checks)
print('Checked both simulated signals at three candidate timestamps on 455 frames')

save('periods.csv',periods)
print('Verified',len(periods),'sensor intervals')

save('filter.csv',filtered)
checks=[]
for window in ('score_lead','earlier'):
    for scope in ('all','others',*map(str,plan['worlds'])):
        selected=[x for x in filtered if x['window']==window and
                  (scope=='all' or (scope=='others' and x['world']!=297) or scope==str(x['world']))]
        rec=dict(window=window,scope=scope,n=len(selected))
        for method in ('observed','filtered'):
            a=np.array([x[method] for x in selected])
            b=np.array([x['actual'] for x in selected])
            rec[method+'_wrong']=int((np.sign(a)!=np.sign(b)).sum())
            rec[method+'_mae']=np.abs(a-b).mean()
        checks.append(rec)
save('filter_summary.csv',checks)
target,=[r for r in filtered if r['dataset']==focus and r['scene']=='p3-cap' and r['k']==397]
assert sum(r['window']=='score_lead' for r in filtered)==455
eligible=target['filtered']<0
for row in checks:
    if row['window']!='score_lead':continue
    eligible &= row['filtered_wrong']<=row['observed_wrong']
    if row['scope'] in ('297','others'):
        eligible &= row['filtered_wrong']<row['observed_wrong'] and row['filtered_mae']<row['observed_mae']
print('Verified 455 directional samples, 198 sensor intervals and',len(filtered),'causal readings; eligible:',bool(eligible))
