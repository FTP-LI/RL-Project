"""Fixed-state replay of the delivered stand policy. CPU only, no board or simulation."""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np
import onnxruntime as ort
from filter_rise_tilt_direction import vertical_from_five

base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-policy-input'
cfg=json.loads((base/'configs/experiments/rise_policy_input.json').read_bytes())
def digest(p):
    b=p.read_bytes()
    if p.suffix in ('.py','.md','.csv','.json'):b=b.replace(b'\r\n',b'\n')
    return hashlib.sha256(b).hexdigest()
assert digest(base/'records/experiments/rise-policy-input/protocol.md')==cfg['protocol_sha256']
for path,h in cfg['dependencies'].items():assert digest(base/path)==h
imu=out.parent/'rise-tilt-direction'
assert digest(imu/'mount.json')==cfg['mount_sha256']
mount=json.loads((imu/'mount.json').read_bytes())
def read(file):
    with file.open(encoding='utf8') as f:return list(csv.DictReader(f))
def save(file,rows):
    path=out/file
    if '--write' in sys.argv:
        with path.open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,list(rows[0]),lineterminator=chr(10))
            writer.writeheader()
            for row in rows:
                writer.writerow({k:f'{float(v):.9f}' if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    for old,new in zip(read(path),rows,strict=True):
        assert old.keys()==new.keys()
        for k,v in new.items():
            if isinstance(v,(float,np.floating)): assert abs(float(old[k])-v)<2e-5,(k,old[k],v)
            else: assert old[k]==str(v),(k,old[k],v)
path=base/cfg['model']['model']
assert digest(path)==cfg['model']['model_sha256']
opt=ort.SessionOptions()
opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
session=ort.InferenceSession(path.read_bytes(),sess_options=opt,providers=['CPUExecutionProvider'])
input_key=session.get_inputs()[0].name
names=cfg['names'];home=np.array(cfg['home'],np.float32);stand=np.array(cfg['stand'],np.float32)
limits=np.array(cfg['limits'],np.float32);knees=[3,12]
assert names[11]=='right_hip_pitch' and cfg['blend']==25
TOL=2e-5
def up(q):
    a,b,c,d=q/np.linalg.norm(q)
    return np.array([2*(b*d-a*c),2*(a*b+c*d),1-2*(b*b+c*c)])
def rotate(q,x):
    a,*r=q/np.linalg.norm(q)
    return x+2*np.cross(r,a*x+np.cross(r,x))
def evaluate(obs,hist,prev,support):
    x=obs.copy()
    x[6:20]+=home-stand
    x[34:48]=hist
    x[48:]=0
    assert x.shape==(61,) and np.isfinite(x).all()
    action=session.run(None,{input_key:x[None]})[0].reshape(14)
    goal=stand+action
    bounded=np.clip(goal,*limits.T)
    limited=prev+np.clip(bounded-prev,-.04,.04)
    cmd=limited.copy()
    if support:
        rate=(-x[5]*x[1]+x[4]*x[2])/max(1e-6,np.hypot(x[4],x[5]))
        damping=-np.sign(rate)*min(.04,.02*max(abs(rate)-.30,0.))
        dest=np.clip(cmd[11]+damping,*limits[11])
        cmd[11]=prev[11]+np.clip(dest-prev[11],-.04,.04)
    assert np.isfinite(cmd).all() and np.max(abs(cmd-prev))<=.040002
    return dict(action=action,bounded=bounded,limited=limited,cmd=cmd)

ages={}
for r in read(imu/'periods.csv'):
    if r['signal']!='base_ang_vel':continue
    for k in range(max(351,int(r['start'])),min(400,int(r['last']))+1):
        ages[r['dataset'],r['scene'],int(r['world']),k]=int(r['age_ms'])//20
assert sum(t>=396 for _,_,_,t in ages)==455
assert digest(base/'records/experiments/rise-policy-input/timing.md')=='784afccefa1e08b6151c37bdc6c863789936bc6ab02381de1d2db8787809c58c'
events=[];timeline=[];projection=[]
verified=[];detail=[];summary=[];accum=[]
for dataset,digest0 in cfg['sources'].items():
    src=out.parent/dataset
    meta=json.loads((src/'receipt.json').read_bytes())
    assert digest(src/'states.npz')==meta['packet_hash']==digest0
    with np.load(src/'states.npz') as packet:data=dict(packet)
    arms=sorted(meta['scenes']) if 'scenes' in meta else meta.get('order',['original-a','original-b','pitch'])
    for j,arm in enumerate(arms):
        for w in cfg['worlds'] if dataset=='rise-pitch-repeat' else [297]:
            i=meta['worlds'].index(w)
            if 'scenes' in meta:
                get=lambda key:data[arm+'_'+key]
                first=int(get('k')[0])
            else:
                get=lambda key:data[key][j]
                first=349
                assert get('offset')[396-first-3,i]>=24
            primary=dataset in ('rise-hip-trial','rise-pitch-repeat')
            def past(t):
                # Recorded raw policy outputs persist in history. When either knee gap
                # grows >0.04 rad twice, both knee entries use the previous command.
                idx=t-first
                a=get('policy')[idx-3:idx,i]
                b=get('proposed')[idx-3:idx,i]
                return list(abs(stand+a-b)[:,knees])
            def history(a,gap,prev):
                y=a.copy()
                replace=bool((np.diff(gap,axis=0)>.04).all(axis=0).any())
                if replace:y[knees]=prev[knees]-stand[knees]
                return y,replace
            if (dataset,w) in [('rise-hip-trial',297),('rise-pitch-repeat',677)]:
                ident0=dict(world=w,scene=arm)
                def state(k):
                    idx=k-first
                    v=get('v')[idx,i,3:6].astype(float)
                    deg=np.degrees(np.arccos(np.clip(up(get('q')[idx,i,3:7].astype(float))[2],-1,1)))
                    head,l,r=get('loads')[idx,i]
                    return dict(k=k,tilt=deg,speed=np.linalg.norm(v),head=head,left=l,right=r)
                rows={t:state(t) for t in range(first,402)}
                def onset(key,limit):
                    t=401
                    while t>=first and rows[t][key]>limit:t-=1
                    return t+1 if t<401 else ''
                def event(key,predicate,hits):
                    return next((t for t in range(380,403-hits) if all(predicate(rows[u][key]) for u in range(t,t+hits))),'')
                events.append(dict(**ident0,first=first,speed_401=onset('speed',1.),tilt_401=onset('tilt',15.),
                    low_left=event('left',lambda a:a<.1,3),head_load=event('head',lambda a:a>0,1)))
                segment=[]
                for t in range(374,401):
                    n=t-first
                    prev=get('prev')[n,i];obs=get('obs')[n,i]
                    support=not bool(get('head')[n,i]) and min(get('loads')[n,i,1:])>=.1
                    hist,_=history(get('policy')[n-1,i],past(t),prev)
                    baseline=evaluate(obs,hist,prev,support)
                    parity=max(np.max(abs(baseline[key]-get(orig)[n,i])) for key,orig in [('action','policy'),('cmd','received')])
                    assert parity<TOL,(arm,t,parity)
                    alt=obs.copy()
                    if w==297:
                        alt[3:6]=-up(get('q')[n,i,3:7].astype(float))*np.linalg.norm(obs[3:6])
                    else:
                        assert ages[dataset,arm,w,t]==ages[dataset,arm,w,t-1]==1
                        dv=get('v')[n,i,3:6].astype(float)-get('v')[n-1,i,3:6].astype(float)
                        alt[:3]+=rotate(np.array(mount[str(w)]),dv)
                    ref=evaluate(alt,hist,prev,support)
                    delta=ref['cmd']-baseline['cmd']
                    row=dict(**ident0,**rows[t],parity=parity,mode='gravity' if w==297 else 'sync',
                        max_delta=max(abs(delta)),joint=names[np.argmax(abs(delta))] if max(abs(delta))>TOL else '',
                        left_knee=delta[3],head_pitch=delta[6],right_hip_yaw=delta[9])
                    timeline.append(row)
                    if w==677:
                        # Upper limit on usefulness of first-order prediction with known delay.
                        pred=obs.copy();pred[:3]+=obs[:3]-get('obs')[n-1,i,:3]
                        test=evaluate(pred,hist,prev,support)
                        segment.append(dict(k=t,gyro=np.linalg.norm(obs[:3]-alt[:3]),
                            projected_gyro=np.linalg.norm(pred[:3]-alt[:3]),cmd=np.mean(abs(delta)),
                            projected_cmd=np.mean(abs(test['cmd']-ref['cmd']))))
                for left,right in [(374,385),(386,390),(391,400)]:
                    if segment:
                        interval=[a for a in segment if left<=a['k']<=right]
                        assert len(interval)==right-left+1
                        projection.append(dict(**ident0,start=left,last=right,**{key:np.mean([a[key] for a in interval])
                            for key in ('gyro','projected_gyro','cmd','projected_cmd')}))
            gap=past(396)
            memory=get('policy')[395-first,i]
            last=get('prev')[396-first,i]
            for k in range(396,401):
                n=k-first
                prev=get('prev')[n,i];obs=get('obs')[n,i]
                support=not bool(get('head')[n,i]) and min(get('loads')[n,i,1:])>=.1
                hist,changed=history(get('policy')[n-1,i],past(k),prev)
                baseline=evaluate(obs,hist,prev,support)
                extra=0.
                if dataset=='rise-turn-clock' and meta['scenes'][arm]['fired']==k:extra=-.02
                def post(x):
                    cmd=x.copy();cmd[11]+=extra
                    return cmd
                rolled,rep=history(memory,gap,last)
                chained=evaluate(obs,rolled,last,support)
                gap=(gap+[abs(stand+chained['action']-chained['cmd'])[knees]])[-3:]
                memory=chained['action'];last=post(chained['cmd'])
                ident=dict(dataset=dataset,world=w,scene=arm,k=k)
                err=lambda a,b:float(np.max(abs(a-b)))
                row=dict(**ident,refresh=int(changed),support=int(support),extra=extra,rolled_refresh=int(rep),
                    request_err=err(baseline['action'],get('policy')[n,i]),
                    feedback_err=err(baseline['cmd'],get('proposed')[n,i]),
                    received_err=err(post(baseline['cmd']),get('received')[n,i]),
                    rolled_request_err=err(memory,get('policy')[n,i]),
                    rolled_target_err=err(last,get('received')[n,i]))
                verified.append(row)
                if not primary:continue
                assert not extra
                gravity=obs.copy()
                gravity[3:6]=-up(get('q')[n,i,3:7].astype(float))*np.linalg.norm(obs[3:6])
                gyro=obs.copy();gyro[:3]=get('v')[n,i,3:6]
                age=ages[dataset,arm,w,k]
                fresh=obs.copy()
                dv=get('v')[n,i,3:6].astype(float)-get('v')[n-age,i,3:6].astype(float)
                fresh[:3]+=rotate(np.array(mount[str(w)]),dv)
                smooth=obs.copy()
                smooth[3:6]=-vertical_from_five(get('obs')[n-4:n+1,i,:6])*np.linalg.norm(obs[3:6])
                for mode,alt in [('gravity',gravity),('gyro',gyro),('sync',fresh),('five',smooth)]:
                    if mode in ('gravity','five'):np.testing.assert_array_equal(alt[:3],obs[:3])
                    else:np.testing.assert_array_equal(alt[3:6],obs[3:6])
                    np.testing.assert_array_equal(alt[6:],obs[6:])
                    test=evaluate(alt,hist,prev,support)
                    delta={key:test[key]-v for key,v in baseline.items()}
                    if mode=='sync' and not age:assert not np.any(delta['action']) and not np.any(delta['cmd'])
                    metrics=dict(**ident,mode=mode,age_ms=20*age)
                    for key,change in delta.items():
                        metrics[key+'_max']=float(abs(change).max())
                        metrics[key+'_n']=int((abs(change)>TOL).sum())
                    metrics['joint']=names[np.argmax(abs(delta['cmd']))] if metrics['cmd_n'] else ''
                    summary.append(metrics)
                    for u,joint in enumerate(names):
                        detail.append(dict(**ident,mode=mode,joint=joint,previous=prev[u],
                            request=stand[u]+baseline['action'][u],target=baseline['cmd'][u],
                            **{key:change[u] for key,change in delta.items()}))
assert len(verified)==455 and len(summary)==1200 and len(detail)==16800
for k in ('request_err','feedback_err','received_err','rolled_request_err','rolled_target_err'):
    m=max(verified,key=lambda r:r[k]);print(k,m[k],m['scene'],m['world'],m['k'])
    assert m[k]<TOL
assert all(r['refresh']==r['rolled_refresh'] for r in verified)
save('parity.csv',verified);save('responses.csv',summary)
save('focus.csv',[r for r in detail if r['world'] in (297,439,677) and r['scene'] in ('p3-cap','original-1') and r['k'] in (397,398)])

assert (len(events),len(timeline),len(projection))==(20,540,24)
save('timeline.csv',timeline);save('events.csv',events);save('projection.csv',projection)
print('timing',len(timeline),'max_error',max(r['parity'] for r in timeline))
assert digest(base/'records/experiments/rise-policy-input/blend.md')=='cc8436236a9a0d30ee37c43d4bb677a3b854538b216531785137a9abb52bc14a'
def envelope(obs,action,prev,support,alpha):
    # Clamp(blend(x),low,high) then add feedback and clamp again.
    lo=prev+np.clip(limits[:,0].astype(float)-prev,-.04,.04)
    hi=prev+np.clip(limits[:,1].astype(float)-prev,-.04,.04)
    d=np.zeros(14)
    if support:
        rate=(-obs[5]*obs[1]+obs[4]*obs[2])/max(1e-6,np.hypot(obs[4],obs[5]))
        d[11]=-np.sign(rate)*min(.04,.02*max(abs(rate)-.30,0.))
    lower=np.clip(lo+d,lo,hi)
    upper=np.clip(hi+d,lo,hi)
    c=alpha*(stand.astype(float)+action)+d
    return c,lower,upper
def feasible(prev,alpha,orig,c,low,high):
    # Invert the monotone piecewise-linear map for (1-alpha)*preblend.
    # Keep saturated plateaus. Pad to cover float32 arithmetic.
    eps=3e-6
    assert np.all((orig>=low-eps)&(orig<=high+eps))
    a=(1-alpha)*(prev-.04-eps);b=(1-alpha)*(prev+.04+eps)
    a=np.where(orig>low+eps,np.maximum(a,orig-eps-c),a)
    b=np.where(orig<high-eps,np.minimum(b,orig+eps-c),b)
    assert (a<=b).all()
    for edge in (a,b):assert np.max(abs(np.clip(edge+c,low,high)-orig))<eps+1e-10
    return a,b
blend=[]
for dataset0 in ['rise-pitch-repeat']:
    src=out.parent/dataset0
    meta=json.loads((src/'receipt.json').read_bytes())
    with np.load(src/'states.npz') as packet:data=dict(packet)
    i=meta['worlds'].index(677)
    for j,arm in enumerate(meta['order']):
        get=lambda key:data[key][j]
        for t in range(352,374):
            n=t-349
            offset=int(get('offset')[n,i]);assert offset==t-347 and offset<27
            alpha=min(1.,(offset+1)/25)
            prev=get('prev')[n,i].astype(float)
            obs=get('obs')[n,i];hist=get('policy')[n-1,i]
            support=not bool(get('head')[n,i]) and min(get('loads')[n,i,1:])>=.1
            assert ages[dataset0,arm,677,t]==1
            alt=obs.copy()
            dv=get('v')[n,i,3:6].astype(float)-get('v')[n-1,i,3:6].astype(float)
            alt[:3]+=rotate(np.array(mount['677']),dv)
            y0=evaluate(obs,hist,prev,support)
            assert np.max(abs(y0['action']-get('policy')[n,i]))<TOL
            y1=evaluate(alt,hist,prev,support)
            orig=get('received')[n,i].astype(float)
            c,low,high=envelope(obs,get('policy')[n,i],prev,support,alpha)
            a,b=feasible(prev,alpha,orig,c,low,high)
            eps=3e-6
            c1,l1,h1=envelope(alt,y1['action'],prev,support,alpha)
            left=np.clip(a+c1,l1,h1)-orig
            right=np.clip(b+c1,l1,h1)-orig
            if alpha==1:
                assert np.max(abs(left-(y1['cmd']-orig)))<eps and np.max(abs(y0['cmd']-orig))<eps
            for u,name in enumerate(names):
                code='plus' if left[u]>TOL else 'minus' if right[u]<-TOL else 'small' if max(abs(left[u]),abs(right[u]))<=TOL else 'uncertain'
                blend.append(dict(scene=arm,k=t,alpha=alpha,joint=name,original=orig[u],
                    raw_delta=y1['action'][u]-y0['action'][u],lo=left[u],hi=right[u],code=code))
assert len(blend)==2464
save('blend.csv',blend)
print('blend',len(blend),'joint intervals checked')
assert digest(base/'records/experiments/rise-policy-input/pair.md')=='0929ac526b1a6ff2c1e43515180267e9e73416ec7f7c45f9c213f1033c2e4695'
assert digest(imu/'lags.json')==cfg['lags_sha256']
initial=json.loads((imu/'lags.json').read_bytes())
def transport(now,last,delays):
    if delays!=(1,1):return now.copy()
    x=now.copy()
    x[:3]+=now[:3]-last[:3]
    dr=-.01*(x[:3].astype(float)+now[:3])
    mag=np.linalg.norm(dr)
    cross=np.cross(dr,now[3:6])
    x[3:6]+=np.sinc(mag/np.pi)*cross+.5*np.sinc(mag/(2*np.pi))**2*np.cross(dr,cross)
    return x
def direction(x):return np.sign(np.cross(x[3:6],x[:3])[2])
def get_delays(w,arm,t):
    vals=[]
    for signal in ('base_ang_vel','projected_gravity'):
        r=periods[arm,w,signal]
        val=next((int(z['age_ms'])//20 for z in r if int(z['start'])<=t<=int(z['last'])),None)
        if val is None:
            assert t<min(int(z['start']) for z in r)
            val=initial['obs-delay.actor.'+signal+'._current_lags'][str(w)]
        vals.append(val)
    return tuple(vals)
periods={}
for r in read(imu/'periods.csv'):
    if r['dataset']=='rise-pitch-repeat':
        periods.setdefault((r['scene'],int(r['world']),r['signal']),[]).append(r)
pairs=[]
for j,arm in enumerate(meta['order']):
    get=lambda key:data[key][j]
    for w in [297,439]:
        i=meta['worlds'].index(w)
        for t in range(396,401):
            n=t-349;obs=get('obs')[n,i]
            delays=get_delays(w,arm,t)
            assert delays!=(1,1)
            np.testing.assert_array_equal(transport(obs,get('obs')[n-1,i],delays),obs)
    for w,left,right in [(677,352,368),(677,369,381),(465,396,400)]:
        i=meta['worlds'].index(w);rot=np.array(mount[str(w)])
        block=[]
        for t in range(left,right+1):
            n=t-349
            prev=get('prev')[n,i].astype(float)
            obs=get('obs')[n,i]
            support=not bool(get('head')[n,i]) and min(get('loads')[n,i,1:])>=.1
            offset=int(get('offset')[n,i]);assert offset>=0
            hist=get('policy')[n-1,i].copy()
            if offset>=27:
                gaps=abs(stand+get('policy')[n-3:n,i]-get('proposed')[n-3:n,i])[:,knees]
                if (np.diff(gaps,axis=0)>.04).all(axis=0).any():hist[knees]=prev[knees]-stand[knees]
            alpha=min(1.,(offset+1)/25)
            delays=get_delays(w,arm,t)
            assert delays==(1,1)
            # The prediction consumes only recorded observations and a delay flag.
            new=transport(obs,get('obs')[n-1,i],delays)
            def ideal(h):
                return np.r_[rotate(rot,get('v')[h,i,3:6].astype(float)),
                    -rotate(rot,up(get('q')[h,i,3:7].astype(float)))]
            res=obs[:6]-ideal(n-1)
            assert max(abs(res[:3]))<.06001 and max(abs(res[3:]))<.03001
            reference=obs.copy();reference[:6]=res+ideal(n)
            truth=np.r_[get('v')[n,i,3:6],-up(get('q')[n,i,3:7].astype(float))]
            orig=get('received')[n,i].astype(float)
            raw=get('policy')[n,i]
            y0=evaluate(obs,hist,prev,support)
            assert np.max(abs(y0['action']-raw))<TOL
            c,low,high=envelope(obs,raw,prev,support,alpha)
            a,b=feasible(prev,alpha,orig,c,low,high)
            yref=evaluate(reference,hist,prev,support)
            c2,l2,h2=envelope(reference,yref['action'],prev,support,alpha)
            metrics={}
            for label,x in [('old',obs),('new',new)]:
                y=evaluate(x,hist,prev,support)
                c1,l1,h1=envelope(x,y['action'],prev,support,alpha)
                # Piecewise linear difference extrema at interval endpoints and clamp knots.
                grid=np.clip(np.stack([a,b,l2-c2,h2-c2,l1-c1,h1-c1]),a,b)
                diff=np.clip(grid+c1,l1,h1)-np.clip(grid+c2,l2,h2)
                mn,mx=diff.min(0),diff.max(0)
                metrics[label+'_raw']=np.mean(abs(y['action']-yref['action']))
                metrics[label+'_lo']=np.maximum(np.maximum(mn,-mx),0).mean()
                metrics[label+'_hi']=np.maximum(abs(mn),abs(mx)).mean()
                metrics[label+'_wrong']=int(direction(x)!=direction(truth))
            block.append(metrics)
        result={k:(sum if k.endswith('wrong') else np.mean)([v[k] for v in block]) for k in block[0]}
        ok=result['new_hi']<result['old_lo'] and result['new_wrong']<=result['old_wrong']
        pairs.append(dict(world=w,scene=arm,start=left,last=right,**result,passed=int(ok)))
assert len(pairs)==24
save('pair.csv',pairs)
print('paired IMU comparison',sum(r['passed'] for r in pairs),'of',len(pairs))
