"""Verify the baseline first. Apply one observation-only enable condition."""
from pathlib import Path
import json,sys
import numpy as np
write='--write' in sys.argv
if write:sys.argv.remove('--write')
import recount_rise_policy_input as source
from recount_rise_policy_input import (base,meta,data,stand,knees,mount,rotate,up,transport,
    get_delays,feasible,envelope,direction,evaluate,TOL,digest)
plan=json.loads((base/'configs/experiments/rise_prediction_gate.json').read_bytes())
assert digest(Path(source.__file__))==plan['source_sha256']
assert digest(base/'records/experiments/rise-prediction-gate/protocol.md')==plan['protocol_sha256']
source.out=base/'records/reports/rise-prediction-gate'
if write:sys.argv.append('--write')

def select(samples,delays,continuous):
    if delays!=(1,1) or not continuous:return False
    diff=np.diff(samples[:,:3].astype(float),axis=0)
    # Same axis, same sign, two consecutive increments beyond the noise envelope.
    return bool(np.any((np.min(abs(diff),axis=0)>2*plan['noise'])&(diff[0]*diff[1]>0)))

assert not select(np.array([[0,0,0],[.12,0,0],[.24,0,0]]),(1,1),True)
for v,ok in [([.30,0,0],True),([0,0,0],False),([.15,.15,0],False)]:
    assert select(np.array([[0,0,0],[.15,0,0],v]),(1,1),True)==ok
assert digest(base/'records/experiments/rise-prediction-gate/sign.md')=='bfe31256f5c5f5e38f3e76f9c71774e355994a220cb2b021ea52bbdf66fdca84'
for prefix,sign_check,windows in [
    ('',False,plan['eval_windows']),
    ('sign-',True,plan['eval_windows']),
    ('extra-',True,[(465,355,368),(465,369,381),(465,382,395)])]:
    pairs=[];frames=[];summary=[];joints=[]
    for j,arm in enumerate(meta['order']):
        get=lambda key:data[key][j]
        for w in [297,439]:
            i=meta['worlds'].index(w)
            for t in range(396,401):
                n=t-349;obs=get('obs')[n,i]
                delays=get_delays(w,arm,t)
                assert delays!=(1,1)
                np.testing.assert_array_equal(transport(obs,get('obs')[n-1,i],delays),obs)
        for w,left,right in windows:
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
                samples=get('obs')[n-2:n+1,i]
                continuous=all(get_delays(w,arm,t-h)[0]==1 for h in (1,2))
                fired=select(samples,delays,continuous)
                new=transport(obs,samples[-2],delays) if fired else obs.copy()
                if sign_check and direction(obs)*direction(new)<=0:
                    new=obs.copy()
                    fired=False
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
                metrics={};parts={}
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
                    parts[label+'_lo']=np.maximum(np.maximum(mn,-mx),0)
                    parts[label+'_hi']=np.maximum(abs(mn),abs(mx))
                    parts[label+'_raw']=abs(y['action']-yref['action'])
                if prefix=='extra-' and fired and left==369:
                    for u,joint in enumerate(source.names):
                        joints.append(dict(scene=arm,k=t,joint=joint,**{k:v[u] for k,v in parts.items()}))
                if not fired:
                    np.testing.assert_array_equal(obs,new)
                    for key in y:np.testing.assert_array_equal(y[key],y0[key])
                vel=[ideal(n-h)[:3] for h in range(4)]
                for h in range(3):assert max(abs(samples[2-h,:3]-vel[h+1]))<.06001
                assert continuous
                real=vel[0]-vel[1]
                old=vel[1]-vel[2]
                curvature=old-real
                inc=samples[2,:3].astype(float)-samples[1,:3]
                noise=inc-old
                residual=inc-real
                cross=2*np.dot(curvature,noise)
                assert abs(residual@residual-(curvature@curvature+noise@noise+cross))<1e-12
                rec=dict(world=w,scene=arm,start=left,k=t,fired=int(fired),
                    real=np.linalg.norm(real),curvature=np.linalg.norm(curvature),
                    noise=np.linalg.norm(noise),cross=cross,residual=np.linalg.norm(residual),**metrics)
                frames.append(rec);block.append(rec)
    
            on=[r for r in block if r['fired']]
            old_err=sum(r['old_lo'] for r in on)/max(len(on),1)
            new_err=sum(r['new_hi'] for r in on)/max(len(on),1)
            before=sum(r['old_wrong'] for r in block);after=sum(r['new_wrong'] for r in block)
            good=(old_err>new_err if on else w==465) and after<=before
            pairs.append(dict(world=w,scene=arm,start=left,last=right,fired=len(on),
                old_min=old_err if on else '',new_max=new_err if on else '',
                wrong_before=before,wrong_after=after,passed=int(good)))
    for w,left,right in windows:
        sub=[r for r in frames if r['start']==left and r['world']==w]
        def rms(key):return np.sqrt(np.mean([r[key]**2 for r in sub]))
        cross=np.mean([r['cross'] for r in sub])
        assert abs(rms('residual')**2-rms('curvature')**2-rms('noise')**2-cross)<1e-12
        summary.append(dict(world=w,start=left,last=right,n=len(sub),fired=sum(r['fired'] for r in sub),
            motion=rms('real'),curvature=rms('curvature'),noise=rms('noise'),cross=cross,
            error=rms('residual'),old_wrong=sum(r['old_wrong'] for r in sub),
            new_wrong=sum(r['new_wrong'] for r in sub),
            passed=sum(r['passed'] for r in pairs if r['start']==left and r['world']==w)))
    assert len(pairs)==8*len(windows) and len(frames)==8*sum(c-b+1 for _,b,c in windows)
    source.save(prefix+'windows.csv',pairs);source.save(prefix+'frames.csv',frames);source.save(prefix+'summary.csv',summary)
    print('Checked',len(frames),'samples, passed',sum(r['passed'] for r in pairs),'of',len(pairs),prefix)
assert len(joints)==74*14
source.save('joints.csv',joints)
