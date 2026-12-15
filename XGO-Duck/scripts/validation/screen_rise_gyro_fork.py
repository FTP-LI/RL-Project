"""Test only stale gyro when gravity has already refreshed."""
from recount_rise_prediction_axes import (write,base,src,prepare,save,read,json,np,stand,knees,rotate,
    evaluate,envelope,feasible,stages,bounds,direction,digest)
from filter_rise_prediction_axes import correct
folder=base/'records/reports/rise-gyro-fork'
src.out=folder
trial=folder.parent/'rise-gyro-trial'
meta=json.loads((trial/'receipt.json').read_bytes())
assert digest(trial/'states.npz')==meta['packet_hash']
with np.load(trial/'states.npz') as z:data=dict(z)
mount=json.loads((folder/'mount.json').read_bytes())
audit=[]
for j,arm in enumerate(meta['order']):
    for w in (167,223,297,346,352,439,465,677):
        i=meta['worlds'].index(w)
        get=lambda key:data[key][j,:,i]
        records=[]
        count=0
        for t in range(353,401):
            n=t-349;offset=int(get('offset')[n])
            samples=get('obs')[n-2:n+1]
            ages=get('ages')[n-2:n+1]
            if offset<3 or tuple(ages[-1])!=(1,0) or not (ages[:,0]==1).all():continue
            count+=1
            obs=samples[-1];rot=np.array(mount[str(w)])
            # For synchronized gravity use the original signal. Check the gyro age
            # against the simulated mounting and the original component noise bound.
            def vel(h):return rotate(rot,get('v')[h,3:6].astype(float))
            for r in range(3):assert max(abs(samples[-1-r,:3]-vel(n-r-1)))<.06001
            # Evaluate the same continuous increment and sign guards as the actual filter.
            delta=np.diff(samples[:,:3].astype(float),axis=0)
            if not np.any((np.min(abs(delta),axis=0)>.12)&(delta[0]*delta[1]>0)):continue
            full=obs.copy();full[:3]+=obs[:3]-samples[-2,:3]
            half=obs.copy();half[:3]+=.5*(obs[:3]-samples[-2,:3])
            if min(direction(full)*direction(obs),direction(half)*direction(obs))<=0:continue
            np.testing.assert_array_equal(obs,get('sensed')[n])
            ref=obs.copy();ref[:3]+=vel(n)-vel(n-1)
            prev=get('prev')[n].astype(float)
            support=not bool(get('head')[n]) and min(get('loads')[n,1:])>=.1
            hist=get('policy')[n-1].copy()
            if offset>=27:
                gaps=abs(stand+get('policy')[n-3:n]-get('target')[n-3:n])[:,knees]
                if (np.diff(gaps,axis=0)>.04).all(axis=0).any():hist[knees]=prev[knees]-stand[knees]
            alpha=min(1.,(offset+1)/25)
            fn=lambda x:evaluate(x,hist,prev,support)
            assert max(abs(fn(obs)['action']-get('policy')[n]))<2e-5
            a,b=feasible(prev,alpha,get('received')[n].astype(float),*envelope(obs,get('policy')[n],prev,support,alpha))
            cmd=lambda x:envelope(x,fn(x)['action'],prev,support,alpha)
            target=cmd(ref)
            records.append([t,*[v.mean() for x in (obs,half) for v in bounds(a,b,cmd(x),target)]])
        avg=np.mean(records,axis=0)[1:] if records else ['']*4
        audit.append(dict(scene=arm,world=w,eligible=count,applied=len(records),
            first=int(records[0][0]) if records else '',old_min=avg[0],old_max=avg[1],new_min=avg[2],new_max=avg[3],
            result='held' if not records else 'improved' if avg[0]>avg[3] else 'review'))
assert len(audit)==24
save('screen.csv',audit)
print('Checked gyro-only delay',[(r['world'],r['result']) for r in audit if r['applied']])
