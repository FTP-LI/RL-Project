"""Matched handoff test on all archived development windows."""
from recount_rise_prediction_axes import cfg,meta,prepare,archive,active,base,digest,save,src,direction,np
from filter_rise_prediction_axes import correct
assert digest(base/'records/experiments/rise-prediction-axes/half.md')=='87106c1639f631c0270293dbb7a4a013070c2e1b6b03f3d111c381ab0ca0616e'
results=[];details=[]
for w,left,right in cfg['windows']:
    for j,arm in enumerate(meta['order']):
        block=[]
        for t in range(left,right+1):
            samples,delay,continuous,compare,alpha=prepare(w,j,t)
            ages=[src.get_delays(w,arm,t-i) for i in (2,1,0)]
            old=samples[-1]
            fired,pred=active(samples,delay,continuous)
            new,on=correct(samples,ages)
            assert fired==bool(int(archive[w,arm,t]['fired']))
            if on:
                assert fired and direction(new)==direction(old)
                np.testing.assert_array_equal(new[3:],pred[3:])
                np.testing.assert_allclose(new[:3]-old[:3],.5*(pred[:3]-old[:3]),atol=5e-7,rtol=0)
            else:np.testing.assert_array_equal(new,old)
            rec=dict(world=w,scene=arm,start=left,k=t,full=int(fired),fired=int(on))
            for label,x in [('old',old),('both',pred if fired else old),('half',new)]:
                vals,wrong=compare(x)
                lo,hi=vals['cmd']
                rec[label+'_lo']=lo.mean();rec[label+'_hi']=hi.mean()
                rec[label+'_wrong']=wrong
                for joint in ('left_ankle','head_roll'):
                    u=src.names.index(joint)
                    rec[label+'_'+joint]=.5*(lo[u]+hi[u])
            block.append(rec);details.append(rec)
        sub=[a for a in block if a['fired']]
        def avg(key):return np.mean([r[key] for r in sub]) if sub else ''
        old=sum(a['old_wrong'] for a in block)
        new=sum(a['half_wrong'] for a in block)
        status='held' if not sub and w==465 else 'improved' if sub and avg('half_hi')<avg('old_lo') and new<=old else 'review'
        results.append(dict(world=w,scene=arm,start=left,last=right,fired=len(sub),full=sum(a['full'] for a in block),
            old_wrong=old,half_wrong=new,status=status,**{k:avg(k) for k in ['old_lo','old_hi','both_lo','both_hi','half_lo','half_hi']}))
for w in [297,439]:
    for j,arm in enumerate(meta['order']):
        for k in range(396,401):
            obs=src.data['obs'][j,k-351:k-348,meta['worlds'].index(w)]
            value,trigger=correct(obs,[src.get_delays(w,arm,k-i) for i in (2,1,0)])
            assert not trigger
            np.testing.assert_array_equal(obs[-1],value)
assert len(results)==48 and len(details)==608
save('candidate.csv',results);save('responses.csv',details)
print('Half gyro',[(key,sum(r['status']==key for r in results)) for key in ['improved','held','review']])
