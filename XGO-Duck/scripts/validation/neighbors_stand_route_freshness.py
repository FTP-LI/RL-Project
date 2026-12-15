"""Compare the existing 3-world vote with a unanimous vote over all other reference worlds."""
from recount_stand_route_freshness import out,spec,windows,emit,np,json
cfg=json.loads((out.parents[2]/'configs/experiments/stand_foot_batch.json').read_bytes())
with np.load(out.parent/cfg['reference']/'states.npz') as z:
    foot=z['feet'][:,52:].transpose(2,0,1,3).reshape(9000,2).all(-1)
rows=[];details=[];bad=[]
for role in spec['roles']:
    with np.load(out/(role+'.npz')) as z:
        vote=foot[z['neighbors']].all(-1)
        fourth=z['fourth']
        assert not (z['worlds'][fourth//900]==np.arange(896)).any()
        assert not (fourth[:,:,None]//900==z['neighbors']//900).any()
        four=vote&foot[fourth]
        unanimous=z['dissent']==0
        assert not (unanimous&~four).any()
        ok=z['flags']==15
        w=windows(ok)
        for rule,v in [('three',vote),('four',four),('all',unanimous)]:
            est=v[:-2]&v[1:-1]&v[2:]&z['gate']
            x=windows(est)
            for name,b,p in [('steps',ok,est),('original',w[:1],x[:1]),('all_windows',w,x)]:
                fp=p&~b;miss=b&~p
                if name=='all_windows' and rule!='all':
                    for issue,mask in [('fp',fp),('miss',miss)]:
                        for j in np.flatnonzero(mask.any(0)):
                            ends=np.flatnonzero(mask[:,j])+550
                            bad.append(dict(role=role,rule=rule,issue=issue,world=j,count=len(ends),first=ends[0],last=ends[-1]))
                rows.append(dict(role=role,rule=rule,basis=name,total=b.size,eligible=b.sum(),
                    fp=fp.sum(),miss=miss.sum(),fp_worlds=fp.any(0).sum(),miss_worlds=miss.any(0).sum()))
        for i in [316,584,677]:
            for k in range(200):
                details.append(dict(role=role,world=i,step=k+401,truth_bits=z['flags'][k,i],imu=int(z['gate'][k,i]),
                    vote=int(vote[k+2,i]),four=int(four[k+2,i]),dissent=z['dissent'][k+2,i],available=10-int(i in z['worlds']),all_judge=int(est[k,i])))
emit('disagreements',bad);emit('neighbors',rows);emit('focus',details)
print('Checked three vote rules over 2 x 51 windows per world')
