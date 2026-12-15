"""Confirm real entry, first sustained slew limit and foot response, without consulting outcomes for control."""
from recount_rise_head_query import meta,np,src,load,read_csv,emit,check
summary={(r['tag'],r['arm']):r for r in read_csv(check(src/'summary.csv'))}
rows=[];profiles=[];guards=[];alllegs=[*range(5),*range(9,14)]
for tag,snap in meta['snapshots'].items():
    z=load(tag)
    for j,arm in enumerate(snap['order']):
        row=summary[tag,arm];k0=snap['clock']
        entry=int(row['entry']);ix=entry-k0
        assert ix>=0 and np.array_equal(z['offset'][j,ix:ix+25],np.arange(25))
        assert np.all(z['offset'][j,:ix]<0)
        name=dict(tag=tag,arm=arm,entry=entry,stable=int(row['stable']))
        series={}
        for field in ['loads','head','obs','q','v','received','prev']:
            series[field]=np.concatenate((z['pre_'+field][-10:],z[field][j]))[ix:ix+35].astype(float)
        u=series['received'];prev=series['prev']
        np.testing.assert_allclose(u[:-1],prev[1:],atol=2e-5,rtol=0)
        dq=u-prev;assert np.max(abs(dq))<=.040002
        limits=np.sign(dq)*(np.abs(dq)>=.04-2e-6)
        q=series['q'];v=series['v'];obs=series['obs'];loads=series['loads']
        speed=np.linalg.norm(v[:,3:6],axis=1)
        tilt=np.degrees(np.arccos(np.clip(1-2*np.square(q[:,4:6]).sum(1),-1,1)))
        seen=np.degrees(np.arccos(np.clip(-obs[:,5]/np.linalg.norm(obs[:,3:6],axis=1),-1,1)))
        first={}
        for col in alllegs:
            start=np.flatnonzero(limits[10:-1,col]*limits[11:,col]==1)
            if len(start):first[col]=int(start[0])
        hit=min(first.values(),default=25)
        joints=[meta['names'][i] for i in first if first[i]==hit]
        def grab(a,t):
            return a[10+t] if t<25 else ''
        off=np.flatnonzero(loads[10:,1:].min(1)<.10)
        rows.append(dict(**name,wait=ix,tilt=tilt[10],observed=seen[10],speed=speed[10],left=loads[10,1],right=loads[10,2],
                        first_age=hit if hit<25 else '',joints=' '.join(joints),
                        L0=grab(loads[:,1],hit),R0=grab(loads[:,2],hit),L2=grab(loads[:,1],hit+2),R2=grab(loads[:,2],hit+2),
                        first_low=off[0] if len(off) else '',peak=speed[10:].max(),saturated=int(np.count_nonzero(limits[10:,alllegs]))))
        for i in range(35):
            profiles.append(dict(**name,k=entry+i-10,age=i-10,left=loads[i,1],right=loads[i,2],head=int(series['head'][i]),speed=speed[i],tilt=tilt[i],
                         observed=seen[i],**{meta['names'][c]:int(limits[i,c]) for c in alllegs}))
        for a in range(0,ix+1):
            i=a+10-ix
            assert i>=0
            valid=bool(not series['head'][i] and min(loads[i,1:])>=.1 and q[i,2]>=.11916 and seen[i]<=19 and np.linalg.norm(obs[i,:3])<=1.)
            guards.append(dict(**name,k=k0+a,age=a,ready=int(valid),head=int(series['head'][i]),left=loads[i,1],right=loads[i,2],tilt=tilt[i],observed=seen[i],
                         omega_obs=np.linalg.norm(obs[i,:3]),hip=prev[i,2],knee=prev[i,3],neck=prev[i,5],speed=speed[i],height=q[i,2]))
            if a>=int(row['wait']):assert valid==(a==ix)
emit('entry',rows);emit('profiles',profiles);emit('guards',guards)
print('Verified',len(rows),'handoffs,',len(profiles),'aligned load samples,',len(guards),'guard checks.')
