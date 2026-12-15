"""Separate the last solver sample, contact bit, refreshed force and first new solve."""
from verify_rise_spin_steps import *
from itertools import groupby
right=out.parent/'rise-spin-order'
common.out=right
def duration(x):
    return [(int(gr[0]),int(gr[-1])) for gr in np.split(np.flatnonzero(x),np.flatnonzero(np.diff(np.flatnonzero(x))!=1)+1) if len(gr)]
unloaded=[];aggregate=[];cases=[];edges=[];aligned=[]
for folder,variant in [('rise-spin-steps','ABBA'),('rise-spin-order','BAAB')]:
    path=out.parent/folder
    meta=json.loads((path/'receipt.json').read_bytes())
    data=arrays(path/'677.npz',meta['trace'])
    for name in meta['arms']:
        j=order.index(name)
        sub=data['sub'][j].astype(float)
        hits=data['feet'][j,:,0].astype(bool)
        refresh=data['loads'][j,:,1].astype(float)
        left=sub[:,83]
        tests=scores(data['q'][j],data['v'][j],data['feet'][j])
        ok=np.logical_and.reduce(list(tests.values()))[-150:]
        tags=dict(schedule=variant,arm=name)
        runs=duration(left==0.)
        for k in range(401,426):
            b=k-356;f=5*b
            edges.append(dict(**tags,k=k,flag=int(hits[b]),last=left[f-1],fresh=refresh[b],next_solve=left[f],
                              good=int(ok[k-401])))
        aggregate.append(dict(**tags,stable=int(ok.sum()),zero_samples=int((left[220:345]==0).sum()),
              off_ticks=int((~hits[45:70]).sum()),bad_tilt=int((~tests['tilt'][-150:]).sum())))
        lost=np.flatnonzero(~hits[45:70])
        rate=norm(sub[:,24:27]);omega=components(sub[:,:21],sub[:,24:27])
        eligible=[(a,b) for a,b in runs if 220<=a<345]
        if eligible:
            u,v=eligible[0]
            assert left[u-1]>0 and left[v+1]>0
            unloaded.append(dict(**tags,k=356+u//5,sub=u%5+1,index=u,duration_ms=(v-u+1)*4,
                  lost=int(len(lost)),rate40=rate[u-10],spin40=omega[u-10],vz40=sub[u-10,23],
                  spin20=omega[u-5],vz20=sub[u-5,23],stable=int(ok.sum())))
        if not len(lost):continue
        k=int(lost[0])+401;b=k-356;f=b*5
        (u,v),=[pair for pair in runs if pair[0]<=f-1<=pair[1]]
        assert u>0 and left[u-1]>0 and v+1<len(left) and left[v+1]>0
        rate=norm(sub[:,24:27]);omega=components(sub[:,:21],sub[:,24:27])
        # The zero of time is the pre-integration pose of the first solve with zero left normal force.
        cases.append(dict(**tags,k=k,first_k=u//5+356,sub=u%5+1,index=u,zero_ms=4*(v-u+1),last=left[f-1],
            flag=int(hits[b]),fresh=refresh[b],next_solve=left[f],contact_return=int(np.flatnonzero(hits[b:])[0])+k,
            before_rate=rate[u-1],before_spin=omega[u-1],return_force=left[v+1],stable=int(ok.sum())))
        for a in range(u-30,min(u+31,len(left))):
            state=sub[a]
            tilt=np.rad2deg(np.arccos(np.clip(1-2*np.square(state[4:6]).sum(),-1,1)))
            aligned.append(dict(**tags,rel_ms=4*(a-u),k=356+a//5,sub=a%5+1,tilt=tilt,rate=rate[a],
                         spin=omega[a],left=left[a],right=state[84],height=state[2],vz=state[23]))
for file,rows in [('unloaded',unloaded),('loss',cases),('contact',edges),('coverage',aggregate),('aligned',aligned)]:common.emit(file,rows)
print('Verified',len(edges),'contact boundaries and',len(cases),'first left-contact gaps')
