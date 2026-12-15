"""Decompose each observed right-foot moment difference; no imputed contact centres."""
from force_rise_turn_wrench import base,out as src,roles,rows,read,solve,check,sha,worlds
import numpy as np
out=base/'records/reports/rise-shear-terms'
local=out.parent/'rise-knee-phase'
names=read(out.parent/'rise-contact-pair/receipt.json')['names']
meta=read(local/'receipt.json')
focus=rows(src/'focus.csv')
scores=rows(local/'scores.csv')
def sample(r,w):
    ix=worlds.index(w)
    if r in roles:
        v=next(t for t in focus if t['role']==r and int(t['world'])==w)
        entry=int(v['entry']);hold=int(v['stable_controls'])
        with np.load(src/(r+'.npz')) as z:
            values={k:z[k][:,ix] for k in ('q','v','count','contacts','constraint','com','normal')}
            control=z['control'];j=entry-340
            target=z['sent'][j:j+17,ix]
            q=values['q'][5*j:5*(j+17):5];vel=values['v'][5*j:5*(j+17):5]
    else:
        line=next(t for t in scores if t['arm']==r and int(t['tag'])==w)
        entry=int(line['entry']);hold=int(line['stable'])
        s=meta['snapshots'][str(w)]
        j=entry-s['clock'];i=s['order'].index(r)
        path=local/f'{w}.npz'
        assert sha(path)==meta['traces'][str(w)]
        with np.load(path) as z:
            q,vel,target=[z[key][i,j:j+17] for key in ('q','v','received')]
        with np.load(src/(('297-' if w==297 else '')+r+'.npz')) as z:
            control=z['control']
            values=dict(z)
    pick=(entry+8<=control)&(control<entry+17)
    np.testing.assert_array_equal(control[pick],np.repeat(np.arange(entry+8,entry+17),5))
    np.testing.assert_array_equal(q[8:],values['q'][pick][::5])
    data=solve(values)
    terms=np.stack([data['right_'+key][pick] for key in ('x_mm','y_mm','Fx_N','Fy_N','couple_Nm','Nm')],axis=1)
    return entry,hold,terms,np.stack((np.degrees(target.astype(float)),np.degrees(q[:,7:].astype(float)),vel[:,6:].astype(float)))

def cross(u,v):return u[:,0]*v[:,3]-u[:,1]*v[:,2]
def contrast(w,r,trial,ref):
    k,hold,one,a=trial
    t,score,two,b=ref
    diff=one-two;mid=(one+two)*.5
    # Distances in millimetres, force in N. These two terms add exactly in mN m.
    arm=cross(diff,mid)
    fx=-mid[:,1]*diff[:,2];fy=mid[:,0]*diff[:,3]
    friction=diff[:,4]*1000
    total=diff[:,5]*1000
    valid=np.isfinite(arm+fx+fy)
    np.testing.assert_allclose((arm+fx+fy+friction)[valid],total[valid],atol=1e-9,rtol=0)
    for n in range(9):
        sel=slice(n*5,n*5+5)
        h=valid[sel]
        vals={name:arr[sel].mean() if h.all() else '' for name,arr in
              (('arm',arm),('force',fx+fy),('force_x',fx),('force_y',fy),('couple',friction))}
        moments.append(dict(world=w,reference=r,hold_a=hold,hold_ref=score,age=n+8,k_a=k+n+8,k_ref=t+n+8,valid=int(h.sum()),
            total=total[sel].mean(),**vals))
    return a-b
def first_gap(a,refs,chan,j,scale):
    limit=[.5,.5,.1][chan]*scale
    x=a[chan,:,j];p=refs[:,chan,:,j]
    gaps=np.maximum(0,x-p.max(0))+np.minimum(0,x-p.min(0))
    first=next((n for n in range(len(x)-2) if min(gaps[n:n+3])>=limit or max(gaps[n:n+3])<=-limit),None)
    return dict(unit='rad/s' if chan==2 else 'deg',factor=scale,limit=limit,age=first,
        gap=float(gaps[first]) if first is not None else None)
moments=[];joints=[];onsets=[]
for w in worlds:
    actors=roles+(['alternate-a','alternate-b'] if w in (297,677) else [])
    traces={r:sample(r,w) for r in actors}
    a=traces['phase-a']
    for r in actors[1:]:
        contrast(w,r,a,traces[r])
    refs=np.stack([traces[r][3] for r in actors[1:]])
    for ch,field in enumerate(['target','angle','speed']):
        for j,name in enumerate(names):
            for factor in [.5,1.,2.]:
                onsets.append(dict(world=w,field=field,joint=name,comparators=len(refs),**first_gap(a[3],refs,ch,j,factor)))
            for n in range(17):
                joints.append(dict(world=w,field=field,joint=name,age=n,observed_a=a[3][ch,n,j],observed_b=refs[0,ch,n,j],
                    low=refs[:,ch,n,j].min(),high=refs[:,ch,n,j].max()))
assert all(m['hold_ref']==150 for m in moments if m['world']==297)
check(out/'terms.csv',moments);check(out/'joints.csv',joints);check(out/'onsets.csv',onsets)
print('Verified',len(moments),'moment comparisons,',len(joints),'joint comparisons and',len(onsets),'onset checks')
