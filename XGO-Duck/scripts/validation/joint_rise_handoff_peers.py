"""Separate knee targets, feedback and actual pose. All gates use only pre-command data."""
from audit_rise_handoff_peers import *
check(out/'readings.npz',cfg['readings'])
with np.load(out/'readings.npz') as z:
    ids=z['ids'].tolist();q=z['q'];v=z['v'];obs=z['obs'];prev=z['prev'];cmd=z['cmd']
np.testing.assert_allclose(prev[:,1:],cmd[:,:-1],rtol=0,atol=2e-5)
home=np.asarray(cfg['home'],np.float32)
sensed=obs[:,:,:,6:20].astype(float)+home
assert np.abs(sensed-q[:,:,:,7:]).max()<=.01001
targets=[];compare=[];sample=[]
def mean(z):return np.rad2deg(abs(z[..., [3,12]].astype(float)).mean(-1))
for rec in tab(out/'overview.csv'):
    r,i=key(rec);first=int(rec['eligible']);entry=int(rec['entry'])
    ri=roles.index(r);ii=ids.index(i)
    for k in range(first-4,entry+11):
        a=ri,k-330,ii
        p=prev[a];b=sensed[a];actual=q[a][7:]
        np.testing.assert_allclose(p[[3,12]],[val(r,i,k,n) for n in ('left_target','right_target')],atol=2e-5,rtol=0)
        np.testing.assert_allclose(v[a][3:6],[val(r,i,k,'body_'+n) for n in 'xyz'],atol=1e-5)
        gt=q[a][3:7].astype(float);gt/=np.linalg.norm(gt)
        row0=dict(role=r,world=i,step=k,to_first=k-first,to_entry=k-entry,passed=success(r,i),
              outside=int(rec['outside3']),observed_tilt=val(r,i,k,'observed_tilt'),
              true_tilt=np.rad2deg(np.arccos(1-2*np.square(gt[1:3]).sum())),target=mean(p),
              sensor=mean(b),actual=mean(actual),gap=mean(b)-mean(p),head=int(row(r,i,k)['head_contact']),
              protection=int(row(r,i,k)['ready']),left=val(r,i,k,'left_bw'),right=val(r,i,k,'right_bw'))
        for j,n in enumerate(['L_hip','L_knee','L_ankle','R_hip','R_knee','R_ankle']):
            col=(2,3,4,11,12,13)[j]
            for t,f in [('target',p),('sensor',b),('actual',actual)]:row0[n+'_'+t]=np.rad2deg(float(f[col]))
        sample.append(row0)
        if k==first:targets.append(row0)
        if k==entry:compare.append(row0)
bias=[x['gap'] for x in targets]
assert len(bias)==28 and min(bias)>0 and round(np.median(bias))==2
for n,rows in [('joints',sample),('first',targets),('entry',compare)]:emit(n,rows)
print('All 28 paths. Knee offset degrees',np.percentile(bias,[0,50,100]))
