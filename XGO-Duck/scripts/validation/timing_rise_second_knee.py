"""At each controller read, contrast angular velocity with foot loading and issued targets."""
from core_rise_first_hundred import *
import core_rise_first_hundred as common
out=out.parent/'rise-second-knee'
common.out=out
m=json.loads((out/'receipt.json').read_bytes())
samples=[];pairs=[];knees=[]
def magnitude(u):return np.linalg.norm(u,axis=-1)
for t,h in m['traces'].items():
    z=arrays(out/(t+'.npz'),h);start=m['branches'][t]['first']
    q=z['q'].astype(float);w=z['v'][:,:,3:6].astype(float);rate=magnitude(w)
    a,b,c,d=np.moveaxis(q[:,:,3:7],-1,0)
    vertical=np.stack((2*(b*d-a*c),2*(a*b+c*d),1-2*(b*b+c*c)),axis=-1)
    up=vertical/magnitude(vertical)[:,:,None]
    spin=(w*up).sum(-1)
    tip=magnitude(w-spin[:,:,None]*up)
    np.testing.assert_allclose(spin**2+tip**2,rate**2,atol=1e-10)
    obs=z['obs'].astype(float);g=-obs[:,:,3:6]
    gy=(g*obs[:,:,:3]).sum(-1)/magnitude(g)
    assert np.isfinite(gy).all()
    for j,arm in enumerate(m['order']):
        for i in range(426-start):
            k=start+i
            samples.append(dict(tag=t,arm=arm,k=k,rate=rate[j,i],spin=spin[j,i],tilting=tip[j,i],
                gyro=magnitude(obs[j,i,:3]),gyro_spin=gy[j,i],age=z['ages'][j,i,0],
                wx=w[j,i,0],wy=w[j,i,1],wz=w[j,i,2],left=z['loads'][j,i,1],right=z['loads'][j,i,2],
                ankle=z['received'][j,i,13],knee=z['received'][j,i,12]))
    for x,y in [(0,3),(1,2),(0,1),(3,2)]:
        n=426-start;label=dict(tag=t,one=m['order'][x],two=m['order'][y])
        def diff(z):return z[y,:n].astype(float)-z[x,:n].astype(float)
        f=diff(z['loads'][:,:,1:]);v=diff(w);target=diff(z['received']);raw=diff(z['policy'])
        dv=magnitude(v);dg=magnitude(diff(obs[:,:,:3]))
        for i,k in enumerate(range(start,426)):
            pairs.append(dict(**label,k=k,max_foot=abs(f[i]).max(),delta_left=f[i,0],delta_right=f[i,1],rate_gap=dv[i],
                delta_spin=spin[y,i]-spin[x,i],sensor_gap=dg[i],model_max=abs(raw[i]).max(),target_max=abs(target[i]).max(),
                joint=cfg['names'][np.argmax(abs(target[i]))],knee=target[i,12],ankle=target[i,13]))
        dt=z['sub'][y].astype(float)-z['sub'][x].astype(float)
        for j in range(5):
            ix=slice(j*5,(j+1)*5)
            knees.append(dict(**label,ms=20*(j+1),target=target[j,12],ctrl_mean=dt[ix,41].mean(),
               torque_mean=dt[ix,42].mean(),constraint_mean=dt[ix,43].mean(),actual=dt[j*5+4,45],velocity=dt[j*5+4,46]))
for name,rows in [('rotation',samples),('gaps',pairs),('knee',knees)]:emit(name,rows)
print('Verified',len(samples),'body rotations and',len(knees),'paired right-knee responses')
