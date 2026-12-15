"""Left ankle projected external contact moments and measured joint accelerations."""
from audit_rise_fixed_sole_677 import out,read,load,emit,np
from sole_rise_fixed_sole_677 import rotation,mul,axis,anchor,skew
def mechanical(z,i):
    q=z['sub'][i,:,:21].astype(float);A=rotation(q[:,3:7]);p=q[:,:3].copy()
    for j in range(4):
        a,b=axis[j],anchor[j];K=skew(a)
        phi=q[:,7+j,None,None]
        R=np.eye(3)+np.sin(phi)*K+(1-np.cos(phi))*(K@K)
        p+=mul(A,b-R@b);A=A@R
    line=A@axis[4];joint=p+A@anchor[4]
    c=z['contacts'][i].astype(float);left=c[:,:,0]==2
    pos=c[:,:,1:4];F=c[:,:,4:7]*left[:,:,None];direct=c[:,:,7:]*left[:,:,None]
    summed=(np.cross(pos-joint[:,None,:],F)+direct).sum(1)
    torque=np.einsum('ij,ij->i',line,summed)
    # Check the same projection by virtual work at the contact points for unit joint speed.
    virtual=(np.cross(line[:,None,:],pos-joint[:,None,:])*F+direct*line[:,None,:]).sum((1,2))
    np.testing.assert_allclose(virtual,torque,rtol=0,atol=1e-10)
    moment_n=np.cross(pos-joint[:,None,:],F*[0,0,1]).sum(1)
    normal=np.einsum('ij,ij->i',line,moment_n)
    # The pressure arm is measured about the physical ankle axis, not the centre of mass.
    N=F[:,:,2].sum(1)
    lever=np.divide(normal*1000,N,out=np.zeros_like(N),where=N>0)
    for j in (3,4):
        keep=left[j]
        assert keep.sum()==4
        arm=np.cross(pos[j,keep]-joint[j],[0.,0.,1.])@line[j]*1000
        # Project and rank; do not treat a list index as a persistent material point.
        y=F[j,keep,2]/N[j]
        np.testing.assert_allclose(y@arm,lever[j],atol=1e-9)
        sort=np.lexsort((y,arm))
        detail[i,j]=arm[sort],y[sort],pos[j,keep,:2][sort]*1000
    return dict(lever_mm=lever,ground=torque*1000,normal=normal*1000,shear=(torque-normal)*1000,
        motor=z['post'][i,:,51].astype(float)*1000,angle=q[:,11]*1e6,
        rate=z['sub'][i,:,31].astype(float),acceleration=z['post'][i,:,71].astype(float),
        vertical=F[:,:,2].sum(1),points=left.sum(1))
import itertools
rows=[];changes=[];meta=read(out/'exact.json')
for t,h in meta['traces'].items():
    z=load(out/('exact-'+t+'.npz'),h)
    detail={}
    for a,b in [(0,1),(3,2)]:
        u=mechanical(z,a);v=mechanical(z,b)
        for j in range(30):
            row=dict(tag=t,pair=1 if a==0 else 2,ms=40+4*j)
            for k in u:
                row[k+'_diff']=v[k][j]-u[k][j]
                if k=='points':row['base_points']=u[k][j]
            if min(u['vertical'][j],v['vertical'][j])>0:
                row['location_mNm']=row['lever_mm_diff']*(u['vertical'][j]+v['vertical'][j])/2
                row['magnitude_mNm']=row['vertical_diff']*(u['lever_mm'][j]+v['lever_mm'][j])/2
                assert abs(row['location_mNm']+row['magnitude_mNm']-row['normal_diff'])<1e-9
                row['base_arm_mm']=u['lever_mm'][j]
            else:
                row.update(lever_mm_diff='',location_mNm='',magnitude_mNm='',base_arm_mm='')
            if j in (3,4):
                L,p,X=detail[a,j];R,q,Y=detail[b,j]
                D=np.linalg.norm(X[:,None]-Y[None],axis=2)
                h=max(D.min(1).max(),D.min(0).max())
                def split(index):
                    x=list(index)
                    by_arm=(R[x]-L)@((q[x]+p)*.5)
                    by_share=(q[x]-p)@((R[x]+L)*.5)
                    assert abs(by_arm+by_share-row['lever_mm_diff'])<1e-8
                    return by_arm,by_share
                r1,r2=split(range(4))
                best=min(itertools.permutations(range(4)),key=lambda x:sum(D[k,l]**2 for k,l in enumerate(x)))
                b1,b2=split(best)
                changes.append(dict(tag=t,pair=row['pair'],ms=row['ms'],set_distance_mm=h,
                    lever_diff_mm=row['lever_mm_diff'],rank_location_mm=r1,rank_weight_mm=r2,
                    near_location_mm=b1,near_weight_mm=b2))
            rows.append(row)
assert len(rows)==480
emit('ankle-moment.csv',rows)
emit('pressure.csv',changes)
print('Verified 480 paired ankle moment projections and virtual-work checks')
