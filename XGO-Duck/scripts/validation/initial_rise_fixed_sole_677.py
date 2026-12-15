"""Audit the first solve before looking at the later zero-load events."""
from audit_rise_fixed_sole_677 import out,read,load,emit,np
meta=read(out/'receipt.json')
rows=[]
for t in meta['traces']:
    z=load(out/(t+'.npz'),meta['traces'][t])
    np.testing.assert_array_equal(z['ctrl'][:,:,:14],z['post'][:,:,47:61])
    np.testing.assert_array_equal(z['ctrl'][:,1:,14:],z['post'][:,:-1,61:])
    for a,b in [(0,3),(1,2)]:
        for k in ['sub','ctrl','com']:
            np.testing.assert_array_equal(z[k][a,0],z[k][b,0])
        np.testing.assert_array_equal(z['post'][a,0,41:61],z['post'][b,0,41:61])
        A,B=z['contacts'][[a,b],0,:,:4]
        np.testing.assert_array_equal(sorted(A.tolist()),sorted(B.tolist()))
        diff=np.abs(z['constraint'][a,0].astype(float)-z['constraint'][b,0])
        da=abs(z['post'][a,0,61:]-z['post'][b,0,61:])
        left=z['load_newton'][[a,b],:,2]
        index=np.flatnonzero((left[0]==0)!=(left[1]==0))
        rows.append(dict(tag=t,pair=meta['order'][a]+'-'+meta['order'][b],
            same_point_order=int(np.array_equal(A,B)),force_diff_uN=diff[:3].max()*1e6,
            torque_diff_uNm=diff[3:].max()*1e6,joint_accel_gap_urad_s2=da[6:].max()*1e6,
            only_one_zero_ms=' '.join(map(str,4*index))))
emit('initial.csv',rows)
print('Verified the first state, applied torques, initial accelerations and contact sets in 8 paired repeats')
