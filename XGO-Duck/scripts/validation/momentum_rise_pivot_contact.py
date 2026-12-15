"""Obtain world angular momentum directly from measured states with the archived rigid-body model."""
from recount_rise_pivot_contact import base,out,cfg,sha,json,load,np,sys
from turn_rise_contact_pair import rotation,mul

def motion(z,j,clock):
    # 320 solve starts plus the end state of the last solve.
    a=z['sub'][j,50:].astype(float)
    return (np.vstack([a[:,:21],z['q'][j,424-clock]]),
            np.vstack([a[:,21:41],z['v'][j,424-clock]]))

def momentum(q,v,M,H):
    R=rotation(q[:,3:7]);I=M[:,:,3:6]@R.transpose(0,2,1)
    np.testing.assert_allclose(I,I.transpose(0,2,1),atol=1e-9)
    np.testing.assert_allclose(mul(M,v),H,atol=1e-9,rtol=0)
    np.testing.assert_allclose(M[:,:,:3],0,atol=1e-9)
    assert np.linalg.eigvalsh(I).min()>0
    G=np.linalg.inv(I)
    equivalent=mul(G,H)[:,2]
    joints=-(G@M[:,:,6:])[:,2]*v[:,6:]
    spin=mul(R,v[:,3:6])[:,2]
    np.testing.assert_allclose(spin,equivalent+joints.sum(1),atol=1e-9,rtol=0)
    return dict(spin=spin,equivalent=equivalent,left=joints[:,:5].sum(1),
              head=joints[:,5:9].sum(1),right=joints[:,9:].sum(1),right_yaw=joints[:,9],H=1000*H[:,2])
if __name__=='__main__':
    meta=json.loads((out/'receipt.json').read_bytes())
    fn=out/'inertia.npz'
    if '--export' in sys.argv:
        import mujoco as mj
        model=base/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'
        assert sha(model)==cfg['model_hash']
        m=mj.MjModel.from_binary_path(str(model));d=mj.MjData(m)
        body=m.body('robot/trunk_base').id
        assert [m.joint(i).name.split('/')[-1] for i in range(1,m.njnt)]==json.loads((out.parent/'rise-contact-pair/receipt.json').read_bytes())['names']
        assert m.nv==20 and m.joint(10).name=='robot/right_hip_yaw'
        A=np.empty((3,4,321,3,20));L=np.empty((3,4,321,3));com=L.copy()
        for i,tag in enumerate(meta['snapshots']):
            z=load(out/(tag+'.npz'),meta['traces'][tag])
            for j in range(4):
                q,v=motion(z,j,meta['snapshots'][tag]['clock'])
                for t in range(321):
                    d.qpos[:]=q[t];d.qvel[:]=v[t];mj.mj_normalizeQuat(m,d.qpos)
                    mj.mj_forward(m,d);mj.mj_subtreeVel(m,d)
                    mj.mj_angmomMat(m,d,A[i,j,t],body)
                    L[i,j,t]=d.subtree_angmom[body];com[i,j,t]=d.subtree_com[body]
        np.savez_compressed(fn,A=A,H=L,com=com,model=cfg['model_hash'])
    with np.load(fn) as z:
        A,L,com=z['A'],z['H'],z['com']
        assert str(z['model'])==cfg['model_hash']
    for i,tag in enumerate(meta['snapshots']):
        z=load(out/(tag+'.npz'),meta['traces'][tag])
        np.testing.assert_allclose(z['com'],com[i,:,:320],atol=2e-5,rtol=0)
        for j in range(4):
            q,v=motion(z,j,meta['snapshots'][tag]['clock'])
            momentum(q,v,A[i,j],L[i,j])
    print('Verified 3840 COM positions and 3852 momentum maps and whole-body yaw decompositions.')
