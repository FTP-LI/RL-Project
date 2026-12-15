"""World-frame whole-body angular momentum at each stored state. No time integration."""
from core_rise_replay_momentum import *
def source(t,mode):
    if mode=='history':
        a=history(t)['sub'][1:3,:50,:41].astype(float)
        return a
    if mode=='fixed':return fixed(t)['state'].astype(float)
    return load(out/('motor-'+t+'.npz'),read(out/'motor.json')['traces'][t])['state'].astype(float)
def compute():
    import mujoco as mj
    file=root/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'
    assert sha(file)==cfg['model_hash']
    m=mj.MjModel.from_binary_path(str(file));d=mj.MjData(m)
    body=m.body('robot/trunk_base').id
    assert m.nv==20 and m.nq==21
    arrays={}
    for mode in ('history','fixed','motor'):
        for t in tags:
            data=source(t,mode);shape=data.shape[:-1]
            A=np.zeros((*shape,3,20));H=np.zeros((*shape,3));com=H.copy()
            for index in np.ndindex(shape):
                a=data[index]
                d.qpos[:]=a[:21];d.qvel[:]=a[21:]
                mj.mj_normalizeQuat(m,d.qpos);mj.mj_forward(m,d);mj.mj_subtreeVel(m,d)
                mj.mj_angmomMat(m,d,A[index],body)
                H[index]=d.subtree_angmom[body];com[index]=d.subtree_com[body]
            np.testing.assert_allclose((A@data[...,21:,None])[...,0],H,atol=1e-10,rtol=0)
            np.testing.assert_allclose(A[...,:3],0,atol=1e-10,rtol=0)
            if mode=='history':arrays[t+'_A']=A
            else:
                snaps=fixed(t) if mode=='fixed' else load(out/('motor-'+t+'.npz'),read(out/'motor.json')['traces'][t])
                np.testing.assert_allclose(com[:,:50],snaps['com'],atol=2e-5,rtol=0)
            arrays[t+'_'+mode]=H
    np.savez_compressed(out/'momentum.npz',**arrays)
    (out/'momentum.sha256').write_bytes((sha(out/'momentum.npz')+'\n').encode())
    print('Angular momentum cross-checked at',sum(np.prod(x.shape[:-1]) for k,x in arrays.items() if not k.endswith('_A')),'states')
if __name__=='__main__':compute()
