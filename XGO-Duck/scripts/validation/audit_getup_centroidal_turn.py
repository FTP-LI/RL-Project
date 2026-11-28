"""Compare measured external impulses with whole-body momentum and joint contributions."""
import sys,json
import mujoco
import numpy as np
from mjlab.scene import Scene
from run_getup_release_turn import base
from analyze_getup_support_moment import ROOT,OUT,read,sha

def audit(mode,key=None,out=OUT):
    node=read(ROOT/'project.json')['goal_execution'][key or ('getup_support_moment'+('_probe' if mode=='probe' else ''))]
    folder=(ROOT/node['collection']).parent;raw=read(folder/'collection.json')
    model=Scene(base.release.base.configured(read(folder/'protocol.json')).scene,device='cpu').compile()
    trunk=model.body('robot/trunk_base').id;data=mujoco.MjData(model)
    joints=read(folder/'protocol.json')['walking']['joint_names'];dofs=[model.joint('robot/'+j).dofadr[0] for j in joints]
    A=np.zeros((3,model.nv));rows={}
    for role,b in raw['branches'].items():
        sub=folder/role
        assert sha(sub/'solved-wrench.npz')==b['wrench_sha256'] and sha(sub/'native-load-torque.npz')==b['native_sha256']
        with np.load(sub/'solved-wrench.npz') as z:
            ids=list(z['worlds']);N=len(z['control']);c=z['contacts'];arm=c[...,1:4]-z['com'][:,:,None]
            mask=np.arange(c.shape[2])[None,None,:]<z['count'][:,:,None]
            moment=(np.cross(arm,c[...,4:7])+c[...,7:])*mask[...,None]
            allmom=moment.sum(axis=2);by=[(moment*(c[...,0]==g)[...,None]).sum(axis=2) for g in range(4)]
        with np.load(sub/'native-load-torque.npz') as z:
            ix=[list(z['worlds']).index(w) for w in ids];keep=(z['control']>=100)&(z['control']<113)
            q=z['sample_qpos'][keep][:,ix];v=z['sample_qvel'][keep][:,ix]
        H=np.zeros((N,4,3));parts=np.zeros((N,4,3));axes=np.zeros_like(H);internal=np.zeros((N,4,len(dofs)))
        for k in range(N):
            for j in range(4):
                data.qpos[:]=q[k,j];data.qvel[:]=v[k,j];mujoco.mj_fwdPosition(model,data)
                mujoco.mj_angmomMat(model,data,A,trunk)
                R=data.xmat[trunk].reshape(3,3);axis=np.cross(R[:,2],[0.,0.,1.]);axis/=np.linalg.norm(axis);axes[k,j]=axis
                h=A@v[k,j];H[k,j]=h
                # Root orientation DOFs are body-local. Remove the joint momentum at fixed H.
                locked=np.linalg.solve(A[:,3:6],h)
                measured=axis@(R@v[k,j,3:6]);centroidal=axis@(R@locked)
                internal[k,j]=-np.rad2deg(axis@R@np.linalg.solve(A[:,3:6],A[:,dofs]*v[k,j,dofs][None,:]))
                np.testing.assert_allclose(internal[k,j].sum(),np.rad2deg(measured-centroidal),atol=1e-3)
                parts[k,j]=np.rad2deg([measured,centroidal,measured-centroidal])
        rows[role]={}
        for w,s,end in ((297,798,140),(677,344,208)):
            a,b=ids.index(w),ids.index(s);k=end//2-1
            # Integrate from end of the first solve to the endpoint, then project on the endpoint axis.
            jmp=H[k]-H[0];imp=.002*allmom[1:k+1].sum(0)
            res=np.linalg.norm(jmp-imp,axis=1)
            components=np.stack([np.einsum('ij,ij->i',.002*m[1:k+1].sum(0),axes[k]) for m in by],axis=1)
            rows[role][w]=dict(relative_joint_speed_difference_deg_s=dict(zip(joints,(internal[k,b]-internal[k,a]).tolist())),end_ms=end,speed_deg_s=parts[k,[a,b]].tolist(),success_minus_focus=(parts[k,b]-parts[k,a]).tolist(),torque_impulse_other_head_left_right_Nms=components[[a,b]].tolist(),actual_delta_H_projected=np.einsum('ij,ij->i',jmp,axes[k])[[a,b]].tolist(),momentum_balance_residual_Nms=res[[a,b]].tolist())
            if key:
                index=joints.index('neck_pitch')
                rows[role][w]['neck_contribution_deg_s']=internal[k,[a,b],index].tolist()
                rows[role][w]['neck_rate_rad_s']=v[k,[a,b],dofs[index]].tolist()
    (out/(mode+'-momentum.json')).write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1:]==['neck']:
        from analyze_getup_neck_order import KEY,OUT as neck_out
        audit('formal',KEY,neck_out)
    else:audit(sys.argv[1])

