"""Screen a planned pose for static balance with nominal motors, with and without head support."""
import csv
import json
import mujoco
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError
from plan_getup_collision_aware import OUT, ROOT, geometry, SelfContact


def balance(model, data, q, mu, include_head=False):
    data.qpos[:]=q
    data.qvel[:]=0
    mujoco.mj_forward(model,data)
    # Four edges of an inscribed friction pyramid. Nonnegative coefficients are normal loads.
    rays=np.array([[mu,0,1],[-mu,0,1],[0,mu,1],[0,-mu,1]]).T
    blocks=[]
    sides=[]
    for side in (('left','right','head') if include_head else ('left','right')):
        body='head' if side=='head' else side+'_foot'
        g=model.geom('robot/'+body+'_collision').id
        mesh=model.geom_dataid[g]
        a=model.mesh_vertadr[mesh]
        pts=model.mesh_vert[a:a+model.mesh_vertnum[mesh]]@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
        xy=np.unique(pts[pts[:,2]<=.001,:2],axis=0)
        if len(xy)>2:
            try:xy=xy[ConvexHull(xy).vertices]
            except QhullError:pass
        for x,y in xy:
            jac=np.empty((3,model.nv))
            mujoco.mj_jac(model,data,jac,None,np.array([x,y,0.]),model.geom_bodyid[g])
            blocks.append(jac.T@rays)
            sides.extend([side]*4)
    n=len(sides)
    result=dict(left_points=sides.count('left')//4,right_points=sides.count('right')//4,
        feasible=False,peak_fraction=None,limiting_motor=None,left_load_bw=None,right_load_bw=None,min_head_load_bw=None,residual=None)
    if not blocks:return result
    # Minimize the largest motor torque / rated torque. A result above one exceeds the nominal rating.
    motors=np.zeros((model.nv,model.nu))
    limits=model.actuator_forcerange[:,1]
    assert np.all(model.actuator_forcelimited) and np.allclose(limits,-model.actuator_forcerange[:,0])
    for i,j in enumerate(model.actuator_trnid[:,0]):
        assert model.actuator_trntype[i]==mujoco.mjtTrn.mjTRN_JOINT
        motors[model.jnt_dofadr[j],i]=model.actuator_gear[i,0]
    eq=np.column_stack([*blocks,motors,np.zeros(model.nv)])
    lower=np.column_stack([np.zeros((model.nu,n)), -np.eye(model.nu),-limits])
    upper=np.column_stack([np.zeros((model.nu,n)), np.eye(model.nu),-limits])
    load=data.qfrc_bias-data.qfrc_passive
    lp=linprog(np.r_[np.zeros(n+model.nu),1],A_ub=np.vstack([lower,upper]),b_ub=np.zeros(2*model.nu),
        A_eq=eq,b_eq=load,bounds=[(0,None)]*n+[(None,None)]*model.nu+[(0,None)],method='highs')
    if lp.status==2:return result
    assert lp.success,lp.message
    weight=-sum(model.body_mass)*model.opt.gravity[2]
    support=lp.x[:n]
    assert abs(sum(support)/weight-1)<1e-5
    residual=max(abs(eq@lp.x-load))
    assert residual<1e-6
    which=np.argmax(abs(lp.x[n:-1])/limits)
    result.update(feasible=bool(lp.fun<=1+1e-7),peak_fraction=lp.fun,limiting_motor=model.actuator(int(which)).name,
        left_load_bw=sum(support[np.array(sides)=='left'])/weight,
        right_load_bw=sum(support[np.array(sides)=='right'])/weight,residual=residual)
    if include_head and result['feasible']:
        # Hold the motors within their rating and minimize only the normal force at the head.
        minimum=linprog(np.r_[np.array(sides)=='head',np.zeros(model.nu+1)],
            A_eq=eq,b_eq=load,bounds=[(0,None)]*n+[(-v,v) for v in limits]+[(0,0)],method='highs')
        assert minimum.success,minimum.message
        result['min_head_load_bw']=minimum.fun/weight
    return result


def main():
    cfg=json.loads((ROOT/'configs/experiments/getup_support_path_physical.json').read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    data=mujoco.MjData(model)
    rows=[]
    with np.load(OUT/'joint-paths.npz') as corrected, np.load(OUT/'original-joint-paths.npz') as original:
        for w in (223,428):
            for role,poses in [('original',original[str(w)]),('self-contact-aware',corrected[str(w)])]:
                guard=SelfContact(model,data,poses[0])
                for k,q in enumerate(poses):
                    r=balance(model,data,q,.8)
                    all_contacts=balance(model,data,q,.8,include_head=True)
                    rows.append(dict(world=w,role=role,offset=k,last=len(poses)-1,
                        head_allowed_feasible=all_contacts['feasible'],
                        required_head_bw=all_contacts['min_head_load_bw'],
                        self_depth_mm=1000*guard.depths().max(),**r))
                print(rows[-1],flush=True)
    with (OUT/'foot-only-static-balance.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=='__main__':main()
