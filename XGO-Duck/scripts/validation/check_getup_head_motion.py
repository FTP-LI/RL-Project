"""Resolve head contact-point forward speed into root and joint contributions at a saved solve."""
import csv
import json
import mujoco
import numpy as np
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from check_getup_35_transfer import ROOT,checked
from verify_getup_rebound import save


def main():
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_turn_window_probe']
    path=checked(ROOT/n['collection'],n['collection_sha256']);raw=json.loads(path.read_bytes())
    model=Scene(configured(json.loads((path.parent/'protocol.json').read_bytes())).scene,device='cpu').compile()
    data=mujoco.MjData(model);head=model.body('robot/jaw_soft').id
    with (ROOT/'records/reports/getup-turn-window/crossings.csv').open() as f:
        at={(v['role'],int(v['scene'])):int(v['ms']) for v in csv.DictReader(f) if v['gate']=='35'}
    groups={'base_translation':list(range(3)),'base_rotation':list(range(3,6))}
    for j in range(1,model.njnt):
        name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,j).split('/')[-1]
        groups[name]=[model.jnt_dofadr[j]]
    assert sorted(k for g in groups.values() for k in g)==list(range(model.nv))
    rows=[]
    for r,br in raw['branches'].items():
        sub=path.parent/r
        with np.load(checked(sub/'solved-wrench.npz',br['wrench_sha256'])) as z:
            c=z['contacts'];rot=z['rot'];ids=z['worlds']
        with np.load(checked(sub/'native-load-torque.npz',br['native_sha256'])) as z:
            q=z['sample_qpos'];v=z['sample_qvel'];allids=z['worlds']
        for j,w in enumerate(ids):
            col=np.flatnonzero(allids==w).item();ms=at[r,w]
            axis=rot[(ms-302)//2,j,:,0].astype(float);axis[2]=0;axis/=np.linalg.norm(axis)
            for lo,hi in [(-150,-140),(-140,-120),(-120,-80)]:
                for side,offset in [('before',-1),('after',0)]:
                    weighted=np.zeros(model.nv);wj=weighted.copy();wv=weighted.copy();weight=0.
                    for clock in range(ms+lo+2,ms+hi+1,2):
                        ii=(clock-302)//2;cs=c[ii,j]
                        active=cs[(cs[:,0]==1)&(cs[:,6]>0)]
                        if len(active)==0:continue
                        f=active[:,6].astype(float);pt=np.average(active[:,1:4],weights=f,axis=0)
                        idx=clock//2-1+offset;data.qpos[:]=q[idx,col];mujoco.mj_forward(model,data)
                        jac=np.zeros((3,model.nv));mujoco.mj_jac(model,data,jac,None,pt,head)
                        weighted+=f.sum()*(axis@jac)*v[idx,col];wj+=f.sum()*(axis@jac);wv+=f.sum()*v[idx,col];weight+=f.sum()
                    if weight:
                        weighted/=weight
                        row=dict(role=r,scene=w,from_ms=lo,to_ms=hi,state=side,total_m_s=weighted.sum())
                        row.update({k:weighted[cols].sum() for k,cols in groups.items()})
                        for name in ('head_yaw','head_roll','neck_pitch','head_pitch'):
                            dof=groups[name][0]
                            row[name+'_jac_m']=wj[dof]/weight
                            row[name+'_speed_rad_s']=wv[dof]/weight
                        rows.append(row)
    save(ROOT/'records/reports/getup-swing-step','head-motion.csv',rows)


if __name__=='__main__':main()
