"""Check whether event-aligned head movement also differs at the same release time."""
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
    cfg=json.loads((path.parent/'protocol.json').read_bytes())
    model=Scene(configured(cfg).scene,device='cpu').compile();d=mujoco.MjData(model)
    root=model.body('robot/trunk_base').id;names=('head_yaw','head_roll')
    vel=[model.joint('robot/'+j).dofadr.item() for j in names]
    rows=[];events=[]
    for role,br in raw['branches'].items():
        with np.load(checked(path.parent/role/'native-load-torque.npz',br['native_sha256'])) as z:
            q=z['sample_qpos'];v=z['sample_qvel'];ids=z['worlds'];load=z['load_bw']
        for w in (297,798,677,344):
            j=np.flatnonzero(ids==w).item()
            for i,(qi,vi) in enumerate(zip(q[:,j],v[:,j])):
                d.qpos[:]=qi;d.qvel[:]=vi;mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d)
                if i==0:
                    axis=d.xmat[root].reshape(3,3)[:2,0].copy();axis/=np.linalg.norm(axis)
                tilt=np.degrees(np.arccos(np.clip(d.xmat[root].reshape(3,3)[2,2],-1,1)))
                rows.append(dict(role=role,scene=w,release_ms=2*(i+1),tilt_deg=tilt,
                    com_forward_m_s=d.subtree_linvel[root,:2]@axis,head_yaw_rad_s=vi[vel[0]],
                    head_roll_rad_s=vi[vel[1]],head_load_bw=load[i,j,1]))
        for f,s in ((297,798),(677,344)):
            a,b=[[r for r in rows if r['role']==role and r['scene']==w] for w in (f,s)]
            for mode in ('release','tilt35'):
                first=[0,0] if mode=='release' else [next(i for i,x in enumerate(seq) if x['tilt_deg']<=35) for seq in (a,b)]
                for lo,hi in ([(300,340),(340,380),(380,420),(420,460),(460,500)] if mode=='release' else [(-140,-120),(-120,-80)]):
                    portions=[seq[k+lo//2+(1 if mode=='tilt35' else 0):k+hi//2+(1 if mode=='tilt35' else 0)] for seq,k in zip((a,b),first)]
                    row=dict(role=role,focus=f,reference=s,clock=mode,start_ms=lo,end_ms=hi)
                    for key in ('com_forward_m_s','head_yaw_rad_s','head_roll_rad_s','head_load_bw'):
                        row[key+'_gap']=np.mean([x[key] for x in portions[1]])-np.mean([x[key] for x in portions[0]])
                    events.append(row)
    out=ROOT/'records/reports/getup-swing-step'
    save(out,'shared-clock.csv',events)


if __name__=='__main__':main()
