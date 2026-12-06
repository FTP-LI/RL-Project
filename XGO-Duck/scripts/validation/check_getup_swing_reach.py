"""Test local right-foot forward reach on saved airborne poses with a bounded damped Jacobian."""
import json
import mujoco
import numpy as np
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from check_getup_35_transfer import checked
from check_getup_rebound import ROOT,FIXED
from verify_getup_rebound import save


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_official_retry']
    path=checked(ROOT/node['collection'],node['collection_sha256']);folder=path.parent
    raw=json.loads(path.read_bytes());cfg=json.loads((folder/'protocol.json').read_bytes())
    m=Scene(configured(cfg).scene,device='cpu').compile();d=mujoco.MjData(m)
    foot=m.geom('robot/right_foot_collision').id;root=m.body('robot/trunk_base').id
    joints=[m.joint('robot/'+n) for n in ('right_hip_pitch','right_knee','right_ankle')]
    pos=np.array([j.qposadr.item() for j in joints]);vel=np.array([j.dofadr.item() for j in joints])
    bounds=np.array([j.range for j in joints])
    rows=[]
    for role in ('original-first','original-repeat'):
        sub=folder/role;part=raw['branches'][role]['chunks'][0]
        with np.load(checked(sub/part['file'],part['sha256'])) as z:
            q=z['qpos'];feet=z['foot_contact'];head=z['head_contact']
        with np.load(sub/'release-poses.npz') as z:pose=z['poses']
        for w in FIXED:
            if pose[w]!='supine':continue
            t=np.degrees(np.arccos(np.clip(1-2*(q[:,w,4]**2+q[:,w,5]**2),-1,1)))
            start=np.flatnonzero(t<=35)[0]
            hits=[k for k in range(start+1,start+16) if not feet[k-1:k+1,w,1].any()]
            r=dict(role=role,scene=w,first_air_pair_ms='',left_contact='',head_contact='',forward_mm='',vertical_mm='',lateral_mm='',max_joint_rad='')
            if hits:
                k=hits[0];d.qpos[:]=q[k,w];mujoco.mj_forward(m,d)
                ref=d.geom_xpos[foot].copy();fwd=d.xmat[root].reshape(3,3)[:,0].copy();fwd[2]=0;fwd/=np.linalg.norm(fwd)
                jac=np.zeros((3,m.nv));mujoco.mj_jacGeom(m,d,jac,None,foot);a=jac[:,vel]
                # 10mm desired advance, fixed floating base, 5mm damping and 0.12rad joint cap.
                delta=a.T@np.linalg.solve(a@a.T+(.005**2)*np.eye(3),fwd*.010)
                delta*=min(1,.12/max(np.max(abs(delta)),1e-12))
                before=d.qpos[pos].copy()
                d.qpos[pos]=np.clip(before+delta,bounds[:,0],bounds[:,1]);mujoco.mj_forward(m,d)
                offset=(d.geom_xpos[foot]-ref)*1000
                r.update(first_air_pair_ms=(k+1)*20,left_contact=int(feet[k,w,0]),head_contact=int(head[k,w]),
                    forward_mm=offset@fwd,vertical_mm=offset[2],lateral_mm=offset@np.cross([0,0,1],fwd),
                    max_joint_rad=np.max(abs(d.qpos[pos]-before)))
            rows.append(r)
    save(ROOT/'records/reports/getup-official-retry','swing-reach.csv',rows)


if __name__=='__main__':main()
