"""Screen forward swing-foot corrections against the real per-packet envelope, holding root and foot height locally."""
import csv
import numpy as np
import mujoco
from scipy.optimize import linprog
from review_native_stand_transfer import ROOT,OUT
from screen_training_support_edge import geometry,read


def main():
    base=OUT.with_name("getup-official-capture-step")
    folder=base/"seed-1262-world-133";role="official-forward-capture"
    with np.load(folder/(role+".npz")) as data:q=data["qpos"];a=data["measurements"];cmd=data["targets"]
    request=read(folder/"receipt.json")["capture_request"]["start"]
    with (base/"foot-events.csv").open() as f:
        event=next(r for r in csv.DictReader(f) if r["role"]==role and r["world"]=="133" and r["foot"]=="left")
    lift,land=int(event["lift_ms"]),int(event["land_ms"])
    entry=int(np.flatnonzero(a[:,0]==request)[0])
    node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(m)
    root=m.body("robot/trunk_base").id;foot=m.geom("robot/left_foot_collision").id;body=m.geom_bodyid[foot]
    names=["left_hip_pitch","left_knee","left_ankle"]
    idx=[cfg["walking"]["joint_names"].index(n) for n in names]
    ids=[m.joint("robot/"+n).id for n in names];dofs=m.jnt_dofadr[ids];addr=m.jnt_qposadr[ids]
    lo,hi=np.asarray(cfg["environment"]["joint_limits"])[idx].T
    d.qpos[:]=q[entry-1];mujoco.mj_forward(m,d)
    axis=d.xmat[root].reshape(3,3)[:,0].copy();axis[2]=0;axis/=np.linalg.norm(axis)
    rows=[]
    for clock in range(int(a[0,0])+1,int(a[-1,0])+1):
        t=(clock-request)*20
        if not lift<=t<land:continue
        c=clock-int(a[0,0]);i=c*5-1
        d.qpos[:]=q[i];mujoco.mj_forward(m,d)
        before=d.geom_xpos[foot].copy();com=d.subtree_com[root].copy()
        J=np.zeros((3,m.nv));C=np.zeros_like(J)
        mujoco.mj_jac(m,d,J,None,before,body);mujoco.mj_jacSubtreeCom(m,d,C,root)
        dx=axis@(J-C)[:,dofs];dz=J[2,dofs]
        target=cmd[c,idx];prior=cmd[c-1,idx]
        lb=np.maximum(lo,prior-.04)-target;ub=np.minimum(hi,prior+.04)-target
        lb=np.minimum(lb,0);ub=np.maximum(ub,0)
        fit=linprog(-dx,A_eq=dz[None],b_eq=[0],bounds=list(zip(lb,ub)),method="highs")
        assert fit.success
        d.qpos[addr]+=fit.x
        mujoco.mj_forward(m,d)
        relative=d.geom_xpos[foot]-before-(d.subtree_com[root]-com)
        rows.append(dict(control=clock,ms=t,left_bw=a[i,3],right_bw=a[i,4],head_bw=a[i,2],
                         ideal_forward_relative_mm=1000*(axis@relative),ideal_height_change_mm=1000*(d.geom_xpos[foot,2]-before[2]),
                         hip_delta_rad=fit.x[0],knee_delta_rad=fit.x[1],ankle_delta_rad=fit.x[2]))
    with (base/"scene133-swing-authority.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(rows)


if __name__=="__main__":main()
